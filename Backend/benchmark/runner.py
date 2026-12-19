from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

BACKEND_DIR = Path(__file__).resolve().parent.parent
DEFAULT_REPO_DIR = BACKEND_DIR.parent
DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "dataset_30.json"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from Indexer import (  # noqa: E402
    ASTChunk,
    InMemoryVectorStoreAdapter,
    IncrementalASTIndexer,
    TreeSitterASTChunker,
    collect_repo_files,
    detect_language,
    is_probably_binary,
    normalize_rel_path,
    sha256_text,
)
from .metrics import AggregateMetrics, QueryResult, aggregate_results, evaluate_query  # noqa: E402


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
CAMEL_SPLIT_RE = re.compile(r"([a-z0-9])([A-Z])")
STOP_WORDS = frozenset({
    "the", "is", "in", "at", "of", "on", "for", "to", "a", "an", "and", "or",
    "how", "where", "which", "what", "does", "are", "from", "with", "that", "this",
    "by", "as", "be", "it", "its", "can", "into", "using", "used",
})


def tokenize_code(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in TOKEN_RE.findall(text):
        lower_full = raw.lower()
        if lower_full not in STOP_WORDS and len(lower_full) > 1:
            tokens.append(lower_full)
        split = CAMEL_SPLIT_RE.sub(r"\1 \2", raw).replace("_", " ")
        for sub in split.lower().split():
            if sub != lower_full and sub not in STOP_WORDS and len(sub) > 1:
                tokens.append(sub)
    return tokens


class LexicalTFIDFEmbedder:
    """Deterministic offline TF-IDF cosine retriever mirroring dense vector search."""

    def __init__(self, max_vocab: int = 8192) -> None:
        self.max_vocab = max_vocab
        self.vocab: dict[str, int] = {}
        self.idf: dict[str, float] = {}

    def fit(self, corpus: Sequence[str]) -> None:
        doc_count = max(1, len(corpus))
        df: Counter[str] = Counter()
        for doc in corpus:
            for tok in set(tokenize_code(doc)):
                df[tok] += 1
        most_common = df.most_common(self.max_vocab)
        self.vocab = {tok: idx for idx, (tok, _) in enumerate(most_common)}
        self.idf = {
            tok: math.log((1.0 + doc_count) / (1.0 + freq)) + 1.0
            for tok, freq in most_common
        }

    def embed_one(self, text: str) -> dict[int, float]:
        tf = Counter(tokenize_code(text))
        vec: dict[int, float] = {}
        for tok, count in tf.items():
            idx = self.vocab.get(tok)
            if idx is None:
                continue
            vec[idx] = (1.0 + math.log(count)) * self.idf[tok]
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {k: v / norm for k, v in vec.items()}

    def search(
        self,
        query: str,
        doc_vectors: Sequence[dict[int, float]],
        top_k: int,
    ) -> list[tuple[int, float]]:
        qv = self.embed_one(query)
        scores: list[tuple[int, float]] = []
        for idx, dv in enumerate(doc_vectors):
            if len(qv) < len(dv):
                dot = sum(val * dv.get(dim, 0.0) for dim, val in qv.items())
            else:
                dot = sum(val * qv.get(dim, 0.0) for dim, val in dv.items())
            scores.append((idx, dot))
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:top_k]


DEFAULT_SELF_BENCH_EXCLUDES = (
    "README.md",
    "Backend/benchmark/dataset_30.json",
    "Backend/benchmark/latest_report.json",
    "Backend/benchmark/runner.py",
    "Backend/benchmark/",
    "Backend/tests/",
)


def _filter_corpus_files(repo_dir: Path, exclude_prefixes: Sequence[str] = ()) -> list[Path]:
    root = repo_dir.resolve()
    files = collect_repo_files(root)
    if not exclude_prefixes:
        return files
    norm_excludes = tuple(p.replace("\\", "/").lstrip("./") for p in exclude_prefixes)
    filtered: list[Path] = []
    for f in files:
        rel = normalize_rel_path(f.relative_to(root))
        if any(rel == ex or (ex.endswith("/") and rel.startswith(ex)) for ex in norm_excludes):
            continue
        filtered.append(f)
    return filtered


def build_fixed_window_chunks(
    repo_dir: Path,
    repo_id: str,
    chunk_size_chars: int = 1800,
    chunk_overlap_chars: int = 200,
    exclude_prefixes: Sequence[str] = (),
) -> list[ASTChunk]:
    """Baseline fixed-window character chunker mirroring the original SentenceSplitter config."""
    chunks: list[ASTChunk] = []
    step = max(200, chunk_size_chars - chunk_overlap_chars)
    for abs_path in _filter_corpus_files(repo_dir, exclude_prefixes=exclude_prefixes):
        try:
            raw = abs_path.read_bytes()
        except OSError:
            continue
        if is_probably_binary(raw):
            continue
        text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
        if not text.strip():
            continue
        rel_path = normalize_rel_path(abs_path.relative_to(repo_dir.resolve()))
        language = detect_language(rel_path)

        pos = 0
        part = 0
        total_len = len(text)
        while pos < total_len:
            end = min(total_len, pos + chunk_size_chars)
            snippet = text[pos:end]
            if snippet.strip():
                start_line = text.count("\n", 0, pos) + 1
                end_line = text.count("\n", 0, end) + 1
                chash = sha256_text(snippet.strip())
                chunks.append(
                    ASTChunk(
                        vector_id=f"fixed:{rel_path}:{part}:{chash[:12]}",
                        repo_id=repo_id,
                        file_path=rel_path,
                        symbol_name=f"window_{part}",
                        symbol_type="fixed_window",
                        content_hash=chash,
                        start_line=start_line,
                        end_line=end_line,
                        content=snippet,
                        language=language,
                        parser_backend="fixed-window",
                        chunk_part=part,
                    )
                )
                part += 1
            if end >= total_len:
                break
            pos += step
    return chunks


def build_ast_chunks(
    repo_dir: Path,
    repo_id: str,
    max_chunk_chars: int = 1800,
    exclude_prefixes: Sequence[str] = (),
) -> list[ASTChunk]:
    chunker = TreeSitterASTChunker(max_chunk_chars=max_chunk_chars)
    chunks: list[ASTChunk] = []
    for abs_path in _filter_corpus_files(repo_dir, exclude_prefixes=exclude_prefixes):
        try:
            chunks.extend(chunker.chunk_file(abs_path, repo_root=repo_dir, repo_id=repo_id))
        except OSError:
            continue
    return chunks


def load_dataset(dataset_path: str | Path = DEFAULT_DATASET_PATH) -> list[dict[str, Any]]:
    path = Path(dataset_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"Benchmark dataset must be a non-empty JSON list: {path}")
    return data


def _cosine_dense(q: Sequence[float], v: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(q, v))
    qn = math.sqrt(sum(a * a for a in q)) or 1.0
    vn = math.sqrt(sum(b * b for b in v)) or 1.0
    return dot / (qn * vn)


def _chunk_text_for_strategy(chunk: ASTChunk, strategy: str) -> str:
    if strategy == "ast_tree_sitter":
        return chunk.embedding_text
    return chunk.content


def _run_dense_hf_retrieval(
    chunks: Sequence[ASTChunk],
    dataset: Sequence[dict[str, Any]],
    strategy: str,
    model_name: str,
    top_k_max: int,
    top_k_values: Sequence[int],
) -> tuple[list[QueryResult], float]:
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    embed_model = HuggingFaceEmbedding(model_name=model_name)
    t_idx = time.perf_counter()
    texts = [_chunk_text_for_strategy(c, strategy) for c in chunks]
    doc_vecs = embed_model.get_text_embedding_batch(texts)
    index_time_ms = (time.perf_counter() - t_idx) * 1000.0

    results: list[QueryResult] = []
    for item in dataset:
        tq = time.perf_counter()
        qvec = embed_model.get_text_embedding(item["query"])
        scored = [(_cosine_dense(qvec, dv), idx) for idx, dv in enumerate(doc_vecs)]
        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:top_k_max]
        latency_ms = (time.perf_counter() - tq) * 1000.0

        ret_chunks = [chunks[i] for _, i in top]
        results.append(
            evaluate_query(
                query_id=item["id"],
                category=item.get("category", "general"),
                query=item["query"],
                expected_files=item.get("expected_files", []),
                expected_symbols=item.get("expected_symbols", []),
                retrieved_files=[c.file_path for c in ret_chunks],
                retrieved_symbols=[c.qualified_name for c in ret_chunks],
                retrieved_scores=[s for s, _ in top],
                latency_ms=latency_ms,
                top_k_values=top_k_values,
            )
        )
    return results, index_time_ms


def _run_lexical_retrieval(
    chunks: Sequence[ASTChunk],
    dataset: Sequence[dict[str, Any]],
    strategy: str,
    top_k_max: int,
    top_k_values: Sequence[int],
) -> tuple[list[QueryResult], float]:
    t_idx = time.perf_counter()
    corpus = [_chunk_text_for_strategy(c, strategy) for c in chunks]
    embedder = LexicalTFIDFEmbedder()
    embedder.fit(corpus)
    doc_vecs = [embedder.embed_one(text) for text in corpus]
    index_time_ms = (time.perf_counter() - t_idx) * 1000.0

    results: list[QueryResult] = []
    for item in dataset:
        tq = time.perf_counter()
        top = embedder.search(item["query"], doc_vecs, top_k=top_k_max)
        latency_ms = (time.perf_counter() - tq) * 1000.0

        ret_chunks = [chunks[i] for i, _ in top]
        results.append(
            evaluate_query(
                query_id=item["id"],
                category=item.get("category", "general"),
                query=item["query"],
                expected_files=item.get("expected_files", []),
                expected_symbols=item.get("expected_symbols", []),
                retrieved_files=[c.file_path for c in ret_chunks],
                retrieved_symbols=[c.qualified_name for c in ret_chunks],
                retrieved_scores=[s for _, s in top],
                latency_ms=latency_ms,
                top_k_values=top_k_values,
            )
        )
    return results, index_time_ms


def _run_pinecone_retrieval(
    namespace: str,
    dataset: Sequence[dict[str, Any]],
    model_name: str,
    top_k_max: int,
    top_k_values: Sequence[int],
) -> tuple[list[QueryResult], float, int]:
    from llama_index.core import VectorStoreIndex
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from llama_index.vector_stores.pinecone import PineconeVectorStore
    from pinecone import Pinecone

    api_key = os.getenv("PINECONE_API_KEY")
    index_name = os.getenv("PINECONE_INDEX_NAME", "code-navigator")
    if not api_key:
        raise RuntimeError("PINECONE_API_KEY is required for --backend pinecone")

    t_idx = time.perf_counter()
    embed_model = HuggingFaceEmbedding(model_name=model_name)
    pc = Pinecone(api_key=api_key)
    pinecone_index = pc.Index(index_name)
    stats = pinecone_index.describe_index_stats()
    ns_info = (stats.namespaces or {}).get(namespace)
    total_vectors = int(getattr(ns_info, "vector_count", 0) or (ns_info.get("vector_count", 0) if isinstance(ns_info, dict) else 0))

    vector_store = PineconeVectorStore(pinecone_index=pinecone_index, namespace=namespace)
    index = VectorStoreIndex.from_vector_store(vector_store=vector_store, embed_model=embed_model)
    retriever = index.as_retriever(similarity_top_k=top_k_max)
    index_time_ms = (time.perf_counter() - t_idx) * 1000.0

    results: list[QueryResult] = []
    for item in dataset:
        tq = time.perf_counter()
        nodes = retriever.retrieve(item["query"])
        latency_ms = (time.perf_counter() - tq) * 1000.0

        ret_files: list[str] = []
        ret_syms: list[str] = []
        ret_scores: list[float] = []
        for n in nodes:
            meta = n.node.metadata or {}
            ret_files.append(str(meta.get("file_path") or meta.get("file_name") or ""))
            ret_syms.append(str(meta.get("qualified_name") or meta.get("symbol_name") or ""))
            ret_scores.append(float(n.score or 0.0))

        results.append(
            evaluate_query(
                query_id=item["id"],
                category=item.get("category", "general"),
                query=item["query"],
                expected_files=item.get("expected_files", []),
                expected_symbols=item.get("expected_symbols", []),
                retrieved_files=ret_files,
                retrieved_symbols=ret_syms,
                retrieved_scores=ret_scores,
                latency_ms=latency_ms,
                top_k_values=top_k_values,
            )
        )
    return results, index_time_ms, total_vectors


def benchmark_incremental_indexing(repo_dir: Path) -> dict[str, Any]:
    """Measure cold full sync vs no-op incremental re-sync vs single-file edit sync."""
    def _dummy_embed(texts: list[str]) -> list[list[float]]:
        return [[float(len(t)), 1.0] for t in texts]

    with tempfile.TemporaryDirectory(prefix="code_nav_inc_bench_") as tmp:
        tmp_root = Path(tmp)
        workspace = tmp_root / "repo"
        db_path = tmp_root / "index_state.db"

        # Copy eligible files into temp workspace so we never mutate the real repo
        for src in collect_repo_files(repo_dir):
            rel = src.resolve().relative_to(repo_dir.resolve())
            dst = workspace / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())

        store = InMemoryVectorStoreAdapter(embed_fn=_dummy_embed)
        with IncrementalASTIndexer(vector_store=store, db_path=db_path) as indexer:
            cold = indexer.sync_directory(workspace, "bench_repo")
            noop = indexer.sync_directory(workspace, "bench_repo")

            # Mutate a single file by appending a comment + new helper function
            target = workspace / "Backend" / "Indexer" / "db_runtime.py"
            if target.exists():
                target.write_text(
                    target.read_text(encoding="utf-8") + "\n\ndef bench_noop_helper():\n    return True\n",
                    encoding="utf-8",
                )
            single_edit = indexer.sync_directory(workspace, "bench_repo")

    return {
        "cold_full": cold.to_dict(),
        "noop_incremental": noop.to_dict(),
        "single_file_edit": single_edit.to_dict(),
        "noop_speedup_x": round(cold.elapsed_ms / max(noop.elapsed_ms, 0.01), 2),
        "single_edit_speedup_x": round(cold.elapsed_ms / max(single_edit.elapsed_ms, 0.01), 2),
    }


def run_benchmark(
    *,
    repo_dir: str | Path = DEFAULT_REPO_DIR,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    backend: str = "lexical",
    compare: bool = True,
    namespace: str = "code_navigator",
    model_name: str = "BAAI/bge-small-en-v1.5",
    top_k_values: Sequence[int] = (1, 3, 5, 10),
    include_incremental: bool = True,
) -> dict[str, Any]:
    repo_path = Path(repo_dir).resolve()
    dataset = load_dataset(dataset_path)
    k_vals = sorted(set(int(k) for k in top_k_values))
    top_k_max = max(max(k_vals), 20)

    if backend == "pinecone":
        results, idx_ms, total_vecs = _run_pinecone_retrieval(
            namespace=namespace,
            dataset=dataset,
            model_name=model_name,
            top_k_max=top_k_max,
            top_k_values=k_vals,
        )
        agg = aggregate_results(
            strategy="pinecone_live",
            embedding_backend=f"huggingface:{model_name}+pinecone",
            results=results,
            total_chunks=total_vecs,
            index_time_ms=idx_ms,
            top_k_values=k_vals,
        )
        return {
            "dataset_path": str(dataset_path),
            "repo_dir": str(repo_path),
            "query_count": len(dataset),
            "strategies": {"pinecone_live": agg.to_dict()},
            "details": {"pinecone_live": [r.to_dict() for r in results]},
        }

    strategy_names = ["fixed_window", "ast_tree_sitter"] if compare else ["ast_tree_sitter"]
    summaries: dict[str, dict[str, Any]] = {}
    details: dict[str, list[dict[str, Any]]] = {}

    for strat in strategy_names:
        exclude = DEFAULT_SELF_BENCH_EXCLUDES if Path(dataset_path).resolve() == DEFAULT_DATASET_PATH.resolve() else ()
        if strat == "fixed_window":
            chunks = build_fixed_window_chunks(repo_path, repo_id="bench_repo", exclude_prefixes=exclude)
        else:
            chunks = build_ast_chunks(repo_path, repo_id="bench_repo", exclude_prefixes=exclude)

        if backend == "huggingface":
            results, idx_ms = _run_dense_hf_retrieval(
                chunks=chunks,
                dataset=dataset,
                strategy=strat,
                model_name=model_name,
                top_k_max=top_k_max,
                top_k_values=k_vals,
            )
            emb_label = f"huggingface:{model_name}"
        elif backend == "lexical":
            results, idx_ms = _run_lexical_retrieval(
                chunks=chunks,
                dataset=dataset,
                strategy=strat,
                top_k_max=top_k_max,
                top_k_values=k_vals,
            )
            emb_label = "lexical_tfidf"
        else:
            raise ValueError(f"Unsupported backend: {backend}")

        agg = aggregate_results(
            strategy=strat,
            embedding_backend=emb_label,
            results=results,
            total_chunks=len(chunks),
            index_time_ms=idx_ms,
            top_k_values=k_vals,
        )
        summaries[strat] = agg.to_dict()
        details[strat] = [r.to_dict() for r in results]

    report: dict[str, Any] = {
        "dataset_path": str(dataset_path),
        "repo_dir": str(repo_path),
        "query_count": len(dataset),
        "strategies": summaries,
        "details": details,
    }
    if include_incremental:
        report["incremental_indexing"] = benchmark_incremental_indexing(repo_path)
    return report


def format_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = [
        f"# Retrieval Benchmark Report ({report['query_count']} Queries)",
        "",
        f"- **Repository**: `{report['repo_dir']}`",
        f"- **Dataset**: `{report['dataset_path']}`",
        "",
        "| Strategy | Backend | Chunks | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR (File) | MRR (Symbol) | NDCG@5 | p50 (ms) | p95 (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, s in report["strategies"].items():
        mrr_sym = f"{s['mrr_symbol']:.4f}" if s.get("mrr_symbol") is not None else "n/a"
        hit = s["hit_at_k"]
        rec = s["recall_at_k"]
        ndcg = s["ndcg_at_k"]
        lines.append(
            f"| `{name}` | `{s['embedding_backend']}` | {s['total_chunks']} | "
            f"{hit.get(1, hit.get('1', 0)):.4f} | {hit.get(3, hit.get('3', 0)):.4f} | {hit.get(5, hit.get('5', 0)):.4f} | "
            f"{rec.get(5, rec.get('5', 0)):.4f} | {s['mrr_file']:.4f} | {mrr_sym} | "
            f"{ndcg.get(5, ndcg.get('5', 0)):.4f} | {s['latency_p50_ms']:.3f} | {s['latency_p95_ms']:.3f} |"
        )

    inc = report.get("incremental_indexing")
    if inc:
        cold = inc["cold_full"]
        noop = inc["noop_incremental"]
        edit = inc["single_file_edit"]
        lines.extend([
            "",
            "## Incremental SHA-256 Indexing Benchmark",
            "",
            "| Run | Time (ms) | Files Added | Modified | Unchanged | Deleted | Chunks Embedded | Chunks Reused | Speedup |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| Cold full | {cold['elapsed_ms']:.2f} | {cold['files_added']} | {cold['files_modified']} | {cold['files_unchanged']} | {cold['files_deleted']} | {cold['chunks_embedded']} | {cold['chunks_reused']} | 1.00x |",
            f"| No-op re-sync | {noop['elapsed_ms']:.2f} | {noop['files_added']} | {noop['files_modified']} | {noop['files_unchanged']} | {noop['files_deleted']} | {noop['chunks_embedded']} | {noop['chunks_reused']} | {inc['noop_speedup_x']:.2f}x |",
            f"| Single-file edit | {edit['elapsed_ms']:.2f} | {edit['files_added']} | {edit['files_modified']} | {edit['files_unchanged']} | {edit['files_deleted']} | {edit['chunks_embedded']} | {edit['chunks_reused']} | {inc['single_edit_speedup_x']:.2f}x |",
        ])

    return "\n".join(lines) + "\n"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Automated 30-Query Retrieval Benchmark for Code Navigator")
    parser.add_argument("--repo-dir", type=Path, default=DEFAULT_REPO_DIR)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--backend", choices=("lexical", "huggingface", "pinecone"), default="lexical")
    parser.add_argument("--namespace", default="code_navigator")
    parser.add_argument("--model-name", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--top-k-list", default="1,3,5,10")
    parser.add_argument("--no-compare", action="store_true")
    parser.add_argument("--no-incremental", action="store_true")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report output path")
    parser.add_argument("--markdown-output", type=Path, default=None, help="Optional Markdown report output path")
    parser.add_argument("--fail-under-hit5", type=float, default=None)
    parser.add_argument("--fail-under-mrr", type=float, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    k_vals = [int(x.strip()) for x in args.top_k_list.split(",") if x.strip()]
    report = run_benchmark(
        repo_dir=args.repo_dir,
        dataset_path=args.dataset,
        backend=args.backend,
        compare=not args.no_compare,
        namespace=args.namespace,
        model_name=args.model_name,
        top_k_values=k_vals,
        include_incremental=not args.no_incremental,
    )

    md = format_markdown_report(report)
    print(md)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {args.output}")

    if args.markdown_output is not None:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(md, encoding="utf-8")
        print(f"Saved Markdown report to {args.markdown_output}")

    primary_key = "pinecone_live" if "pinecone_live" in report["strategies"] else "ast_tree_sitter"
    primary = report["strategies"][primary_key]
    hit5 = float(primary["hit_at_k"].get(5, primary["hit_at_k"].get("5", 0.0)))
    mrr = float(primary["mrr_file"])

    if args.fail_under_hit5 is not None and hit5 < args.fail_under_hit5:
        print(f"FAIL: Hit@5 ({hit5:.4f}) < threshold ({args.fail_under_hit5:.4f})", file=sys.stderr)
        return 1
    if args.fail_under_mrr is not None and mrr < args.fail_under_mrr:
        print(f"FAIL: MRR ({mrr:.4f}) < threshold ({args.fail_under_mrr:.4f})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from Indexer import (
    InMemoryVectorStoreAdapter,
    IncrementalASTIndexer,
    TreeSitterASTChunker,
    collect_repo_files,
    delete_repo_state,
    get_repo_index_stats,
    make_repo_namespace,
    open_runtime_sqlite,
    validate_github_repo_url,
)
from benchmark import (
    DEFAULT_DATASET_PATH,
    evaluate_query,
    load_dataset,
    run_benchmark,
)


def _toy_embed(texts: list[str]) -> list[list[float]]:
    vecs: list[list[float]] = []
    for text in texts:
        vecs.append([float(len(text)), float(text.count("\n") + 1), float(sum(ord(c) for c in text[:32]) % 97)])
    return vecs


class TestTreeSitterASTChunker(unittest.TestCase):
    def setUp(self) -> None:
        self.chunker = TreeSitterASTChunker(max_chunk_chars=600)

    def test_python_decorators_and_classes(self) -> None:
        code = (
            "import os\n\n"
            "# leading comment\n"
            "@decorator\n"
            "def greet(name: str) -> str:\n"
            "    return f'hello {name}'\n\n"
            "class Service:\n"
            "    def run(self):\n"
            "        return greet('world')\n"
        )
        chunks = self.chunker.chunk_text(code, "pkg/service.py", "demo")
        self.assertTrue(all(c.parser_backend == "tree-sitter" for c in chunks))
        names = {c.qualified_name for c in chunks}
        self.assertIn("greet", names)
        self.assertIn("Service", names)
        greet_chunk = next(c for c in chunks if c.symbol_name == "greet")
        self.assertIn("# leading comment", greet_chunk.content)
        self.assertIn("@decorator", greet_chunk.content)

    def test_vector_id_invariant_to_line_shift(self) -> None:
        base = "def alpha():\n    return 1\n\ndef beta():\n    return 2\n"
        shifted = "\n\n\n# extra header\n\n" + base
        c1 = {c.symbol_name: c for c in self.chunker.chunk_text(base, "mod.py", "demo")}
        c2 = {c.symbol_name: c for c in self.chunker.chunk_text(shifted, "mod.py", "demo")}
        self.assertEqual(c1["alpha"].vector_id, c2["alpha"].vector_id)
        self.assertEqual(c1["beta"].vector_id, c2["beta"].vector_id)
        self.assertNotEqual(c1["alpha"].start_line, c2["alpha"].start_line)

    def test_multilanguage_tree_sitter_parsing(self) -> None:
        samples = {
            "app.ts": "export interface User { id: string }\nexport function fetchUser(id: string): User { return { id }; }\n",
            "comp.tsx": "export function Button() { return <button>ok</button>; }\n",
            "lib.c": "int add(int a, int b) { return a + b; }\n",
            "lib.cpp": "namespace math { int mul(int a, int b) { return a * b; } }\n",
            "main.go": "package main\nfunc helper(x int) int { return x + 1 }\n",
            "lib.rs": "pub struct Engine { pub id: u32 }\npub fn start(e: &Engine) -> u32 { e.id }\n",
            "Main.java": "public class Main { public static void main(String[] args) {} }\n",
        }
        expected_symbols = {
            "app.ts": "fetchUser",
            "comp.tsx": "Button",
            "lib.c": "add",
            "lib.cpp": "math",
            "main.go": "helper",
            "lib.rs": "start",
            "Main.java": "Main",
        }
        for filename, code in samples.items():
            chunks = self.chunker.chunk_text(code, filename, "poly")
            self.assertTrue(chunks, f"No chunks extracted for {filename}")
            self.assertEqual(chunks[0].parser_backend, "tree-sitter", f"Expected tree-sitter for {filename}")
            names = {c.symbol_name for c in chunks}
            self.assertIn(expected_symbols[filename], names, f"Missing symbol in {filename}: {names}")

    def test_oversized_python_class_splits_into_methods(self) -> None:
        methods = []
        for i in range(6):
            body = "\n".join(f"        x_{j} = {i} + {j}" for j in range(6))
            methods.append(f"    def method_{i}(self):\n{body}\n        return x_0\n")
        code = "class BigService:\n" + "\n".join(methods)
        chunks = self.chunker.chunk_text(code, "big.py", "demo")
        names = {c.qualified_name for c in chunks}
        self.assertIn("BigService.method_0", names)
        self.assertIn("BigService.method_5", names)

    def test_lockfiles_are_excluded(self) -> None:
        files = collect_repo_files(REPO_ROOT)
        rels = {f.relative_to(REPO_ROOT).as_posix() for f in files}
        self.assertNotIn("Frontend/package-lock.json", rels)

    def test_make_repo_namespace(self) -> None:
        url = "https://github.com/DaveGamble/cJSON.git"
        self.assertEqual(make_repo_namespace(url), "davegamble_cjson")
        self.assertEqual(make_repo_namespace(url, style="repo_name"), "cJSON")
        self.assertEqual(make_repo_namespace(url, style="owner_repo"), "davegamble_cjson")

    def test_validate_github_repo_url(self) -> None:
        self.assertEqual(
            validate_github_repo_url("https://github.com/tiangolo/fastapi"),
            "https://github.com/tiangolo/fastapi.git",
        )
        self.assertEqual(
            validate_github_repo_url("https://github.com/DaveGamble/cJSON.git/"),
            "https://github.com/DaveGamble/cJSON.git",
        )
        for bad in (
            "",
            "http://github.com/owner/repo",
            "file:///etc/passwd",
            "https://evil.example.com/owner/repo",
            "https://user:pass@github.com/owner/repo",
            "https://github.com/owner/repo?token=1",
            "https://github.com/owner/repo/extra",
            "https://github.com/../repo",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject URL: {bad}"):
                validate_github_repo_url(bad)


class TestIncrementalASTIndexer(unittest.TestCase):
    def test_full_noop_modify_shift_add_delete_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            db_path = root / "index_state.db"

            file_a = repo / "alpha.py"
            file_b = repo / "beta.py"
            file_a.write_text("def one():\n    return 1\n\ndef two():\n    return 2\n", encoding="utf-8")
            file_b.write_text("def three():\n    return 3\n", encoding="utf-8")

            store = InMemoryVectorStoreAdapter(embed_fn=_toy_embed)
            with IncrementalASTIndexer(vector_store=store, db_path=db_path) as indexer:
                # 1. Cold full sync
                r1 = indexer.sync_directory(repo, "demo")
                self.assertEqual(r1.files_added, 2)
                self.assertEqual(r1.files_modified, 0)
                self.assertEqual(r1.files_unchanged, 0)
                self.assertEqual(r1.chunks_embedded, 3)
                initial_upserts = store.total_upserts

                # 2. No-op re-sync skips 100% of files and embeds nothing
                r2 = indexer.sync_directory(repo, "demo")
                self.assertEqual(r2.files_unchanged, 2)
                self.assertEqual(r2.files_modified, 0)
                self.assertEqual(r2.chunks_embedded, 0)
                self.assertEqual(r2.skipped_file_ratio, 1.0)
                self.assertEqual(store.total_upserts, initial_upserts)

                # 3. Modify only `two()` and prepend a blank line -> `one()` is reused without re-embedding!
                file_a.write_text("\n\ndef one():\n    return 1\n\ndef two():\n    return 222\n", encoding="utf-8")
                r3 = indexer.sync_directory(repo, "demo")
                self.assertEqual(r3.files_modified, 1)
                self.assertEqual(r3.files_unchanged, 1)
                self.assertEqual(r3.chunks_embedded, 1)
                self.assertEqual(r3.chunks_deleted, 1)
                self.assertEqual(r3.chunks_reused, 2)

                # Verify shifted start_line persisted in SQLite for reused chunk `one`
                row = indexer.conn.execute(
                    "SELECT start_line FROM ast_chunks WHERE repo_id = ? AND symbol_name = 'one'",
                    ("demo",),
                ).fetchone()
                self.assertEqual(int(row["start_line"]), 3)

                # 4. Add a new file and delete beta.py
                file_c = repo / "gamma.py"
                file_c.write_text("def four():\n    return 4\n", encoding="utf-8")
                file_b.unlink()
                r4 = indexer.sync_directory(repo, "demo")
                self.assertEqual(r4.files_added, 1)
                self.assertEqual(r4.files_deleted, 1)
                self.assertEqual(r4.files_unchanged, 1)
                self.assertEqual(r4.chunks_embedded, 1)
                self.assertEqual(r4.chunks_deleted, 1)

                stats = get_repo_index_stats(indexer.conn, "demo")
                self.assertEqual(stats["indexed_files"], 2)
                self.assertEqual(stats["indexed_chunks"], 3)

                # 5. force_full resets and rebuilds cleanly
                r5 = indexer.sync_directory(repo, "demo", force_full=True)
                self.assertEqual(r5.mode, "full")
                self.assertEqual(r5.files_added, 2)
                self.assertEqual(r5.chunks_embedded, 3)

                # 6. delete_repo_state cascades to ast_chunks
                deleted_files = delete_repo_state(indexer.conn, "demo")
                self.assertEqual(deleted_files, 2)
                self.assertEqual(get_repo_index_stats(indexer.conn, "demo")["indexed_chunks"], 0)

    def test_db_schema_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            conn = open_runtime_sqlite(Path(tmp) / "state.db")
            try:
                tables = {
                    row["name"]
                    for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                self.assertTrue({"schema_meta", "files", "ast_chunks"}.issubset(tables))
            finally:
                conn.close()


class TestRetrievalBenchmark(unittest.TestCase):
    def test_dataset_has_30_verified_queries(self) -> None:
        dataset = load_dataset(DEFAULT_DATASET_PATH)
        self.assertEqual(len(dataset), 30)
        ids = [item["id"] for item in dataset]
        self.assertEqual(len(set(ids)), 30)

        chunker = TreeSitterASTChunker()
        symbol_cache: dict[str, set[str]] = {}
        for item in dataset:
            for rel_path in item["expected_files"]:
                abs_path = REPO_ROOT / rel_path
                self.assertTrue(abs_path.exists(), f"{item['id']} missing file: {rel_path}")
                if rel_path not in symbol_cache:
                    chunks = chunker.chunk_file(abs_path, repo_root=REPO_ROOT, repo_id="verify")
                    syms = set()
                    for c in chunks:
                        syms.add(c.symbol_name)
                        syms.add(c.qualified_name)
                    symbol_cache[rel_path] = syms

            for exp_sym in item.get("expected_symbols", []):
                found = any(exp_sym in symbol_cache[f] for f in item["expected_files"])
                self.assertTrue(
                    found,
                    f"{item['id']}: symbol '{exp_sym}' not found in AST chunks for {item['expected_files']}",
                )

    def test_metrics_calculation(self) -> None:
        qr = evaluate_query(
            query_id="T1",
            category="unit",
            query="find foo",
            expected_files=["a.py"],
            expected_symbols=["foo"],
            retrieved_files=["b.py", "a.py", "c.py"],
            retrieved_symbols=["bar", "Cls.foo", "baz"],
            retrieved_scores=[0.9, 0.8, 0.1],
            latency_ms=1.5,
            top_k_values=(1, 3, 5),
        )
        self.assertEqual(qr.first_relevant_file_rank, 2)
        self.assertEqual(qr.first_relevant_symbol_rank, 2)
        self.assertEqual(qr.hit_at_k[1], 0.0)
        self.assertEqual(qr.hit_at_k[3], 1.0)
        self.assertAlmostEqual(qr.reciprocal_rank_file, 0.5)
        self.assertAlmostEqual(qr.reciprocal_rank_symbol, 0.5)

    def test_end_to_end_30_query_benchmark(self) -> None:
        report = run_benchmark(
            repo_dir=REPO_ROOT,
            dataset_path=DEFAULT_DATASET_PATH,
            backend="lexical",
            compare=True,
            include_incremental=True,
        )
        self.assertEqual(report["query_count"], 30)
        ast_stats = report["strategies"]["ast_tree_sitter"]
        fixed_stats = report["strategies"]["fixed_window"]
        self.assertGreaterEqual(ast_stats["hit_at_k"][5], 0.90)
        self.assertGreaterEqual(ast_stats["mrr_file"], 0.80)
        self.assertGreater(fixed_stats["total_chunks"], 0)
        inc = report["incremental_indexing"]
        self.assertEqual(inc["noop_incremental"]["chunks_embedded"], 0)
        self.assertEqual(inc["single_file_edit"]["files_modified"], 1)


if __name__ == "__main__":
    unittest.main()

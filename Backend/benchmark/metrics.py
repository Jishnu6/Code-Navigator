from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence


@dataclass(frozen=True)
class QueryResult:
    query_id: str
    category: str
    query: str
    expected_files: list[str]
    expected_symbols: list[str]
    retrieved_files: list[str]
    retrieved_symbols: list[str]
    retrieved_scores: list[float]
    latency_ms: float
    first_relevant_file_rank: int | None
    first_relevant_symbol_rank: int | None
    hit_at_k: dict[int, float]
    recall_at_k: dict[int, float]
    precision_at_k: dict[int, float]
    ndcg_at_k: dict[int, float]
    reciprocal_rank_file: float
    reciprocal_rank_symbol: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AggregateMetrics:
    strategy: str
    embedding_backend: str
    total_queries: int
    total_chunks: int
    index_time_ms: float
    top_k_values: list[int]
    mrr_file: float
    mrr_symbol: float | None
    hit_at_k: dict[int, float]
    recall_at_k: dict[int, float]
    precision_at_k: dict[int, float]
    ndcg_at_k: dict[int, float]
    latency_mean_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    by_category: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_path(path: str) -> str:
    return path.replace("\\", "/").lstrip("./").lower()


def _symbol_matches(retrieved_symbol: str, expected_symbol: str) -> bool:
    if not retrieved_symbol or not expected_symbol:
        return False
    r = retrieved_symbol.lower()
    e = expected_symbol.lower()
    return r == e or r.endswith(f".{e}") or e == r.split(".")[-1]


def _dcg(relevances: Sequence[int], k: int) -> float:
    total = 0.0
    for i, rel in enumerate(relevances[:k], start=1):
        if rel > 0:
            total += (2.0 ** rel - 1.0) / math.log2(i + 1.0)
    return total


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 3)
    weight = idx - lo
    return round(ordered[lo] * (1.0 - weight) + ordered[hi] * weight, 3)


def evaluate_query(
    *,
    query_id: str,
    category: str,
    query: str,
    expected_files: Sequence[str],
    expected_symbols: Sequence[str],
    retrieved_files: Sequence[str],
    retrieved_symbols: Sequence[str],
    retrieved_scores: Sequence[float],
    latency_ms: float,
    top_k_values: Sequence[int] = (1, 3, 5, 10),
) -> QueryResult:
    exp_files_norm = [_normalize_path(p) for p in expected_files]
    exp_file_set = set(exp_files_norm)
    ret_files_norm = [_normalize_path(p) for p in retrieved_files]

    # Deduplicated unique-file ranking preserves rank order for file-level IR metrics
    seen_files: set[str] = set()
    unique_ret_files: list[str] = []
    file_relevances: list[int] = []
    for rf in ret_files_norm:
        if rf in seen_files:
            continue
        seen_files.add(rf)
        unique_ret_files.append(rf)
        file_relevances.append(1 if rf in exp_file_set else 0)

    first_file_rank: int | None = None
    for idx, rel in enumerate(file_relevances, start=1):
        if rel == 1:
            first_file_rank = idx
            break
    rr_file = (1.0 / first_file_rank) if first_file_rank is not None else 0.0

    # Symbol-level reciprocal rank (over chunk ranking directly)
    first_sym_rank: int | None = None
    rr_sym: float | None = None
    if expected_symbols:
        for idx, (rf, rs) in enumerate(zip(ret_files_norm, retrieved_symbols), start=1):
            if rf in exp_file_set and any(_symbol_matches(rs, es) for es in expected_symbols):
                first_sym_rank = idx
                break
        rr_sym = (1.0 / first_sym_rank) if first_sym_rank is not None else 0.0

    ideal_rels = [1] * len(exp_file_set)
    hit_at_k: dict[int, float] = {}
    recall_at_k: dict[int, float] = {}
    precision_at_k: dict[int, float] = {}
    ndcg_at_k: dict[int, float] = {}

    for k in top_k_values:
        top_rels = file_relevances[:k]
        hits = sum(top_rels)
        hit_at_k[k] = 1.0 if hits > 0 else 0.0
        recall_at_k[k] = (hits / len(exp_file_set)) if exp_file_set else 0.0
        precision_at_k[k] = (hits / k) if k > 0 else 0.0
        idcg = _dcg(ideal_rels, k)
        ndcg_at_k[k] = (_dcg(file_relevances, k) / idcg) if idcg > 0 else 0.0

    return QueryResult(
        query_id=query_id,
        category=category,
        query=query,
        expected_files=list(expected_files),
        expected_symbols=list(expected_symbols),
        retrieved_files=list(retrieved_files),
        retrieved_symbols=list(retrieved_symbols),
        retrieved_scores=[round(float(s), 5) for s in retrieved_scores],
        latency_ms=round(float(latency_ms), 3),
        first_relevant_file_rank=first_file_rank,
        first_relevant_symbol_rank=first_sym_rank,
        hit_at_k=hit_at_k,
        recall_at_k=recall_at_k,
        precision_at_k=precision_at_k,
        ndcg_at_k=ndcg_at_k,
        reciprocal_rank_file=round(rr_file, 6),
        reciprocal_rank_symbol=round(rr_sym, 6) if rr_sym is not None else None,
    )


def aggregate_results(
    *,
    strategy: str,
    embedding_backend: str,
    results: Sequence[QueryResult],
    total_chunks: int,
    index_time_ms: float,
    top_k_values: Sequence[int] = (1, 3, 5, 10),
) -> AggregateMetrics:
    n = len(results)
    if n == 0:
        return AggregateMetrics(
            strategy=strategy,
            embedding_backend=embedding_backend,
            total_queries=0,
            total_chunks=total_chunks,
            index_time_ms=round(index_time_ms, 2),
            top_k_values=list(top_k_values),
            mrr_file=0.0,
            mrr_symbol=None,
            hit_at_k={k: 0.0 for k in top_k_values},
            recall_at_k={k: 0.0 for k in top_k_values},
            precision_at_k={k: 0.0 for k in top_k_values},
            ndcg_at_k={k: 0.0 for k in top_k_values},
            latency_mean_ms=0.0,
            latency_p50_ms=0.0,
            latency_p95_ms=0.0,
            by_category={},
        )

    mrr_file = round(sum(r.reciprocal_rank_file for r in results) / n, 4)
    sym_rrs = [r.reciprocal_rank_symbol for r in results if r.reciprocal_rank_symbol is not None]
    mrr_symbol = round(sum(sym_rrs) / len(sym_rrs), 4) if sym_rrs else None

    hit_at_k = {k: round(sum(r.hit_at_k[k] for r in results) / n, 4) for k in top_k_values}
    recall_at_k = {k: round(sum(r.recall_at_k[k] for r in results) / n, 4) for k in top_k_values}
    precision_at_k = {k: round(sum(r.precision_at_k[k] for r in results) / n, 4) for k in top_k_values}
    ndcg_at_k = {k: round(sum(r.ndcg_at_k[k] for r in results) / n, 4) for k in top_k_values}

    latencies = [r.latency_ms for r in results]
    primary_k = 5 if 5 in top_k_values else max(top_k_values)

    categories: dict[str, list[QueryResult]] = {}
    for r in results:
        categories.setdefault(r.category, []).append(r)

    by_category: dict[str, dict[str, float]] = {}
    for cat, cat_results in sorted(categories.items()):
        cn = len(cat_results)
        cat_sym_rrs = [r.reciprocal_rank_symbol for r in cat_results if r.reciprocal_rank_symbol is not None]
        entry: dict[str, float] = {
            "count": float(cn),
            "mrr_file": round(sum(r.reciprocal_rank_file for r in cat_results) / cn, 4),
            f"hit_at_{primary_k}": round(sum(r.hit_at_k[primary_k] for r in cat_results) / cn, 4),
            f"recall_at_{primary_k}": round(sum(r.recall_at_k[primary_k] for r in cat_results) / cn, 4),
        }
        if cat_sym_rrs:
            entry["mrr_symbol"] = round(sum(cat_sym_rrs) / len(cat_sym_rrs), 4)
        by_category[cat] = entry

    return AggregateMetrics(
        strategy=strategy,
        embedding_backend=embedding_backend,
        total_queries=n,
        total_chunks=total_chunks,
        index_time_ms=round(index_time_ms, 2),
        top_k_values=list(top_k_values),
        mrr_file=mrr_file,
        mrr_symbol=mrr_symbol,
        hit_at_k=hit_at_k,
        recall_at_k=recall_at_k,
        precision_at_k=precision_at_k,
        ndcg_at_k=ndcg_at_k,
        latency_mean_ms=round(sum(latencies) / n, 3),
        latency_p50_ms=_percentile(latencies, 50.0),
        latency_p95_ms=_percentile(latencies, 95.0),
        by_category=by_category,
    )

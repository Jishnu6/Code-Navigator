from .metrics import AggregateMetrics, QueryResult, aggregate_results, evaluate_query

__all__ = [
    "AggregateMetrics",
    "DEFAULT_DATASET_PATH",
    "DEFAULT_REPO_DIR",
    "QueryResult",
    "aggregate_results",
    "benchmark_incremental_indexing",
    "evaluate_query",
    "format_markdown_report",
    "load_dataset",
    "run_benchmark",
]


def __getattr__(name: str):
    if name in {
        "DEFAULT_DATASET_PATH",
        "DEFAULT_REPO_DIR",
        "benchmark_incremental_indexing",
        "format_markdown_report",
        "load_dataset",
        "run_benchmark",
    }:
        from . import runner

        return getattr(runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

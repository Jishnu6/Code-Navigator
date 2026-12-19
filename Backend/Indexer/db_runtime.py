from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS files (
    repo_id       TEXT NOT NULL,
    file_path     TEXT NOT NULL,
    file_hash     TEXT NOT NULL,
    last_indexed  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (repo_id, file_path)
);

CREATE TABLE IF NOT EXISTS ast_chunks (
    vector_id     TEXT PRIMARY KEY,
    repo_id       TEXT NOT NULL,
    file_path     TEXT NOT NULL,
    symbol_name   TEXT NOT NULL,
    symbol_type   TEXT NOT NULL,
    content_hash  TEXT NOT NULL,
    start_line    INTEGER NOT NULL,
    end_line      INTEGER NOT NULL,
    FOREIGN KEY (repo_id, file_path) REFERENCES files(repo_id, file_path) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunks_repo_file ON ast_chunks(repo_id, file_path);
CREATE INDEX IF NOT EXISTS idx_chunks_hash ON ast_chunks(content_hash);
"""


def resolve_db_path(db_path: str | Path, base_dir: Path | None = None) -> Path:
    target = Path(db_path).resolve()
    if base_dir is not None:
        root = base_dir.resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"Database path escapes base directory: {target}")
    return target


def open_runtime_sqlite(
    db_path: str | Path = "data/index_state.db",
    *,
    base_dir: Path | None = None,
    timeout: float = 10.0,
    busy_timeout_ms: int = 5000,
) -> sqlite3.Connection:
    """Create parent dirs and DB at runtime, apply WAL/FK pragmas, and ensure schema."""
    path = resolve_db_path(db_path, base_dir=base_dir)
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(
        str(path),
        timeout=timeout,
        check_same_thread=False,
        isolation_level="DEFERRED",
    )
    conn.row_factory = sqlite3.Row

    # Apply per-connection pragmas; WAL persists on disk once set.
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute(f"PRAGMA busy_timeout = {int(busy_timeout_ms)};")
    conn.execute("PRAGMA temp_store = MEMORY;")

    conn.executescript(SCHEMA_SQL)
    conn.execute(
        """
        INSERT INTO schema_meta (key, value)
        VALUES ('schema_version', ?)
        ON CONFLICT(key) DO NOTHING
        """,
        (str(SCHEMA_VERSION),),
    )
    conn.commit()
    return conn
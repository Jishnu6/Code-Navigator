from __future__ import annotations

import math
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Protocol, Sequence
from urllib.parse import urlparse

from .ast_chunker import (
    ASTChunk,
    TreeSitterASTChunker,
    collect_repo_files,
    is_probably_binary,
    normalize_rel_path,
    sha256_bytes,
)
from .db_runtime import open_runtime_sqlite

DEFAULT_STATE_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "index_state.db"


class VectorStoreAdapter(Protocol):
    def upsert(self, chunks: Sequence[ASTChunk], namespace: str) -> None:
        ...

    def delete(self, vector_ids: Sequence[str], namespace: str) -> None:
        ...

    def delete_namespace(self, namespace: str) -> None:
        ...


@dataclass
class IndexSyncReport:
    repo_id: str
    mode: str
    elapsed_ms: float
    files_scanned: int = 0
    files_added: int = 0
    files_modified: int = 0
    files_unchanged: int = 0
    files_deleted: int = 0
    chunks_total: int = 0
    chunks_added: int = 0
    chunks_reused: int = 0
    chunks_deleted: int = 0
    chunks_embedded: int = 0
    parser_stats: dict[str, int] = field(default_factory=dict)

    @property
    def skipped_file_ratio(self) -> float:
        denom = self.files_added + self.files_modified + self.files_unchanged
        if denom == 0:
            return 0.0
        return round(self.files_unchanged / denom, 4)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["skipped_file_ratio"] = self.skipped_file_ratio
        return payload


class PineconeVectorStoreAdapter:
    """Adapter that writes LlamaIndex-compatible TextNodes into Pinecone."""

    def __init__(
        self,
        pinecone_index: Any,
        embed_model: Any,
        batch_size: int = 64,
    ) -> None:
        self.pinecone_index = pinecone_index
        self.embed_model = embed_model
        self.batch_size = max(1, batch_size)

    def _get_store(self, namespace: str):
        from llama_index.vector_stores.pinecone import PineconeVectorStore

        return PineconeVectorStore(pinecone_index=self.pinecone_index, namespace=namespace)

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        if hasattr(self.embed_model, "get_text_embedding_batch"):
            return self.embed_model.get_text_embedding_batch(texts)
        return [self.embed_model.get_text_embedding(t) for t in texts]

    def upsert(self, chunks: Sequence[ASTChunk], namespace: str) -> None:
        if not chunks:
            return
        from llama_index.core.schema import TextNode

        store = self._get_store(namespace)
        for i in range(0, len(chunks), self.batch_size):
            batch = chunks[i:i + self.batch_size]
            texts = [c.embedding_text for c in batch]
            embeddings = self._embed_batch(texts)
            nodes: list[TextNode] = []
            for chunk, embedding in zip(batch, embeddings):
                node = TextNode(
                    id_=chunk.vector_id,
                    text=chunk.embedding_text,
                    metadata=chunk.to_metadata(),
                    embedding=embedding,
                    excluded_embed_metadata_keys=["content_hash", "repo_id", "parser_backend"],
                    excluded_llm_metadata_keys=["content_hash", "repo_id", "parser_backend"],
                )
                nodes.append(node)
            store.add(nodes)

    def delete(self, vector_ids: Sequence[str], namespace: str) -> None:
        if not vector_ids:
            return
        ids_list = list(vector_ids)
        for i in range(0, len(ids_list), 500):
            chunk_ids = ids_list[i:i + 500]
            self.pinecone_index.delete(ids=chunk_ids, namespace=namespace)

    def delete_namespace(self, namespace: str) -> None:
        self.pinecone_index.delete(delete_all=True, namespace=namespace)


class InMemoryVectorStoreAdapter:
    """In-memory vector store for deterministic local indexing, testing, and benchmarking."""

    def __init__(self, embed_fn: Callable[[list[str]], list[list[float]]]) -> None:
        self.embed_fn = embed_fn
        self.namespaces: dict[str, dict[str, tuple[ASTChunk, list[float]]]] = {}
        self.total_upserts = 0
        self.total_deletes = 0

    def upsert(self, chunks: Sequence[ASTChunk], namespace: str) -> None:
        if not chunks:
            return
        bucket = self.namespaces.setdefault(namespace, {})
        embeddings = self.embed_fn([c.embedding_text for c in chunks])
        for chunk, emb in zip(chunks, embeddings):
            bucket[chunk.vector_id] = (chunk, emb)
        self.total_upserts += len(chunks)

    def delete(self, vector_ids: Sequence[str], namespace: str) -> None:
        bucket = self.namespaces.get(namespace)
        if not bucket:
            return
        for vid in vector_ids:
            if vid in bucket:
                del bucket[vid]
                self.total_deletes += 1

    def delete_namespace(self, namespace: str) -> None:
        self.namespaces.pop(namespace, None)

    def search(self, query_vec: list[float], namespace: str, top_k: int = 5) -> list[tuple[ASTChunk, float]]:
        bucket = self.namespaces.get(namespace, {})
        if not bucket:
            return []
        q_norm = math.sqrt(sum(v * v for v in query_vec)) or 1.0
        scored: list[tuple[ASTChunk, float]] = []
        for chunk, vec in bucket.values():
            dot = sum(a * b for a, b in zip(query_vec, vec))
            v_norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            scored.append((chunk, dot / (q_norm * v_norm)))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


def _load_existing_files(conn: sqlite3.Connection, repo_id: str) -> dict[str, str]:
    rows = conn.execute(
        "SELECT file_path, file_hash FROM files WHERE repo_id = ?",
        (repo_id,),
    ).fetchall()
    return {row["file_path"]: row["file_hash"] for row in rows}


def _load_existing_chunks_for_file(
    conn: sqlite3.Connection,
    repo_id: str,
    file_path: str,
) -> dict[str, dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT vector_id, symbol_name, symbol_type, content_hash, start_line, end_line
        FROM ast_chunks
        WHERE repo_id = ? AND file_path = ?
        """,
        (repo_id, file_path),
    ).fetchall()
    return {row["vector_id"]: dict(row) for row in rows}


def _load_chunk_ids_for_file(
    conn: sqlite3.Connection,
    repo_id: str,
    file_path: str,
) -> list[str]:
    rows = conn.execute(
        "SELECT vector_id FROM ast_chunks WHERE repo_id = ? AND file_path = ?",
        (repo_id, file_path),
    ).fetchall()
    return [row["vector_id"] for row in rows]


def delete_repo_state(conn: sqlite3.Connection, repo_id: str) -> int:
    """Remove all tracked file and chunk rows for a repository (cascades via FK)."""
    cur = conn.execute("DELETE FROM files WHERE repo_id = ?", (repo_id,))
    conn.commit()
    return cur.rowcount


def get_repo_index_stats(conn: sqlite3.Connection, repo_id: str) -> dict[str, Any]:
    file_row = conn.execute(
        "SELECT COUNT(*) AS file_count, MAX(last_indexed) AS last_indexed FROM files WHERE repo_id = ?",
        (repo_id,),
    ).fetchone()
    chunk_row = conn.execute(
        "SELECT COUNT(*) AS chunk_count FROM ast_chunks WHERE repo_id = ?",
        (repo_id,),
    ).fetchone()
    symbol_rows = conn.execute(
        """
        SELECT symbol_type, COUNT(*) AS count
        FROM ast_chunks
        WHERE repo_id = ?
        GROUP BY symbol_type
        ORDER BY count DESC
        """,
        (repo_id,),
    ).fetchall()
    return {
        "repo_id": repo_id,
        "indexed_files": int(file_row["file_count"] or 0),
        "indexed_chunks": int(chunk_row["chunk_count"] or 0),
        "last_indexed": file_row["last_indexed"],
        "symbol_types": {r["symbol_type"]: int(r["count"]) for r in symbol_rows},
    }


_SAFE_GH_SEGMENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
DEFAULT_CLONE_TIMEOUT_SECONDS = 120


def validate_github_repo_url(repo_url: str) -> str:
    """Validate and normalize a public HTTPS GitHub repository URL."""
    raw = (repo_url or "").strip()
    if not raw:
        raise ValueError("Repository URL cannot be empty.")

    parsed = urlparse(raw)
    if parsed.scheme.lower() != "https":
        raise ValueError("Only HTTPS GitHub repository URLs are allowed.")
    if parsed.hostname is None or parsed.hostname.lower() != "github.com":
        raise ValueError("Only github.com repository URLs are allowed.")
    if parsed.username or parsed.password or parsed.port is not None:
        raise ValueError("Repository URL must not contain credentials or a custom port.")
    if parsed.query or parsed.fragment:
        raise ValueError("Repository URL must not contain query parameters or fragments.")

    segments = [seg for seg in parsed.path.split("/") if seg]
    if len(segments) != 2:
        raise ValueError("Expected URL format: https://github.com/<owner>/<repo>")

    owner, repo = segments
    repo_clean = repo[:-4] if repo.endswith(".git") else repo
    if not _SAFE_GH_SEGMENT.match(owner) or not _SAFE_GH_SEGMENT.match(repo_clean):
        raise ValueError("Repository owner or name contains unsupported characters.")
    if ".." in owner or ".." in repo_clean:
        raise ValueError("Repository URL must not contain path traversal segments.")

    return f"https://github.com/{owner}/{repo_clean}.git"


def git_clone_repo(
    repo_url: str,
    dest_dir: str | Path,
    *,
    depth: int = 1,
    timeout_seconds: int = DEFAULT_CLONE_TIMEOUT_SECONDS,
) -> str:
    """Safely shallow-clone a validated GitHub HTTPS URL with hooks disabled and a timeout."""
    normalized_url = validate_github_repo_url(repo_url)
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    subprocess.run(
        [
            "git",
            "-c",
            "core.hooksPath=/dev/null",
            "clone",
            "--depth",
            str(max(1, int(depth))),
            "--single-branch",
            "--",
            normalized_url,
            str(dest_dir),
        ],
        check=True,
        timeout=timeout_seconds,
        env=env,
        capture_output=True,
        text=True,
    )
    return normalized_url


def make_repo_namespace(repo_url: str, style: str = "owner_repo") -> str:
    clean = repo_url.rstrip("/").removesuffix(".git")
    parts = clean.split("/")
    if style == "owner_repo" and len(parts) >= 2:
        return f"{parts[-2]}_{parts[-1]}".replace("-", "_").replace(".", "_").lower()
    return parts[-1]


class IncrementalASTIndexer:
    """Synchronizes a repository directory with SQLite state + vector store using SHA-256 diffs."""

    def __init__(
        self,
        vector_store: VectorStoreAdapter,
        *,
        db_path: str | Path = DEFAULT_STATE_DB_PATH,
        chunker: Optional[TreeSitterASTChunker] = None,
        conn: Optional[sqlite3.Connection] = None,
    ) -> None:
        self.vector_store = vector_store
        self.chunker = chunker or TreeSitterASTChunker()
        self._owns_conn = conn is None
        self.conn = conn if conn is not None else open_runtime_sqlite(db_path)

    def close(self) -> None:
        if self._owns_conn:
            self.conn.close()

    def __enter__(self) -> "IncrementalASTIndexer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def sync_directory(
        self,
        repo_dir: str | Path,
        repo_id: str,
        *,
        force_full: bool = False,
    ) -> IndexSyncReport:
        t0 = time.perf_counter()
        root = Path(repo_dir).resolve()
        mode = "full" if force_full else "incremental"
        report = IndexSyncReport(repo_id=repo_id, mode=mode, elapsed_ms=0.0)

        if force_full:
            self.vector_store.delete_namespace(repo_id)
            delete_repo_state(self.conn, repo_id)

        existing_files = _load_existing_files(self.conn, repo_id)
        current_paths: dict[str, tuple[Path, str]] = {}

        for abs_path in collect_repo_files(root):
            try:
                raw_bytes = abs_path.read_bytes()
            except OSError:
                continue
            if is_probably_binary(raw_bytes):
                continue
            rel_path = normalize_rel_path(abs_path.relative_to(root))
            file_hash = sha256_bytes(raw_bytes)
            current_paths[rel_path] = (abs_path, file_hash)

        report.files_scanned = len(current_paths)

        # 1. Handle deleted files
        deleted_files = sorted(set(existing_files.keys()) - set(current_paths.keys()))
        vector_ids_to_delete: list[str] = []
        for rel_path in deleted_files:
            vector_ids_to_delete.extend(_load_chunk_ids_for_file(self.conn, repo_id, rel_path))

        if vector_ids_to_delete:
            self.vector_store.delete(vector_ids_to_delete, namespace=repo_id)
            report.chunks_deleted += len(vector_ids_to_delete)

        for rel_path in deleted_files:
            self.conn.execute(
                "DELETE FROM files WHERE repo_id = ? AND file_path = ?",
                (repo_id, rel_path),
            )
            report.files_deleted += 1

        # 2. Handle added, modified, and unchanged files
        chunks_to_upsert: list[ASTChunk] = []
        obsolete_chunk_ids: list[str] = []
        pending_file_updates: list[tuple[str, str, list[ASTChunk], dict[str, dict[str, Any]]]] = []

        for rel_path in sorted(current_paths.keys()):
            abs_path, file_hash = current_paths[rel_path]
            prev_hash = existing_files.get(rel_path)

            if prev_hash is not None and prev_hash == file_hash:
                report.files_unchanged += 1
                existing_chunk_count = self.conn.execute(
                    "SELECT COUNT(*) AS c FROM ast_chunks WHERE repo_id = ? AND file_path = ?",
                    (repo_id, rel_path),
                ).fetchone()["c"]
                report.chunks_reused += int(existing_chunk_count)
                continue

            if prev_hash is None:
                report.files_added += 1
                old_chunks: dict[str, dict[str, Any]] = {}
            else:
                report.files_modified += 1
                old_chunks = _load_existing_chunks_for_file(self.conn, repo_id, rel_path)

            new_chunks = self.chunker.chunk_file(abs_path, repo_root=root, repo_id=repo_id)
            if new_chunks:
                backend = new_chunks[0].parser_backend
                report.parser_stats[backend] = report.parser_stats.get(backend, 0) + 1

            new_chunk_ids = {c.vector_id for c in new_chunks}
            old_chunk_ids = set(old_chunks.keys())

            removed_ids = sorted(old_chunk_ids - new_chunk_ids)
            if removed_ids:
                obsolete_chunk_ids.extend(removed_ids)

            for chunk in new_chunks:
                if chunk.vector_id in old_chunks:
                    report.chunks_reused += 1
                else:
                    chunks_to_upsert.append(chunk)
                    report.chunks_added += 1

            pending_file_updates.append((rel_path, file_hash, new_chunks, old_chunks))

        # 3. Apply vector store mutations first (so SQLite commits only after vector writes succeed)
        if obsolete_chunk_ids:
            self.vector_store.delete(obsolete_chunk_ids, namespace=repo_id)
            report.chunks_deleted += len(obsolete_chunk_ids)

        if chunks_to_upsert:
            self.vector_store.upsert(chunks_to_upsert, namespace=repo_id)
            report.chunks_embedded = len(chunks_to_upsert)

        # 4. Commit SQLite state atomically
        for rel_path, file_hash, new_chunks, old_chunks in pending_file_updates:
            self.conn.execute(
                """
                INSERT INTO files (repo_id, file_path, file_hash, last_indexed)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(repo_id, file_path) DO UPDATE SET
                    file_hash = excluded.file_hash,
                    last_indexed = CURRENT_TIMESTAMP
                """,
                (repo_id, rel_path, file_hash),
            )
            new_chunk_ids = {c.vector_id for c in new_chunks}
            removed_ids = set(old_chunks.keys()) - new_chunk_ids
            for rid in removed_ids:
                self.conn.execute(
                    "DELETE FROM ast_chunks WHERE vector_id = ?",
                    (rid,),
                )
            for chunk in new_chunks:
                self.conn.execute(
                    """
                    INSERT INTO ast_chunks (
                        vector_id, repo_id, file_path, symbol_name,
                        symbol_type, content_hash, start_line, end_line
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(vector_id) DO UPDATE SET
                        start_line = excluded.start_line,
                        end_line = excluded.end_line,
                        symbol_name = excluded.symbol_name,
                        symbol_type = excluded.symbol_type,
                        content_hash = excluded.content_hash
                    """,
                    (
                        chunk.vector_id,
                        chunk.repo_id,
                        chunk.file_path,
                        chunk.symbol_name,
                        chunk.symbol_type,
                        chunk.content_hash,
                        chunk.start_line,
                        chunk.end_line,
                    ),
                )

        self.conn.commit()

        total_row = self.conn.execute(
            "SELECT COUNT(*) AS c FROM ast_chunks WHERE repo_id = ?",
            (repo_id,),
        ).fetchone()
        report.chunks_total = int(total_row["c"])
        report.elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return report

    def sync_github_repo(
        self,
        repo_url: str,
        repo_id: Optional[str] = None,
        *,
        namespace_style: str = "owner_repo",
        force_full: bool = False,
        depth: int = 1,
        timeout_seconds: int = DEFAULT_CLONE_TIMEOUT_SECONDS,
    ) -> IndexSyncReport:
        normalized_url = validate_github_repo_url(repo_url)
        assigned_id = repo_id or make_repo_namespace(normalized_url, style=namespace_style)
        tmp_dir = tempfile.mkdtemp(prefix="code_nav_")
        try:
            git_clone_repo(normalized_url, tmp_dir, depth=depth, timeout_seconds=timeout_seconds)
            return self.sync_directory(tmp_dir, assigned_id, force_full=force_full)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

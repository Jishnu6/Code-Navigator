import json
import os
import re
import shutil
import subprocess
import tempfile
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from pinecone import Pinecone

from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.gemini import Gemini
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.chat_engine import CondensePlusContextChatEngine

from Indexer import (
    DEFAULT_CLONE_TIMEOUT_SECONDS,
    DEFAULT_STATE_DB_PATH,
    IncrementalASTIndexer,
    PineconeVectorStoreAdapter,
    delete_repo_state,
    get_repo_index_stats,
    git_clone_repo,
    make_repo_namespace,
    open_runtime_sqlite,
    validate_github_repo_url,
)

load_dotenv()

app = FastAPI(title="Code Navigator")

DEFAULT_ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://localhost:3000",
    "http://localhost",
    "http://127.0.0.1:5173",
]
raw_origins = os.getenv("ALLOWED_ORIGINS", "")
allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()] or DEFAULT_ALLOWED_ORIGINS

# Configure CORS for React frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

system_prompt = (
    "You are an expert AI Cloud Code Navigator. "
    "Do not use markdown. Instead, format all responses using plain text sections "
    "with clear headings, bold text for file names, and standard HTML tags for code snippets."
)
# Initialize Pinecone Client
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "code-navigator")

# Initialize LlamaIndex LLM & Embeddings
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
llm = Gemini(
    model="models/gemini-3.7-flash", 
    api_key=os.getenv("GEMINI_API_KEY"), 
    system_prompt=system_prompt
)


# Pydantic Schemas
class Message(BaseModel):
    role: str  # 'user' or 'assistant'
    content: str


class QueryRequest(BaseModel):
    namespace: str
    prompt: str
    history: Optional[List[Message]] = []


class IngestRequest(BaseModel):
    repo_url: str
    force_full: bool = False


INDEX_STATE_DB_PATH = os.getenv("INDEX_STATE_DB_PATH", str(DEFAULT_STATE_DB_PATH))
CLONE_TIMEOUT_SECONDS = int(os.getenv("CLONE_TIMEOUT_SECONDS", str(DEFAULT_CLONE_TIMEOUT_SECONDS)))
_NAMESPACE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def _validate_namespace(namespace: str) -> str:
    clean = (namespace or "").strip()
    if not _NAMESPACE_RE.match(clean):
        raise HTTPException(status_code=400, detail="Invalid project namespace.")
    return clean


def _build_indexer(pinecone_index) -> IncrementalASTIndexer:
    adapter = PineconeVectorStoreAdapter(pinecone_index=pinecone_index, embed_model=embed_model)
    return IncrementalASTIndexer(vector_store=adapter, db_path=INDEX_STATE_DB_PATH)


@app.get("/api/health")
def health_check():
    return {"status": "ok"}


# 1. Fetch Indexed Namespaces (Projects) safely
@app.get("/api/projects")
def list_projects():
    try:
        pinecone_index = pc.Index(INDEX_NAME)
        stats = pinecone_index.describe_index_stats()
        namespaces = list(stats.namespaces.keys()) if stats.namespaces else []
        return {"projects": namespaces}
    except Exception as e:
        # Prevents 500 crash if index is not created yet or empty
        print(f"[Warning] Could not fetch stats from Pinecone: {str(e)}")
        return {"projects": []}


def _sync_github_repo(repo_url: str, *, force_full: bool) -> tuple[str, dict]:
    try:
        normalized_url = validate_github_repo_url(repo_url)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    repo_name = make_repo_namespace(normalized_url, style="owner_repo")
    repo_dir = tempfile.mkdtemp(prefix="code_nav_")
    try:
        git_clone_repo(normalized_url, repo_dir, depth=1, timeout_seconds=CLONE_TIMEOUT_SECONDS)
        pinecone_index = pc.Index(INDEX_NAME)
        with _build_indexer(pinecone_index) as indexer:
            report = indexer.sync_directory(
                repo_dir,
                repo_name,
                force_full=force_full,
            )
        return repo_name, report.to_dict()
    except subprocess.TimeoutExpired:
        raise HTTPException(
            status_code=504,
            detail=f"Repository clone timed out after {CLONE_TIMEOUT_SECONDS}s.",
        )
    except subprocess.CalledProcessError as e:
        detail = (e.stderr or str(e)).strip()
        raise HTTPException(status_code=400, detail=f"Git clone failed: {detail}")
    finally:
        shutil.rmtree(repo_dir, ignore_errors=True)


# 2. Ingest GitHub Repository (Tree-sitter AST Chunking + SHA-256 Incremental Indexing)
@app.post("/api/ingest")
def ingest_repo(request: IngestRequest):
    try:
        repo_name, sync_stats = _sync_github_repo(request.repo_url, force_full=request.force_full)
        return {
            "success": True,
            "namespace": repo_name,
            "sync_stats": sync_stats,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


@app.get("/api/projects/{namespace}/stats")
def project_index_stats(namespace: str):
    ns = _validate_namespace(namespace)
    conn = open_runtime_sqlite(INDEX_STATE_DB_PATH)
    try:
        return get_repo_index_stats(conn, ns)
    finally:
        conn.close()


@app.delete("/api/projects/{namespace}")
def delete_project(namespace: str):
    ns = _validate_namespace(namespace)
    try:
        pinecone_index = pc.Index(INDEX_NAME)
        # Delete all vectors in the specific namespace
        pinecone_index.delete(delete_all=True, namespace=ns)
        conn = open_runtime_sqlite(INDEX_STATE_DB_PATH)
        try:
            delete_repo_state(conn, ns)
        finally:
            conn.close()
        return {"success": True, "message": f"Successfully deleted {ns}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete project: {str(e)}")


@app.post("/api/reindex")
def reindex_repo(request: IngestRequest):
    try:
        repo_name, sync_stats = _sync_github_repo(request.repo_url, force_full=request.force_full)
        return {
            "success": True,
            "namespace": repo_name,
            "message": f"Successfully re-indexed {repo_name}",
            "sync_stats": sync_stats,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Re-indexing failed: {str(e)}")


# 3. Conversational Query Endpoint
@app.post("/api/query")
def query_codebase(request: QueryRequest):
    ns = _validate_namespace(request.namespace)
    try:
        pinecone_index = pc.Index(INDEX_NAME)
        vector_store = PineconeVectorStore(
            pinecone_index=pinecone_index,
            namespace=ns
        )

        # Reconstruct vector index from namespace
        index = VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            embed_model=embed_model
        )

        # Convert React chat history format to LlamaIndex ChatMessage format
        chat_history = []
        if request.history:
            for msg in request.history:
                role = MessageRole.USER if msg.role == "user" else MessageRole.ASSISTANT
                chat_history.append(ChatMessage(role=role, content=msg.content))

        # Build Chat Engine with Context Retrieval
        retriever = index.as_retriever(similarity_top_k=5)
        chat_engine = CondensePlusContextChatEngine.from_defaults(
            retriever=retriever,
            llm=llm,
            chat_history=chat_history
        )

        # Generate response with past conversation context
        response = chat_engine.chat(request.prompt)

        # Extract source citations
        sources = []
        if hasattr(response, "source_nodes"):
            for node in response.source_nodes:
                file_path = (
                    node.node.metadata.get("file_path")
                    or node.node.metadata.get("file_name")
                )
                if file_path and file_path not in sources:
                    sources.append(file_path)

        return {
            "answer": str(response),
            "sources": sources
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


# 4. Streaming Conversational Query Endpoint
@app.post("/api/query/stream")
def query_codebase_stream(request: QueryRequest):
    ns = _validate_namespace(request.namespace)
    try:
        pinecone_index = pc.Index(INDEX_NAME)
        vector_store = PineconeVectorStore(
            pinecone_index=pinecone_index,
            namespace=ns
        )

        index = VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            embed_model=embed_model
        )

        # Convert React chat history format to LlamaIndex ChatMessage format
        chat_history = []
        if request.history:
            recent_history = request.history[-10:]
            for msg in request.history:
                role = MessageRole.USER if msg.role == "user" else MessageRole.ASSISTANT
                chat_history.append(ChatMessage(role=role, content=msg.content))

        # Build Chat Engine
        retriever = index.as_retriever(similarity_top_k=5)
        chat_engine = CondensePlusContextChatEngine.from_defaults(
            retriever=retriever,
            llm=llm,
            chat_history=chat_history
        )

        # Execute streaming chat response
        streaming_response = chat_engine.stream_chat(request.prompt)

        def event_generator():
            # 1. Stream answer tokens chunk-by-chunk
            for token in streaming_response.response_gen:
                yield f"data: {json.dumps({'token': token})}\n\n"

            # 2. Extract source file citations after response generation completes
            sources = []
            if hasattr(streaming_response, "source_nodes"):
                for node in streaming_response.source_nodes:
                    file_path = (
                        node.node.metadata.get("file_path")
                        or node.node.metadata.get("file_name")
                    )
                    if file_path and file_path not in sources:
                        sources.append(file_path)

            # 3. Send final sources event & stream termination signal
            yield f"data: {json.dumps({'sources': sources})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Streaming query failed: {str(e)}")
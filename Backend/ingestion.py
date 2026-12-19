import os
import sys
import shutil
import tempfile
from dotenv import load_dotenv
from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from pinecone import Pinecone, ServerlessSpec

from Indexer import (
    DEFAULT_STATE_DB_PATH,
    IncrementalASTIndexer,
    PineconeVectorStoreAdapter,
    git_clone_repo,
    make_repo_namespace,
)

# --- API KEYS ---
load_dotenv()
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

if not PINECONE_API_KEY:
    print("❌ Error: PINECONE_API_KEY is missing. Please set it in your environment or .env file.")
    sys.exit(1)

# Configuration settings
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50

Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
Settings.chunk_size = CHUNK_SIZE
Settings.chunk_overlap = CHUNK_OVERLAP

ANY_LANGUAGE_EXTENSIONS = [
    ".c", ".h", ".cpp", ".hpp", ".cc", ".cxx", ".rs", ".go", ".swift", ".kt", ".kts", ".java", ".cs", ".m", ".mm",
    ".py", ".js", ".jsx", ".ts", ".tsx", ".rb", ".php", ".lua", ".pl", ".sh", ".bash", ".zsh", ".ps1", ".r", ".jl", ".dart",
    ".html", ".css", ".scss", ".sass", ".json", ".yaml", ".yml", ".toml", ".xml", ".sql", ".graphql", ".md", ".rst",
    ".dockerfile", "Dockerfile", ".env.example", ".gitignore", ".cmake"
]

def ingest_github_repo(repo_url: str, *, force_full: bool = False, db_path: str | None = None):
    clean_name = make_repo_namespace(repo_url, style="owner_repo")

    print(f"[*] Target Repository: {repo_url}")
    print(f"[*] Assigned Pinecone Namespace: {clean_name}")

    tmp_dir = tempfile.mkdtemp(prefix="code_nav_")
    try:
        print("[*] Cloning repository (shallow copy)...")
        git_clone_repo(repo_url, tmp_dir, depth=1)

        print("[*] Connecting to Pinecone Cloud...")
        pc = Pinecone(api_key=PINECONE_API_KEY)

        index_name = os.getenv("PINECONE_INDEX_NAME", "code-navigator")
        existing_indexes = [idx["name"] for idx in pc.list_indexes()]

        if index_name not in existing_indexes:
            print(f"[*] Index '{index_name}' not found. Creating serverless index...")
            pc.create_index(
                name=index_name,
                dimension=384,  # bge-small-en-v1.5 dimension
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1")
            )

        pinecone_index = pc.Index(index_name)
        adapter = PineconeVectorStoreAdapter(
            pinecone_index=pinecone_index,
            embed_model=Settings.embed_model,
        )
        state_db = db_path or os.getenv("INDEX_STATE_DB_PATH", str(DEFAULT_STATE_DB_PATH))

        print("[*] Running Tree-sitter AST chunking + SHA-256 incremental indexing...")
        with IncrementalASTIndexer(vector_store=adapter, db_path=state_db) as indexer:
            report = indexer.sync_directory(tmp_dir, clean_name, force_full=force_full)

        print(
            f"[SUCCESS] Repository '{clean_name}' synced in {report.elapsed_ms:.1f}ms "
            f"(added={report.files_added}, modified={report.files_modified}, "
            f"unchanged={report.files_unchanged}, deleted={report.files_deleted}, "
            f"chunks_embedded={report.chunks_embedded}, chunks_reused={report.chunks_reused})"
        )
        return clean_name

    finally:
        print("[*] Cleaning up temporary workspace files...")
        shutil.rmtree(tmp_dir, ignore_errors=True)

if __name__ == "__main__":
    sample_url = "https://github.com/DaveGamble/cJSON"
    ingest_github_repo(sample_url)
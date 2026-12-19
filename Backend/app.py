import os
import streamlit as st
from llama_index.core import Settings, VectorStoreIndex
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq
from pinecone import Pinecone, ServerlessSpec
from ingestion import ingest_github_repo 

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Cloud Code Navigator", page_icon="☁️", layout="wide")

# --- API KEYS VALIDATION ---
GROQ_API_KEY = os.environ.get("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY", None)
PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY") or st.secrets.get("PINECONE_API_KEY", None)

if not GROQ_API_KEY or not PINECONE_API_KEY:
    st.error("❌ Missing API keys! Please configure `GROQ_API_KEY` and `PINECONE_API_KEY` in environment variables or Streamlit secrets.")
    st.stop()

# 1. Configure Cloud LLM & Chunking Defaults
Settings.llm = Groq(model="openai/gpt-oss-120b", api_key=GROQ_API_KEY)
Settings.chunk_size = 512
Settings.chunk_overlap = 50

# 2. Keep Embeddings local to prevent RAM crashes
@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

Settings.embed_model = load_embedding_model()

st.title("☁️ Cloud Code Navigator")
st.markdown("Query any public GitHub repository instantly using Groq & Pinecone.")

# --- INITIALIZE PINECONE WITH AUTOMATIC INDEX CHECK ---
@st.cache_resource
def init_pinecone():
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index_name = "code-navigator"
    existing_indexes = [idx["name"] for idx in pc.list_indexes()]
    
    if index_name not in existing_indexes:
        pc.create_index(
            name=index_name,
            dimension=384,  # bge-small-en-v1.5 dimension
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
    return pc

pc = init_pinecone()
pinecone_index = pc.Index("code-navigator")

# ==========================================
# --- SIDEBAR: DYNAMIC GITHUB INGESTION ---
# ==========================================
st.sidebar.header("📁 Project Management")

repo_url = st.sidebar.text_input("GitHub Repo URL", placeholder="https://github.com/tiangolo/fastapi")

col1, col2 = st.sidebar.columns(2)

with col1:
    if st.button("🚀 Ingest / Load"):
        if repo_url:
            with st.spinner("Cloning, embedding, and uploading to Pinecone..."):
                try:
                    collection_name = ingest_github_repo(repo_url)
                    st.sidebar.success(f"Successfully uploaded: `{collection_name}`")
                    st.rerun()
                except Exception as e:
                    st.sidebar.error(f"Error during ingestion: {e}")
        else:
            st.sidebar.warning("Please enter a valid GitHub repository URL.")

with col2:
    if st.button("🔄 Re-Sync"):
        if repo_url:
            with st.spinner("Re-syncing and updating repository index..."):
                try:
                    collection_name = ingest_github_repo(repo_url)
                    st.sidebar.success(f"Repository `{collection_name}` re-synced successfully!")
                    st.rerun()
                except Exception as e:
                    st.sidebar.error(f"Error during re-sync: {e}")
        else:
            st.sidebar.warning("Please enter a repository URL to re-sync.")

# Fetch namespaces from Pinecone
try:
    stats = pinecone_index.describe_index_stats()
    collections = list(stats.get("namespaces", {}).keys())
except Exception as e:
    collections = []
    st.sidebar.error("Could not connect to Pinecone.")

st.sidebar.markdown("---")
selected_collection = st.sidebar.selectbox(
    "Select Active Project", 
    collections if collections else ["No projects indexed yet"]
)

# --- SESSION STATE MANAGEMENT WITH RERUN FIX ---
if "current_project" not in st.session_state:
    st.session_state.current_project = selected_collection

if st.session_state.current_project != selected_collection:
    st.session_state.current_project = selected_collection
    st.session_state.messages = []  # Clear old chat history
    st.rerun()  # Forces immediate application refresh

# ==============================
# --- MAIN CHAT INTERFACE ---
# ==============================
if selected_collection and selected_collection != "No projects indexed yet":
    st.subheader(f"💬 Active Codebase: `{selected_collection}`")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question about this codebase..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Groq is reasoning over Pinecone vectors..."):
                try:
                    vector_store = PineconeVectorStore(pinecone_index=pinecone_index, namespace=selected_collection)
                    index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
                    query_engine = index.as_query_engine(similarity_top_k=5)
                    
                    response = query_engine.query(prompt)
                    
                    answer_text = str(response)
                    sources = set()
                    
                    if hasattr(response, "source_nodes"):
                        for node in response.source_nodes:
                            file_path = node.metadata.get("file_path") or node.metadata.get("file_name")
                            if file_path:
                                sources.add(file_path)
                    
                    if sources:
                        answer_text += "\n\n**Source Files Referenced:**\n" + "\n".join([f"- `{s}`" for s in sources])
                    
                    st.markdown(answer_text)
                    st.session_state.messages.append({"role": "assistant", "content": answer_text})
                
                except Exception as e:
                    error_msg = f"An error occurred while querying: {e}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})
else:
    st.info("👈 Enter a public GitHub repository URL in the sidebar and click **🚀 Ingest / Load** to begin!")
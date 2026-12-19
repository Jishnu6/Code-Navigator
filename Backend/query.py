import os
import sys
from dotenv import load_dotenv
from pinecone import Pinecone
from llama_index.core import Settings, VectorStoreIndex
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq

# 1. Securely load API keys from the .env file
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

if not GROQ_API_KEY or not PINECONE_API_KEY:
    print("❌ Error: Missing API keys. Please check your .env file or environment variables.")
    sys.exit(1)

def get_query_engine(repo_url: str):
    """
    Connects to the cloud Pinecone index for a given repository 
    and returns a ready-to-use LlamaIndex query engine powered by Groq.
    """
    clean_url = repo_url.rstrip("/").removesuffix(".git")
    parts = clean_url.split("/")
    namespace = f"{parts[-2]}_{parts[-1]}".replace("-", "_").replace(".", "_").lower()

    print(f"☁️ Connecting to Pinecone namespace: {namespace}")

    # Configure Cloud Models with uniform chunk settings
    Settings.llm = Groq(model="openai/gpt-oss-120b", api_key=GROQ_API_KEY)
    Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
    Settings.chunk_size = 512
    Settings.chunk_overlap = 50

    # Load Pinecone Client
    try:
        pc = Pinecone(api_key=PINECONE_API_KEY)
        pinecone_index = pc.Index("code-navigator")
    except Exception as e:
        print(f"❌ Error connecting to Pinecone: {e}")
        sys.exit(1)

    # Reconstruct Vector Store Index from Cloud
    vector_store = PineconeVectorStore(pinecone_index=pinecone_index, namespace=namespace)
    index = VectorStoreIndex.from_vector_store(vector_store=vector_store)

    # Create and return the query engine
    query_engine = index.as_query_engine(similarity_top_k=5)
    return query_engine

if __name__ == "__main__":
    target_repo = "https://github.com/DaveGamble/cJSON"
    
    engine = get_query_engine(target_repo)
    
    print("\n🔍 Cloud Code Navigator CLI Initialized!")
    print("Type your questions about the codebase below (type 'exit' to quit).\n")

    while True:
        try:
            user_query = input("Ask a question about the code: ")
            if user_query.lower() in ["exit", "quit"]:
                break
            if not user_query.strip():
                continue

            print("\n⏳ Groq is reasoning over Pinecone vectors...")
            response = engine.query(user_query)
            
            print(f"\n💡 Answer:\n{response}")
            
            sources = set()
            if hasattr(response, "source_nodes"):
                for node in response.source_nodes:
                    file_path = node.metadata.get("file_path") or node.metadata.get("file_name")
                    if file_path:
                        sources.add(file_path)
            
            if sources:
                print("\n📂 Source Files Referenced:")
                for s in sources:
                    print(f"  - {s}")
                    
            print("-" * 60 + "\n")

        except KeyboardInterrupt:
            break
import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

# ✅ SAME persistent path (VERY IMPORTANT)
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(name="resume")

def search_resume(query):
    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=3
    )

    return results["documents"][0]
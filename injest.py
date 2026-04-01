import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

# ✅ NEW WAY (auto persistent)
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(name="resume")

with open("data/resume.txt", "r", encoding="utf-8") as f:
    resume = f.read()

chunks = resume.split("\n\n")
embeddings = model.encode(chunks).tolist()

collection.add(
    documents=chunks,
    embeddings=embeddings,
    ids=[str(i) for i in range(len(chunks))]
)

print("✅ Resume stored in ChromaDB")
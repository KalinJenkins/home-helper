import chromadb
from sentence_transformers import SentenceTransformer

CHROMA_PATH = "chroma_db"
N_RESULTS = 5

model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_or_create_collection("manuals")

def retrieve(query, n_results=N_RESULTS):
    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"]
    )

    chunks = []
    for i in range(len(results["documents"][0])):
        chunks.append({
            "text": results["documents"][0][i],
            "source": results["metadatas"][0][i]["source"],
            "distance": results["distances"][0][i]
        })

    return chunks

def format_context(chunks):
    if not chunks:
        return "No relevant information found in your manuals."

    context = ""
    for chunk in chunks:
        context += f"[Source: {chunk['source']}]\n{chunk['text']}\n\n"
    return context.strip()

def has_manuals():
    try:
        count = collection.count()
        return count > 0
    except:
        return False

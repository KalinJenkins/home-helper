import os
from pypdf import PdfReader
import chromadb
from sentence_transformers import SentenceTransformer

MANUALS_PATH = "manuals"
CHROMA_PATH = "chroma_db"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_or_create_collection("manuals")

def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for i, page in enumerate(reader.pages):
        try:
            page_text = page.extract_text()
            if page_text:
                text += page_text
        except Exception as e:
            print(f"Skipping page {i} due to error: {e}")
            continue
    return text


def chunk_text(text, filename):
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end]
        if chunk.strip():
            chunks.append({
                "text": chunk,
                "source": filename
            })
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks

def ingest_pdf(pdf_path):
    filename = os.path.basename(pdf_path)
    existing = collection.get(where={"source": filename})
    if existing["ids"]:
        print(f"Already ingested: {filename}")
        return 0

    print(f"Ingesting: {filename}")
    text = extract_text(pdf_path)

    if not text.strip():
        print(f"Skipping {filename} - no extractable text (possibly a scanned PDF)")
        return 0

    chunks = chunk_text(text, filename)

    if not chunks:
        print(f"Skipping {filename} - no chunks generated")
        return 0

    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts).tolist()
    ids = [f"{filename}_{i}" for i in range(len(chunks))]
    metadatas = [{"source": c["source"]} for c in chunks]

    collection.add(
        documents=texts,
        embeddings=embeddings,
        ids=ids,
        metadatas=metadatas
    )
    print(f"Stored {len(chunks)} chunks from {filename}")
    return len(chunks)


def ingest_all():
    if not os.path.exists(MANUALS_PATH):
        os.makedirs(MANUALS_PATH)
    pdfs = [f for f in os.listdir(MANUALS_PATH) if f.endswith(".pdf")]
    if not pdfs:
        print("No PDFs found in manuals folder.")
        return
    for pdf in pdfs:
        ingest_pdf(os.path.join(MANUALS_PATH, pdf))

if __name__ == "__main__":
    ingest_all()

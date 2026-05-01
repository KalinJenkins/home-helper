# Home Helper

An AI-powered home assistant that answers questions about your appliances and devices by searching through your uploaded PDF manuals built with Claude, ChromaDB, and Gradio.


```
You: My dishwasher is showing error E24, what does that mean?
Home Helper: Based on your Bosch dishwasher manual, E24 indicates a drainage 
issue. Check the drain hose for kinks and clean the filter. [Source: bosch_dishwasher.pdf]
```

## What it does

1. Drop manuals for your home appliances, electronics, etc into the `/manuals` folder
2. Click **Ingest Manuals** to process and index the documents
3. Ask questions in plain English via the chat interface
4. Get answers with citations showing which manual the information came from
5. Ask follow-up questions — the assistant remembers conversation context

## How it works

Home Helper uses a RAG (Retrieval Augmented Generation) pipeline:

1. **Ingestion** - PDFs are locally parsed, split into chunks, and converted into vector embeddings using `sentence-transformers`
2. **Storage** - embeddings are stored in a local ChromaDB vector database
3. **Retrieval** - user questions are converted to vectors and semantically matched against stored chunks
4. **Generation** - relevant chunks are passed to Claude as context, which answers based on your actual manual content

## Tech stack

- Python 3.12
- Anthropic Claude API
- ChromaDB (local vector database)
- sentence-transformers (embeddings)
- pypdf (PDF text extraction)
- Gradio (web UI)

## Setup

1. Clone the repo
2. Create a virtual environment:
```
python3 -m venv venv
source venv/bin/activate
```
3. Install dependencies:
```
pip install -r requirements.txt
```
4. Create a `.env` file with your Anthropic API key:
```
ANTHROPIC_API_KEY=your-key-here
```
5. Add PDF manuals to the `/manuals` folder
6. Run the app:
```
python main.py
```
7. Open your browser to `http://localhost:7861`
8. Click **Ingest Manuals**, then start asking questions

## Notes

- Works best with text-based PDFs — scanned image PDFs without OCR will be skipped
- The vector database is stored locally in `/chroma_db` and persists between sessions
- New manuals can be added at any time by dropping them in `/manuals` and clicking Ingest Manuals again
- Already-ingested manuals are skipped automatically on subsequent ingestion runs

## Security notes

- API key is stored in `.env` and never committed to the repository
- PDF manuals are stored locally and never committed to the repository
- The vector database is stored locally and never committed to the repository

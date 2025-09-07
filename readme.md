## RAG: LangChain + Qdrant (PDF → Embeddings → Retrieval)

This project demonstrates a minimal Retrieval-Augmented Generation (RAG) workflow using LangChain, OpenAI embeddings, and a self-hosted Qdrant vector database. It indexes a PDF into embeddings, stores them in Qdrant, and provides an interactive retrieval + generation CLI for question answering.

## Architecture

### Indexing pipeline (`indexing.py`)
- Load the input PDF from `data/buisness-law.pdf` using LangChain `PyPDFLoader`.
- Split pages into overlapping chunks via `RecursiveCharacterTextSplitter` (chunk_size=1000, chunk_overlap=400).
- Generate embeddings with OpenAI `text-embedding-3-large`.
- Upsert chunks into a Qdrant collection named `buissness_law` at `http://localhost:6333` using `QdrantVectorStore.from_documents`.

### Retrieval + Generation pipeline (`retrival.py`)
- Reconnect to the same Qdrant collection using `QdrantVectorStore.from_existing_collection`.
- Prompt the user for a query.
- Retrieve relevant chunks via `similarity_search` and assemble a context string (page content + page label + source).
- Call the OpenAI Chat Completions API with the context as a system prompt to answer based strictly on retrieved content.

## Prerequisites
- Python 3.11+ recommended
- Docker + Docker Compose
- OpenAI API key with access to embeddings and chat models

## Setup (using a local virtual environment `.venv`)

### 1) Create and activate the `.venv`
```bash
cd /Users/maurya/code/genai-udemy/rag
python3 -m venv .venv
source .venv/bin/activate  # zsh/bash on macOS/Linux
# For fish: source .venv/bin/activate.fish
python -m pip install --upgrade pip
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

### 3) Provide credentials via `.env`
Create a `.env` file at the project root with:
```bash
OPENAI_API_KEY=sk-your-openai-key
```

### 4) Start Qdrant via Docker Compose
```bash
docker compose up -d
# Qdrant will be available at http://localhost:6333
```

## Data
- Default input file: `data/buisness-law.pdf`
- To index a different file, update `file_path` in `indexing.py`:
```python
file_path = "/absolute/path/to/your.pdf"
```

## Run the pipelines

### Index the PDF
```bash
python indexing.py
# Expected: "Indexing of docs done"
```

### Ask questions (retrieval + generation)
```bash
python retrival.py
# When prompted, type your question and press Enter
```

## Configuration knobs
- Chunking: `chunk_size` and `chunk_overlap` in `indexing.py`
- Embeddings: `OpenAIEmbeddings(model="text-embedding-3-large")`
- Vector DB: Qdrant URL and collection name (`buissness_law`)
- Chat model: set in `retrival.py` under `client.chat.completions.create(model=...)`

Note: The code currently uses `model="gpt-5"` in `retrival.py`. If your account does not have that alias, replace it with a deployed/chat-capable model you have access to (for example: `"gpt-4o"`, `"gpt-4o-mini"`, or your org’s custom model name).

## Troubleshooting
- Qdrant connection errors (e.g., connection refused): ensure the container is running and accessible at `http://localhost:6333`.
- OpenAI auth errors: verify `OPENAI_API_KEY` in `.env` and that your virtual environment is activated.
- Empty or low-quality answers: confirm the correct PDF path, that indexing completed, and that the collection name matches in both scripts.
- Model not found: adjust the chat `model` in `retrival.py` as noted above.

## File map
- `data/` — PDF(s) to be indexed
- `indexing.py` — PDF loader, text splitter, embeddings, and Qdrant upsert
- `retrival.py` — vector search and chat completion with retrieved context
- `docker-compose.yml` — local Qdrant container
- `requirements.txt` — Python dependencies


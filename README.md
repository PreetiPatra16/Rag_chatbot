# RAG Any Document

A modular Retrieval-Augmented Generation chatbot that accepts PDF, CSV, and XLSX
documents. It extracts their content, creates overlapping chunks, generates local
embeddings, retrieves relevant chunks with FAISS, and asks Groq to answer only from
the retrieved evidence.

## Architecture

```text
Streamlit upload
  -> PDF: LlamaParse / CSV and XLSX: pandas
  -> paragraph-aware chunking with overlap
  -> local Sentence Transformers embeddings
  -> normalized vectors in an in-memory FAISS index
  -> top-k retrieval for each question
  -> grounded Groq answer with source labels
```

PDF files are sent to the LlamaParse service for extraction. CSV and XLSX files are
processed locally and each row retains sheet and row metadata. The FAISS index is
kept in the current Streamlit session and is replaced when a new document set is
processed.

## Project Structure

```text
app.py                         Streamlit frontend
src/rag_chatbot/config.py      Environment configuration
src/rag_chatbot/exceptions.py  Custom exception hierarchy
src/rag_chatbot/logging_config.py Timestamped session logging
src/rag_chatbot/document_loader.py PDF/CSV/XLSX extraction
src/rag_chatbot/chunker.py     Text splitting and metadata propagation
src/rag_chatbot/embeddings.py  Local embedding model
src/rag_chatbot/vector_store.py FAISS index and retrieval
src/rag_chatbot/llm.py         Grounded Groq generation
src/rag_chatbot/pipeline.py    RAG orchestration
tests/                         Focused unit tests
data/sample/                   Example document
```

## Requirements

- Python 3.10 or newer
- A free [Groq API key](https://console.groq.com/keys)
- A [LlamaCloud API key](https://cloud.llamaindex.ai/) for PDF uploads
- Internet access during the first run to download the embedding model

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
cp .env.example .env
```

Edit `.env` and set both keys. Never commit this file.

```dotenv
GROQ_API_KEY=...
LLAMA_CLOUD_API_KEY=...
```

Start the application:

```bash
streamlit run app.py
```

Then upload one or more documents, select **Process documents**, and ask questions
in the chat box. For a quick check, upload `data/sample/company_metrics.csv` and ask
`Which quarter had the highest revenue?`

## Configuration

Optional environment variables:

| Variable | Default | Purpose |
|---|---:|---|
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq chat model |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model |
| `CHUNK_SIZE` | `1200` | Maximum chunk characters |
| `CHUNK_OVERLAP` | `200` | Repeated characters between chunks |
| `TOP_K` | `4` | Retrieved chunks per question |
| `LLAMA_PARSE_TIMEOUT` | `600` | Maximum PDF parsing wait in seconds |
| `LLAMA_PARSE_BASE_URL` | LlamaCloud API URL | LlamaParse API endpoint |

## Logging and Errors

Starting the frontend creates a timestamped file such as
`logs/rag_chatbot_20260620_174500_123456.log`. Uploads, extraction, chunking,
embedding, indexing, retrieval, Groq calls, warnings, and stack traces are logged.
Expected failures use custom exceptions and are displayed as concise messages in
the frontend; secrets and document content are not intentionally written to logs.

## Tests

```bash
pytest
```

The unit tests cover chunking, CSV metadata extraction, and FAISS ranking without
requiring API keys. PDF extraction and Groq generation are integration boundaries
and require live credentials.

## Privacy and Limits

- PDF contents leave the machine and are processed by LlamaParse. Do not upload
  sensitive documents unless that is acceptable under your data policy.
- CSV and XLSX extraction, embeddings, and vector search run locally.
- LlamaParse and Groq free-tier quotas and available model names can change.
- The current vector index is session-local and is not persisted after restart.

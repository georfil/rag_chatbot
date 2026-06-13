# Document Q&A Bot

A Retrieval-Augmented Generation (RAG) application that lets you chat with your documents. Upload PDFs, Word files, or plain text and ask questions — answers are grounded strictly in your content, with sources cited.

Built with LangChain, ChromaDB, OpenAI, Cohere, and Gradio.

---

## Screenshots

**Chat**

![Chatbot interface](/assets/screenshot_chat.png)

**Documents**

![Document panel](/assets/screenshot_documents.png)

**Settings**

![Settings panel](assets/screenshot_settings.png)

---

## Project Overview

The bot implements a full RAG pipeline with three stages:

- **Ingestion** — documents are parsed, split into chunks, embedded, and stored in a persistent vector store alongside a SQL metadata record.
- **Retrieval** — a hybrid dense + sparse (BM25) search surfaces the most relevant chunks, which are then reranked by a Cohere model (with a local cross-encoder as fallback).
- **Generation** — GPT-4o-mini streams a grounded answer, reformulating follow-up questions against the chat history before retrieval so multi-turn conversations work correctly.

Everything is persisted to disk: restarting the application leaves all previously uploaded documents fully available, with no re-ingestion needed.

---

## Project Structure

```
rag_project/
│
├── gradio_app.py                   # Entry point — Gradio UI and event wiring
├── requirements.txt                # Project Dependencies
│
├── document_qa_bot/
│   ├── config.py                   # Central Config dataclass (all tuneable parameters)
│   ├── rag_pipeline.py             # Singleton that assembles all components
│   │
│   ├── ingestion/
│   │   └── ingestor.py             # DocumentIngestor: load → chunk → embed → store
│   │
│   ├── retreival/
│   │   └── retreiver.py            # Retriever: hybrid search + Cohere/local reranking
│   │
│   ├── generation/
│   │   ├── chain_builder.py        # ChainBuilder: question reformulation + streaming
│   │   └── prompts.py              # System prompt and reformulator prompt templates
│   │
│   ├── db/
│   │   ├── models.py               # SQLModel Document table
│   │   ├── db.py                   # Engine setup, session context manager
│   │   └── repo.py                 # DocumentRepo: add / delete / get_all
│   │
│   └── styles/
│       └── css.py                  # Gradio CSS and document card HTML template
│
└── storage/                        # Created automatically on first run
    ├── chroma/                     # ChromaDB persisted vector store
    └── files.db                    # SQLite metadata database
```

---

## Installation

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd rag_project
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install langchain langchain-community langchain-classic langchain-chroma \
            langchain-openai langchain-cohere \
            sentence-transformers \
            chromadb sqlmodel \
            gradio python-dotenv \
            pypdf docx2txt rank-bm25
```

### 4. Configure API keys

Create a `.env` file in the project root:

```
OPENAI_API_KEY=sk-...
CO_API_KEY=...          # Cohere API key (used for reranking; falls back gracefully if absent)
```

### 5. Run the app

```bash
python gradio_app.py
```

Open the URL printed in the terminal (default: `http://localhost:7860`).

---

## Implementation Details

### Ingestion

**File:** [document_qa_bot/ingestion/ingestor.py](document_qa_bot/ingestion/ingestor.py)

When a document is uploaded the pipeline:

1. **Loads** the file using the appropriate LangChain loader based on extension:
   | Extension | Loader |
   |-----------|--------|
   | `.pdf`    | `PyPDFLoader` |
   | `.docx`   | `Docx2txtLoader` |
   | `.txt`    | `TextLoader` |

2. **Splits** the content into overlapping chunks using `RecursiveCharacterTextSplitter` with separators `["\n\n", "\n", "."]`. Chunk size and overlap are configurable at runtime from the Settings tab (defaults: 1000 chars / 200 overlap).

3. **Tags** every chunk with a shared `doc_id` (UUID) and the filename as `source` in its metadata.

4. **Embeds and stores** all chunks in ChromaDB using OpenAI `text-embedding-3-small`.

5. **Records metadata** (filename, size, suffix, chunk count) in SQLite. If the SQL write fails, the Chroma chunks are rolled back automatically to keep both stores consistent.

Deletion is symmetric: `doc_id` is used to remove matching chunks from both ChromaDB and SQLite in a single operation.

---

### Retrieval

**File:** [document_qa_bot/retreival/retreiver.py](document_qa_bot/retreival/retreiver.py)

Retrieval is a two-stage process: **hybrid search** followed by **reranking**.

#### Stage 1 — Hybrid Search

An `EnsembleRetriever` blends two complementary signals:

| Retriever | Technique | Good at |
|-----------|-----------|---------|
| **Dense** | ChromaDB cosine similarity on OpenAI embeddings | Semantic meaning, paraphrase |
| **Sparse** | BM25 (TF-IDF style) | Exact keywords, rare terms |

The blend weight is a slider in the Settings tab (0 = fully dense, 1 = fully sparse). Both retrievers return `k=10` candidates each before merging.

The BM25 index is rebuilt lazily after any document is added or removed.

#### Stage 2 — Reranking

The merged candidates (up to 20) are reranked by a cross-encoder that scores each (query, chunk) pair directly:

- **Primary:** Cohere Rerank API (`rerank-english-v3.0`) — highest quality, cloud-based.
- **Fallback:** Local HuggingFace cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) — runs entirely offline if Cohere is unavailable.

LangChain's `.with_fallbacks()` handles the switch transparently. The top `k=5` chunks after reranking are passed to the generation stage.

---

### Generation

**File:** [document_qa_bot/generation/chain_builder.py](document_qa_bot/generation/chain_builder.py)

#### Question Reformulation

When a conversation has history, the user's latest message often contains implicit references ("what about the second one?", "why is that?"). Before retrieval, the question is rewritten into a **self-contained standalone query** using a dedicated LLM call with the chat history as context.

This ensures retrieval always uses a clean, unambiguous search query regardless of how the conversation is phrased.

#### Answer Generation

The reformulated question is used to retrieve context. The original question (not the reformulated one) along with the full chat history and the retrieved context are passed to GPT-4o-mini via a structured prompt:

```
System: <grounding instructions>

Context:
[Source: file.pdf]
...chunk text...
----

[chat history]
Human: <question>
```

The model is instructed to answer **only** from the provided context, cite sources using `[Source N]` notation, and express uncertainty rather than fabricate information.

Responses are **streamed token by token** to the UI. The retrieved source chunks are appended at the end of each answer as a collapsible "Sources" panel.

---

## Persistence

Both storage backends write to the `./storage/` directory and survive application restarts:

| Store | Path | What it holds |
|-------|------|---------------|
| **ChromaDB** | `./storage/chroma.sqlite3` | Embedded document chunks + metadata |
| **SQLite** | `./storage/files.db` | Document records (name, size, type, chunk count) |

On startup, `RAGPipeline` reconnects to the existing ChromaDB collection and `DocumentRepo` queries the existing SQLite table — no re-ingestion is required. The UI's document list is populated directly from the database, and retrieval picks up all previously stored chunks immediately.

---

## Runtime Configuration

All key parameters can be adjusted live from the **Settings tab** without restarting:

| Setting | Default | Effect |
|---------|---------|--------|
| Chunk size | 1000 chars | Controls granularity of text splits on next ingest |
| Chunk overlap | 200 chars | Controls context continuity between adjacent chunks |
| Retrieval mode | 0.5 / 0.5 | Blend between dense (0) and sparse BM25 (1) retrieval |
| Temperature | 0.3 | LLM creativity: 0 = precise/factual, 1 = more creative |

---

## Tech Stack

| Component | Library / Model |
|-----------|----------------|
| Orchestration | LangChain |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector store | ChromaDB (persisted) |
| Sparse retrieval | BM25 (`langchain-community`) |
| Reranker (primary) | Cohere `rerank-english-v3.0` |
| Reranker (fallback) | HuggingFace `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| LLM | OpenAI `gpt-4o-mini` |
| Metadata store | SQLite via SQLModel |
| UI | Gradio |
# PageWhisper

> **Where every page has a story to tell.**

PageWhisper is a vintage-library-inspired AI document intelligence assistant built with Python, Streamlit, PyMuPDF, FAISS, and Google's current `google-genai` SDK (`gemini-embedding-001` + `gemini-3.8-flash`). Upload one or more PDF documents, ask natural-language or follow-up questions, summarize long reports, or compare multiple research papers — with strict grounding and verifiable page-level citations.

---

## Key Capabilities

- **Multi-PDF Ingestion & Management**: Upload multiple PDFs, view page/chunk metadata, focus queries on specific documents, and delete individual files without re-embedding the rest of your library.
- **Exact Page-Level Extraction & Chunking**: Extracts text page by page with PyMuPDF (`pymupdf`) and splits strictly within page boundaries so every chunk preserves its exact `(filename, page_number)` provenance.
- **Gemini Semantic Embeddings**: Generates task-specific dense vectors using `gemini-embedding-001` (`RETRIEVAL_DOCUMENT` for passages, `RETRIEVAL_QUERY` for queries) via the official `google-genai` SDK.
- **Cosine Similarity Search with FAISS**: Stores L2-normalized vectors in `faiss.IndexFlatIP` with incremental document addition, instant in-memory deletion, document filtering, and balanced multi-document retrieval.
- **Grounded Generation with `gemini-3.8-flash`**: Answers strictly from retrieved document context with follow-up query contextualization and anti-hallucination guardrails.
- **Verifiable Citations & Supporting Passages**: Inline `[Document, p. X]` references paired with expandable source cards showing the exact document name, original page number, match score, and verbatim supporting excerpt.
- **Study Tools**: One-click **Document Summarization** and **Multi-Document / Research Paper Comparison**.
- **Conversation History**: Start new chats, switch between recent conversations, and inspect retrieval metrics via the optional **RAG Diagnostics** toggle.

---

## Architecture

```
                         User (Streamlit UI)
                                 │
          ┌──────────────────────┴──────────────────────┐
          ▼                                             ▼
  Upload PDF Document(s)                      Ask / Summarize / Compare
          │                                             │
          ▼                                             ▼
  utils/pdf_loader.py                         Follow-up Query Contextualization
  (PyMuPDF page-by-page extraction)           (utils/prompt_builder.py + llm.py)
          │                                             │
          ▼                                             ▼
  utils/chunking.py                           Query Embedding (RETRIEVAL_QUERY)
  (Page-aware recursive chunking)             (gemini-embedding-001)
          │                                             │
          ▼                                             ▼
  utils/embeddings.py                         utils/vectordb.py
  (gemini-embedding-001, RETRIEVAL_DOCUMENT,  (FAISS IndexFlatIP cosine search +
   batched + L2-normalized)                    balanced multi-doc retrieval)
          │                                             │
          └──────────────► FAISS Index ◄────────────────┘
                                 │
                                 ▼
                    Top-K Ranked Passages [S1..Sk]
                                 │
                                 ▼
                    utils/prompt_builder.py + utils/llm.py
                    (Grounded prompt → gemini-3.8-flash)
                                 │
                                 ▼
                    utils/formatter.py
                    (Validates [S#] against retrieved chunks;
                     maps to real filename, page #, & excerpt)
                                 │
                                 ▼
                    PageWhisper Vintage-Library UI
                    (Answer + Inline Citations + Expandable Source Cards)
```

---

## Project Structure

| File | Responsibility |
| --- | --- |
| `app.py` | Streamlit UI, session/conversation management, sidebar library, welcome screen, and chat flow |
| `.streamlit/config.toml` | Native Streamlit theme configured to the PageWhisper ivory/espresso/gold palette |
| `utils/styles.py` | Custom vintage-library CSS, typography, SVG emblem, welcome hero, and citation card renderers |
| `utils/config.py` | Brand constants, model IDs (`gemini-embedding-001`, `gemini-3.8-flash`), `.env` loader, redacting logger, and Gemini error classifier |
| `utils/pdf_loader.py` | Page-by-page PDF validation and extraction via PyMuPDF with deterministic SHA-256 document IDs |
| `utils/chunking.py` | Dependency-free recursive character text splitter that preserves exact page boundaries |
| `utils/embeddings.py` | `google-genai` embedding client (`gemini-embedding-001`) with batching, retries, and L2 normalization |
| `utils/vectordb.py` | Document-aware FAISS `IndexFlatIP` vector store supporting incremental add, instant delete, and balanced multi-doc search |
| `utils/prompt_builder.py` | Grounded prompt templates for Q&A, follow-up rewriting, summarization, comparison, and suggested questions |
| `utils/llm.py` | `google-genai` generation client (`gemini-3.8-flash`) with retry logic and safe error handling |
| `utils/formatter.py` | Strict `[S#]` citation validator/formatter preventing fabricated references or page numbers |
| `utils/rag_engine.py` | End-to-end `PageWhisperEngine` orchestrating ingestion, retrieval, generation, summary, and comparison |
| `utils/helper.py` | Backward-compatible `GeminiHelper` facade delegating to `GeminiLLM` |
| `list_models.py` | CLI helper to verify API connectivity and model availability |
| `test.py` | Automated test suite covering PDF extraction, chunking, FAISS retrieval, citation validation, multi-PDF workflows, and optional live Gemini API checks |

---

## Setup & Installation

### 1. Prerequisites

- Python 3.10+ (tested on Python 3.14)
- A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/)

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

*(Using a virtual environment is recommended: `python -m venv .venv` then `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS/Linux.)*

### 3. Configure Environment Variables

Create a `.env` file in the project root (next to `app.py`) — see `.env.example`:

```env
GEMINI_API_KEY=your_google_gemini_api_key_here
```

> `.env` is listed in `.gitignore` and is never logged or exposed in the UI.

---

## Running PageWhisper

From the project root (`Smart-PDF-AI-main`):

```bash
streamlit run app.py
```

Open the URL displayed in your terminal (default: `http://localhost:8501`).

### Running Tests & Diagnostics

```bash
# Run the full pipeline & citation verification suite (includes live Gemini API checks if GEMINI_API_KEY is set)
python test.py

# Verify Gemini API key and model availability
python list_models.py
```

---

## Security & Error Handling

- API keys are loaded strictly from `.env` or environment variables via `python-dotenv`.
- A logging redaction filter strips accidental key strings from log output.
- Distinct, actionable messages are displayed for missing/invalid API keys, rate limits/quota exhaustion (`429`), temporary service outages (`503`), encrypted/corrupted PDFs, and scanned image-only PDFs, while full technical causes are logged safely.

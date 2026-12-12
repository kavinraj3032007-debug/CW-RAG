# Context Window Management and RAG-Based Conversational AI Chatbot Using Groq API

A complete conversational AI application built with **Python**, **Streamlit**, the official **Groq Python SDK**, **tiktoken**, **sentence-transformers**, and **FAISS**. It demonstrates how to combine **token-budgeted Context Window Management** with **Retrieval-Augmented Generation (RAG)** so multi-turn conversations stay within model limits while answering questions grounded in uploaded PDF, TXT, and DOCX documents.

---

## Project Objectives

1. **Context Window Management:** Maintain chronological chat history within a strict, configurable token budget (`available_input_budget = model_context_limit - reserved_output_tokens - safety_margin`). Automatically trim the oldest complete user/assistant turns when needed while always preserving the system prompt and the latest user message.
2. **Retrieval-Augmented Generation (RAG):** Ingest user-uploaded PDF, TXT, and DOCX files, split them into overlapping chunks with provenance metadata, generate local embeddings with `sentence-transformers`, index them in `faiss-cpu`, and retrieve top-k relevant excerpts to ground Groq responses.
3. **Unified Budgeting & Transparency:** Count system prompt, chat history, retrieved document chunks, and message framing overhead inside **one shared input budget**, and visualize live token usage, trimming warnings, and source citations in a dark-themed Streamlit dashboard.

---

## How Context Window Management Works

Large language models have a fixed maximum context window. Sending unbounded conversation history eventually causes API errors or unpredictable truncation. This project manages the input window explicitly:

### Context Budget Formula

```text
available_input_budget = model_context_limit - reserved_output_tokens - safety_margin
```

- **Model Context Limit:** Resolved from a known Groq model registry (`known_registry`), an explicit sidebar user override (`user_override`), or a conservative fallback (`conservative_estimate`, clearly labeled as an estimate for unknown models).
- **Reserved Output Tokens:** Space reserved so the model has room to generate its reply (`max_response_tokens <= reserved_output_tokens`).
- **Safety Margin:** Extra buffer tokens to absorb minor tokenizer differences between local estimation and provider-side tokenization.

### Trimming Policy

1. Estimate tokens across the system prompt, chronological history turns, retrieved RAG context, latest user message, and per-message framing overhead.
2. If the total exceeds `available_input_budget`, remove the **oldest complete conversation turns** (a user message + its following assistant reply; orphan messages in incomplete history are removed individually in chronological order).
3. **Never** remove the system prompt or the latest user message.
4. **Never** send a request estimated to exceed `available_input_budget`. If the latest user message (plus system prompt) cannot fit on its own, the app blocks sending and displays a clear validation error.

### Token Estimation Limitations

- Token counts are **local estimates**, not exact provider-side token counts.
- By default, `context_manager.py` uses `tiktoken` (`cl100k_base` or model mapping when available) plus per-message framing overhead (`4` tokens/message + `2` priming tokens).
- If `tiktoken` is unavailable or fails to initialize offline, the estimator automatically falls back to a character heuristic (`ceil(len(text) / 4)`), and every UI metric explicitly labels token counts as estimates.

---

## How Retrieval-Augmented Generation (RAG) Works

1. **Document Ingestion (`document_loader.py`):** Extracts text from `.pdf` (`pypdf`, including page numbers), `.txt` (UTF-8 with `cp1252`/`latin-1` fallbacks), and `.docx` (`python-docx`, paragraphs and tables). Rejects empty, unsupported, malformed, or password-protected files gracefully.
2. **Text Chunking (`text_chunker.py`):** Splits extracted text into configurable overlapping chunks (default: `700` characters with `100`-character overlap) while preserving `source`, `page`, and `chunk_index` metadata.
3. **Local Embeddings (`embedding_manager.py`):** Lazily loads `sentence-transformers` (`all-MiniLM-L6-v2`) only when documents are processed or queried, normalizing vectors (L2 norm) for cosine similarity.
4. **Vector Search (`vector_store.py`):** Stores normalized embeddings in a session-local `faiss-cpu` `IndexFlatIP` index. Supports replacing or appending documents, and clearing the knowledge base independently of chat history.
5. **Grounded Prompting (`rag_engine.py`):** Retrieves top-k chunks above a minimum similarity threshold and labels them with filename, page, and score. If no sufficiently relevant chunks are found, the model is instructed to tell the user the uploaded documents lack enough information rather than fabricating document support.

---

## How Context Window Management & RAG Work Together

For every user question:

1. Relevant chunks are retrieved from FAISS (if documents are loaded).
2. A grounded prompt clearly separates `### Retrieved Document Context` from `### User Question`.
3. Retrieved RAG context is **never stored inside chat history** as fake user/assistant turns, preventing stale excerpts from accumulating across turns.
4. `trim_conversation()` estimates tokens for `system_prompt + retained_history + rag_context + latest_user_message + overhead`.
5. Oldest complete turns are trimmed first. If the request is *still* over budget due to retrieved chunks, `rag_engine.py` drops lower-ranked chunks (or shortens a single oversized chunk) and recalculates.
6. Only budget-verified requests are sent to Groq.

---

## Architecture Diagram

```mermaid
flowchart TD
    U["User Question and Uploaded Files"] --> UI["Streamlit UI (app.py)"]
    UI -->|"PDF / TXT / DOCX"| DL["Document Loader (document_loader.py)"]
    DL --> TC["Text Chunker (text_chunker.py)"]
    TC --> EM["Embedding Manager (embedding_manager.py)"]
    EM -->|"Normalized Embeddings"| VS["FAISS Vector Store (vector_store.py)"]

    UI -->|"User Query"| RE["RAG Engine (rag_engine.py)"]
    RE -->|"Embed Query"| EM
    VS -->|"Top-k Chunks + Metadata"| RE

    UI -->|"System Prompt + Clean History"| CM["Context Manager (context_manager.py)"]
    RE -->|"Grounded Prompt + RAG Tokens"| CM
    CM -->|"Trim Oldest Turns / Reduce Chunks"| CM
    CM -->|"Budget-Checked Messages"| GC["Groq Client (groq_client.py)"]
    GC -->|"Official Groq SDK"| API["Groq Cloud API"]
    API -->|"Streaming / Complete Reply"| UI
```

---

## Technology Stack

- **Python** 3.10+
- **Streamlit** (dark-themed chat UI & context monitoring dashboard)
- **Groq Python SDK** (`groq`)
- **python-dotenv** (`.env` configuration loading)
- **tiktoken** (token estimation + character-based fallback)
- **sentence-transformers** (`all-MiniLM-L6-v2` local embeddings)
- **faiss-cpu** (local vector similarity search)
- **pypdf** (PDF text extraction)
- **python-docx** (DOCX text extraction)
- **NumPy** (vector operations)
- **pytest** (offline unit test suite with mocked Groq SDK)

---

## Folder Structure

```text
context-window-groq-chatbot/
├── .streamlit/
│   └── config.toml
├── app.py
├── config.py
├── groq_client.py
├── context_manager.py
├── document_loader.py
├── text_chunker.py
├── embedding_manager.py
├── vector_store.py
├── rag_engine.py
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
├── README.md
├── uploads/
├── vector_db/
└── tests/
    ├── conftest.py
    ├── test_config.py
    ├── test_context_manager.py
    └── test_rag.py
```

---

## Supported File Formats

- **PDF (`.pdf`)** — Extracted page-by-page using `pypdf` with page number citations. Password-protected or scanned image-only PDFs are handled gracefully with clear error messages.
- **Plain Text (`.txt`)** — Decoded as UTF-8 with `utf-8-sig`, `cp1252`, and `latin-1` fallbacks.
- **Word Documents (`.docx`)** — Extracts both paragraph text and table cell text using `python-docx`.

---

## Windows Installation & Execution

1. **Create and activate a virtual environment, install dependencies, and start the app:**

```cmd
cd Desktop\context-window-groq-chatbot
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

> **Note:** Replace `Desktop\context-window-groq-chatbot` with your local project directory path if you cloned or opened the project under another folder name (for example, `Desktop\CW&RAG`).

2. **Configure your Groq API Key:**

- Copy `.env.example` to `.env` (or edit the existing `.env` file).
- Obtain an API key from the [Groq Console](https://console.groq.com/keys).
- Update `.env`:

```env
GROQ_API_KEY=your_real_groq_api_key
GROQ_MODEL=llama-3.3-70b-versatile
```

- If `GROQ_API_KEY` is missing or left as the placeholder, the Streamlit UI displays a clear setup banner and keeps chat input disabled without crashing.

3. **Run the automated unit test suite (no real API key or network required):**

```cmd
pytest -v
```

---

## Security & Privacy Notes

- **Secret Protection:** `GROQ_API_KEY` is loaded from `.env` / environment variables, never hardcoded, never displayed in the UI, never included in `safe_summary()` or `repr()`, and scrubbed from error messages.
- **Git Hygiene:** `.env`, `.venv/`, caches, `uploads/*`, and `vector_db/*` are listed in `.gitignore`.
- **Local Processing vs. External API Calls:** Document parsing, chunking, embedding generation (`sentence-transformers`), and FAISS indexing run **locally** on your machine. When you submit a question while documents are indexed, **only the top-k relevant retrieved document chunks** (along with the system prompt, trimmed recent chat history, and your question) are sent to the Groq API to generate the response.
- **Upload Safety:** Uploaded documents are parsed strictly as data and are never executed.

---

## Screenshots

> Add screenshots from your project demonstration below:

- `![Main Chat Interface](docs/screenshots/chat_interface.png)` — *Placeholder: ChatGPT-style dark-themed conversation with streaming Groq output and source citations.*
- `![Context Monitoring Dashboard](docs/screenshots/context_dashboard.png)` — *Placeholder: Sidebar context budget bar, retained/trimmed turn counters, and model limit metadata.*
- `![RAG Document Indexing](docs/screenshots/rag_upload.png)` — *Placeholder: PDF/TXT/DOCX upload, chunk counts, and retrieved source expander.*

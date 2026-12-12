"""Unit tests for document loading, chunking, FAISS vector store, and RAG budgeting."""

from __future__ import annotations

import io
import numpy as np
import pytest
from docx import Document as DocxDocument

from document_loader import DocumentLoadError, load_document
from embedding_manager import EmbeddingManager
from rag_engine import RAGEngine
from text_chunker import ChunkingError, TextChunk, chunk_documents, chunk_text
from vector_store import FaissVectorStore


def _deterministic_embed(texts: list[str]) -> np.ndarray:
    """Offline deterministic 4D embedding stub based on keyword presence."""
    vectors = []
    for text in texts:
        low = text.lower()
        vec = np.array(
            [
                float(low.count("rag") + low.count("retrieval") + 0.1),
                float(low.count("context") + low.count("window") + 0.1),
                float(low.count("groq") + low.count("llama") + 0.1),
                float(low.count("python") + low.count("faiss") + 0.1),
            ],
            dtype=np.float32,
        )
        vectors.append(vec)
    return np.vstack(vectors)


def test_text_chunking_and_overlap_and_metadata():
    text = (
        "Sentence one explains context windows. "
        "Sentence two explains token budgets. "
        "Sentence three explains retrieval augmented generation. "
        "Sentence four explains FAISS vector search."
    )
    chunks = chunk_text(
        text,
        chunk_size=75,
        chunk_overlap=20,
        metadata={"source": "notes.txt", "page": 1},
    )
    assert len(chunks) >= 2
    assert all(chunk.text for chunk in chunks)
    assert all(chunk.metadata["source"] == "notes.txt" for chunk in chunks)
    assert all(chunk.metadata["page"] == 1 for chunk in chunks)
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))

    # Verify adjacent chunks share overlapping characters/words
    overlap_tail = chunks[0].text[-15:]
    assert any(word in chunks[1].text for word in overlap_tail.split() if len(word) > 3)

    with pytest.raises(ChunkingError):
        chunk_text(text, chunk_size=50, chunk_overlap=50)


def test_empty_and_invalid_document_handling():
    with pytest.raises(DocumentLoadError, match="empty"):
        load_document(b"", filename="empty.txt")

    with pytest.raises(DocumentLoadError, match="no readable text"):
        load_document(b"   \n\t  ", filename="blank.txt")

    with pytest.raises(DocumentLoadError, match="Unsupported file type"):
        load_document(b"binary", filename="image.png")

    with pytest.raises(DocumentLoadError, match="malformed"):
        load_document(b"not-a-valid-pdf-header", filename="broken.pdf")


def test_docx_loading_and_metadata_preservation():
    doc = DocxDocument()
    doc.add_paragraph("Retrieval Augmented Generation grounds LLM responses.")
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)

    segments = load_document(buf.getvalue(), filename="syllabus.docx")
    assert len(segments) == 1
    assert segments[0].metadata["source"] == "syllabus.docx"
    assert segments[0].metadata["file_type"] == "docx"

    chunks = chunk_documents(segments, chunk_size=200, chunk_overlap=20)
    assert len(chunks) == 1
    assert chunks[0].metadata["source"] == "syllabus.docx"


def test_empty_vector_store_and_similarity_search():
    store = FaissVectorStore()
    assert store.is_empty is True
    assert store.search(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=3) == []

    embedder = EmbeddingManager(embed_fn=_deterministic_embed)
    chunks = [
        TextChunk(
            text="RAG retrieval uses embeddings and FAISS.",
            metadata={"source": "rag.txt", "page": 1, "chunk_index": 0},
        ),
        TextChunk(
            text="Groq runs Llama inference very quickly.",
            metadata={"source": "groq.txt", "page": 2, "chunk_index": 0},
        ),
    ]
    embs = embedder.embed_texts([c.text for c in chunks])
    store.add_chunks(chunks, embs)

    q_vec = embedder.embed_query("How does RAG retrieval work?")
    results = store.search(q_vec, top_k=2)
    assert len(results) == 2
    assert results[0].metadata["source"] == "rag.txt"
    assert results[0].score >= results[1].score


def test_rag_engine_retrieval_and_budgeted_integration():
    embedder = EmbeddingManager(embed_fn=_deterministic_embed)
    engine = RAGEngine(embedding_manager=embedder)

    report = engine.ingest_files(
        files=[
            (
                "guide.txt",
                (
                    "RAG retrieval improves factual grounding in chatbots.\n"
                    "Context window management trims the oldest complete turns when full."
                ).encode("utf-8"),
            )
        ],
        chunk_size=120,
        chunk_overlap=20,
    )
    assert report.total_chunks_added >= 1
    assert report.errors == []

    retrieval = engine.retrieve("Explain RAG retrieval", top_k=2, min_score=0.1)
    assert retrieval.has_knowledge_base is True
    assert retrieval.has_relevant_context is True
    assert retrieval.sources[0]["source"] == "guide.txt"
    assert "guide.txt" in retrieval.formatted_context

    # Verify history stays clean and RAG + history share the same budget
    prior_history = [
        {"role": "user", "content": "Old message one " * 20},
        {"role": "assistant", "content": "Old reply one " * 20},
    ]
    prepared = engine.prepare_budgeted_request(
        user_query="What does RAG retrieval improve?",
        chat_history=prior_history,
        system_prompt="Be concise.",
        model="llama-3.3-70b-versatile",
        model_context_limit=360,
        reserved_output_tokens=100,
        safety_margin=20,
        top_k=2,
        min_score=0.1,
        use_tiktoken=False,
    )
    assert prepared.can_send is True
    assert prepared.trim_result.estimated_tokens_after <= prepared.trim_result.available_input_budget
    assert prepared.rag_chunks_used >= 1
    # Clean retained history must never store the RAG prompt block
    assert all(
        "Retrieved Document Context" not in msg["content"]
        for msg in prepared.retained_history
    )
    # Final user message sent to Groq contains separated RAG context + question
    assert "Retrieved Document Context" in prepared.final_messages[-1]["content"]
    assert "What does RAG retrieval improve?" in prepared.final_messages[-1]["content"]


def test_rag_budget_reduces_chunks_then_rejects_oversized_query():
    embedder = EmbeddingManager(embed_fn=_deterministic_embed)
    engine = RAGEngine(embedding_manager=embedder)
    engine.ingest_files(
        files=[
            (
                "long.txt",
                ("RAG retrieval detail " * 80).encode("utf-8"),
            )
        ],
        chunk_size=250,
        chunk_overlap=30,
    )

    # Very tight budget: enough for short query if chunks are dropped, not enough for all chunks
    prepared_tight = engine.prepare_budgeted_request(
        user_query="Explain RAG retrieval.",
        chat_history=[],
        system_prompt="Be concise.",
        model="llama-3.3-70b-versatile",
        model_context_limit=260,
        reserved_output_tokens=80,
        safety_margin=20,
        top_k=4,
        min_score=0.1,
        use_tiktoken=False,
    )
    assert prepared_tight.can_send is True
    assert prepared_tight.trim_result.estimated_tokens_after <= 160
    assert prepared_tight.rag_chunks_dropped_for_budget >= 1

    # Impossible budget even for raw user query alone -> rejected, never sendable
    prepared_impossible = engine.prepare_budgeted_request(
        user_query="Huge user question " * 80,
        chat_history=[],
        system_prompt="System prompt.",
        model="llama-3.3-70b-versatile",
        model_context_limit=200,
        reserved_output_tokens=80,
        safety_margin=20,
        top_k=2,
        min_score=0.1,
        use_tiktoken=False,
    )
    assert prepared_impossible.can_send is False
    assert prepared_impossible.error is not None


def test_encrypted_and_empty_pdf_handled_gracefully():
    from pypdf import PdfWriter

    # Blank PDF (no extractable text)
    blank_writer = PdfWriter()
    blank_writer.add_blank_page(width=200, height=200)
    blank_buf = io.BytesIO()
    blank_writer.write(blank_buf)
    with pytest.raises(DocumentLoadError, match="no extractable text"):
        load_document(blank_buf.getvalue(), filename="scanned.pdf")

    # Password-protected PDF
    enc_writer = PdfWriter()
    enc_writer.add_blank_page(width=200, height=200)
    enc_writer.encrypt("secret_pw")
    enc_buf = io.BytesIO()
    enc_writer.write(enc_buf)
    with pytest.raises(DocumentLoadError, match="password-protected"):
        load_document(enc_buf.getvalue(), filename="locked.pdf")


def test_streamlit_app_startup_and_missing_api_key_ui(monkeypatch, tmp_path):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    import config

    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setattr(config, "CHAT_DB_PATH", tmp_path / "ui_startup.db")
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path)
    at.run(timeout=30)

    assert len(at.exception) == 0
    assert any("Groq API key is not configured" in w.value for w in at.warning)
    assert len(at.chat_input) == 1
    assert at.chat_input[0].disabled is True

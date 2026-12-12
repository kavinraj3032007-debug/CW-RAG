"""Tests for persistent multi-conversation isolation, switching, and long-term memory."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

import config
from conversation_memory import (
    build_extractive_memory_summary,
    retrieve_relevant_earlier_messages,
    summarize_trimmed_turns,
)
from conversation_store import ConversationStore, ConversationStoreError
from rag_engine import RAGEngine


def test_conversation_persistence_across_restart_and_isolation(tmp_path):
    db_file = tmp_path / "chat_history.db"

    # Session 1: User starts Chat 1 and Chat 2
    store1 = ConversationStore(db_path=db_file)
    chat1 = store1.create_conversation(model="llama-3.3-70b-versatile")
    store1.add_message(
        chat1.id, "user", "I am developing an AI Resume Analyzer using Python."
    )
    store1.add_message(
        chat1.id,
        "assistant",
        "That's a good project. You can use NLP and machine learning.",
    )
    store1.add_message(chat1.id, "user", "I am using FastAPI for the backend.")
    store1.add_message(chat1.id, "assistant", "Great!")

    chat2 = store1.create_conversation(model="llama-3.3-70b-versatile")
    store1.add_message(chat2.id, "user", "Explain photosynthesis in plants.")
    store1.add_message(
        chat2.id, "assistant", "Photosynthesis converts light energy into chemical energy."
    )

    # Simulate backend server restart by creating a brand new ConversationStore instance
    store2 = ConversationStore(db_path=db_file)
    convs = store2.list_conversations()
    assert len(convs) == 2

    reloaded_chat1_msgs = store2.get_messages(chat1.id)
    reloaded_chat2_msgs = store2.get_messages(chat2.id)

    assert len(reloaded_chat1_msgs) == 4
    assert [m.content for m in reloaded_chat1_msgs] == [
        "I am developing an AI Resume Analyzer using Python.",
        "That's a good project. You can use NLP and machine learning.",
        "I am using FastAPI for the backend.",
        "Great!",
    ]
    assert len(reloaded_chat2_msgs) == 2
    assert all("photosynthesis" not in m.content.lower() for m in reloaded_chat1_msgs)
    assert all("fastapi" not in m.content.lower() for m in reloaded_chat2_msgs)


def test_returning_to_chat1_passes_full_context_to_model(tmp_path):
    db_file = tmp_path / "chat_history.db"
    store = ConversationStore(db_path=db_file)

    chat1 = store.create_conversation()
    store.add_message(chat1.id, "user", "I am developing an AI Resume Analyzer using Python.")
    store.add_message(chat1.id, "assistant", "Great! NLP and ML fit well.")
    store.add_message(chat1.id, "user", "I am using FastAPI for the backend.")
    store.add_message(chat1.id, "assistant", "Great!")

    chat2 = store.create_conversation()
    store.add_message(chat2.id, "user", "What is the capital of France?")
    store.add_message(chat2.id, "assistant", "Paris.")

    # Return to Chat 1 and prepare request for follow-up question
    engine = RAGEngine()
    chat1_history = [m.to_chat_dict() for m in store.get_messages(chat1.id)]

    prepared_q1 = engine.prepare_budgeted_request(
        user_query="What project was I developing?",
        chat_history=chat1_history,
        system_prompt="You are a helpful assistant.",
        model="llama-3.3-70b-versatile",
        model_context_limit=8192,
        reserved_output_tokens=1024,
        safety_margin=256,
        use_tiktoken=False,
    )
    assert prepared_q1.can_send is True
    combined_payload_1 = "\n".join(m["content"] for m in prepared_q1.final_messages)
    assert "AI Resume Analyzer using Python" in combined_payload_1
    assert "FastAPI" in combined_payload_1
    assert "Paris" not in combined_payload_1

    prepared_q2 = engine.prepare_budgeted_request(
        user_query="Which backend framework did I mention?",
        chat_history=chat1_history,
        system_prompt="You are a helpful assistant.",
        model="llama-3.3-70b-versatile",
        model_context_limit=8192,
        reserved_output_tokens=1024,
        safety_margin=256,
        use_tiktoken=False,
    )
    assert prepared_q2.can_send is True
    assert any("FastAPI" in m["content"] for m in prepared_q2.final_messages)


def test_long_conversation_preserves_early_project_details_within_budget(tmp_path):
    db_file = tmp_path / "long_chat.db"
    store = ConversationStore(db_path=db_file)
    chat = store.create_conversation()

    store.add_message(chat.id, "user", "I am developing an AI Resume Analyzer using Python.")
    store.add_message(chat.id, "assistant", "Nice choice! NLP and ML will work well.")
    store.add_message(chat.id, "user", "I am using FastAPI for the backend.")
    store.add_message(chat.id, "assistant", "FastAPI is fast and clean.")

    # Add many subsequent turns to force trimming of the earliest turns
    for idx in range(12):
        store.add_message(
            chat.id,
            "user",
            f"Follow-up discussion item {idx}: " + ("logging validation metrics " * 8),
        )
        store.add_message(
            chat.id,
            "assistant",
            f"Detailed response {idx}: " + ("structured handlers and schemas " * 8),
        )

    history = [m.to_chat_dict() for m in store.get_messages(chat.id)]
    engine = RAGEngine()

    prepared = engine.prepare_budgeted_request(
        user_query="Which backend framework and project did I mention earlier?",
        chat_history=history,
        system_prompt="You are a helpful assistant.",
        model="llama-3.3-70b-versatile",
        model_context_limit=1200,
        reserved_output_tokens=300,
        safety_margin=100,
        use_tiktoken=False,
    )

    assert prepared.can_send is True
    assert prepared.trim_result.estimated_tokens_after <= 800
    assert prepared.trim_result.removed_messages_count > 0
    assert prepared.memory_context_used is True

    payload_text = "\n".join(m["content"] for m in prepared.final_messages)
    assert "AI Resume Analyzer" in payload_text
    assert "FastAPI" in payload_text


def test_summarization_and_earlier_turn_retrieval_fallbacks():
    trimmed = [
        {"role": "user", "content": "I am developing an AI Resume Analyzer using Python."},
        {"role": "assistant", "content": "Great project idea."},
        {"role": "user", "content": "I am using FastAPI for the backend."},
        {"role": "assistant", "content": "FastAPI is a solid framework."},
        {"role": "user", "content": "We decided to store data in SQLite."},
    ]

    # Extractive summary preserves key statements
    summary = build_extractive_memory_summary(trimmed)
    assert "AI Resume Analyzer" in summary
    assert "FastAPI" in summary

    # Targeted query retrieves matching earlier turns
    recalled_framework = retrieve_relevant_earlier_messages(
        "Which backend framework did I mention?", trimmed, top_k=2
    )
    assert any("FastAPI" in m["content"] for m in recalled_framework)

    # Open-ended recall query still retrieves foundational project turns
    recalled_open = retrieve_relevant_earlier_messages(
        "What did we discuss earlier? Continue where we left off.", trimmed, top_k=3
    )
    assert len(recalled_open) >= 1
    assert any("AI Resume Analyzer" in m["content"] for m in recalled_open)

    # summarize_trimmed_turns falls back cleanly if Groq client raises
    class BrokenClient:
        def chat_completion(self, **kwargs):
            raise RuntimeError("network down")

    fallback_summary = summarize_trimmed_turns(
        trimmed_messages=trimmed,
        existing_summary="",
        groq_client=BrokenClient(),
        model="llama-3.3-70b-versatile",
    )
    assert "FastAPI" in fallback_summary


def test_store_error_handling_and_cleanup(tmp_path):
    store = ConversationStore(db_path=tmp_path / "errors.db")
    assert store.get_conversation("missing-id") is None

    with pytest.raises(ConversationStoreError):
        store.add_message("missing-id", "user", "Hello")

    c1 = store.create_conversation(title="Chat One")
    c2 = store.create_conversation(title="Chat Two")
    store.add_message(c1.id, "user", "Msg in 1")
    store.add_message(c2.id, "user", "Msg in 2")

    store.clear_conversation_messages(c1.id)
    assert store.get_messages(c1.id) == []
    assert len(store.get_messages(c2.id)) == 1

    store.delete_conversation(c2.id)
    assert store.get_conversation(c2.id) is None
    assert store.get_conversation(c1.id) is not None


def test_streamlit_chat_switching_refresh_and_reply_persistence(monkeypatch, tmp_path):
    db_file = tmp_path / "app_e2e.db"
    monkeypatch.setattr(config, "CHAT_DB_PATH", db_file)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mocked_test_key_123")

    store = ConversationStore(db_path=db_file)
    chat1 = store.create_conversation(title="Resume Project")
    store.add_message(chat1.id, "user", "I am developing an AI Resume Analyzer using Python.")
    store.add_message(chat1.id, "assistant", "That's a great NLP project.")

    chat2 = store.create_conversation(title="Docker Notes")
    store.add_message(chat2.id, "user", "How do I write a Dockerfile?")
    store.add_message(chat2.id, "assistant", "Start with FROM python:3.10-slim.")

    captured_payloads = []

    class FakeGroqClient:
        def __init__(self, api_key: str, **kwargs) -> None:
            self.api_key = api_key

        def chat_completion(self, messages, model, temperature=0.3, max_tokens=1024, stream=False):
            captured_payloads.append(list(messages))
            reply = "You were developing an AI Resume Analyzer using Python."
            if stream:
                return iter([reply])
            return reply

    import groq_client
    from embedding_manager import EmbeddingManager

    monkeypatch.setattr(groq_client, "GroqChatClient", FakeGroqClient)
    monkeypatch.setattr(
        EmbeddingManager,
        "_ensure_loaded",
        lambda self, status_callback=None: setattr(
            self,
            "_embed_fn",
            lambda texts: [[0.5, 0.5, 0.5, 0.5] for _ in texts],
        ),
    )

    app_path = Path(__file__).resolve().parent.parent / "app.py"

    # 1. Simulate opening/refreshing directly on Chat 1 via query param
    at = AppTest.from_file(app_path)
    at.query_params["chat_id"] = chat1.id
    at.run(timeout=30)
    assert len(at.exception) == 0
    assert any(
        "AI Resume Analyzer" in msg.markdown[0].value
        for msg in at.chat_message
        if msg.markdown
    )

    # 2. Switch to Chat 2 via sidebar conversation button
    switch_btn = next(
        b for b in at.sidebar.button if b.key == f"select_conv_{chat2.id}"
    )
    switch_btn.click().run(timeout=30)
    assert at.query_params["chat_id"] == chat2.id
    assert any(
        "Dockerfile" in msg.markdown[0].value
        for msg in at.chat_message
        if msg.markdown
    )

    # 3. Switch back to Chat 1 and ask a follow-up question
    back_btn = next(
        b for b in at.sidebar.button if b.key == f"select_conv_{chat1.id}"
    )
    back_btn.click().run(timeout=30)
    assert at.query_params["chat_id"] == chat1.id

    at.chat_input[0].set_value("What project was I developing?").run(timeout=30)
    assert len(at.exception) == 0
    assert len(captured_payloads) == 1
    sent_text = "\n".join(m["content"] for m in captured_payloads[0])
    assert "AI Resume Analyzer using Python" in sent_text
    assert "Dockerfile" not in sent_text

    # 4. Simulate full browser refresh / server restart with a fresh AppTest instance
    at_restarted = AppTest.from_file(app_path)
    at_restarted.query_params["chat_id"] = chat1.id
    at_restarted.run(timeout=30)
    persisted_msgs = store.get_messages(chat1.id)
    assert len(persisted_msgs) == 4
    assert persisted_msgs[-2].content == "What project was I developing?"
    assert persisted_msgs[-1].content == "You were developing an AI Resume Analyzer using Python."

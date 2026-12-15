"""Unit and integration tests for real-time Tavily web search and UI rendering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import config
from conversation_memory import GlobalMemoryManager
from conversation_store import ConversationStore
from embedding_manager import EmbeddingManager
from groq_client import format_live_web_prompt_section
from rag_engine import RAGEngine
from web_search import (
    WebSearchResponse,
    WebSearchResultItem,
    classify_search_parameters,
    perform_live_web_search,
    should_use_web_search,
)


@pytest.mark.parametrize(
    "question",
    [
        "Who is the current Chief Minister of Tamil Nadu?",
        "Who is the current Prime Minister of India?",
        "What are today's latest AI news?",
        "What is the latest Python version?",
        "What are the latest government job notifications in India?",
        "Tell me about current government schemes in India.",
        "What is today's stock market news?",
        "What are the current sports results in IPL?",
        "Recent scientific developments in fusion energy",
    ],
)
def test_live_questions_trigger_web_search(question: str):
    assert should_use_web_search(question) is True


@pytest.mark.parametrize(
    "question",
    [
        "Explain what is Machine Learning",
        "What is Python?",
        "Explain the difference between a list and a tuple.",
        "Solve 15 * 24 + 10",
        "What is my name?",
        "Which project am I developing?",
    ],
)
def test_educational_and_personal_questions_skip_web_search(question: str):
    assert should_use_web_search(question) is False


def test_search_parameter_classification_avoids_restrictive_dates_for_office_holders():
    cm_params = classify_search_parameters(
        "Who is the current Chief Minister of Tamil Nadu?"
    )
    assert cm_params.topic == "general"
    assert cm_params.search_depth == "advanced"
    assert cm_params.max_results == 10
    assert cm_params.include_answer is True
    assert cm_params.include_raw_content is True
    assert cm_params.time_range is None
    assert cm_params.days is None

    py_params = classify_search_parameters("What is the latest Python version?")
    assert py_params.topic == "general"
    assert py_params.time_range is None

    news_params = classify_search_parameters("What are today's latest AI news?")
    assert news_params.topic == "news"
    assert news_params.time_range == "day"
    assert news_params.days == 3

    jobs_params = classify_search_parameters(
        "What are the latest government job notifications in India?"
    )
    assert jobs_params.topic == "news"
    assert jobs_params.time_range == "month"
    assert jobs_params.days == 30


def test_perform_live_web_search_parses_authoritative_sources_and_filters_bad_urls():
    calls = []

    class FakeTavily:
        def search(self, **kwargs):
            calls.append(kwargs)
            return {
                "answer": "M. K. Stalin is the Chief Minister of Tamil Nadu.",
                "results": [
                    {
                        "title": "Bad JS URL",
                        "url": "javascript:alert(1)",
                        "content": "Should be ignored",
                        "score": 0.99,
                    },
                    {
                        "title": "Blog summary",
                        "url": "https://exampleblog.org/tn-cm",
                        "content": "Blog snippet about Tamil Nadu.",
                        "published_date": None,
                        "score": 0.91,
                    },
                    {
                        "title": "Tamil Nadu Government Portal - Chief Minister",
                        "url": "https://www.tn.gov.in/ministers/cm",
                        "content": "Official portal listing Hon'ble Chief Minister M. K. Stalin.",
                        "raw_content": "Detailed official biography and portfolio page.",
                        "published_date": "2026-01-15",
                        "score": 0.88,
                    },
                ],
            }

    resp = perform_live_web_search(
        "Who is the current Chief Minister of Tamil Nadu?",
        api_key="tvly_test_key_123",
        client=FakeTavily(),
    )

    assert len(calls) == 1
    assert calls[0]["search_depth"] == "advanced"
    assert calls[0]["max_results"] == 10
    assert calls[0]["include_answer"] is True
    assert calls[0]["include_raw_content"] is True
    assert "time_range" not in calls[0]

    assert resp.status == "success"
    assert resp.search_used is True
    assert len(resp.results) == 2  # invalid URL filtered out
    # Official .gov.in domain prioritized first
    assert resp.results[0].domain == "tn.gov.in"
    assert resp.results[0].is_authoritative is True
    assert resp.results[0].published_date == "2026-01-15"
    assert resp.results[1].published_date is None


def test_perform_live_web_search_retries_on_empty_initial_results():
    queries_sent = []

    class RetryTavily:
        def search(self, **kwargs):
            queries_sent.append(kwargs["query"])
            if len(queries_sent) == 1:
                return {"results": []}
            return {
                "answer": "Python 3.13 / latest stable release.",
                "results": [
                    {
                        "title": "Python.org Downloads",
                        "url": "https://www.python.org/downloads/",
                        "content": "Latest Python release information on python.org.",
                        "score": 0.95,
                    }
                ],
            }

    resp = perform_live_web_search(
        "What is the latest Python version?",
        api_key="tvly_test_key_123",
        client=RetryTavily(),
    )
    assert resp.status == "success"
    assert resp.refined_retry_used is True
    assert len(queries_sent) == 2
    assert len(resp.results) == 1


def test_web_search_error_handling_and_key_redaction(monkeypatch, tmp_path):
    monkeypatch.setenv("TAVILY_API_KEY", "")
    missing_resp = perform_live_web_search(
        "Who is the current Prime Minister of India?",
        api_key="",
    )
    assert missing_resp.status == "unconfigured"
    assert "TAVILY_API_KEY" in (missing_resp.error or "")

    secret = "tvly_secret_987654"

    class AuthFailTavily:
        def search(self, **kwargs):
            raise RuntimeError(f"401 Unauthorized for key {secret}")

    err_resp = perform_live_web_search(
        "What are today's latest AI news?",
        api_key=secret,
        client=AuthFailTavily(),
    )
    assert err_resp.status == "error"
    assert secret not in (err_resp.error or "")
    assert "authentication failed" in (err_resp.error or "").lower()

    class TimeoutTavily:
        def search(self, **kwargs):
            raise TimeoutError("timed out")

    to_resp = perform_live_web_search(
        "What are today's latest AI news?",
        api_key=secret,
        client=TimeoutTavily(),
    )
    assert to_resp.status == "error"
    assert "timed out" in (to_resp.error or "").lower()


def test_live_web_combined_with_global_memory_and_rag_within_budget(tmp_path):
    store = ConversationStore(db_path=tmp_path / "combo.db")
    embedder = EmbeddingManager(
        embed_fn=lambda texts: np.array(
            [[0.5, 0.5, 0.5, 0.5] for _ in texts], dtype=np.float32
        )
    )
    mem_mgr = GlobalMemoryManager(store=store, embedding_manager=embedder)
    rag_engine = RAGEngine(embedding_manager=embedder)

    # Chat 1 stores global user memory
    chat1 = store.create_conversation(title="Chat 1")
    u1 = store.add_message(chat1.id, "user", "My name is Kavinraj.")
    a1 = store.add_message(chat1.id, "assistant", "Nice to meet you, Kavinraj!")
    mem_mgr.record_interaction(chat1.id, u1.content, a1.content, u1.id, a1.id)

    # Upload an unrelated document
    rag_engine.ingest_files(
        files=[("doc.txt", b"This document discusses database indexing only.")],
        chunk_size=200,
        chunk_overlap=20,
    )

    web_resp = WebSearchResponse(
        query="Who is the current Chief Minister of Tamil Nadu?",
        executed_queries=["Who is the current Chief Minister of Tamil Nadu?"],
        search_used=True,
        search_type="general",
        search_performed_at="2026-12-15 10:00:00",
        current_date_str="December 15, 2026",
        results=[
            WebSearchResultItem(
                title="Government of Tamil Nadu - Chief Minister",
                domain="tn.gov.in",
                url="https://www.tn.gov.in/ministers/cm",
                content="M. K. Stalin is the Chief Minister of Tamil Nadu.",
                raw_content="Official government profile of Chief Minister M. K. Stalin.",
                published_date="2026-11-20",
                score=0.96,
                is_authoritative=True,
            )
        ],
        tavily_answer="M. K. Stalin is the Chief Minister of Tamil Nadu.",
        status="success",
    )

    chat2 = store.create_conversation(title="Chat 2")
    prepared = rag_engine.prepare_budgeted_request(
        user_query="Who is the current Chief Minister of Tamil Nadu?",
        chat_history=[],
        system_prompt=config.DEFAULT_SYSTEM_PROMPT,
        model="llama-3.3-70b-versatile",
        model_context_limit=8192,
        reserved_output_tokens=1024,
        safety_margin=256,
        min_score=0.99,  # unrelated doc won't match
        use_tiktoken=False,
        global_memory_manager=mem_mgr,
        active_conversation_id=chat2.id,
        web_response=web_resp,
    )

    assert prepared.can_send is True
    assert prepared.web_search_used is True
    assert prepared.web_results_count == 1
    assert prepared.trim_result.estimated_tokens_after <= prepared.trim_result.available_input_budget

    combined_prompt = "\n".join(m["content"] for m in prepared.final_messages)
    assert "Kavinraj" in combined_prompt
    assert "December 15, 2026" in combined_prompt
    assert "https://www.tn.gov.in/ministers/cm" in combined_prompt
    assert "2026-11-20" in combined_prompt
    assert "M. K. Stalin" in combined_prompt


def test_format_live_web_prompt_section_handles_failure_honestly():
    failed = WebSearchResponse(
        query="What are today's latest AI news?",
        search_used=True,
        search_type="news",
        search_performed_at="2026-12-15 10:00:00",
        current_date_str="December 15, 2026",
        status="error",
        error="Tavily API authentication failed.",
    )
    text = format_live_web_prompt_section(failed)
    assert "could not be retrieved" in text
    assert "Do NOT pretend" in text


def test_streamlit_e2e_live_search_and_educational_skip(monkeypatch, tmp_path):
    db_file = tmp_path / "web_e2e.db"
    monkeypatch.setattr(config, "CHAT_DB_PATH", db_file)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mocked_key_789")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly_mocked_key_789")

    web_calls = []

    def fake_perform_search(query: str, api_key: str | None = None, **kwargs):
        web_calls.append(query)
        return WebSearchResponse(
            query=query,
            executed_queries=[query],
            search_used=True,
            search_type="general",
            search_performed_at="2026-12-15 10:05:00",
            current_date_str="December 15, 2026",
            results=[
                WebSearchResultItem(
                    title="Tamil Nadu Official Portal",
                    domain="tn.gov.in",
                    url="https://www.tn.gov.in/",
                    content="Current Chief Minister of Tamil Nadu is M. K. Stalin.",
                    published_date="2026-12-01",
                    score=0.95,
                    is_authoritative=True,
                )
            ],
            tavily_answer="M. K. Stalin is the current Chief Minister of Tamil Nadu.",
            status="success",
        )

    class FakeGroqClient:
        def __init__(self, api_key: str, **kwargs) -> None:
            self.api_key = api_key

        def chat_completion(self, messages, model, temperature=0.3, max_tokens=1024, stream=False):
            joined = "\n".join(m["content"] for m in messages)
            if "tn.gov.in" in joined:
                reply = "Based on official sources (tn.gov.in, 2026-12-01), the Chief Minister is M. K. Stalin."
            else:
                reply = "Machine Learning is a subfield of AI where models learn patterns from data."
            return iter([reply]) if stream else reply

    import groq_client
    import web_search

    monkeypatch.setattr(web_search, "perform_live_web_search", fake_perform_search)
    monkeypatch.setattr(groq_client, "GroqChatClient", FakeGroqClient)
    monkeypatch.setattr(
        EmbeddingManager,
        "_ensure_loaded",
        lambda self, status_callback=None: setattr(
            self,
            "_embed_fn",
            lambda texts: np.array([[0.5, 0.5, 0.5, 0.5] for _ in texts], dtype=np.float32),
        ),
    )

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path)
    at.run(timeout=30)

    # 1. Time-sensitive query triggers live web search and displays Live Web Sources
    at.chat_input[0].set_value("Who is the current Chief Minister of Tamil Nadu?").run(timeout=30)
    assert len(at.exception) == 0
    assert len(web_calls) == 1
    assert any("Live Web Sources" in exp.label for exp in at.expander)

    # 2. Educational query does NOT trigger unnecessary web search
    at.chat_input[0].set_value("Explain what is Machine Learning").run(timeout=30)
    assert len(at.exception) == 0
    assert len(web_calls) == 1  # unchanged!

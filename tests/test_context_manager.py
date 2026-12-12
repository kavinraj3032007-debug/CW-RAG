"""Unit tests for token estimation, budgeting, and chronological context trimming."""

from __future__ import annotations

import pytest

import context_manager
from context_manager import (
    calculate_input_budget,
    count_total_tokens,
    estimate_tokens,
    estimate_tokens_detailed,
    trim_conversation,
)


def test_estimate_tokens_positive_and_empty():
    assert estimate_tokens("") == 0
    assert estimate_tokens("Hello world, this is a context window test.") > 0
    detailed = estimate_tokens_detailed("Hello world")
    assert detailed.tokens > 0
    assert detailed.is_estimate is True


def test_fallback_estimator_when_tiktoken_unavailable(monkeypatch):
    monkeypatch.setattr(context_manager, "tiktoken", None)
    detailed = estimate_tokens_detailed("12345678", use_tiktoken=True)
    assert detailed.method == "approximate_char_heuristic"
    assert detailed.tokens == 2
    assert detailed.is_estimate is True

    direct_fallback = estimate_tokens_detailed("12345", use_tiktoken=False)
    assert direct_fallback.method == "approximate_char_heuristic"
    assert direct_fallback.tokens == 2


def test_calculate_input_budget():
    assert calculate_input_budget(8192, 1024, 256) == 6912
    with pytest.raises(ValueError):
        calculate_input_budget(1000, 800, 300)
    with pytest.raises(ValueError):
        calculate_input_budget(0, 100, 10)


def test_oldest_complete_turns_removed_first_and_chronological():
    history = [
        {"role": "user", "content": "Turn 1 question " + ("alpha " * 30)},
        {"role": "assistant", "content": "Turn 1 answer " + ("beta " * 30)},
        {"role": "user", "content": "Turn 2 question " + ("gamma " * 30)},
        {"role": "assistant", "content": "Turn 2 answer " + ("delta " * 30)},
        {"role": "user", "content": "Latest short question?"},
    ]
    system_prompt = "You are concise."

    # Pick a tight budget that fits system + turn 2 + latest user, but not turn 1.
    turn2_plus_latest = count_total_tokens(
        messages=history[2:],
        system_prompt=system_prompt,
        use_tiktoken=False,
    ).total_tokens
    full_tokens = count_total_tokens(
        messages=history,
        system_prompt=system_prompt,
        use_tiktoken=False,
    ).total_tokens

    budget = turn2_plus_latest + 10
    assert budget < full_tokens

    result = trim_conversation(
        messages=history,
        system_prompt=system_prompt,
        model_context_limit=budget + 100 + 20,
        reserved_output_tokens=100,
        safety_margin=20,
        use_tiktoken=False,
    )

    assert result.can_send is True
    assert result.trimmed is True
    assert result.removed_turns_count == 1
    assert result.removed_messages_count == 2
    assert result.estimated_tokens_after <= result.available_input_budget
    assert result.estimated_tokens_before == full_tokens

    # System prompt preserved at index 0
    assert result.final_messages[0] == {"role": "system", "content": system_prompt}

    # Turn 1 removed; Turn 2 and Latest question remain in chronological order
    contents = [m["content"] for m in result.retained_history]
    assert not any("Turn 1" in c for c in contents)
    assert contents[0].startswith("Turn 2 question")
    assert contents[1].startswith("Turn 2 answer")
    assert contents[2] == "Latest short question?"


def test_incomplete_history_handled_safely():
    history = [
        {"role": "assistant", "content": "Orphan greeting " + ("word " * 25)},
        {"role": "user", "content": "Unanswered old question " + ("word " * 25)},
        {"role": "user", "content": "Current question"},
    ]
    min_tokens = count_total_tokens(
        messages=[history[-1]],
        system_prompt="System",
        use_tiktoken=False,
    ).total_tokens

    result = trim_conversation(
        messages=history,
        system_prompt="System",
        model_context_limit=min_tokens + 60,
        reserved_output_tokens=40,
        safety_margin=10,
        use_tiktoken=False,
    )
    assert result.can_send is True
    assert result.retained_history == [{"role": "user", "content": "Current question"}]
    assert result.removed_messages_count == 2


def test_oversized_latest_user_message_rejected():
    history = [
        {"role": "user", "content": "Old turn"},
        {"role": "assistant", "content": "Old reply"},
        {"role": "user", "content": "Oversized input " * 100},
    ]

    result = trim_conversation(
        messages=history,
        system_prompt="You are a helpful assistant.",
        model_context_limit=300,
        reserved_output_tokens=100,
        safety_margin=50,
        use_tiktoken=False,
    )

    assert result.can_send is False
    assert result.error is not None
    assert "exceeds available input budget" in result.error
    assert result.retained_history[-1]["content"].startswith("Oversized input")
    assert result.final_messages[0]["role"] == "system"


def test_rag_context_included_in_budget_calculation():
    history = [{"role": "user", "content": "Summarize the document."}]
    rag_context = "Retrieved chunk content. " * 60

    without_rag = count_total_tokens(
        messages=history,
        system_prompt="Be accurate.",
        rag_context="",
        use_tiktoken=False,
    )
    with_rag = count_total_tokens(
        messages=history,
        system_prompt="Be accurate.",
        rag_context=rag_context,
        use_tiktoken=False,
    )
    assert with_rag.total_tokens > without_rag.total_tokens
    assert with_rag.rag_tokens > 0

    # Budget enough for query without RAG, but too small when RAG is included -> never sendable
    tight_limit = without_rag.total_tokens + 20 + 100 + 20
    result = trim_conversation(
        messages=history,
        system_prompt="Be accurate.",
        model_context_limit=tight_limit,
        reserved_output_tokens=100,
        safety_margin=20,
        rag_context=rag_context,
        use_tiktoken=False,
    )
    assert result.can_send is False
    assert result.estimated_tokens_after > result.available_input_budget

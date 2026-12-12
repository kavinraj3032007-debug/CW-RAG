"""Context window token estimation, budgeting, and chronological turn trimming."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

try:
    import tiktoken
except ImportError:  # pragma: no cover - covered via fallback tests
    tiktoken = None  # type: ignore[assignment]

# Approximate framing overhead per chat message (role markers + separators)
# and per-request priming tokens used by chat-completion APIs.
MESSAGE_OVERHEAD_TOKENS = 4
REQUEST_PRIMING_TOKENS = 2
APPROX_CHARS_PER_TOKEN = 4


@dataclass(frozen=True)
class TokenEstimate:
    """Estimated token count with explicit estimator metadata."""

    tokens: int
    method: str
    is_estimate: bool = True


@dataclass(frozen=True)
class TokenCountBreakdown:
    """Detailed token estimate breakdown for a chat request."""

    total_tokens: int
    system_tokens: int
    history_tokens: int
    latest_user_tokens: int
    rag_tokens: int
    priming_tokens: int
    method: str
    is_estimate: bool = True


@dataclass
class TrimResult:
    """Result of fitting conversation history and RAG context into input budget."""

    final_messages: list[dict[str, str]]
    retained_history: list[dict[str, str]]
    system_prompt: str
    removed_messages_count: int
    removed_turns_count: int
    estimated_tokens_before: int
    estimated_tokens_after: int
    available_input_budget: int
    remaining_input_budget: int
    rag_tokens: int
    method: str
    is_estimate: bool = True
    trimmed: bool = False
    warning: str | None = None
    can_send: bool = True
    error: str | None = None


@dataclass(frozen=True)
class ContextStats:
    """Structured context monitoring metrics for the dashboard UI."""

    model: str
    context_limit: int
    context_limit_source: str
    context_limit_is_estimate: bool
    estimated_input_tokens: int
    reserved_output_tokens: int
    safety_margin: int
    available_input_budget: int
    remaining_input_budget: int
    usage_ratio: float
    retained_messages_count: int
    removed_messages_count: int
    removed_turns_count: int
    rag_chunks_count: int
    estimator_method: str
    is_token_estimate: bool = True
    warning: str | None = None


class TokenEstimator:
    """Token estimator using tiktoken when available with a character heuristic fallback."""

    def __init__(
        self,
        model: str | None = None,
        encoder: Any | None = None,
        use_tiktoken: bool = True,
    ) -> None:
        self._encoder = encoder
        self._method = "approximate_char_heuristic"

        if self._encoder is not None:
            self._method = "custom_encoder"
            return

        if use_tiktoken and tiktoken is not None:
            try:
                if model:
                    try:
                        self._encoder = tiktoken.encoding_for_model(model)
                        self._method = f"tiktoken_{self._encoder.name}"
                        return
                    except KeyError:
                        pass
                self._encoder = tiktoken.get_encoding("cl100k_base")
                self._method = "tiktoken_cl100k_base"
            except Exception:
                self._encoder = None
                self._method = "approximate_char_heuristic"

    @property
    def method(self) -> str:
        """Return the active estimation method label."""
        return self._method

    def estimate_text(self, text: str) -> int:
        """Estimate token count for a single string.

        Fallback heuristic: 1 token per ~4 characters (rounded up, minimum 1 for
        non-empty text, 0 for empty text). All counts are estimates.
        """
        if not text:
            return 0
        if self._encoder is not None:
            try:
                return len(self._encoder.encode(text))
            except Exception:
                pass
        return max(1, math.ceil(len(text) / APPROX_CHARS_PER_TOKEN))

    def estimate_message(self, message: Mapping[str, Any]) -> int:
        """Estimate token count for a chat message including framing overhead."""
        role = str(message.get("role", ""))
        content = str(message.get("content", ""))
        return (
            MESSAGE_OVERHEAD_TOKENS
            + self.estimate_text(role)
            + self.estimate_text(content)
        )


def estimate_tokens(
    text_or_messages: str | Sequence[Mapping[str, Any]],
    model: str | None = None,
    encoder: Any | None = None,
    use_tiktoken: bool = True,
) -> int:
    """Estimate tokens for a plain string or a sequence of chat messages."""
    estimator = TokenEstimator(
        model=model,
        encoder=encoder,
        use_tiktoken=use_tiktoken,
    )
    if isinstance(text_or_messages, str):
        return estimator.estimate_text(text_or_messages)
    if not text_or_messages:
        return 0
    return (
        sum(estimator.estimate_message(msg) for msg in text_or_messages)
        + REQUEST_PRIMING_TOKENS
    )


def estimate_tokens_detailed(
    text_or_messages: str | Sequence[Mapping[str, Any]],
    model: str | None = None,
    encoder: Any | None = None,
    use_tiktoken: bool = True,
) -> TokenEstimate:
    """Estimate tokens and return explicit estimate metadata."""
    estimator = TokenEstimator(
        model=model,
        encoder=encoder,
        use_tiktoken=use_tiktoken,
    )
    if isinstance(text_or_messages, str):
        count = estimator.estimate_text(text_or_messages)
    elif not text_or_messages:
        count = 0
    else:
        count = (
            sum(estimator.estimate_message(msg) for msg in text_or_messages)
            + REQUEST_PRIMING_TOKENS
        )
    return TokenEstimate(tokens=count, method=estimator.method, is_estimate=True)


def calculate_input_budget(
    model_context_limit: int,
    reserved_output_tokens: int,
    safety_margin: int,
) -> int:
    """Compute available input token budget:

    available_input_budget = model_context_limit - reserved_output_tokens - safety_margin
    """
    if model_context_limit <= 0:
        raise ValueError("model_context_limit must be greater than 0.")
    if reserved_output_tokens < 0:
        raise ValueError("reserved_output_tokens cannot be negative.")
    if safety_margin < 0:
        raise ValueError("safety_margin cannot be negative.")

    budget = model_context_limit - reserved_output_tokens - safety_margin
    if budget <= 0:
        raise ValueError(
            "Available input budget must be positive "
            "(model_context_limit - reserved_output_tokens - safety_margin > 0)."
        )
    return budget


def count_total_tokens(
    messages: Sequence[Mapping[str, Any]],
    system_prompt: str = "",
    rag_context: str = "",
    model: str | None = None,
    encoder: Any | None = None,
    use_tiktoken: bool = True,
) -> TokenCountBreakdown:
    """Estimate total tokens across system prompt, messages, RAG context, and priming."""
    estimator = TokenEstimator(
        model=model,
        encoder=encoder,
        use_tiktoken=use_tiktoken,
    )

    clean_system = (system_prompt or "").strip()
    system_tokens = (
        estimator.estimate_message({"role": "system", "content": clean_system})
        if clean_system
        else 0
    )

    msg_list = list(messages)
    latest_user_idx = _find_latest_user_index(msg_list)

    history_tokens = 0
    latest_user_tokens = 0
    for idx, msg in enumerate(msg_list):
        msg_tokens = estimator.estimate_message(msg)
        if idx == latest_user_idx:
            latest_user_tokens += msg_tokens
        else:
            history_tokens += msg_tokens

    rag_tokens = estimator.estimate_text(rag_context) if rag_context else 0
    priming_tokens = (
        REQUEST_PRIMING_TOKENS
        if (clean_system or msg_list or rag_context)
        else 0
    )
    total_tokens = (
        system_tokens
        + history_tokens
        + latest_user_tokens
        + rag_tokens
        + priming_tokens
    )

    return TokenCountBreakdown(
        total_tokens=total_tokens,
        system_tokens=system_tokens,
        history_tokens=history_tokens,
        latest_user_tokens=latest_user_tokens,
        rag_tokens=rag_tokens,
        priming_tokens=priming_tokens,
        method=estimator.method,
        is_estimate=True,
    )


def _find_latest_user_index(messages: Sequence[Mapping[str, Any]]) -> int | None:
    """Return the index of the latest user message, or None if absent."""
    for idx in range(len(messages) - 1, -1, -1):
        if str(messages[idx].get("role", "")).lower() == "user":
            return idx
    return None


def _group_removable_turns(
    prior_messages: Sequence[dict[str, str]],
) -> list[tuple[list[dict[str, str]], int]]:
    """Group messages prior to the latest user message into chronological removal units.

    A complete user+assistant pair is grouped as one turn (counts as 1 turn removed).
    Orphan messages (e.g. an unanswered older user message or leading assistant message)
    are each grouped as a single removable unit so incomplete history is handled safely.
    """
    units: list[tuple[list[dict[str, str]], int]] = []
    idx = 0
    total = len(prior_messages)
    while idx < total:
        current = prior_messages[idx]
        if (
            current["role"] == "user"
            and idx + 1 < total
            and prior_messages[idx + 1]["role"] == "assistant"
        ):
            units.append(([current, prior_messages[idx + 1]], 1))
            idx += 2
        else:
            turn_delta = 1 if current["role"] == "user" else 0
            units.append(([current], turn_delta))
            idx += 1
    return units


def trim_conversation(
    messages: Sequence[Mapping[str, Any]],
    system_prompt: str,
    model_context_limit: int,
    reserved_output_tokens: int,
    safety_margin: int,
    rag_context: str = "",
    model: str | None = None,
    encoder: Any | None = None,
    use_tiktoken: bool = True,
    warning_threshold: float = 0.80,
) -> TrimResult:
    """Trim oldest complete conversation turns to fit within the available input budget.

    Guarantees:
    - Preserves chronological message order.
    - Never removes the system prompt.
    - Never removes the latest user message.
    - Includes retrieved RAG context in the same input budget calculation.
    - Rejects sending if the minimum required payload (system + latest user [+ RAG])
      exceeds available_input_budget.
    """
    budget = calculate_input_budget(
        model_context_limit=model_context_limit,
        reserved_output_tokens=reserved_output_tokens,
        safety_margin=safety_margin,
    )

    clean_system = (system_prompt or "").strip()
    normalized_messages: list[dict[str, str]] = [
        {"role": str(m.get("role", "")).lower(), "content": str(m.get("content", ""))}
        for m in messages
        if str(m.get("role", "")).lower() != "system"
    ]

    before_breakdown = count_total_tokens(
        messages=normalized_messages,
        system_prompt=clean_system,
        rag_context=rag_context,
        model=model,
        encoder=encoder,
        use_tiktoken=use_tiktoken,
    )

    latest_user_idx = _find_latest_user_index(normalized_messages)
    if latest_user_idx is None:
        return TrimResult(
            final_messages=[],
            retained_history=[],
            system_prompt=clean_system,
            removed_messages_count=0,
            removed_turns_count=0,
            estimated_tokens_before=before_breakdown.total_tokens,
            estimated_tokens_after=before_breakdown.total_tokens,
            available_input_budget=budget,
            remaining_input_budget=budget - before_breakdown.total_tokens,
            rag_tokens=before_breakdown.rag_tokens,
            method=before_breakdown.method,
            is_estimate=True,
            trimmed=False,
            warning=None,
            can_send=False,
            error="No user message found to send.",
        )

    prior_messages = normalized_messages[:latest_user_idx]
    protected_tail = normalized_messages[latest_user_idx:]

    turn_units = _group_removable_turns(prior_messages)
    removed_messages_count = 0
    removed_turns_count = 0

    current_messages = list(normalized_messages)
    current_breakdown = before_breakdown

    while current_breakdown.total_tokens > budget and turn_units:
        dropped_msgs, dropped_turns = turn_units.pop(0)
        removed_messages_count += len(dropped_msgs)
        removed_turns_count += dropped_turns

        rebuilt_prior = [msg for unit_msgs, _ in turn_units for msg in unit_msgs]
        current_messages = rebuilt_prior + protected_tail
        current_breakdown = count_total_tokens(
            messages=current_messages,
            system_prompt=clean_system,
            rag_context=rag_context,
            model=model,
            encoder=encoder,
            use_tiktoken=use_tiktoken,
        )

    final_messages: list[dict[str, str]] = []
    if clean_system:
        final_messages.append({"role": "system", "content": clean_system})
    final_messages.extend(current_messages)

    remaining = budget - current_breakdown.total_tokens
    trimmed = removed_messages_count > 0

    if current_breakdown.total_tokens > budget:
        error_msg = (
            f"Request exceeds available input budget ({current_breakdown.total_tokens} est. tokens > "
            f"{budget} budget) even after removing all prior conversation turns. "
            "Shorten your message, reduce the system prompt, or reduce retrieved document context."
        )
        return TrimResult(
            final_messages=final_messages,
            retained_history=current_messages,
            system_prompt=clean_system,
            removed_messages_count=removed_messages_count,
            removed_turns_count=removed_turns_count,
            estimated_tokens_before=before_breakdown.total_tokens,
            estimated_tokens_after=current_breakdown.total_tokens,
            available_input_budget=budget,
            remaining_input_budget=remaining,
            rag_tokens=current_breakdown.rag_tokens,
            method=current_breakdown.method,
            is_estimate=True,
            trimmed=trimmed,
            warning=error_msg,
            can_send=False,
            error=error_msg,
        )

    warnings: list[str] = []
    if trimmed:
        warnings.append(
            f"Trimmed {removed_turns_count} oldest turn(s) "
            f"({removed_messages_count} message(s)) to fit within the {budget}-token input budget "
            f"({before_breakdown.total_tokens} -> {current_breakdown.total_tokens} est. tokens)."
        )
    usage_ratio = current_breakdown.total_tokens / budget if budget > 0 else 1.0
    if usage_ratio >= warning_threshold:
        warnings.append(
            f"Estimated input budget usage is high ({usage_ratio * 100:.0f}% of {budget} tokens)."
        )

    return TrimResult(
        final_messages=final_messages,
        retained_history=current_messages,
        system_prompt=clean_system,
        removed_messages_count=removed_messages_count,
        removed_turns_count=removed_turns_count,
        estimated_tokens_before=before_breakdown.total_tokens,
        estimated_tokens_after=current_breakdown.total_tokens,
        available_input_budget=budget,
        remaining_input_budget=remaining,
        rag_tokens=current_breakdown.rag_tokens,
        method=current_breakdown.method,
        is_estimate=True,
        trimmed=trimmed,
        warning=" ".join(warnings) if warnings else None,
        can_send=True,
        error=None,
    )


def get_context_stats(
    model: str,
    context_limit: int,
    context_limit_source: str,
    context_limit_is_estimate: bool,
    reserved_output_tokens: int,
    safety_margin: int,
    trim_result: TrimResult | None = None,
    rag_chunks_count: int = 0,
    estimated_input_tokens: int = 0,
    retained_messages_count: int = 0,
    estimator_method: str = "tiktoken_cl100k_base",
) -> ContextStats:
    """Build a ContextStats snapshot for UI dashboard rendering."""
    budget = calculate_input_budget(
        model_context_limit=context_limit,
        reserved_output_tokens=reserved_output_tokens,
        safety_margin=safety_margin,
    )

    if trim_result is not None:
        used = trim_result.estimated_tokens_after
        remaining = trim_result.remaining_input_budget
        retained = len(trim_result.retained_history)
        removed_msgs = trim_result.removed_messages_count
        removed_turns = trim_result.removed_turns_count
        method = trim_result.method
        warning = trim_result.warning
    else:
        used = estimated_input_tokens
        remaining = budget - used
        retained = retained_messages_count
        removed_msgs = 0
        removed_turns = 0
        method = estimator_method
        usage = used / budget if budget > 0 else 0.0
        warning = (
            f"Estimated input budget usage is high ({usage * 100:.0f}% of {budget} tokens)."
            if usage >= 0.80
            else None
        )

    usage_ratio = max(0.0, min(1.0, used / budget)) if budget > 0 else 1.0

    return ContextStats(
        model=model,
        context_limit=context_limit,
        context_limit_source=context_limit_source,
        context_limit_is_estimate=context_limit_is_estimate,
        estimated_input_tokens=used,
        reserved_output_tokens=reserved_output_tokens,
        safety_margin=safety_margin,
        available_input_budget=budget,
        remaining_input_budget=remaining,
        usage_ratio=usage_ratio,
        retained_messages_count=retained,
        removed_messages_count=removed_msgs,
        removed_turns_count=removed_turns,
        rag_chunks_count=rag_chunks_count,
        estimator_method=method,
        is_token_estimate=True,
        warning=warning,
    )

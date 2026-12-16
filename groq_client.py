"""Official Groq Python SDK client wrapper with secret-safe error handling."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Iterator, Sequence

if TYPE_CHECKING:
    from url_reader import UrlReadResponse
    from web_search import WebSearchResponse

from groq import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    Groq,
    NotFoundError,
    RateLimitError,
)

from config import PLACEHOLDER_API_KEYS


class GroqClientError(RuntimeError):
    """User-safe exception raised when Groq API communication fails."""


@dataclass(frozen=True)
class ModelCheckResult:
    """Result of verifying whether a selected model exists on the Groq account."""

    available: bool
    message: str
    available_models: list[str]


def _sanitize_error_detail(detail: str, api_key: str) -> str:
    """Ensure API key material is never leaked into surfaced error strings."""
    cleaned = str(detail or "").strip()
    if api_key and api_key in cleaned:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    return cleaned


class GroqChatClient:
    """Wrapper around the official Groq SDK for chat completions and model checks."""

    def __init__(
        self,
        api_key: str,
        client: Any | None = None,
        timeout: float = 60.0,
    ) -> None:
        cleaned_key = (api_key or "").strip()
        if client is None:
            if not cleaned_key or cleaned_key.lower() in PLACEHOLDER_API_KEYS:
                raise GroqClientError(
                    "Groq API key is not configured. Set GROQ_API_KEY in your .env file."
                )
            self._client = Groq(api_key=cleaned_key, timeout=timeout)
        else:
            self._client = client
        self._api_key = cleaned_key

    def _translate_exception(self, exc: Exception, model: str = "") -> GroqClientError:
        """Convert Groq SDK exceptions into clear, user-safe messages."""
        if isinstance(exc, AuthenticationError):
            return GroqClientError(
                "Authentication failed with Groq. Verify that GROQ_API_KEY in .env is valid and active."
            )
        if isinstance(exc, NotFoundError):
            model_hint = f" '{model}'" if model else ""
            return GroqClientError(
                f"Selected model{model_hint} was not found or is unavailable for your Groq account. "
                "Verify the model ID in the sidebar or check available account models."
            )
        if isinstance(exc, BadRequestError):
            safe_detail = _sanitize_error_detail(str(exc), self._api_key)
            if "model" in safe_detail.lower():
                return GroqClientError(
                    f"Groq rejected the request for model '{model}': {safe_detail}"
                )
            return GroqClientError(
                f"Groq rejected the chat request parameters: {safe_detail}"
            )
        if isinstance(exc, RateLimitError):
            return GroqClientError(
                "Groq rate limit reached. Please wait a moment and try again, or shorten your prompt."
            )
        if isinstance(exc, APITimeoutError):
            return GroqClientError(
                "The request to Groq timed out. Please try again."
            )
        if isinstance(exc, APIConnectionError):
            return GroqClientError(
                "Could not connect to Groq API. Check your internet connection or firewall settings."
            )
        if isinstance(exc, APIStatusError):
            status = getattr(exc, "status_code", "unknown")
            return GroqClientError(
                f"Groq API returned an unexpected HTTP error (status {status}). Please try again."
            )
        if isinstance(exc, APIError):
            return GroqClientError(
                "Groq API encountered an error while processing the request."
            )
        return GroqClientError(
            "Unexpected error while communicating with Groq."
        )

    def list_models(self) -> list[str]:
        """Return sorted model IDs available to the configured Groq account."""
        try:
            response = self._client.models.list()
            data = getattr(response, "data", []) or []
            model_ids = sorted(
                {
                    str(item.id)
                    for item in data
                    if getattr(item, "id", None)
                }
            )
            return model_ids
        except Exception as exc:
            raise self._translate_exception(exc) from exc

    def verify_model_available(self, model: str) -> ModelCheckResult:
        """Check whether the requested model is present in the Groq account.

        Never substitutes a different model silently.
        """
        target = (model or "").strip()
        if not target:
            return ModelCheckResult(
                available=False,
                message="No Groq model name was specified.",
                available_models=[],
            )

        available_models = self.list_models()
        if target in available_models:
            return ModelCheckResult(
                available=True,
                message=f"Model '{target}' is available on your Groq account.",
                available_models=available_models,
            )

        return ModelCheckResult(
            available=False,
            message=(
                f"Model '{target}' is not listed among your Groq account's available models. "
                "Please choose an available model explicitly."
            ),
            available_models=available_models,
        )

    def chat_completion(
        self,
        messages: Sequence[dict[str, str]],
        model: str,
        temperature: float = 0.3,
        max_tokens: int = 1024,
        stream: bool = False,
    ) -> str | Iterator[str]:
        """Execute a chat completion via the official Groq SDK."""
        target_model = (model or "").strip()
        if not target_model:
            raise GroqClientError("A valid Groq model name is required.")
        if not messages:
            raise GroqClientError("Cannot send an empty message list to Groq.")

        formatted_messages = [
            {"role": str(m["role"]), "content": str(m["content"])}
            for m in messages
        ]

        if stream:
            return self._stream_chat_completion(
                messages=formatted_messages,
                model=target_model,
                temperature=temperature,
                max_tokens=max_tokens,
            )

        try:
            response = self._client.chat.completions.create(
                model=target_model,
                messages=formatted_messages,
                temperature=float(temperature),
                max_tokens=int(max_tokens),
                stream=False,
            )
            choices = getattr(response, "choices", None) or []
            if not choices:
                raise GroqClientError("Groq returned an empty response with no choices.")
            content = getattr(choices[0].message, "content", None)
            if content is None:
                return ""
            return str(content)
        except GroqClientError:
            raise
        except Exception as exc:
            raise self._translate_exception(exc, model=target_model) from exc

    def _stream_chat_completion(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> Iterator[str]:
        """Stream text chunks from Groq chat completions safely."""
        try:
            stream_response = self._client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=float(temperature),
                max_tokens=int(max_tokens),
                stream=True,
            )
        except Exception as exc:
            raise self._translate_exception(exc, model=model) from exc

        try:
            for chunk in stream_response:
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                content = getattr(delta, "content", None) if delta is not None else None
                if content:
                    yield str(content)
        except Exception as exc:
            raise self._translate_exception(exc, model=model) from exc


def format_live_web_prompt_section(
    web_response: WebSearchResponse,
    max_results_in_prompt: int = 8,
    max_raw_chars_per_source: int = 700,
) -> str:
    """Format fresh Tavily search results, dates, and URLs for Groq grounding."""
    current_date = web_response.current_date_str or datetime.now().strftime("%B %d, %Y")
    performed_at = web_response.search_performed_at or datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    if web_response.status in {"error", "unconfigured", "empty"} or not web_response.results:
        reason = web_response.error or "No usable live web search results were retrieved."
        return (
            f"### Live Internet Search Status (Current Date: {current_date})\n"
            f"A live web search was required for this question, but live results could not be retrieved.\n"
            f"Reason: {reason}\n"
            "Instructions:\n"
            "- Clearly inform the user that live internet information could not be retrieved right now.\n"
            "- Do NOT pretend that live information was verified, and do NOT invent facts, dates, or source URLs.\n"
            "- Do not present outdated training data as current without explicitly warning it may be outdated."
        )

    lines: list[str] = [
        f"### Live Internet Search Results (Current Date: {current_date})",
        f"Search Performed: {performed_at} | Search Type: {web_response.search_type} | Results: {len(web_response.results)}",
        "Instructions:",
        "- Prioritize these fresh web search results over outdated training knowledge, old conversation memory, or uploaded document RAG when answering time-sensitive or current-fact questions.",
        "- Still preserve personal user context from Global User Memory when relevant.",
        "- Prefer official government domains (.gov, .gov.in, .nic.in) and trusted news/official documentation.",
        "- Mention the relevant date/publication date and cite source names with clickable markdown URLs where available.",
        "- Never invent facts, publication dates, figures, or URLs. If sources disagree, explain the disagreement clearly.",
        "- Clearly distinguish historical facts from current status.",
    ]

    if web_response.tavily_answer:
        lines.append(f"\nTavily Search Summary:\n{web_response.tavily_answer}")

    selected = web_response.results[: max(1, int(max_results_in_prompt))]
    for idx, item in enumerate(selected, start=1):
        auth_tag = " [Authoritative/Official]" if item.is_authoritative else ""
        pub = item.published_date or "Not provided"
        block = [
            f"\n[Web Source {idx}{auth_tag}]",
            f"Title: {item.title}",
            f"Domain: {item.domain}",
            f"Publication Date: {pub}",
            f"URL: {item.url}",
            f"Relevance Score: {item.score:.2f}",
            f"Summary: {item.content}",
        ]
        if item.raw_content and max_raw_chars_per_source > 0:
            raw_excerpt = " ".join(item.raw_content.split())
            if len(raw_excerpt) > max_raw_chars_per_source:
                raw_excerpt = raw_excerpt[: max_raw_chars_per_source - 3].rstrip() + "..."
            block.append(f"Detailed Website Content: {raw_excerpt}")
        lines.extend(block)

    return "\n".join(lines)


def format_url_prompt_section(
    url_response: UrlReadResponse,
    max_chars: int = 12000,
) -> str:
    """Format extracted webpage/PDF content for strictly grounded Groq explanation."""
    target_url = url_response.normalized_url or url_response.url

    if not url_response.success or not url_response.content.strip():
        reason = url_response.error or "No readable content could be extracted from the URL."
        return (
            "### Webpage / URL Extraction Status\n"
            f"Target URL: {target_url}\n"
            "Status: EXTRACTION FAILED\n"
            f"Reason: {reason}\n"
            "Strict Instructions:\n"
            "- Inform the user clearly that the webpage could not be read and state the exact reason above.\n"
            "- Do NOT invent, guess, or fabricate any webpage content, summary, or details."
        )

    body = url_response.content.strip()
    if len(body) > max_chars:
        body = body[: max_chars - 3].rstrip() + "..."

    headings_str = (
        ", ".join(url_response.headings[:15])
        if url_response.headings
        else "None detected"
    )
    source_note = (
        "Loaded from conversation URL memory (previously fetched in this chat)"
        if url_response.is_from_memory
        else f"Fetched live ({url_response.fetched_at})"
    )

    return (
        "### Extracted Webpage / Document URL Content\n"
        f"Source URL: {target_url}\n"
        f"Page Title: {url_response.title or 'Untitled'}\n"
        f"Content Type: {url_response.content_type} | Extraction Method: {url_response.extraction_method}\n"
        f"Retrieval Status: {source_note}\n"
        f"Key Headings: {headings_str}\n\n"
        "Strict Instructions:\n"
        "- Answer the user's question using ONLY the extracted URL content provided below.\n"
        "- Provide a clear summary, key takeaways, or detailed explanation matching what the user asked.\n"
        "- Always cite and display the exact Source URL in your response.\n"
        "- If the user asks about something not present in the extracted content, state clearly that it is not mentioned on the webpage.\n\n"
        f"Extracted Content:\n{body}"
    )
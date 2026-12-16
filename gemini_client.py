"""Official Google GenAI (Gemini API) SDK client wrapper with safe retries and error handling."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Iterator, Sequence

if TYPE_CHECKING:
    from url_reader import UrlReadResponse
    from web_search import WebSearchResponse

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from config import PLACEHOLDER_API_KEYS


class GeminiClientError(RuntimeError):
    """User-safe exception raised when Gemini API communication fails."""


@dataclass(frozen=True)
class ModelCheckResult:
    """Result of verifying whether a selected Gemini model exists."""

    available: bool
    message: str
    available_models: list[str]


def _sanitize_error_detail(detail: str, api_key: str) -> str:
    """Ensure API key material is never leaked into surfaced error strings."""
    cleaned = str(detail or "").strip()
    if api_key and api_key in cleaned:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    return cleaned


def _normalize_gemini_model_name(model: str) -> str:
    """Strip optional 'models/' prefix while preserving exact user-selected model ID."""
    clean = (model or "").strip()
    if clean.startswith("models/"):
        return clean[len("models/") :]
    return clean


def _build_gemini_contents(
    messages: Sequence[dict[str, str]],
) -> tuple[str, list[types.Content]]:
    """Convert standard role/content chat messages into Gemini system instruction + Content list."""
    system_parts: list[str] = []
    merged_turns: list[tuple[str, str]] = []

    for msg in messages:
        role = str(msg.get("role", "")).strip().lower()
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        if role == "system":
            system_parts.append(content)
            continue

        gemini_role = "model" if role == "assistant" else "user"
        if merged_turns and merged_turns[-1][0] == gemini_role:
            prev_role, prev_text = merged_turns[-1]
            merged_turns[-1] = (prev_role, f"{prev_text}\n\n{content}")
        else:
            merged_turns.append((gemini_role, content))

    contents = [
        types.Content(
            role=role,
            parts=[types.Part.from_text(text=text)],
        )
        for role, text in merged_turns
    ]
    return "\n\n".join(system_parts), contents


def _is_context_overflow_error(detail: str) -> bool:
    low = (detail or "").lower()
    return any(
        cue in low
        for cue in (
            "token",
            "context length",
            "exceeds the maximum",
            "payload size",
            "request size",
            "too many input tokens",
            "input_token_limit",
        )
    )


def _is_transient_error(detail: str, status_code: int | None = None) -> bool:
    if status_code in {408, 500, 502, 503, 504}:
        return True
    low = (detail or "").lower()
    return any(
        cue in low
        for cue in (
            "timeout",
            "timed out",
            "deadline exceeded",
            "temporarily unavailable",
            "service unavailable",
            "internal error",
            "connection reset",
        )
    )


class GeminiChatClient:
    """Wrapper around the official google-genai SDK for Gemini completions and model checks."""

    def __init__(
        self,
        api_key: str,
        client: Any | None = None,
        timeout: float = 60.0,
    ) -> None:
        cleaned_key = (api_key or "").strip()
        if client is None:
            if not cleaned_key or cleaned_key.lower() in PLACEHOLDER_API_KEYS:
                raise GeminiClientError(
                    "Gemini API key is not configured. Set GEMINI_API_KEY in your .env file."
                )
            timeout_ms = max(5000, int(float(timeout) * 1000))
            self._client = genai.Client(
                api_key=cleaned_key,
                http_options=types.HttpOptions(timeout=timeout_ms),
            )
        else:
            self._client = client
        self._api_key = cleaned_key

    def _translate_exception(self, exc: Exception, model: str = "") -> GeminiClientError:
        """Convert Gemini SDK exceptions into clear, user-safe messages."""
        safe_detail = _sanitize_error_detail(str(exc), self._api_key)
        low = safe_detail.lower()
        status_code = getattr(exc, "code", None)

        if isinstance(exc, TimeoutError) or "timed out" in low or "deadline" in low:
            return GeminiClientError(
                "The request to Gemini API timed out. Try shortening the prompt or retrying."
            )

        if isinstance(exc, genai_errors.APIError):
            if (
                status_code in {401, 403}
                or "api_key_invalid" in low
                or "api key not valid" in low
                or "permission_denied" in low
            ):
                return GeminiClientError(
                    "Authentication failed with Gemini API. Verify that GEMINI_API_KEY in .env is valid and active."
                )
            if status_code == 404 or "not_found" in low:
                model_hint = f" '{model}'" if model else ""
                return GeminiClientError(
                    f"Selected Gemini model{model_hint} was not found or is unavailable for your API key. "
                    "Choose a valid model in the sidebar (e.g., gemini-2.5-flash)."
                )
            if status_code == 429 or "resource_exhausted" in low or "quota" in low:
                return GeminiClientError(
                    "Gemini API rate limit or quota reached. Please wait a moment and try again."
                )
            if status_code == 400 or "invalid_argument" in low:
                if _is_context_overflow_error(low):
                    return GeminiClientError(
                        "The request exceeded Gemini's input token or payload limit even after trimming older context."
                    )
                return GeminiClientError(
                    f"Gemini API rejected the request parameters for model '{model}': {safe_detail}"
                )
            if status_code in {500, 502, 503, 504}:
                return GeminiClientError(
                    f"Gemini API is temporarily unavailable (HTTP {status_code}). Please try again."
                )
            return GeminiClientError(
                f"Gemini API error ({status_code or 'unknown'}): {safe_detail}"
            )

        return GeminiClientError(
            f"Unexpected error while communicating with Gemini API: {safe_detail or 'Unknown error.'}"
        )

    def list_models(self) -> list[str]:
        """Return sorted Gemini model IDs supporting generateContent."""
        try:
            model_ids: set[str] = set()
            for item in self._client.models.list():
                raw_name = getattr(item, "name", None)
                if not raw_name:
                    continue
                clean_name = _normalize_gemini_model_name(str(raw_name))
                if not clean_name.startswith("gemini-"):
                    continue
                methods = getattr(item, "supported_actions", None) or getattr(
                    item, "supported_generation_methods", None
                )
                if methods and "generateContent" not in methods:
                    continue
                model_ids.add(clean_name)
            return sorted(model_ids)
        except Exception as exc:
            raise self._translate_exception(exc) from exc

    def verify_model_available(self, model: str) -> ModelCheckResult:
        """Check whether the requested model is available without substituting another model."""
        target = _normalize_gemini_model_name(model)
        if not target:
            return ModelCheckResult(
                available=False,
                message="No Gemini model name was specified.",
                available_models=[],
            )

        available_models = self.list_models()
        if target in available_models:
            return ModelCheckResult(
                available=True,
                message=f"Model '{target}' is available on your Gemini API account.",
                available_models=available_models,
            )

        return ModelCheckResult(
            available=False,
            message=(
                f"Model '{target}' is not listed among your Gemini account's available models. "
                "Please select an available model explicitly."
            ),
            available_models=available_models,
        )

    def _build_config(
        self,
        system_instruction: str,
        temperature: float,
        max_tokens: int,
    ) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=system_instruction if system_instruction else None,
            temperature=float(temperature),
            max_output_tokens=int(max_tokens),
        )

    def chat_completion(
        self,
        messages: Sequence[dict[str, str]],
        model: str,
        temperature: float = 0.3,
        max_tokens: int = 1024,
        stream: bool = False,
    ) -> str | Iterator[str]:
        """Execute a Gemini chat completion with safe retry on context/transient errors."""
        target_model = _normalize_gemini_model_name(model)
        if not target_model:
            raise GeminiClientError("A valid Gemini model name is required.")
        if not messages:
            raise GeminiClientError("Cannot send an empty message list to Gemini.")

        system_instruction, contents = _build_gemini_contents(messages)
        if not contents:
            raise GeminiClientError("Cannot send an empty user prompt to Gemini.")

        if stream:
            return self._stream_chat_completion(
                contents=contents,
                system_instruction=system_instruction,
                model=target_model,
                temperature=temperature,
                max_tokens=max_tokens,
            )

        working_contents = list(contents)
        attempts = 0
        while attempts < 3:
            attempts += 1
            config = self._build_config(system_instruction, temperature, max_tokens)
            try:
                response = self._client.models.generate_content(
                    model=target_model,
                    contents=working_contents,
                    config=config,
                )
                text = getattr(response, "text", None)
                return str(text) if text is not None else ""
            except Exception as exc:
                safe_detail = _sanitize_error_detail(str(exc), self._api_key)
                status_code = getattr(exc, "code", None)

                # Safe retry 1: drop oldest history turns if payload/context overflowed,
                # strictly preserving the latest user turn.
                if _is_context_overflow_error(safe_detail) and len(working_contents) > 1:
                    drop_count = 2 if len(working_contents) > 2 else 1
                    working_contents = working_contents[drop_count:]
                    continue

                # Safe retry 2: brief backoff on transient network/503/timeout error
                if _is_transient_error(safe_detail, status_code) and attempts < 2:
                    time.sleep(0.8)
                    continue

                raise self._translate_exception(exc, model=target_model) from exc

        raise GeminiClientError("Gemini API request failed after safe context retries.")

    def _stream_chat_completion(
        self,
        contents: list[types.Content],
        system_instruction: str,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> Iterator[str]:
        """Stream text chunks from Gemini API with safe smaller-context fallback on start."""
        working_contents = list(contents)
        stream_response = None

        for attempt in range(3):
            config = self._build_config(system_instruction, temperature, max_tokens)
            try:
                stream_response = self._client.models.generate_content_stream(
                    model=model,
                    contents=working_contents,
                    config=config,
                )
                break
            except Exception as exc:
                safe_detail = _sanitize_error_detail(str(exc), self._api_key)
                status_code = getattr(exc, "code", None)
                if _is_context_overflow_error(safe_detail) and len(working_contents) > 1:
                    drop_count = 2 if len(working_contents) > 2 else 1
                    working_contents = working_contents[drop_count:]
                    continue
                if _is_transient_error(safe_detail, status_code) and attempt < 1:
                    time.sleep(0.8)
                    continue
                raise self._translate_exception(exc, model=model) from exc

        if stream_response is None:
            raise GeminiClientError("Could not start streaming response from Gemini API.")

        try:
            for chunk in stream_response:
                piece = getattr(chunk, "text", None)
                if piece:
                    yield str(piece)
        except Exception as exc:
            raise self._translate_exception(exc, model=model) from exc


def format_live_web_prompt_section(
    web_response: WebSearchResponse,
    max_results_in_prompt: int = 6,
    max_raw_chars_per_source: int = 550,
    max_total_chars: int = 6500,
) -> str:
    """Format fresh deduplicated Tavily search results within strict character limits."""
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
        "- Prioritize these fresh web search results over outdated training knowledge when answering current-fact questions.",
        "- Mention relevant dates and cite source names with clickable markdown URLs [Title](URL).",
        "- Never invent facts, publication dates, figures, or URLs. If sources disagree, explain clearly.",
    ]

    if web_response.tavily_answer:
        summary_text = " ".join(web_response.tavily_answer.split())[:800]
        lines.append(f"\nSearch Summary:\n{summary_text}")

    selected = web_response.results[: max(1, int(max_results_in_prompt))]
    total_chars = sum(len(line) for line in lines)

    for idx, item in enumerate(selected, start=1):
        auth_tag = " [Authoritative/Official]" if item.is_authoritative else ""
        pub = item.published_date or "Not provided"
        snippet = " ".join((item.content or "").split())[:500]
        block = [
            f"\n[Web Source {idx}{auth_tag}]",
            f"Title: {item.title}",
            f"Domain: {item.domain}",
            f"Publication Date: {pub}",
            f"URL: {item.url}",
            f"Summary: {snippet}",
        ]
        if item.raw_content and max_raw_chars_per_source > 0:
            raw_excerpt = " ".join(item.raw_content.split())
            if len(raw_excerpt) > max_raw_chars_per_source:
                raw_excerpt = raw_excerpt[: max_raw_chars_per_source - 3].rstrip() + "..."
            block.append(f"Detailed Website Content: {raw_excerpt}")

        block_str = "\n".join(block)
        if total_chars + len(block_str) > max_total_chars and idx > 2:
            break
        lines.extend(block)
        total_chars += len(block_str)

    return "\n".join(lines)


def format_url_prompt_section(
    url_response: UrlReadResponse,
    max_chars: int = 12000,
) -> str:
    """Format extracted webpage/PDF content for strictly grounded Gemini explanation."""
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
        "- Always cite and display the exact Source URL in your response.\n"
        "- If the user asks about something not present in the extracted content, state clearly that it is not mentioned on the webpage.\n\n"
        f"Extracted Content:\n{body}"
    )
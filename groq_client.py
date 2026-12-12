"""Official Groq Python SDK client wrapper with secret-safe error handling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, Sequence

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

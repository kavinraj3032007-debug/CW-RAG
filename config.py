"""Configuration, validation, and model context registry for the chatbot."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
UPLOADS_DIR = BASE_DIR / "uploads"
VECTOR_DB_DIR = BASE_DIR / "vector_db"
CHAT_DB_PATH = BASE_DIR / "chat_history.db"

PLACEHOLDER_API_KEYS = {
    "",
    "your_groq_api_key_here",
    "your_tavily_api_key_here",
    "gsk_your_key_here",
    "tvly-your_key_here",
    "replace_me",
}

DEFAULT_MODEL = "llama-3.3-70b-versatile"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_CONSERVATIVE_CONTEXT_LIMIT = 8192

DEFAULT_SYSTEM_PROMPT = (
    "You are a context-aware personal AI assistant.\n\n"
    "You have access to the user's previously stored memories and historical conversations.\n\n"
    "Before answering a question, examine the provided global memory and retrieved conversation history.\n\n"
    "If the answer exists in previous conversations, use that information.\n\n"
    "Never claim that you do not know something when the relevant information exists in the available memory.\n\n"
    "Do not confuse document knowledge with personal conversation memory.\n\n"
    "Do not invent personal information.\n\n"
    "If information is not available in current or historical memory, honestly explain that you do not have that information."
)

# Registry of known Groq-hosted model context window limits (in tokens).
# Models outside this registry fall back to a conservative configurable estimate.
MODEL_CONTEXT_REGISTRY: dict[str, int] = {
    "llama-3.3-70b-versatile": 131072,
    "llama-3.1-8b-instant": 131072,
    "llama3-70b-8192": 8192,
    "llama3-8b-8192": 8192,
    "mixtral-8x7b-32768": 32768,
    "gemma2-9b-it": 8192,
    "meta-llama/llama-4-scout-17b-16e-instruct": 131072,
    "meta-llama/llama-4-maverick-17b-128e-instruct": 131072,
    "qwen/qwen3-32b": 131072,
    "openai/gpt-oss-120b": 131072,
    "openai/gpt-oss-20b": 131072,
}

SUGGESTED_GROQ_MODELS: list[str] = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "qwen/qwen3-32b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "gemma2-9b-it",
    "llama3-70b-8192",
    "llama3-8b-8192",
    "mixtral-8x7b-32768",
]

LimitSource = Literal["user_override", "known_registry", "conservative_estimate"]


class ConfigurationError(ValueError):
    """Raised when configuration values fail validation."""


@dataclass(frozen=True)
class ContextLimitInfo:
    """Resolved model context window limit and provenance metadata."""

    limit: int
    source: LimitSource
    is_estimate: bool
    description: str


def resolve_context_limit(
    model_name: str,
    manual_override: int | None = None,
    conservative_default: int = DEFAULT_CONSERVATIVE_CONTEXT_LIMIT,
) -> ContextLimitInfo:
    """Resolve the context limit for a model, tracking its source.

    Priority:
    1. Explicit positive manual override supplied by the user.
    2. Known model registry entry.
    3. Conservative configurable fallback labeled as an estimate.
    """
    if manual_override is not None:
        if manual_override < 512:
            raise ConfigurationError(
                "Manual context limit override must be at least 512 tokens."
            )
        return ContextLimitInfo(
            limit=int(manual_override),
            source="user_override",
            is_estimate=False,
            description="User override",
        )

    normalized = (model_name or "").strip()
    if normalized in MODEL_CONTEXT_REGISTRY:
        return ContextLimitInfo(
            limit=MODEL_CONTEXT_REGISTRY[normalized],
            source="known_registry",
            is_estimate=False,
            description="Known model metadata",
        )

    if conservative_default < 512:
        raise ConfigurationError(
            "Conservative default context limit must be at least 512 tokens."
        )
    return ContextLimitInfo(
        limit=int(conservative_default),
        source="conservative_estimate",
        is_estimate=True,
        description=(
            f"Conservative estimate (model '{normalized or 'unknown'}' not in registry)"
        ),
    )


@dataclass
class AppConfig:
    """Application runtime configuration with secret-safe representation."""

    groq_api_key: str = field(default="", repr=False)
    tavily_api_key: str = field(default="", repr=False)
    groq_model: str = DEFAULT_MODEL
    manual_context_limit: int | None = None
    conservative_context_limit: int = DEFAULT_CONSERVATIVE_CONTEXT_LIMIT
    reserved_output_tokens: int = 1024
    safety_margin: int = 256
    temperature: float = 0.3
    max_response_tokens: int = 1024
    chunk_size: int = 700
    chunk_overlap: int = 100
    retrieval_top_k: int = 4
    min_similarity_score: float = 0.20
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL
    system_prompt: str = DEFAULT_SYSTEM_PROMPT

    def __post_init__(self) -> None:
        self.groq_api_key = (self.groq_api_key or "").strip()
        self.tavily_api_key = (self.tavily_api_key or "").strip()
        self.groq_model = (self.groq_model or "").strip()

    @property
    def is_api_key_configured(self) -> bool:
        """Return True when a non-placeholder Groq API key is present."""
        return bool(
            self.groq_api_key
            and self.groq_api_key.lower() not in PLACEHOLDER_API_KEYS
        )

    @property
    def is_tavily_configured(self) -> bool:
        """Return True when a non-placeholder Tavily API key is present."""
        return bool(
            self.tavily_api_key
            and self.tavily_api_key.lower() not in PLACEHOLDER_API_KEYS
        )

    @property
    def context_limit_info(self) -> ContextLimitInfo:
        """Return resolved context limit metadata for the active model."""
        return resolve_context_limit(
            model_name=self.groq_model,
            manual_override=self.manual_context_limit,
            conservative_default=self.conservative_context_limit,
        )

    @property
    def available_input_budget(self) -> int:
        """Compute input token budget after output reserve and safety margin."""
        return (
            self.context_limit_info.limit
            - self.reserved_output_tokens
            - self.safety_margin
        )

    def validate(self, require_api_key: bool = False) -> list[str]:
        """Validate configuration settings and return a list of error messages."""
        errors: list[str] = []

        if require_api_key and not self.is_api_key_configured:
            errors.append(
                "GROQ_API_KEY is missing or still set to a placeholder. "
                "Add a valid key to .env or your environment variables."
            )

        if not self.groq_model:
            errors.append("GROQ_MODEL must not be empty.")

        if not (0.0 <= self.temperature <= 2.0):
            errors.append("Temperature must be between 0.0 and 2.0.")

        if self.reserved_output_tokens < 1:
            errors.append("Reserved output tokens must be at least 1.")

        if self.safety_margin < 0:
            errors.append("Safety margin cannot be negative.")

        if self.max_response_tokens < 1:
            errors.append("Maximum response tokens must be at least 1.")

        if self.max_response_tokens > self.reserved_output_tokens:
            errors.append(
                "Maximum response tokens cannot exceed reserved output tokens."
            )

        try:
            limit_info = self.context_limit_info
            if limit_info.limit - self.reserved_output_tokens - self.safety_margin <= 0:
                errors.append(
                    "Available input budget must be positive "
                    "(context_limit - reserved_output_tokens - safety_margin > 0)."
                )
        except ConfigurationError as exc:
            errors.append(str(exc))

        if self.chunk_size < 50:
            errors.append("Chunk size must be at least 50 characters.")

        if self.chunk_overlap < 0:
            errors.append("Chunk overlap cannot be negative.")

        if self.chunk_overlap >= self.chunk_size:
            errors.append("Chunk overlap must be smaller than chunk size.")

        if self.retrieval_top_k < 1:
            errors.append("Retrieval top-k must be at least 1.")

        if not (-1.0 <= self.min_similarity_score <= 1.0):
            errors.append("Minimum similarity score must be between -1.0 and 1.0.")

        return errors

    def validate_or_raise(self, require_api_key: bool = False) -> None:
        """Raise ConfigurationError if any setting is invalid."""
        errors = self.validate(require_api_key=require_api_key)
        if errors:
            raise ConfigurationError(" ".join(errors))

    def safe_summary(self) -> dict[str, object]:
        """Return a display-safe dictionary that never exposes the API key."""
        limit_info = self.context_limit_info
        return {
            "api_key_configured": self.is_api_key_configured,
            "tavily_configured": self.is_tavily_configured,
            "groq_model": self.groq_model,
            "context_limit": limit_info.limit,
            "context_limit_source": limit_info.source,
            "context_limit_is_estimate": limit_info.is_estimate,
            "reserved_output_tokens": self.reserved_output_tokens,
            "safety_margin": self.safety_margin,
            "available_input_budget": self.available_input_budget,
            "temperature": self.temperature,
            "max_response_tokens": self.max_response_tokens,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "retrieval_top_k": self.retrieval_top_k,
        }


def _parse_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(f"Environment variable {name} must be an integer.") from exc


def _parse_optional_int_env(name: str) -> int | None:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(f"Environment variable {name} must be an integer.") from exc


def _parse_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(f"Environment variable {name} must be a number.") from exc


def load_config(
    env_path: str | Path | None = ENV_PATH,
    override_env: bool = False,
    validate_settings: bool = True,
) -> AppConfig:
    """Load application configuration from .env and environment variables.

    Missing GROQ_API_KEY is allowed here so the UI can render a clear setup guide
    instead of crashing on startup.
    """
    if env_path is not None and Path(env_path).exists():
        load_dotenv(dotenv_path=env_path, override=override_env)
    else:
        load_dotenv(override=override_env)

    config = AppConfig(
        groq_api_key=os.getenv("GROQ_API_KEY", ""),
        tavily_api_key=os.getenv("TAVILY_API_KEY", ""),
        groq_model=os.getenv("GROQ_MODEL", DEFAULT_MODEL) or DEFAULT_MODEL,
        manual_context_limit=_parse_optional_int_env("GROQ_CONTEXT_LIMIT"),
        conservative_context_limit=_parse_int_env(
            "CONSERVATIVE_CONTEXT_LIMIT", DEFAULT_CONSERVATIVE_CONTEXT_LIMIT
        ),
        reserved_output_tokens=_parse_int_env("RESERVED_OUTPUT_TOKENS", 1024),
        safety_margin=_parse_int_env("SAFETY_MARGIN", 256),
        temperature=_parse_float_env("GROQ_TEMPERATURE", 0.3),
        max_response_tokens=_parse_int_env("MAX_RESPONSE_TOKENS", 1024),
        chunk_size=_parse_int_env("CHUNK_SIZE", 700),
        chunk_overlap=_parse_int_env("CHUNK_OVERLAP", 100),
        retrieval_top_k=_parse_int_env("RETRIEVAL_TOP_K", 4),
        min_similarity_score=_parse_float_env("MIN_SIMILARITY_SCORE", 0.20),
        embedding_model_name=(
            os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
            or DEFAULT_EMBEDDING_MODEL
        ),
    )

    if validate_settings:
        config.validate_or_raise(require_api_key=False)

    return config

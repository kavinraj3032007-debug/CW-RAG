"""Configuration, validation, and Gemini model context registry for the chatbot."""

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
GENERATED_IMAGES_DIR = BASE_DIR / "generated_images"

PLACEHOLDER_API_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your_google_api_key_here",
    "your_groq_api_key_here",
    "your_tavily_api_key_here",
    "aiza_your_key_here",
    "tvly-your_key_here",
    "replace_me",
    "your_hf_token_here",
    "hf_your_token_here",
}

DEFAULT_MODEL = "gemini-2.5-flash"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_CHROMA_COLLECTION = "rag_documents"
DEFAULT_CONSERVATIVE_CONTEXT_LIMIT = 32768
DEFAULT_HF_IMAGE_MODEL = "black-forest-labs/FLUX.1-schnell"

DEFAULT_SYSTEM_PROMPT = (
    "You are an intelligent, accurate, context-aware AI assistant powered by Google Gemini.\n\n"
    "Core Principles:\n"
    "- Understand the user's true question and intent first before answering.\n"
    "- Answer general, technical, programming, and mathematical questions directly and accurately.\n"
    "- Use conversation history naturally so follow-up questions (such as 'its', 'that', or 'give an example') "
    "are understood in context.\n"
    "- When Global User Memory or Historical Conversations are provided and relevant, use them accurately "
    "without inventing personal facts.\n"
    "- When Live Internet Search Results are provided, prioritize them for up-to-date facts and cite source URLs.\n"
    "- When Retrieved Document Context is provided, ground your answer in those excerpts with document/page citations, "
    "and clearly state if the document lacks the requested information.\n"
    "- Never hallucinate facts, statistics, or URLs. If uncertain, state your uncertainty honestly."
)

# Registry of known Google Gemini model context window limits (in tokens).
MODEL_CONTEXT_REGISTRY: dict[str, int] = {
    "gemini-2.5-flash": 1048576,
    "gemini-2.5-pro": 1048576,
    "gemini-2.5-flash-lite": 1048576,
    "gemini-2.0-flash": 1048576,
    "gemini-2.0-flash-lite": 1048576,
    "gemini-1.5-flash": 1048576,
    "gemini-1.5-pro": 2097152,
}

SUGGESTED_GEMINI_MODELS: list[str] = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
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
    """Resolve the context limit for a Gemini model, tracking its source."""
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
    if normalized.startswith("models/"):
        normalized = normalized[len("models/") :]

    if normalized in MODEL_CONTEXT_REGISTRY:
        return ContextLimitInfo(
            limit=MODEL_CONTEXT_REGISTRY[normalized],
            source="known_registry",
            is_estimate=False,
            description="Known Gemini model metadata",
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

    gemini_api_key: str = field(default="", repr=False)
    tavily_api_key: str = field(default="", repr=False)
    hf_token: str = field(default="", repr=False)
    hf_image_model: str = DEFAULT_HF_IMAGE_MODEL
    gemini_model: str = DEFAULT_MODEL
    chroma_collection_name: str = DEFAULT_CHROMA_COLLECTION
    manual_context_limit: int | None = None
    conservative_context_limit: int = DEFAULT_CONSERVATIVE_CONTEXT_LIMIT
    reserved_output_tokens: int = 2048
    safety_margin: int = 512
    temperature: float = 0.3
    max_response_tokens: int = 2048
    chunk_size: int = 700
    chunk_overlap: int = 100
    retrieval_top_k: int = 4
    min_similarity_score: float = 0.20
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL
    system_prompt: str = DEFAULT_SYSTEM_PROMPT

    def __post_init__(self) -> None:
        self.gemini_api_key = (self.gemini_api_key or "").strip()
        self.tavily_api_key = (self.tavily_api_key or "").strip()
        self.hf_token = (self.hf_token or "").strip()
        self.hf_image_model = (self.hf_image_model or DEFAULT_HF_IMAGE_MODEL).strip()
        self.gemini_model = (self.gemini_model or "").strip()
        self.chroma_collection_name = (
            self.chroma_collection_name or DEFAULT_CHROMA_COLLECTION
        ).strip()

    @property
    def is_api_key_configured(self) -> bool:
        """Return True when a non-placeholder Gemini API key is present."""
        return bool(
            self.gemini_api_key
            and self.gemini_api_key.lower() not in PLACEHOLDER_API_KEYS
        )

    @property
    def is_tavily_configured(self) -> bool:
        """Return True when a non-placeholder Tavily API key is present."""
        return bool(
            self.tavily_api_key
            and self.tavily_api_key.lower() not in PLACEHOLDER_API_KEYS
        )

    @property
    def is_hf_configured(self) -> bool:
        """Return True when a non-placeholder Hugging Face token is present."""
        return bool(
            self.hf_token
            and self.hf_token.lower() not in PLACEHOLDER_API_KEYS
        )

    @property
    def context_limit_info(self) -> ContextLimitInfo:
        """Return resolved context limit metadata for the active Gemini model."""
        return resolve_context_limit(
            model_name=self.gemini_model,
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
                "GEMINI_API_KEY is missing or still set to a placeholder. "
                "Add a valid key to .env or your environment variables."
            )

        if not self.gemini_model:
            errors.append("GEMINI_MODEL must not be empty.")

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
        """Return a display-safe dictionary that never exposes API keys."""
        limit_info = self.context_limit_info
        return {
            "api_key_configured": self.is_api_key_configured,
            "tavily_configured": self.is_tavily_configured,
            "hf_configured": self.is_hf_configured,
            "gemini_model": self.gemini_model,
            "chroma_collection": self.chroma_collection_name,
            "hf_image_model": self.hf_image_model,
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
    """Load application configuration from .env and environment variables."""
    if env_path is not None and Path(env_path).exists():
        load_dotenv(dotenv_path=env_path, override=override_env)
    else:
        load_dotenv(override=override_env)

    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    gemini_model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL) or DEFAULT_MODEL

    config = AppConfig(
        gemini_api_key=gemini_key,
        tavily_api_key=os.getenv("TAVILY_API_KEY", ""),
        hf_token=os.getenv("HF_TOKEN", ""),
        hf_image_model=os.getenv("HF_IMAGE_MODEL", DEFAULT_HF_IMAGE_MODEL) or DEFAULT_HF_IMAGE_MODEL,
        gemini_model=gemini_model,
        chroma_collection_name=(
            os.getenv("CHROMA_COLLECTION_NAME", DEFAULT_CHROMA_COLLECTION)
            or DEFAULT_CHROMA_COLLECTION
        ),
        manual_context_limit=_parse_optional_int_env("GEMINI_CONTEXT_LIMIT"),
        conservative_context_limit=_parse_int_env(
            "CONSERVATIVE_CONTEXT_LIMIT", DEFAULT_CONSERVATIVE_CONTEXT_LIMIT
        ),
        reserved_output_tokens=_parse_int_env("RESERVED_OUTPUT_TOKENS", 2048),
        safety_margin=_parse_int_env("SAFETY_MARGIN", 512),
        temperature=_parse_float_env("GEMINI_TEMPERATURE", 0.3),
        max_response_tokens=_parse_int_env("MAX_RESPONSE_TOKENS", 2048),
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
"""Smart image intent routing and AI image generation (HF + Gemini + Free FLUX fallback)."""

from __future__ import annotations

import base64
import io
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal
from urllib.parse import quote

import requests
from dotenv import load_dotenv

from config import DEFAULT_HF_IMAGE_MODEL, ENV_PATH, PLACEHOLDER_API_KEYS
from url_reader import contains_url

try:
    from huggingface_hub import InferenceClient
except ImportError:  # pragma: no cover
    InferenceClient = None  # type: ignore[assignment]

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:  # pragma: no cover
    genai = None  # type: ignore[assignment]
    genai_types = None  # type: ignore[assignment]

try:
    from PIL import Image as PILImage
except ImportError:  # pragma: no cover
    PILImage = None  # type: ignore[assignment]

ImageRoute = Literal["online_search", "ai_generate", "ambiguous", "none"]

SUPPORTED_IMAGE_STYLES: dict[str, str] = {
    "auto": "",
    "realistic": "photorealistic, ultra-detailed photography, natural lighting, 8k resolution, sharp focus",
    "anime": "anime illustration style, vibrant colors, crisp linework, expressive anime art, studio quality",
    "cinematic": "cinematic film still, dramatic atmospheric lighting, shallow depth of field, wide shot, 35mm",
    "digital art": "high-detail digital art, concept art, vibrant palette, intricate brushwork, masterpiece",
    "3D": "3D render, Octane render, volumetric lighting, detailed textures, Unreal Engine 5 aesthetic",
}

STYLE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "anime": ("anime", "manga", "chibi", "studio ghibli"),
    "cinematic": ("cinematic", "movie scene", "film still", "dramatic lighting"),
    "3D": ("3d", "3d render", "cgi", "octane", "unreal engine", "blender"),
    "digital art": ("digital art", "illustration", "concept art", "painting", "poster"),
    "realistic": ("realistic", "photorealistic", "hyperrealistic"),
}

INFORMATIONAL_PREFIXES = (
    "what is ",
    "what are ",
    "what was ",
    "what were ",
    "how does ",
    "how do ",
    "how to ",
    "how is ",
    "how are ",
    "explain ",
    "define ",
    "why does ",
    "why do ",
    "why is ",
    "tell me about ",
    "summarize ",
    "describe ",
    "difference between ",
    "compare ",
)

CODE_OR_TEXT_TERMS = (
    "python script",
    "python code",
    "function",
    "sql query",
    "html page",
    "json",
    "essay",
    "summary",
    "email",
    "resume",
)

AI_GENERATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|can\s+you\s+|could\s+you\s+)?(?:generate|create|draw|paint|render|design|imagine|sketch|make)\s+"
        r"(?:me\s+)?(?:an?\s+)?(?:ai\s+)?(?:new\s+|custom\s+|realistic\s+|anime(?:-style)?\s+|cinematic\s+|digital\s+|3d\s+)?"
        r"(?:image|picture|photo|photograph|artwork|art|illustration|poster|portrait|wallpaper|logo|character|sketch|version|scene|city|robot|landscape)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|can\s+you\s+|could\s+you\s+)?(?:generate|create|draw|paint|render|design)\s+(?:an?\s+|me\s+)",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:generate|create|draw|paint|render|design)\s+(?:an?\s+)?(?:image|picture|illustration|poster|artwork|photo|version)\s+(?:of|showing|depicting|with)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:ai\s+)?(?:image|picture|photo|artwork|illustration|poster)\s+(?:generate|generation|create|creation)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:anime(?:-style)?|cartoon|3d\s+render|digital\s+art|concept\s+art|cyberpunk|futuristic|fantasy)\s+(?:version|illustration|artwork|poster|portrait|image)\s+of\b",
        flags=re.IGNORECASE,
    ),
)

ONLINE_SEARCH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:please\s+|can\s+you\s+|could\s+you\s+)?(?:give\s+me|show\s+me|show|find|search(?:\s+for)?|get\s+me|fetch|look\s+up|display)\s+"
        r"(?:some\s+|any\s+|an?\s+|the\s+)?(?:real\s+|actual\s+|original\s+|genuine\s+|latest\s+|recent\s+|beautiful\s+)?"
        r"(?:photos?|photographs?|pictures?|pics?|images?|wallpapers?|portraits?)\s+(?:of|for|about|showing|with)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|can\s+you\s+|could\s+you\s+)?(?:give\s+me|show\s+me|show|find|search(?:\s+for)?|get\s+me|fetch|look\s+up|display)\s+"
        r"(?:some\s+|any\s+|an?\s+|the\s+)?(?:real\s+|actual\s+|original\s+|genuine\s+|latest\s+|recent\s+|beautiful\s+)?"
        r".+\b(?:photos?|photographs?|pictures?|pics?|images?|portraits?)\s*[.!?]*$",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:real|actual|original|genuine)\s+(?:photos?|photographs?|pictures?|images?)\s+(?:of|for)\b",
        flags=re.IGNORECASE,
    ),
)

IMAGE_NOUN_PATTERN = re.compile(
    r"\b(?:photos?|photographs?|pictures?|pics?|images?|portraits?|wallpapers?)\b",
    flags=re.IGNORECASE,
)

AI_PROMPT_CLEANUP_PREFIX = re.compile(
    r"^(?:please\s+|can\s+you\s+|could\s+you\s+)?(?:generate|create|draw|paint|render|design|make)\s+"
    r"(?:me\s+)?(?:an?\s+)?(?:ai\s+)?(?:new\s+|custom\s+)?(?:image|picture|photo|photograph|artwork|art|illustration|poster|portrait|wallpaper|logo|sketch)?\s*"
    r"(?:of|showing|depicting|for)?\s*",
    flags=re.IGNORECASE,
)

AI_PROMPT_CLEANUP_SUFFIX = re.compile(
    r"\s+(?:ai\s+)?(?:image|picture|photo|photograph|artwork|art|illustration|poster|portrait|wallpaper|sketch)?"
    r"\s*(?:generate|generation|create|creation|maker)\s*[.!?]*$",
    flags=re.IGNORECASE,
)

SEARCH_SUBJECT_CLEANUP_PREFIX = re.compile(
    r"^(?:please\s+|can\s+you\s+|could\s+you\s+)?(?:give\s+me|show\s+me|show|find|search(?:\s+for)?|get\s+me|fetch|look\s+up|display)\s+"
    r"(?:some\s+|any\s+|an?\s+|the\s+)?(?:real\s+|actual\s+|original\s+|genuine\s+)?"
    r"(?:photos?|photographs?|pictures?|pics?|images?|wallpapers?|portraits?)?\s*"
    r"(?:of|for|about|showing|with)?\s*",
    flags=re.IGNORECASE,
)

SEARCH_SUBJECT_CLEANUP_SUFFIX = re.compile(
    r"(?:'s)?\s+(?:real\s+|actual\s+|original\s+|genuine\s+)?"
    r"(?:photos?|photographs?|pictures?|pics?|images?|wallpapers?|portraits?)\s*[.!?]*$",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class ImageIntentResult:
    """Backward-compatible image generation intent result."""

    is_image_request: bool
    cleaned_prompt: str
    detected_style: str


@dataclass(frozen=True)
class ImageRoutingResult:
    """Four-way routing decision for image-related vs normal chat prompts."""

    route: ImageRoute
    cleaned_prompt: str
    detected_style: str
    clarification_question: str = ""


@dataclass
class ImageGenerationResult:
    """Result of calling the AI image generation API."""

    success: bool
    prompt: str
    enhanced_prompt: str
    style: str
    model: str
    image_bytes: bytes | None = None
    mime_type: str = "image/png"
    created_at: str = ""
    error: str | None = None


def _load_env_once() -> None:
    if ENV_PATH.exists():
        load_dotenv(dotenv_path=ENV_PATH, override=False)
    else:
        load_dotenv(override=False)


def _resolve_hf_token(explicit_token: str | None = None) -> str:
    if explicit_token is not None:
        return explicit_token.strip()
    _load_env_once()
    return (os.getenv("HF_TOKEN") or "").strip()


def _resolve_gemini_api_key(explicit_key: str | None = None) -> str:
    if explicit_key is not None:
        return explicit_key.strip()
    _load_env_once()
    return (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()


def _sanitize_token(text: str, *secrets: str) -> str:
    cleaned = str(text or "").strip()
    for secret in secrets:
        if secret and secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def _detect_style_from_text(text: str, selected_style: str = "auto") -> str:
    if selected_style and selected_style != "auto" and selected_style in SUPPORTED_IMAGE_STYLES:
        return selected_style

    low = (text or "").lower()
    for style_name, cues in STYLE_KEYWORDS.items():
        if any(cue in low for cue in cues):
            return style_name
    return "realistic"


def _extract_search_subject(raw: str) -> str:
    subject = SEARCH_SUBJECT_CLEANUP_PREFIX.sub("", raw).strip(" .!?")
    subject = SEARCH_SUBJECT_CLEANUP_SUFFIX.sub("", subject).strip(" .!?")
    subject = re.sub(r"^(?:real|actual|original|genuine)\s+", "", subject, flags=re.IGNORECASE)
    return subject.strip(" .!?") or raw


def _extract_ai_subject(raw: str) -> str:
    subject = AI_PROMPT_CLEANUP_PREFIX.sub("", raw).strip(" .!?")
    subject = AI_PROMPT_CLEANUP_SUFFIX.sub("", subject).strip(" .!?")
    return subject if len(subject) >= 2 else raw


def classify_image_intent(
    user_message: str,
    selected_style: str = "auto",
) -> ImageRoutingResult:
    """Classify user intent into online_search, ai_generate, ambiguous, or none."""
    raw = " ".join((user_message or "").strip().split())
    if not raw or contains_url(raw):
        return ImageRoutingResult("none", "", "realistic")

    low = raw.lower()

    if any(low.startswith(prefix) for prefix in INFORMATIONAL_PREFIXES):
        return ImageRoutingResult("none", "", "realistic")

    if any(term in low for term in CODE_OR_TEXT_TERMS):
        return ImageRoutingResult("none", "", "realistic")

    if any(pattern.search(raw) for pattern in AI_GENERATE_PATTERNS):
        cleaned_ai_prompt = _extract_ai_subject(raw)
        resolved_style = _detect_style_from_text(raw, selected_style=selected_style)
        return ImageRoutingResult(
            route="ai_generate",
            cleaned_prompt=cleaned_ai_prompt,
            detected_style=resolved_style,
        )

    if any(pattern.search(raw) for pattern in ONLINE_SEARCH_PATTERNS):
        subject = _extract_search_subject(raw)
        return ImageRoutingResult(
            route="online_search",
            cleaned_prompt=subject,
            detected_style="realistic",
        )

    if IMAGE_NOUN_PATTERN.search(raw) and len(raw.split()) <= 10:
        subject = _extract_search_subject(raw)
        resolved_style = _detect_style_from_text(raw, selected_style=selected_style)
        return ImageRoutingResult(
            route="ambiguous",
            cleaned_prompt=subject,
            detected_style=resolved_style,
            clarification_question=(
                f"Would you like me to **search online for existing photos** of **{subject}**, "
                f"or **generate a new AI image** for **{subject}**?"
            ),
        )

    return ImageRoutingResult("none", "", "realistic")


def detect_image_request(
    user_message: str,
    selected_style: str = "auto",
) -> ImageIntentResult:
    """Backward-compatible helper returning True only for AI image generation."""
    routed = classify_image_intent(user_message, selected_style=selected_style)
    return ImageIntentResult(
        is_image_request=(routed.route == "ai_generate"),
        cleaned_prompt=routed.cleaned_prompt if routed.route == "ai_generate" else "",
        detected_style=routed.detected_style,
    )


def build_styled_image_prompt(prompt: str, style: str) -> str:
    """Combine the user's subject prompt with style descriptors cleanly."""
    clean_prompt = " ".join((prompt or "").strip().split())
    style_suffix = SUPPORTED_IMAGE_STYLES.get(style, "")
    if not style_suffix:
        return clean_prompt
    return f"{clean_prompt}, {style_suffix}"


def _pil_to_png_bytes(image_obj: Any) -> bytes:
    """Convert a PIL Image object into PNG bytes."""
    buf = io.BytesIO()
    image_obj.save(buf, format="PNG")
    return buf.getvalue()


def _try_gemini_image_generation(
    enhanced_prompt: str,
    gemini_api_key: str,
) -> tuple[bytes | None, str, str | None]:
    """Generate image bytes using current Google Gemini / Imagen models."""
    if genai is None or genai_types is None:
        return None, "", "google-genai package is not installed."
    if not gemini_api_key or gemini_api_key.lower() in PLACEHOLDER_API_KEYS:
        return None, "", "GEMINI_API_KEY is not configured."

    client = genai.Client(api_key=gemini_api_key)
    errors: list[str] = []

    # 1. Try Gemini native image generation model
    for gem_img_model in ("gemini-2.5-flash-image",):
        try:
            resp = client.models.generate_content(
                model=gem_img_model,
                contents=f"Generate a high-quality image of: {enhanced_prompt}",
                config=genai_types.GenerateContentConfig(
                    response_modalities=["TEXT", "IMAGE"],
                ),
            )
            candidates = getattr(resp, "candidates", None) or []
            for cand in candidates:
                content = getattr(cand, "content", None)
                parts = getattr(content, "parts", None) or []
                for part in parts:
                    inline = getattr(part, "inline_data", None)
                    data = getattr(inline, "data", None) if inline is not None else None
                    if data:
                        if isinstance(data, str):
                            return base64.b64decode(data), gem_img_model, None
                        return bytes(data), gem_img_model, None
        except Exception as exc:
            errors.append(f"{gem_img_model}: {_sanitize_token(str(exc), gemini_api_key)[:140]}")

    # 2. Try Imagen models
    for imagen_model in ("imagen-3.0-generate-002", "imagen-4.0-generate-001"):
        try:
            resp = client.models.generate_images(
                model=imagen_model,
                prompt=enhanced_prompt,
                config=genai_types.GenerateImagesConfig(
                    number_of_images=1,
                    output_mime_type="image/png",
                ),
            )
            generated = getattr(resp, "generated_images", None) or []
            if generated:
                img_obj = getattr(generated[0], "image", None)
                raw_bytes = getattr(img_obj, "image_bytes", None)
                if raw_bytes:
                    return bytes(raw_bytes), imagen_model, None
        except Exception as exc:
            errors.append(f"{imagen_model}: {_sanitize_token(str(exc), gemini_api_key)[:140]}")

    return None, "", " | ".join(errors) if errors else "Gemini returned no image."


def _try_pollinations_flux_generation(
    enhanced_prompt: str,
    timeout: float = 45.0,
) -> tuple[bytes | None, str, str | None]:
    """Free keyless FLUX fallback when HF_TOKEN and Gemini image quotas are unavailable."""
    encoded_prompt = quote(enhanced_prompt, safe="")
    url = (
        f"https://image.pollinations.ai/prompt/{encoded_prompt}"
        "?width=1024&height=1024&nologo=true&model=flux"
    )
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return None, "", f"HTTP {resp.status_code}"

        content_type = (resp.headers.get("Content-Type") or "").lower()
        if "image/" not in content_type or len(resp.content) < 4096:
            return None, "", "Invalid image payload returned."

        if PILImage is not None:
            with PILImage.open(io.BytesIO(resp.content)) as img:
                png_bytes = _pil_to_png_bytes(img.convert("RGB"))
                return png_bytes, "pollinations/flux", None

        return resp.content, "pollinations/flux", None
    except Exception as exc:
        return None, "", str(exc)


def generate_ai_image(
    prompt: str,
    hf_token: str | None = None,
    model: str | None = None,
    style: str = "auto",
    client: Any | None = None,
    gemini_api_key: str | None = None,
) -> ImageGenerationResult:
    """Generate an AI image via Hugging Face, Gemini API, or free FLUX fallback."""
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    clean_prompt = _extract_ai_subject(" ".join((prompt or "").strip().split()))
    resolved_style = _detect_style_from_text(clean_prompt, selected_style=style)
    enhanced_prompt = build_styled_image_prompt(clean_prompt, resolved_style)
    target_model = (model or os.getenv("HF_IMAGE_MODEL") or DEFAULT_HF_IMAGE_MODEL).strip()

    if not clean_prompt:
        return ImageGenerationResult(
            success=False,
            prompt="",
            enhanced_prompt="",
            style=resolved_style,
            model=target_model,
            created_at=created_at,
            error="Image prompt cannot be empty.",
        )

    resolved_hf = _resolve_hf_token(hf_token)
    resolved_gemini = _resolve_gemini_api_key(gemini_api_key)
    failure_notes: list[str] = []

    # Attempt 1: Hugging Face InferenceClient (if configured or injected)
    if client is not None or (
        InferenceClient is not None
        and resolved_hf
        and resolved_hf.lower() not in PLACEHOLDER_API_KEYS
    ):
        try:
            inference_client = client if client is not None else InferenceClient(token=resolved_hf)
            pil_image = inference_client.text_to_image(
                prompt=enhanced_prompt,
                model=target_model,
            )
            if pil_image is not None:
                png_bytes = _pil_to_png_bytes(pil_image)
                if png_bytes:
                    return ImageGenerationResult(
                        success=True,
                        prompt=clean_prompt,
                        enhanced_prompt=enhanced_prompt,
                        style=resolved_style,
                        model=target_model,
                        image_bytes=png_bytes,
                        mime_type="image/png",
                        created_at=created_at,
                    )
            failure_notes.append("Hugging Face returned an empty image.")
        except Exception as exc:
            safe_err = _sanitize_token(str(exc), resolved_hf)
            low_err = safe_err.lower()
            if "401" in low_err or "403" in low_err or "unauthorized" in low_err or "invalid token" in low_err:
                failure_notes.append("Hugging Face authentication failed (invalid or restricted HF_TOKEN).")
            elif "402" in low_err or "credit" in low_err:
                failure_notes.append("Hugging Face Inference credits exceeded.")
            elif "429" in low_err or "rate limit" in low_err:
                failure_notes.append("Hugging Face rate limit reached.")
            else:
                failure_notes.append(f"Hugging Face error: {safe_err}")
    else:
        failure_notes.append("HF_TOKEN not configured.")

    # Attempt 2: Google Gemini / Imagen API (if configured)
    if resolved_gemini and resolved_gemini.lower() not in PLACEHOLDER_API_KEYS:
        gem_bytes, gem_model, gem_err = _try_gemini_image_generation(
            enhanced_prompt=enhanced_prompt,
            gemini_api_key=resolved_gemini,
        )
        if gem_bytes:
            return ImageGenerationResult(
                success=True,
                prompt=clean_prompt,
                enhanced_prompt=enhanced_prompt,
                style=resolved_style,
                model=gem_model,
                image_bytes=gem_bytes,
                mime_type="image/png",
                created_at=created_at,
            )
        if gem_err:
            failure_notes.append(f"Gemini image API unavailable ({gem_err})")

    # Attempt 3: Free keyless FLUX fallback (works without HF_TOKEN or paid Gemini quota)
    free_bytes, free_model, free_err = _try_pollinations_flux_generation(
        enhanced_prompt=enhanced_prompt,
    )
    if free_bytes:
        return ImageGenerationResult(
            success=True,
            prompt=clean_prompt,
            enhanced_prompt=enhanced_prompt,
            style=resolved_style,
            model=free_model,
            image_bytes=free_bytes,
            mime_type="image/png",
            created_at=created_at,
        )
    if free_err:
        failure_notes.append(f"Fallback generator error: {free_err}")

    return ImageGenerationResult(
        success=False,
        prompt=clean_prompt,
        enhanced_prompt=enhanced_prompt,
        style=resolved_style,
        model=target_model,
        created_at=created_at,
        error=" ".join(failure_notes),
    )
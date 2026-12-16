"""Live online image search, entity resolution, and visual verification."""

from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping
from urllib.parse import unquote, urlparse

import requests
from dotenv import load_dotenv
from tavily import TavilyClient

from config import ENV_PATH, PLACEHOLDER_API_KEYS

try:
    from PIL import Image as PILImage
except ImportError:  # pragma: no cover
    PILImage = None  # type: ignore[assignment]

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:  # pragma: no cover
    genai = None  # type: ignore[assignment]
    genai_types = None  # type: ignore[assignment]

RELIABLE_IMAGE_DOMAIN_SUFFIXES = (
    ".gov",
    ".gov.in",
    ".nic.in",
    ".gov.uk",
    ".edu",
    ".ac.in",
    ".org",
)

RELIABLE_IMAGE_DOMAINS = {
    "wikipedia.org",
    "en.wikipedia.org",
    "commons.wikimedia.org",
    "upload.wikimedia.org",
    "pib.gov.in",
    "pmindia.gov.in",
    "india.gov.in",
    "presidentofindia.nic.in",
    "isro.gov.in",
    "drdo.gov.in",
    "reuters.com",
    "apnews.com",
    "bbc.com",
    "bbc.co.uk",
    "thehindu.com",
    "indianexpress.com",
    "britannica.com",
    "nationalgeographic.com",
    "unsplash.com",
    "images.unsplash.com",
    "pexels.com",
    "images.pexels.com",
}

BLOCKED_IMAGE_URL_PATTERNS = (
    "favicon",
    "sprite",
    "logo",
    "icon",
    "pixel",
    "tracker",
    "1x1",
    "spacer",
    "badge",
    "button",
    "banner-ad",
    "doubleclick",
    "googlesyndication",
    "avatar",
    "profile-pic",
    "author",
    "placeholder",
    "default-image",
    "no-image",
    "locator_map",
    "location_map",
    "_map.",
    "-map.",
    "in_india",
    "emblem_of",
    "seal_of",
    "coat_of_arms",
    "flag_of",
    "signature",
    "diagram",
    "infographic",
    "chart",
    "graph",
    "cartoon",
    "caricature",
    "clipart",
    "vector",
)

LOW_QUALITY_TEXT_CUES = (
    "logo",
    "icon",
    "avatar",
    "author",
    "banner",
    "advertisement",
    "subscribe",
    "newsletter",
    "screenshot of website",
    "map of",
    "locator map",
    "location of",
    "emblem of",
    "seal of",
    "flag of",
    "coat of arms",
    "diagram",
    "infographic",
    "chart",
    "cartoon",
    "caricature",
    "signature of",
)

INDIRECT_ROLE_CUES = (
    "current",
    "present",
    "latest",
    "new",
    "incumbent",
    "chief minister",
    "cm",
    "prime minister",
    "pm",
    "president",
    "governor",
    "ceo",
    "captain",
    "coach",
    "winner",
    "minister",
    "leader",
    "director",
)

STOPWORDS = {
    "a",
    "an",
    "the",
    "of",
    "for",
    "in",
    "on",
    "at",
    "to",
    "with",
    "and",
    "or",
    "from",
    "online",
    "photo",
    "photos",
    "photograph",
    "photographs",
    "picture",
    "pictures",
    "pic",
    "pics",
    "image",
    "images",
    "real",
    "actual",
    "hd",
    "wallpaper",
    "wallpapers",
    "show",
    "find",
    "search",
    "get",
    "give",
    "me",
    "current",
    "present",
    "latest",
    "new",
}

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
}

WIKI_API_HEADERS = {
    "User-Agent": "CWRAG-Assistant/1.0 (https://localhost; contact@example.com)",
    "Accept": "application/json",
}


@dataclass(frozen=True)
class OnlineImageItem:
    """Validated online image result with source attribution metadata."""

    image_url: str
    title: str
    description: str
    source_url: str
    source_title: str
    source_domain: str
    is_authoritative: bool = False

    def to_metadata_dict(self) -> dict[str, Any]:
        """Serialize for Streamlit session persistence and SQLite message sources."""
        return {
            "kind": "online_image",
            "image_url": self.image_url,
            "title": self.title,
            "description": self.description,
            "source_url": self.source_url,
            "source_title": self.source_title,
            "source_domain": self.source_domain,
            "is_authoritative": self.is_authoritative,
        }


@dataclass
class OnlineImageSearchResponse:
    """Complete result from an online image search request."""

    query: str
    search_query: str
    searched_at: str = ""
    images: list[OnlineImageItem] = field(default_factory=list)
    status: str = "empty"  # "success" | "empty" | "unconfigured" | "error"
    error: str | None = None


def _load_env_once() -> None:
    if ENV_PATH.exists():
        load_dotenv(dotenv_path=ENV_PATH, override=False)
    else:
        load_dotenv(override=False)


def _resolve_tavily_key(explicit_key: str | None = None) -> str:
    if explicit_key is not None:
        return explicit_key.strip()
    _load_env_once()
    return (os.getenv("TAVILY_API_KEY") or "").strip()


def _resolve_gemini_key() -> str:
    _load_env_once()
    return (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()


def _candidate_gemini_models() -> list[str]:
    _load_env_once()
    configured = (os.getenv("GEMINI_MODEL") or "").strip()
    models = [configured] if configured else []
    for fallback in ("gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.0-flash"):
        if fallback not in models:
            models.append(fallback)
    return models


def _sanitize_secret(text: str, secret: str) -> str:
    msg = str(text or "").strip()
    if secret and secret in msg:
        msg = msg.replace(secret, "[REDACTED]")
    return msg


def _is_valid_http_url(url: str) -> bool:
    try:
        parsed = urlparse((url or "").strip())
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)
    except Exception:
        return False


def _extract_domain(url: str) -> str:
    try:
        netloc = urlparse(url).netloc.lower()
        return netloc[4:] if netloc.startswith("www.") else netloc
    except Exception:
        return ""


def _is_reliable_domain(domain: str) -> bool:
    clean = (domain or "").lower().strip()
    if not clean:
        return False
    if clean in RELIABLE_IMAGE_DOMAINS:
        return True
    if any(clean.endswith(suffix) for suffix in RELIABLE_IMAGE_DOMAIN_SUFFIXES):
        return True
    return any(clean.endswith(f".{auth}") for auth in RELIABLE_IMAGE_DOMAINS)


def _is_plausible_photo_url(url: str) -> bool:
    """Filter out icons, maps, diagrams, emblems, SVGs, and malformed URLs."""
    if not _is_valid_http_url(url):
        return False
    parsed = urlparse(url)
    path_low = unquote(parsed.path).lower()
    full_low = unquote(url).lower()

    if path_low.endswith((".svg", ".ico", ".gif", ".css", ".js", ".html", ".htm", ".pdf")):
        return False
    if any(bad in full_low for bad in BLOCKED_IMAGE_URL_PATTERNS):
        return False
    return True


def _tokenize_keywords(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]{2,}", unquote(text or "").lower())
    return {tok for tok in tokens if tok not in STOPWORDS}


def _clean_subject_query(subject: str) -> str:
    clean = " ".join((subject or "").strip().split())
    clean = re.sub(
        r"\b(?:from\s+online|online|on\s+internet|from\s+internet|on\s+google)\b",
        "",
        clean,
        flags=re.IGNORECASE,
    )
    clean = re.sub(
        r"\b(?:photos?|photographs?|pictures?|pics?|images?)\b",
        "",
        clean,
        flags=re.IGNORECASE,
    )
    clean = " ".join(clean.split()).strip(" .!?,-")
    return clean or " ".join((subject or "").strip().split())


def _resolve_visual_entity_name(
    clean_subject: str,
    tavily_client: Any | None = None,
) -> str:
    """Resolve role/office queries (e.g. 'current tamil nadu cm') using live date-grounded search."""
    low = clean_subject.lower()
    if not any(cue in low for cue in INDIRECT_ROLE_CUES):
        return clean_subject

    now = datetime.now()
    current_month_year = now.strftime("%B %Y")
    current_year = str(now.year)

    live_context_lines: list[str] = []
    if tavily_client is not None:
        for q in (
            f"who is {clean_subject} {current_month_year}",
            f"{clean_subject} {current_year}",
        ):
            try:
                web_resp = tavily_client.search(
                    query=q,
                    topic="general",
                    search_depth="advanced",
                    max_results=6,
                    include_images=False,
                    include_answer=True,
                    timeout=15.0,
                )
                if isinstance(web_resp, Mapping):
                    ans = " ".join(str(web_resp.get("answer") or "").strip().split())
                    if ans:
                        live_context_lines.append(f"Live Summary ({q}): {ans}")
                    for item in (web_resp.get("results") or [])[:5]:
                        title = " ".join(str(item.get("title") or "").strip().split())
                        snippet = " ".join(str(item.get("content") or "").strip().split())[:320]
                        if title or snippet:
                            live_context_lines.append(f"- {title}: {snippet}")
                if len(live_context_lines) >= 5:
                    break
            except Exception:
                continue

    if genai is None or genai_types is None:
        return clean_subject

    gem_key = _resolve_gemini_key()
    if not gem_key or gem_key.lower() in PLACEHOLDER_API_KEYS:
        return clean_subject

    client = genai.Client(api_key=gem_key)
    for model_name in _candidate_gemini_models():
        try:
            if live_context_lines:
                context_block = "\n".join(live_context_lines[:10])
                prompt = (
                    f"Today's date is {current_month_year}. Using ONLY the live web search results below "
                    f"(prioritizing {current_year} facts over older history), identify the exact current "
                    "person, place, or entity asked about. Reply with ONLY the short proper name "
                    "(2 to 5 words), with no title, role, or punctuation.\n\n"
                    f"Query: {clean_subject}\n\n"
                    f"Live Web Search Results:\n{context_block}"
                )
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=genai_types.GenerateContentConfig(
                        temperature=0.0,
                        max_output_tokens=24,
                    ),
                )
            else:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=(
                        f"Today's date is {current_month_year}. Search Google for the exact current "
                        "person or entity for this query. Reply with ONLY their short proper name (2-5 words).\n"
                        f"Query: {clean_subject}"
                    ),
                    config=genai_types.GenerateContentConfig(
                        tools=[{"google_search": {}}],
                        temperature=0.0,
                        max_output_tokens=24,
                    ),
                )

            resolved = " ".join((getattr(resp, "text", "") or "").strip().split()).strip(" .!?\"'")
            if 2 <= len(resolved) <= 60 and "\n" not in resolved:
                return resolved
        except Exception:
            continue

    return clean_subject


def _fetch_wikipedia_live_images(subject: str, limit: int = 3) -> list[OnlineImageItem]:
    """Fetch official verified subject images directly from Wikipedia's live API."""
    clean = " ".join((subject or "").strip().split())
    if not clean:
        return []

    items: list[OnlineImageItem] = []
    try:
        resp = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": clean,
                "gsrlimit": max(2, limit),
                "prop": "pageimages|info",
                "inprop": "url",
                "piprop": "original|thumbnail",
                "pithumbsize": 800,
                "format": "json",
            },
            headers=WIKI_API_HEADERS,
            timeout=8.0,
        )
        if resp.status_code != 200:
            return []

        data = resp.json()
        pages = (data.get("query") or {}).get("pages") or {}
        sorted_pages = sorted(pages.values(), key=lambda p: int(p.get("index", 999)))

        for page in sorted_pages:
            page_title = str(page.get("title") or clean).strip()
            page_url = str(page.get("fullurl") or "https://en.wikipedia.org").strip()
            orig = page.get("original") or {}
            thumb = page.get("thumbnail") or {}
            img_url = str(orig.get("source") or thumb.get("source") or "").strip()

            if not _is_plausible_photo_url(img_url):
                continue

            items.append(
                OnlineImageItem(
                    image_url=img_url,
                    title=f"{page_title} (Wikipedia)",
                    description=f"Official image from Wikipedia article: {page_title}",
                    source_url=page_url,
                    source_title=f"{page_title} - Wikipedia",
                    source_domain="en.wikipedia.org",
                    is_authoritative=True,
                )
            )
            if len(items) >= limit:
                break
    except Exception:
        return []

    return items


def _build_image_search_query(resolved_subject: str, was_resolved: bool) -> str:
    clean = " ".join((resolved_subject or "").strip().split())
    if not clean:
        return ""
    if was_resolved:
        return f"{clean} {datetime.now().year} photo"
    return f"{clean} photo"


def _compute_relevance_score(
    query_tokens: set[str],
    image_url: str,
    description: str,
    page_title: str,
    is_top_level_tavily_image: bool,
    is_authoritative: bool,
) -> float:
    """Score how closely an image matches the resolved subject query."""
    combined_low = unquote(f"{description} {page_title} {image_url}").lower()
    if any(cue in combined_low for cue in LOW_QUALITY_TEXT_CUES):
        return -10.0

    score = 0.0
    if is_top_level_tavily_image:
        score += 2.5

    desc_tokens = _tokenize_keywords(description)
    url_tokens = _tokenize_keywords(urlparse(image_url).path)
    title_tokens = _tokenize_keywords(page_title)

    if query_tokens:
        desc_overlap = len(query_tokens & desc_tokens) / len(query_tokens)
        url_overlap = len(query_tokens & url_tokens) / len(query_tokens)
        title_overlap = len(query_tokens & title_tokens) / len(query_tokens)

        score += desc_overlap * 8.0
        score += url_overlap * 4.5
        score += title_overlap * 2.5

        if desc_overlap == 0.0 and url_overlap == 0.0 and title_overlap == 0.0:
            score -= 8.0

    if is_authoritative:
        score += 0.8

    return score


def fetch_image_bytes_safe(
    image_url: str,
    timeout: float = 8.0,
    max_bytes: int = 8 * 1024 * 1024,
) -> bytes | None:
    """Download image bytes safely, verifying HTTP 200, image/* MIME type, and dimensions."""
    if not _is_valid_http_url(image_url):
        return None
    try:
        resp = requests.get(
            image_url,
            headers=BROWSER_HEADERS,
            timeout=timeout,
            stream=True,
            allow_redirects=True,
        )
        if resp.status_code != 200:
            return None

        content_type = (resp.headers.get("Content-Type") or "").lower()
        if "image/" not in content_type or "svg" in content_type:
            return None

        chunks: list[bytes] = []
        total = 0
        for chunk in resp.iter_content(chunk_size=16384):
            if not chunk:
                continue
            total += len(chunk)
            if total > max_bytes:
                return None
            chunks.append(chunk)

        data = b"".join(chunks)
        if len(data) < 4096:
            return None

        head_snip = data[:64].lstrip().lower()
        if head_snip.startswith((b"<!doctype", b"<html", b"<xml")):
            return None

        if PILImage is not None:
            try:
                with PILImage.open(io.BytesIO(data)) as img:
                    width, height = img.size
                    if width < 180 or height < 180:
                        return None
                    ratio = width / max(1, height)
                    if ratio > 3.5 or ratio < 0.3:
                        return None
            except Exception:
                pass

        return data
    except Exception:
        return None


def _verify_images_with_gemini_vision(
    verified_pairs: list[tuple[OnlineImageItem, bytes]],
    target_subject: str,
) -> list[OnlineImageItem]:
    """Use one fast multimodal Gemini call to filter out wrong people, maps, or unrelated thumbnails."""
    if len(verified_pairs) <= 1 or genai is None or genai_types is None or PILImage is None:
        return [item for item, _ in verified_pairs]

    gem_key = _resolve_gemini_key()
    if not gem_key or gem_key.lower() in PLACEHOLDER_API_KEYS:
        return [item for item, _ in verified_pairs]

    contents: list[Any] = [
        (
            f"You are verifying online image search results for the subject: '{target_subject}'.\n"
            "Look at each numbered image below. Reply ONLY with a comma-separated list of the "
            "1-based numbers of images that genuinely show this exact subject as a real photograph "
            "(exclude maps, logos, icons, cartoons, or different people). If none match, reply NONE."
        )
    ]

    valid_idx_map: list[OnlineImageItem] = []
    for item, raw_bytes in verified_pairs[:6]:
        try:
            with PILImage.open(io.BytesIO(raw_bytes)) as img:
                thumb = img.convert("RGB")
                thumb.thumbnail((512, 512))
                valid_idx_map.append(item)
                contents.append(f"Image {len(valid_idx_map)}:")
                contents.append(thumb)
        except Exception:
            continue

    if len(valid_idx_map) <= 1:
        return [item for item, _ in verified_pairs]

    client = genai.Client(api_key=gem_key)
    for model_name in _candidate_gemini_models():
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=genai_types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=32,
                ),
            )
            answer = (getattr(resp, "text", "") or "").strip().upper()
            if not answer:
                continue
            if "NONE" in answer:
                return [item for item, _ in verified_pairs]

            chosen_nums = [int(n) for n in re.findall(r"\b([1-6])\b", answer)]
            if chosen_nums:
                selected: list[OnlineImageItem] = []
                seen: set[str] = set()
                for num in chosen_nums:
                    if 1 <= num <= len(valid_idx_map):
                        cand = valid_idx_map[num - 1]
                        if cand.image_url not in seen:
                            seen.add(cand.image_url)
                            selected.append(cand)
                if selected:
                    return selected
        except Exception:
            continue

    return [item for item, _ in verified_pairs]


def _parse_tavily_images(
    raw_response: Mapping[str, Any] | dict[str, Any],
    fallback_subject: str,
    max_images: int,
) -> list[OnlineImageItem]:
    """Extract, deduplicate, score by subject relevance, and rank Tavily images."""
    scored_candidates: list[tuple[float, OnlineImageItem]] = []
    seen_image_urls: set[str] = set()
    query_tokens = _tokenize_keywords(fallback_subject)

    page_attr_by_img: dict[str, tuple[str, str, str]] = {}
    for res in raw_response.get("results", []) or []:
        page_url = str(res.get("url") or "").strip()
        page_title = " ".join(str(res.get("title") or "").strip().split())
        page_domain = _extract_domain(page_url)
        for entry in res.get("images") or []:
            img_url = str(entry.get("url") if isinstance(entry, dict) else entry or "").strip()
            if img_url and img_url not in page_attr_by_img:
                page_attr_by_img[img_url] = (page_url, page_title, page_domain)

    # 1. Prioritize top-level Tavily image search results
    for entry in raw_response.get("images", []) or []:
        if isinstance(entry, dict):
            img_url = str(entry.get("url") or "").strip()
            desc = " ".join(str(entry.get("description") or "").strip().split())
        else:
            img_url = str(entry or "").strip()
            desc = ""

        if not _is_plausible_photo_url(img_url) or img_url in seen_image_urls:
            continue

        seen_image_urls.add(img_url)
        img_domain = _extract_domain(img_url) or "web"
        page_url, page_title, page_domain = page_attr_by_img.get(img_url, ("", "", ""))
        attr_domain = page_domain or img_domain
        attr_url = page_url if _is_valid_http_url(page_url) else img_url
        is_auth = _is_reliable_domain(page_domain) or _is_reliable_domain(img_domain)

        rel_score = _compute_relevance_score(
            query_tokens=query_tokens,
            image_url=img_url,
            description=desc,
            page_title=page_title,
            is_top_level_tavily_image=True,
            is_authoritative=is_auth,
        )
        title = desc or page_title or f"{fallback_subject} ({attr_domain})"

        scored_candidates.append(
            (
                rel_score,
                OnlineImageItem(
                    image_url=img_url,
                    title=title[:140],
                    description=desc or page_title or fallback_subject,
                    source_url=attr_url,
                    source_title=page_title or attr_domain,
                    source_domain=attr_domain,
                    is_authoritative=is_auth,
                ),
            )
        )

    # 2. Secondary fallback: images embedded inside matching search result pages
    for res in raw_response.get("results", []) or []:
        page_url = str(res.get("url") or "").strip()
        page_title = " ".join(str(res.get("title") or "").strip().split())
        page_domain = _extract_domain(page_url)
        res_images = res.get("images") or []

        for entry in res_images:
            if isinstance(entry, dict):
                img_url = str(entry.get("url") or "").strip()
                desc = " ".join(str(entry.get("description") or "").strip().split())
            else:
                img_url = str(entry or "").strip()
                desc = ""

            if not _is_plausible_photo_url(img_url) or img_url in seen_image_urls:
                continue

            seen_image_urls.add(img_url)
            img_domain = _extract_domain(img_url)
            attr_domain = page_domain or img_domain or "web"
            attr_url = page_url if _is_valid_http_url(page_url) else img_url
            is_auth = _is_reliable_domain(page_domain) or _is_reliable_domain(img_domain)

            rel_score = _compute_relevance_score(
                query_tokens=query_tokens,
                image_url=img_url,
                description=desc,
                page_title=page_title,
                is_top_level_tavily_image=False,
                is_authoritative=is_auth,
            )
            title = desc or page_title or f"{fallback_subject} ({attr_domain})"

            scored_candidates.append(
                (
                    rel_score,
                    OnlineImageItem(
                        image_url=img_url,
                        title=title[:140],
                        description=desc or page_title or fallback_subject,
                        source_url=attr_url,
                        source_title=page_title or attr_domain,
                        source_domain=attr_domain,
                        is_authoritative=is_auth,
                    ),
                )
            )

    scored_candidates.sort(key=lambda pair: pair[0], reverse=True)

    relevant_only = [item for sc, item in scored_candidates if sc > 1.5]
    ranked = relevant_only if relevant_only else [item for sc, item in scored_candidates if sc > -2.0]
    return ranked[: max(1, max_images)]


def search_online_images(
    subject_query: str,
    api_key: str | None = None,
    client: Any | None = None,
    max_images: int = 6,
    validate_urls: bool = True,
    timeout: float = 25.0,
) -> OnlineImageSearchResponse:
    """Search online for live verified photos using Tavily + Wikipedia + Gemini visual check."""
    searched_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    clean_subject = _clean_subject_query(subject_query)

    if not clean_subject:
        return OnlineImageSearchResponse(
            query="",
            search_query="",
            searched_at=searched_at,
            status="empty",
            error="Image search query cannot be empty.",
        )

    resolved_key = _resolve_tavily_key(api_key)
    if client is None:
        if not resolved_key or resolved_key.lower() in PLACEHOLDER_API_KEYS:
            return OnlineImageSearchResponse(
                query=clean_subject,
                search_query=_build_image_search_query(clean_subject, was_resolved=False),
                searched_at=searched_at,
                status="unconfigured",
                error=(
                    "TAVILY_API_KEY is missing or still a placeholder in .env. "
                    "Add a valid Tavily API key (`TAVILY_API_KEY=tvly-...`) to search online images."
                ),
            )
        tavily_client = TavilyClient(api_key=resolved_key)
    else:
        tavily_client = client

    resolved_subject = _resolve_visual_entity_name(clean_subject, tavily_client=tavily_client)
    was_resolved = resolved_subject.lower() != clean_subject.lower()
    search_query = _build_image_search_query(resolved_subject, was_resolved=was_resolved)
    display_query = (
        f"{resolved_subject} ({clean_subject})" if was_resolved else clean_subject
    )

    try:
        raw_resp = tavily_client.search(
            query=search_query,
            topic="general",
            search_depth="advanced",
            max_results=8,
            include_images=True,
            include_image_descriptions=True,
            include_answer=False,
            timeout=timeout,
        )
        tavily_candidates = _parse_tavily_images(
            raw_resp or {},
            fallback_subject=resolved_subject,
            max_images=max_images * 3,
        )

        # Retry with clean resolved name if year-appended query returned few results
        if len(tavily_candidates) < 2 and search_query.lower() != resolved_subject.lower():
            retry_resp = tavily_client.search(
                query=resolved_subject,
                topic="general",
                search_depth="basic",
                max_results=8,
                include_images=True,
                include_image_descriptions=True,
                include_answer=False,
                timeout=timeout,
            )
            extra = _parse_tavily_images(
                retry_resp or {},
                fallback_subject=resolved_subject,
                max_images=max_images * 2,
            )
            existing_urls = {c.image_url for c in tavily_candidates}
            for item in extra:
                if item.image_url not in existing_urls:
                    tavily_candidates.append(item)
                    existing_urls.add(item.image_url)

        # Merge verified Wikipedia portrait candidates for the resolved entity
        wiki_candidates = _fetch_wikipedia_live_images(resolved_subject, limit=2)
        candidates: list[OnlineImageItem] = []
        seen_urls: set[str] = set()
        for item in [*wiki_candidates, *tavily_candidates]:
            if item.image_url not in seen_urls:
                seen_urls.add(item.image_url)
                candidates.append(item)

        verified_images: list[OnlineImageItem] = []
        if validate_urls:
            downloaded_pairs: list[tuple[OnlineImageItem, bytes]] = []
            for item in candidates:
                if len(downloaded_pairs) >= max(max_images + 2, 6):
                    break
                img_bytes = fetch_image_bytes_safe(item.image_url, timeout=6.0)
                if img_bytes is not None:
                    downloaded_pairs.append((item, img_bytes))

            vis_filtered = _verify_images_with_gemini_vision(
                downloaded_pairs,
                target_subject=resolved_subject,
            )
            verified_images = vis_filtered[:max_images]
        else:
            verified_images = candidates[:max_images]

        if not verified_images:
            return OnlineImageSearchResponse(
                query=display_query,
                search_query=search_query,
                searched_at=searched_at,
                images=[],
                status="empty",
                error=(
                    f"No accessible online photos were found for '{resolved_subject}'. "
                    "Try a more specific name or subject."
                ),
            )

        return OnlineImageSearchResponse(
            query=display_query,
            search_query=search_query,
            searched_at=searched_at,
            images=verified_images,
            status="success",
            error=None,
        )

    except Exception as exc:
        safe_err = _sanitize_secret(str(exc), resolved_key)
        low_err = safe_err.lower()
        if "401" in low_err or "unauthorized" in low_err or "invalid api key" in low_err:
            user_err = "Tavily API authentication failed. Verify TAVILY_API_KEY in .env."
        elif "429" in low_err or "rate limit" in low_err:
            user_err = "Tavily rate limit reached. Please wait a moment and try again."
        elif "timeout" in low_err or "timed out" in low_err:
            user_err = "Online image search timed out. Please try again."
        else:
            user_err = f"Online image search failed: {safe_err or 'Unknown error.'}"

        return OnlineImageSearchResponse(
            query=display_query,
            search_query=search_query,
            searched_at=searched_at,
            images=[],
            status="error",
            error=user_err,
        )
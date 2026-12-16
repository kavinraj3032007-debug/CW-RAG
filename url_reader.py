"""Webpage and PDF URL extraction with boilerplate removal and graceful fallbacks."""

from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from pypdf import PdfReader

from config import ENV_PATH, PLACEHOLDER_API_KEYS

try:
    from tavily import TavilyClient
except ImportError:  # pragma: no cover
    TavilyClient = None  # type: ignore[assignment]

URL_REGEX = re.compile(r"https?://[^\s<>\"'\]\)]+", flags=re.IGNORECASE)

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

NOISE_TAGS = (
    "script",
    "style",
    "noscript",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "iframe",
    "svg",
    "canvas",
    "button",
)

NOISE_ATTR_PATTERN = re.compile(
    r"(nav|menu|sidebar|footer|header|cookie|banner|advert|promo|popup|modal|social|share|breadcrumb|related-posts)",
    flags=re.IGNORECASE,
)


@dataclass
class UrlReadResponse:
    """Structured result of reading and cleaning content from a URL."""

    url: str
    normalized_url: str
    title: str = ""
    headings: list[str] = field(default_factory=list)
    content: str = ""
    content_type: str = "unknown"  # "webpage" | "pdf" | "unknown"
    extraction_method: str = "none"  # "tavily_extract" | "html_bs4" | "pdf_pypdf" | "none"
    fetched_at: str = ""
    success: bool = False
    error: str | None = None
    is_from_memory: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize URL read telemetry for UI metadata and exports."""
        return {
            "url": self.normalized_url or self.url,
            "title": self.title,
            "headings": list(self.headings),
            "content_type": self.content_type,
            "extraction_method": self.extraction_method,
            "fetched_at": self.fetched_at,
            "success": self.success,
            "error": self.error,
            "is_from_memory": self.is_from_memory,
        }


def extract_urls_from_text(text: str) -> list[str]:
    """Extract unique HTTP/HTTPS URLs from user input while trimming trailing punctuation."""
    if not text:
        return []
    matches = URL_REGEX.findall(text)
    cleaned_urls: list[str] = []
    seen: set[str] = set()
    for raw in matches:
        cleaned = raw.rstrip(".,;:!?\"')]>}")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            cleaned_urls.append(cleaned)
    return cleaned_urls


def contains_url(text: str) -> bool:
    """Return True if the text contains at least one HTTP/HTTPS URL."""
    return bool(extract_urls_from_text(text))


def validate_and_normalize_url(raw_url: str) -> tuple[bool, str, str | None]:
    """Validate URL syntax and scheme."""
    candidate = (raw_url or "").strip().rstrip(".,;:!?\"')]>}")
    if not candidate:
        return False, "", "No URL was provided."

    if not re.match(r"^https?://", candidate, flags=re.IGNORECASE):
        candidate = f"https://{candidate}"

    try:
        parsed = urlparse(candidate)
    except Exception:
        return False, candidate, "The provided URL format is invalid."

    if parsed.scheme.lower() not in {"http", "https"}:
        return False, candidate, "Only HTTP and HTTPS URLs are supported."

    hostname = (parsed.hostname or "").strip().lower()
    if not hostname or ("." not in hostname and hostname != "localhost"):
        return False, candidate, f"Invalid domain name in URL: '{candidate}'."

    return True, candidate, None


def _resolve_tavily_key(explicit_key: str | None = None) -> str:
    if explicit_key is not None:
        return explicit_key.strip()
    if ENV_PATH.exists():
        load_dotenv(dotenv_path=ENV_PATH, override=False)
    else:
        load_dotenv(override=False)
    return (os.getenv("TAVILY_API_KEY") or "").strip()


def _sanitize_secret(message: str, secret: str) -> str:
    cleaned = str(message or "").strip()
    if secret and secret in cleaned:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def _clean_text_blocks(raw_text: str, max_chars: int = 16000) -> str:
    """Normalize whitespace and collapse duplicate boilerplate lines."""
    lines = [
        " ".join(line.split())
        for line in (raw_text or "").splitlines()
    ]
    deduped: list[str] = []
    seen_short: set[str] = set()
    for line in lines:
        if not line:
            continue
        low = line.lower()
        if len(line) < 60:
            if low in seen_short:
                continue
            seen_short.add(low)
        deduped.append(line)

    joined = "\n\n".join(deduped).strip()
    if len(joined) > max_chars:
        joined = joined[: max_chars - 3].rstrip() + "..."
    return joined


def _extract_pdf_bytes(pdf_bytes: bytes, url: str, max_chars: int = 16000) -> tuple[str, list[str], str]:
    """Extract title, headings, and text from PDF bytes."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    title = ""
    if reader.metadata and getattr(reader.metadata, "title", None):
        title = str(reader.metadata.title).strip()
    if not title:
        path_name = urlparse(url).path.rsplit("/", 1)[-1]
        title = path_name or "PDF Document"

    page_texts: list[str] = []
    headings: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        if txt:
            headings.append(f"Page {idx}")
            page_texts.append(f"[Page {idx}]\n{txt}")
        if sum(len(p) for p in page_texts) >= max_chars:
            break

    combined = _clean_text_blocks("\n\n".join(page_texts), max_chars=max_chars)
    return title, headings[:25], combined


def _parse_html_content(html: str, url: str, max_chars: int = 16000) -> tuple[str, list[str], str]:
    """Strip navigation, ads, scripts, and extract clean title, headings, and body text."""
    soup = BeautifulSoup(html, "html.parser")

    title = ""
    if soup.title and soup.title.string:
        title = " ".join(soup.title.string.split()).strip()
    if not title:
        og_title = soup.find("meta", attrs={"property": "og:title"})
        if og_title and og_title.get("content"):
            title = " ".join(str(og_title["content"]).split()).strip()
    if not title:
        title = urlparse(url).netloc or "Webpage"

    meta_desc = ""
    desc_tag = soup.find("meta", attrs={"name": "description"}) or soup.find(
        "meta", attrs={"property": "og:description"}
    )
    if desc_tag and desc_tag.get("content"):
        meta_desc = " ".join(str(desc_tag["content"]).split()).strip()

    for tag in soup.find_all(NOISE_TAGS):
        tag.decompose()

    for el in list(soup.find_all(True)):
        if getattr(el, "attrs", None) is None:
            continue
        classes = " ".join(el.get("class") or [])
        el_id = str(el.get("id") or "")
        if NOISE_ATTR_PATTERN.search(f"{classes} {el_id}"):
            if el.name not in {"body", "html", "main", "article"}:
                el.decompose()

    main_container = (
        soup.find("main")
        or soup.find("article")
        or soup.find(attrs={"role": "main"})
        or soup.body
        or soup
    )

    headings: list[str] = []
    for h_tag in main_container.find_all(["h1", "h2", "h3"]):
        h_text = " ".join(h_tag.get_text(" ", strip=True).split())
        if h_text and h_text not in headings:
            headings.append(h_text)

    blocks: list[str] = []
    if meta_desc:
        blocks.append(f"Page Description: {meta_desc}")

    for node in main_container.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre", "td"]):
        text = " ".join(node.get_text(" ", strip=True).split())
        if not text:
            continue
        if node.name in {"h1", "h2", "h3", "h4"}:
            blocks.append(f"## {text}")
        elif node.name == "li":
            blocks.append(f"- {text}")
        else:
            blocks.append(text)

    cleaned = _clean_text_blocks("\n".join(blocks), max_chars=max_chars)
    if len(cleaned) < 120:
        fallback_raw = main_container.get_text("\n", strip=True)
        cleaned = _clean_text_blocks(fallback_raw, max_chars=max_chars)

    return title, headings[:25], cleaned


def _extract_headings_from_markdown(text: str) -> list[str]:
    headings: list[str] = []
    for line in (text or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            clean_h = stripped.lstrip("#").strip()
            if clean_h and clean_h not in headings:
                headings.append(clean_h)
    return headings[:25]


def _try_tavily_extract(
    url: str,
    tavily_api_key: str,
    max_chars: int = 16000,
) -> tuple[str, list[str], str] | None:
    """Use Tavily Extract API for JS-rendered and standard webpages when available."""
    if TavilyClient is None or not tavily_api_key or tavily_api_key.lower() in PLACEHOLDER_API_KEYS:
        return None

    client = TavilyClient(api_key=tavily_api_key)
    response = client.extract(urls=[url])
    results = (response or {}).get("results") or []
    if not results:
        return None

    first = results[0]
    raw_content = str(first.get("raw_content") or first.get("content") or "").strip()
    if not raw_content:
        return None

    title = " ".join(str(first.get("title") or "").split()).strip()
    if not title:
        for line in raw_content.splitlines():
            clean_line = line.lstrip("#").strip()
            if clean_line:
                title = clean_line[:120]
                break
    if not title:
        title = urlparse(url).netloc or "Webpage"

    headings = _extract_headings_from_markdown(raw_content)
    cleaned = _clean_text_blocks(raw_content, max_chars=max_chars)
    if len(cleaned) < 120:
        return None
    return title, headings, cleaned


def read_url_content(
    url: str,
    tavily_api_key: str | None = None,
    timeout: float = 20.0,
    max_content_chars: int = 16000,
) -> UrlReadResponse:
    """Fetch and extract clean text from a webpage or PDF URL with graceful error handling."""
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    is_valid, normalized_url, validation_err = validate_and_normalize_url(url)
    if not is_valid:
        return UrlReadResponse(
            url=url,
            normalized_url=normalized_url,
            fetched_at=fetched_at,
            success=False,
            error=validation_err or "Invalid URL.",
        )

    is_pdf_extension = urlparse(normalized_url).path.lower().endswith(".pdf")
    resolved_tavily = _resolve_tavily_key(tavily_api_key)

    # 1. For non-PDF URLs, try Tavily Extract first (handles JS-rendered pages cleanly).
    if not is_pdf_extension and resolved_tavily and resolved_tavily.lower() not in PLACEHOLDER_API_KEYS:
        try:
            tavily_data = _try_tavily_extract(
                normalized_url,
                tavily_api_key=resolved_tavily,
                max_chars=max_content_chars,
            )
            if tavily_data is not None:
                title, headings, cleaned_content = tavily_data
                return UrlReadResponse(
                    url=url,
                    normalized_url=normalized_url,
                    title=title,
                    headings=headings,
                    content=cleaned_content,
                    content_type="webpage",
                    extraction_method="tavily_extract",
                    fetched_at=fetched_at,
                    success=True,
                )
        except Exception:
            # Fall back to direct HTTP + BeautifulSoup/pypdf extraction.
            pass

    # 2. Direct HTTP fetch (supports both PDF URLs and HTML webpages).
    try:
        resp = requests.get(
            normalized_url,
            headers={"User-Agent": DEFAULT_USER_AGENT, "Accept": "text/html,application/pdf,*/*;q=0.8"},
            timeout=timeout,
            allow_redirects=True,
        )
        resp.raise_for_status()
    except requests.exceptions.Timeout:
        return UrlReadResponse(
            url=url,
            normalized_url=normalized_url,
            fetched_at=fetched_at,
            success=False,
            error=f"Timed out while trying to load '{normalized_url}'. The website took too long to respond.",
        )
    except requests.exceptions.HTTPError as exc:
        status_code = exc.response.status_code if exc.response is not None else "HTTP"
        return UrlReadResponse(
            url=url,
            normalized_url=normalized_url,
            fetched_at=fetched_at,
            success=False,
            error=f"Could not access '{normalized_url}' (HTTP {status_code} error).",
        )
    except requests.exceptions.RequestException as exc:
        safe_msg = _sanitize_secret(str(exc), resolved_tavily)
        return UrlReadResponse(
            url=url,
            normalized_url=normalized_url,
            fetched_at=fetched_at,
            success=False,
            error=f"Failed to connect to '{normalized_url}': {safe_msg or 'Network error.'}",
        )

    content_type_header = (resp.headers.get("Content-Type") or "").lower()
    raw_bytes = resp.content or b""
    is_pdf = (
        is_pdf_extension
        or "application/pdf" in content_type_header
        or raw_bytes[:5] == b"%PDF-"
    )

    if is_pdf:
        try:
            title, headings, pdf_text = _extract_pdf_bytes(
                raw_bytes,
                url=normalized_url,
                max_chars=max_content_chars,
            )
            if not pdf_text:
                return UrlReadResponse(
                    url=url,
                    normalized_url=normalized_url,
                    title=title,
                    content_type="pdf",
                    fetched_at=fetched_at,
                    success=False,
                    error="The PDF URL was downloaded, but no selectable text could be extracted (it may be scanned images).",
                )
            return UrlReadResponse(
                url=url,
                normalized_url=normalized_url,
                title=title,
                headings=headings,
                content=pdf_text,
                content_type="pdf",
                extraction_method="pdf_pypdf",
                fetched_at=fetched_at,
                success=True,
            )
        except Exception as exc:
            return UrlReadResponse(
                url=url,
                normalized_url=normalized_url,
                content_type="pdf",
                fetched_at=fetched_at,
                success=False,
                error=f"Failed to parse PDF content from '{normalized_url}': {exc}",
            )

    # 3. Parse HTML webpage
    html_text = resp.text or ""
    if not html_text.strip():
        return UrlReadResponse(
            url=url,
            normalized_url=normalized_url,
            content_type="webpage",
            fetched_at=fetched_at,
            success=False,
            error=f"The webpage at '{normalized_url}' returned an empty response.",
        )

    title, headings, cleaned_html = _parse_html_content(
        html_text,
        url=normalized_url,
        max_chars=max_content_chars,
    )
    if not cleaned_html or len(cleaned_html) < 40:
        return UrlReadResponse(
            url=url,
            normalized_url=normalized_url,
            title=title,
            content_type="webpage",
            fetched_at=fetched_at,
            success=False,
            error=(
                f"No readable article or text content could be extracted from '{normalized_url}'. "
                "The page may require interactive login or block automated reading."
            ),
        )

    return UrlReadResponse(
        url=url,
        normalized_url=normalized_url,
        title=title,
        headings=headings,
        content=cleaned_html,
        content_type="webpage",
        extraction_method="html_bs4",
        fetched_at=fetched_at,
        success=True,
    )
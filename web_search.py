"""Real-time internet search integration powered by the Tavily Search API."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from urllib.parse import urlparse, urlunparse

from dotenv import load_dotenv
from tavily import TavilyClient

from config import ENV_PATH, PLACEHOLDER_API_KEYS

AUTHORITATIVE_DOMAIN_SUFFIXES = (
    ".gov",
    ".gov.in",
    ".nic.in",
    ".gov.uk",
    ".edu",
    ".ac.in",
)

AUTHORITATIVE_DOMAINS = {
    "python.org",
    "docs.python.org",
    "peps.python.org",
    "pib.gov.in",
    "pmindia.gov.in",
    "tn.gov.in",
    "india.gov.in",
    "myscheme.gov.in",
    "upsc.gov.in",
    "ssc.gov.in",
    "tnpsc.gov.in",
    "ncs.gov.in",
    "reuters.com",
    "apnews.com",
    "bbc.com",
    "bbc.co.uk",
    "thehindu.com",
    "indianexpress.com",
    "ptinews.com",
    "livemint.com",
    "economictimes.indiatimes.com",
    "nature.com",
    "science.org",
    "arxiv.org",
    "openai.com",
    "anthropic.com",
    "blog.google",
    "deepmind.google",
    "ai.meta.com",
    "ai.google.dev",
    "wikipedia.org",
    "en.wikipedia.org",
}

NEWS_TOPIC_TERMS = (
    "news",
    "breaking",
    "headline",
    "headlines",
    "today's",
    "today",
    "yesterday",
    "this week",
    "this month",
    "announcement",
    "announcements",
    "announced",
    "stock market",
    "share market",
    "sensex",
    "nifty",
    "job notification",
    "job notifications",
    "recruitment",
    "vacancy",
    "vacancies",
    "sports",
    "match",
    "tournament",
    "ipl",
    "world cup",
    "box office",
    "scientific development",
    "scientific developments",
    "breakthrough",
    "recent event",
    "recent events",
    "current affairs",
)

LIVE_PHRASE_TRIGGERS = (
    "current affairs",
    "current price",
    "current rate",
    "current status",
    "current version",
    "current ceo",
    "current president",
    "current prime minister",
    "current chief minister",
    "currently",
    "latest",
    "today",
    "today's",
    "yesterday",
    "right now",
    "as of",
    "recent",
    "recently",
    "breaking",
    "news",
    "this week",
    "this month",
    "this year",
    "live",
    "price",
    "weather",
    "forecast",
    "trending",
    "2025",
    "2026",
    "2027",
    "chief minister",
    "prime minister",
    "president",
    "governor",
    "mayor",
    "minister",
    "ceo",
    "government scheme",
    "government schemes",
    "scheme",
    "yojana",
    "job notification",
    "job notifications",
    "recruitment",
    "vacancy",
    "vacancies",
    "admit card",
    "exam date",
    "python version",
    "latest version",
    "release date",
    "stock market",
    "share price",
    "sensex",
    "nifty",
    "crypto",
    "bitcoin",
    "sports",
    "match result",
    "who won",
    "box office",
    "scientific development",
    "scientific developments",
    "technology update",
    "technology updates",
    "tech updates",
    "announcement",
    "announcements",
)

NON_LIVE_TECHNICAL_EXCLUSIONS = (
    "electric current",
    "alternating current",
    "direct current",
    "current flow",
    "current density",
    "current loop",
    "ocean current",
    "eddy current",
)

EDUCATIONAL_CONCEPT_PREFIXES = (
    "explain ",
    "what is ",
    "define ",
    "what are the types of ",
    "difference between ",
    "how does ",
    "how do ",
    "teach me ",
    "write a python ",
    "write code ",
    "solve ",
    "calculate ",
)

PERSONAL_MEMORY_CUES = (
    "my name",
    "who am i",
    "my college",
    "my course",
    "am i studying",
    "my project",
    "am i developing",
    "do i know",
    "my skills",
    "did i mention",
    "did we discuss",
)


@dataclass(frozen=True)
class SearchParams:
    """Tavily query parameters tuned for the question type."""

    topic: str  # "general" or "news"
    search_depth: str = "advanced"
    max_results: int = 8
    include_answer: bool = True
    include_raw_content: bool = True
    time_range: str | None = None
    days: int | None = None


@dataclass(frozen=True)
class WebSearchResultItem:
    """Structured web search result returned from Tavily."""

    title: str
    domain: str
    url: str
    content: str
    raw_content: str = ""
    published_date: str | None = None
    score: float = 0.0
    is_authoritative: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary compatible with callers and UI metadata."""
        return {
            "title": self.title,
            "domain": self.domain,
            "url": self.url,
            "content": self.content,
            "raw_content": self.raw_content,
            "published_date": self.published_date,
            "score": self.score,
            "is_authoritative": self.is_authoritative,
        }


@dataclass
class WebSearchResponse:
    """Complete live web search execution result and telemetry."""

    query: str
    executed_queries: list[str] = field(default_factory=list)
    search_used: bool = False
    search_type: str = "none"
    time_range: str | None = None
    search_performed_at: str = ""
    current_date_str: str = ""
    results: list[WebSearchResultItem] = field(default_factory=list)
    tavily_answer: str = ""
    status: str = "skipped"  # "success" | "empty" | "error" | "skipped" | "unconfigured"
    error: str | None = None
    refined_retry_used: bool = False


def _sanitize_secret(text: str, secret: str) -> str:
    msg = str(text or "").strip()
    if secret and secret in msg:
        msg = msg.replace(secret, "[REDACTED]")
    return msg


def _canonicalize_url(url: str) -> str:
    try:
        parsed = urlparse((url or "").strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return ""
        clean_path = parsed.path.rstrip("/") or "/"
        return urlunparse(
            (parsed.scheme.lower(), parsed.netloc.lower(), clean_path, "", parsed.query, "")
        )
    except Exception:
        return ""


def _extract_domain(url: str) -> str:
    try:
        netloc = urlparse(url).netloc.lower()
        return netloc[4:] if netloc.startswith("www.") else netloc
    except Exception:
        return ""


def _is_authoritative_domain(domain: str) -> bool:
    clean = (domain or "").lower().strip()
    if not clean:
        return False
    if clean in AUTHORITATIVE_DOMAINS:
        return True
    if any(clean.endswith(suffix) for suffix in AUTHORITATIVE_DOMAIN_SUFFIXES):
        return True
    return any(clean.endswith(f".{auth}") for auth in AUTHORITATIVE_DOMAINS)


def should_use_web_search(question: str) -> bool:
    """Detect whether a user question genuinely requires live internet search."""
    q = " ".join((question or "").lower().split())
    if not q:
        return False

    if any(excl in q for excl in NON_LIVE_TECHNICAL_EXCLUSIONS):
        return False

    if any(cue in q for cue in PERSONAL_MEMORY_CUES) and not any(
        t in q for t in ("news", "weather", "stock", "chief minister", "prime minister")
    ):
        return False

    has_live_trigger = any(
        re.search(rf"\b{re.escape(term.strip())}\b", q)
        if term.strip().isalnum()
        else (term in q)
        for term in LIVE_PHRASE_TRIGGERS
    )
    if has_live_trigger:
        return True

    if any(q.startswith(prefix) for prefix in EDUCATIONAL_CONCEPT_PREFIXES):
        return False

    return False


def classify_search_parameters(
    question: str,
    max_results: int = 8,
    include_raw_content: bool = True,
) -> SearchParams:
    """Choose Tavily search parameters tuned for current-affairs vs official office queries."""
    q = " ".join((question or "").lower().split())

    is_office_or_policy_or_version = any(
        term in q
        for term in (
            "chief minister",
            "prime minister",
            "president",
            "governor",
            "mayor",
            "minister",
            "ceo",
            "government scheme",
            "government schemes",
            "scheme",
            "yojana",
            "policy",
            "python version",
            "latest version",
        )
    )

    is_news_query = (not is_office_or_policy_or_version) and any(
        term in q for term in NEWS_TOPIC_TERMS
    )

    if is_news_query:
        time_range: str | None = "week"
        days: int | None = 7
        if any(w in q for w in ("today", "today's", "yesterday", "right now", "breaking")):
            time_range = "day"
            days = 3
        elif any(
            w in q
            for w in (
                "this month",
                "job notification",
                "job notifications",
                "recruitment",
                "vacancy",
            )
        ):
            time_range = "month"
            days = 30
        elif "this year" in q:
            time_range = "year"
            days = 365

        return SearchParams(
            topic="news",
            search_depth="advanced",
            max_results=max_results,
            include_answer=True,
            include_raw_content=include_raw_content,
            time_range=time_range,
            days=days,
        )

    return SearchParams(
        topic="general",
        search_depth="advanced",
        max_results=max_results,
        include_answer=True,
        include_raw_content=include_raw_content,
        time_range=None,
        days=None,
    )


def _resolve_tavily_api_key(explicit_key: str | None = None) -> str:
    if explicit_key is not None:
        return explicit_key.strip()
    if ENV_PATH.exists():
        load_dotenv(dotenv_path=ENV_PATH, override=False)
    else:
        load_dotenv(override=False)
    return (os.getenv("TAVILY_API_KEY") or "").strip()


def _parse_tavily_results(
    raw_response: Mapping[str, Any] | dict[str, Any],
) -> tuple[list[WebSearchResultItem], str]:
    """Extract, deduplicate (by canonical URL, title, and snippet), and rank web results."""
    answer = str(raw_response.get("answer") or "").strip()
    parsed_items: list[WebSearchResultItem] = []
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    seen_snippets: set[str] = set()

    for item in raw_response.get("results", []) or []:
        raw_url = str(item.get("url") or "").strip()
        canonical_url = _canonicalize_url(raw_url)
        if not canonical_url or canonical_url in seen_urls:
            continue

        content = " ".join(str(item.get("content") or "").strip().split())
        raw_content = str(item.get("raw_content") or "").strip()
        if len(raw_content) > 1800:
            raw_content = raw_content[:1797].rstrip() + "..."

        if not content and not raw_content:
            continue

        domain = _extract_domain(raw_url)
        title = " ".join(str(item.get("title") or "").strip().split()) or domain or "Web Source"

        norm_title = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()
        norm_snippet = re.sub(r"[^a-z0-9]+", " ", content[:160].lower()).strip()
        if (norm_title and norm_title in seen_titles) or (
            norm_snippet and len(norm_snippet) > 40 and norm_snippet in seen_snippets
        ):
            continue

        seen_urls.add(canonical_url)
        if norm_title:
            seen_titles.add(norm_title)
        if norm_snippet:
            seen_snippets.add(norm_snippet)

        pub_raw = item.get("published_date") or item.get("publishedDate")
        published_date = str(pub_raw).strip() if pub_raw else None

        try:
            score = float(item.get("score") or 0.0)
        except (TypeError, ValueError):
            score = 0.0

        parsed_items.append(
            WebSearchResultItem(
                title=title,
                domain=domain,
                url=raw_url,
                content=content or raw_content[:400],
                raw_content=raw_content,
                published_date=published_date,
                score=round(score, 4),
                is_authoritative=_is_authoritative_domain(domain),
            )
        )

    parsed_items.sort(
        key=lambda r: (
            1 if r.is_authoritative else 0,
            r.score,
        ),
        reverse=True,
    )
    return parsed_items, answer


def _build_refined_query(original_query: str, params: SearchParams) -> str:
    clean = " ".join(original_query.strip().split())
    low = clean.lower()
    if params.topic == "general" and "official" not in low:
        return f"{clean} official"
    if "latest" not in low:
        return f"{clean} latest"
    return f"{clean} {datetime.now().year}"


def _execute_tavily_call(
    tavily_client: Any,
    query: str,
    params: SearchParams,
    timeout: float,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "query": query,
        "topic": params.topic,
        "search_depth": params.search_depth,
        "max_results": params.max_results,
        "include_answer": params.include_answer,
        "include_raw_content": params.include_raw_content,
        "timeout": timeout,
    }
    if params.topic == "news":
        if params.time_range:
            kwargs["time_range"] = params.time_range
        if params.days is not None:
            kwargs["days"] = params.days
    return tavily_client.search(**kwargs)


def perform_live_web_search(
    query: str,
    api_key: str | None = None,
    client: Any | None = None,
    max_results: int = 8,
    include_raw_content: bool = True,
    timeout: float = 30.0,
) -> WebSearchResponse:
    """Execute a live Tavily search with deduplication, validation, and retry."""
    now = datetime.now()
    current_date_str = now.strftime("%B %d, %Y")
    performed_at = now.strftime("%Y-%m-%d %H:%M:%S")
    clean_query = " ".join((query or "").strip().split())

    if not clean_query:
        return WebSearchResponse(
            query="",
            search_used=False,
            search_performed_at=performed_at,
            current_date_str=current_date_str,
            status="empty",
            error="Cannot perform web search on an empty query.",
        )

    params = classify_search_parameters(
        clean_query,
        max_results=max_results,
        include_raw_content=include_raw_content,
    )

    resolved_key = _resolve_tavily_api_key(api_key)
    if client is None:
        if not resolved_key or resolved_key.lower() in PLACEHOLDER_API_KEYS:
            return WebSearchResponse(
                query=clean_query,
                executed_queries=[],
                search_used=False,
                search_type=params.topic,
                time_range=params.time_range,
                search_performed_at=performed_at,
                current_date_str=current_date_str,
                status="unconfigured",
                error=(
                    "TAVILY_API_KEY is missing or still a placeholder in .env. "
                    "Add a valid Tavily API key to enable live internet search."
                ),
            )
        tavily_client = TavilyClient(api_key=resolved_key)
    else:
        tavily_client = client

    executed_queries = [clean_query]
    try:
        raw_resp = _execute_tavily_call(
            tavily_client=tavily_client,
            query=clean_query,
            params=params,
            timeout=timeout,
        )
        items, tavily_answer = _parse_tavily_results(raw_resp or {})
        refined_used = False

        if not items:
            refined_query = _build_refined_query(clean_query, params)
            executed_queries.append(refined_query)
            refined_used = True
            fallback_params = SearchParams(
                topic="general",
                search_depth="advanced",
                max_results=params.max_results,
                include_answer=True,
                include_raw_content=params.include_raw_content,
                time_range=None,
                days=None,
            )
            retry_resp = _execute_tavily_call(
                tavily_client=tavily_client,
                query=refined_query,
                params=fallback_params,
                timeout=timeout,
            )
            items, retry_answer = _parse_tavily_results(retry_resp or {})
            if retry_answer and not tavily_answer:
                tavily_answer = retry_answer

        status = "success" if items else "empty"
        return WebSearchResponse(
            query=clean_query,
            executed_queries=executed_queries,
            search_used=True,
            search_type=params.topic,
            time_range=params.time_range,
            search_performed_at=performed_at,
            current_date_str=current_date_str,
            results=items,
            tavily_answer=tavily_answer,
            status=status,
            error=None if items else "Tavily returned no usable web results for this query.",
            refined_retry_used=refined_used,
        )

    except TimeoutError:
        return WebSearchResponse(
            query=clean_query,
            executed_queries=executed_queries,
            search_used=True,
            search_type=params.topic,
            time_range=params.time_range,
            search_performed_at=performed_at,
            current_date_str=current_date_str,
            status="error",
            error="Live web search timed out while contacting Tavily. Please try again.",
        )
    except Exception as exc:
        safe_err = _sanitize_secret(str(exc), resolved_key)
        low_err = safe_err.lower()
        if "unauthorized" in low_err or "invalid api key" in low_err or "401" in low_err:
            user_err = (
                "Tavily API authentication failed. Verify TAVILY_API_KEY in your .env file."
            )
        elif "timeout" in low_err or "timed out" in low_err:
            user_err = "Live web search timed out. Please try again."
        elif "rate limit" in low_err or "429" in low_err:
            user_err = "Tavily search rate limit reached. Please wait a moment and try again."
        else:
            user_err = f"Live web search failed: {safe_err or 'Unknown error.'}"

        return WebSearchResponse(
            query=clean_query,
            executed_queries=executed_queries,
            search_used=True,
            search_type=params.topic,
            time_range=params.time_range,
            search_performed_at=performed_at,
            current_date_str=current_date_str,
            status="error",
            error=user_err,
        )


def search_web(query: str) -> list[dict[str, Any]]:
    """Backward-compatible helper returning list of web search result dictionaries."""
    response = perform_live_web_search(query)
    return [item.to_dict() for item in response.results]
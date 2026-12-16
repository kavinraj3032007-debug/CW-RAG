"""Per-conversation SQLite persistence and follow-up detection for read URLs."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Sequence
from urllib.parse import urlparse

from url_reader import UrlReadResponse, contains_url

URL_FOLLOWUP_CUES = (
    "this url",
    "that url",
    "the url",
    "this link",
    "that link",
    "the link",
    "this webpage",
    "that webpage",
    "the webpage",
    "this website",
    "that website",
    "the website",
    "this page",
    "that page",
    "the page",
    "this article",
    "that article",
    "the article",
    "this site",
    "that site",
    "the site",
    "above link",
    "previous link",
    "summarize it",
    "explain it",
    "more details",
    "key points",
    "important points",
    "main points",
    "what else does it say",
)


@dataclass(frozen=True)
class StoredUrlRecord:
    """Persisted webpage/PDF extraction associated with a single conversation."""

    id: int
    conversation_id: str
    url: str
    title: str
    headings: list[str]
    content: str
    content_type: str
    extraction_method: str
    fetched_at: str

    def to_url_read_response(self) -> UrlReadResponse:
        """Convert stored record back into a UrlReadResponse for Groq prompting."""
        return UrlReadResponse(
            url=self.url,
            normalized_url=self.url,
            title=self.title,
            headings=list(self.headings),
            content=self.content,
            content_type=self.content_type,
            extraction_method=self.extraction_method,
            fetched_at=self.fetched_at,
            success=True,
            is_from_memory=True,
        )


class ConversationUrlMemory:
    """Stores extracted URL contents isolated per conversation in SQLite."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        import config

        self.db_path = Path(db_path) if db_path is not None else Path(config.CHAT_DB_PATH)
        self._init_table()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_table(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_urls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    url TEXT NOT NULL,
                    title TEXT NOT NULL DEFAULT '',
                    headings_json TEXT NOT NULL DEFAULT '[]',
                    content TEXT NOT NULL DEFAULT '',
                    content_type TEXT NOT NULL DEFAULT 'webpage',
                    extraction_method TEXT NOT NULL DEFAULT 'none',
                    fetched_at TEXT NOT NULL,
                    UNIQUE (conversation_id, url)
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_conversation_urls_conv
                ON conversation_urls (conversation_id, id DESC);
                """
            )

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> StoredUrlRecord:
        try:
            headings = json.loads(row["headings_json"] or "[]")
            if not isinstance(headings, list):
                headings = []
        except json.JSONDecodeError:
            headings = []
        return StoredUrlRecord(
            id=int(row["id"]),
            conversation_id=str(row["conversation_id"]),
            url=str(row["url"]),
            title=str(row["title"] or ""),
            headings=[str(h) for h in headings],
            content=str(row["content"] or ""),
            content_type=str(row["content_type"] or "webpage"),
            extraction_method=str(row["extraction_method"] or "none"),
            fetched_at=str(row["fetched_at"] or ""),
        )

    def save_url_content(
        self,
        conversation_id: str,
        url_response: UrlReadResponse,
    ) -> StoredUrlRecord:
        """Insert or update an extracted URL record for the given conversation."""
        conv_id = (conversation_id or "").strip()
        target_url = (url_response.normalized_url or url_response.url).strip()
        fetched_at = url_response.fetched_at or datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )
        headings_json = json.dumps(url_response.headings or [], ensure_ascii=False)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversation_urls (
                    conversation_id, url, title, headings_json,
                    content, content_type, extraction_method, fetched_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(conversation_id, url) DO UPDATE SET
                    title = excluded.title,
                    headings_json = excluded.headings_json,
                    content = excluded.content,
                    content_type = excluded.content_type,
                    extraction_method = excluded.extraction_method,
                    fetched_at = excluded.fetched_at;
                """,
                (
                    conv_id,
                    target_url,
                    url_response.title,
                    headings_json,
                    url_response.content,
                    url_response.content_type,
                    url_response.extraction_method,
                    fetched_at,
                ),
            )
            row = conn.execute(
                """
                SELECT * FROM conversation_urls
                WHERE conversation_id = ? AND url = ?;
                """,
                (conv_id, target_url),
            ).fetchone()
        return self._row_to_record(row)

    def list_conversation_urls(self, conversation_id: str) -> list[StoredUrlRecord]:
        """Return all stored URLs for a conversation ordered newest first."""
        conv_id = (conversation_id or "").strip()
        if not conv_id:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM conversation_urls
                WHERE conversation_id = ?
                ORDER BY id DESC;
                """,
                (conv_id,),
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def get_latest_url(self, conversation_id: str) -> StoredUrlRecord | None:
        """Return the most recently read URL in the conversation, if any."""
        records = self.list_conversation_urls(conversation_id)
        return records[0] if records else None

    def find_matching_url(
        self,
        conversation_id: str,
        query: str,
    ) -> StoredUrlRecord | None:
        """Find the stored URL in this conversation best matching the follow-up query."""
        records = self.list_conversation_urls(conversation_id)
        if not records:
            return None

        low_query = (query or "").lower()
        for rec in records:
            domain = urlparse(rec.url).netloc.lower().replace("www.", "")
            if domain and domain in low_query:
                return rec
            title_words = [
                w for w in re.findall(r"[a-z0-9]{4,}", rec.title.lower())
            ]
            if any(w in low_query for w in title_words[:5]):
                return rec

        return records[0]

    def clear_conversation_urls(self, conversation_id: str) -> None:
        """Delete all stored URL records belonging to a conversation."""
        conv_id = (conversation_id or "").strip()
        if not conv_id:
            return
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM conversation_urls WHERE conversation_id = ?;",
                (conv_id,),
            )


def is_url_followup_query(
    query: str,
    stored_urls: Sequence[StoredUrlRecord],
) -> bool:
    """Detect whether a message without a new URL is a follow-up on a previously read URL."""
    if not stored_urls:
        return False
    clean = " ".join((query or "").lower().split())
    if not clean or contains_url(clean):
        return False

    if any(cue in clean for cue in URL_FOLLOWUP_CUES):
        return True

    for rec in stored_urls:
        domain = urlparse(rec.url).netloc.lower().replace("www.", "")
        if domain and domain in clean:
            return True

    return False
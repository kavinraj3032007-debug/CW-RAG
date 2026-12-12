"""Persistent SQLite storage for multi-conversation chat history and memory."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from config import CHAT_DB_PATH

DEFAULT_CONVERSATION_TITLE = "New chat"
DEFAULT_USER_ID = "default"


class ConversationStoreError(RuntimeError):
    """Raised when persistent conversation storage operations fail."""


@dataclass(frozen=True)
class ConversationRecord:
    """Full metadata and persisted summary for a single conversation."""

    id: str
    title: str
    model: str
    system_prompt: str
    summary: str
    summarized_message_count: int
    created_at: str
    updated_at: str
    message_count: int = 0
    user_id: str = DEFAULT_USER_ID


@dataclass(frozen=True)
class UserMemoryRecord:
    """Persisted global user memory fact shared across conversations for one user."""

    id: int
    user_id: str
    memory_key: str
    memory_category: str
    extracted_memory: str
    source_conversation_id: str
    source_message_id: int | None
    embedding_vector: list[float]
    updated_at: str


@dataclass(frozen=True)
class ConversationTurnEmbeddingRecord:
    """Persisted turn pair and optional embedding vector for cross-chat search."""

    id: int
    user_id: str
    conversation_id: str
    user_message_id: int | None
    assistant_message_id: int | None
    user_message: str
    assistant_response: str
    combined_text: str
    embedding_vector: list[float]
    created_at: str


@dataclass(frozen=True)
class MessageRecord:
    """A persisted user or assistant message belonging to a conversation."""

    id: int
    conversation_id: str
    role: str
    content: str
    sources: list[dict[str, Any]]
    created_at: str

    def to_chat_dict(self) -> dict[str, str]:
        """Return minimal role/content mapping suitable for chat history."""
        return {"role": self.role, "content": self.content}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _derive_title_from_message(content: str, max_length: int = 48) -> str:
    cleaned = " ".join((content or "").strip().split())
    if not cleaned:
        return DEFAULT_CONVERSATION_TITLE
    if len(cleaned) <= max_length:
        return cleaned
    return cleaned[: max_length - 3].rstrip() + "..."


class ConversationStore:
    """SQLite-backed storage providing isolated, persistent per-chat memory."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        import config

        self.db_path = Path(db_path) if db_path is not None else Path(config.CHAT_DB_PATH)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise ConversationStoreError(
                f"Database error in conversation store: {exc}"
            ) from exc
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL DEFAULT 'default',
                    title TEXT NOT NULL,
                    model TEXT NOT NULL DEFAULT '',
                    system_prompt TEXT NOT NULL DEFAULT '',
                    summary TEXT NOT NULL DEFAULT '',
                    summarized_message_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            cols = {
                str(row["name"])
                for row in conn.execute("PRAGMA table_info(conversations);").fetchall()
            }
            if "user_id" not in cols:
                conn.execute(
                    "ALTER TABLE conversations ADD COLUMN user_id TEXT NOT NULL DEFAULT 'default';"
                )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(id)
                        ON DELETE CASCADE
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_messages_conversation_id
                ON messages (conversation_id, id);
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL DEFAULT 'default',
                    memory_key TEXT NOT NULL,
                    memory_category TEXT NOT NULL,
                    extracted_memory TEXT NOT NULL,
                    source_conversation_id TEXT NOT NULL DEFAULT '',
                    source_message_id INTEGER,
                    embedding_vector TEXT NOT NULL DEFAULT '[]',
                    updated_at TEXT NOT NULL,
                    UNIQUE (user_id, memory_key)
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_user_memories_user_id
                ON user_memories (user_id, updated_at DESC);
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL DEFAULT 'default',
                    conversation_id TEXT NOT NULL,
                    user_message_id INTEGER,
                    assistant_message_id INTEGER,
                    user_message TEXT NOT NULL,
                    assistant_response TEXT NOT NULL,
                    combined_text TEXT NOT NULL,
                    embedding_vector TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(id)
                        ON DELETE CASCADE
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_conv_embeddings_user_conv
                ON conversation_embeddings (user_id, conversation_id, id);
                """
            )

    @staticmethod
    def _parse_embedding(raw: str | None) -> list[float]:
        if not raw:
            return []
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [float(x) for x in parsed]
        except (ValueError, TypeError):
            pass
        return []

    @staticmethod
    def _row_to_conversation(row: sqlite3.Row) -> ConversationRecord:
        keys = row.keys()
        return ConversationRecord(
            id=str(row["id"]),
            title=str(row["title"]),
            model=str(row["model"] or ""),
            system_prompt=str(row["system_prompt"] or ""),
            summary=str(row["summary"] or ""),
            summarized_message_count=int(row["summarized_message_count"] or 0),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            message_count=int(row["message_count"]) if "message_count" in keys else 0,
            user_id=str(row["user_id"]) if "user_id" in keys else DEFAULT_USER_ID,
        )

    @classmethod
    def _row_to_user_memory(cls, row: sqlite3.Row) -> UserMemoryRecord:
        return UserMemoryRecord(
            id=int(row["id"]),
            user_id=str(row["user_id"]),
            memory_key=str(row["memory_key"]),
            memory_category=str(row["memory_category"]),
            extracted_memory=str(row["extracted_memory"]),
            source_conversation_id=str(row["source_conversation_id"] or ""),
            source_message_id=(
                int(row["source_message_id"])
                if row["source_message_id"] is not None
                else None
            ),
            embedding_vector=cls._parse_embedding(row["embedding_vector"]),
            updated_at=str(row["updated_at"]),
        )

    @classmethod
    def _row_to_turn_embedding(cls, row: sqlite3.Row) -> ConversationTurnEmbeddingRecord:
        return ConversationTurnEmbeddingRecord(
            id=int(row["id"]),
            user_id=str(row["user_id"]),
            conversation_id=str(row["conversation_id"]),
            user_message_id=(
                int(row["user_message_id"])
                if row["user_message_id"] is not None
                else None
            ),
            assistant_message_id=(
                int(row["assistant_message_id"])
                if row["assistant_message_id"] is not None
                else None
            ),
            user_message=str(row["user_message"]),
            assistant_response=str(row["assistant_response"]),
            combined_text=str(row["combined_text"]),
            embedding_vector=cls._parse_embedding(row["embedding_vector"]),
            created_at=str(row["created_at"]),
        )

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> MessageRecord:
        raw_sources = row["sources_json"] or "[]"
        try:
            parsed = json.loads(raw_sources)
            sources = parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            sources = []
        return MessageRecord(
            id=int(row["id"]),
            conversation_id=str(row["conversation_id"]),
            role=str(row["role"]),
            content=str(row["content"]),
            sources=sources,
            created_at=str(row["created_at"]),
        )

    def create_conversation(
        self,
        title: str = DEFAULT_CONVERSATION_TITLE,
        model: str = "",
        system_prompt: str = "",
        conversation_id: str | None = None,
        user_id: str = DEFAULT_USER_ID,
    ) -> ConversationRecord:
        """Create and persist a new isolated conversation with a unique ID."""
        conv_id = (conversation_id or uuid.uuid4().hex).strip()
        if not conv_id:
            conv_id = uuid.uuid4().hex
        now = _utc_now_iso()
        clean_title = (title or "").strip() or DEFAULT_CONVERSATION_TITLE
        clean_user = (user_id or "").strip() or DEFAULT_USER_ID

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (
                    id, user_id, title, model, system_prompt,
                    summary, summarized_message_count, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, '', 0, ?, ?);
                """,
                (conv_id, clean_user, clean_title, model, system_prompt, now, now),
            )
            row = conn.execute(
                """
                SELECT c.*, 0 AS message_count
                FROM conversations c
                WHERE c.id = ?;
                """,
                (conv_id,),
            ).fetchone()
        if row is None:  # pragma: no cover - defensive guard
            raise ConversationStoreError("Failed to read back created conversation.")
        return self._row_to_conversation(row)

    def get_conversation(self, conversation_id: str) -> ConversationRecord | None:
        """Retrieve a single conversation record by ID, or None if missing."""
        conv_id = (conversation_id or "").strip()
        if not conv_id:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT c.*, COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                WHERE c.id = ?
                GROUP BY c.id;
                """,
                (conv_id,),
            ).fetchone()
        return self._row_to_conversation(row) if row is not None else None

    def list_conversations(
        self,
        limit: int = 100,
        user_id: str = DEFAULT_USER_ID,
    ) -> list[ConversationRecord]:
        """Return persisted conversations for a user ordered by most recently updated."""
        clean_user = (user_id or "").strip() or DEFAULT_USER_ID
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.*, COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                WHERE c.user_id = ?
                GROUP BY c.id
                ORDER BY c.updated_at DESC, c.rowid DESC
                LIMIT ?;
                """,
                (clean_user, max(1, int(limit))),
            ).fetchall()
        return [self._row_to_conversation(row) for row in rows]

    def ensure_conversation(
        self,
        conversation_id: str | None = None,
        model: str = "",
        system_prompt: str = "",
        user_id: str = DEFAULT_USER_ID,
    ) -> ConversationRecord:
        """Return the requested conversation, latest existing one, or create a new one."""
        clean_user = (user_id or "").strip() or DEFAULT_USER_ID
        if conversation_id:
            existing = self.get_conversation(conversation_id)
            if existing is not None and existing.user_id == clean_user:
                return existing

        recent = self.list_conversations(limit=1, user_id=clean_user)
        if recent:
            return recent[0]

        return self.create_conversation(
            model=model,
            system_prompt=system_prompt,
            user_id=clean_user,
        )

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        sources: list[dict[str, Any]] | None = None,
    ) -> MessageRecord:
        """Append a message to a specific conversation and update metadata/title."""
        conv_id = (conversation_id or "").strip()
        clean_role = (role or "").strip().lower()
        if clean_role not in {"user", "assistant"}:
            raise ConversationStoreError(
                f"Unsupported message role '{role}'. Expected 'user' or 'assistant'."
            )

        now = _utc_now_iso()
        sources_json = json.dumps(sources or [], ensure_ascii=False)

        with self._connect() as conn:
            conv_row = conn.execute(
                "SELECT id, title FROM conversations WHERE id = ?;",
                (conv_id,),
            ).fetchone()
            if conv_row is None:
                raise ConversationStoreError(
                    f"Cannot save message: conversation '{conv_id}' does not exist."
                )

            cursor = conn.execute(
                """
                INSERT INTO messages (conversation_id, role, content, sources_json, created_at)
                VALUES (?, ?, ?, ?, ?);
                """,
                (conv_id, clean_role, str(content), sources_json, now),
            )
            msg_id = int(cursor.lastrowid)

            new_title = str(conv_row["title"])
            if (
                clean_role == "user"
                and new_title == DEFAULT_CONVERSATION_TITLE
            ):
                new_title = _derive_title_from_message(content)

            conn.execute(
                """
                UPDATE conversations
                SET title = ?, updated_at = ?
                WHERE id = ?;
                """,
                (new_title, now, conv_id),
            )

            row = conn.execute(
                "SELECT * FROM messages WHERE id = ?;",
                (msg_id,),
            ).fetchone()
        if row is None:  # pragma: no cover - defensive guard
            raise ConversationStoreError("Failed to read back inserted message.")
        return self._row_to_message(row)

    def get_messages(self, conversation_id: str) -> list[MessageRecord]:
        """Return all messages for a single conversation in chronological order."""
        conv_id = (conversation_id or "").strip()
        if not conv_id:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM messages
                WHERE conversation_id = ?
                ORDER BY id ASC;
                """,
                (conv_id,),
            ).fetchall()
        return [self._row_to_message(row) for row in rows]

    def update_conversation_title(self, conversation_id: str, title: str) -> None:
        """Rename a conversation safely."""
        clean_title = (title or "").strip() or DEFAULT_CONVERSATION_TITLE
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE conversations
                SET title = ?, updated_at = ?
                WHERE id = ?;
                """,
                (clean_title, _utc_now_iso(), conversation_id),
            )

    def update_conversation_settings(
        self,
        conversation_id: str,
        model: str | None = None,
        system_prompt: str | None = None,
    ) -> None:
        """Persist active model or system prompt associated with a conversation."""
        updates: list[str] = []
        params: list[Any] = []
        if model is not None:
            updates.append("model = ?")
            params.append(model)
        if system_prompt is not None:
            updates.append("system_prompt = ?")
            params.append(system_prompt)
        if not updates:
            return
        params.append(conversation_id)
        with self._connect() as conn:
            conn.execute(
                f"UPDATE conversations SET {', '.join(updates)} WHERE id = ?;",
                params,
            )

    def update_conversation_summary(
        self,
        conversation_id: str,
        summary: str,
        summarized_message_count: int,
    ) -> None:
        """Persist running memory summary for long conversations."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE conversations
                SET summary = ?, summarized_message_count = ?
                WHERE id = ?;
                """,
                (summary.strip(), max(0, int(summarized_message_count)), conversation_id),
            )

    def clear_conversation_messages(self, conversation_id: str) -> None:
        """Clear messages, embeddings, and summary inside one conversation."""
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM messages WHERE conversation_id = ?;",
                (conversation_id,),
            )
            conn.execute(
                "DELETE FROM conversation_embeddings WHERE conversation_id = ?;",
                (conversation_id,),
            )
            conn.execute(
                """
                UPDATE conversations
                SET summary = '', summarized_message_count = 0,
                    title = ?, updated_at = ?
                WHERE id = ?;
                """,
                (DEFAULT_CONVERSATION_TITLE, _utc_now_iso(), conversation_id),
            )

    def delete_conversation(self, conversation_id: str) -> None:
        """Delete a conversation and all of its messages and turn embeddings."""
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM conversations WHERE id = ?;",
                (conversation_id,),
            )

    def upsert_user_memory(
        self,
        memory_key: str,
        memory_category: str,
        extracted_memory: str,
        source_conversation_id: str = "",
        source_message_id: int | None = None,
        embedding_vector: Sequence[float] | None = None,
        user_id: str = DEFAULT_USER_ID,
    ) -> UserMemoryRecord:
        """Insert or update a deduplicated global user memory record."""
        clean_user = (user_id or "").strip() or DEFAULT_USER_ID
        clean_key = (memory_key or "").strip().lower()
        clean_cat = (memory_category or "").strip().lower() or "general"
        clean_text = " ".join((extracted_memory or "").strip().split())
        if not clean_key or not clean_text:
            raise ConversationStoreError("Memory key and extracted_memory must not be empty.")

        now = _utc_now_iso()
        vec_json = json.dumps([float(x) for x in (embedding_vector or [])])

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_memories (
                    user_id, memory_key, memory_category, extracted_memory,
                    source_conversation_id, source_message_id, embedding_vector, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, memory_key) DO UPDATE SET
                    memory_category = excluded.memory_category,
                    extracted_memory = excluded.extracted_memory,
                    source_conversation_id = excluded.source_conversation_id,
                    source_message_id = excluded.source_message_id,
                    embedding_vector = CASE
                        WHEN excluded.embedding_vector != '[]' THEN excluded.embedding_vector
                        ELSE user_memories.embedding_vector
                    END,
                    updated_at = excluded.updated_at;
                """,
                (
                    clean_user,
                    clean_key,
                    clean_cat,
                    clean_text,
                    source_conversation_id,
                    source_message_id,
                    vec_json,
                    now,
                ),
            )
            row = conn.execute(
                """
                SELECT * FROM user_memories
                WHERE user_id = ? AND memory_key = ?;
                """,
                (clean_user, clean_key),
            ).fetchone()
        if row is None:  # pragma: no cover - defensive guard
            raise ConversationStoreError("Failed to read back upserted user memory.")
        return self._row_to_user_memory(row)

    def get_user_memory_by_key(
        self,
        memory_key: str,
        user_id: str = DEFAULT_USER_ID,
    ) -> UserMemoryRecord | None:
        """Fetch a specific global memory record by key for one user."""
        clean_user = (user_id or "").strip() or DEFAULT_USER_ID
        clean_key = (memory_key or "").strip().lower()
        if not clean_key:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM user_memories
                WHERE user_id = ? AND memory_key = ?;
                """,
                (clean_user, clean_key),
            ).fetchone()
        return self._row_to_user_memory(row) if row is not None else None

    def list_user_memories(
        self,
        user_id: str = DEFAULT_USER_ID,
    ) -> list[UserMemoryRecord]:
        """Return all global user memory facts for a user ordered newest first."""
        clean_user = (user_id or "").strip() or DEFAULT_USER_ID
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM user_memories
                WHERE user_id = ?
                ORDER BY updated_at DESC, id DESC;
                """,
                (clean_user,),
            ).fetchall()
        return [self._row_to_user_memory(row) for row in rows]

    def update_user_memory_embedding(
        self,
        memory_id: int,
        embedding_vector: Sequence[float],
    ) -> None:
        """Persist computed embedding vector for an existing memory record."""
        vec_json = json.dumps([float(x) for x in embedding_vector])
        with self._connect() as conn:
            conn.execute(
                "UPDATE user_memories SET embedding_vector = ? WHERE id = ?;",
                (vec_json, int(memory_id)),
            )

    def delete_user_memory(self, memory_id: int) -> None:
        """Delete a single global user memory record by ID."""
        with self._connect() as conn:
            conn.execute("DELETE FROM user_memories WHERE id = ?;", (int(memory_id),))

    def clear_user_memories(self, user_id: str = DEFAULT_USER_ID) -> None:
        """Delete all global user memory records for a single user."""
        clean_user = (user_id or "").strip() or DEFAULT_USER_ID
        with self._connect() as conn:
            conn.execute("DELETE FROM user_memories WHERE user_id = ?;", (clean_user,))

    def add_conversation_turn_embedding(
        self,
        conversation_id: str,
        user_message: str,
        assistant_response: str,
        user_message_id: int | None = None,
        assistant_message_id: int | None = None,
        embedding_vector: Sequence[float] | None = None,
        user_id: str = DEFAULT_USER_ID,
    ) -> ConversationTurnEmbeddingRecord:
        """Persist a conversation turn pair and its embedding for cross-chat search."""
        clean_user = (user_id or "").strip() or DEFAULT_USER_ID
        clean_conv = (conversation_id or "").strip()
        u_msg = (user_message or "").strip()
        a_msg = (assistant_response or "").strip()
        combined = f"User: {u_msg}\nAssistant: {a_msg}".strip()
        vec_json = json.dumps([float(x) for x in (embedding_vector or [])])
        now = _utc_now_iso()

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO conversation_embeddings (
                    user_id, conversation_id, user_message_id, assistant_message_id,
                    user_message, assistant_response, combined_text, embedding_vector, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    clean_user,
                    clean_conv,
                    user_message_id,
                    assistant_message_id,
                    u_msg,
                    a_msg,
                    combined,
                    vec_json,
                    now,
                ),
            )
            row_id = int(cursor.lastrowid)
            row = conn.execute(
                "SELECT * FROM conversation_embeddings WHERE id = ?;",
                (row_id,),
            ).fetchone()
        if row is None:  # pragma: no cover - defensive guard
            raise ConversationStoreError("Failed to read back turn embedding.")
        return self._row_to_turn_embedding(row)

    def list_conversation_turn_embeddings(
        self,
        user_id: str = DEFAULT_USER_ID,
        exclude_conversation_id: str | None = None,
    ) -> list[ConversationTurnEmbeddingRecord]:
        """List historical turn records across conversations for a user."""
        clean_user = (user_id or "").strip() or DEFAULT_USER_ID
        with self._connect() as conn:
            if exclude_conversation_id:
                rows = conn.execute(
                    """
                    SELECT * FROM conversation_embeddings
                    WHERE user_id = ? AND conversation_id != ?
                    ORDER BY created_at DESC, id DESC;
                    """,
                    (clean_user, exclude_conversation_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM conversation_embeddings
                    WHERE user_id = ?
                    ORDER BY created_at DESC, id DESC;
                    """,
                    (clean_user,),
                ).fetchall()
        return [self._row_to_turn_embedding(row) for row in rows]

    def update_turn_embedding(
        self,
        turn_id: int,
        embedding_vector: Sequence[float],
    ) -> None:
        """Persist computed embedding vector for an indexed conversation turn."""
        vec_json = json.dumps([float(x) for x in embedding_vector])
        with self._connect() as conn:
            conn.execute(
                "UPDATE conversation_embeddings SET embedding_vector = ? WHERE id = ?;",
                (vec_json, int(turn_id)),
            )

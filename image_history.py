"""Per-conversation disk and SQLite persistence for AI-generated images."""

from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from image_generator import ImageGenerationResult


@dataclass(frozen=True)
class GeneratedImageRecord:
    """Metadata for a generated image bound to a specific conversation."""

    id: str
    conversation_id: str
    prompt: str
    enhanced_prompt: str
    style: str
    model: str
    file_path: str
    created_at: str

    def to_source_metadata(self) -> dict[str, Any]:
        """Serialize into assistant message sources metadata for inline UI rendering."""
        return {
            "kind": "generated_image",
            "image_id": self.id,
            "prompt": self.prompt,
            "enhanced_prompt": self.enhanced_prompt,
            "style": self.style,
            "model": self.model,
            "file_path": self.file_path,
            "created_at": self.created_at,
        }


class ConversationImageHistory:
    """Manages per-conversation image files and SQLite records."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        images_dir: str | Path | None = None,
    ) -> None:
        import config

        self.db_path = Path(db_path) if db_path is not None else Path(config.CHAT_DB_PATH)
        self.images_dir = (
            Path(images_dir)
            if images_dir is not None
            else Path(config.GENERATED_IMAGES_DIR)
        )
        self.images_dir.mkdir(parents=True, exist_ok=True)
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
                CREATE TABLE IF NOT EXISTS generated_images (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    enhanced_prompt TEXT NOT NULL DEFAULT '',
                    style TEXT NOT NULL DEFAULT 'realistic',
                    model TEXT NOT NULL DEFAULT '',
                    file_path TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_generated_images_conv
                ON generated_images (conversation_id, created_at DESC);
                """
            )

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> GeneratedImageRecord:
        return GeneratedImageRecord(
            id=str(row["id"]),
            conversation_id=str(row["conversation_id"]),
            prompt=str(row["prompt"]),
            enhanced_prompt=str(row["enhanced_prompt"] or ""),
            style=str(row["style"] or "realistic"),
            model=str(row["model"] or ""),
            file_path=str(row["file_path"]),
            created_at=str(row["created_at"] or ""),
        )

    def save_generated_image(
        self,
        conversation_id: str,
        result: ImageGenerationResult,
    ) -> GeneratedImageRecord:
        """Persist generated PNG bytes to disk and record metadata under conversation_id."""
        if not result.success or not result.image_bytes:
            raise ValueError("Cannot save a failed or empty ImageGenerationResult.")

        conv_id = (conversation_id or "default").strip()
        image_id = uuid.uuid4().hex[:16]
        conv_folder = self.images_dir / conv_id
        conv_folder.mkdir(parents=True, exist_ok=True)

        file_path = conv_folder / f"{image_id}.png"
        file_path.write_bytes(result.image_bytes)

        created_at = result.created_at or datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO generated_images (
                    id, conversation_id, prompt, enhanced_prompt,
                    style, model, file_path, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    image_id,
                    conv_id,
                    result.prompt,
                    result.enhanced_prompt,
                    result.style,
                    result.model,
                    str(file_path),
                    created_at,
                ),
            )
            row = conn.execute(
                "SELECT * FROM generated_images WHERE id = ?;",
                (image_id,),
            ).fetchone()
        return self._row_to_record(row)

    def list_conversation_images(
        self,
        conversation_id: str,
    ) -> list[GeneratedImageRecord]:
        """Return all generated images belonging to a single conversation."""
        conv_id = (conversation_id or "").strip()
        if not conv_id:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM generated_images
                WHERE conversation_id = ?
                ORDER BY rowid DESC;
                """,
                (conv_id,),
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def load_image_bytes(self, file_path: str) -> bytes | None:
        """Read PNG bytes from disk safely, returning None if missing."""
        if not file_path:
            return None
        path = Path(file_path)
        if not path.is_file():
            return None
        try:
            return path.read_bytes()
        except OSError:
            return None

    def clear_conversation_images(self, conversation_id: str) -> None:
        """Remove stored image records and files for a deleted or cleared conversation."""
        records = self.list_conversation_images(conversation_id)
        for rec in records:
            try:
                Path(rec.file_path).unlink(missing_ok=True)
            except OSError:
                pass
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM generated_images WHERE conversation_id = ?;",
                (conversation_id,),
            )
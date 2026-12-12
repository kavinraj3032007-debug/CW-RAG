"""Document extraction and validation for PDF, TXT, and DOCX uploads."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from docx import Document as DocxDocument
from pypdf import PdfReader
from pypdf.errors import PdfReadError

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


class DocumentLoadError(ValueError):
    """Raised when an uploaded document is unsupported, unreadable, or empty."""


@dataclass(frozen=True)
class DocumentSegment:
    """Extracted text segment with source provenance metadata."""

    text: str
    metadata: dict[str, Any]


def _normalize_whitespace(text: str) -> str:
    lines = [line.strip() for line in text.replace("\r\n", "\n").split("\n")]
    cleaned = "\n".join(line for line in lines if line)
    return cleaned.strip()


def _read_bytes_and_name(
    file_source: str | Path | BinaryIO | bytes,
    filename: str | None = None,
) -> tuple[bytes, str]:
    if isinstance(file_source, (str, Path)):
        path = Path(file_source)
        if not path.is_file():
            raise DocumentLoadError(f"File not found: {path.name}")
        return path.read_bytes(), filename or path.name

    if isinstance(file_source, bytes):
        if not filename:
            raise DocumentLoadError("Filename is required when passing raw bytes.")
        return file_source, filename

    inferred_name = filename or getattr(file_source, "name", None) or "uploaded_document"
    if hasattr(file_source, "seek"):
        file_source.seek(0)
    raw = file_source.read()
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    return raw, Path(str(inferred_name)).name


def load_txt_bytes(raw_bytes: bytes, filename: str) -> list[DocumentSegment]:
    """Decode TXT bytes using UTF-8 with safe fallback encodings."""
    decoded: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        raise DocumentLoadError(f"Could not decode text file '{filename}'.")

    cleaned = _normalize_whitespace(decoded)
    if not cleaned:
        raise DocumentLoadError(f"Text file '{filename}' contains no readable text.")

    return [
        DocumentSegment(
            text=cleaned,
            metadata={"source": filename, "page": 1, "file_type": "txt"},
        )
    ]


def load_pdf_bytes(raw_bytes: bytes, filename: str) -> list[DocumentSegment]:
    """Extract text page-by-page from PDF bytes using pypdf."""
    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
    except PdfReadError as exc:
        raise DocumentLoadError(
            f"PDF file '{filename}' appears malformed or corrupted."
        ) from exc
    except Exception as exc:
        raise DocumentLoadError(
            f"Failed to open PDF file '{filename}': {exc}"
        ) from exc

    if getattr(reader, "is_encrypted", False):
        try:
            decrypt_status = reader.decrypt("")
            if decrypt_status == 0:
                raise DocumentLoadError(
                    f"PDF file '{filename}' is password-protected and cannot be read."
                )
        except DocumentLoadError:
            raise
        except Exception as exc:
            raise DocumentLoadError(
                f"PDF file '{filename}' is password-protected and cannot be read."
            ) from exc

    segments: list[DocumentSegment] = []
    try:
        for page_num, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            cleaned = _normalize_whitespace(raw_text)
            if cleaned:
                segments.append(
                    DocumentSegment(
                        text=cleaned,
                        metadata={
                            "source": filename,
                            "page": page_num,
                            "file_type": "pdf",
                        },
                    )
                )
    except DocumentLoadError:
        raise
    except Exception as exc:
        raise DocumentLoadError(
            f"Failed to extract text from PDF '{filename}': {exc}"
        ) from exc

    if not segments:
        raise DocumentLoadError(
            f"PDF file '{filename}' contains no extractable text (it may be scanned or empty)."
        )
    return segments


def load_docx_bytes(raw_bytes: bytes, filename: str) -> list[DocumentSegment]:
    """Extract paragraph and table text from DOCX bytes using python-docx."""
    try:
        doc = DocxDocument(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise DocumentLoadError(
            f"DOCX file '{filename}' appears malformed or unreadable."
        ) from exc

    parts: list[str] = []
    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if text:
            parts.append(text)

    for table in doc.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                parts.append(" | ".join(row_cells))

    cleaned = _normalize_whitespace("\n".join(parts))
    if not cleaned:
        raise DocumentLoadError(f"DOCX file '{filename}' contains no readable text.")

    return [
        DocumentSegment(
            text=cleaned,
            metadata={"source": filename, "page": 1, "file_type": "docx"},
        )
    ]


def load_document(
    file_source: str | Path | BinaryIO | bytes,
    filename: str | None = None,
) -> list[DocumentSegment]:
    """Validate and extract readable text segments from PDF, TXT, or DOCX files."""
    raw_bytes, resolved_name = _read_bytes_and_name(file_source, filename=filename)
    ext = Path(resolved_name).suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DocumentLoadError(
            f"Unsupported file type '{ext or 'unknown'}' for '{resolved_name}'. "
            f"Supported formats: {supported}."
        )

    if not raw_bytes:
        raise DocumentLoadError(f"Uploaded file '{resolved_name}' is empty.")

    if ext == ".txt":
        return load_txt_bytes(raw_bytes, resolved_name)
    if ext == ".pdf":
        return load_pdf_bytes(raw_bytes, resolved_name)
    return load_docx_bytes(raw_bytes, resolved_name)

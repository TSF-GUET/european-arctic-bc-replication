"""Document ingestion: parsing, structure-aware chunking and vector upsert.

Markdown/text files are split along headings so that the clause/section path is
preserved; long sections are further split with overlap while preferring
sentence boundaries. PDFs are extracted with pdfplumber and run through the same
chunking logic. Point ids are stable hashes of (doc_id, chunk_index), so
re-ingesting a document overwrites its points rather than creating orphans.
"""

from __future__ import annotations

import hashlib
import re
from datetime import date
from pathlib import Path

import pdfplumber

from .config import RAGConfig
from .embedder import Embedder
from .models import ChunkRecord, DocType, DocumentMeta, Region
from .store import VectorStore

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_FRONT_MATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.S)


def _stable_point_id(doc_id: str, chunk_index: int) -> int:
    digest = hashlib.sha256(f"{doc_id}::{chunk_index}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _parse_front_matter(raw: str) -> dict:
    meta: dict[str, str] = {}
    for line in raw.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    return date.fromisoformat(value.strip())


def _build_document_meta(data: dict) -> DocumentMeta:
    effective_date = _parse_date(data.get("effective_date"))
    if "effective_year" in data:
        effective_year = int(data["effective_year"])
    elif effective_date is not None:
        effective_year = effective_date.year
    else:
        raise ValueError("effective_year or effective_date must be provided")

    adoption_date = _parse_date(data.get("adoption_date"))
    if "known_year" in data:
        known_year = int(data["known_year"])
    elif adoption_date is not None:
        known_year = adoption_date.year
    else:
        # Fall back to the effective year only when no adoption info exists.
        known_year = effective_year

    return DocumentMeta(
        doc_id=data["doc_id"],
        doc_title=data["doc_title"],
        source=data["source"],
        doc_type=DocType(data["doc_type"]),
        region=Region(data["region"]),
        effective_date=effective_date,
        effective_year=effective_year,
        known_year=known_year,
        adoption_date=adoption_date,
    )


def parse_markdown(path: Path) -> tuple[DocumentMeta, list[tuple[str, str]]]:
    """Parse a markdown file into metadata and (section_path, text) pairs."""
    content = path.read_text(encoding="utf-8")
    match = _FRONT_MATTER_RE.match(content)
    if not match:
        raise ValueError(f"{path.name} is missing a front-matter metadata block")
    meta = _build_document_meta(_parse_front_matter(match.group(1)))
    body = match.group(2)

    sections: list[tuple[str, str]] = []
    stack: list[str] = []
    buffer: list[str] = []

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            section_path = " / ".join(stack) if stack else meta.doc_title
            sections.append((section_path, text))
        buffer.clear()

    for line in body.splitlines():
        heading = _HEADING_RE.match(line)
        if heading:
            flush()
            level = len(heading.group(1))
            title = heading.group(2).strip()
            del stack[level - 1 :]
            stack.insert(level - 1, title)
        else:
            buffer.append(line)
    flush()
    return meta, sections


def _split_long(text: str, size: int, overlap: int) -> list[str]:
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            window = text[start:end]
            cut = max(
                window.rfind(". "),
                window.rfind("\n"),
                window.rfind("。"),
            )
            if cut > size * 0.5:
                end = start + cut + 1
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return [piece for piece in pieces if piece]


def chunk_sections(
    meta: DocumentMeta,
    sections: list[tuple[str, str]],
    config: RAGConfig,
) -> list[ChunkRecord]:
    """Turn sections into ChunkRecords with stable ids and context prefixes."""
    chunks: list[ChunkRecord] = []
    chunk_index = 0
    for section_path, section_text in sections:
        for piece in _split_long(
            section_text, config.chunk_size, config.chunk_overlap
        ):
            prefixed = f"{meta.doc_title} > {section_path}\n{piece}"
            chunks.append(
                ChunkRecord(
                    point_id=_stable_point_id(meta.doc_id, chunk_index),
                    doc_id=meta.doc_id,
                    section_path=section_path,
                    chunk_index=chunk_index,
                    text=prefixed,
                    doc_title=meta.doc_title,
                    source=meta.source,
                    doc_type=meta.doc_type,
                    region=meta.region,
                    effective_date=meta.effective_date,
                    effective_year=meta.effective_year,
                    known_year=meta.known_year,
                    adoption_date=meta.adoption_date,
                )
            )
            chunk_index += 1
    return chunks


def parse_pdf(path: Path, meta: DocumentMeta) -> list[tuple[str, str]]:
    """Extract PDF text page by page; section path is the page reference."""
    sections: list[tuple[str, str]] = []
    with pdfplumber.open(path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                sections.append((f"page {page_number}", text))
    return sections


def ingest_file(
    path: Path,
    meta: DocumentMeta | None,
    embedder: Embedder,
    store: VectorStore,
    config: RAGConfig,
) -> int:
    """Ingest one file and return the number of chunks written."""
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        document_meta, sections = parse_markdown(path)
    elif suffix == ".pdf":
        if meta is None:
            raise ValueError(
                f"PDF {path.name} requires a DocumentMeta (PDFs carry no "
                "front-matter); supply one or use a markdown sidecar."
            )
        document_meta = meta
        sections = parse_pdf(path, meta)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    chunks = chunk_sections(document_meta, sections, config)
    if not chunks:
        return 0
    vectors = embedder.embed([chunk.text for chunk in chunks])
    store.add(chunks, vectors)
    return len(chunks)


def ingest_directory(
    directory: Path,
    embedder: Embedder,
    store: VectorStore,
    config: RAGConfig,
) -> int:
    """Ingest every supported file in a directory; returns total chunks."""
    total = 0
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".md", ".txt", ".pdf"}:
            written = ingest_file(path, None, embedder, store, config)
            total += written
    return total

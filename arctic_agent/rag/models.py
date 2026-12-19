"""Pydantic models for policy documents, chunks and retrieval results."""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class DocType(str, Enum):
    REGULATION = "regulation"
    AMENDMENT = "amendment"
    GUIDELINE = "guideline"
    STUDY = "study"
    EXEMPTION = "exemption"


class Region(str, Enum):
    GLOBAL = "global"
    ARCTIC = "arctic"
    NWP = "nwp"
    NSR = "nsr"
    BEIBU = "beibu"


class DocumentMeta(BaseModel):
    """Metadata shared by every chunk of a source document."""

    doc_id: str = Field(..., description="Stable source-document identifier")
    doc_title: str = Field(..., description="Source document title")
    source: str = Field(..., description="File name or authoritative URL")
    doc_type: DocType
    region: Region
    effective_date: Optional[date] = Field(
        None, description="Entry-into-force date; None if only a year is known"
    )
    effective_year: int = Field(..., description="Entry-into-force year")
    known_year: int = Field(
        ...,
        description="Year the policy became publicly knowable (adoption/"
        "publication); the information-cutoff filter uses this, not "
        "effective_year",
    )
    adoption_date: Optional[date] = Field(
        None, description="Adoption date, useful for anticipation analysis"
    )


class ChunkRecord(BaseModel):
    """A single retrievable chunk and its metadata."""

    point_id: int = Field(..., description="Unique integer Qdrant point id")
    doc_id: str
    section_path: str = Field(..., description="Hierarchical section/clause path")
    chunk_index: int
    text: str = Field(..., description="Chunk text, prefixed with its section context")
    doc_title: str
    source: str
    doc_type: DocType
    region: Region
    effective_date: Optional[date]
    effective_year: int
    known_year: int
    adoption_date: Optional[date]

    def to_payload(self) -> dict:
        """Qdrant payload; dates are serialised as ISO strings."""
        return {
            "doc_id": self.doc_id,
            "section_path": self.section_path,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "doc_title": self.doc_title,
            "source": self.source,
            "doc_type": self.doc_type.value,
            "region": self.region.value,
            "effective_date": self.effective_date.isoformat()
            if self.effective_date
            else None,
            "effective_year": self.effective_year,
            "known_year": self.known_year,
            "adoption_date": self.adoption_date.isoformat()
            if self.adoption_date
            else None,
        }


class RetrievedChunk(BaseModel):
    point_id: int
    doc_id: str
    text: str
    score: float
    doc_title: str
    source: str
    section_path: str
    doc_type: DocType
    region: Region
    effective_year: int
    effective_date: Optional[date]


class RetrievalResult(BaseModel):
    query: str
    as_of_year: int
    regions: Optional[list[Region]]
    doc_types: Optional[list[DocType]]
    limit: int
    hits: list[RetrievedChunk]

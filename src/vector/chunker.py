"""Evidence document chunker with graph-linked metadata.

Adapted from ``DrugDiseasePrevImpl/src/vector/chunker.py``. The payload
schema follows hybrid-graphrag-architecture.md §5.3: instead of raw names,
each chunk is tagged with the same canonical entity IDs the graph uses
(``DRUG:...``, ``TARGET:...``, ``DISEASE:...``), reusing
``GraphBuilder``'s id helpers directly so both stores agree on one ID
scheme (architecture §6, "linking the stores").
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field

from src.graph.builder import GraphBuilder
from src.schemas.evidence import EvidenceDocument
from src.vector.entity_tagger import EntityTagger

logger = logging.getLogger(__name__)


@dataclass
class EvidenceChunk:
    """A chunk of evidence text with a Qdrant-filterable payload."""

    chunk_id: str
    text: str
    payload: dict = field(default_factory=dict)


def _deterministic_id(doc_id: str, chunk_index: int) -> str:
    raw = f"{doc_id}:{chunk_index}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split *text* on whitespace into chunks of roughly *chunk_size* words.

    Word count is a reasonable proxy for MedCPT token count (~1.3 tokens per
    whitespace word on PubMed abstracts) -- see architecture §5.2.
    """
    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += chunk_size - overlap
    return chunks


def chunk_evidence(
    documents: list[EvidenceDocument],
    chunk_size: int = 400,
    chunk_overlap: int = 50,
    tagger: EntityTagger | None = None,
) -> list[EvidenceChunk]:
    """Split vector-eligible evidence documents into indexable chunks.

    Each document must already have ``doc_id`` assigned (see
    ``schemas.evidence.assign_doc_id``) -- it anchors both the chunk id and
    the ``doc_id`` payload field that links a chunk back to its source
    record.
    """
    chunks: list[EvidenceChunk] = []

    for doc in documents:
        text = doc.text.strip()
        if not text:
            continue
        if not doc.doc_id:
            logger.warning("Evidence doc missing doc_id; skipping (source=%s)", doc.source.value)
            continue

        parts = _split_text(text, chunk_size, chunk_overlap)
        drug_id = f"DRUG:{doc.drug_chembl_id}" if doc.drug_chembl_id else f"DRUG:{doc.drug_name}"
        target_id = GraphBuilder._target_id(doc)
        disease_id = GraphBuilder._disease_id(doc)

        target_ids = {target_id} if target_id else set()
        disease_ids = {disease_id} if disease_id else set()
        edge_ids: set[str] = set()
        tag_methods: dict[str, str] = {}
        if tagger is not None:
            tags = tagger.tag(doc)
            target_ids |= tags.target_ids
            disease_ids |= tags.disease_ids
            edge_ids = tags.edge_ids
            tag_methods = tags.methods

        for chunk_idx, part in enumerate(parts):
            chunk_id = _deterministic_id(doc.doc_id, chunk_idx)

            payload: dict = {
                "chunk_id": chunk_id,
                "doc_id": doc.doc_id,
                "source": doc.source.value,
                "evidence_type": doc.evidence_type.value,
                "pmid": doc.citation.pmid or "",
                "year": doc.citation.year or 0,
                "drug_ids": [drug_id],
                "target_ids": sorted(target_ids),
                "disease_ids": sorted(disease_ids),
                "edge_ids": sorted(edge_ids),
                "tag_methods": tag_methods,
                "chunk_index": chunk_idx,
                "total_chunks": len(parts),
                "text": part,
            }

            chunks.append(EvidenceChunk(chunk_id=chunk_id, text=part, payload=payload))

    logger.info(
        "Chunked %d documents into %d chunks (size=%d, overlap=%d)",
        len(documents),
        len(chunks),
        chunk_size,
        chunk_overlap,
    )
    return chunks

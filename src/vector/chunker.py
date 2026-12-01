"""Evidence document chunker with graph-linked metadata.

Adapted from ``DrugDiseasePrevImpl/src/vector/chunker.py``. The payload keeps
the old flat association fields (drug_name, target_symbol, disease_name, ...)
and, per hybrid-graphrag-architecture.md §5.3, also tags each chunk with the same canonical entity IDs the graph uses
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
        pathway_id = doc.metadata.get("pathway_id")
        pathway_ids = [f"PATHWAY:{pathway_id}"] if pathway_id else []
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
                # Flat association fields, as in DrugDiseasePrevImpl
                "drug_name": doc.drug_name,
                "drug_chembl_id": doc.drug_chembl_id or "",
                "target_symbol": doc.target_symbol or "",
                "target_ensembl_id": doc.target_ensembl_id or "",
                "disease_name": doc.disease_name or "",
                "disease_id": doc.disease_id or "",
                "score": doc.score if doc.score is not None else 0.0,
                "pmid": doc.citation.pmid or "",
                "doi": doc.citation.doi or "",
                "year": doc.citation.year or 0,
                "drug_ids": [drug_id],
                "target_ids": sorted(target_ids),
                "disease_ids": sorted(disease_ids),
                "pathway_ids": pathway_ids,
                "edge_ids": sorted(edge_ids),
                "extracted_edge_ids": [],  # filled by apply_extracted_tags when literature extraction runs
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


def apply_extracted_tags(
    chunks: list[EvidenceChunk],
    chunk_edge_ids: dict[str, set[str]],
    edges: list,
) -> int:
    """Add literature-extraction tags to chunk payloads (sbd/feature-literature-graph-extraction F10).

    ``chunk_edge_ids`` maps chunk id -> extracted edge ids; ``edges`` are the accepted ``GraphEdge``s,
    used to find each edge's disease and target endpoints. Endpoint ids are added to ``disease_ids`` /
    ``target_ids`` with tag method ``extract`` unless a stronger method already tagged them.
    Returns the number of chunks that gained at least one extracted edge.
    """
    from src.vector.entity_tagger import _METHOD_RANK, edge_id_of

    ends: dict[str, tuple[str, str]] = {edge_id_of(e): (e.source_id, e.target_id) for e in edges}
    touched = 0
    for chunk in chunks:
        edge_ids = chunk_edge_ids.get(chunk.chunk_id)
        if not edge_ids:
            continue
        touched += 1
        payload = chunk.payload
        payload["extracted_edge_ids"] = sorted(edge_ids)
        diseases = set(payload.get("disease_ids", []))
        targets = set(payload.get("target_ids", []))
        methods = dict(payload.get("tag_methods", {}))
        for eid in edge_ids:
            for node_id in ends.get(eid, ()):
                if node_id.startswith("DISEASE:"):
                    diseases.add(node_id)
                elif node_id.startswith("TARGET:"):
                    targets.add(node_id)
                else:
                    continue
                current = methods.get(node_id)
                if current is None or _METHOD_RANK["extract"] < _METHOD_RANK[current]:
                    methods[node_id] = "extract"
        payload["disease_ids"] = sorted(diseases)
        payload["target_ids"] = sorted(targets)
        payload["tag_methods"] = methods
    return touched

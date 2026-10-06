"""Route EvidenceDocuments to the vector store (architecture §3.3, §5.1).

Structured facts (ChEMBL, DGIdb, Reactome, OpenTargets mechanism-of-action,
DisGeNET) go to the graph only -- the graph already holds them in a form
that can be queried exactly, so embedding them would just crowd out real
literature in the top-k results (architecture §1.2). Only prose is
vector-eligible: PubMed abstracts and PharmGKB clinical-annotation
summaries.
"""

from __future__ import annotations

from src.schemas.evidence import EvidenceDocument, EvidenceSource

_VECTOR_ELIGIBLE_SOURCES = frozenset({EvidenceSource.PUBMED, EvidenceSource.PHARMGKB})


def vector_eligible_docs(documents: list[EvidenceDocument]) -> list[EvidenceDocument]:
    """Return the subset of *documents* whose text is worth embedding."""
    return [doc for doc in documents if doc.source in _VECTOR_ELIGIBLE_SOURCES]

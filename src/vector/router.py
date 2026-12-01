"""Route EvidenceDocuments to the vector store (architecture §3.3, §5.1).

Follows ``DrugDiseasePrevImpl``: every evidence record is embedded, not only
prose. Structured associations (ChEMBL binding, DGIdb drug-gene, Reactome
pathways, OpenTargets mechanism/indication, DisGeNET gene-disease) are stored
in Qdrant alongside PubMed abstracts and PharmGKB annotations, each tagged
with the same canonical entity ids the graph uses, so the vector store holds
the full drug/target/disease/pathway association set and not just literature.
Only records with no text have nothing to embed.
"""

from __future__ import annotations

from src.schemas.evidence import EvidenceDocument


def vector_eligible_docs(documents: list[EvidenceDocument]) -> list[EvidenceDocument]:
    """Return the *documents* that have text to embed (all sources)."""
    return [doc for doc in documents if doc.text and doc.text.strip()]

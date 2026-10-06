"""Evidence schemas -- uniform types returned by every data client.

Ported as-is from ``DrugDiseasePrevImpl/src/schemas/evidence.py`` (see
skills.md: "keep these stable; every new data source or graph layer should
still normalize down to EvidenceDocument"). Every data source (OpenTargets,
DGIdb, ChEMBL, PharmGKB, Reactome) maps its response into
``list[EvidenceDocument]`` so the graph builder never needs to know which API
the data came from.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from enum import Enum

from pydantic import BaseModel, Field


# ------------------------------------------------------------------
# Enums
# ------------------------------------------------------------------

class EvidenceSource(str, Enum):
    """Canonical data source identifiers."""

    OPENTARGETS = "opentargets"
    DGIDB = "dgidb"
    PHARMGKB = "pharmgkb"
    CHEMBL = "chembl"
    REACTOME = "reactome"
    DISGENET = "disgenet"
    PUBMED = "pubmed"


class EvidenceType(str, Enum):
    """Broad category of evidence."""

    CLINICAL_TRIAL = "clinical_trial"
    PATHWAY = "pathway"
    BINDING_ASSAY = "binding_assay"
    CLINICAL_ANNOTATION = "clinical_annotation"
    MECHANISM_OF_ACTION = "mechanism_of_action"
    DRUG_GENE_INTERACTION = "drug_gene_interaction"
    GENE_DISEASE_ASSOCIATION = "gene_disease_association"
    LITERATURE = "literature"


# ------------------------------------------------------------------
# Core models
# ------------------------------------------------------------------

class Citation(BaseModel):
    """A single literature or database reference."""

    pmid: str | None = None
    doi: str | None = None
    url: str | None = None
    title: str | None = None
    year: int | None = None


class EvidenceDocument(BaseModel):
    """Uniform evidence record returned by every data client."""

    text: str = Field(..., description="Human-readable evidence snippet")
    source: EvidenceSource
    evidence_type: EvidenceType
    citation: Citation = Field(default_factory=Citation)

    drug_name: str
    drug_chembl_id: str | None = None
    drug_pubchem_cid: int | None = None

    target_symbol: str | None = None
    target_ensembl_id: str | None = None
    target_ncbi_gene_id: int | None = None
    disease_name: str | None = None
    disease_id: str | None = None  # e.g. EFO, MONDO, UMLS

    score: float | None = Field(
        default=None,
        description="Source-provided relevance or association score (0-1 where available)",
    )
    metadata: dict = Field(
        default_factory=dict,
        description="Extra source-specific fields (action_type, phase, pathway_id, ...)",
    )

    doc_id: str = Field(
        default="",
        description=(
            "Stable id, sha256(source, record_key, text). Assigned by "
            "assign_doc_id() once fetched -- see hybrid-graphrag-architecture.md §3.1. "
            "The same record fetched twice gets the same id."
        ),
    )

    fetched_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


def assign_doc_id(doc: EvidenceDocument) -> str:
    """Compute and set ``doc.doc_id`` in place, returning it.

    ``record_key`` prefers the citation PMID (stable across refetches),
    falling back to a PharmGKB/source-specific id in ``metadata``, then to
    nothing -- in which case the id is keyed on source+text alone, which is
    still stable for a fixed API response.
    """
    record_key = (
        doc.citation.pmid
        or doc.metadata.get("pharmgkb_id")
        or doc.metadata.get("pathway_id")
        or ""
    )
    raw = f"{doc.source.value}|{record_key}|{doc.text}"
    doc.doc_id = "d:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]
    return doc.doc_id

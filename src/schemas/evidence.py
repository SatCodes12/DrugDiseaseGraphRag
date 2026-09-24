"""Evidence schemas -- uniform types returned by every data client.

Ported as-is from ``DrugDiseasePrevImpl/src/schemas/evidence.py`` (see
skills.md: "keep these stable; every new data source or graph layer should
still normalize down to EvidenceDocument"). Every data source (OpenTargets,
DGIdb, ChEMBL, PharmGKB, Reactome) maps its response into
``list[EvidenceDocument]`` so the graph builder never needs to know which API
the data came from.
"""

from __future__ import annotations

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


class EvidenceType(str, Enum):
    """Broad category of evidence."""

    CLINICAL_TRIAL = "clinical_trial"
    PATHWAY = "pathway"
    BINDING_ASSAY = "binding_assay"
    CLINICAL_ANNOTATION = "clinical_annotation"
    MECHANISM_OF_ACTION = "mechanism_of_action"
    DRUG_GENE_INTERACTION = "drug_gene_interaction"
    GENE_DISEASE_ASSOCIATION = "gene_disease_association"


# ------------------------------------------------------------------
# Core models
# ------------------------------------------------------------------

class Citation(BaseModel):
    """A single literature or database reference."""

    pmid: str | None = None
    url: str | None = None
    title: str | None = None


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

    fetched_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

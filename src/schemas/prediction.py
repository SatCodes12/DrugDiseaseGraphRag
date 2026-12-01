"""Prediction schema -- structured output produced by the retrieval agent.

Ported from ``DrugDiseasePrevImpl/src/schemas/prediction.py`` so the CTD
evaluation code (``src/evaluation/accuracy.py``) can be ported largely
unchanged -- it only ever reads ``DrugDiseasePrediction``. The one addition
is ``MechanisticEdge.graph_edge_id`` (agent-architecture.md §6): when the
model's claimed edge matches one of the candidate-path edges it was given,
it copies that edge's synthetic id here, and ``SelfCheck``
(``src/agents/pipeline.py``) verifies the id still resolves to a real Neo4j
edge before the run ends.
"""

from __future__ import annotations

import logging
import re
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Mechanistic chain components
# ------------------------------------------------------------------

class EdgeType(str, Enum):
    """Relationship type within a mechanistic chain (LLM-facing vocabulary)."""

    BINDS = "binds"
    INHIBITS = "inhibits"
    ACTIVATES = "activates"
    UPREGULATES = "upregulates"
    DOWNREGULATES = "downregulates"
    MODULATES = "modulates"
    TRANSPORTS = "transports"
    METABOLIZES = "metabolizes"
    PARTICIPATES_IN = "participates_in"
    ASSOCIATED_WITH = "associated_with"
    PROMOTES = "promotes"
    SUPPRESSES = "suppresses"
    REGULATES = "regulates"
    CONTRIBUTES_TO = "contributes_to"
    INTERACTS_WITH = "interacts_with"
    COACTIVATES = "coactivates"


_EDGE_TYPE_SYNONYMS: dict[str, str] = {
    "agonizes": "binds",
    "agonist_of": "binds",
    "partial_agonist_of": "binds",
    "antagonizes": "inhibits",
    "antagonist_of": "inhibits",
    "inverse_agonist_of": "inhibits",
    "blocks": "inhibits",
    "targets": "binds",
    "ligand_of": "binds",
    "substrate_of": "binds",
    "allosteric_modulator_of": "modulates",
    "increases": "upregulates",
    "decreases": "downregulates",
    "induces": "activates",
    "stimulates": "activates",
    "enhances": "promotes",
    "potentiates": "promotes",
    "attenuates": "suppresses",
    "reduces": "suppresses",
    "represses": "suppresses",
    "inhibits_activity_of": "inhibits",
    "up_regulates": "upregulates",
    "down_regulates": "downregulates",
    "involved_in": "participates_in",
    "part_of": "participates_in",
    "mediates": "participates_in",
    "catalyzes": "metabolizes",
    "converts": "metabolizes",
    "metabolized_by": "metabolizes",
    "is_metabolized_by": "metabolizes",
    "expressed_in": "associated_with",
    "located_in": "associated_with",
    "implicated_in": "associated_with",
    "linked_to": "associated_with",
    "correlates_with": "associated_with",
    "affects": "modulates",
    "modulate": "modulates",
    "treats": "associated_with",
    "therapeutic_for": "associated_with",
    "indicated_for": "associated_with",
    "alleviates": "suppresses",
    "ameliorates": "suppresses",
    "exacerbates": "promotes",
    "causes": "contributes_to",
    "predisposes_to": "contributes_to",
    "risk_factor_for": "contributes_to",
}


class MechanisticEdge(BaseModel):
    """Single directed edge in a drug -> target -> (pathway) -> disease chain."""

    source_entity: str = Field(..., description="e.g. drug name, gene symbol, pathway")
    target_entity: str = Field(..., description="e.g. gene symbol, pathway, disease")
    relationship: EdgeType
    evidence_snippet: str = Field(..., description="Supporting text from literature or the graph")
    pmid: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    graph_edge_id: str | None = Field(
        default=None,
        description=(
            "Set only when this edge was copied verbatim from one of the candidate-path "
            "edges provided in context (agent-architecture.md §2/§6). SelfCheck verifies "
            "it still resolves to a real Neo4j edge."
        ),
    )

    @field_validator("relationship", mode="before")
    @classmethod
    def _coerce_edge_type(cls, v: object) -> object:
        if isinstance(v, EdgeType):
            return v
        if not isinstance(v, str):
            return v

        normalized = v.strip().lower().replace(" ", "_").replace("-", "_")
        try:
            return EdgeType(normalized)
        except ValueError:
            pass

        if normalized in _EDGE_TYPE_SYNONYMS:
            return EdgeType(_EDGE_TYPE_SYNONYMS[normalized])

        logger.warning("Unknown EdgeType '%s' -- falling back to 'associated_with'", v)
        return EdgeType.ASSOCIATED_WITH


class EvidenceChain(BaseModel):
    """Ordered chain of mechanistic edges linking a drug to a disease."""

    edges: list[MechanisticEdge] = Field(..., min_length=1)
    summary: str = Field(..., description="One-sentence plain-language summary of the full chain")
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


# ------------------------------------------------------------------
# Per-association prediction
# ------------------------------------------------------------------

class ScoredAssociation(BaseModel):
    """Single drug-disease association with evidence chains."""

    disease_name: str
    disease_id: str | None = None
    predicted: bool = Field(..., description="Whether the agent predicts a therapeutic association")
    confidence: float = Field(..., ge=0.0, le=1.0)
    evidence_chains: list[EvidenceChain] = Field(default_factory=list)
    disgenet_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Highest DisGeNET gene-disease score on the Drug-INHIBITS->Target-ASSOCIATED_WITH->Disease "
            "paths in the graph; None when DisGeNET has no such edge. Informational only: set by the "
            "pipeline, never the model, and it does NOT replace ``confidence`` (a gene-disease score is "
            "not a drug-disease score)."
        ),
    )
    gene_pathway_found: Literal["yes", "no"] = Field(
        default="no",
        description=(
            "'yes' when a DisGeNET Drug-INHIBITS->Target-ASSOCIATED_WITH->Disease path exists for this "
            "disease, else 'no'. Informational only; not used for ranking."
        ),
    )
    justification: str = Field(
        default="",
        description="Why this confidence was assigned, based on the Drug-INHIBITS->Target-ASSOCIATED_WITH->Disease paths",
    )
    pathway_trace: list[str] = Field(
        default_factory=list,
        description="Drug -> Target -> Disease traces (with target pathways) behind the justification",
    )
    literature_pmids: list[str] = Field(
        default_factory=list, description="PMIDs from the retrieved literature cited in the justification"
    )
    inhibition_paths_found: int = Field(
        default=0, description="Number of Drug-INHIBITS->Target-ASSOCIATED_WITH->Disease paths found in the graph"
    )
    # Additive fields written by the funnel engine (sbd/feature-judge-selection); defaults keep older producers valid.
    known_status: str | None = Field(
        default=None, description="approved_indication | investigational | literature_reported | novel (set by code, never the model)"
    )
    aliases: list[str] = Field(default_factory=list, description="Labels of near-duplicate diseases grouped into this answer")
    tier: int | None = Field(default=None, description="Funnel tier: 1 = two or more independent evidence classes")
    flags: list[str] = Field(default_factory=list, description="Funnel flags such as mechanism_only, conflicting_evidence")
    verdict: str | None = Field(default=None, description="Judge verdict: supported | weak")
    cited_chunk_ids: list[str] = Field(default_factory=list, description="Retrieved chunks the judge cited (verified)")
    rationale: str = Field(default="", description="Judge rationale, 1-3 sentences")


def rank_key(a: ScoredAssociation) -> tuple[bool, float]:
    """The single ordering used by the pipeline, the CLI table and the CTD metrics:
    predicted answers first, then by confidence (highest first, use ``reverse=True``)."""
    return (a.predicted, a.confidence)


_ANNOTATION_RE = re.compile(r"\s*\((?:known indication|known|indicated|label)[^)]*\)\s*$", re.IGNORECASE)


def clean_disease_name(name: str) -> str:
    """Strip annotations the model appends to a disease name, e.g. ``(known indication)``."""
    return _ANNOTATION_RE.sub("", name).strip()


def merge_duplicate_associations(associations: list[ScoredAssociation]) -> list[ScoredAssociation]:
    """Stopgap dedupe by normalized disease name (agent-architecture.md §10, phase 0).

    Keeps the highest-confidence row for each name, pooling evidence chains. It cannot
    merge differently-named synonyms (e.g. "venous thrombosis" vs "venous thromboembolism");
    that needs disease-concept canonicalization (phase 1).
    """
    merged: dict[str, ScoredAssociation] = {}
    for a in associations:
        a.disease_name = clean_disease_name(a.disease_name)
        key = " ".join(a.disease_name.lower().split())
        best = merged.get(key)
        if best is None:
            merged[key] = a
            continue
        keep, other = (a, best) if (a.predicted, a.confidence) > (best.predicted, best.confidence) else (best, a)
        keep.evidence_chains = keep.evidence_chains + other.evidence_chains
        keep.disease_id = keep.disease_id or other.disease_id
        merged[key] = keep
    return list(merged.values())


# ------------------------------------------------------------------
# Top-level structured output
# ------------------------------------------------------------------

class DrugDiseasePrediction(BaseModel):
    """Top-level output produced by the retrieval agent's Synthesize stage."""

    drug_name: str
    drug_chembl_id: str | None = None
    associations: list[ScoredAssociation] = Field(..., description="All evaluated disease associations")
    reasoning: str = Field(default="No reasoning provided.", description="Agent's high-level reasoning summary")

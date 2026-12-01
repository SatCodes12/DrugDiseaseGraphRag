"""Graph entity / edge schema for knowledge-graph construction.

This is the graph-native counterpart to ``DrugDiseasePrevImpl``'s
``MechanisticEdge`` / ``EvidenceChain`` (see
``src/schemas/prediction.py`` in the baseline repo). There, edges are
LLM-authored strings validated against ``EdgeType`` after the fact. Here,
edges are derived deterministically from structured API fields (ChEMBL
``action_type``, DGIdb ``interactionTypes``, Reactome pathway membership,
OpenTargets known-drug rows), so the same canonical ``EdgeType`` vocabulary
and synonym map are reused to normalize source-specific vocabularies down to
one relationship set -- just without an LLM in the loop.

Four entity types, matching the roadmap's
``Drug -> Target -> Pathway -> Disease`` structure (plan.md section 1):

    DRUG    -- normalized via PubChem + ChEMBL (src/data/normalizer.py)
    TARGET  -- gene/protein (DGIdb, ChEMBL, OpenTargets)
    PATHWAY -- Reactome pathway
    DISEASE -- OpenTargets / PharmGKB disease/phenotype
"""

from __future__ import annotations

import logging
from enum import Enum

from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)


class EntityType(str, Enum):
    DRUG = "Drug"
    TARGET = "Target"
    PATHWAY = "Pathway"
    DISEASE = "Disease"


class EdgeType(str, Enum):
    """Canonical relationship vocabulary -- ported from
    ``DrugDiseasePrevImpl/src/schemas/prediction.py``."""

    BINDS = "binds"
    INHIBITS = "inhibits"
    ACTIVATES = "activates"
    MODULATES = "modulates"
    METABOLIZES = "metabolizes"
    PARTICIPATES_IN = "participates_in"
    ASSOCIATED_WITH = "associated_with"
    INTERACTS_WITH = "interacts_with"
    INDICATED_FOR = "indicated_for"
    # Literature-extracted relations (sbd/feature-literature-graph-extraction)
    TREATS = "treats"
    PREVENTS = "prevents"
    NO_EFFECT_ON = "no_effect_on"
    CONTRAINDICATED_FOR = "contraindicated_for"
    CAUSES = "causes"
    # Disease-to-disease links written by the concept stage (sbd/feature-concept-clustering).
    # Never drug-disease evidence.
    SUBCLASS_OF = "subclass_of"
    SIMILAR_TO = "similar_to"


# Source-vocabulary -> canonical EdgeType. Extends the baseline's
# ``_EDGE_TYPE_SYNONYMS`` (which normalized free-text LLM output) to instead
# normalize the structured vocabularies each API actually returns.
_EDGE_TYPE_SYNONYMS: dict[str, EdgeType] = {
    # ChEMBL `action_type` + DGIdb `interactionTypes[].type` (shared vocabulary)
    "inhibitor": EdgeType.INHIBITS,
    "antagonist": EdgeType.INHIBITS,
    "blocker": EdgeType.INHIBITS,
    "negative modulator": EdgeType.INHIBITS,
    "agonist": EdgeType.ACTIVATES,
    "activator": EdgeType.ACTIVATES,
    "positive modulator": EdgeType.ACTIVATES,
    "partial agonist": EdgeType.MODULATES,
    "modulator": EdgeType.MODULATES,
    "allosteric modulator": EdgeType.MODULATES,
    "substrate": EdgeType.METABOLIZES,
    "binding agent": EdgeType.BINDS,
    "binder": EdgeType.BINDS,
    "vaccine": EdgeType.INTERACTS_WITH,
    "cleavage": EdgeType.MODULATES,
    "other": EdgeType.INTERACTS_WITH,
}


def coerce_edge_type(raw: str | None) -> EdgeType:
    """Map a source-specific relationship string to a canonical EdgeType.

    Mirrors ``MechanisticEdge._coerce_edge_type`` in the baseline: exact
    enum match first, then synonym lookup, then a safe fallback.
    """
    if not raw:
        return EdgeType.INTERACTS_WITH

    normalized = raw.strip().lower().replace(" ", "_").replace("-", "_")
    try:
        return EdgeType(normalized)
    except ValueError:
        pass

    key = raw.strip().lower()
    if key in _EDGE_TYPE_SYNONYMS:
        return _EDGE_TYPE_SYNONYMS[key]

    logger.debug("Unknown relationship type '%s' -> falling back to interacts_with", raw)
    return EdgeType.INTERACTS_WITH


# ------------------------------------------------------------------
# Graph primitives
# ------------------------------------------------------------------

class Entity(BaseModel):
    """A single node in the knowledge graph."""

    id: str = Field(..., description="Stable canonical ID, e.g. 'TARGET:PTGS2'")
    type: EntityType
    label: str = Field(..., description="Human-readable display name")
    attrs: dict = Field(default_factory=dict)

    def __hash__(self) -> int:
        return hash(self.id)


class GraphEdge(BaseModel):
    """A single directed, labeled edge between two entities."""

    source_id: str
    target_id: str
    relationship: EdgeType
    source_api: str = Field(..., description="Which data client produced this edge")
    evidence_snippet: str | None = None
    pmid: str | None = None
    score: float | None = Field(
        default=None, description="Raw, source-specific score, unmodified (scales vary by source)"
    )
    normalized_score: float | None = Field(
        default=None,
        description=(
            "Score rescaled to [0, 1] so edges from different sources are comparable for "
            "path ranking. None when the source provides no confidence/association score."
        ),
    )
    # Provenance for literature-extracted edges (sbd/feature-literature-graph-extraction).
    # Unset on curated edges.
    evidence_type: str | None = None
    pmids: list[str] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)
    quotes: list[str] = Field(default_factory=list)
    polarity: str | None = None
    evidence_strength: str | None = None
    support_count: int | None = None
    extractor_model: str | None = None
    extracted_at: str | None = None

    @field_validator("normalized_score")
    @classmethod
    def _clamp_normalized_score(cls, v: float | None) -> float | None:
        if v is None:
            return v
        return max(0.0, min(1.0, v))

    @field_validator("relationship", mode="before")
    @classmethod
    def _coerce(cls, v: object) -> object:
        if isinstance(v, EdgeType):
            return v
        if isinstance(v, str):
            return coerce_edge_type(v)
        return v

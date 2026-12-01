"""Typed results of literature graph extraction (sbd/feature-literature-graph-extraction).

``RawTriple`` is one relationship exactly as the extractor produced it for one chunk, before any
check. ``ExtractionResult`` is what the grounding gate accepted, plus the audit counters that replace
measured accuracy: a visible drop rate is the early warning for a bad prompt or model.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from src.schemas.graph import Entity, GraphEdge

# Drop / quarantine reasons, in the order the gate applies them.
BAD_QUOTE = "bad_quote"
BAD_PROPERTY = "bad_property"
OTHER_DRUG = "other_drug"
COMBINATION_DRUG = "combination_drug"
UNRESOLVED_DISEASE = "unresolved_disease"
UNRESOLVED_GENE = "unresolved_gene"
UNRESOLVED_PATHWAY = "unresolved_pathway"
BAD_RELATION = "bad_relation"


@dataclass
class RawTriple:
    chunk_id: str
    pmid: str | None
    subject: str
    subject_type: str
    relation: str
    obj: str
    obj_type: str
    props: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "pmid": self.pmid,
            "subject": self.subject,
            "subject_type": self.subject_type,
            "relation": self.relation,
            "obj": self.obj,
            "obj_type": self.obj_type,
            "props": dict(self.props),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RawTriple":
        return cls(
            chunk_id=d["chunk_id"],
            pmid=d.get("pmid"),
            subject=d["subject"],
            subject_type=d["subject_type"],
            relation=d["relation"],
            obj=d["obj"],
            obj_type=d["obj_type"],
            props=dict(d.get("props") or {}),
        )


@dataclass
class ExtractionAudit:
    chunks_total: int = 0
    chunks_cached: int = 0
    chunks_errored: int = 0
    chunks_skipped_cap: int = 0
    proposed: int = 0
    dropped: Counter = field(default_factory=Counter)
    quarantined: int = 0
    written_by_type: Counter = field(default_factory=Counter)

    def render(self) -> str:
        dropped = ", ".join(f"{k}={v}" for k, v in sorted(self.dropped.items())) or "none"
        written = ", ".join(f"{k}={v}" for k, v in sorted(self.written_by_type.items())) or "none"
        return (
            "Literature extraction audit:\n"
            f"  chunks: {self.chunks_total} selected, {self.chunks_cached} from cache, "
            f"{self.chunks_errored} errored, {self.chunks_skipped_cap} skipped (cap)\n"
            f"  relationships proposed: {self.proposed}\n"
            f"  dropped: {dropped}\n"
            f"  mentions quarantined: {self.quarantined}\n"
            f"  edges written by type: {written}"
        )


@dataclass
class ExtractionResult:
    edges: list[GraphEdge] = field(default_factory=list)
    new_entities: list[Entity] = field(default_factory=list)
    unresolved: list[dict] = field(default_factory=list)  # {mention, type, chunk_id}
    chunk_edge_ids: dict[str, set[str]] = field(default_factory=dict)
    audit: ExtractionAudit = field(default_factory=ExtractionAudit)

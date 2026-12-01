"""Candidate generation for the retrieval funnel (sbd/feature-retrieval-funnel).

Two generators, no LLM:

* graph-first  -- one row per disease from Neo4j: known indication (K), positive literature (L, extracted
  TREATS/PREVENTS edges), mechanism (M, Drug -> Target -> Disease) and negative literature (N).
* vector-first -- one hybrid search for the drug over PubMed chunks; each chunk votes for the diseases it is
  tagged with, weighted by how reliable the tag method is.

Signals are kept separate and named, with the edge, chunk and PMID ids behind each. They are never collapsed
into a single score here; ranking rules live in ``funnel.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

STRENGTH_RANK = {"low": 0, "medium": 1, "high": 2}
# Reliability of a chunk's disease tag, by the method that produced it.
TAG_WEIGHT = {"edge": 1.0, "extract": 1.0, "mesh": 0.7, "dict": 0.4}
_POSITIVE_RELATIONS = {"TREATS", "PREVENTS"}
_NEGATIVE_RELATIONS = {"CAUSES", "CONTRAINDICATED_FOR", "NO_EFFECT_ON"}


def _stronger(a: str | None, b: str | None) -> str | None:
    if a is None:
        return b
    if b is None:
        return a
    return a if STRENGTH_RANK.get(a, -1) >= STRENGTH_RANK.get(b, -1) else b


def _extend_unique(target: list, items) -> None:
    seen = set(target)
    for x in items:
        if x not in seen:
            target.append(x)
            seen.add(x)


@dataclass
class Signals:
    # K: known indication
    known: bool = False
    clinical_phase: float | None = None
    known_edge_ids: list[str] = field(default_factory=list)
    # L: positive literature (extracted TREATS / PREVENTS)
    lit_edge_ids: list[str] = field(default_factory=list)
    lit_pmids: list[str] = field(default_factory=list)
    lit_chunk_ids: list[str] = field(default_factory=list)
    lit_strength: str | None = None
    lit_conflicting: bool = False
    quotes: list[str] = field(default_factory=list)
    # N: negative evidence (CAUSES, CONTRAINDICATED_FOR, NO_EFFECT_ON, TREATS/PREVENTS with negative polarity, or TOXICITY from PharmGKB)
    neg: list[str] = field(default_factory=list)
    neg_strength: str | None = None
    neg_edge_ids: list[str] = field(default_factory=list)
    neg_pmids: list[str] = field(default_factory=list)
    # per-edge detail (edge_id, rel, polarity, strength, pmids, chunk_ids, quotes) behind L and N, for citation and display
    lit_edges: list[dict] = field(default_factory=list)
    neg_edges: list[dict] = field(default_factory=list)
    # M: mechanism (drug -> target edge and target -> disease edge)
    targets: list[str] = field(default_factory=list)
    mech_edge_ids: list[str] = field(default_factory=list)
    gd_sources: list[str] = field(default_factory=list)
    # V: vector support
    vector_chunks: int = 0
    vector_score: float = 0.0
    # P: mined literature (PubTator3 publication counts over all of PubMed; sbd/feature-literature-relation-layer)
    mined_treat: int = 0
    mined_cause: int = 0
    mined_edge_ids: list[str] = field(default_factory=list)
    mined_pmids: list[str] = field(default_factory=list)
    mined_quotes: list[dict] = field(default_factory=list)  # {"pmid", "sentence", "edge_id"}

    @property
    def n_targets(self) -> int:
        return len(self.targets)

    def merged_with(self, other: "Signals") -> "Signals":
        out = Signals(
            known=self.known or other.known,
            clinical_phase=max((p for p in (self.clinical_phase, other.clinical_phase) if p is not None), default=None),
            lit_strength=_stronger(self.lit_strength, other.lit_strength),
            lit_conflicting=self.lit_conflicting or other.lit_conflicting,
            neg_strength=_stronger(self.neg_strength, other.neg_strength),
            vector_chunks=self.vector_chunks + other.vector_chunks,
            vector_score=max(self.vector_score, other.vector_score),
            # Max, not sum: near-duplicate members (stroke / cerebral infarction) share most of their articles.
            mined_treat=max(self.mined_treat, other.mined_treat),
            mined_cause=max(self.mined_cause, other.mined_cause),
        )
        seen_q: set = set()
        out.mined_quotes = []
        for q in self.mined_quotes + other.mined_quotes:
            if q["pmid"] not in seen_q:
                seen_q.add(q["pmid"])
                out.mined_quotes.append(q)
        for name in ("lit_edges", "neg_edges"):
            seen_ids: set = set()
            merged_edges: list[dict] = []
            for e in getattr(self, name) + getattr(other, name):
                if e["edge_id"] not in seen_ids:
                    seen_ids.add(e["edge_id"])
                    merged_edges.append(e)
            setattr(out, name, merged_edges)
        for name in ("known_edge_ids", "lit_edge_ids", "lit_pmids", "lit_chunk_ids", "quotes", "neg", "neg_edge_ids",
                     "neg_pmids", "targets", "mech_edge_ids", "gd_sources", "mined_edge_ids", "mined_pmids"):
            merged: list = []
            _extend_unique(merged, getattr(self, name))
            _extend_unique(merged, getattr(other, name))
            setattr(out, name, merged)
        return out


@dataclass
class Candidate:
    representative_id: str
    label: str
    disease_ids: list[str]
    aliases: list[str] = field(default_factory=list)
    signals: Signals = field(default_factory=Signals)
    tier: int = 0
    flags: set[str] = field(default_factory=set)
    graph_rank: int | None = None
    vector_rank: int | None = None
    fused: float = 0.0
    evidence: list = field(default_factory=list)  # short-list candidates only
    score: float = 0.0                            # evidence score (funnel.evidence_score), set by the funnel
    score_parts: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        s = self.signals
        return {
            "representative_id": self.representative_id,
            "label": self.label,
            "disease_ids": self.disease_ids,
            "aliases": self.aliases,
            "tier": self.tier,
            "flags": sorted(self.flags),
            "signals": {
                "known": s.known, "clinical_phase": s.clinical_phase, "known_edge_ids": s.known_edge_ids,
                "lit_edge_ids": s.lit_edge_ids, "lit_pmids": s.lit_pmids, "lit_chunk_ids": s.lit_chunk_ids,
                "lit_strength": s.lit_strength, "quotes": s.quotes, "lit_edges": s.lit_edges, "neg_edges": s.neg_edges,
                "neg": s.neg, "neg_strength": s.neg_strength, "neg_edge_ids": s.neg_edge_ids,
                "targets": s.targets, "mech_edge_ids": s.mech_edge_ids, "gd_sources": s.gd_sources,
                "vector_chunks": s.vector_chunks, "vector_score": round(s.vector_score, 5),
                "mined_treat": s.mined_treat, "mined_cause": s.mined_cause, "mined_edge_ids": s.mined_edge_ids,
                "mined_pmids": s.mined_pmids, "mined_quotes": s.mined_quotes,
            },
            "score": round(self.score, 4),
            "score_parts": self.score_parts,
            "evidence": [
                {"chunk_id": e["chunk_id"], "tier": e["tier"], "pmid": e.get("pmid"), "text": e["text"][:400]}
                for e in self.evidence
            ],
        }


def _edge_detail(row: dict, rel: str, polarity: str, strength: str | None) -> dict:
    return {"edge_id": row["edge_id"], "rel": rel, "polarity": polarity, "strength": strength,
            "pmids": list(row["pmids"]), "chunk_ids": list(row["chunk_ids"]), "quotes": list(row["quotes"])}


def graph_first(reader, drug_id: str) -> dict[str, Candidate]:
    """One candidate per disease the graph has any signal for, keyed by disease id."""
    out: dict[str, Candidate] = {}
    for disease_id, rec in reader.get_drug_disease_signals(drug_id).items():
        sig = Signals()
        for row in rec["known"]:
            sig.known = True
            phase = row.get("phase")
            if phase is not None:
                sig.clinical_phase = phase if sig.clinical_phase is None else max(sig.clinical_phase, phase)
            _extend_unique(sig.known_edge_ids, [row["edge_id"]])
        for row in rec["lit"]:
            rel = (row["rel"] or "").upper()
            polarity = (row.get("polarity") or "").lower()
            strength = (row.get("strength") or "").lower() or None
            if rel in _POSITIVE_RELATIONS and polarity in ("positive", "conflicting"):
                _extend_unique(sig.lit_edge_ids, [row["edge_id"]])
                _extend_unique(sig.lit_pmids, row["pmids"])
                _extend_unique(sig.lit_chunk_ids, row["chunk_ids"])
                _extend_unique(sig.quotes, row["quotes"])
                sig.lit_edges.append(_edge_detail(row, rel, polarity, strength))
                sig.lit_strength = _stronger(sig.lit_strength, strength)
                sig.lit_conflicting = sig.lit_conflicting or polarity == "conflicting"
            elif rel in _NEGATIVE_RELATIONS or (rel in _POSITIVE_RELATIONS and polarity == "negative"):
                label = rel if rel in _NEGATIVE_RELATIONS else f"{rel}:negative"
                _extend_unique(sig.neg, [label])
                _extend_unique(sig.neg_edge_ids, [row["edge_id"]])
                _extend_unique(sig.neg_pmids, row["pmids"])
                sig.neg_edges.append(_edge_detail(row, label, polarity, strength))
                sig.neg_strength = _stronger(sig.neg_strength, strength)
        if rec.get("toxicity"):
            # Every PharmGKB annotation for this disease is a Toxicity one: an adverse reaction, not a mechanism.
            _extend_unique(sig.neg, ["TOXICITY"])
            _extend_unique(sig.neg_edge_ids, rec.get("tox_edges", []))
            for edge_id in rec.get("tox_edges", []):
                sig.neg_edges.append({"edge_id": edge_id, "rel": "TOXICITY", "polarity": "negative", "strength": "medium",
                                      "pmids": [], "chunk_ids": [], "quotes": []})
            sig.neg_strength = _stronger(sig.neg_strength, "medium")
        for row in rec.get("mined", []):
            rel = (row["rel"] or "").upper()
            _extend_unique(sig.mined_edge_ids, [row["edge_id"]])
            if rel == "TREATS":
                sig.mined_treat = max(sig.mined_treat, int(row["publications"] or 0))
                sig.mined_cause = max(sig.mined_cause, int(row["counter"] or 0))
                _extend_unique(sig.mined_pmids, row["pmids"])
                for pmid, sentence in zip(row["pmids"], row["quotes"]):
                    sig.mined_quotes.append({"pmid": pmid, "sentence": sentence, "edge_id": row["edge_id"]})
            elif rel == "CAUSES":
                sig.mined_cause = max(sig.mined_cause, int(row["publications"] or 0))
        mech = rec.get("mech")
        if mech:
            _extend_unique(sig.targets, mech["targets"])
            _extend_unique(sig.mech_edge_ids, list(mech["dt_edges"]) + list(mech["td_edges"]))
            _extend_unique(sig.gd_sources, [s for s in mech["gd_sources"] if s])
        out[disease_id] = Candidate(representative_id=disease_id, label=rec["label"], disease_ids=[disease_id], signals=sig)
    return out


def vector_first(
    store,
    reader,
    drug_label: str,
    *,
    k: int,
    rrf_k: int,
    exclude_types: list[str] | None = None,
) -> dict[str, Candidate]:
    """Diseases voted for by the top PubMed chunks for the drug, keyed by disease id."""
    hits = store.hybrid_search(
        f"{drug_label} treatment of disease", limit=k, source_filter="pubmed", exclude_evidence_types=exclude_types
    )
    score: dict[str, float] = {}
    chunks: dict[str, int] = {}
    for rank, hit in enumerate(hits):
        methods = hit.payload.get("tag_methods", {}) or {}
        for disease_id in hit.payload.get("disease_ids", []) or []:
            weight = TAG_WEIGHT.get(methods.get(disease_id, "dict"), TAG_WEIGHT["dict"])
            score[disease_id] = score.get(disease_id, 0.0) + weight / (rrf_k + rank)
            chunks[disease_id] = chunks.get(disease_id, 0) + 1
    labels = reader.get_disease_labels(list(score))
    out: dict[str, Candidate] = {}
    for disease_id, s in score.items():
        sig = Signals(vector_chunks=chunks[disease_id], vector_score=s)
        out[disease_id] = Candidate(
            representative_id=disease_id, label=labels.get(disease_id, disease_id), disease_ids=[disease_id], signals=sig
        )
    return out


MINED_FLOOR = 5  # matches settings.pubtator_min_publications; below it a count is too thin to be a signal class


def has_mined(sig: Signals) -> bool:
    """P: the literature reports the drug treating the disease in enough articles, and more often than causing it."""
    return sig.mined_treat >= MINED_FLOOR and sig.mined_treat > sig.mined_cause


def n_independent(sig: Signals, *, mask_known: bool = False) -> int:
    return (int(sig.known and not mask_known) + int(bool(sig.lit_edge_ids) or has_mined(sig)) + int(sig.n_targets > 0))


def fuse(
    graph: dict[str, Candidate],
    vector: dict[str, Candidate],
    *,
    rrf_k: int,
    pool: int,
    mask_known: bool = False,
    graph_key=None,
) -> tuple[list[Candidate], int]:
    """Reciprocal-rank fusion of the graph and vector orderings. Returns (pool, number dropped by the cap).

    The fused value only decides pool membership and breaks ties; it never touches the signals. Every candidate
    with any of K, L, M is kept ahead of the cap, so a supported candidate is only dropped on real overflow.
    """
    merged: dict[str, Candidate] = {}
    for disease_id, cand in graph.items():
        merged[disease_id] = cand
    for disease_id, vcand in vector.items():
        if disease_id in merged:
            sig = merged[disease_id].signals
            sig.vector_chunks, sig.vector_score = vcand.signals.vector_chunks, vcand.signals.vector_score
        else:
            merged[disease_id] = vcand

    # ``graph_key`` (the funnel's evidence-score rank key) orders the graph side; without it, by signal-class count. The
    # fallback ends in the label, so with a pool cap it would drop candidates alphabetically: always pass the key.
    graph_order = sorted(graph.values(), key=graph_key or (lambda c: (-n_independent(c.signals, mask_known=mask_known), c.label)))
    for rank, cand in enumerate(graph_order):
        cand.graph_rank = rank
    vector_order = sorted(vector.values(), key=lambda c: (-c.signals.vector_score, c.label))
    for rank, vcand in enumerate(vector_order):
        merged[vcand.representative_id].vector_rank = rank

    for cand in merged.values():
        cand.fused = sum(1.0 / (rrf_k + r) for r in (cand.graph_rank, cand.vector_rank) if r is not None)

    supported = [c for c in merged.values() if n_independent(c.signals, mask_known=mask_known) > 0]
    rest = sorted((c for c in merged.values() if n_independent(c.signals, mask_known=mask_known) == 0),
                  key=lambda c: (-c.fused, c.label))
    supported.sort(key=lambda c: (-c.fused, c.label))
    kept = supported[:pool] + rest[: max(0, pool - len(supported))]
    return kept, len(merged) - len(kept)

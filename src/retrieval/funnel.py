"""The retrieval funnel (sbd/feature-retrieval-funnel): candidates -> groups -> tiers -> short list with evidence.

Deterministic, read-only, no LLM. Candidates are described by separate named signals (known indication K,
positive literature L, mechanism M, vector support V, negative literature N). Ranking is a short list of
documented rules, not tuned weights; there is no evaluation data to tune against, so the printed signal
breakdown is the quality control.

Ranking (sbd/feature-literature-relation-layer): candidates are ordered by an additive, documented evidence score
(``evidence_score``) whose largest term is the PubTator3 publication count for "drug treats disease". Tiers are still
computed and shown; they no longer decide the order.

Tiers:
  tier 1  two or three independent classes among K, L (extracted or mined literature), M
  tier 2  exactly one
  tier 3  none (vector-only)
  A candidate supported only by a gene-disease association (M alone) is ``mechanism_only``: a target linked to a
  disease does not show that the drug treats it, so it ranks after every L-only and K-only candidate and joins the
  short list only as a fallback when fewer than ``agent_final_n`` supported candidates exist.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field

from src.config.settings import Settings
import math

from src.retrieval.candidates import (
    MINED_FLOOR, STRENGTH_RANK, Candidate, fuse, graph_first, has_mined, n_independent, vector_first,
)
from src.retrieval.grouping import group_candidates

logger = logging.getLogger(__name__)

_ADVERSE = {"CAUSES", "CONTRAINDICATED_FOR", "TOXICITY"}


@dataclass
class FunnelResult:
    pool: list[Candidate] = field(default_factory=list)
    short_list: list[Candidate] = field(default_factory=list)
    audit: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "audit": self.audit,
            "short_list": [c.to_dict() for c in self.short_list],
            "pool": [c.to_dict() for c in self.pool],
        }


def classify(c: Candidate, *, mask_known: bool = False) -> None:
    """Set ``c.tier`` and ``c.flags`` from its signals."""
    sig = c.signals
    K = sig.known and not mask_known
    L = bool(sig.lit_edge_ids) or has_mined(sig)
    M = sig.n_targets > 0
    n = int(K) + int(L) + int(M)
    tier = 1 if n >= 2 else 2 if n == 1 else 3
    flags: set[str] = set()
    # Literature reports the drug CAUSING this disease at least twice as often as treating it: an adverse effect
    # (aspirin: asthma, gastrointestinal hemorrhage). Kept in the pool, kept off the short list unless it is needed.
    if sig.mined_cause >= MINED_FLOOR and sig.mined_cause >= 2 * max(sig.mined_treat, 1):
        flags.add("adverse_dominant")
    if M and not K and not L:
        flags.add("mechanism_only")
    if n == 0:
        flags.add("vector_only")
    # Drug-specific adverse evidence (a CAUSES / CONTRAINDICATED_FOR edge, or a PharmGKB Toxicity annotation) outweighs a
    # generic gene-disease link: without a known indication or positive literature the candidate is an adverse reaction.
    if any(x in _ADVERSE for x in sig.neg) and not K and not L:
        flags.add("adverse_only")
    no_effect = any(x == "NO_EFFECT_ON" or x.endswith(":negative") for x in sig.neg) and STRENGTH_RANK.get(sig.neg_strength or "", -1) >= 1
    if L and (no_effect or sig.lit_conflicting):
        flags.add("conflicting_evidence")
    if no_effect and not L:
        tier = min(3, tier + 1)
    c.tier, c.flags = tier, flags


# Evidence-score weights (sbd/feature-literature-relation-layer F4). Hand-set, documented, printed per candidate.
W_MINED = 1.0       # per log10 article: 10 articles = 1.0, 1000 articles = 3.0
W_KNOWN = 0.6       # times clinical phase (1.0 = approved)
W_EXTRACTED = 0.4   # LLM-extracted positive literature edges: 0.3 for one PMID, 0.4 at 3 or more
W_MECH = 0.15       # any drug -> target -> disease path
W_VECTOR = 0.1      # found by the vector-first generator
W_ADVERSE = 0.5     # per log10 adverse article, only when adverse reports outnumber treatment reports


def evidence_score(c: Candidate, *, mask_known: bool = False) -> float:
    """Additive evidence score; also stores the per-feature breakdown on the candidate."""
    sig = c.signals
    phase = (sig.clinical_phase if sig.clinical_phase is not None else 0.5) if (sig.known and not mask_known) else 0.0
    parts = {
        "mined": W_MINED * math.log10(1 + sig.mined_treat),
        "known": W_KNOWN * phase,
        # floor 0.3 for any positive extracted edge (always above mechanism-only), up to 0.4 at 3 PMIDs
        "extracted": W_EXTRACTED * (0.75 + 0.25 * min(len(sig.lit_pmids), 3) / 3) if sig.lit_edge_ids else 0.0,
        "mechanism": W_MECH if sig.n_targets > 0 else 0.0,
        "vector": W_VECTOR if sig.vector_chunks > 0 else 0.0,
        "adverse": -W_ADVERSE * math.log10(1 + sig.mined_cause) if sig.mined_cause > sig.mined_treat else 0.0,
    }
    no_effect = any(x == "NO_EFFECT_ON" or x.endswith(":negative") for x in sig.neg) and STRENGTH_RANK.get(sig.neg_strength or "", -1) >= 1
    if no_effect and not (sig.lit_edge_ids or has_mined(sig)):
        parts["no_effect"] = -0.3
    c.score_parts = {k: round(v, 3) for k, v in parts.items() if v}
    c.score = sum(parts.values())
    return c.score


def rank_key(c: Candidate, *, mask_known: bool = False) -> tuple:
    """Smaller sorts first: highest evidence score, then more targets, then label for determinism."""
    return (-round(evidence_score(c, mask_known=mask_known), 6), -c.signals.n_targets, c.label)


def build_short_list(ordered: list[Candidate], *, shortlist_n: int, final_n: int) -> tuple[list[Candidate], int]:
    """Supported candidates first (up to ``shortlist_n``); fallback fillers only up to ``final_n``. Returns (list, fillers used)."""
    def is_supported(c: Candidate) -> bool:
        return not (c.flags & {"mechanism_only", "adverse_only", "vector_only", "adverse_dominant"})

    supported = [c for c in ordered if is_supported(c)]
    short = supported[:shortlist_n]
    fillers_used = 0
    if len(short) < final_n:
        bad = {"adverse_only", "adverse_dominant"}
        fillers = [c for c in ordered if "mechanism_only" in c.flags and not (c.flags & bad)]
        fillers += [c for c in ordered if "vector_only" in c.flags and not (c.flags & bad)]
        for c in fillers:
            if len(short) >= final_n:
                break
            short.append(c)
            fillers_used += 1
    return short, fillers_used


def attach_evidence(
    candidates: list[Candidate],
    store,
    drug_id: str,
    drug_label: str,
    *,
    per_candidate: int,
    exclude_types: list[str] | None,
) -> None:
    """Scoped hybrid search per member disease; chunks keep a tier label (1 = linked to an extracted edge, 2 = disease-tagged)."""
    for cand in candidates:
        found: dict[str, dict] = {}
        for disease_id in cand.disease_ids:
            try:
                hits = store.hybrid_search(
                    f"{drug_label} {cand.label} treatment",
                    limit=per_candidate,
                    all_entity_ids=[drug_id, disease_id],
                    source_filter="pubmed",
                    exclude_evidence_types=exclude_types,
                )
            except Exception:
                logger.exception("Evidence search failed for %s", disease_id)
                continue
            for hit in hits:
                # ``hit.chunk_id`` is the Qdrant point id (a UUID derived from the chunk id); the id that extraction
                # edges and the rest of the graph use is the raw one kept in the payload.
                raw_id = hit.payload.get("chunk_id") or hit.chunk_id
                best = found.get(raw_id)
                if best is None or hit.score > best["score"]:
                    found[raw_id] = {
                        "chunk_id": raw_id,
                        "score": hit.score,
                        "pmid": hit.payload.get("pmid") or None,
                        "text": hit.text,
                        "tier": 1 if raw_id in cand.signals.lit_chunk_ids else 2,
                    }
        cand.evidence = sorted(found.values(), key=lambda e: (e["tier"], -e["score"]))[:per_candidate]


def run_funnel(
    drug_id: str,
    drug_label: str,
    reader,
    store,
    settings: Settings,
    *,
    mask_known: bool = False,
) -> FunnelResult:
    audit: dict = {"drug_id": drug_id, "mask_known": mask_known}
    exclude = ["clinical_trial"] if mask_known else None

    try:
        graph = graph_first(reader, drug_id)
    except Exception as exc:
        logger.exception("Graph-first generation failed")
        audit["error"] = f"graph read failed: {type(exc).__name__}: {exc}"
        return FunnelResult(audit=audit)
    audit["graph_candidates"] = len(graph)

    vector: dict[str, Candidate] = {}
    audit["vector_skipped"] = False
    if store is not None:
        try:
            vector = vector_first(
                store, reader, drug_label, k=settings.funnel_vector_k, rrf_k=settings.funnel_rrf_k, exclude_types=exclude
            )
        except Exception as exc:
            logger.exception("Vector-first generation failed; continuing with graph-first candidates")
            audit["vector_skipped"] = f"{type(exc).__name__}: {exc}"
    else:
        audit["vector_skipped"] = "no vector store"
    audit["vector_candidates"] = len(vector)

    pool, dropped = fuse(graph, vector, rrf_k=settings.funnel_rrf_k, pool=settings.funnel_candidate_pool, mask_known=mask_known,
                         graph_key=lambda c: rank_key(c, mask_known=mask_known))
    audit["pool"] = len(pool)
    audit["dropped_by_cap"] = dropped

    for c in pool:
        classify(c, mask_known=mask_known)
    ordered = sorted(pool, key=lambda c: rank_key(c, mask_known=mask_known))

    links, parent_of = reader.get_concept_links([c.representative_id for c in ordered])
    groups = group_candidates(ordered, links, parent_of, tier_of=lambda c: rank_key(c, mask_known=mask_known))
    audit["groups_formed"] = sum(1 for g in groups if len(g.disease_ids) > 1)
    audit["largest_group"] = max((len(g.disease_ids) for g in groups), default=0)

    if mask_known:
        before = len(groups)
        groups = [g for g in groups if not g.signals.known]
        audit["masked_groups_removed"] = before - len(groups)

    for g in groups:
        classify(g, mask_known=mask_known)
    groups.sort(key=lambda c: rank_key(c, mask_known=mask_known))

    short, fillers_used = build_short_list(groups, shortlist_n=settings.funnel_shortlist_n, final_n=settings.agent_final_n)
    if store is not None and short:
        attach_evidence(
            short, store, drug_id, drug_label,
            per_candidate=settings.funnel_evidence_per_candidate, exclude_types=exclude,
        )

    audit["candidates"] = len(groups)
    audit["tiers"] = dict(sorted(Counter(g.tier for g in groups).items()))
    audit["flags"] = dict(sorted(Counter(f for g in groups for f in g.flags).items()))
    audit["independent_signals"] = dict(sorted(Counter(n_independent(g.signals, mask_known=mask_known) for g in groups).items()))
    audit["short_list"] = len(short)
    audit["fillers_used"] = fillers_used
    return FunnelResult(pool=groups, short_list=short, audit=audit)

"""The funnel engine (sbd/feature-judge-selection): retrieval funnel -> pointwise judge -> citation check -> top 10.

Runs alongside the shipped agent (``src/agents/pipeline.py``), which is untouched. Output is the stable
``DrugDiseasePrediction`` contract with additive optional fields.
"""

from __future__ import annotations

import asyncio
import logging
from collections import Counter
from dataclasses import dataclass, field

from src.agents.judge import Judgment, JudgePacket, build_packet, check_judgment, judge_candidates, judge_listwise
from src.agents.selection import known_status, select, to_association
from src.config.settings import Settings
from src.retrieval.funnel import FunnelResult, run_funnel
from src.retrieval.pathway_tools import TargetPath, find_target_paths
from src.schemas.prediction import DrugDiseasePrediction

logger = logging.getLogger(__name__)


def mmr_order(ranks: dict[str, int], vectors: dict[str, list[float]], lam: float) -> dict[str, int]:
    """Maximal marginal relevance re-order (Carbonell & Goldstein 1998).

    relevance = 1 - (rank - 1) / n (from the fused rank); redundancy = max cosine similarity to items already placed.
    Candidates without an embedding get redundancy 0. Pure function; returns new ranks 1..n.
    """
    import math

    order = sorted(ranks, key=ranks.get)
    n = len(order)
    if n < 2:
        return dict(ranks)

    def unit(v):
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    unitv = {d: unit(vectors[d]) for d in order if d in vectors}
    rel = {d: 1.0 - i / n for i, d in enumerate(order)}
    placed: list[str] = []
    remaining = list(order)
    while remaining:
        def mmr(d: str) -> float:
            sims = [sum(a * b for a, b in zip(unitv[d], unitv[p])) for p in placed if d in unitv and p in unitv]
            return lam * rel[d] - (1 - lam) * (max(sims) if sims else 0.0)
        best = max(remaining, key=lambda d: (mmr(d), -ranks[d]))
        placed.append(best)
        remaining.remove(best)
    return {d: i for i, d in enumerate(placed, 1)}


@dataclass
class CitationReport:
    cited_chunk_ids: int = 0
    valid_chunk_ids: int = 0
    cited_edge_ids: int = 0
    valid_edge_ids: int = 0          # shown to the judge
    verified_edge_ids: int = 0       # and still resolving to a real Neo4j edge
    answers: int = 0
    answers_with_valid_citation: int = 0

    @property
    def evidence_support(self) -> float | None:
        return self.answers_with_valid_citation / self.answers if self.answers else None


@dataclass
class FunnelAnswer:
    prediction: DrugDiseasePrediction
    funnel: FunnelResult
    judgments: dict[str, Judgment | None] = field(default_factory=dict)
    check: CitationReport = field(default_factory=CitationReport)
    audit: dict = field(default_factory=dict)
    excluded: list[dict] = field(default_factory=list)
    target_paths: dict[str, list[TargetPath]] = field(default_factory=dict)  # answer disease id -> Drug->Target->Disease paths


def _edge_exists(reader, edge_id: str) -> bool:
    parts = edge_id.split("|")
    if len(parts) < 4:
        return False
    return reader.edge_exists(parts[0], parts[1], parts[2], parts[3] or None)


async def run_funnel_agent(
    drug_name: str,
    *,
    settings: Settings,
    graph_reader,
    vector_store,
    mask_known: bool = False,
    model=None,
    judge_mode: str = "pointwise",
) -> FunnelAnswer:
    """``model`` is a PydanticAI model id (``openai:gpt-4.1``) or a model object; default ``openai:<model_gpt_4_1>``."""
    model = model or f"openai:{settings.model_gpt_4_1}"
    if judge_mode not in ("pointwise", "listwise"):
        raise ValueError(f"judge_mode must be 'pointwise' or 'listwise', got {judge_mode!r}")
    audit: dict = {"judge_mode": judge_mode, "mask_known": mask_known, "model": model if isinstance(model, str) else type(model).__name__}

    resolved = await asyncio.to_thread(graph_reader.resolve_drug, drug_name)
    if not resolved:
        raise ValueError(f"Drug '{drug_name}' not found in Neo4j; ingest it first (src.graph.push_hybrid).")
    drug_id, drug_label = resolved["id"], resolved["label"]

    funnel = await asyncio.to_thread(
        run_funnel, drug_id, drug_label, graph_reader, vector_store, settings, mask_known=mask_known
    )
    audit["funnel"] = funnel.audit
    short = funnel.short_list

    # Labels for target symbols and chain entities, in one read.
    wanted: list[str] = [drug_id]
    for c in short:
        wanted += c.disease_ids + c.signals.targets
    labels = await asyncio.to_thread(graph_reader.get_node_labels, wanted)

    packets: dict[str, JudgePacket] = {}
    for c in short:
        status = known_status(c, mask_known=mask_known)
        packets[c.representative_id] = build_packet(
            drug_label, c, status, labels,
            chunk_chars=settings.judge_listwise_chunk_chars if judge_mode == "listwise" else settings.judge_chunk_chars,
            max_mech_edges=6 if judge_mode == "listwise" else 12,
        )

    ranks: dict[str, int] | None = None
    if judge_mode == "listwise":
        lw = await judge_listwise(packets, model=model)
        raw, ranks = dict(lw.judgments), dict(lw.ranks)
        missing = [did for did, j in raw.items() if j is None]
        if missing:
            # The model skipped some candidates: judge each one on its own, rank them after the listwise items in
            # evidence-score order (the short list order); rank fusion below then lets strong ones compete.
            back = await judge_candidates({d: packets[d] for d in missing}, model=model, concurrency=settings.judge_concurrency)
            next_rank = len(ranks) + 1
            for did in missing:
                raw[did] = back.get(did)
                if raw[did] is not None:
                    ranks[did] = next_rank
                    next_rank += 1
            audit["listwise_backfilled"] = sum(1 for d in missing if raw[d] is not None)
        audit.update(listwise_ignored=lw.ignored, listwise_missing=lw.missing, listwise_prompt_chars=lw.prompt_chars, listwise_ignored_keys=lw.ignored_keys[:10],
                     listwise_failed=lw.failed)
    else:
        raw = await judge_candidates(packets, model=model, concurrency=settings.judge_concurrency)
    judgments: dict[str, Judgment | None] = {}
    drops: Counter = Counter()
    for did, j in raw.items():
        if j is None:
            judgments[did] = None
            continue
        cleaned, d = check_judgment(j, packets[did])
        judgments[did] = cleaned
        drops.update(d)
    audit["judged"] = sum(1 for j in raw.values() if j is not None)
    audit["judge_failed"] = sum(1 for j in raw.values() if j is None)
    audit["verdicts"] = dict(Counter(j.verdict for j in judgments.values() if j is not None))
    audit["citation_drops"] = dict(drops)

    if ranks is not None and settings.funnel_rank_fusion_k > 0:
        # Reciprocal-rank fusion of the listwise judge's rank with the deterministic evidence-score rank (the short list
        # is already in score order). Damps run-to-run variance in the model's ordering (sbd/feature-literature-relation-layer F6).
        k = settings.funnel_rank_fusion_k
        score_rank = {c.representative_id: i for i, c in enumerate(short, 1)}
        fused = {did: 1.0 / (k + r) + 1.0 / (k + score_rank.get(did, len(short) + 1)) for did, r in ranks.items()}
        audit["judge_ranks"] = {packets[d].label: r for d, r in sorted(ranks.items(), key=lambda kv: kv[1])}
        ranks = {did: i for i, did in enumerate(sorted(fused, key=lambda d: (-fused[d], score_rank.get(d, 10**9))), 1)}
        audit["rank_fusion_k"] = k

    lam = settings.agent_mmr_lambda
    if ranks is not None and lam < 1.0 and hasattr(graph_reader, "get_disease_embeddings"):
        vecs = await asyncio.to_thread(graph_reader.get_disease_embeddings, list(ranks))
        before = sorted(ranks, key=ranks.get)
        ranks = mmr_order(ranks, vecs, lam)
        moved = {packets[d].label: (before.index(d) + 1, r) for d, r in ranks.items() if before.index(d) + 1 != r and r <= 15}
        audit["mmr"] = {"lambda": lam, "embedded": len(vecs), "moved_in_top15 (from, to)": moved}

    selection = select(
        short, judgments, final_n=settings.agent_final_n, known_cap=settings.agent_known_cap, mask_known=mask_known, ranks=ranks,
        known_head=settings.agent_known_head,
    )
    audit["selected"] = len(selection.selected)
    if ranks is not None:
        audit["model_ranks"] = {packets[d].label: r for d, r in sorted(ranks.items(), key=lambda kv: kv[1])}
    audit["known_cap"] = settings.agent_known_cap
    audit["known_head"] = f"{selection.known_head_filled}/{settings.agent_known_head}"
    audit["known_cap_relaxed"] = selection.known_cap_relaxed
    if selection.adverse_weak_demoted:
        audit["adverse_weak_demoted"] = selection.adverse_weak_demoted
    if selection.reason_below_final_n:
        audit["below_final_n_reason"] = selection.reason_below_final_n
    audit["status_counts"] = dict(Counter(s.status for s in selection.selected))

    associations = [to_association(item, packets[item.cand.representative_id], drug_label, labels) for item in selection.selected]

    # Drug -> target gene -> disease paths for each answer, checked directly in Neo4j (sbd/feature-target-pathway).
    target_paths: dict[str, list[TargetPath]] = {}
    if hasattr(graph_reader, "get_target_path_rows"):
        groups = {item.cand.representative_id: list(item.cand.disease_ids) for item in selection.selected}
        target_paths = await asyncio.to_thread(find_target_paths, graph_reader, drug_id, groups)
        audit["answers_with_target_path"] = f"{sum(1 for v in target_paths.values() if v)}/{len(associations)}"

    # Citation report: ids the judge cited that were shown, and edges that still resolve in Neo4j.
    report = CitationReport(answers=len(associations))
    for item, assoc in zip(selection.selected, associations):
        j = item.judgment
        raw_j = raw.get(item.cand.representative_id)
        if raw_j is not None:
            report.cited_chunk_ids += len(set(raw_j.cited_chunk_ids))
            report.cited_edge_ids += len(set(raw_j.cited_edge_ids))
        report.valid_chunk_ids += len(j.cited_chunk_ids)
        report.valid_edge_ids += len(j.cited_edge_ids)
        for edge_id in j.cited_edge_ids:
            if await asyncio.to_thread(_edge_exists, graph_reader, edge_id):
                report.verified_edge_ids += 1
        if j.cited_chunk_ids or j.cited_edge_ids:
            report.answers_with_valid_citation += 1

    reasoning = (
        f"Generated {funnel.audit.get('candidates', 0)} candidate concepts for {drug_label}, judged {audit['judged']} short-list "
        f"candidates and selected {len(associations)}"
        + (" (known-indication cap relaxed)" if selection.known_cap_relaxed else "")
        + f". Answers by status: {audit['status_counts']}."
    )
    prediction = DrugDiseasePrediction(
        drug_name=drug_label, drug_chembl_id=resolved.get("chembl_id"), associations=associations, reasoning=reasoning
    )
    return FunnelAnswer(
        prediction=prediction, funnel=funnel, judgments=judgments, check=report, audit=audit, excluded=selection.excluded,
        target_paths=target_paths,
    )

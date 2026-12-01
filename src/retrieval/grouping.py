"""One-hop greedy grouping of near-duplicate diseases (sbd/feature-retrieval-funnel F7-F8).

A group's representative absorbs only its direct neighbours (``SIMILAR_TO`` or a direct ``SUBCLASS_OF`` link).
Neighbours of absorbed members are not absorbed. On the aspirin graph, following links transitively joins 22
unrelated diseases through generic ancestors, so connected components are unusable; one hop cannot chain.

Pure functions: no database, no model.
"""

from __future__ import annotations

from typing import Callable

from src.retrieval.candidates import Candidate, Signals


def group_candidates(
    ordered: list[Candidate],
    links: dict[str, set[str]],
    parent_of: dict[str, set[str]],
    tier_of: Callable[[Candidate], tuple],
) -> list[Candidate]:
    """Group ``ordered`` (best first) into one candidate per near-duplicate group, preserving that order.

    ``tier_of`` returns a sort key where smaller is better; it is used to pick each group's representative from
    its members (computed per member, before their signals are merged).
    """
    by_id = {c.representative_id: c for c in ordered}
    assigned: set[str] = set()
    groups: list[Candidate] = []
    for cand in ordered:
        cid = cand.representative_id
        if cid in assigned:
            continue
        members = [cand] + [
            by_id[n] for n in sorted(links.get(cid, ())) if n in by_id and n not in assigned and n != cid
        ]
        assigned.update(m.representative_id for m in members)
        groups.append(_merge_group(members, parent_of, tier_of))
    return groups


def _merge_group(members: list[Candidate], parent_of: dict[str, set[str]], tier_of: Callable[[Candidate], tuple]) -> Candidate:
    if len(members) == 1:
        return members[0]
    ids = {m.representative_id for m in members}

    def pick_key(m: Candidate) -> tuple:
        has_parent_in_group = bool(parent_of.get(m.representative_id, set()) & ids)
        return (tier_of(m)[0], 0 if has_parent_in_group else 1, -len(m.signals.lit_pmids), m.label)

    rep = min(members, key=pick_key)
    signals: Signals = rep.signals
    for m in members:
        if m is not rep:
            signals = signals.merged_with(m.signals)
    disease_ids = [rep.representative_id] + [m.representative_id for m in members if m is not rep]
    aliases = [m.label for m in members if m is not rep]
    return Candidate(
        representative_id=rep.representative_id,
        label=rep.label,
        disease_ids=disease_ids,
        aliases=aliases,
        signals=signals,
        graph_rank=min((m.graph_rank for m in members if m.graph_rank is not None), default=None),
        vector_rank=min((m.vector_rank for m in members if m.vector_rank is not None), default=None),
        fused=max(m.fused for m in members),
    )

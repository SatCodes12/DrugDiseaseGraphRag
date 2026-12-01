"""Final top-10 selection and mapping to the output contract (sbd/feature-judge-selection).

Pure functions: no model, no database. The judge decides eligibility (supported / weak); the funnel's documented rules
order candidates within a verdict; code, not the model, computes known status and applies the known-indication cap.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.agents.judge import Judgment, JudgePacket
from src.retrieval.candidates import Candidate, has_mined
from src.retrieval.funnel import rank_key as funnel_rank_key
from src.schemas.prediction import EvidenceChain, MechanisticEdge, ScoredAssociation

# Answers that count against the known cap. `investigational` (known indications below approval) and `novel` do not.
KNOWN_CAPPED = {"approved_indication", "literature_reported"}
KNOWN_HEAD_STATUSES = {"approved_indication", "investigational"}
VERDICT_RANK = {"supported": 0, "weak": 1}
_APPROVAL_PHASE = 0.99


def adverse_weak(item: "Selected") -> bool:
    """Judged weak while the graph holds negative evidence (adverse effect, no-effect finding, toxicity annotation).

    Such a candidate is usually an adverse reaction that one mis-read literature edge made look therapeutic (aspirin:
    asthma, from a desensitization review). It sorts after every other eligible candidate and only fills the list when
    nothing else is left.
    """
    s = item.cand.signals
    adverse_lit = "adverse_dominant" in item.cand.flags or s.mined_cause > s.mined_treat
    return item.judgment.verdict == "weak" and (bool(s.neg_edge_ids) or adverse_lit)


def _known_with_evidence(item: "Selected") -> bool:
    """A known indication (approved or investigational) with literature evidence: a positive literature edge or a cited chunk."""
    return (
        item.status in KNOWN_HEAD_STATUSES
        and not item.judge_failed
        and not adverse_weak(item)
        and (bool(item.cand.signals.lit_edge_ids) or has_mined(item.cand.signals) or bool(item.judgment.cited_chunk_ids))
    )


def known_status(cand: Candidate, *, mask_known: bool) -> str:
    s = cand.signals
    if s.known and not mask_known:
        return "approved_indication" if (s.clinical_phase or 0.0) >= _APPROVAL_PHASE else "investigational"
    if s.lit_edge_ids or has_mined(s):
        return "literature_reported"
    return "novel"


def confidence_for(verdict: str, tier: int) -> float:
    """Ordinal mapping, NOT a probability: there is no evaluation data to calibrate against."""
    if verdict == "supported":
        return 0.85 if tier == 1 else 0.70
    return 0.45 if tier == 1 else 0.30


@dataclass
class Selected:
    cand: Candidate
    judgment: Judgment
    status: str
    judge_failed: bool = False


@dataclass
class SelectionResult:
    selected: list[Selected] = field(default_factory=list)
    excluded: list[dict] = field(default_factory=list)
    known_cap_relaxed: bool = False
    reason_below_final_n: str | None = None
    known_head_filled: int = 0
    adverse_weak_demoted: list[str] = field(default_factory=list)


def select(
    cands: list[Candidate],
    judgments: dict[str, Judgment | None],
    *,
    final_n: int,
    known_cap: int,
    mask_known: bool,
    ranks: dict[str, int] | None = None,
    known_head: int = 0,
) -> SelectionResult:
    """``ranks`` (listwise judge): model rank per representative id, 1 = best. When given, it replaces the verdict as the
    primary order key; judge-failed candidates still come last and the funnel rule order breaks ties.

    ``known_head`` > 0 reserves the first slots for known indications (approved or investigational) with literature evidence,
    in the same order as everything else. It is a floor, not a limit: further known indications with evidence stay eligible
    in the remaining slots and are exempt from the known cap, which applies only to other known / literature-reported answers."""
    result = SelectionResult()

    def order_key(x: Selected):
        if ranks is None:
            return (adverse_weak(x), VERDICT_RANK[x.judgment.verdict], x.judge_failed, funnel_rank_key(x.cand, mask_known=mask_known))
        return (adverse_weak(x), x.judge_failed, ranks.get(x.cand.representative_id, 10**9), funnel_rank_key(x.cand, mask_known=mask_known))

    eligible: list[Selected] = []
    for c in cands:
        j = judgments.get(c.representative_id)
        failed = j is None
        if failed:
            j = Judgment(verdict="weak", rationale="not judged", cited_chunk_ids=[], cited_edge_ids=[])
        if j.verdict in ("unsupported", "contraindicated"):
            result.excluded.append({"disease": c.label, "verdict": j.verdict, "rationale": j.rationale})
            continue
        eligible.append(Selected(c, j, known_status(c, mask_known=mask_known), judge_failed=failed))

    eligible.sort(key=order_key)

    taken: list[Selected] = []
    head: list[Selected] = []
    held: list[Selected] = []
    used_ids: set[str] = set()
    n_capped = 0
    if known_head > 0:
        for item in eligible:
            if len(head) >= min(known_head, final_n):
                break
            ids = set(item.cand.disease_ids)
            if _known_with_evidence(item) and not (ids & used_ids):
                head.append(item)
                used_ids |= ids
        taken.extend(head)
    head_keys = {id(x) for x in head}
    for item in eligible:
        if id(item) in head_keys:
            continue
        ids = set(item.cand.disease_ids)
        if ids & used_ids:  # groups are disjoint already; belt and braces against duplicate concepts
            continue
        if len(taken) >= final_n:
            break
        exempt = known_head > 0 and _known_with_evidence(item)  # more known-with-evidence answers than head slots stay in
        if item.status in KNOWN_CAPPED and not exempt and n_capped >= known_cap:
            held.append(item)
            continue
        taken.append(item)
        used_ids |= ids
        n_capped += item.status in KNOWN_CAPPED and not exempt

    if len(taken) < final_n and held:
        result.known_cap_relaxed = True
        for item in held:
            if len(taken) >= final_n:
                break
            if set(item.cand.disease_ids) & used_ids:
                continue
            taken.append(item)
            used_ids |= set(item.cand.disease_ids)
    if len(taken) < final_n:
        result.reason_below_final_n = (
            f"only {len(taken)} candidates were judged supported or weak (unsupported and contraindicated candidates are never used to pad)"
        )
    # Keep the documented order after any relaxation (held candidates were appended at the end).
    tail = sorted((x for x in taken if id(x) not in head_keys), key=order_key)
    result.selected = head + tail
    result.known_head_filled = len(head)
    chosen = {id(x) for x in result.selected}
    result.adverse_weak_demoted = [x.cand.label for x in eligible if adverse_weak(x) and id(x) not in chosen]
    return result


# --------------------------------------------------------------------------- mapping to the output contract


def _parse_edge_id(edge_id: str) -> tuple[str, str, str, str] | None:
    parts = edge_id.split("|")
    return (parts[0], parts[1], parts[2], parts[3] if len(parts) > 3 else "") if len(parts) >= 3 else None


def _name(entity_id: str, labels: dict[str, str]) -> str:
    return labels.get(entity_id) or entity_id.split(":", 1)[-1]


# The output contract's relationship vocabulary has no therapeutic relations. Graph relations outside it are mapped to
# ``associated_with`` explicitly; the real relation is kept in the evidence snippet and in ``graph_edge_id``.
_CONTRACT_RELATIONS = {"binds", "inhibits", "activates", "modulates", "metabolizes", "participates_in", "associated_with", "interacts_with"}


def _contract_relation(rel: str) -> str:
    rel = rel.lower()
    return rel if rel in _CONTRACT_RELATIONS else "associated_with"


def _mechanistic_edge(edge_id: str, labels: dict[str, str], snippet: str, pmid: str | None = None) -> MechanisticEdge | None:
    parsed = _parse_edge_id(edge_id)
    if parsed is None:
        return None
    source, rel, target, _api = parsed
    return MechanisticEdge(
        source_entity=_name(source, labels), target_entity=_name(target, labels), relationship=_contract_relation(rel),
        evidence_snippet=snippet, pmid=pmid, graph_edge_id=edge_id,
    )


def to_association(
    item: Selected, packet: JudgePacket, drug_label: str, labels: dict[str, str]
) -> ScoredAssociation:
    cand, j, s = item.cand, item.judgment, item.cand.signals
    lit_by_id = {e["edge_id"]: e for e in s.lit_edges + s.neg_edges}

    pmids: list[str] = []
    for chunk_id in j.cited_chunk_ids:
        pmid = packet.chunk_pmids.get(chunk_id)
        if pmid and pmid not in pmids:
            pmids.append(pmid)
    for edge_id in j.cited_edge_ids:
        for pmid in packet.edge_pmids.get(edge_id, []):
            if pmid not in pmids:
                pmids.append(pmid)

    chains: list[EvidenceChain] = []
    mech_cited = [e for e in j.cited_edge_ids if e in s.mech_edge_ids]
    for edge_id in j.cited_edge_ids:
        detail = lit_by_id.get(edge_id)
        if detail is not None:
            quote = detail["quotes"][0] if detail["quotes"] else "(no quote stored)"
            edge = _mechanistic_edge(
                edge_id, labels, f"{detail['rel']} ({detail['polarity']}, {detail['strength']}): {quote}",
                pmid=detail["pmids"][0] if detail["pmids"] else None,
            )
            if edge:
                chains.append(EvidenceChain(edges=[edge], summary=f"{drug_label} {detail['rel'].lower()} {cand.label}"))
    for edge_id in j.cited_edge_ids:
        if edge_id in s.mined_edge_ids and "|TREATS|" in edge_id:
            quote = next((q for q in s.mined_quotes if q["edge_id"] == edge_id), None)
            snippet = (f"Text-mined literature (PubTator3): {s.mined_treat} articles report treatment, {s.mined_cause} report "
                       f"causation" + (f'; e.g. "{quote["sentence"]}"' if quote else ""))
            edge = _mechanistic_edge(edge_id, labels, snippet, pmid=quote["pmid"] if quote else None)
            if edge:
                chains.append(EvidenceChain(edges=[edge], summary=f"{drug_label} reported to treat {cand.label} in {s.mined_treat} articles"))
    if item.status in ("approved_indication", "investigational"):
        for edge_id in s.known_edge_ids[:1]:
            edge = _mechanistic_edge(edge_id, labels, f"Recorded drug-disease indication ({item.status}).")
            if edge:
                chains.append(EvidenceChain(edges=[edge], summary=f"{drug_label} is a recorded {item.status.replace('_', ' ')} for {cand.label}"))
    drug_target = [e for e in mech_cited if _parse_edge_id(e) and _parse_edge_id(e)[2].startswith("TARGET:")]
    target_disease = [e for e in mech_cited if _parse_edge_id(e) and _parse_edge_id(e)[0].startswith("TARGET:")]
    for td in target_disease[:2]:
        td_parsed = _parse_edge_id(td)
        dt = next((e for e in drug_target if _parse_edge_id(e)[2] == td_parsed[0]), None)
        edges = []
        if dt:
            e1 = _mechanistic_edge(dt, labels, "Drug-target interaction recorded in the graph.")
            if e1:
                edges.append(e1)
        e2 = _mechanistic_edge(td, labels, "Gene-disease association recorded in the graph.")
        if e2:
            edges.append(e2)
        if edges:
            chains.append(EvidenceChain(edges=edges, summary=f"{drug_label} acts on {_name(td_parsed[0], labels)}, linked to {cand.label}"))

    return ScoredAssociation(
        disease_name=cand.label,
        disease_id=cand.representative_id,
        predicted=j.verdict == "supported",
        confidence=confidence_for(j.verdict, cand.tier or 3),
        evidence_chains=chains,
        justification=j.rationale,
        literature_pmids=pmids,
        known_status=item.status,
        aliases=list(cand.aliases),
        tier=cand.tier,
        flags=sorted(cand.flags | ({"judge_failed"} if item.judge_failed else set()) | ({"adverse_weak"} if adverse_weak(item) else set())),
        verdict=j.verdict,
        cited_chunk_ids=list(j.cited_chunk_ids),
        rationale=j.rationale,
    )

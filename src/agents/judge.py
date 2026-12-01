"""Pointwise LLM judge with verifiable citations (sbd/feature-judge-selection).

Each short-list candidate is judged on its own, using only the evidence shown in its packet. The model cites the
chunk and edge ids it was shown; code then verifies every citation. PMIDs, quotes and edge ids in the final output
come from stored data, never from the model's text, so a citation either checks out or is dropped.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent

from src.retrieval.candidates import Candidate

logger = logging.getLogger(__name__)

MAX_MECH_EDGES_SHOWN = 12

JUDGE_PROMPT = """\
You are a biomedical evidence judge. You are given ONE drug and ONE candidate disease, with the evidence the \
knowledge graph and the literature index hold for that pair. Decide whether the evidence shown supports the drug being \
therapeutically relevant for the disease. Use only the evidence shown; do not rely on memory of the drug or disease.

Verdicts
- supported: the evidence shown directly indicates the drug treats, prevents or benefits the disease.
- weak: some relevant evidence, but indirect, mixed, from a different population or condition, or only partly about \
this disease.
- unsupported: the evidence shown does not address whether the drug helps this disease, or shows no benefit.
- contraindicated: the evidence shown indicates the drug causes or worsens this disease or is contraindicated.

Rules
- A gene-disease or target-disease association alone does NOT show the drug helps; it only shows a gene is linked to \
the disease. Candidates marked MECHANISM ONLY need literature or other direct evidence to be more than weak.
- A KNOWN STATUS of approved_indication or investigational means this use is already recorded; say so in the rationale and \
do not describe it as a discovery.
- TEXT-MINED LITERATURE gives how many PubMed articles (all of PubMed, machine-read by PubTator) report the drug treating and causing the disease, with example sentences. Many treatment reports (tens to thousands) with on-topic sentences are direct evidence of an established therapeutic use; a few reports are weak evidence. Check the sentences: text mining can mislabel a sentence (for example one about bleeding risk, desensitization, or a different drug), and such a sentence does not count. When adverse reports clearly outnumber treatment reports, the disease is most likely an adverse effect of the drug.
- Adverse effects, toxicity annotations and trials showing no benefit lower the verdict. If benefit and no-benefit \
evidence both appear, say so and choose weak unless one clearly dominates.
- Check that a quote really concerns THIS disease and the DRUG. A sentence that mixes several conditions, or is about a \
different drug or a combination, does not support this disease by itself.
- Cite by id exactly as shown: put chunk ids in cited_chunk_ids and edge ids in cited_edge_ids. Never write PMIDs. \
Cite only what you actually relied on.
- key_quote, if given, must be copied verbatim from one cited chunk or one shown quote.
- rationale: one to three plain sentences. No emojis.
"""


class Judgment(BaseModel):
    verdict: Literal["supported", "weak", "unsupported", "contraindicated"]
    mechanism_consistent: bool | None = Field(
        default=None, description="Whether the drug's action is consistent with the disease mechanism; null if the evidence does not say"
    )
    rationale: str = Field(max_length=600)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    cited_edge_ids: list[str] = Field(default_factory=list)
    key_quote: str | None = None


@dataclass
class JudgePacket:
    """Everything the model sees for one candidate, and the sets used to verify what it cites."""

    disease_id: str
    label: str
    text: str
    shown_chunk_ids: set[str] = field(default_factory=set)
    shown_edge_ids: set[str] = field(default_factory=set)
    shown_quotes: list[str] = field(default_factory=list)
    chunk_texts: dict[str, str] = field(default_factory=dict)
    chunk_pmids: dict[str, str] = field(default_factory=dict)
    edge_pmids: dict[str, list[str]] = field(default_factory=dict)


def squash(text: str) -> str:
    """Lower-case and collapse whitespace; used for every verbatim check."""
    return " ".join((text or "").lower().split())


def _symbol(target_id: str, labels: dict[str, str]) -> str:
    return labels.get(target_id) or target_id.split(":", 1)[-1]


def build_packet(
    drug_label: str, cand: Candidate, status: str, labels: dict[str, str], *, chunk_chars: int = 900,
    max_mech_edges: int = MAX_MECH_EDGES_SHOWN,
) -> JudgePacket:
    s = cand.signals
    packet = JudgePacket(disease_id=cand.representative_id, label=cand.label, text="")
    lines: list[str] = [
        f"DRUG: {drug_label}",
        f"CANDIDATE DISEASE: {cand.label}" + (f" (also: {'; '.join(cand.aliases)})" if cand.aliases else ""),
        f"KNOWN STATUS: {status}" + (f" (clinical stage score {s.clinical_phase:.1f})" if s.known and s.clinical_phase is not None else ""),
    ]
    flags = sorted(cand.flags)
    if flags:
        lines.append("FLAGS: " + ", ".join(flags))
    if "mechanism_only" in cand.flags:
        lines.append("NOTE: MECHANISM ONLY - the only support is a gene-disease association; no literature edge or known indication.")
    if "vector_only" in cand.flags:
        lines.append("NOTE: VECTOR ONLY - the disease was found only through text similarity; no graph evidence.")

    lines.append("")
    lines.append("LITERATURE EDGES (relations extracted from PubMed text):")
    if s.lit_edges:
        for e in s.lit_edges:
            packet.shown_edge_ids.add(e["edge_id"])
            packet.edge_pmids[e["edge_id"]] = list(e["pmids"])
            lines.append(f"- [{e['edge_id']}] {e['rel']} polarity={e['polarity']} strength={e['strength']} PMIDs={', '.join(e['pmids']) or 'none'}")
            for q in e["quotes"][:2]:
                packet.shown_quotes.append(q)
                lines.append(f'    quote: "{q}"')
    else:
        lines.append("- none")

    lines.append("")
    lines.append("TEXT-MINED LITERATURE (PubTator3 relations over all of PubMed):")
    if s.mined_treat or s.mined_cause:
        lines.append(f"- articles reporting {drug_label} TREATS this disease: {s.mined_treat}; reporting it CAUSES this disease: {s.mined_cause}")
        for edge_id in s.mined_edge_ids:
            packet.shown_edge_ids.add(edge_id)
            packet.edge_pmids[edge_id] = [q["pmid"] for q in s.mined_quotes if q["edge_id"] == edge_id]
            lines.append(f"- [{edge_id}]")
        for q in s.mined_quotes[:3]:
            packet.shown_quotes.append(q["sentence"])
            lines.append(f'    PMID {q["pmid"]}: "{q["sentence"]}"')
    else:
        lines.append("- none")

    lines.append("")
    lines.append("NEGATIVE EVIDENCE (adverse effects, no-effect findings, toxicity annotations):")
    if s.neg_edges:
        for e in s.neg_edges:
            packet.shown_edge_ids.add(e["edge_id"])
            packet.edge_pmids[e["edge_id"]] = list(e["pmids"])
            lines.append(f"- [{e['edge_id']}] {e['rel']} polarity={e['polarity']} strength={e['strength']} PMIDs={', '.join(e['pmids']) or 'none'}")
            for q in e["quotes"][:2]:
                packet.shown_quotes.append(q)
                lines.append(f'    quote: "{q}"')
    else:
        lines.append("- none")

    lines.append("")
    lines.append("KNOWN INDICATION EDGES:")
    if s.known_edge_ids:
        for edge_id in s.known_edge_ids:
            packet.shown_edge_ids.add(edge_id)
            lines.append(f"- [{edge_id}] recorded drug-disease indication")
    else:
        lines.append("- none")

    lines.append("")
    lines.append("MECHANISM (graph): drug -> target -> disease")
    if s.targets:
        symbols = ", ".join(_symbol(t, labels) for t in s.targets[:10])
        lines.append(f"- targets ({len(s.targets)}): {symbols}; gene-disease sources: {', '.join(s.gd_sources) or 'none'}")
        for edge_id in s.mech_edge_ids[:max_mech_edges]:
            packet.shown_edge_ids.add(edge_id)
            lines.append(f"- [{edge_id}]")
    else:
        lines.append("- none")

    lines.append("")
    lines.append("RETRIEVED CHUNKS (tier 1 = text an extracted literature edge was taken from; tier 2 = text tagged with this disease):")
    if cand.evidence:
        for ev in cand.evidence:
            chunk_id = ev["chunk_id"]
            packet.shown_chunk_ids.add(chunk_id)
            packet.chunk_pmids[chunk_id] = ev.get("pmid") or ""
            body = (ev["text"] or "")[:chunk_chars]
            packet.chunk_texts[chunk_id] = body
            lines.append(f"- [{chunk_id}] tier={ev['tier']} PMID={ev.get('pmid') or 'none'}\n  {body}")
    else:
        lines.append("- none retrieved")

    packet.text = "\n".join(lines)
    return packet


async def judge_candidates(
    packets: dict[str, JudgePacket], *, model, concurrency: int = 5
) -> dict[str, Judgment | None]:
    """One independent call per packet. ``model`` is a PydanticAI model id (``openai:gpt-4.1``) or model object.

    A call that fails after its retry yields ``None`` for that candidate; it never raises and never blocks the others.
    """
    agent: Agent[None, Judgment] = Agent(model=model, output_type=Judgment, instructions=JUDGE_PROMPT, retries=1)
    sem = asyncio.Semaphore(max(1, concurrency))
    out: dict[str, Judgment | None] = {}

    async def one(disease_id: str, packet: JudgePacket) -> None:
        async with sem:
            try:
                out[disease_id] = (await agent.run(packet.text)).output
            except Exception:
                logger.exception("Judge failed for %s", packet.label)
                out[disease_id] = None

    await asyncio.gather(*(one(did, p) for did, p in packets.items()))
    return out


LISTWISE_PROMPT = JUDGE_PROMPT.replace(
    "You are given ONE drug and ONE candidate disease, with the evidence the knowledge graph and the literature index hold "
    "for that pair.",
    "You are given ONE drug and a list of candidate diseases, each with the evidence the knowledge graph and the literature "
    "index hold for that pair.",
) + """
Listwise rules (several candidates are shown, each under a header "=== CANDIDATE C<n> (<disease id>) ===")
- Return exactly one item per candidate. Put its short key from the header (for example "C7") in disease_id. Do not \
invent keys and do not skip candidates.
- First decide each candidate's verdict from its OWN evidence only; evidence under another candidate's header never counts \
for it, and neither do that candidate's chunk or edge ids.
- Then give every candidate a distinct integer rank, 1 = the strongest case that the drug is therapeutically relevant. \
Compare candidates with each other: direct literature (several PMIDs, clear quotes) outranks a bare known-indication record, \
which outranks a mechanism-only link. Among candidates with literature, an established use reported in many articles outranks one reported in a handful. A specific disease outranks a broad category (for example "neoplasms", "cardiovascular diseases") when both have similar evidence. A candidate whose evidence mixes benefit and no-benefit findings ranks by which \
dominates, not by position in the list.
- Candidates are listed in a retrieval order that carries no meaning for your ranking.
- A known indication with no retrieved evidence is supported only by its recorded status; say so, and do not rank it above \
candidates with direct literature.
"""


class ListItem(Judgment):
    disease_id: str
    rank: int = Field(ge=1)


class ListwiseOutput(BaseModel):
    items: list[ListItem]


@dataclass
class ListwiseResult:
    judgments: dict[str, Judgment | None] = field(default_factory=dict)
    ranks: dict[str, int] = field(default_factory=dict)
    ignored: int = 0       # items whose id was not in the prompt, plus duplicate ids
    missing: int = 0       # candidates the model did not return
    prompt_chars: int = 0
    failed: bool = False   # the single call failed after its retry
    ignored_keys: list[str] = field(default_factory=list)


def build_listwise_prompt(packets: dict[str, JudgePacket]) -> str:
    parts = [f"There are {len(packets)} candidates, C1 to C{len(packets)}. Return exactly {len(packets)} items, one per "
             f"candidate, each with a distinct rank from 1 to {len(packets)}. Keep each rationale to one or two sentences."]
    for n, (did, p) in enumerate(packets.items(), 1):
        parts.append(f"=== CANDIDATE C{n} ({did}) ===\n{p.text}")
    return "\n\n".join(parts)


def _resolve_key(key: str, packets: dict[str, JudgePacket], by_short: dict[str, str]) -> str | None:
    """Model's key -> disease id. Accepts the short key ("C7", "c7", "7") or the exact disease id."""
    k = (key or "").strip()
    if k in packets:
        return k
    short = k.upper().removeprefix("CANDIDATE").strip()
    short = short if short.startswith("C") else f"C{short}"
    return by_short.get(short)


async def judge_listwise(packets: dict[str, JudgePacket], *, model) -> ListwiseResult:
    """One call for the whole short list. Never raises: a failed call yields ``None`` for every candidate."""
    prompt = build_listwise_prompt(packets)
    result = ListwiseResult(prompt_chars=len(prompt), judgments={did: None for did in packets})
    agent: Agent[None, ListwiseOutput] = Agent(model=model, output_type=ListwiseOutput, instructions=LISTWISE_PROMPT, retries=1)
    try:
        output = (await agent.run(prompt)).output
    except Exception:
        logger.exception("Listwise judge failed")
        result.failed = True
        result.missing = len(packets)
        return result

    order = {did: i for i, did in enumerate(packets)}
    by_short = {f"C{n}": did for n, did in enumerate(packets, 1)}
    seen: dict[str, ListItem] = {}
    for item in output.items:
        did = _resolve_key(item.disease_id, packets, by_short)
        if did is None or did in seen:
            result.ignored += 1
            result.ignored_keys.append(item.disease_id)
            continue
        seen[did] = item
    result.missing = len(packets) - len(seen)
    # Renumber by (model rank, prompt order) so duplicate ranks and gaps do not matter.
    for new_rank, did in enumerate(sorted(seen, key=lambda d: (seen[d].rank, order[d])), 1):
        result.ranks[did] = new_rank
        item = seen[did]
        result.judgments[did] = Judgment(**item.model_dump(exclude={"disease_id", "rank"}))
    return result


def check_judgment(j: Judgment, packet: JudgePacket) -> tuple[Judgment, dict]:
    """Deterministic citation check. Returns the cleaned judgment and drop counts; never calls a model.

    * cited chunk and edge ids must be ids this candidate's packet showed;
    * key_quote must be a verbatim span (case/whitespace-insensitive) of a cited chunk or a shown stored quote;
    * a ``supported`` verdict with no valid citation left is downgraded to ``weak``.
    """
    chunks = [c for c in dict.fromkeys(j.cited_chunk_ids) if c in packet.shown_chunk_ids]
    edges = [e for e in dict.fromkeys(j.cited_edge_ids) if e in packet.shown_edge_ids]
    drops = {
        "dropped_chunk_ids": len(set(j.cited_chunk_ids)) - len(chunks),
        "dropped_edge_ids": len(set(j.cited_edge_ids)) - len(edges),
        "dropped_quote": 0,
        "downgraded": 0,
    }
    quote = j.key_quote
    if quote:
        q = squash(quote)
        sources = [squash(packet.chunk_texts.get(c, "")) for c in chunks] + [squash(x) for x in packet.shown_quotes]
        if not q or not any(q in src for src in sources):
            quote = None
            drops["dropped_quote"] = 1
    verdict = j.verdict
    if verdict == "supported" and not chunks and not edges:
        verdict = "weak"
        drops["downgraded"] = 1
    return j.model_copy(update={"cited_chunk_ids": chunks, "cited_edge_ids": edges, "key_quote": quote, "verdict": verdict}), drops

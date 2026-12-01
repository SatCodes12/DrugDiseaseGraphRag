"""Offline checks for the judge, selection and funnel engine.

    uv run python -m scripts.check_judge_selection

No network, database or API key: judgments are canned or produced by a fake PydanticAI model. Exits non-zero on the first
failed check. (See sbd/feature-judge-selection/lld.md.)
"""

from __future__ import annotations

import asyncio
import re

from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from scripts.check_retrieval_funnel import DRUG, SIGNALS, Reader, Store
from src.agents.funnel_agent import run_funnel_agent
from src.agents.judge import Judgment, build_packet, check_judgment, judge_candidates, squash
from src.agents.selection import KNOWN_CAPPED, confidence_for, known_status, select, to_association
from src.config.settings import Settings
from src.retrieval.candidates import Candidate, Signals
from src.retrieval.funnel import classify
from src.schemas.prediction import DrugDiseasePrediction


def check(cond: bool, label: str) -> None:
    print(("PASS  " if cond else "FAIL  ") + label)
    if not cond:
        raise SystemExit(1)


def cand(name, *, known=None, lit=False, targets=0, tier=None, flags=None, pmids=("p1",), evidence=True) -> Candidate:
    did = f"DISEASE:{name}"
    s = Signals()
    if known is not None:
        s.known, s.clinical_phase = True, known
        s.known_edge_ids = [f"{DRUG}|INDICATED_FOR|{did}|opentargets"]
    if lit:
        e = {"edge_id": f"{DRUG}|PREVENTS|{did}|llm_extract", "rel": "PREVENTS", "polarity": "positive", "strength": "high",
             "pmids": list(pmids), "chunk_ids": [f"raw-{name}"], "quotes": [f"Aspirin reduced {name} risk."]}
        s.lit_edges, s.lit_edge_ids, s.lit_pmids, s.quotes = [e], [e["edge_id"]], list(pmids), list(e["quotes"])
        s.lit_chunk_ids, s.lit_strength = [f"raw-{name}"], "high"
    if targets:
        s.targets = [f"TARGET:T{i}" for i in range(targets)]
        s.mech_edge_ids = [f"{DRUG}|INHIBITS|TARGET:T0|chembl", f"TARGET:T0|ASSOCIATED_WITH|{did}|disgenet"]
        s.gd_sources = ["disgenet"]
    c = Candidate(representative_id=did, label=name, disease_ids=[did], signals=s)
    classify(c)
    if tier is not None:
        c.tier = tier
    if flags:
        c.flags |= set(flags)
    if evidence:
        c.evidence = [{"chunk_id": f"raw-{name}", "tier": 1 if lit else 2, "pmid": pmids[0], "score": 0.5,
                       "text": f"Aspirin reduced {name} risk. " + "filler " * 300}]
    return c


def J(verdict="supported", chunks=(), edges=(), quote=None, rationale="Because the evidence says so.") -> Judgment:
    return Judgment(verdict=verdict, rationale=rationale, cited_chunk_ids=list(chunks), cited_edge_ids=list(edges), key_quote=quote)


async def main() -> None:
    # -- known status and confidence --------------------------------------------------------------
    check(known_status(cand("a", known=1.0), mask_known=False) == "approved_indication", "phase 1.0 is an approved indication")
    check(known_status(cand("b", known=0.8), mask_known=False) == "investigational", "phase below approval is investigational")
    check(known_status(cand("c", lit=True), mask_known=False) == "literature_reported", "literature without a known indication is literature_reported")
    check(known_status(cand("d", targets=1), mask_known=False) == "novel", "mechanism-only is novel")
    check(known_status(cand("e", known=1.0, lit=True), mask_known=True) == "literature_reported", "mask mode ignores the known indication")
    check(KNOWN_CAPPED == {"approved_indication", "literature_reported"}, "investigational and novel are not capped")
    check((confidence_for("supported", 1), confidence_for("supported", 2), confidence_for("weak", 1), confidence_for("weak", 3)) == (0.85, 0.70, 0.45, 0.30),
          "confidence mapping constants")

    # -- packet ----------------------------------------------------------------------------------
    labels = {"TARGET:T0": "PTGS2"}
    mo = cand("melanoma", targets=1, flags=None)
    pk = build_packet("drugx", mo, "novel", labels, chunk_chars=100)
    check("MECHANISM ONLY" in pk.text and "PTGS2" in pk.text, "a mechanism-only packet says so and shows target symbols")
    check(len(pk.chunk_texts["raw-melanoma"]) == 100 and "filler" in pk.text, "chunk text is truncated to judge_chunk_chars")
    lc = cand("MI", known=1.0, lit=True, targets=1)
    pk2 = build_packet("drugx", lc, "approved_indication", labels)
    check(all(e in pk2.shown_edge_ids for e in lc.signals.lit_edge_ids + lc.signals.known_edge_ids + lc.signals.mech_edge_ids),
          "every edge id in the packet is registered as shown")
    check("raw-MI" in pk2.shown_chunk_ids and pk2.chunk_pmids["raw-MI"] == "p1" and pk2.edge_pmids[lc.signals.lit_edge_ids[0]] == ["p1"],
          "chunk and edge PMIDs are recorded from stored data")
    check("approved_indication" in pk2.text and "do not describe it as a discovery" not in pk2.text, "known status is shown to the judge")

    # -- citation check ----------------------------------------------------------------------------
    real_edge, real_chunk = lc.signals.lit_edge_ids[0], "raw-MI"
    j, drops = check_judgment(J("supported", chunks=[real_chunk, "bogus-chunk"], edges=[real_edge, "bogus|REL|x|y"],
                                quote="aspirin  REDUCED MI risk."), pk2)
    check(j.cited_chunk_ids == [real_chunk] and j.cited_edge_ids == [real_edge], "unseen chunk and edge ids are dropped")
    check(drops["dropped_chunk_ids"] == 1 and drops["dropped_edge_ids"] == 1, "drop counts are reported")
    check(j.key_quote is not None, "a quote matching a cited chunk (case and whitespace insensitive) is kept")
    j2, d2 = check_judgment(J("supported", chunks=[real_chunk], quote="Aspirin cures everything."), pk2)
    check(j2.key_quote is None and d2["dropped_quote"] == 1, "a quote that is not a verbatim span is dropped")
    j3, d3 = check_judgment(J("supported", chunks=["bogus"], edges=["bogus"]), pk2)
    check(j3.verdict == "weak" and d3["downgraded"] == 1, "supported with no valid citation left is downgraded to weak")
    j4, _ = check_judgment(J("unsupported", chunks=[]), pk2)
    check(j4.verdict == "unsupported", "other verdicts are not changed by the citation check")
    check(squash("A  B\nc") == "a b c", "squash normalizes case and whitespace")

    # -- selection ---------------------------------------------------------------------------------
    cs = [cand(f"approved{i}", known=1.0) for i in range(7)]
    cs += [cand(f"lit{i}", lit=True) for i in range(3)]
    cs += [cand(f"inv{i}", known=0.6) for i in range(2)]
    cs += [cand(f"novel{i}", targets=1) for i in range(4)]
    allsup = {c.representative_id: J("supported", chunks=[f"raw-{c.label}"] if c.signals.lit_edge_ids else []) for c in cs}
    sel = select(cs, allsup, final_n=10, known_cap=5, mask_known=False)
    statuses = [x.status for x in sel.selected]
    check(len(sel.selected) == 10, "exactly final_n answers when enough are eligible")
    check(sum(s in KNOWN_CAPPED for s in statuses) <= 5 and not sel.known_cap_relaxed, "the known cap holds when enough other candidates exist")
    check(statuses.count("investigational") == 2 and statuses.count("novel") >= 1, "investigational and novel candidates are not capped")
    few = [cand(f"approved{i}", known=1.0) for i in range(8)] + [cand("novel0", targets=1)]
    sel2 = select(few, {c.representative_id: J("supported") for c in few}, final_n=10, known_cap=5, mask_known=False)
    check(len(sel2.selected) == 9 and sel2.known_cap_relaxed, "the cap relaxes (and says so) rather than shrinking the list")
    mixed = {c.representative_id: (J("unsupported") if c.label == "novel0" else J("supported")) for c in few}
    sel3 = select(few, mixed, final_n=10, known_cap=5, mask_known=False)
    check(len(sel3.selected) == 8 and sel3.reason_below_final_n and any(e["verdict"] == "unsupported" for e in sel3.excluded),
          "unsupported candidates are excluded, listed, and never used to pad")
    contra = select([cand("x", lit=True)], {"DISEASE:x": J("contraindicated")}, final_n=10, known_cap=5, mask_known=False)
    check(contra.selected == [] and contra.excluded[0]["verdict"] == "contraindicated", "contraindicated candidates are excluded")
    order_in = [cand("w", targets=1), cand("s", lit=True, known=1.0)]
    sel4 = select(order_in, {"DISEASE:w": J("supported"), "DISEASE:s": J("weak")}, final_n=10, known_cap=5, mask_known=False)
    check([x.cand.label for x in sel4.selected] == ["w", "s"], "a supported verdict ranks above a weak one regardless of funnel tier")
    jf = select([cand("ok", lit=True), cand("fail", lit=True)], {"DISEASE:ok": J("weak"), "DISEASE:fail": None},
                final_n=10, known_cap=5, mask_known=False)
    check([x.cand.label for x in jf.selected] == ["ok", "fail"] and jf.selected[1].judge_failed, "a failed judgment is weak, flagged, and sorts after judged weak ones")
    sup_fail = select([cand("ok", lit=True), cand("fail", lit=True)], {"DISEASE:ok": J("supported"), "DISEASE:fail": None},
                      final_n=10, known_cap=5, mask_known=False)
    check(sup_fail.selected[0].cand.label == "ok", "a failed judgment never outranks a supported one")
    dup = cand("dup", lit=True)
    dup2 = cand("dup2", lit=True)
    dup2.disease_ids = list(dup.disease_ids)
    sel5 = select([dup, dup2], {dup.representative_id: J("supported"), dup2.representative_id: J("supported")}, final_n=10, known_cap=5, mask_known=False)
    check(len(sel5.selected) == 1, "two answers sharing a disease id are never both selected")

    # -- mapping to the output contract -----------------------------------------------------------
    item = select([lc], {lc.representative_id: j}, final_n=10, known_cap=5, mask_known=False).selected[0]
    assoc = to_association(item, pk2, "drugx", {**labels, DRUG: "drugx", "DISEASE:MI": "MI"})
    check(assoc.literature_pmids == ["p1"], "PMIDs come from valid cited chunks and edges")
    j_pmid = J("supported", chunks=[real_chunk], rationale="See PMID 99999999 for details.")
    assoc_p = to_association(select([lc], {lc.representative_id: j_pmid}, final_n=10, known_cap=5, mask_known=False).selected[0], pk2, "drugx", labels)
    check("99999999" not in assoc_p.literature_pmids, "a PMID written by the model is never copied into the output")
    check(any(e.graph_edge_id == real_edge for ch in assoc.evidence_chains for e in ch.edges), "chains carry the real cited graph edge id")
    check(any("INDICATED_FOR" in (e.graph_edge_id or "") for ch in assoc.evidence_chains for e in ch.edges), "a known indication adds its recorded edge")
    check(assoc.known_status == "approved_indication" and assoc.verdict == "supported" and assoc.predicted and assoc.confidence == 0.85,
          "additive fields and ordinal confidence are filled")
    DrugDiseasePrediction(drug_name="drugx", associations=[assoc], reasoning="r")
    check(True, "the association validates under the stable DrugDiseasePrediction contract")

    # -- the real judge wiring, with a fake model ------------------------------------------------
    def fake(messages, info: AgentInfo):
        prompt = "\n".join(str(getattr(p, "content", "")) for m in messages for p in m.parts)
        if "CANDIDATE DISEASE: boom" in prompt:
            raise RuntimeError("model down")
        ids = re.findall(r"^- \[([^\]]+)\]", prompt, flags=re.M)
        chunk = next((i for i in ids if "|" not in i), None)
        edge = next((i for i in ids if "|" in i), None)
        verdict = "unsupported" if "CANDIDATE DISEASE: nope" in prompt else "supported"
        args = {"verdict": verdict, "rationale": "ok", "cited_chunk_ids": [c for c in (chunk, "bogus-chunk") if c],
                "cited_edge_ids": [e for e in (edge, "bogus|REL|x|y") if e], "key_quote": None}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])

    packets = {c.representative_id: build_packet("drugx", c, "novel", {}) for c in (cand("fine", lit=True), cand("boom", lit=True), cand("nope", lit=True))}
    out = await judge_candidates(packets, model=FunctionModel(fake), concurrency=2)
    check(out["DISEASE:fine"] is not None and out["DISEASE:fine"].verdict == "supported", "the real Agent returns a validated Judgment")
    check(out["DISEASE:boom"] is None and out["DISEASE:nope"].verdict == "unsupported", "one failing call yields None and does not stop the others")
    cleaned, dr = check_judgment(out["DISEASE:fine"], packets["DISEASE:fine"])
    check(dr["dropped_chunk_ids"] == 1 and dr["dropped_edge_ids"] == 1, "citations the fake model invented are dropped by the check")

    # -- end to end with stub reader and store ----------------------------------------------------
    class AgentReader(Reader):
        def resolve_drug(self, name):
            return {"id": DRUG, "label": "drugx", "chembl_id": "CHEMBLX"}

        def get_node_labels(self, ids):
            return {i: i.split(":", 1)[-1] for i in ids}

        def edge_exists(self, source, rel, target, api):
            return "gone" not in source

    settings = Settings(agent_final_n=10, agent_known_cap=5, funnel_shortlist_n=30)
    answer = await run_funnel_agent("drugx", settings=settings, graph_reader=AgentReader(), vector_store=Store(), model=FunctionModel(fake))
    pred = answer.prediction
    check(1 <= len(pred.associations) <= 10, "the engine returns at most final_n answers")
    names = [a.disease_name for a in pred.associations]
    check("hemorrhage" not in names, "adverse_only candidates never reach the judge or the answer")
    check(all(a.known_status for a in pred.associations) and all(a.verdict in ("supported", "weak") for a in pred.associations),
          "every answer carries a known status and a supported/weak verdict")
    check(sum(a.known_status in KNOWN_CAPPED for a in pred.associations) <= 5 or answer.audit["known_cap_relaxed"], "the known cap holds or its relaxation is reported")
    check(answer.audit["citation_drops"]["dropped_chunk_ids"] > 0, "the audit counts dropped citations")
    check(answer.check.valid_chunk_ids <= answer.check.cited_chunk_ids and answer.check.evidence_support is not None, "citation report is consistent")
    check(all(set(a.cited_chunk_ids) <= {c for cd in answer.funnel.short_list for c in [e["chunk_id"] for e in cd.evidence]} for a in pred.associations),
          "every cited chunk id in the output was retrieved for the short list")
    DrugDiseasePrediction.model_validate(pred.model_dump())
    check(True, "the full prediction round-trips through the contract model")

    boom = dict(SIGNALS)
    from scripts.check_retrieval_funnel import rec as srec
    boom["DISEASE:boom"] = srec("boom", None, [])
    boom["DISEASE:boom"]["mech"] = SIGNALS["DISEASE:melanoma"]["mech"]
    resilient = await run_funnel_agent("drugx", settings=settings, graph_reader=AgentReader(boom), vector_store=Store(), model=FunctionModel(fake))
    check(resilient.audit["judge_failed"] >= 1 and len(resilient.prediction.associations) >= 1, "a judge failure for one candidate does not abort the run")

    print("\nAll checks passed.")


if __name__ == "__main__":
    asyncio.run(main())

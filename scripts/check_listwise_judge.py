"""Offline checks for the listwise judge (sbd/feature-listwise-judge).

    uv run python -m scripts.check_listwise_judge

No network, database or API key: the model is a fake PydanticAI FunctionModel. Exits non-zero on the first failed check.
"""

from __future__ import annotations

import asyncio

from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from scripts.check_judge_selection import J, cand, check
from scripts.check_retrieval_funnel import DRUG, SIGNALS, Reader, Store
from src.agents.funnel_agent import run_funnel_agent
from src.agents.judge import LISTWISE_PROMPT, JUDGE_PROMPT, build_listwise_prompt, build_packet, check_judgment, judge_listwise
from src.agents.selection import select, to_association
from src.config.settings import Settings


class AgentReader(Reader):
    def resolve_drug(self, name):
        return {"id": DRUG, "label": "drugx", "chembl_id": "CHEMBLX"}

    def get_node_labels(self, ids):
        return {i: i.split(":", 1)[-1] for i in ids}

    def edge_exists(self, source, rel, target, api):
        return True


def reply(items):
    def fake(messages, info: AgentInfo):
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"items": items})])
    return fake


def item(did, rank, verdict="supported", chunks=(), edges=()):
    return {"disease_id": did, "rank": rank, "verdict": verdict, "rationale": "ok",
            "cited_chunk_ids": list(chunks), "cited_edge_ids": list(edges)}


async def main() -> None:
    check("list of candidate diseases" in LISTWISE_PROMPT and "ONE candidate disease" not in LISTWISE_PROMPT
          and LISTWISE_PROMPT != JUDGE_PROMPT, "the listwise prompt rewrites the single-candidate opening")

    a, b, c = cand("alpha", lit=True), cand("beta", lit=True), cand("gamma", targets=1)
    packets = {x.representative_id: build_packet("drugx", x, "novel", {}) for x in (a, b, c)}
    prompt = build_listwise_prompt(packets)
    check(all(f"=== CANDIDATE C{n} ({did}) ===" in prompt for n, did in enumerate(packets, 1)) and prompt.count("DRUG: drugx") == 3,
          "the prompt holds every candidate header and each packet once")
    check(prompt.index("(DISEASE:alpha)") < prompt.index("(DISEASE:beta)") < prompt.index("(DISEASE:gamma)"), "candidates keep the funnel order")

    # -- parsing, ranks, ignored and missing -------------------------------------------------------
    items = [
        item("DISEASE:beta", 1, chunks=["raw-beta"]),
        item("DISEASE:alpha", 1),                       # duplicate rank: broken by prompt order
        item("DISEASE:ghost", 2),                       # not in the prompt
        item("DISEASE:beta", 3, "unsupported"),         # duplicate id: first one wins
    ]
    res = await judge_listwise(packets, model=FunctionModel(reply(items)))
    check(res.ignored == 2 and res.missing == 1 and not res.failed, "unknown and duplicate ids are ignored and counted; omitted candidates are counted")
    check(res.judgments["DISEASE:gamma"] is None and res.judgments["DISEASE:beta"].verdict == "supported", "an omitted candidate gets None; a duplicate keeps the first item")
    check(res.ranks == {"DISEASE:alpha": 1, "DISEASE:beta": 2}, "ranks are renumbered 1..n and a tie at rank 1 keeps the earlier candidate first")
    check(res.prompt_chars == len(prompt), "prompt size is reported")

    keyed = await judge_listwise(packets, model=FunctionModel(reply([item("C3", 1), item("c1", 2), item("2", 3), item("C9", 4)])))
    check(keyed.ranks == {"DISEASE:gamma": 1, "DISEASE:alpha": 2, "DISEASE:beta": 3} and keyed.ignored_keys == ["C9"],
          "short keys (C3, c1, 2) resolve to their candidates; an unknown key is ignored and recorded")

    # -- citations are verified against the candidate's own packet ---------------------------------
    cross = await judge_listwise(packets, model=FunctionModel(reply([item("DISEASE:alpha", 1, chunks=["raw-beta"])])))
    cleaned, drops = check_judgment(cross.judgments["DISEASE:alpha"], packets["DISEASE:alpha"])
    check(cleaned.cited_chunk_ids == [] and drops["dropped_chunk_ids"] == 1 and cleaned.verdict == "weak",
          "a chunk id shown for another candidate is dropped and a supported verdict without citations is downgraded")

    # -- failure never raises ----------------------------------------------------------------------
    def boom(messages, info):
        raise RuntimeError("model down")

    down = await judge_listwise(packets, model=FunctionModel(boom))
    check(down.failed and down.ranks == {} and all(v is None for v in down.judgments.values()) and down.missing == 3,
          "a failed call yields None for every candidate and does not raise")

    # -- selection by model rank -------------------------------------------------------------------
    strong = cand("strong", lit=True, known=1.0)
    plain = cand("plain", lit=True)
    filler = cand("filler", targets=1)
    cands = [strong, plain, filler]
    js = {strong.representative_id: J("weak"), plain.representative_id: J("supported"), filler.representative_id: J("weak")}
    ranks = {strong.representative_id: 1, plain.representative_id: 3, filler.representative_id: 2}
    by_rank = select(cands, js, final_n=10, known_cap=5, mask_known=False, ranks=ranks)
    check([x.cand.label for x in by_rank.selected] == ["strong", "filler", "plain"], "with ranks, model rank orders the answers even when a weak outranks a supported")
    plain_order = select(cands, js, final_n=10, known_cap=5, mask_known=False)
    check(plain_order.selected[0].cand.label == "plain", "without ranks the verdict-first ordering is unchanged")
    unj = select(cands, {**js, filler.representative_id: None}, final_n=10, known_cap=5, mask_known=False, ranks={strong.representative_id: 1, plain.representative_id: 2})
    check(unj.selected[-1].cand.label == "filler" and unj.selected[-1].judge_failed, "an unranked, unjudged candidate sorts last and is flagged")
    capped = [cand(f"ap{i}", known=1.0) for i in range(7)] + [cand("novel", targets=1)]
    cj = {x.representative_id: J("supported") for x in capped}
    cr = {x.representative_id: i + 1 for i, x in enumerate(capped)}
    cs = select(capped, cj, final_n=6, known_cap=5, mask_known=False, ranks=cr)
    check(len(cs.selected) == 6 and sum(x.status == "approved_indication" for x in cs.selected) == 5, "the known cap still holds with model ranks")
    ex = select([plain], {plain.representative_id: J("unsupported")}, final_n=10, known_cap=5, mask_known=False, ranks={plain.representative_id: 1})
    check(ex.selected == [] and ex.excluded, "unsupported candidates are still excluded with model ranks")

    # -- end to end: exactly one model call ---------------------------------------------------------
    calls = []

    def one_call(messages, info: AgentInfo):
        calls.append(1)
        text = "\n".join(str(getattr(p, "content", "")) for m in messages for p in m.parts)
        ids = [line.split()[2] for line in text.splitlines() if line.startswith("=== CANDIDATE C")]   # short keys
        its = [{"disease_id": did, "rank": n, "verdict": "supported", "rationale": "ok", "cited_chunk_ids": [], "cited_edge_ids": []}
               for n, did in enumerate(reversed(ids), 1)]
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"items": its})])

    settings = Settings(agent_final_n=10, agent_known_cap=5, funnel_shortlist_n=30)
    answer = await run_funnel_agent("drugx", settings=settings, graph_reader=AgentReader(SIGNALS), vector_store=Store(),
                                    model=FunctionModel(one_call), judge_mode="listwise")
    check(len(calls) == 1, "a listwise run makes exactly one model call")
    check(answer.audit["judge_mode"] == "listwise" and answer.audit["listwise_missing"] == 0 and answer.audit["listwise_prompt_chars"] > 0,
          "the audit records the listwise mode and prompt size")
    check(1 <= len(answer.prediction.associations) <= 10, "the answer respects final_n")
    order = [a.disease_name for a in answer.prediction.associations]
    check(order == list(answer.audit["model_ranks"])[: len(order)] or set(order) <= set(answer.audit["model_ranks"]), "answers come from the ranked candidates")
    try:
        await run_funnel_agent("drugx", settings=settings, graph_reader=AgentReader(SIGNALS), vector_store=Store(), model=FunctionModel(one_call), judge_mode="bogus")
        check(False, "an unknown judge_mode is rejected")
    except ValueError:
        check(True, "an unknown judge_mode is rejected")

    # -- known head: first slots for known indications with evidence ------------------------------
    noev = cand("noev", known=1.0)                                   # known, no literature
    kev = [cand(f"kev{i}", known=1.0 if i % 2 else 0.6, lit=True) for i in range(7)]   # known with evidence (approved + investigational)
    lit_only = [cand(f"litonly{i}", lit=True) for i in range(6)]
    pool = [noev] + lit_only + kev
    pj = {x.representative_id: J("supported") for x in pool}
    pr = {x.representative_id: i + 1 for i, x in enumerate(pool)}    # model puts noev first, then lit-only, then known-with-evidence
    off = select(pool, pj, final_n=10, known_cap=5, mask_known=False, ranks=pr)
    on = select(pool, pj, final_n=10, known_cap=5, mask_known=False, ranks=pr, known_head=5)
    labels_on = [x.cand.label for x in on.selected]
    check(labels_on[:5] == ["kev0", "kev1", "kev2", "kev3", "kev4"] and on.known_head_filled == 5,
          "the first 5 slots are known indications with evidence, in model order, even when the model ranked others first")
    check("noev" not in labels_on[:5], "a known indication with no evidence does not take a head slot")
    akev = [cand(f"akev{i}", known=1.0, lit=True) for i in range(7)]        # all approved, so all would count against the cap
    p2 = [noev] + lit_only + akev
    j2 = {x.representative_id: J("supported") for x in p2}
    r2 = {x.representative_id: i + 1 for i, x in enumerate(p2)}
    ex_on = select(p2, j2, final_n=12, known_cap=5, mask_known=False, ranks=r2, known_head=5)
    ex_off = select(p2, j2, final_n=12, known_cap=5, mask_known=False, ranks=r2)
    check({"akev5", "akev6"} <= {x.cand.label for x in ex_on.selected} and not ex_on.known_cap_relaxed,
          "more known-with-evidence answers than head slots are kept: the cap does not hold them back")
    check(not ({"akev5", "akev6"} <= {x.cand.label for x in ex_off.selected}), "(control) without known_head the cap would have held them back")
    check(sum(x.status == "literature_reported" for x in on.selected) <= 5 and len(on.selected) == 10, "the cap still limits literature-reported answers and the list is full")
    check([x.cand.label for x in off.selected][0] == "noev", "without known_head the ordering is unchanged")
    few_k = select([noev, lit_only[0], kev[0]], {x.representative_id: J("supported") for x in (noev, lit_only[0], kev[0])},
                   final_n=10, known_cap=5, mask_known=False, known_head=5)
    check(few_k.known_head_filled == 1 and len(few_k.selected) == 3 and few_k.selected[0].cand.label == "kev0",
          "fewer than the head size qualify: take what exists and fill the rest as usual")
    masked = select([cand("m", known=1.0, lit=True)], {"DISEASE:m": J("supported")}, final_n=10, known_cap=5, mask_known=True, known_head=5)
    check(masked.known_head_filled == 0, "mask mode never fills the head: known status is hidden")
    weakk = select([cand("wk", known=1.0, lit=True)], {"DISEASE:wk": J("unsupported")}, final_n=10, known_cap=5, mask_known=False, known_head=5)
    check(weakk.selected == [] and weakk.known_head_filled == 0, "an unsupported known indication never takes a head slot")

    # -- weak + negative evidence sorts last ---------------------------------------------------------
    def with_neg(c):
        c.signals.neg, c.signals.neg_edge_ids = ["TOXICITY"], [f"TARGET:T9|ASSOCIATED_WITH|{c.representative_id}|pharmgkb"]
        return c

    adv = with_neg(cand("asthmaish", lit=True))
    adv_sup = with_neg(cand("advsup", lit=True))
    clean_weak = cand("cleanweak", lit=True)
    others = [cand(f"o{i}", lit=True) for i in range(9)]
    pool3 = [adv, adv_sup, clean_weak] + others
    j3 = {adv.representative_id: J("weak"), adv_sup.representative_id: J("supported"), clean_weak.representative_id: J("weak"),
          **{x.representative_id: J("supported") for x in others}}
    r3 = {x.representative_id: i + 1 for i, x in enumerate(pool3)}   # model ranks the adverse one first
    s3 = select(pool3, j3, final_n=10, known_cap=10, mask_known=False, ranks=r3)
    names3 = [x.cand.label for x in s3.selected]
    check("asthmaish" not in names3 and s3.adverse_weak_demoted == ["asthmaish"], "a weak candidate with negative evidence drops behind every clean candidate, and the demotion is reported")
    check("advsup" in names3 and "cleanweak" in names3, "negative evidence alone (supported verdict) or a weak verdict alone does not demote")
    s3b = select([adv, clean_weak], {adv.representative_id: J("weak"), clean_weak.representative_id: J("weak")},
                 final_n=10, known_cap=10, mask_known=False, ranks={adv.representative_id: 1, clean_weak.representative_id: 2})
    check([x.cand.label for x in s3b.selected] == ["cleanweak", "asthmaish"] and s3b.adverse_weak_demoted == [],
          "it still fills the list when nothing else is left, placed last")
    pw = select([adv, clean_weak], {adv.representative_id: J("weak"), clean_weak.representative_id: J("weak")}, final_n=10, known_cap=10, mask_known=False)
    check(pw.selected[-1].cand.label == "asthmaish", "the demotion also applies without model ranks (pointwise)")
    kadv = with_neg(cand("kadv", known=1.0, lit=True))
    hk = select([kadv], {kadv.representative_id: J("weak")}, final_n=10, known_cap=5, mask_known=False, known_head=5)
    check(hk.known_head_filled == 0, "a weak known indication with negative evidence never takes a head slot")
    assoc_adv = to_association(s3b.selected[-1], build_packet("drugx", adv, "literature_reported", {}), "drugx", {})
    check("adverse_weak" in assoc_adv.flags, "the answer carries an adverse_weak flag")

    print("\nAll checks passed.")


if __name__ == "__main__":
    asyncio.run(main())

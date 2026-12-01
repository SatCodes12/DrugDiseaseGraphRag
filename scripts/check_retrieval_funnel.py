"""Offline checks for the retrieval funnel.

    uv run python -m scripts.check_retrieval_funnel

No network, model or database: the reader and the vector store are stubs with hand-built signals.
Exits non-zero on the first failed check. (See sbd/feature-retrieval-funnel/lld.md.)
"""

from __future__ import annotations

from types import SimpleNamespace

from src.config.settings import Settings
from src.retrieval.candidates import Candidate, Signals, fuse, graph_first, vector_first
from src.retrieval.funnel import build_short_list, classify, rank_key, run_funnel
from src.retrieval.grouping import group_candidates

DRUG = "DRUG:X"


def check(cond: bool, label: str) -> None:
    print(("PASS  " if cond else "FAIL  ") + label)
    if not cond:
        raise SystemExit(1)


def d(name: str) -> str:
    return f"DISEASE:{name}"


def known(name, phase=1.0):
    return {"id": d(name), "label": name, "source_api": "opentargets", "phase": phase,
            "edge_id": f"{DRUG}|INDICATED_FOR|{d(name)}|opentargets"}


def lit(name, rel="PREVENTS", polarity="positive", strength="high", pmids=("p1",), chunks=("c1",)):
    return {"id": d(name), "label": name, "rel": rel, "polarity": polarity, "strength": strength,
            "pmids": list(pmids), "chunk_ids": list(chunks), "quotes": [f"quote about {name}"],
            "edge_id": f"{DRUG}|{rel}|{d(name)}|llm_extract"}


def mech(name, targets=("TARGET:A",)):
    return {"id": d(name), "label": name, "targets": list(targets),
            "dt_edges": [f"{DRUG}|INHIBITS|{t}|chembl" for t in targets],
            "td_edges": [f"{t}|ASSOCIATED_WITH|{d(name)}|disgenet" for t in targets], "gd_sources": ["disgenet"]}


def rec(name, k=None, l=(), m=None):
    return {"label": name, "known": [k] if k else [], "lit": list(l), "mech": m}


SIGNALS = {
    d("MI"): rec("MI", known("MI", 1.0), [lit("MI", pmids=("p1", "p2"))], mech("MI")),     # K L M -> tier 1
    d("DVT"): rec("DVT", known("DVT", 0.8), [lit("DVT", pmids=("p3",), chunks=("c3",))]),   # K L   -> tier 1
    d("VTE"): rec("VTE", None, [lit("VTE", pmids=("p4",), chunks=("c4",))]),                # L     -> tier 2
    d("PE"): rec("PE", None, [lit("PE", pmids=("p5",), chunks=("c5",))]),                   # L     -> tier 2
    d("cancer"): rec("cancer", None, [lit("cancer", pmids=("p6",))]),                       # parent of breast cancer
    d("breast cancer"): rec("breast cancer", None, [lit("breast cancer", pmids=("p7",))]),  # child
    d("stroke"): rec("stroke", known("stroke", 0.6)),                                        # K only
    d("melanoma"): rec("melanoma", None, [], mech("melanoma")),                              # M only
    d("asthma"): rec("asthma", None, [], mech("asthma", ("TARGET:B", "TARGET:C"))),          # M only, 2 targets
    d("hemorrhage"): rec("hemorrhage", None, [lit("hemorrhage", rel="CAUSES", polarity="negative", strength="high")]),
    d("CRC"): rec("CRC", None, [lit("CRC", pmids=("p8",)),
                                lit("CRC", rel="NO_EFFECT_ON", polarity="neutral", strength="medium", pmids=("p9",))]),
    d("gastric"): rec("gastric", known("gastric", 0.4),
                      [lit("gastric", rel="NO_EFFECT_ON", polarity="neutral", strength="high")]),
}
# VTE and PE are both linked to DVT through chains: DVT-VTE, VTE-PE (no DVT-PE link).
LINKS = {d("DVT"): {d("VTE")}, d("VTE"): {d("DVT"), d("PE")}, d("PE"): {d("VTE")},
         d("cancer"): {d("breast cancer")}, d("breast cancer"): {d("cancer")}}
PARENTS = {d("breast cancer"): {d("cancer")}}


class Reader:
    def __init__(self, signals=None, fail=False):
        self.signals = SIGNALS if signals is None else signals
        self.fail = fail

    def get_drug_disease_signals(self, drug_id):
        if self.fail:
            raise RuntimeError("neo4j down")
        return self.signals

    def get_disease_labels(self, ids):
        return {i: i.split(":", 1)[1] for i in ids}

    def get_concept_links(self, ids):
        ids = set(ids)
        links = {i: {n for n in LINKS.get(i, set()) if n in ids} for i in ids}
        parents = {i: {n for n in PARENTS.get(i, set()) if n in ids} for i in ids}
        return links, parents


class Store:
    def __init__(self, fail_vector=False, fail_evidence=False):
        self.calls = []
        self.fail_vector, self.fail_evidence = fail_vector, fail_evidence

    def hybrid_search(self, query, *, limit=10, all_entity_ids=None, source_filter=None, exclude_evidence_types=None, **kw):
        self.calls.append({"query": query, "all": all_entity_ids, "source": source_filter, "excl": exclude_evidence_types})
        if all_entity_ids is None:  # vector-first
            if self.fail_vector:
                raise RuntimeError("qdrant down")
            return [
                SimpleNamespace(chunk_id="v1", score=0.9, text="t", payload={"disease_ids": [d("VOnly"), d("MI")], "tag_methods": {d("VOnly"): "edge", d("MI"): "dict"}, "pmid": "x"}),
                SimpleNamespace(chunk_id="v2", score=0.8, text="t", payload={"disease_ids": [d("VOnly2")], "tag_methods": {d("VOnly2"): "dict"}, "pmid": "y"}),
            ]
        if self.fail_evidence:
            raise RuntimeError("qdrant down")
        disease = all_entity_ids[1]
        name = disease.split(":", 1)[1]
        # chunk_id mirrors the real store: a point id (UUID), not the raw chunk id, which lives in the payload.
        return [SimpleNamespace(chunk_id=f"uuid-c{name}", score=0.5, text=f"text {name}", payload={"pmid": "e1", "chunk_id": f"c{name}"}),
                SimpleNamespace(chunk_id=f"uuid-x{name}", score=0.4, text="other",
                                payload={"pmid": "e2", "chunk_id": "c3" if name == "DVT" else f"o{name}"})]


def settings(**kw):
    return Settings(funnel_candidate_pool=100, funnel_shortlist_n=30, agent_final_n=10, **kw)


def main() -> None:
    # -- classification ----------------------------------------------------------------------
    graph = graph_first(Reader(), DRUG)
    for c in graph.values():
        classify(c)
    tier = {c.label: c.tier for c in graph.values()}
    check(tier["MI"] == 1 and tier["DVT"] == 1, "known + literature (+ mechanism) is tier 1")
    check(tier["VTE"] == 2 and tier["stroke"] == 2 and tier["melanoma"] == 2, "a single independent class is tier 2")
    check("mechanism_only" in graph[d("melanoma")].flags and "mechanism_only" not in graph[d("MI")].flags,
          "gene-disease-only candidates are flagged mechanism_only")
    check("adverse_only" in graph[d("hemorrhage")].flags, "a candidate with only CAUSES literature is adverse_only")
    check("conflicting_evidence" in graph[d("CRC")].flags and tier["CRC"] == 2,
          "positive literature plus NO_EFFECT_ON is kept and flagged conflicting_evidence")
    check(tier["gastric"] == 3 and "conflicting_evidence" not in graph[d("gastric")].flags,
          "known indication with strong NO_EFFECT_ON and no literature is demoted one tier")
    check(graph[d("MI")].signals.lit_pmids == ["p1", "p2"] and graph[d("MI")].signals.quotes,
          "literature signals keep PMIDs and quotes")
    check(graph[d("MI")].signals.mech_edge_ids and graph[d("MI")].signals.known_edge_ids,
          "edge ids are kept for every signal")
    neg_pos = graph_first(Reader({d("Z"): rec("Z", None, [lit("Z", polarity="negative")])}), DRUG)[d("Z")]
    check(neg_pos.signals.neg == ["PREVENTS:negative"] and not neg_pos.signals.lit_edge_ids,
          "PREVENTS with negative polarity counts as negative literature, not positive")

    # -- PharmGKB toxicity annotations are adverse evidence, not mechanism ------------------------
    from src.retrieval.graph_tools import aggregate_mechanism_rows, pgkb_category

    def prow(did, target, cat, src="pharmgkb"):
        snippet = f"PharmGKB clinical annotation (level 3): rs1 ({target}); drugx; {did} (level 3 {cat})" if cat else "no category"
        return {"id": d(did), "label": did, "target": f"TARGET:{target}", "dt_edge": f"{DRUG}|INHIBITS|TARGET:{target}|chembl",
                "td_edge": f"TARGET:{target}|ASSOCIATED_WITH|{d(did)}|{src}", "gd_source": src, "snippet": snippet if src == "pharmgkb" else None}

    check(pgkb_category("... (level 3 Toxicity)") == "Toxicity" and pgkb_category("(level 2A Efficacy)") == "Efficacy"
          and pgkb_category("no category") is None and pgkb_category(None) is None, "PharmGKB annotation category is parsed from the snippet")
    agg = aggregate_mechanism_rows([
        prow("asthma", "A", "Toxicity"), prow("asthma", "B", "Toxicity"),          # toxicity only
        prow("MI", "A", "Efficacy"), prow("MI", "C", "Toxicity"),                   # mixed
        prow("odd", "A", None),                                                    # unreadable category
        prow("urticaria", "A", "Toxicity"), prow("urticaria", "D", None, src="disgenet"),   # toxicity only + another source
    ])
    check(agg[d("asthma")]["toxicity"] and agg[d("asthma")]["mech"] is None and len(agg[d("asthma")]["tox_edges"]) == 2,
          "a disease with only Toxicity annotations is toxicity-only and has no mechanism record")
    check(not agg[d("MI")]["toxicity"] and set(agg[d("MI")]["mech"]["targets"]) == {"TARGET:A", "TARGET:C"},
          "a disease with any Efficacy annotation is left untouched")
    check(not agg[d("odd")]["toxicity"] and agg[d("odd")]["mech"] is not None, "an unreadable category is never treated as toxicity")
    check(agg[d("urticaria")]["toxicity"] and agg[d("urticaria")]["mech"]["targets"] == ["TARGET:D"]
          and agg[d("urticaria")]["mech"]["gd_sources"] == ["disgenet"],
          "toxicity-only PharmGKB edges are dropped but edges from other sources stay as mechanism")
    tox_graph = graph_first(Reader({
        d("asthma"): {**rec("asthma"), "mech": None, "toxicity": True, "tox_edges": ["TARGET:A|ASSOCIATED_WITH|DISEASE:asthma|pharmgkb"]},
    }), DRUG)[d("asthma")]
    classify(tox_graph)
    check(tox_graph.signals.neg == ["TOXICITY"] and tox_graph.signals.n_targets == 0 and "adverse_only" in tox_graph.flags,
          "a toxicity-only disease becomes adverse_only: no mechanism signal, a TOXICITY negative")
    tox_run = run_funnel(DRUG, "drugx", Reader({**SIGNALS, d("asthma"): {**rec("asthma"), "mech": None, "toxicity": True, "tox_edges": []}}), Store(), settings())
    check("asthma" not in [c.label for c in tox_run.short_list], "a toxicity-only disease never enters the short list, even as a filler")
    mixed = graph_first(Reader({d("urticaria"): {**rec("urticaria", None, [], mech("urticaria")), "toxicity": True, "tox_edges": []}}), DRUG)[d("urticaria")]
    classify(mixed)
    check("adverse_only" in mixed.flags and "mechanism_only" in mixed.flags and mixed.signals.neg == ["TOXICITY"],
          "toxicity plus a generic gene-disease source is still adverse_only: drug-specific adverse evidence outweighs a gene link")
    with_lit = graph_first(Reader({d("w"): {**rec("w", None, [lit("w")], mech("w")), "toxicity": True, "tox_edges": []}}), DRUG)[d("w")]
    classify(with_lit)
    check("adverse_only" not in with_lit.flags, "positive literature rescues a candidate from adverse_only")
    with_known = graph_first(Reader({d("k"): {**rec("k", known("k"), [], mech("k")), "toxicity": True, "tox_edges": []}}), DRUG)[d("k")]
    classify(with_known)
    check("adverse_only" not in with_known.flags, "a known indication rescues a candidate from adverse_only")

    # -- ordering ----------------------------------------------------------------------------
    cands = list(graph.values())
    for c in cands:
        classify(c)
    ordered = [c.label for c in sorted(cands, key=rank_key)]
    check(ordered.index("MI") < ordered.index("VTE") and ordered.index("DVT") < ordered.index("VTE"), "tier 1 ranks before tier 2")
    t2 = [x for x in ordered if x in {"VTE", "PE", "cancer", "breast cancer", "CRC", "stroke", "melanoma", "asthma"}]
    # Revision 4 (sbd/feature-literature-relation-layer): order by evidence score. An approved-stage known indication
    # (0.6 x phase) outranks a single extracted literature edge (0.4 x 1/3); mechanism-only comes after both.
    check(t2.index("stroke") < t2.index("VTE") and t2.index("melanoma") > t2.index("VTE") and t2.index("asthma") > t2.index("stroke"),
          "within tier 2 by evidence score: known (phase 0.6) > one extracted edge > mechanism-only")
    check(t2.index("asthma") < t2.index("melanoma"), "mechanism-only: more targets first")
    check(ordered.index("gastric") > ordered.index("asthma"), "the demoted tier-3 candidate ranks after tier 2")

    # -- mined literature (PubTator counts, sbd/feature-literature-relation-layer) ------------------------
    def mined(name, treat, cause=0):
        rows = [{"id": d(name), "label": name, "rel": "TREATS", "publications": treat, "counter": cause,
                 "pmids": ["m1"], "quotes": [f"aspirin reduced {name}"], "edge_id": f"{DRUG}|TREATS|{d(name)}|pubtator3"}]
        return rows
    msig = {
        d("pain"): {**rec("pain"), "mined": mined("pain", 800)},
        d("HIV"): {**rec("HIV", known("HIV", 0.8)), "mined": []},
        d("rare"): {**rec("rare"), "mined": mined("rare", 3)},
        d("asthma2"): {**rec("asthma2"), "mined": mined("asthma2", 260, 780)},
        d("mech2"): {**rec("mech2", None, [], mech("mech2")), "mined": []},
    }
    mg = graph_first(Reader(signals=msig), DRUG)
    for c in mg.values():
        classify(c)
    check(mg[d("pain")].signals.mined_treat == 800 and mg[d("pain")].signals.mined_quotes[0]["pmid"] == "m1",
          "mined counts, PMIDs and sentences reach the signals")
    check(mg[d("pain")].tier == 2 and "mechanism_only" not in mg[d("pain")].flags, "a mined-only candidate is a literature class (tier 2)")
    check(mg[d("rare")].tier == 3, "a mined count below the floor is not a signal class")
    check("adverse_dominant" in mg[d("asthma2")].flags, "cause >= 2 x treat sets adverse_dominant")
    mo = [c.label for c in sorted(mg.values(), key=rank_key)]
    check(mo.index("pain") < mo.index("HIV") < mo.index("mech2"), "800 treat articles outrank a phase-0.8 trial record, which outranks mechanism-only")
    short_m, _ = build_short_list(sorted(mg.values(), key=rank_key), shortlist_n=30, final_n=2)
    check("asthma2" not in [c.label for c in short_m], "an adverse-dominant candidate stays off the short list")
    check(mg[d("asthma2")].score_parts.get("adverse", 0) < 0, "the adverse term appears in the score breakdown")

    # -- vector votes and fusion ---------------------------------------------------------------
    vec = vector_first(Store(), Reader(), "drugx", k=40, rrf_k=60)
    check(vec[d("VOnly")].signals.vector_score > vec[d("MI")].signals.vector_score,
          "an edge-tagged vote outweighs a dictionary-tagged vote at the same rank")
    check(set(vec) == {d("VOnly"), d("MI"), d("VOnly2")} and vec[d("MI")].signals.vector_chunks == 1, "chunks vote for the diseases they are tagged with")
    store = Store()
    vector_first(store, Reader(), "drugx", k=40, rrf_k=60, exclude_types=["clinical_trial"])
    check(store.calls[0]["source"] == "pubmed" and store.calls[0]["excl"] == ["clinical_trial"], "vector-first searches PubMed chunks and honours exclusions")
    pool, dropped = fuse(graph_first(Reader(), DRUG), vec, rrf_k=60, pool=100)
    mi = next(c for c in pool if c.representative_id == d("MI"))
    check(mi.graph_rank is not None and mi.vector_rank is not None
          and abs(mi.fused - (1 / (60 + mi.graph_rank) + 1 / (60 + mi.vector_rank))) < 1e-12,
          "a candidate in both orderings gets the sum of both reciprocal ranks")
    graph_only = next(c for c in pool if c.vector_rank is None and c.graph_rank is not None)
    check(abs(graph_only.fused - 1 / (60 + graph_only.graph_rank)) < 1e-12, "a graph-only candidate gets one reciprocal rank")
    vector_only = next(c for c in pool if c.graph_rank is None)
    check(abs(vector_only.fused - 1 / (60 + vector_only.vector_rank)) < 1e-12 and vector_only.signals.vector_chunks > 0,
          "a vector-only candidate gets one reciprocal rank")
    small, dropped_small = fuse(graph_first(Reader(), DRUG), vec, rrf_k=60, pool=3)
    check(len(small) == 3 and dropped_small > 0, "the pool cap is applied and overflow is counted")
    check(dropped == 0 and len(pool) == len(SIGNALS) + 2, "no candidate is dropped when the cap is not reached")

    # -- grouping ------------------------------------------------------------------------------
    members = [c for c in graph_first(Reader(), DRUG).values()]
    for c in members:
        classify(c)
    members.sort(key=rank_key)
    groups = group_candidates(members, Reader().get_concept_links([c.representative_id for c in members])[0],
                              Reader().get_concept_links([c.representative_id for c in members])[1], rank_key)
    by_rep = {g.representative_id: g for g in groups}
    dvt_group = next(g for g in groups if d("DVT") in g.disease_ids)
    check(set(dvt_group.disease_ids) == {d("DVT"), d("VTE")}, "a representative absorbs its direct neighbour")
    check(d("PE") in by_rep and len(by_rep[d("PE")].disease_ids) == 1,
          "no chaining: PE is a neighbour of VTE only, so it is not pulled into DVT's group")
    cancer_group = next(g for g in groups if d("cancer") in g.disease_ids)
    check(cancer_group.representative_id == d("breast cancer") and cancer_group.aliases == ["cancer"],
          "the more specific child represents a parent-child group; the parent label becomes an alias")
    check({"p3", "p4"} <= set(dvt_group.signals.lit_pmids) and dvt_group.signals.known, "group signals are the union of its members")
    check(dvt_group.aliases == ["VTE"], "absorbed member labels are kept as aliases")

    # -- full funnel ---------------------------------------------------------------------------
    s = settings()
    result = run_funnel(DRUG, "drugx", Reader(), Store(), s)
    labels = [c.label for c in result.short_list]
    check("hemorrhage" not in labels, "adverse_only candidates never enter the short list")
    supported = [c for c in result.short_list if not (c.flags & {"mechanism_only", "vector_only"})]
    fillers = [c for c in result.short_list if c.flags & {"mechanism_only", "vector_only"}]
    check(len(supported) < 10 and len(result.short_list) == 10 and result.audit["fillers_used"] == len(fillers) > 0,
          "with fewer than 10 supported candidates, flagged fillers bring the list to 10 and no further")
    check(labels.index(supported[-1].label) < labels.index(fillers[0].label), "fillers come after every supported candidate")
    check(all(c.flags & {"mechanism_only", "vector_only"} for c in fillers), "every filler keeps its flag")
    dvt = next(c for c in result.short_list if d("DVT") in c.disease_ids)
    check(any(e["tier"] == 1 and e["chunk_id"] == "c3" for e in dvt.evidence) and len(dvt.evidence) <= 3,
          "evidence is capped, and a chunk behind an extracted edge is labelled tier 1 by its payload chunk id, not the point id")
    check(all(not e["chunk_id"].startswith("uuid-") for e in dvt.evidence), "evidence reports raw chunk ids, never Qdrant point ids")
    check(result.audit["largest_group"] == 2 and result.audit["graph_candidates"] == len(SIGNALS), "audit counters")

    many = {d(f"D{i}"): rec(f"D{i}", None, [lit(f"D{i}", pmids=(f"p{i}",), chunks=(f"c{i}",))]) for i in range(12)}
    many[d("melanoma")] = rec("melanoma", None, [], mech("melanoma"))
    big = run_funnel(DRUG, "drugx", Reader(many), Store(), s)
    check(big.audit["fillers_used"] == 0 and all("mechanism_only" not in c.flags for c in big.short_list),
          "with at least 10 supported candidates no mechanism-only candidate is used")

    # -- mask mode -----------------------------------------------------------------------------
    masked = run_funnel(DRUG, "drugx", Reader(), Store(), s, mask_known=True)
    mlabels = {c.label for c in masked.pool}
    check(not ({"MI", "DVT", "stroke", "gastric"} & mlabels) and "VTE" not in mlabels,
          "mask mode removes known indications and the groups that contain them")
    check(masked.audit["masked_groups_removed"] >= 3 and "PE" in mlabels, "unrelated literature candidates remain in mask mode")
    mstore = Store()
    run_funnel(DRUG, "drugx", Reader(), mstore, s, mask_known=True)
    check(all(call["excl"] == ["clinical_trial"] for call in mstore.calls), "mask mode excludes clinical_trial chunks from every search")

    # -- determinism and failure isolation -------------------------------------------------------
    a = [c.label for c in run_funnel(DRUG, "drugx", Reader(), Store(), s).short_list]
    b = [c.label for c in run_funnel(DRUG, "drugx", Reader(), Store(), s).short_list]
    check(a == b, "two runs on the same data give the same order")
    nov = run_funnel(DRUG, "drugx", Reader(), Store(fail_vector=True), s)
    check(nov.short_list and "RuntimeError" in str(nov.audit["vector_skipped"]), "a failing vector search still returns graph-first results")
    noe = run_funnel(DRUG, "drugx", Reader(), Store(fail_evidence=True), s)
    check(noe.short_list and all(c.evidence == [] for c in noe.short_list), "failing evidence searches leave the short list intact")
    bad = run_funnel(DRUG, "drugx", Reader(fail=True), Store(), s)
    check(bad.short_list == [] and "graph read failed" in bad.audit["error"], "a failing graph read returns an empty result with the error")
    graph_only = run_funnel(DRUG, "drugx", Reader(), None, s)
    check(graph_only.short_list and graph_only.audit["vector_skipped"] == "no vector store", "no store: graph-first only")

    print("\nAll checks passed.")


if __name__ == "__main__":
    main()

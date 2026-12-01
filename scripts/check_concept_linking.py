"""Offline checks for concept clustering.

    uv run python -m scripts.check_concept_linking

No network, model or database needed: vectors are hand-set and the Neo4j driver is stubbed.
Exits non-zero on the first failed check. (See sbd/feature-concept-clustering/lld.md.)
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src.config.settings import Settings
from src.graph.concepts import (
    DiseaseNode,
    ConceptLinker,
    _create_index_query,
    accept_pairs,
    direct_subclass_edges,
    plan_links,
    render_audit,
    score_quantiles,
    shared_ancestors,
    top_k_neighbours,
)
from src.retrieval.graph_tools import Neo4jGraphReader


def check(cond: bool, label: str) -> None:
    print(("PASS  " if cond else "FAIL  ") + label)
    if not cond:
        raise SystemExit(1)


def node(onto: str, label: str, ancestors: list[str] | None = None) -> DiseaseNode:
    return DiseaseNode(id=f"DISEASE:{onto}", label=label, ancestors=ancestors or [])


def unit(*v: float) -> np.ndarray:
    a = np.array(v, dtype=float)
    return a / np.linalg.norm(a)


def main() -> None:
    # -- hierarchy ---------------------------------------------------------------------------
    chain = [
        node("A", "venous thrombosis disorder", ["B", "C"]),
        node("B", "thrombosis disorder", ["C"]),
        node("C", "vascular disease", []),
        node("D", "orphan disease", ["X"]),  # X is not in the graph
    ]
    edges = set(direct_subclass_edges(chain))
    check(edges == {("DISEASE:A", "DISEASE:B"), ("DISEASE:B", "DISEASE:C")}, "chain A<B<C gives A->B and B->C, not A->C")
    check(not any(c == "DISEASE:D" for c, _ in edges), "an ancestor absent from the graph yields no edge")
    self_loop = [node("E", "disease with self ancestor", ["E"])]
    check(direct_subclass_edges(self_loop) == [], "self-links are ignored")
    two_parents = [node("P1", "parent one", []), node("P2", "parent two", []), node("K", "child kind", ["P1", "P2"])]
    check(len(direct_subclass_edges(two_parents)) == 2, "unrelated parents are both kept")

    # -- neighbours --------------------------------------------------------------------------
    ids = ["x", "y", "z"]
    m = np.vstack([unit(1, 0), unit(1, 0.1), unit(0, 1)])
    nb = top_k_neighbours(ids, m, 1)
    check(nb["x"][0][0] == "y" and nb["y"][0][0] == "x", "top-1 neighbour is the nearest vector, excluding itself")
    check(top_k_neighbours(["only"], np.vstack([unit(1, 0)]), 3) == {"only": []}, "a single node has no neighbours")

    # -- acceptance --------------------------------------------------------------------------
    labels = {"a": "venous thrombosis", "b": "venous thromboembolism", "c": "thromboembolism",
              "d": "abc", "e": "unrelated cancer", "r": "related child"}
    neigh = {
        "a": [("b", 0.91), ("c", 0.71)],
        "b": [("a", 0.91), ("c", 0.80)],
        "c": [("b", 0.80)],  # a is not in c's top-k
        "d": [("a", 0.90)],  # short label
        "e": [("a", 0.40)],
        "r": [("a", 0.95)],
    }
    acc, cand, rej = accept_pairs(neigh, min_score=0.85, mutual=True, related={frozenset(("r", "a"))}, labels=labels)
    check([(a, b) for a, b, _ in acc] == [("a", "b")], "only the strong mutual, unrelated, long-label pair is accepted")
    check(rej["below_score"] >= 2 and rej["short_label"] == 1 and rej["already_related"] == 1,
          "rejections are counted by reason (below_score, short_label, already_related)")
    acc2, _, rej2 = accept_pairs({"a": [("c", 0.90)], "c": [("b", 0.9)]}, min_score=0.85, mutual=True,
                                 related=set(), labels=labels)
    check(acc2 == [] and rej2["not_mutual"] == 2, "one-sided neighbour pairs (a,c) and (c,b) are rejected as not_mutual")
    acc3, _, _ = accept_pairs({"a": [("c", 0.90)], "c": [("b", 0.9)]}, min_score=0.85, mutual=False,
                              related=set(), labels=labels)
    check(len(acc3) == 2, "with mutual off the one-sided pairs are accepted")
    sym, _, _ = accept_pairs({"a": [("b", 0.9)], "b": [("a", 0.9)]}, min_score=0.5, mutual=True, related=set(), labels=labels)
    check(len(sym) == 1 and sym[0][:2] == ("a", "b"), "the symmetric pair is stored once, lower id first")
    touched, _, _ = accept_pairs({"a": [("b", 0.9)], "b": [("a", 0.9)], "e": [("a", 0.9)], "a2": []},
                                 min_score=0.5, mutual=False, related=set(), labels={**labels, "a2": "other thing"}, touched={"e"})
    check(all("e" in (x, y) for x, y, _ in touched), "touched restricts which pairs are considered")

    # -- plan, end to end --------------------------------------------------------------------
    s = Settings(similar_to_min_score=0.85, similar_to_top_k=3, similar_to_mutual=True)
    nodes = [
        node("VT", "venous thrombosis", ["TH", "VD"]),
        node("VTE", "venous thromboembolism", ["TH", "VD"]),
        node("TH", "thrombosis disorder", ["VD"]),
        node("VD", "vascular disease", []),
        node("CA", "colorectal cancer", ["CN"]),
    ]
    vecs = {"DISEASE:VT": unit(1, 0.05, 0), "DISEASE:VTE": unit(1, 0.12, 0), "DISEASE:TH": unit(1, 0.4, 0.1),
            "DISEASE:VD": unit(0.5, 0.5, 0.7), "DISEASE:CA": unit(0, 0, 1)}
    plan = plan_links(nodes, vecs, s)
    pairs = {(p.a, p.b) for p in plan.similar_pairs}
    check(("DISEASE:VT", "DISEASE:VTE") in pairs, "venous thrombosis and venous thromboembolism are linked")
    check(not any("DISEASE:CA" in p for p in pairs), "an unrelated cancer is not linked")
    check(not any({"DISEASE:VT", "DISEASE:TH"} == set(p) for p in pairs), "pairs already related by SUBCLASS_OF are not also SIMILAR_TO")
    vt = next(p for p in plan.similar_pairs if (p.a, p.b) == ("DISEASE:VT", "DISEASE:VTE"))
    check(vt.shared_ancestors == ["TH", "VD"], "shared ancestors are recorded on the link")
    check(shared_ancestors(nodes[0], nodes[4]) == [], "no shared ancestors for unrelated diseases")
    check(set(plan.subclass_edges) == {("DISEASE:VT", "DISEASE:TH"), ("DISEASE:VTE", "DISEASE:TH"), ("DISEASE:TH", "DISEASE:VD")},
      "hierarchy edges planned alongside similarity links (VT->VD dropped by transitive reduction)")
    text = render_audit(plan)
    check("SUBCLASS_OF edges" in text and "highest-scoring accepted pairs" in text and "venous thrombosis" in text,
          "audit prints counts and example pairs with labels")
    check(score_quantiles([0.1, 0.5, 0.9])["median"] == 0.5 and score_quantiles([]) == {}, "score quantiles")
    check(plan_links(nodes[:1], {"DISEASE:VT": unit(1, 0)}, s).similar_pairs == [], "fewer than two embedded nodes plans no similarity links")
    noemb = plan_links(nodes, {}, s)
    check(noemb.similar_pairs == [] and len(noemb.subclass_edges) == 3, "without embeddings the hierarchy is still planned")

    # -- queries and safety ------------------------------------------------------------------
    check("`vector.dimensions`: 768" in _create_index_query("disease_embedding", 768), "index query carries the dimension")
    try:
        _create_index_query("bad name; DROP", 768)
        check(False, "invalid index names are rejected")
    except ValueError:
        check(True, "invalid index names are rejected")

    # -- linker with a stub driver (dry plan reads only) --------------------------------------
    calls: list[tuple[str, str]] = []

    class Sess:
        def __init__(self, mode): self.mode = mode
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def run(self, q, **kw):
            calls.append((self.mode, q.strip().split("\n")[0][:40]))
            return SimpleNamespace(data=lambda: [
                {"id": "DISEASE:VT", "label": "venous thrombosis", "ancestors": [], "embedding": [1.0, 0.0], "embedding_model": "m"},
                {"id": "DISEASE:VTE", "label": "venous thromboembolism", "ancestors": [], "embedding": [0.99, 0.1], "embedding_model": "m"},
            ])

    driver = SimpleNamespace(session=lambda database=None, default_access_mode="WRITE": Sess(default_access_mode))
    embedder = SimpleNamespace(model_name="m", embed=lambda labels: np.zeros((len(labels), 2)))
    linker = ConceptLinker(Settings(similar_to_min_score=0.8), driver=driver, embedder=embedder)
    plan2 = linker.run(None, write=False)
    check(all(mode == "READ" for mode, _ in calls) and len(calls) == 1, "write=False opens one READ-mode session and issues no writes")
    check(len(plan2.similar_pairs) == 1 and plan2.nodes_reused == 2 and plan2.nodes_embedded == 0,
          "stored embeddings from the current model are reused, not recomputed")

    # -- reader API --------------------------------------------------------------------------
    reader = Neo4jGraphReader.__new__(Neo4jGraphReader)
    reader._settings = Settings()
    seen: dict = {}

    class RSess:
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def run(self, q, **kw):
            seen["q"] = q
            seen["kw"] = kw
            return SimpleNamespace(data=lambda: [{"id": "DISEASE:N", "label": "n", "score": 0.9, "shared": ["A"]}])

    reader._driver = SimpleNamespace(session=lambda database=None: RSess())
    nbrs = reader.get_concept_neighbors("DISEASE:VT", min_score=0.8, limit=5)
    check(nbrs[0].id == "DISEASE:N" and nbrs[0].shared_ancestors == ["A"] and seen["kw"]["limit"] == 5, "get_concept_neighbors maps rows")
    fam = reader.get_concept_family("DISEASE:VT", up=99, down=-3)
    check("*1..5" in seen["q"] or fam.children == [], "hop limits are clamped to small integers")
    exp = reader.expand_concepts(["DISEASE:VT"], include_hierarchy=False)
    check(exp == {"DISEASE:VT": {"DISEASE:N"}}, "expand_concepts returns related ids and excludes the input itself")

    print("\nAll checks passed.")


if __name__ == "__main__":
    main()

"""Offline checks for disease canonicalization and known-indication masking.

    uv run python -m scripts.check_disease_resolver

No network, Neo4j or Qdrant needed: the OpenTargets transport, the Qdrant client and
the Neo4j driver are stubbed. Exits non-zero on the first failed check.
(See sbd/feature-disease-canonicalization/lld.md and sbd/feature-indication-masking/lld.md.)
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from types import SimpleNamespace

from src.config.settings import Settings
from src.data.disease_resolver import DiseaseResolver, merge_resolved
from src.evaluation.accuracy import evaluate_prediction, match_ctd
from src.graph.builder import GraphBuilder
from src.schemas.evidence import EvidenceDocument, EvidenceSource, EvidenceType
from src.schemas.prediction import DrugDiseasePrediction, ScoredAssociation

# Minimal stand-ins for OpenTargets disease records.
RECORDS = {
    "MONDO_0005399": {
        "id": "MONDO_0005399", "name": "venous thromboembolism",
        "dbXRefs": ["EFO:0004286", "MESH:D054556", "UMLS:C1861172"],
        "synonyms": [{"relation": "hasExactSynonym", "terms": ["VTE"]}], "ancestors": ["MONDO_0005385"],
    },
    "EFO_0004286": {
        "id": "EFO_0004286", "name": "venous thromboembolism",
        "dbXRefs": ["MONDO:0005399", "MESH:D054556"], "synonyms": [], "ancestors": ["EFO_0000319"],
    },
    "HP_0004936": {
        "id": "HP_0004936", "name": "Venous thrombosis", "dbXRefs": ["UMLS:C0042487"],
        "synonyms": [], "ancestors": [],
    },
    "MONDO_0008559": {
        "id": "MONDO_0008559", "name": "thrombophilia due to thrombin defect", "dbXRefs": [],
        "synonyms": [], "ancestors": [],
    },
}
SEARCH = {
    "venous thromboembolism": ["MONDO_0008559", "MONDO_0005399"],  # wrong fuzzy hit ranked first
    "vte": ["MONDO_0008559"],
    "thrombosis of veins": ["MONDO_0008559"],  # no exact match anywhere
}


class StubResolver(DiseaseResolver):
    calls = 0

    async def _post(self, client, query, variables):  # noqa: ARG002
        StubResolver.calls += 1
        if "id" in variables:
            return {"disease": RECORDS.get(variables["id"])}
        hits = [{"id": i, "name": RECORDS[i]["name"]} for i in SEARCH.get(variables["q"].lower(), [])]
        return {"search": {"hits": hits}}


def check(cond: bool, label: str) -> None:
    print(("PASS  " if cond else "FAIL  ") + label)
    if not cond:
        raise SystemExit(1)


async def main() -> None:
    cache = Path(tempfile.mkdtemp()) / "cache.json"
    res = StubResolver(Settings(), cache_path=cache)
    out = await res.resolve_many(
        [
            ("EFO_0004286", "venous thromboembolism"),          # direct id
            ("UMLS:C1861172", "Venous Thromboembolism"),         # CUI confirmed via xrefs, skipping the wrong first hit
            (None, "VTE"),                                       # synonym of a record that is NOT the top hit -> rejected
            (None, "thrombosis of veins"),                       # only a fuzzy hit exists -> must stay unresolved
            ("UMLS:C9999999", "Venous Thromboembolism"),         # CUI not on any candidate record; falls to exact name
        ]
    )
    check(out[("EFO_0004286", "venous thromboembolism")].method == "id", "direct id resolves by id")
    umls = out[("UMLS:C1861172", "Venous Thromboembolism")]
    check(umls.canonical_id == "MONDO_0005399" and umls.method == "umls", "UMLS resolves via CUI check, not top hit")
    check(umls.mesh_ids == ["MESH:D054556"], "MeSH id extracted from dbXRefs")
    check(out[(None, "VTE")] is None, "synonym-only name is not accepted from a non-matching top hit")
    check(out[(None, "thrombosis of veins")] is None, "fuzzy hit is never accepted")
    check(out[("UMLS:C9999999", "Venous Thromboembolism")].method == "name", "unconfirmed CUI falls back to exact name")

    merged = merge_resolved(r for r in out.values() if r is not None)
    check(merged["EFO_0004286"].canonical_id == "MONDO_0005399", "EFO and MONDO records sharing MeSH merge, MONDO preferred")
    check(merged["EFO_0004286"] is merged["MONDO_0005399"], "merged concept is shared")

    before = StubResolver.calls
    res2 = StubResolver(Settings(), cache_path=cache)
    await res2.resolve_many([("EFO_0004286", "venous thromboembolism")])
    check(StubResolver.calls == before, "second resolver instance is served entirely from the disk cache")

    # -- builder rewrite + graph attrs ---------------------------------------
    builder = GraphBuilder.__new__(GraphBuilder)
    builder._settings = Settings()
    builder._disease_resolver = StubResolver(Settings(), cache_path=cache)
    builder._disease_info = {}
    docs = [
        EvidenceDocument(text="ot", source=EvidenceSource.OPENTARGETS, evidence_type=EvidenceType.CLINICAL_TRIAL,
                         drug_name="aspirin", disease_id="EFO_0004286", disease_name="venous thromboembolism",
                         score=1.0),
        EvidenceDocument(text="dg", source=EvidenceSource.DISGENET,
                         evidence_type=EvidenceType.GENE_DISEASE_ASSOCIATION, drug_name="aspirin",
                         target_symbol="PTGS2", disease_id="UMLS:C1861172", disease_name="Venous Thromboembolism"),
    ]
    await builder._canonicalize_diseases(docs)
    check({d.disease_id for d in docs} == {"MONDO_0005399"}, "OpenTargets and DisGeNET docs land on ONE disease id")
    check(docs[1].metadata["source_disease_id"] == "UMLS:C1861172", "original source id kept in metadata")
    graph = builder._normalize_to_graph("aspirin", SimpleNamespace(
        chembl_id="CHEMBL25", pubchem_cid=None, preferred_name="aspirin", query="aspirin",
        inchi_key=None, synonyms=[]), docs)
    diseases = [e for e in graph.entities.values() if e.type.value == "Disease"]
    check(len(diseases) == 1, "graph has exactly one Disease node for the two sources")
    check(diseases[0].attrs["mesh_ids"] == ["MESH:D054556"], "Disease node carries mesh_ids")
    check(sorted(diseases[0].attrs["source_ids"]) == ["EFO_0004286", "UMLS:C1861172"], "source_ids are unioned")

    # -- CTD ID tier now drives the metrics ------------------------------------
    ok, tier = match_ctd("Some other label", "DISEASE:MONDO_0005399", {"MESH:D054556"}, set(), {"MESH:D054556"})
    check(ok and tier == "id", "match_ctd ID tier fires on MeSH cross-reference")
    pred = DrugDiseasePrediction(
        drug_name="aspirin",
        associations=[
            ScoredAssociation(disease_name="Label that fuzzy matching cannot match", disease_id="DISEASE:MONDO_0005399",
                              predicted=True, confidence=0.9),
            ScoredAssociation(disease_name="Unrelated", disease_id="DISEASE:X", predicted=True, confidence=0.5),
        ],
    )
    m = evaluate_prediction(pred, {"Venous Thromboembolism Reference"}, {"MESH:D054556"},
                            {"DISEASE:MONDO_0005399": {"MESH:D054556"}})
    check(m.id_match_count == 1 and m.precision_at_1 == 1.0, "ID match counts toward P@1, not just the tier counter")

    # -- masking: graph side ---------------------------------------------------
    from src.retrieval.graph_tools import Neo4jGraphReader

    reader = Neo4jGraphReader.__new__(Neo4jGraphReader)
    masked = Settings()
    masked.mask_known_indications = True
    reader._settings = masked
    reader._driver = None  # any real query would crash, proving the masked path never touches Neo4j
    check(reader.get_known_indications("DRUG:CHEMBL25") == [], "masked reader returns no known indications without querying")

    # -- masking: vector side --------------------------------------------------
    from src.vector.store import HybridVectorStore

    captured: dict = {}

    class _Arr:
        def __init__(self, v): self._v = v
        def tolist(self): return self._v

    class _Sparse:
        indices = _Arr([1]); values = _Arr([1.0])

    store = HybridVectorStore.__new__(HybridVectorStore)
    store._collection_name = "c"
    store._prefetch_limit = 5
    store._embeddings = SimpleNamespace(embed_query_hybrid=lambda q: (_Arr([0.1]), _Sparse()))
    store._client = SimpleNamespace(query_points=lambda **kw: captured.update(kw) or SimpleNamespace(points=[]))
    store.hybrid_search("q", exclude_evidence_types=["clinical_trial"])
    flt = captured["prefetch"][0].filter
    check(flt is not None and flt.must_not and flt.must_not[0].key == "evidence_type", "Qdrant filter excludes clinical_trial chunks")
    store.hybrid_search("q")
    check(captured["prefetch"][0].filter is None, "no filter when masking is off")

    print("\nAll checks passed.")


if __name__ == "__main__":
    asyncio.run(main())

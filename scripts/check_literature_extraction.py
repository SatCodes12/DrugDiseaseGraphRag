"""Offline checks for literature graph extraction.

    uv run python -m scripts.check_literature_extraction

No network, LLM, Neo4j or Qdrant needed: the transformer, the disease resolver and the Neo4j
transaction are stubbed. Exits non-zero on the first failed check.
(See sbd/feature-literature-graph-extraction/lld.md.)
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from types import SimpleNamespace

from src.config.settings import Settings
from src.data.disease_resolver import ResolvedDisease
from src.data.normalizer import NormalizedDrug
from src.graph.builder import KnowledgeGraph
from src.graph.neo4j_writer import _MERGE_EXTRACTED_EDGE, Neo4jWriter
from src.graph.text_extractor import LiteratureExtractor, merge_into_graph
from src.schemas.graph import Entity, EntityType
from src.vector.chunker import EvidenceChunk, apply_extracted_tags
from src.vector.entity_tagger import edge_id_of


def check(cond: bool, label: str) -> None:
    print(("PASS  " if cond else "FAIL  ") + label)
    if not cond:
        raise SystemExit(1)


T1 = "Aspirin reduces the risk of myocardial infarction. Aspirin inhibits PTGS2 in platelets."
T2 = "Low-dose aspirin is recommended to prevent myocardial infarction in high-risk patients."
T3 = ("Hydroxyurea may lower thrombosis risk. Aspirin hinders tumor development. Aspirin blocks COX-1. "
      "Ticagrelor plus aspirin reduced ischemic events.")
T_PGKB = "PharmGKB clinical annotation: rs7572857 (CEP68); aspirin; Asthma (level 3 Toxicity)"


def rel(src, src_t, typ, tgt, tgt_t, quote, polarity="positive", strength="high"):
    props = {"polarity": polarity, "evidence_strength": strength}
    if quote is not None:
        props["quote"] = quote
    return SimpleNamespace(
        source=SimpleNamespace(id=src, type=src_t),
        target=SimpleNamespace(id=tgt, type=tgt_t),
        type=typ,
        properties=props,
    )


RELS = {
    T1: [
        rel("Aspirin", "Drug", "PREVENTS", "Myocardial Infarct", "Disease",
            "Aspirin reduces the risk of myocardial infarction."),
        rel("Aspirin", "Drug", "INHIBITS", "Ptgs2", "Gene", "Aspirin inhibits PTGS2 in platelets."),
    ],
    T2: [
        rel("Low-Dose Aspirin", "Drug", "PREVENTS", "Myocardial Infarct", "Disease",
            "Low-dose aspirin is recommended to prevent myocardial infarction in high-risk patients.",
            polarity="negative", strength="medium"),
    ],
    T3: [
        rel("Hydroxyurea", "Drug", "TREATS", "Thrombosis", "Disease", "Hydroxyurea may lower thrombosis risk."),
        rel("Aspirin", "Drug", "PREVENTS", "Tumor Development", "Disease", "Aspirin hinders tumor development."),
        rel("Aspirin", "Drug", "INHIBITS", "Cox-1", "Gene", "Aspirin blocks COX-1."),
        rel("Aspirin", "Drug", "TREATS", "Tumor Development", "Disease", "Aspirin cures everything."),  # not in text
        rel("Aspirin", "Drug", "TREATS", "Ptgs2", "Gene", "Aspirin inhibits PTGS2 in platelets."),  # triple not allowed
        rel("Aspirin", "Drug", "PREVENTS", "Myocardial Infarct", "Disease",
            "Aspirin hinders tumor development.", polarity="maybe"),  # bad polarity
        rel("Ticagrelor Plus Aspirin", "Drug", "PREVENTS", "Myocardial Infarct", "Disease",
            "Ticagrelor plus aspirin reduced ischemic events."),  # combination subject
    ],
    T_PGKB: [rel("Aspirin", "Drug", "CAUSES", "Asthma", "Disease", "aspirin; Asthma (level 3 Toxicity)")],  # must never be sent
}


class StubTransformer:
    def __init__(self, fail: bool = False):
        self.calls = 0
        self.fail = fail

    async def aconvert_to_graph_documents(self, documents, config=None):
        self.calls += 1
        if self.fail:
            raise RuntimeError("llm down")
        doc = documents[0]
        return [SimpleNamespace(relationships=RELS.get(doc.page_content, []), nodes=[], source=doc)]


MI = ResolvedDisease(
    canonical_id="MONDO_0005068", label="myocardial infarction", mesh_ids=["MESH:D009203"],
    ancestors=["MONDO_0004995"], method="name",
)


class StubResolver:
    async def resolve_many(self, pairs):
        return {(None, n): (MI if n == "Myocardial Infarct" else None) for _, n in pairs}


def make_graph():
    g = KnowledgeGraph()
    g.add_entity(Entity(id="DRUG:CHEMBL25", type=EntityType.DRUG, label="ASPIRIN"))
    g.add_entity(Entity(id="TARGET:PTGS2", type=EntityType.TARGET, label="PTGS2"))
    return g


def make_chunks():
    def chunk(cid, text, pmid, source="pubmed"):
        return EvidenceChunk(
            chunk_id=cid, text=text,
            payload={"source": source, "pmid": pmid, "disease_ids": [], "target_ids": [], "tag_methods": {},
                     "extracted_edge_ids": []},
        )
    return [chunk("c1", T1, "111"), chunk("c2", T2, "222"), chunk("c3", T3, "333"),
            chunk("c4", "Structured association record.", "", source="opentargets"),
            chunk("c5", T_PGKB, "", source="pharmgkb")]


NORM = NormalizedDrug(query="aspirin", preferred_name="ASPIRIN", chembl_id="CHEMBL25",
                      synonyms=["acetylsalicylic acid"])


async def main() -> None:
    tmp = Path(tempfile.mkdtemp())
    settings = Settings(extraction_model="stub-model")

    # -- full run through the gate -------------------------------------------------------------
    transformer = StubTransformer()
    ext = LiteratureExtractor(settings, resolver=StubResolver(), transformer=transformer,
                              cache_path=tmp / "cache.json")
    graph, chunks = make_graph(), make_chunks()
    result = await ext.run(chunks, graph, NORM)
    a = result.audit

    check(transformer.calls == 3, "only PubMed prose chunks are sent to the transformer (not PharmGKB or structured sources)")
    check(a.chunks_total == 3 and a.chunks_cached == 0 and a.chunks_errored == 0, "audit chunk counters")
    check(a.proposed == 10, f"audit proposed counts every relationship (got {a.proposed})")
    check(a.dropped["bad_quote"] == 1, "altered quote is dropped (bad_quote)")
    check(a.dropped["bad_relation"] == 1, "disallowed (Drug TREATS Gene) triple is dropped (bad_relation)")
    check(a.dropped["bad_property"] == 1, "invalid polarity is dropped (bad_property)")
    check(a.dropped["other_drug"] == 1, "Hydroxyurea is not the ingested drug (other_drug)")
    check(a.dropped["combination_drug"] == 1, "'Ticagrelor Plus Aspirin' is a combination, not credited to aspirin alone (combination_drug)")
    check(a.dropped["unresolved_disease"] == 1 and a.dropped["unresolved_gene"] == 1,
          "unresolved disease and gene are dropped and counted")
    check(a.quarantined == 2, "unresolved mentions are quarantined once each")
    check({u["mention"] for u in result.unresolved} == {"Tumor Development", "Cox-1"}, "quarantine records the mentions")

    by_rel = {e.relationship.value: e for e in result.edges}
    check(set(by_rel) == {"prevents", "inhibits"} and len(result.edges) == 2, "exactly two edges accepted")
    prev = by_rel["prevents"]
    check(prev.source_id == "DRUG:CHEMBL25" and prev.target_id == "DISEASE:MONDO_0005068",
          "disease mention resolved to the canonical node id; 'Low-Dose Aspirin' accepted as the drug")
    check(prev.chunk_ids == ["c1", "c2"] and prev.pmids == ["111", "222"] and prev.support_count == 2,
          "two chunks supporting one triple aggregate into one edge")
    check(prev.polarity == "conflicting", "disagreeing polarity is recorded as conflicting, edge kept")
    check(prev.evidence_strength == "high" and prev.normalized_score == 0.9, "strongest evidence strength wins")
    check(len(prev.quotes) == 2 and prev.evidence_snippet == prev.quotes[0], "quotes kept (max 3), first is the snippet")
    check(prev.evidence_type == "literature_extracted" and prev.source_api == "llm_extract"
          and prev.extractor_model == "stub-model" and prev.extracted_at, "provenance fields set")
    inh = by_rel["inhibits"]
    check(inh.target_id == "TARGET:PTGS2", "gene mention matched case-insensitively to an existing target")
    check(edge_id_of(prev) == "DRUG:CHEMBL25|PREVENTS|DISEASE:MONDO_0005068|llm_extract", "edge id format is unchanged")

    check([e.id for e in result.new_entities] == ["DISEASE:MONDO_0005068"], "new disease entity created once")
    ent = result.new_entities[0]
    check(ent.attrs["mesh_ids"] == ["MESH:D009203"] and ent.attrs["canonical"] is True, "new disease carries xrefs")
    check(result.chunk_edge_ids["c1"] == {edge_id_of(prev), edge_id_of(inh)}
          and result.chunk_edge_ids["c2"] == {edge_id_of(prev)} and "c3" not in result.chunk_edge_ids,
          "chunk -> extracted edge ids map")

    merge_into_graph(graph, result)
    check("DISEASE:MONDO_0005068" in graph.entities and len(graph.edges) == 2, "merge_into_graph adds entity and edges")

    # -- vector tags ---------------------------------------------------------------------------
    n = apply_extracted_tags(chunks, result.chunk_edge_ids, result.edges)
    p1 = chunks[0].payload
    check(n == 2, "two chunks gained extracted edges")
    check(p1["extracted_edge_ids"] == sorted({edge_id_of(prev), edge_id_of(inh)}), "payload extracted_edge_ids")
    check("DISEASE:MONDO_0005068" in p1["disease_ids"] and "TARGET:PTGS2" in p1["target_ids"], "endpoint ids added to payload")
    check(p1["tag_methods"]["DISEASE:MONDO_0005068"] == "extract", "tag method is 'extract'")
    check(chunks[2].payload["extracted_edge_ids"] == [], "untouched chunk keeps an empty list")

    # -- cache: second run makes no transformer calls ------------------------------------------
    t2 = StubTransformer(fail=True)
    ext2 = LiteratureExtractor(settings, resolver=StubResolver(), transformer=t2, cache_path=tmp / "cache.json")
    result2 = await ext2.run(make_chunks(), make_graph(), NORM)
    check(t2.calls == 0 and result2.audit.chunks_cached == 3, "unchanged chunks are served from cache, no LLM calls")
    check(len(result2.edges) == 2 and result2.edges[0].chunk_ids == prev.chunk_ids, "cached run yields the same edges")

    # -- failure isolation ---------------------------------------------------------------------
    t3 = StubTransformer(fail=True)
    ext3 = LiteratureExtractor(settings, resolver=StubResolver(), transformer=t3, cache_path=tmp / "other.json")
    result3 = await ext3.run(make_chunks(), make_graph(), NORM)
    check(result3.audit.chunks_errored == 3 and result3.edges == [], "transformer errors are counted, never raised")

    # -- chunk cap -----------------------------------------------------------------------------
    capped = LiteratureExtractor(Settings(extraction_model="stub-model", extraction_max_chunks=1),
                                 resolver=StubResolver(), transformer=StubTransformer(), cache_path=tmp / "cap.json")
    result4 = await capped.run(make_chunks(), make_graph(), NORM)
    check(result4.audit.chunks_total == 1 and result4.audit.chunks_skipped_cap == 2, "extraction_max_chunks caps the run")

    # -- Neo4j writer --------------------------------------------------------------------------
    q = _MERGE_EXTRACTED_EDGE.format(source_label="Drug", target_label="Disease", relationship="PREVENTS")
    check("{" not in q.replace("{source_api: $source_api}", "").replace("{id: $source_id}", "").replace("{id: $target_id}", ""),
          "extracted-edge Cypher template formats cleanly")
    captured: dict = {}
    tx = SimpleNamespace(run=lambda query, **kw: captured.update(query=query, **kw))
    Neo4jWriter._write_edge(tx, prev)
    check(captured["chunk_ids"] == ["c1", "c2"] and captured["pmids"] == ["111", "222"] and len(captured["quotes"]) == 2,
          "extracted edge writes list provenance for union-merge")
    check("reduce(" in captured["query"] and "`PREVENTS`" in captured["query"], "union-merge query selected for extracted edges")
    check(captured["props"]["polarity"] == "conflicting" and "evidence_type" in captured["props"], "scalar provenance props written")

    captured.clear()
    curated = prev.model_copy(update={"evidence_type": None, "source_api": "opentargets"})
    Neo4jWriter._write_edge(tx, curated)
    check("reduce(" not in captured["query"], "curated edges keep the original write path")

    print("\nAll checks passed.")


if __name__ == "__main__":
    asyncio.run(main())

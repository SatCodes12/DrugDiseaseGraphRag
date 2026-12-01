# Agent Runbook: ingest data, run the agent, check the results

Everything runs from `D:\Satyaki\UM Project\ProjectImp\DrugDiseaseGraphRag`. Design background is in `agent-architecture.md` and `hybrid-graphrag-architecture.md`; this file is the practical guide. Last updated 2026-10-27.

---

## 1. One-time setup

1. Install dependencies: `uv sync`
2. Create `.env` in this folder:

   | Variable | Needed for |
   |---|---|
   | `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` (`NEO4J_DATABASE` optional, default `neo4j`) | graph store |
   | `QDRANT_CLUSTER_ENDPOINT`, `QDRANT_API_KEY` | vector store (Qdrant Cloud free tier) |
   | `OPENAI_API_KEY` | the agent's LLM calls (default model `gpt-4.1`) |
   | `ENTREZ_EMAIL` | polite PubMed/NCBI access |
   | `DISGENET_API_KEY` (optional) | gene-disease edges; without it that step is skipped |

3. The first embedding run downloads the MedCPT and SPLADE model weights (a few hundred MB). The first CTD evaluation downloads the CTD file into `data/`.

---

## 2. Ingest a drug (graph + vector store)

```bash
uv run python -m src.graph.push_hybrid "aspirin"
```

What it does, in order:
1. Resolves the drug name (PubChem + ChEMBL), then fetches ChEMBL, OpenTargets, DGIdb, PharmGKB, Reactome and DisGeNET records and builds the graph.
2. Writes entities and edges to Neo4j.
3. Pulls PubMed abstracts (search query `{drug} AND (mechanism OR therapeutic OR treatment)`, max 20) and keeps only PubMed and PharmGKB text for the vector store.
4. Fetches abstracts for any PMIDs that graph edges cite but the search did not return.
5. Tags each chunk with the graph entities it concerns (`src/vector/entity_tagger.py`):
   - `edge`: the PMID is cited by a graph edge, so the chunk inherits that edge's target, disease and `edge_id`
   - `mesh`: a PubMed MeSH heading matches a graph disease label
   - `dict`: a graph target symbol or disease label appears in the title or abstract
6. Chunks (400 words, 50 overlap), embeds (MedCPT dense + SPLADE sparse) and upserts into the `evidence_hybrid` collection.

Re-running for the same drug is safe: Neo4j writes are idempotent and Qdrant points have deterministic IDs, so they are refreshed in place. **Re-run ingestion for any drug that was ingested before the tagging change**, otherwise its chunks still carry only `drug_ids`.

### Check the ingestion
Look at the last lines it prints:

```
Wrote N entities and M edges to Neo4j database '...'.
Fetched X abstracts for Y PMIDs cited by graph edges.
Entity tags over N chunks: target=.., disease=.., edge-cited=..; chunks touched by method: {...}
Indexed N chunks into Qdrant collection 'evidence_hybrid' (total points now: .., points for DRUG:CHEMBL25: ..).
```

- `target=` and `disease=` are how many chunks have at least one target or disease tag. If both are near zero, path-scoped retrieval falls back to drug-level backfill and you gain nothing from the tagging.
- `edge-cited` counts chunks whose PMID a graph edge cites (the strongest tag).
- `points for DRUG:...` should be greater than zero.

Optional spot checks:
- Neo4j Browser: `MATCH (d:Drug {label:'aspirin'})-[r]->(t:Target) RETURN d,r,t LIMIT 25`
- Qdrant dashboard: open `evidence_hybrid`, view a point, and confirm `target_ids`, `disease_ids`, `edge_ids` and `tag_methods` are present in the payload.

---

## 3. Run the agent

```bash
uv run python -m src.agents.cli "aspirin"
uv run python -m src.agents.cli "aspirin" --top-n 10 --model gpt-4.1
```

The drug name must have been ingested first (section 2). Without ingestion the graph step is empty and the agent falls back to an open literature search.

### What happens
Overview, then ProposePaths, GatherEvidence, an OpenSearch fallback, Synthesize, SelfCheck, and finally AssessAnswers. Only Synthesize and AssessAnswers call the LLM. Details are in `src/agents/pipeline.py`.

- **Overview:** resolves the drug in Neo4j and pulls graph counts and the direct known indications.
- **ProposePaths:** finds `Drug -> Target -> Disease` paths and ranks them; the top 8 are kept.
- **GatherEvidence:** per path, tiered Qdrant search. Tier 1 is chunks tagged with both the path's target and disease, tier 2 is either, tier 3 is drug-level backfill. The tier is stored in `payload["_match_tier"]`.
- **OpenSearch:** runs only when there are no paths, or every path returned zero hits.
- **Synthesize:** one LLM call that produces the `DrugDiseasePrediction`.
- **SelfCheck:** verifies that cited `graph_edge_id`s exist in Neo4j and cited PMIDs exist in PubMed, with a bounded correction retry.
- **AssessAnswers:** re-queries strict `INHIBITS` paths per answer and sets the final confidence and justification.

---

## 4. Check the agent's output

The CLI prints these blocks, top to bottom.

1. **Pipeline stages.** One line per stage.
   - Look for `ProposePaths: N candidate paths kept` (N > 0), and `GatherEvidence ... (K came back with no hits)`.
   - `OpenSearch: fallback query returned ...` means the graph or tagged evidence was empty for this drug. That is a retrieval problem to investigate, not a normal result.
2. **Results table.** Disease, confidence, number of evidence chains, graph-grounded edges, "Known indication" and PMIDs. A row with 0 graph-grounded edges is literature-only.
3. **Per-answer assessment.** Confidence, justification, number of inhibition paths, pathway traces and literature PMIDs.
4. **SelfCheck.** Groundedness (verified edges / cited edges) and citation validity (valid PMIDs / cited PMIDs). Anything below 1.0 means the model cited something that failed the check.
5. **CTD evaluation.** Precision@1, Precision@10, Recall@1, Recall@10 and ROC-AUC, plus how many matches came from MeSH ID versus fuzzy name. "No CTD ground truth found" means the drug name did not match CTD, so the metrics are not meaningful.

### Checking that retrieval is actually improved
After re-ingesting, compare before and after on one drug:
- The "no hits" count in `GatherEvidence` should drop.
- Different paths should show different PMIDs in the evidence block, not the same pool for every path.
- Tier distribution: tier 1 and 2 hits should dominate; mostly tier 3 means tagging coverage is too low.

Note: the "Known indication" column and CTD metrics are affected by the agent seeing `INDICATED_FOR` edges (closer to Arm D than Arm C in `agent-architecture.md`), so CTD precision and recall partly measure a label CTD also contains.

---

## 4b. Revision 4: literature relation layer and the funnel engine (2026-12-01)

Spec: `sbd/feature-literature-relation-layer/`. Ingestion now also pulls PubTator3 `treat`/`cause` relation counts
for the drug (all of PubMed), writes them as `TREATS`/`CAUSES` edges with `source_api = 'pubtator3'`, and fetches the
evidence abstracts behind the top 60 pairs into Qdrant. The funnel ranks by a printed evidence score.

```bash
# full re-ingestion (extraction and concept linking are opt-in flags)
EXTRACT_LITERATURE_GRAPH=true LINK_CONCEPTS=true EXTRACTION_MAX_CHUNKS=250 uv run python -m src.graph.push_hybrid aspirin
# engine, CTD sanity check; --known-cap 10 = no cap on known/literature-reported answers
uv run python -m src.agents.funnel_cli aspirin --judge listwise --known-cap 10 --json out.json --ctd
```

Check the ingestion line `Literature relation layer (PubTator3, ...)`: kept treat relations, CAUSES edges written,
how diseases were mapped (existing node / resolver confirmed by MeSH / new MeSH node) and evidence PMIDs attached.
Set `PUBTATOR_ENABLED=false` to ingest without it. PubTator responses are cached in `data/pubtator_cache.json`.

## 5. Troubleshooting

| Symptom | Likely cause |
|---|---|
| `Neo4j connection is not configured` | `NEO4J_*` missing in `.env` |
| `Qdrant Cloud is not configured` | `QDRANT_CLUSTER_ENDPOINT` or `QDRANT_API_KEY` missing |
| `drug not found in Neo4j` stage line | The drug was never ingested, or the name does not match a label or synonym |
| All paths have zero literature hits | Chunks not ingested, or ingested before tagging so they have no target/disease tags; re-run `push_hybrid` |
| Ingestion slow on first run | Model weights downloading; SPLADE on CPU is slow |
| Qdrant storage errors after many drugs | Free tier limits (1 GiB RAM, 4 GiB disk) |

---

## 6. Known limits and what is not built yet

- No arm A-D ablation flag (the agent always sees known indications), no batch multi-drug runner, no per-arm reporting or candidate-novelty metric.
- No `LinkEntities` stage and no Tavily web search in OpenSearch.
- SelfCheck confirms a PMID exists, but does not yet check it belongs to the cited edge's evidence (`edge_ids` makes this possible).
- Chunks that no graph edge cites and whose text matches no graph label stay drug-only. Gene aliases (for example COX-2 versus PTGS2) are missed by the dictionary match.
- Vector store contents differ from `DrugDiseasePrevImpl`: only PubMed and PharmGKB prose is embedded here; the previous implementation embedded every source's records, including structured facts.
- Feature spec for the tagging work: `sbd/feature-pubmed-entity-tagging/`.

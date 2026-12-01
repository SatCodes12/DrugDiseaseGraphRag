# 2026-11-07 - Architecture Revision 3 proposal and extraction spec chain

**Asked:** Review prior agent-architecture work; then proposed building the KG with an LLM graph transformer, keeping a vector store,
retrieval from both. Decisions: LLM extractor, `LLMGraphTransformer` only, no long-term evaluation track, entity embeddings in the Neo4j vector index.
Then: start the spec chain.

**Done:**
- Read memory, `agent-architecture.md`, the 6 Nov work log, runbook and code state; summarized phase status (phases 0-1 coded, rest not started).
- Wrote `agent-architecture-v3-proposal.md` (proposal only, nothing built): build-time literature-to-graph layer, dual-store retrieval, no-evaluation consequences.
- Wrote `sbd/feature-literature-graph-extraction/` (BR, FR, HLD, LLD). Concept clustering, `SIMILAR_TO` and the new candidate
  generation are deliberately separate later features.

- Wrote `sbd/feature-concept-clustering/` (BR, FR, HLD, LLD): `SUBCLASS_OF` from stored ancestors (transitive reduction, present nodes only),
  `SIMILAR_TO` from a Neo4j vector index over disease-name embeddings (mutual top-k, score floor, never merges), read API, audit printout.
  `concept_ids` payload field dropped from the proposal: the canonical disease id is the concept id.

- Implemented literature graph extraction (switch `extract_literature_graph`, default off): `src/schemas/extraction.py`,
  `src/graph/text_extractor.py` (LLMGraphTransformer + grounding gate + aggregation + cache), `EdgeType`/`GraphEdge` provenance fields,
  Neo4j union-merge writer and `Unresolved` quarantine, `prepare_chunks`/`index_chunks_to_qdrant` split, `apply_extracted_tags`,
  `extracted_edge_ids` keyword index, `push_hybrid` reorder. Added `langchain-experimental`, `langchain-openai` (`uv add`).
- Prototype on 3 real aspirin abstracts (gpt-4.1-mini): API behaves as the LLD assumed; all 15 quotes verbatim; but semantic errors
  (e.g. aspirin "ADVERSE_EVENT_OF" tumor development) and title-cased gene ids found, so `ADVERSE_EVENT_OF` was renamed `CAUSES`,
  drug match is whole-word containment, gene match is case-insensitive. `langchain-experimental` is deprecated/unmaintained.
- `scripts/check_literature_extraction.py`: 38 offline checks, all pass; `check_disease_resolver` still passes.

**Not done:** no end-to-end ingestion with the switch on (needs Neo4j, Qdrant, OpenAI); gene aliases (COX-1 -> PTGS1) not resolved;
extraction quality not reviewed beyond the 3-abstract prototype.

## 2026-11-08 - concept clustering built, default 0.75, first live ingestion
- Built `src/graph/concepts.py`, `src/graph/link_concepts.py`, reader API, `push_hybrid` hook (off by default); 36 offline checks pass; read-only dry run on the in-memory aspirin graph, then default floor 0.85 -> 0.75.
- Ingested aspirin into Neo4j Aura and Qdrant Cloud with extraction and linking enabled by env vars: 216 entities, 256 edges (35 literature-extracted), 36 quarantined mentions, 33 SUBCLASS_OF, 6 SIMILAR_TO, 246 chunks indexed.
- Review found PharmGKB chunks and resolver synonym matches produce wrong edges (see the extraction LLD). `push_hybrid` now skips Qdrant with a message when it is unconfigured (it was configured; my earlier claim otherwise was wrong).

## 2026-11-09 - extraction fixes, Neo4j cleanup, retrieval spec chain
- Extraction fixes: PubMed-only input, prompt v2 (diseases are conditions, drugs are single agents), `combination_drug` gate. Corrected two earlier diagnoses (the "pain agnosia" and "Arterial Thrombosis" cases were extractor wording, not resolver errors). A similarity gate on synonym matches was rejected on evidence.
- Dry re-run: 18 edges, all with PMIDs (was 35, some without). Added `scripts/cleanup_literature_extraction.py` (dry run by default); applied it to Neo4j (35 edges, 57 quarantine nodes, 12 extraction-only diseases deleted; curated data untouched) and started a clean re-ingest.
- Wrote `sbd/feature-retrieval-funnel/` (BR, FR, HLD, LLD): graph-first and vector-first candidate generation, RRF fusion, one-hop greedy grouping (no chaining), K/L/M signal tiers with a gene-disease-only gate, scoped evidence for a 30-candidate short list, read-only CLI for review. No code yet.
- Implemented the retrieval funnel (`src/retrieval/candidates.py`, `grouping.py`, `funnel.py`, `funnel_cli.py`, reader methods, `funnel_*` settings; 45 offline checks). Live run on aspirin worked end to end; found and fixed the point-id vs chunk-id mismatch and the missing `evidence_type` payload index (created on the Qdrant collection). Open: PharmGKB-toxicity candidates look like mechanism candidates.
- 2026-11-10: PharmGKB toxicity annotations now count as adverse evidence in the funnel (`TOXICITY`; toxicity-only diseases lose their mechanism signal; any adverse evidence without K or L makes a candidate `adverse_only`). 52 offline checks; verified on the aspirin graph.
- 2026-11-10: wrote `sbd/feature-judge-selection/` (BR, FR, HLD, LLD): pointwise LLM judge with verifiable chunk/edge citations (PMIDs and quotes derived from stored data), deterministic citation check, final top 10 with `known_status` (approved_indication / investigational / literature_reported / novel) and a known cap that relaxes instead of starving, additive `ScoredAssociation` fields, separate `funnel_cli` engine alongside the shipped agent. No code yet.
- 2026-11-10: implemented the judge, selection and funnel engine (`src/agents/judge.py`, `selection.py`, `funnel_agent.py`, `funnel_cli.py`; 47 offline checks) and ran it live on aspirin with gpt-4.1. Works end to end, citations all valid. Findings recorded in `sbd/feature-judge-selection/lld.md`: mask-mode top 10 includes six judge-rated-weak mechanism-only candidates; colorectal carcinoma demoted by the verdict-first ordering.

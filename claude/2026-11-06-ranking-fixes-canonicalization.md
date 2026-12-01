# 2026-11-06 - Ranking diagnosis, architecture revision, phase 0 and 1

**Asked:** Output for aspirin was poor; review the agent structure, research current work, propose changes.
Then: final output must be the top 10 only; rewrite `agent-architecture.md`; implement phase 0, then phase 1.

**Done:**
- Diagnosed 11 defects (D1-D11) from `output.txt` and the code; rewrote `agent-architecture.md` as Revision 2 (funnel design).
- Phase 0: ranked before the Cypher `LIMIT` and collapsed to one path per disease; removed the DisGeNET confidence override and
  sort; one `rank_key` for pipeline/CLI/metrics; `merge_duplicate_associations` and name cleaning; final answer capped at
  `agent_final_n = 10` with the full list kept in `PipelineResult.pool`; `agent_top_k_paths` 8 -> 15.
- Phase 1: `sbd/feature-disease-canonicalization/` and `sbd/feature-indication-masking/` (BR/FR/HLD/LLD).
  `src/data/disease_resolver.py` (OpenTargets GraphQL, cached), builder rewrite of disease ids before graph build, MeSH/UMLS/ancestor
  attrs on Disease nodes, CTD ID tier now feeds P@K/Recall/AUC, `--mask-known` (graph + Qdrant `clinical_trial` exclusion).
- `scripts/check_disease_resolver.py`: 19 offline checks, all pass.

**Verified:** offline stub checks; a live resolver run against OpenTargets for 7 diseases (5 of the real aspirin-run names resolved;
the 2 unresolved used CUIs I guessed, so they say nothing). Not run: full ingestion, Neo4j writes, Qdrant, the LLM pipeline.

**Known limits:** only 2 of 5 live-resolved diseases carried a MeSH id (HP/EFO phenotype records often lack one); sibling concepts
(venous thrombosis vs venous thromboembolism) are not merged, only their ancestors are stored; existing graphs need re-ingestion.

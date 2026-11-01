# 2026-10-27 - PubMed entity tagging

**Asked:** Explain how the agent was built; diagnose Qdrant (PubMed chunks had only `drug_ids`);
plan and implement tagging so target/disease IDs are populated.

**Done:** Wrote `sbd/feature-pubmed-entity-tagging/` (BR/FR/HLD/LLD). Added
`src/vector/entity_tagger.py` (edge-PMID join, MeSH heading match, dictionary match), MeSH parsing in
`src/data/pubmed.py`, tagger support + `edge_ids`/`tag_methods` payload in `src/vector/chunker.py`,
`edge_ids` index + in-place index upgrade + `all_entity_ids` filter in `src/vector/store.py`,
tiered `get_path_evidence`, cited-PMID fetch + coverage report in `src/graph/push_hybrid.py`.
Also wrote `agent-runbook.md` (originally `agent-status-notes.md`, renamed and extended with
setup, ingestion, run and output-check steps).

**Verified:** synthetic tagger/chunker/tier checks and py_compile only. Not run against live
Qdrant/Neo4j/PubMed.

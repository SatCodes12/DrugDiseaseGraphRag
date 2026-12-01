# 2026-12-01: Literature relation layer (Revision 4), wipe and rerun on aspirin

## Asked
Compare the aspirin output with CTD and with a plain web search, look at the previous implementation and recent
literature (BM25 / graph retrieval), change the architecture where needed, wipe the databases and rerun.

## Found
- Rev3 listwise top 10: 7/10 CTD hits (uniform MeSH matcher). Web search (FDA, MedlinePlus, Cleveland Clinic): 9/10.
  Owner's plain-LLM list: 8/10. Raw PubTator treat count, no LLM: 8/10. Prev impl (50 drugs, not aspirin): GPT-4.1
  pipeline P@10 0.48, web-search GPT-4.1 0.30.
- Root cause was evidence coverage, not candidate generation: the literature layer was 20 abstracts (15 extracted
  drug-disease edges); 20 of 30 short-list candidates had no literature, and the judge rejected known indications
  (headache, unstable angina, pharyngitis, ischemia) for "no evidence retrieved". Pain, fever, RA were missing.
- Literature consulted: PubTator 3.0 (NAR 2024), DrugKLM (arXiv 2604.19815), UniD3 (arXiv 2606.01394), K-Paths
  (arXiv 2502.13344), Stuhlmann et al. BM25+MedCPT rerank (arXiv 2505.07917), Self-MedRAG (arXiv 2601.04531).

## Done
- Spec chain `sbd/feature-literature-relation-layer/`.
- `src/data/pubtator.py` (client, cache `data/pubtator_cache.json`), `src/graph/literature_relations.py` (ingestion:
  TREATS/CAUSES edges with publication counts and evidence sentences, MeSH-confirmed disease mapping).
- Tagger indexes `edge.pmids`, so the evidence abstracts are fetched, tagged and embedded (20 -> 172 abstracts).
- Funnel: P signal, `adverse_dominant` flag, evidence score replaces the L>K>M lexicographic key; pool cap now uses it
  (it was dropping candidates alphabetically: Thrombosis was lost).
- Judge: text-mined block; listwise packets compacted, item count stated, pointwise backfill for skipped items (the
  143k-char prompt returned only 5-10 of 30 items).
- Engine: RRF of listwise rank and evidence-score rank (k=10). MMR via SapBERT embeddings added, default off.
- Neo4j and Qdrant wiped (aspirin only) and re-ingested with extraction and concept linking on.

## Result (aspirin, no known cap)
Top 10: 8/10 CTD hits, P@1 1, all 10 answers with verified citations. Pool: 18 -> 39 CTD associations; judged top 30:
12 -> 24 hits; AP@30 0.72 -> 0.84. Misses in top 10: preeclampsia (CTD has the parent, pregnancy-induced hypertension,
which is the group's alias) and "Neoplasms". Full output: `output_rev4_aspirin.txt`, JSON `data/aspirin_rev4_result.json`.

## Open
Judge is lenient (28/30 supported; "Blood Platelet Disorders", a text-mining artefact, passes). Single drug only;
the top-10 metric moves 0.1 per swap. Not built: MedCPT cross-encoder rerank of evidence chunks, multi-drug batch.

## Follow-up (same day): OpenTargets indication cap bug, metformin added
`src/data/opentargets.py` kept the first 50 indication rows in API order. Metformin has 247 (type 2 diabetes APPROVAL
was cut); aspirin has 184 with 30 approved (pain, back pain were cut). Fixed: rows sorted by clinical stage before the
cap, cap raised to 150. Re-ingested aspirin and metformin. Agent (listwise, known cap 10): aspirin 9/10 CTD hits
(was 8/10; web search 9/10), metformin 8/10 (was 6/10). Outputs: `output_rev4_aspirin.txt`, `output_rev4_metformin.txt`.

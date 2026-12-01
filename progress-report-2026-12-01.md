# Progress report: Drug-Disease GraphRAG, Revision 4

**Date:** 1 December 2026 · **Status:** internal · **Scope:** two drugs (aspirin, metformin)

## 1. Summary

Revision 4 adds a literature relation layer to the knowledge graph and changes how candidates are ranked and judged.
For both drugs tested, the top answer is a correct CTD therapeutic association. **Precision@10 is 0.90 for aspirin and
0.80 for metformin.** Every answer cites evidence that passed the citation check.

These are results on two drugs only. They show the pipeline now works end to end. They are not yet evidence that it
works across drugs in general (see section 6).

## 2. What changed since Revision 3

| Area | Revision 3 | Revision 4 |
|---|---|---|
| Literature in the graph | 20 PubMed abstracts per drug; 15 extracted drug-disease edges (aspirin) | PubTator3 relation counts over all of PubMed (`treat` and `cause`), plus about 170 evidence abstracts per drug; 90 extracted edges (aspirin) |
| Evidence for the judge | 20 of 30 short-listed candidates had no text | All 30 candidates have 2-3 evidence chunks and example sentences |
| Ranking | Fixed rule order (literature, then known, then mechanism), ties broken alphabetically | Additive evidence score, printed per candidate; adverse effects demoted using "causes" counts |
| Judge | Listwise judge, one call | Listwise judge with shorter packets, item count stated, and a per-candidate fallback for skipped items; final order fuses the judge's rank with the evidence-score rank |
| Known indications (OpenTargets) | First 50 rows in API order | Sorted by clinical stage, up to 150 rows (bug fix: approved indications such as type 2 diabetes for metformin, pain for aspirin were being dropped) |

Design documents: `sbd/feature-literature-relation-layer/`. Session log: `claude/2026-12-01-literature-relation-layer.md`.

## 3. Results

Configuration for both runs: listwise judge (gpt-4.1), 30 short-listed candidates, no cap on known indications
(`--known-cap 10`). CTD is used only for evaluation; the engine never reads it. Matching is by MeSH id first, then by
fuzzy name. All matches below were by MeSH id.

### 3.1 CTD evaluation

| Metric | Aspirin | Metformin | Mean |
|---|---|---|---|
| CTD therapeutic associations | 147 | 66 | |
| Precision@1 | 1.00 | 1.00 | 1.00 |
| Precision@10 | 0.90 | 0.80 | 0.85 |
| Recall@10 | 0.061 | 0.121 | 0.091 |
| Hits in top 10 | 9 | 8 | |
| Answers with a valid citation | 10/10 | 10/10 | |

Recall@10 is low by construction: 10 answers cannot cover 147 or 66 associations. ROC-AUC is computed only over the
10 answers and is not meaningful here, so it is left out. Stored metrics: `data/eval/ctd_metrics_rev4.json`.

### 3.2 Top 10 per drug

**Aspirin** (hit = in CTD therapeutic set)

| # | Disease | Status | CTD |
|---|---|---|---|
| 1 | stroke | approved | hit |
| 2 | myocardial infarction | approved | hit |
| 3 | cardiovascular disease | approved | hit |
| 4 | coronary artery disease | approved | hit |
| 5 | acute coronary syndrome | approved | hit |
| 6 | transient ischemic attack | approved | hit |
| 7 | colorectal neoplasms | investigational | hit |
| 8 | thrombotic disease | approved | hit |
| 9 | atrial fibrillation | investigational | hit |
| 10 | preeclampsia | investigational | miss* |

\* CTD lists the parent term, pregnancy-induced hypertension. Low-dose aspirin for preeclampsia prevention is a
recognised use, so this is a gap in the reference set, not a wrong answer.

**Metformin**

| # | Disease | Status | CTD |
|---|---|---|---|
| 1 | type 2 diabetes mellitus | approved | hit |
| 2 | polycystic ovary syndrome | investigational | hit |
| 3 | obesity | investigational | hit |
| 4 | gestational diabetes | investigational | hit |
| 5 | insulin resistance | investigational | hit |
| 6 | neoplasms | investigational | hit |
| 7 | inflammation | literature reported | miss |
| 8 | metabolic syndrome | investigational | hit |
| 9 | hyperglycemia | investigational | hit |
| 10 | prediabetes | investigational | miss |

Full outputs, with rationales, PMIDs and target pathways: `output_rev4_aspirin.txt`, `output_rev4_metformin.txt`.
Raw results: `data/aspirin_rev4_result.json`, `data/metformin_rev4_result.json`.

### 3.3 Comparison with other benchmarks

*To be filled in. Use the same drugs and the same top-10 cut-off.*

| Method | Aspirin P@1 | Aspirin P@10 | Metformin P@1 | Metformin P@10 | Notes |
|---|---|---|---|---|---|
| **Revision 4 (this report)** | 1.00 | 0.90 | 1.00 | 0.80 | |
| Revision 3 (listwise judge, Nov 2026) | | | | | |
| Previous implementation (`DrugDiseasePrevImpl`) | | | | | |
| Plain LLM, no retrieval | | | | | |
| Web search | | | | | |
| | | | | | |

## 4. What is working and what is not (rough estimate)

| Component | Assessment | Evidence |
|---|---|---|
| Literature relation layer (PubTator3) | **Working, largest gain** | Gives every candidate evidence and a measure of how established the use is; on aspirin, judged top-30 CTD hits rose from 12 to 24 before the indication fix |
| Indication-cap fix (OpenTargets) | **Working** | Metformin 6/10 to 8/10, aspirin 8/10 to 9/10; the top answer for metformin became its approved use |
| Evidence-score ranking | **Working** | Correct ordering of established uses; transparent per-candidate breakdown |
| Adverse-effect demotion (`cause` counts) | **Working** | Aspirin-induced asthma and bleeding no longer appear as treatments |
| Citation check | **Working** | 10/10 answers cited for both drugs; invalid citations are removed, not shown |
| Listwise judge | **Partly working** | All 30 candidates judged after the fix, but lenient: 27/30 and 26/30 rated "supported"; it ranks well but filters little |
| Diversity of answers | **Not working yet** | Aspirin's top 10 is almost all cardiovascular; pain, fever and rheumatoid arthritis rank 11-30. MMR re-ordering was tried and left off: it did not improve CTD scores |
| Broad categories | **Not working yet** | "Neoplasms", "inflammation", "cardiovascular disease" take slots that specific diseases could use |
| Text-mining noise | **Known issue** | Some PubTator relations are wrong (for aspirin, "blood platelet disorders" ranks about 20th) |
| Repurposing view (known cap 5) | **Not evaluated** | Lowers CTD scores by design; needs its own measure, such as later trials or literature for the novel answers |

## 5. Limitations

- **Two drugs.** With 10 answers, one swap moves Precision@10 by 0.1. Results must be repeated on a larger drug set
  before any claim of general improvement.
- **Shared source.** PubTator3 and CTD are both derived from the PubMed literature. Part of the gain is expected
  agreement, not independent confirmation.
- **CTD is incomplete.** Some misses (preeclampsia for aspirin) are correct uses that CTD files under another term.
- **Settings were chosen on aspirin.** The evidence-score weights were set by hand while working on aspirin; metformin
  is the first drug they were not developed on.
- **Cost.** Each drug needs one ingestion (LLM extraction over about 170 abstracts) and one gpt-4.1 judge call of about
  105,000 characters.

## 6. Future scope

### 6.1 Better retrieval

- **Reranking of evidence chunks** with a biomedical cross-encoder (MedCPT). Recent work found that BM25 retrieval of
  about 50 documents followed by MedCPT reranking gave the best accuracy and speed trade-off for biomedical QA
  (Stuhlmann et al., 2025).
- **Hybrid sparse and dense retrieval over a wider corpus.** Query PubMed directly per drug-disease pair (BM25-style
  relevance ranking) in addition to PubTator, so evidence is not limited to PubTator's top articles.
- **Hierarchy-aware deduplication.** Use MeSH or MONDO ancestry to merge or demote broad categories when a more
  specific member is already in the list.
- **Path-based graph retrieval.** Retrieve diverse multi-hop Drug -> Target -> Pathway -> Disease paths (as in
  K-Paths, 2025) to support mechanism-based candidates, which currently rank low.
- **Stricter judge.** Add a verification step (sentence-level entailment, or a second pass on "supported" verdicts) so
  the judge filters, not only ranks; also catch text-mining artefacts.
- **Multi-drug evaluation.** Run the 50-drug target set from `DrugDiseasePrevImpl` to compare directly with its
  reported P@10 (0.48 for the GPT-4.1 pipeline).

### 6.2 Bidirectional search: disease to drugs

Today the system answers "which diseases does this drug treat?". The next step is the reverse: given a disease, return
the drugs that treat it or could be repurposed for it. The current design supports this with moderate changes:

| Stage | Change |
|---|---|
| Entity resolution | Resolve a disease name to MONDO/MeSH (the disease resolver exists) |
| Literature relations | PubTator3 relations with the disease as the object: all chemicals reported to treat or cause it |
| Curated sources | OpenTargets known drugs per disease; target-disease associations, then drugs acting on those targets |
| Funnel | Same signals (known, literature, mined counts, mechanism, vector), keyed by drug instead of disease |
| Judge and output | Same listwise judge and citation check; top 10 drugs per disease |
| Evaluation | CTD supports this direction directly (disease to chemicals with therapeutic evidence) |

Main risks: the number of candidate drugs per common disease is large (thousands for hypertension), so the candidate
cap and ranking matter more, and drug names need normalisation (salts, combinations, brand names).

## 7. Next steps

1. Fill in the benchmark comparison (section 3.3).
2. Run the multi-drug evaluation before drawing general conclusions.
3. Prioritise between the retrieval improvements and bidirectional search.

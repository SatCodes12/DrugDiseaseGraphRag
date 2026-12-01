# Business requirements: literature relation layer (Revision 4)

Date: 2026-12-01. Status: built and run on aspirin (see `claude/2026-12-01-literature-relation-layer.md`).

## Problem
On aspirin the funnel engine scored 6-7/10 CTD hits in its top 10. A plain web search, and the raw PubTator ranking,
both beat it. Diagnosis of the 2026-11-16 run:

- The literature layer is 20 PubMed abstracts. Only 15 drug-disease literature edges were extracted.
- 20 of the 30 short-listed candidates had no literature at all. The listwise judge rejected known indications such as
  headache, unstable angina, pharyngitis and ischemia as "no evidence retrieved". Several of these are CTD hits.
- Aspirin's core uses (pain, fever, inflammation, rheumatoid arthritis, osteoarthritis) were absent or ranked last,
  because no source in the graph says how *established* a drug-disease relation is.
- Adverse reactions (asthma) entered as therapeutic because the only counter signal was one mis-read extracted edge.

## Goal
Rank the diseases a drug is established or reported to treat higher, using evidence that is (a) literature-scale, not
20 abstracts, (b) citable per answer, and (c) independent of CTD.

## Requirements
- B1 Every short-listed candidate the literature supports reaches the judge with at least one citable sentence.
- B2 A per-pair measure of literature volume for "treats" and for "causes" (adverse) is stored in the graph.
- B3 The ranking uses that measure; adverse-dominated pairs are demoted, never silently dropped.
- B4 CTD stays outside the engine. The CTD check remains an optional printout.
- B5 Existing contracts stay: `DrugDiseasePrediction`, top-10 cap, citation verification, known-status labels.

## Out of scope
Multi-drug batch evaluation (owner decision 2026-11-07 stands); learned weights; cross-encoder reranking (proposed, not built).

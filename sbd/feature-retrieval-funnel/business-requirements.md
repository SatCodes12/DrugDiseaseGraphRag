# Business Requirements: Retrieval funnel (candidate generation, evidence signals, short list)

Status: proposed. Parent design: `agent-architecture-v3-proposal.md` §4. Builds on the shipped literature graph extraction and concept clustering features.

## Problem
The graph and the vector store now hold much more than the shipped agent uses. `src/agents/pipeline.py` still ranks paths with a gene-disease-weighted score and never sees the extracted literature edges,
the `SUBCLASS_OF` / `SIMILAR_TO` links or the extracted chunk tags. For aspirin (92 diseases after extraction):

- only 13 diseases have two or more independent kinds of positive support; 72 have exactly one and 7 none;
- 23 diseases are supported only by a gene-disease association (asthma, melanoma, osteosarcoma, Alexander disease, ...), the signal that put Olmsted syndrome first before;
- 50 known indications (OpenTargets' 50-row cap, Phase 1-3 included) can crowd out novel candidates;
- near-duplicate diseases (deep vein thrombosis, venous thromboembolism, pulmonary embolism, thrombotic disease) can fill several slots, yet linking all diseases into connected components
  produces a 22-member group of unrelated diseases, so naive grouping is not safe.

Picking a few from many is a ranking problem on independent evidence, not a search-recall problem.

## Goals
- B1. Generate disease candidates from three directions (curated graph, extracted literature edges, vector search over chunks) and fuse them without mixing incomparable scores.
- B2. Collapse near-duplicate diseases into one candidate per concept, without chaining unrelated diseases together.
- B3. Describe every candidate by explicit, separate evidence signals (known indication, literature, mechanism, vector support, negative literature), so a reader can see why it ranks where it does.
- B4. Gate on evidence type: a gene-disease association alone must not qualify a disease as a therapeutic candidate.
- B5. Rank by the number of independent signal classes first, using documented rules rather than tuned weights (there is no evaluation data to tune against).
- B6. Produce a bounded short list (default 30) with evidence attached for each candidate (graph edge ids, stored quotes, retrieved chunks), ready for a later judge stage.
- B7. Support a mask mode that removes known indications from the candidates, for repurposing-style questions.
- B8. Be reviewable without an LLM: a command prints the pool and the short list with their signals for any ingested drug.

## Non-goals
- The LLM judge, the final top-10 selection, the known-indication cap and the `DrugDiseasePrediction` output (separate feature).
- Rewiring `src/agents/pipeline.py`. The shipped agent keeps working until the new stages are complete.
- Learned weights, leave-one-out fitting or any evaluation track.
- K-Paths, similar-drug and KGE candidate sources.
- Direction-of-effect reasoning (`direction_ok`); the feature stays out until a source for it is ingested.

## Success criteria
- On the ingested aspirin graph the funnel prints a pool and a short list in which no candidate is supported only by a gene-disease association unless it is flagged `mechanism_only` and placed after every better-supported candidate.
- The thrombosis-related candidates collapse into fewer rows than diseases, and no group is larger than the direct neighbours of its representative.
- Every short-list candidate lists the edge ids and chunk ids behind each signal; nothing is shown that is not retrievable.
- Mask mode removes every disease that is a known indication (and its group) from the pool.
- The funnel makes no LLM call and writes nothing to any database.

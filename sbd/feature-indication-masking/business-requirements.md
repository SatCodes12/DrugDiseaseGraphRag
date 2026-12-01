# Business Requirements: Known-indication masking

## Problem
The agent sees the drug's known indications (OpenTargets `indications`, which derive from ChEMBL clinical data),
and the output is scored against CTD, which overlaps those labels heavily. A high score can therefore reflect
copying a label rather than predicting from mechanism and literature. The same rows are also indexed in Qdrant
as `clinical_trial` chunks, so hiding only the graph edges would leak through retrieval.

Related facts found while specifying this:
- The graph holds at most 50 indication rows per drug (`max_indications=50` in the OpenTargets client). That is a
  truncation by row order, not the true count, and it includes Phase 1-3 candidates as well as approvals.
- `normalized_score` on `INDICATED_FOR` edges is the clinical stage (APPROVAL 1.0 ... EARLY_PHASE_1 0.2).

## Goals
- B1. A switch that withholds direct Drug -> Disease labels from the agent end to end (graph and vector).
- B2. Two evaluation modes: masked (measures prediction) and open (measures recovery).
- B3. A run states its mode in the output so results are never compared across modes by accident.

## Non-goals
- Removing every textual trace of an indication. PubMed abstracts and PharmGKB annotations may still mention a use;
  masking removes the direct labels only. This is stated in the output.

## Success criteria
- With masking on: no `INDICATED_FOR` edge and no `clinical_trial` chunk reaches the LLM prompt.
- With masking off: behavior is unchanged.

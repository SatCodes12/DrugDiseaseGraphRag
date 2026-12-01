# Business Requirements: LLM judge, final top-10 selection and the funnel engine

Status: proposed. Parent design: `agent-architecture-v3-proposal.md` §4.5-§4.8. Consumes the output of `feature-retrieval-funnel`.

## Problem
The retrieval funnel returns a short list of up to 30 candidates with named evidence signals, stored quotes and retrieved chunks, but nothing yet decides which 10 the user sees, and nothing checks the
evidence with language understanding. Gaps the funnel cannot close on its own:

- Signals are structural. A candidate can have a literature edge whose quote is mixed ("Aspirin may be used to treat pre-eclampsia... and reduce colorectal cancer risk"), an over-specific label
  ("Arterial Thrombosis" for a sentence about thrombosis), or conflicting trials (PREVENTS and NO_EFFECT_ON from one meta-analysis). Only reading the evidence resolves these.
- Mechanism-only fillers (Alexander disease, CLOVES syndrome) and weak literature need a human-like check before they can be shown.
- The final answer must be exactly the top 10, with a cap on how many of them are already-known indications, so output serves repurposing rather than label recovery (`final-output-top10` decision).
- The shipped agent (`src/agents/pipeline.py`) still uses the old two-call design and cannot be switched to the new retrieval without a contract-preserving path.

## Goals
- B1. Judge each short-list candidate on its own, using only the evidence shown, and return a verdict with a short rationale and citations that can be checked.
- B2. Make citations verifiable by construction: the model cites chunk and edge IDs it was shown; PMIDs and quotes are taken from stored data, never typed by the model.
- B3. Select exactly the top 10 (fewer only if fewer deserve it), deduplicated by disease concept, with a documented cap on already-known diseases.
- B4. Label every answer as approved indication, investigational, literature-reported or novel, so a reader can tell rediscovery from discovery.
- B5. Produce the stable `DrugDiseaseGraphRag` output contract (`DrugDiseasePrediction`) with additive optional fields, so the CTD post-hoc check and any consumer keep working.
- B6. Report grounding metrics that carry information (valid citations, evidence support), not the near-vacuous groundedness of the first agent.
- B7. Run as a separate engine alongside the shipped agent, so nothing regresses until the owner chooses to switch.

## Non-goals
- A refute pass, an iterative tool loop or any multi-turn agent behaviour (later, optional).
- Learning or tuning judge calibration. There is no evaluation track; confidence is an ordinal mapping, stated as such.
- Changing retrieval, grouping or tier rules.
- Removing or rewriting `src/agents/pipeline.py`.
- Evaluation against CTD beyond the existing optional single-drug printout.

## Success criteria
- For aspirin the engine prints exactly 10 answers (or fewer with a stated reason), each with status, verdict, rationale, signals and valid citations; no answer is supported only by a gene-disease link.
- Every cited chunk or edge ID in the output was shown to the judge for that candidate; invalid IDs are removed and counted, never passed through.
- With the default cap, at most 5 answers are approved indications or literature-reported unless fewer than 5 novel/investigational candidates are available, and the audit says when the cap was relaxed.
- A judge failure on one candidate does not abort the run, and never promotes that candidate.
- The old CLI and agent behave exactly as before.

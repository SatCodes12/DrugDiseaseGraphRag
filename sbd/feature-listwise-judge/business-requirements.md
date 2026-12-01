# Business Requirements: listwise judge

## Problem
The pointwise judge (sbd/feature-judge-selection) rates each short-list candidate alone, in about 30 separate calls. The first live run on aspirin showed what that cannot do:
- mask mode: every mechanism-only filler was rated weak, yet all six reached the top 10 because nothing ranked them against each other;
- open mode: colorectal carcinoma (4 positive PMIDs, one no-effect finding about survival in diagnosed patients) was demoted below weaker candidates, because verdicts are given to candidates in isolation and then outrank funnel order;
- known-only candidates with no evidence were rated supported.

## Goal
Give the model the whole funnel output at once, as text, so it can compare candidates and rank them, in one call per drug. Running a drug name produces the final top 10 in one pass: funnel, one judge call, then deterministic checks and selection.

## Success
- One LLM call per drug (plus one retry) instead of one per candidate.
- Every short-list candidate gets a verdict, rationale and rank; a candidate the model omits is flagged, never silently promoted.
- Citations are still verified in code (ids shown, quote verbatim, PMIDs from stored data). A hallucinated id cannot reach the output.
- Known status and the known cap stay deterministic code, not model opinion.
- The pointwise judge stays available; listwise is opt-in until compared on aspirin (no evaluation data exists, so the comparison is a manual read).

## Out of scope
Tool loop with drill-down (phase F), changing the funnel, changing the output contract, making listwise the default.

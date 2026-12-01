# Functional Requirements: Judge, selection and funnel engine

## Entry points
- F1. `run_funnel_agent(drug_name, *, settings, mask_known=False, model=None) -> FunnelAnswer` in `src/agents/funnel_agent.py`, and a CLI `uv run python -m src.agents.funnel_cli "<drug>" [--mask-known] [--model ID] [--known-cap N]`.
  The existing `src.agents.cli` and `pipeline.py` are not modified in behaviour.
- F2. `FunnelAnswer` holds `prediction: DrugDiseasePrediction` (at most `agent_final_n` = 10 associations), `funnel: FunnelResult`, `judgments: dict[disease_id, Judgment]`, `check: CitationReport`, and an `audit` dict.

## Judge
- F3. One LLM call per short-list candidate, run concurrently up to `judge_concurrency` (default 5), via PydanticAI with `temperature` 0 and `retries` 1. The judge never sees other candidates (pointwise), which avoids position bias.
- F4. Judge input per candidate: drug name; candidate label and aliases; `known_status` and clinical phase; the positive-literature quotes with their edge IDs; negative evidence (type, polarity, strength, quote when available);
  mechanism summary (target symbols, number of targets, gene-disease sources, edge IDs); flags; the retrieved chunks with raw chunk IDs, tier label and text truncated to `judge_chunk_chars` (default 900).
  Mechanism-only and vector-only candidates are labelled as such in the input.
- F5. Judge output (`Judgment`): `verdict` in {`supported`, `weak`, `unsupported`, `contraindicated`}; `mechanism_consistent` (bool or null when the evidence does not say); `rationale` (1-3 sentences);
  `cited_chunk_ids` (subset of the chunk IDs shown); `cited_edge_ids` (subset of the edge IDs shown); `key_quote` (a verbatim span of a cited chunk or of a shown stored quote, or null).
- F6. Prompt rules: a gene-disease association alone does not show therapeutic relevance; a known indication must be reported as known, not as a discovery; adverse effects and trials showing no benefit lower the verdict
  (`contraindicated` for harm, `unsupported` for no benefit); cite only IDs shown; do not state PMIDs; if the evidence does not address the drug-disease question, say `weak` or `unsupported`.
- F7. A call that fails or returns invalid structure after its retry yields verdict `weak`, `rationale` "not judged", flag `judge_failed`; it is counted and never promoted above candidates that were judged `supported`.

## Deterministic citation check (SelfCheck)
- F8. After each judgment: drop cited chunk IDs not shown for that candidate; drop cited edge IDs not shown; drop `key_quote` unless it is a whitespace/case-normalized substring of a cited chunk or a shown stored quote.
  Counts of dropped items are recorded.
- F9. PMIDs in the output are read from the payloads of valid cited chunks and from the literature edges of valid cited edges; the model's text is never parsed for PMIDs.
- F10. A `supported` verdict with no valid citation left (no chunk, no edge) is downgraded to `weak` and flagged `no_valid_citation`.
- F11. `CitationReport`: cited chunk IDs total / valid; cited edge IDs total / valid; `evidence_support` = share of final answers with at least one valid citation; edge IDs also verified to still exist in Neo4j (`edge_exists`).

## Known status
- F12. `known_status` is computed by code, never by the model: `approved_indication` (known indication with clinical phase >= 0.99), `investigational` (known indication with phase < 0.99), `literature_reported` (positive extracted
  literature and no known indication), `novel` (anything else). In mask mode known indications are already removed, so only `literature_reported` and `novel` occur.

## Selection
- F13. Eligible for the final list: verdict `supported` or `weak`. `unsupported` and `contraindicated` are excluded and listed in the audit with their rationale. Candidates with flag `adverse_only` never reach the judge.
- F14. Order: verdict (`supported` before `weak`), then the funnel `rank_key`. `confidence` is an ordinal mapping, not a probability: `supported` tier 1 = 0.85, `supported` tier 2 = 0.70, `weak` tier 1 = 0.45,
  `weak` tier 2 or 3 = 0.30; `predicted` is true for `supported` only. The mapping is a documented constant.
- F15. **Known cap.** `known_cap` (default 5, setting `agent_known_cap`) bounds the number of `approved_indication` plus `literature_reported` answers among the final 10. `investigational` and `novel` are not capped.
  Selection walks the ordered eligible list and skips a capped answer once the cap is reached; if fewer than 10 answers remain eligible after skipping, the skipped answers are added back in order until 10, and the audit records `known_cap_relaxed`.
- F16. Deduplicate by disease concept: candidates are already grouped; a selected answer lists `aliases`, and no two answers share a disease ID or an alias.
- F17. The final list has at most `agent_final_n` (10) entries. It is shorter only if fewer than 10 eligible candidates exist; the audit states the reason. Unsupported candidates are never added to pad the list.
- F18. The ranked list before the cut is kept in `FunnelAnswer.funnel.pool` and the judgments dict, so wider analysis can run without widening the answer.

## Output contract
- F19. `ScoredAssociation` gains optional fields with defaults, leaving existing fields and the stable contract untouched: `known_status`, `aliases`, `tier`, `flags`, `verdict`, `cited_chunk_ids`, `rationale`.
  `justification` carries the judge rationale; `literature_pmids` is derived per F9; `evidence_chains` is built from the cited edges (literature, known-indication and mechanism edges) with `graph_edge_id` set to the real edge ID;
  `disgenet_score` is left null and `gene_pathway_found` stays at its default (the funnel replaces them).
- F20. `DrugDiseasePrediction.reasoning` states, in two or three sentences generated by code from the audit, how many candidates were generated, judged and selected, and whether the cap was relaxed.

## CLI output
- F21. The CLI prints: stage audit, the final table (rank, disease, status, verdict, confidence, signals K/L/M/V/N, PMIDs, flags), excluded candidates with rationale (top 10 by funnel order), the citation report, and optionally the existing CTD printout
  behind `--ctd`. `--json PATH` writes the full `FunnelAnswer`.

## Settings
- F22. `judge_concurrency = 5`, `judge_chunk_chars = 900`, `agent_known_cap = 5`; model from `--model` or `model_gpt_4_1`. No other tuning knobs.

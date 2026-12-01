# Functional Requirements: Known-indication masking

- F1. `Settings.mask_known_indications: bool = False`; CLI flag `--mask-known` sets it.
- F2. Graph side: with masking on, `Neo4jGraphReader.get_known_indications` returns `[]` and
  `get_drug_overview` reports `n_known_indications = 0`.
- F3. Vector side: `HybridVectorStore.hybrid_search` accepts `exclude_evidence_types`; `get_path_evidence`
  and `search_literature` pass `["clinical_trial"]` when masking is on.
- F4. The prompt context says known indications were withheld for evaluation, not that none exist.
- F5. The CLI prints the mode (`masked` / `open`) in the header and above the CTD metrics, with the residual-leak note.
- F6. Pipeline stage log records the mode.

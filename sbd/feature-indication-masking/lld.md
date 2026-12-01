# Low-Level Design

- `src/config/settings.py`: `mask_known_indications: bool = False`.
- `src/retrieval/graph_tools.py`: `get_known_indications` early-returns `[]` when `self._settings.mask_known_indications`;
  `get_drug_overview` zeroes `n_known_indications` in that case.
- `src/vector/store.py`: `hybrid_search(..., exclude_evidence_types: list[str] | None = None)`; builds
  `models.FieldCondition(key="evidence_type", match=models.MatchAny(any=...))` into `Filter(must_not=[...])`, combined
  with the existing `must`/`should`.
- `src/retrieval/vector_tools.py`: `get_path_evidence` and `search_literature` take `exclude_evidence_types` and forward it.
- `src/agents/pipeline.py`: derive `exclude = ["clinical_trial"] if settings.mask_known_indications else None` and pass it to
  every `get_path_evidence`/`search_literature` call (including `_assess_answers`); context block wording per F4; stage log per F6.
- `src/agents/cli.py`: `--mask-known`; print mode.

## Verification
- `scripts/check_disease_resolver.py` also checks the Qdrant filter object built for `exclude_evidence_types` (no server needed)
  and the reader's masked return paths using a stub driver.
- Live: run aspirin with and without `--mask-known`; the stage log must show 0 known indications when masked.

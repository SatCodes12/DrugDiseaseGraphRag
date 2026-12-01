# Functional Requirements

- F1. `Neo4jGraphReader.get_target_path_rows(drug_id, disease_ids|None)`: one row per (drug-target edge, target-ASSOCIATED_WITH-disease edge), read-only.
- F2. `find_target_paths(reader, drug_id, groups|None)`: answer id -> paths over all member disease ids of a grouped answer, de-duplicated, best first: non-toxicity before PharmGKB Toxicity, then drug-target relation (INHIBITS, ACTIVATES, BINDS, MODULATES, INTERACTS_WITH, METABOLIZES), then gene-disease source. `None` checks every disease reachable through a target. A disease with no path maps to [].
- F3. `pathway_cell(paths)`: "None", or the best path rendered `DRUG -REL-> TARGET -ASSOCIATED_WITH(source[, toxicity])-> DISEASE`, plus "(+N more; targets: ...)".
- F4. `run_funnel_agent` fills `FunnelAnswer.target_paths` for the selected answers (skipped when the reader has no such method, e.g. offline stubs); audit `answers_with_target_path`.
- F5. `funnel_cli` adds a "Target pathway" column; `--json` adds `target_paths`.
- F6. `python -m src.retrieval.pathway_cli DRUG [--disease NAME ...] [--all-paths]`: diseases linked to the drug (any 1-2 hop path) or the named ones, with path count and cell; names not linked are reported.

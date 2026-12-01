# Low-Level Design

- `src/retrieval/graph_tools.py`: `get_target_path_rows`, `get_drug_disease_ids`.
- `src/retrieval/pathway_tools.py`: `TargetPath` (render, sort_key, toxicity via `pgkb_category`), `find_target_paths`, `pathway_cell`.
- `src/retrieval/pathway_cli.py`: standalone CLI.
- `src/agents/funnel_agent.py`, `funnel_cli.py`: wiring, column, JSON field.

Checks: offline with a fake reader (None cell, toxicity sorts last, INHIBITS preferred, group members merged, `None` = all diseases). Live: `pathway_cli "aspirin"` and `funnel_cli "aspirin" --judge listwise --known-head 5`.

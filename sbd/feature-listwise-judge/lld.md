# Low-Level Design

## `src/agents/judge.py`
- `ListItem(Judgment)`: adds `disease_id: str`, `rank: int` (>= 1).
- `ListwiseOutput(BaseModel)`: `items: list[ListItem]`.
- `LISTWISE_PROMPT`: the pointwise rules plus the cross-candidate rules (F5).
- `build_listwise_prompt(packets) -> str`: header `=== CANDIDATE id=<representative_id> ===` then `packet.text`, per candidate, in the given order.
- `judge_listwise(packets, *, model) -> ListwiseResult` with `judgments: dict[id, Judgment | None]`, `ranks: dict[id, int]`, `ignored`, `missing`, `prompt_chars`. Agent with `output_type=ListwiseOutput`, retries=1. Ranks are renumbered by (model rank, prompt order) so duplicates and gaps do not matter. Any exception gives all `None` and no ranks.

## `src/agents/selection.py`
- `select(..., ranks: dict[str, int] | None = None)`. Sort key with ranks: `(judge_failed, ranks.get(id, inf), funnel_rank_key)`; without ranks the existing `(VERDICT_RANK, judge_failed, funnel_rank_key)`. Applied at both sort sites.

## `src/agents/funnel_agent.py`
- `judge_mode` argument; listwise branch builds the same `JudgePacket`s, calls `judge_listwise`, runs the same per-candidate `check_judgment` loop, then `select(ranks=...)`. Audit keys `judge_mode`, `listwise_ignored`, `listwise_missing`, `listwise_prompt_chars`.

## `src/agents/funnel_cli.py`
- `--judge` option passed through; the table shows the model rank in listwise mode.

## Offline checks (`scripts/check_listwise_judge.py`, fake model)
- prompt contains every candidate header and each packet text once;
- unknown id ignored and counted; duplicate id keeps the first; missing candidate gets None, flagged `judge_failed`, ordered last;
- a chunk id shown only for candidate A and cited under candidate B is dropped;
- `select(ranks)` orders by model rank even when a `weak` outranks a `supported`; known cap and unsupported exclusion still hold;
- `select` without ranks is unchanged;
- a model exception yields all-None, funnel order, no raise;
- end to end through `run_funnel_agent(judge_mode="listwise")` makes exactly one model call.

## Live
`funnel_cli "aspirin" --judge listwise --json out.json` and the same with `--judge pointwise`; read both top 10 against rationales. A manual read, not a measurement.

# High-Level Design

```
drug name
  |
  v
resolve drug (Neo4j)  ->  run_funnel (read-only: candidates, groups, tiers, short list <= 30, evidence)     [feature-retrieval-funnel]
  |
  v
build judge packets (per candidate: signals, quotes, edge ids, chunks with raw ids, known_status)
  |
  v
pointwise judge (PydanticAI, parallel <= 5)  ->  Judgment per candidate
  |
  v
deterministic citation check: drop unseen ids, verify quote, derive PMIDs from stored data, downgrade unsupported 'supported'
  |
  v
select: eligible = supported | weak ;  order by (verdict, funnel rank_key) ;  known cap ;  dedupe ;  <= 10
  |
  v
map to DrugDiseasePrediction (additive optional fields)  +  CitationReport + audit
  |
  v
funnel_cli prints table, excluded candidates, citation report   (optional CTD printout)
```

Module layout
| Module | Role |
|---|---|
| `src/agents/judge.py` | `Judgment` model, prompt, packet builder, parallel `judge_candidates`, deterministic citation check |
| `src/agents/selection.py` | `known_status`, ordinal confidence, known-cap selection, mapping to `ScoredAssociation` (pure functions) |
| `src/agents/funnel_agent.py` | Orchestration: resolve drug, funnel, judge, select, report; `FunnelAnswer` |
| `src/agents/funnel_cli.py` | Entry point and printing |
| `src/schemas/prediction.py` | Optional additive fields on `ScoredAssociation` |

Design choices
- **Pointwise, not listwise.** Each candidate is judged alone against its own evidence, so a strong neighbour cannot inflate it and results do not depend on list order. Cost is one bounded call per short-list entry (about 30), parallel.
- **The model judges and cites; code verifies and derives.** IDs the model cites must be IDs it was shown; PMIDs, quotes and edge IDs in the output come from stored data. This replaces the old "groundedness" (the model copying IDs it was handed)
  with a check that can fail.
- **Rules decide the order, the judge decides eligibility.** The judge cannot raise a candidate above what its evidence supports (`supported`/`weak` only), and funnel rules order candidates within a verdict.
  No blended learned score exists; the ordinal confidence mapping is explicit and labelled as such.
- **Known status is data, not opinion.** It comes from the K and L signals and the clinical phase, so it is stable across runs and cannot be argued away by a model.
- **Investigational is its own status.** OpenTargets' known-drug rows include Phase 1-3 candidates; counting them as "already known" would hide exactly the repurposing signals worth showing, so they are not capped.
- **Cap relaxes rather than starves.** If a drug has few novel candidates, the list is filled with known ones in order and the audit says so; the user never gets a short list only because of the cap.
- **Additive contract.** New fields on `ScoredAssociation` have defaults; `DrugDiseasePrediction` and its consumers are unchanged. The shipped agent remains the default CLI until the owner switches.
- **Failure never promotes.** A failed judge call produces `weak`/"not judged", visibly flagged, below judged `supported` candidates.

Interactions
- Needs the funnel's `Candidate` objects (signals with edge, chunk and quote IDs), the reader for labels and `edge_exists`, and the vector store only through the funnel.
- Mask mode is passed through to the funnel; the judge prompt tells the model nothing about the mask so verdicts stay comparable.
- Later optional stages (refute pass, bounded tool loop) can slot between judging and selection without changing this contract.

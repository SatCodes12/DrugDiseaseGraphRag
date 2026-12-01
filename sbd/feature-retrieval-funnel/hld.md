# High-Level Design

```
drug_id
  |
  +--> graph-first generator (Neo4j, Cypher)           per disease: K, L(+negative), M signals with edge ids
  |        known indications | extracted edges | Drug->Target->Disease aggregated per disease
  |
  +--> vector-first generator (Qdrant, hybrid search)   per disease: V from chunk tags, weighted by tag method
  |
  v
fuse (RRF over the two orderings) -> pool (<= 100)
  |
  v
group (greedy, one hop: SIMILAR_TO / direct SUBCLASS_OF; no chaining) -> union signals -> re-rank
  |
  v
classify: tier by count of {K, L, M}; flags (mechanism_only, vector_only, adverse_only, conflicting_evidence)
  |
  v
order: tier, then L > K > M, then documented lexicographic key
  |
  v
short list (<= 30): per member disease, scoped hybrid search -> <= 3 chunks + stored quotes
  |
  v
FunnelResult(pool, short_list, audit)  ->  funnel_cli table / JSON   (judge stage reads this later)
```

Module layout
| Module | Role |
|---|---|
| `src/retrieval/candidates.py` | `Candidate`, `Signals`, graph-first and vector-first generators, RRF fusion |
| `src/retrieval/grouping.py` | One-hop greedy grouping and signal union (pure functions) |
| `src/retrieval/funnel.py` | Classification, gate, ordering, short-list evidence, `run_funnel` |
| `src/retrieval/funnel_cli.py` | Printable review output |
| `src/retrieval/graph_tools.py` | New reader methods: per-disease drug evidence, concept links for a set of diseases |

Design choices
- **Signals, not a score.** K, L, M, V and N are separate, named facts with their edge and chunk ids. The ordering is a short list of rules, so it can be read, argued with and changed without a refit.
  With no evaluation data to tune weights, rules are the honest choice; the printed breakdown is the quality control.
- **Independent classes drive tiers.** Agreement between different kinds of evidence (a label, a paper, a mechanism) is the strongest cheap signal. Vector support is correlated with literature, so it only breaks ties.
- **Gate on type.** Gene-disease association says a target is linked to a disease, not that the drug helps. Such candidates stay visible but only fill leftover slots and are labelled.
- **Adverse is not therapeutic.** `CAUSES` and `CONTRAINDICATED_FOR` mark harms. They are excluded from the short list, not deleted, so a later stage can still show them as warnings.
- **Grouping without chaining.** The aspirin graph links its 92 diseases into a 22-member connected component through generic ancestors, so components are unusable. A representative absorbs only its direct neighbours,
  and absorbed members' neighbours stay separate.
- **Aggregation before limits.** Mechanism paths are aggregated per disease in Cypher before any `LIMIT`, avoiding the arbitrary-slice defect found in the first agent.
- **Fusion by rank.** Graph evidence and chunk votes have incomparable scales. Reciprocal-rank fusion only decides pool membership; it never touches the signals.
- **Scoped evidence only for the short list.** Per-disease searches cost a query each; running them for 30 candidates keeps cost bounded and evidence relevant.
- **Read-only and LLM-free.** The whole stage is deterministic given the stores, so it can be reviewed on real data and tested offline.

Interactions
- Reads what extraction wrote (`llm_extract` edges, quotes, `extracted_edge_ids`, tag method `extract`) and what clustering wrote (`SUBCLASS_OF`, `SIMILAR_TO`).
- Output feeds the later judge stage (pointwise judgement with chunk-id citations) and the final top-10 selection with the known-indication cap.
- The shipped agent in `pipeline.py` is untouched; mask mode reuses its `--mask-known` semantics.

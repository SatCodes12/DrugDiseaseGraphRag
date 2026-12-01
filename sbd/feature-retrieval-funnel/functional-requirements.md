# Functional Requirements: Retrieval funnel

## Inputs and outputs
- F1. `run_funnel(drug_id, drug_label, reader, store, settings, *, mask_known=False) -> FunnelResult`, plus a CLI `uv run python -m src.retrieval.funnel_cli "<drug>" [--mask-known]`.
  Read-only: no LLM call, no write to Neo4j or Qdrant.
- F2. `FunnelResult` holds `pool` (all candidates after grouping, at most `funnel_candidate_pool`, default 100, each with its rank key) and `short_list` (at most `funnel_shortlist_n`, default 30,
  with evidence attached), plus an audit (counts per stage).
- F3. A `Candidate` carries: `representative_id`, `label`, `disease_ids` (all members), `aliases` (member labels), `signals`, `tier`, `flags`, `rank_key`, `edge_ids` per signal,
  `chunk_ids`, `quotes`, and, for short-list members, `evidence` (retrieved chunks).

## Candidate generation
- F4. **Graph-first.** From Neo4j, per disease reachable from the drug:
  - known indication: direct `INDICATED_FOR` edge, with `clinical_phase` (the edge's `normalized_score`: approval 1.0 down to early phase 1 at 0.2);
  - literature: edges with `source_api = 'llm_extract'` of type `TREATS` or `PREVENTS`, with polarity, strength, distinct PMIDs, chunk ids and quotes; and negative literature edges of type `CAUSES`, `CONTRAINDICATED_FOR`, `NO_EFFECT_ON`;
  - mechanism: Drug -> Target -> Disease paths, aggregated per disease in Cypher before any `LIMIT`, with the number of distinct targets, the drug-target edge types and scores, and the gene-disease sources.
- F5. **Vector-first.** One hybrid search for the drug (`source_filter = "pubmed"`, and `exclude_evidence_types = ["clinical_trial"]` in mask mode), `funnel_vector_k` chunks (default 40).
  Each chunk votes for the diseases in its `disease_ids` with weight by tag method (`edge` 1.0, `extract` 1.0, `mesh` 0.7, `dict` 0.4) times `1 / (funnel_rrf_k + chunk_rank)`.
  Per-disease sums give a vector ranking and `vector_chunks` (count of supporting chunks).
- F6. **Fusion.** Reciprocal-rank fusion over the graph-first ordering and the vector ordering, `1 / (funnel_rrf_k + rank)` summed, default `funnel_rrf_k = 60`. The fused rank is only used to
  choose which candidates enter the pool and to break ties; it is never mixed with the signals.

## Grouping
- F7. **One-hop greedy grouping.** Process candidates in rank order. An unassigned candidate becomes a group representative and absorbs its unassigned direct neighbours that are in the pool, where a neighbour is
  a disease linked to it by `SIMILAR_TO` or by a direct `SUBCLASS_OF` edge (either direction). Neighbours of absorbed members are not absorbed (no chaining, so no giant components).
- F8. A group's signals are the union of its members' signals (edge ids, PMIDs, chunks, targets); the group is then re-ranked as one candidate. The representative is the member with the best tier,
  ties broken by the more specific disease (the child in a `SUBCLASS_OF` link), then by the larger number of supporting PMIDs. Other member labels are kept as `aliases`.

## Signals, gate and ranking
- F9. Signal classes: **K** (known indication), **L** (positive literature: at least one extracted `TREATS`/`PREVENTS` edge with polarity `positive`), **M** (mechanism: at least one drug-target edge and a target-disease edge),
  **V** (vector support: `vector_chunks >= 1`). **N** (negative literature) is recorded separately. K, L and M are the independent classes; V and N are not.
- F10. **Tier** by the number of independent classes present among K, L, M: tier 1 for two or three, tier 2 for exactly one, tier 3 for none (vector-only candidates).
- F11. **Gate.**
  - M-only candidates (mechanism and nothing else) are flagged `mechanism_only` and ranked after every L-only and K-only candidate in tier 2. Tier 3 candidates are flagged `vector_only`.
  - Short-list membership: all supported candidates (tier 1 and tier 2 without `mechanism_only`, excluding `adverse_only`) enter, up to `funnel_shortlist_n`. Only when fewer than `agent_final_n` (10) supported candidates exist
    are `mechanism_only` candidates added, then `vector_only` ones, until the short list reaches `agent_final_n` and no further. Added candidates keep their flags. On aspirin, with 13 two-signal candidates and 50 known
    indications, no filler is ever used; the fallback exists for new or obscure drugs whose only signal is a target-linked disease.
  - A candidate with adverse evidence (a `CAUSES` or `CONTRAINDICATED_FOR` edge, or a toxicity-only set of PharmGKB annotations, shown as `TOXICITY`) and neither a known indication nor positive literature is excluded from the short list,
    kept in the pool with flag `adverse_only`, even if it also has a gene-disease link: drug-specific adverse evidence outweighs a generic target-disease association.
    A disease is toxicity-only when every PharmGKB gene-disease edge to it is a Toxicity annotation; those edges then stop counting as mechanism (edges from other sources stay).
  - A candidate with `NO_EFFECT_ON` at strength `medium` or higher and no stronger positive literature moves down one tier; if it also has positive literature it is kept and flagged `conflicting_evidence`.
- F12. **Order within a tier:** L-only before K-only before M-only; then lexicographically by (literature support descending, clinical phase descending, mechanism support descending, vector chunks descending, label).
  Literature support = distinct PMIDs, then the strongest evidence strength. Mechanism support = distinct targets. Stated as rules, not weights; the order is part of the printed output.
- F13. `rank_key` is the tuple used above and is exposed so later stages sort identically.

## Evidence for the short list
- F14. For each short-list candidate and each member disease, run `hybrid_search(query = "<drug> <disease> treatment", all_entity_ids = [drug_id, disease_id], source_filter = "pubmed")`, merge results across members
  by best score, keep `funnel_evidence_per_candidate` (default 3). A chunk whose id is in the candidate's extracted-edge chunk ids is labelled tier 1, a disease-tagged chunk tier 2.
- F15. The stored quotes of the candidate's literature edges are always included, even when no chunk is retrieved for them.
- F16. Chunks are never labelled as disease-specific evidence unless they were retrieved through a disease filter.

## Mask mode
- F17. With `mask_known`, the known set (diseases with `INDICATED_FOR` from the drug) is read from the graph, every candidate group containing a known disease is removed from the pool, `K` is not used as a signal,
  and `clinical_trial` chunks are excluded. Extracted literature edges stay visible: a literature-reported disease is not removed unless it is also in the known set.

## Settings and output
- F18. Settings: `funnel_candidate_pool = 100`, `funnel_shortlist_n = 30`, `funnel_vector_k = 40`, `funnel_rrf_k = 60`, `funnel_evidence_per_candidate = 3`.
- F19. The CLI prints the stage audit (candidates per generator, after fusion, groups formed, tier counts, flags), then the short list as a table: rank, label, aliases, tier, signals (K, L, M, V, N) with counts, flags.
  `--json` writes the full `FunnelResult`.
- F20. Failures: if the graph read fails the funnel returns an empty result with an error in the audit; if the vector search fails, graph-first candidates are still returned and the audit says the vector side was skipped.

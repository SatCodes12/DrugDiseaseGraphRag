# Business Requirements: Concept clustering and `SIMILAR_TO` links

Status: proposed. Parent design: `agent-architecture-v3-proposal.md` §3.3. Builds on `feature-disease-canonicalization` (shipped in code, not yet run end to end) and `feature-literature-graph-extraction` (spec only).

## Problem
Canonicalization merges diseases that share an ontology ID. It does not relate diseases that are close but not identical. In the aspirin run, venous thrombosis, venous thromboembolism and thromboembolism are separate nodes with nothing between them, so:

- one clinical condition fills several top-10 slots;
- a search that reaches one of them cannot reach its relatives, so evidence attached to a neighbour is invisible;
- diseases that only the literature layer introduces (see the extraction feature) arrive as isolated nodes with no relation to anything already in the graph.

Ancestors are stored on each node as a list, but nothing in the graph uses them, and some diseases (HP/EFO phenotype records) have none.

## Goals
- B1. Represent the ontology hierarchy among the diseases already in the graph, so "is a kind of" can be traversed.
- B2. Link diseases that are similar by name but not identical or hierarchically related, with a score, clearly marked as inferred.
- B3. Keep disease nodes in one vector index inside Neo4j so a disease's nearest neighbours can be fetched by a query.
- B4. Never merge nodes on similarity alone. Merging stays with ontology IDs (canonicalization).
- B5. Make link quality reviewable without a labelled evaluation set: a run prints the score distribution and example pairs.
- B6. Give retrieval a small, tested read API to expand a disease to its neighbours, for later use by candidate generation and the agent's tool loop.

## Non-goals
- Using the links to generate candidates, score, or rank (separate feature: graph-first and vector-first candidate generation).
- Embedding drugs, targets or pathways.
- Learning an embedding or a link-prediction model from the graph.
- Tuning thresholds against ground truth. The project has dropped the evaluation track; defaults are conservative and adjustable.
- Rewriting or deleting existing nodes. Linking only adds edges and one property.

## Success criteria
- After linking, `MATCH (a:Disease)-[:SIMILAR_TO]-(b:Disease)` returns pairs, none of which share a canonical ID (those are already merged).
- Every `SIMILAR_TO` edge has a score, a method and a model name; every `SUBCLASS_OF` edge connects two diseases that exist in the graph.
- Re-running linking creates no duplicate edges.
- A pair of clearly unrelated diseases is not linked at the default settings (checked by reading the printed examples, not measured).
- Ingestion completes when the embedding model, the vector index or Neo4j's vector support is unavailable (graceful skip with a warning).

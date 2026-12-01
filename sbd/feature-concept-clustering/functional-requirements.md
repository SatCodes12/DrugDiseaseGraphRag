# Functional Requirements: Concept clustering and `SIMILAR_TO` links

- F1. **Concept identity.** The canonical disease ID is the concept ID. Nodes already merged by canonicalization are one concept. No separate
  `concept_id` property or Qdrant payload field is added; chunk `disease_ids` already carry the canonical ID. Linking never merges nodes.
- F2. **`SUBCLASS_OF` edges.** For each `Disease` node, link it to those of its stored `ancestors` that exist as `Disease` nodes in the graph,
  keeping only the nearest ones (transitive reduction): ancestor `a` is kept for child `c` unless another ancestor of `c` present in the graph
  itself has `a` among its ancestors. Direction: child to parent. No new nodes are created for ancestors that are not already in the graph.
- F3. **Entity embedding.** Each `Disease` node gets an `embedding` property computed from its label with a biomedical entity-name encoder
  (`Settings.entity_embedding_model`, default SapBERT), L2-normalized, plus `embedding_model` recording which model produced it.
  Nodes whose model differs from the current setting are re-embedded.
- F4. **Vector index.** A Neo4j vector index `disease_embedding` over `Disease.embedding` (cosine, dimension from settings) is created if absent.
- F5. **`SIMILAR_TO` candidates.** For each disease touched in this run, fetch its `similar_to_top_k` nearest neighbours from the index,
  excluding itself and any disease sharing its canonical ID or related to it by `SUBCLASS_OF` in either direction.
- F6. **Acceptance.** A candidate pair is kept only if all hold:
  1. cosine score is at least `similar_to_min_score`;
  2. when `similar_to_mutual` is on (default), each is in the other's top-k;
  3. neither label is empty or shorter than 4 characters after normalization.
- F7. **Edge content.** One undirected-in-meaning edge per pair, stored once in a deterministic direction (lower id to higher id), with
  `source_api = "concept_link"`, `score`, `method = "embedding"`, `model`, `shared_ancestors` (list of ancestor IDs both nodes list), `inferred = true`.
- F8. **Re-run behaviour.** Edges are MERGEd on (pair, `source_api`); scores are overwritten. Edges from an earlier run whose pair no longer
  passes acceptance are removed for the diseases touched in this run, so stale links do not persist after a threshold or model change.
- F9. **Scope per run.** After ingestion, the run covers the diseases written for that drug (including any added by extraction), but neighbours
  are searched across every `Disease` node in the database, so links accumulate across drugs. A standalone entry point can relink all diseases.
- F10. **Audit output.** Print: diseases embedded, reused, skipped; `SUBCLASS_OF` edges written; candidate pairs, accepted pairs, rejected
  by reason (`below_score`, `not_mutual`, `short_label`, `already_related`); score quantiles (min, median, 90th, max) of accepted pairs;
  the 10 highest-scoring and the 10 lowest-scoring accepted pairs as `label A | label B | score | shared ancestors`.
- F11. **Failure isolation.** Missing Neo4j vector support, a model load error, or an index error logs a warning and skips the stage.
  `SUBCLASS_OF` linking does not need embeddings and still runs.
- F12. **Read API** on `Neo4jGraphReader`:
  - `get_concept_neighbors(disease_id, *, min_score=None, limit=10) -> list[ConceptNeighbor]` returning `SIMILAR_TO` neighbours with score and shared ancestors;
  - `get_concept_family(disease_id, *, up=1, down=1) -> ConceptFamily` returning parents and children via `SUBCLASS_OF` within the hop limits;
  - `expand_concepts(disease_ids, *, include_similar=True, include_hierarchy=True, min_score=None) -> dict[str, set[str]]` mapping each input disease to its related disease IDs.
  All three return IDs and labels only; they do not rank or filter by drug.
- F13. **Marked as inferred.** Retrieval code must be able to tell links from curated facts: `SIMILAR_TO` carries `inferred = true`, and
  neither relationship type is ever counted as drug-disease evidence.
- F14. **Switch and entry points.** `Settings.link_concepts` (default off until a manual run has been reviewed). Runs as a step in
  `push_hybrid` after the Neo4j write, and standalone as `uv run python -m src.graph.link_concepts [--all]`.

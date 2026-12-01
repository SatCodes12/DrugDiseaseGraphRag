# Low-Level Design

## Settings (`src/config/settings.py`)
```
link_concepts: bool = False
entity_embedding_model: str = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"   # id from memory: confirm it exists and loads
entity_embedding_dim: int = 768
disease_vector_index: str = "disease_embedding"
similar_to_top_k: int = 5
similar_to_min_score: float = 0.75        # uncalibrated; 0.85 linked nothing on the aspirin graph (see Findings)
similar_to_mutual: bool = True
```
The Hugging Face model id above is from memory and unverified: the first implementation step confirms that it exists, loads with
`transformers.AutoModel`, and that its CLS-token embeddings are the intended output.

## `src/schemas/graph.py`
- `EdgeType` += `SUBCLASS_OF`, `SIMILAR_TO` (and `coerce_edge_type` strings). They are written directly by the concept stage, not by `GraphBuilder`.

## `src/graph/concepts.py` (new)
Pure functions (unit-testable without Neo4j or a model):
```python
@dataclass
class DiseaseNode:
    id: str                       # "DISEASE:MONDO_0005399"
    label: str
    ancestors: list[str]          # ontology ids as stored: "EFO_0000540"
    embedding: list[float] | None
    embedding_model: str | None

def direct_subclass_edges(nodes: list[DiseaseNode]) -> list[tuple[str, str]]:
    """(child_id, parent_id) pairs: nearest ancestors present in `nodes`, via transitive reduction."""

def accept_pairs(candidates: dict[str, list[tuple[str, float]]], *, min_score, mutual, related, labels)
        -> tuple[list[SimilarPair], Counter]:
    """candidates: id -> [(neighbour_id, score)] from the index. Returns accepted pairs (deduplicated, lower id first)
    and a rejection counter keyed below_score | not_mutual | short_label | already_related."""

def shared_ancestors(a: DiseaseNode, b: DiseaseNode) -> list[str]
def score_quantiles(scores: list[float]) -> dict[str, float]    # min, median, p90, max
```
- `direct_subclass_edges`: build `present = {strip prefix of node.id}`; for child `c`, `P = [a for a in c.ancestors if a in present]`; drop `a` from `P` if any
  other `b` in `P` has `a` in `ancestors_of[b]`. Emit `(c.id, "DISEASE:"+a)`. Self-links and duplicates removed.
- `already_related` = a `SUBCLASS_OF` edge exists between the pair (either direction) in the set produced above or already in the graph.

Neo4j and model side:
```python
class EntityEmbedder:
    def __init__(self, settings): ...         # loads lazily; CLS-token pooling, L2 normalize, batch 64
    def embed(self, labels: list[str]) -> list[list[float]]

class ConceptLinker:
    def __init__(self, settings, driver=None, embedder=None)
    def run(self, touched_ids: list[str] | None) -> LinkAudit      # None = all diseases
```
`ConceptLinker.run` steps:
1. Read nodes: `MATCH (d:Disease) RETURN d.id, d.label, d.ancestors, d.embedding, d.embedding_model`.
2. `direct_subclass_edges(all nodes)` -> write with
   `MATCH (c:Disease {id:$c}),(p:Disease {id:$p}) MERGE (c)-[r:SUBCLASS_OF {source_api:'concept_link'}]->(p) SET r.method='ontology'`.
   Removal of stale `SUBCLASS_OF` concept_link edges for touched diseases whose pair is no longer produced.
3. Embedding (skipped with a warning if the model fails to load): embed labels of nodes with no embedding or a different `embedding_model`;
   store via `CALL db.create.setNodeVectorProperty(n, 'embedding', $vec)`; `SET n.embedding_model = $model`.
4. `CREATE VECTOR INDEX {name} IF NOT EXISTS FOR (d:Disease) ON (d.embedding) OPTIONS {indexConfig: {`vector.dimensions`: $dim, `vector.similarity_function`: 'cosine'}}`
   (index name and dimension are validated settings, not user input). A failure here (older Neo4j, no vector support) logs and skips steps 5-8.
5. For each touched disease with an embedding: `CALL db.index.vector.queryNodes($index, $k, $vec) YIELD node, score` with `k = top_k + 3`
   to leave room after dropping itself and related nodes; keep the first `top_k` that survive filtering. For mutual checking, run the same query
   from each neighbour's stored embedding (cached per run).
6. `accept_pairs(...)` with `related` built from step 2 plus existing `SUBCLASS_OF`; same-canonical-ID pairs cannot occur but are guarded anyway.
7. Write accepted pairs:
   `MATCH (a:Disease {id:$a}),(b:Disease {id:$b}) MERGE (a)-[r:SIMILAR_TO {source_api:'concept_link'}]->(b)
    SET r.score=$score, r.method='embedding', r.model=$model, r.shared_ancestors=$shared, r.inferred=true`.
   Then delete `concept_link` `SIMILAR_TO` edges incident to touched diseases that were not accepted this run.
8. Return and print `LinkAudit` (F10).

Constraint note: `Neo4jWriter.ensure_constraints` already covers `Disease.id`; no new constraint. The vector index is created by the linker, not the writer.

## `src/graph/link_concepts.py` (new entry point)
`uv run python -m src.graph.link_concepts [--all]`: builds `Settings`, runs `ConceptLinker.run(None)` when `--all`, otherwise relinks diseases that have no
embedding. Prints the audit.

## `src/graph/push_hybrid.py`
After `write_graph` (and `write_unresolved` once extraction exists): if `settings.link_concepts`, call
`ConceptLinker(settings).run([e.id for e in graph.entities_by_type(EntityType.DISEASE)])` inside try/except; print the audit.

## `src/retrieval/graph_tools.py`
Dataclasses `ConceptNeighbor(id, label, score, shared_ancestors)` and `ConceptFamily(parents, children)` and the three reader methods from F12:
- neighbours: `MATCH (d:Disease {id:$id})-[r:SIMILAR_TO]-(n:Disease) WHERE $min IS NULL OR r.score >= $min RETURN n.id, n.label, r.score, r.shared_ancestors ORDER BY r.score DESC LIMIT $limit`
- family: `MATCH p=(d:Disease {id:$id})-[:SUBCLASS_OF*1..$up]->(a:Disease)` for parents and the reverse direction with `$down` for children. Hop limits are
  interpolated only after being validated as small ints (Cypher does not parameterize path bounds).
- `expand_concepts` combines the two for a list of IDs and returns `dict[id, set[id]]`, excluding the input IDs themselves.

## Verification (no evaluation track)
- Offline `scripts/check_concept_linking.py` with a stub embedder (hand-set vectors) and no Neo4j:
  - `direct_subclass_edges`: a chain A < B < C yields A->B and B->C but not A->C; an ancestor absent from the graph yields no edge.
  - `accept_pairs`: rejects below the floor, rejects non-mutual, rejects short labels, rejects already-related pairs, deduplicates the symmetric pair, reports reasons.
  - `shared_ancestors` and `score_quantiles` on small fixtures.
  - the Cypher strings are built from validated settings only (index name pattern `^[A-Za-z_][A-Za-z0-9_]*$`, dimension int).
- Live, by the user: ingest aspirin, run with `link_concepts=true`, read the audit. Look for the thrombosis family among accepted pairs and for implausible pairs at the bottom of the score list;
  adjust `similar_to_min_score` if the weakest pairs are wrong, then rerun (stale links are cleaned by F8).
- Check that `MATCH (d:Drug)-[r]->(t:Target)` queries and the agent output are unchanged with links present (no existing query matches untyped relationships touching `Disease`;
  confirmed by search of `src/retrieval/` and `src/agents/` at design time).
- Skip path: run with Neo4j vector support unavailable or the model id wrong and confirm ingestion completes with a warning and `SUBCLASS_OF` edges still written.

## Implementation notes (2026-11-07)
- **Neighbour search is exact and in memory, not via the Neo4j index.** `plan_links` computes cosine top-k with numpy over the Disease nodes' vectors, for both the write path and the dry run.
  This makes a read-only dry run show exactly what a real run would write, and it is exact (no approximate-index recall loss). It is fine up to tens of thousands of diseases (the similarity matrix is n x n).
  The Neo4j vector index is still created on the write path so retrieval can use it later; the linker does not depend on it. Revisit if the disease count grows past about 20k.
- Top-k lists contain the k most similar nodes excluding self (not excluding already-related ones); a candidate pair is then rejected in this order: `short_label`, `already_related`, `below_score`, `not_mutual`.
- Write path deletes all `concept_link` `SUBCLASS_OF` edges and re-writes them (cheap, keeps the hierarchy exact), and deletes/re-writes `SIMILAR_TO` only for touched diseases.
- Entry points: `--drug NAME --dry-run` (in-memory graph from the public APIs, no database), `--plan-only` (reads Disease nodes, writes nothing), default (write for diseases without an embedding), `--all`.
- Offline checks: `scripts/check_concept_linking.py` (36 checks).

## Findings from the first dry run (2026-11-07, aspirin graph, 80 diseases, SapBERT)
- All-pairs cosine: median 0.27, p90 0.40, p99 0.60, max 0.96. 0.85 accepted no pair; 0.80 accepted 2 (both good); 0.75 accepted 5 (all plausible); 0.70 accepted 11 and began to include
  questionable pairs (myocardial infarction | brain infarction at 0.728). Default set to 0.75.
- Name embeddings capture wording, not clinical relatedness: deep vein thrombosis | venous thromboembolism scored 0.749, pulmonary embolism | venous thromboembolism 0.62 and arterial thrombosis | venous thromboembolism 0.64 (neither links).
  `SUBCLASS_OF` from stored ancestors produced 15 sensible edges, plus one doubtful one inherited from ancestor data (nasopharyngeal carcinoma -> respiratory tract infectious disorder).

## First live write (2026-11-08, aspirin, threshold 0.75)
- 92 diseases (80 from curated sources plus 12 added by literature extraction), all embedded; vector index `disease_embedding` ONLINE. 33 `SUBCLASS_OF` edges, 6 `SIMILAR_TO` (scores 0.776-0.831), 25 candidates rejected as already related, 289 below the floor.
- New accepted pair thanks to extraction: Arterial thrombosis | thrombotic disease (0.796). deep vein thrombosis | venous thromboembolism scored 0.749, just under the 0.75 floor, so the thrombosis family is still not linked; the floor was not tuned to catch it.

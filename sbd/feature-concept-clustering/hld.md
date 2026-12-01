# High-Level Design

```
push_hybrid._run
  build graph -> chunks -> (extract literature graph) -> Neo4jWriter.write_graph        (existing and planned steps)
        |
        v
link_concepts(settings, touched_disease_ids)                                            [new, if settings.link_concepts]
   1. read Disease nodes (id, label, ancestors, embedding, embedding_model) from Neo4j
   2. hierarchy:  direct_subclass_edges(nodes)  -> MERGE (c)-[:SUBCLASS_OF]->(p)
   3. embeddings: EntityEmbedder.embed(labels of nodes missing/outdated) -> set Disease.embedding
   4. index:      CREATE VECTOR INDEX disease_embedding IF NOT EXISTS
   5. neighbours: for each touched disease, db.index.vector.queryNodes(top_k + margin)
   6. accept:     score >= min, mutual top-k, not already related, label length
   7. write:      MERGE (a)-[:SIMILAR_TO {source_api:'concept_link', score, shared_ancestors, inferred:true}]->(b)
                  delete stale concept_link edges of touched diseases that failed acceptance this run
   8. audit:      counts, score quantiles, top and bottom example pairs
        |
        v
index chunks in Qdrant (unchanged)

Read side (later features use it):
  Neo4jGraphReader.get_concept_neighbors / get_concept_family / expand_concepts
```

Why each choice
- **Two relation types, two jobs.** `SUBCLASS_OF` is curated structure from the ontology; `SIMILAR_TO` is inferred from names. They are kept apart
  so a consumer can trust one and discount the other, and so `SIMILAR_TO` can be switched off without losing the hierarchy.
- **Hierarchy comes from stored ancestors, not new nodes.** Adding every ancestor would import generic nodes ("disease", "cardiovascular disease")
  that connect everything to everything. Only diseases already present are linked, and only to their nearest present ancestor.
- **Similarity never merges.** A name encoder will place "venous thrombosis" near "arterial thrombosis", and may place opposites close.
  Links suggest; canonical IDs decide.
- **Name encoder, not the retrieval encoder.** MedCPT is an asymmetric query/article pair built for retrieval. Comparing two short names is a symmetric task;
  SapBERT is trained on biomedical name synonymy. The model is a setting, so MedCPT's article encoder can be substituted without code change.
  Whether SapBERT's cosine scores behave sensibly at the default threshold is an assumption until the first review run.
- **Neo4j vector index (decided).** Disease embeddings live next to the nodes they describe, so one query returns neighbours. They are node properties; the
  index handles cross-drug search as the graph grows.
- **Conservative acceptance.** Score floor, mutual top-k and a small `k` keep each disease to a few strong neighbours instead of a dense cloud. Mutual top-k
  also suppresses hub diseases that are "similar" to everything.
- **No ground truth, so inspect.** The audit prints the weakest accepted pairs, because the boundary is where mistakes show first.
- **Idempotent and self-cleaning.** Pair-keyed MERGE plus removal of stale links for touched diseases keeps the graph consistent after a threshold or model change.
- **Skippable.** The stage is optional, default off, and failure of the embedding or vector side never blocks ingestion or the hierarchy edges.

Interactions
- `feature-disease-canonicalization`: supplies `ancestors` and the canonical IDs used as concept identity. Ancestor coverage is partial (phenotype records often have none), so
  those diseases get no `SUBCLASS_OF` edge and rely on `SIMILAR_TO` alone.
- `feature-literature-graph-extraction`: diseases it adds are linked here because this stage runs after the Neo4j write.
- Later candidate generation consumes the read API; the agent's tool loop exposes `expand_concept` and `neighbors` on top of it.

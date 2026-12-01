# High-Level Design

Ingestion order today: `GraphBuilder.build()` -> write Neo4j -> `push_to_qdrant` (chunk, tag, embed, index).
Extraction needs the chunks, and its edges must reach Neo4j and the chunk tags, so the chunking step moves ahead of the Neo4j write.

```
GraphBuilder.build()                      -> graph, norm, all_docs        (unchanged)
        |
        v
prepare_chunks(graph, norm, all_docs)     -> eligible docs, cited-PMID backfill, chunks (tagged from graph)
        |                                    (split out of push_to_qdrant; same behaviour)
        v
LiteratureExtractor.run(chunks, graph, norm)          [new, only if settings.extract_literature_graph]
   1. cache lookup per chunk
   2. LLMGraphTransformer.aconvert_to_graph_documents (uncached chunks, bounded concurrency)
   3. grounding gate per relationship -> drop (counted) | quarantine | accept
   4. aggregate accepted triples -> GraphEdge(source_api="llm_extract") + new Disease entities
   5. add to the in-memory KnowledgeGraph; return per-chunk extracted_edge_ids and audit
        |
        v
Neo4jWriter.write_graph(graph)            (extended: list-union properties, Unresolved nodes)
        |
        v
apply extracted tags to chunk payloads    (extracted_edge_ids, disease_ids, target_ids)
        |
        v
embed + HybridVectorStore.index_chunks    (unchanged)
```

Components
| Component | Role | New or changed |
|---|---|---|
| `src/schemas/extraction.py` | Typed result of the gate: accepted triples, quarantined mentions, audit counters | new |
| `src/graph/text_extractor.py` | `LiteratureExtractor`: transformer call, cache, grounding gate, aggregation | new |
| `src/schemas/graph.py` | New `EdgeType` members; `GraphEdge` provenance fields | changed |
| `src/graph/neo4j_writer.py` | Union-merge list props; write `Unresolved` nodes | changed |
| `src/graph/push_hybrid.py`, `push_to_qdrant.py` | Orchestration reorder; call extractor | changed |
| `src/vector/chunker.py` | Accept per-chunk extracted tags | changed |
| `src/data/disease_resolver.py` | Reused unchanged (name path) | reused |
| `src/config/settings.py` | Extraction settings | changed |

Design choices
- **The transformer is only the extractor.** It returns free-text node names and string properties; it does no entity resolution and
  verifies nothing. All trust comes from the gate, so the gate is mandatory and not configurable off.
- **Resolve, don't create.** Endpoints must already be canonical, or resolve to canonical diseases. Everything else is quarantined.
  This keeps free-text strings out of the graph and keeps the shared-ID contract with Qdrant intact.
- **One edge per triple.** Using a fixed `source_api` and union-merging provenance means extra supporting chunks strengthen an edge
  instead of multiplying it, and `edge_id_of` keeps its existing format.
- **Precision over recall.** Drops are counted, not repaired. A visible drop rate replaces measured accuracy.
- **Cached, bounded, optional.** Cache by content hash, bounded concurrency and chunk count, default off.
- **Conflicts are kept.** Disagreeing polarity is recorded as `conflicting`, left for the scorer or judge to weigh.
- **Order matters for Qdrant.** Extracted tags must be on the payload before indexing, otherwise the vector side cannot find the new edges.

Out of scope here, planned next
- Concept clustering of diseases and the Neo4j vector index (`SIMILAR_TO`).
- Candidate generation from extracted edges and from chunk tags (graph-first and vector-first).

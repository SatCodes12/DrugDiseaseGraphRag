# High-Level Design

```
GraphBuilder.build() -> graph + docs
        |
        v
EntityTagger(graph)            # new: src/vector/entity_tagger.py
  - pmid index from graph edges (F1)
  - dictionary from graph target/disease labels (F3)
  - MeSH headings from doc.metadata (F2)
        |
        v
push_hybrid: fetch cited PMIDs (F4) -> chunk_evidence(docs, tagger) -> index_chunks
        |
        v
Qdrant payload: drug_ids, target_ids, disease_ids, edge_ids, tag_methods
        |
        v
get_path_evidence: tier 1 (target AND disease) -> tier 2 (either) -> tier 3 (drug only)
```

The tagger only ever reads the in-memory `KnowledgeGraph` for the drug being ingested, which keeps
the dictionary small (one drug's targets and diseases) and avoids a Neo4j dependency at ingestion.

Design choices
- Target and disease IDs identify a path; `edge_ids` is an additional, stricter signal that exists
  only where a PMID is cited by an edge (B3).
- Tiering instead of a hard `must` filter, so chunks tagged by only one method, and untagged
  drug-level chunks, still serve as backfill rather than returning nothing.
- Backward compatible: `chunk_evidence(docs)` without a tagger behaves as before.

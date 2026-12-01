# High-Level Design

```
GraphBuilder.build()
  fetch docs (OpenTargets, ChEMBL, DGIdb, PharmGKB, Reactome, DisGeNET)
        |
        v
_canonicalize_diseases(docs)           # new
  distinct (disease_id, disease_name) -> DiseaseResolver.resolve_many  (cache + semaphore)
  -> merge by shared MeSH / cross-reference -> rewrite doc.disease_id / disease_name
        |
        v
_normalize_to_graph(...)               # Disease entity attrs: mesh_ids, umls_cuis, ancestors, ...
        |
        +--> Neo4jWriter (Disease nodes carry xrefs)
        +--> EntityTagger / chunker (canonical disease ids in Qdrant payload)

Evaluation: Neo4jGraphReader.get_disease_mesh_ids(ids) -> evaluate_prediction(..., disease_mesh_ids)
```

Design choices
- Resolve at ingestion, in memory, before the graph exists. One change point fixes Neo4j and Qdrant together.
- OpenTargets GraphQL is the resolver backend: the project already depends on it, and its `disease` type
  exposes `dbXRefs`, `synonyms` and `ancestors`. Probed live: searching by a UMLS CUI returns nothing, so UMLS
  ids resolve by name search plus a CUI check on the returned record.
- Precision over recall: no fuzzy acceptance. An unresolved disease is left as-is rather than mis-merged.
- No `pyarrow`/`pandas` in the environment, so the OpenTargets bulk Parquet disease dataset is not used.
- Re-ingestion is the migration path. Old non-canonical nodes and chunks are not rewritten in place.

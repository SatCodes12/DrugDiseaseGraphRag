# Functional Requirements: Disease canonicalization

- F1. A `DiseaseResolver` maps `(source disease_id, disease_name)` to a `ResolvedDisease`
  (canonical OpenTargets id, label, MeSH ids, UMLS CUIs, ancestors) or `None`.
- F2. Resolution order, first success wins:
  1. source id is an OpenTargets-style id (`EFO_`, `MONDO_`, `HP_`, `Orphanet_`, ...): look it up directly.
  2. source id is `UMLS:<CUI>`: search by name, accept only a hit whose cross-references contain that CUI.
  3. name only: search by name, accept only an exact normalized match on the label or an exact synonym.
  Never accept a fuzzy top hit; an unresolved disease keeps its source id.
- F3. Records that share a MeSH id, or that cross-reference each other, merge to one concept.
  The representative prefers `MONDO_` over `EFO_` over other prefixes.
- F4. `GraphBuilder.build()` rewrites `doc.disease_id`/`disease_name` to the canonical values before
  normalizing to the graph, keeping the originals in `doc.metadata` (`source_disease_id`, `source_disease_name`).
  Because `EntityTagger` and the Qdrant chunker read the same graph, both stores get canonical ids.
- F5. Disease entities gain attributes: `mesh_ids`, `umls_cuis`, `ancestors`, `source_ids`, `canonical` (bool).
- F6. Lookups are concurrent (bounded) and cached on disk, so re-ingesting does not repeat network calls.
- F7. Any resolver failure is logged and ignored per disease; it never aborts ingestion.
- F8. CTD matching: `evaluate_prediction` accepts a `disease_id -> {MeSH ids}` map (read from the graph);
  a predicted disease matches by ID tier when its MeSH ids intersect the CTD therapeutic set.
- F9. When the model omits `disease_id`, the pipeline fills it from the matched graph path.
- F10. Controlled by `Settings.canonicalize_diseases` (default on).

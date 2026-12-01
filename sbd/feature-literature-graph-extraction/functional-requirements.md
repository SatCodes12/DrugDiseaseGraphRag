# Functional Requirements: Literature graph extraction

- F1. **Input.** The PubMed prose chunks produced by `chunk_evidence` for the drug being ingested. PharmGKB annotations and the other structured
  association docs are not sent to the extractor: they already become graph edges from their fields, and extracting them produced PMID-less edges
  and SNP identifiers as genes (first live run).
- F2. **Extractor.** `LLMGraphTransformer` (`langchain-experimental`) over a chat model from `Settings.extraction_model`, temperature 0,
  `strict_mode=True`. One LangChain `Document` per chunk, with `chunk_id` and `pmid` in its metadata so every result maps back to its chunk.
- F3. **Closed schema.**
  - Node types: `Drug`, `Gene`, `Disease`, `Pathway`.
  - Allowed relationships (subject, relation, object): `Drug TREATS Disease`, `Drug PREVENTS Disease`, `Drug INHIBITS Gene`,
    `Drug ACTIVATES Gene`, `Drug CAUSES Disease`, `Drug CONTRAINDICATED_FOR Disease`, `Drug NO_EFFECT_ON Disease`,
    `Gene ASSOCIATED_WITH Disease`, `Gene PART_OF Pathway`.
  - Relationship properties requested: `polarity`, `quote`, `evidence_strength`.
  - Prompt instruction: extract only what the text states, copy the supporting sentence verbatim into `quote`, do not infer. `CAUSES` is for harms the drug produces only; a drug that reduces or prevents a disease is never `CAUSES`. A `Disease` is a disease, disorder or clinical condition, never a drug effect
    (analgesia, anticoagulation), drug class or procedure. A `Drug` is one single drug, never a combination or regimen.
- F4. **Grounding gate.** Every extracted relationship passes all of the following or is dropped, and the drop reason is counted:
  1. `quote` is present and is a substring of the chunk text after whitespace and case normalization (`bad_quote`);
  2. `polarity` normalizes to `positive`, `negative` or `neutral`, and `evidence_strength` to `high`, `medium` or `low` (`bad_property`);
  3. the Drug mention contains the ingested drug's name or a synonym as a whole word, case-insensitively, so "Low-Dose Aspirin" is accepted and "Hydroxyurea" is not (`other_drug`);
     a subject that names a combination or regimen (contains plus, and, with, without, combined, combination, followed, versus, vs, or, then, or one of `+ / & , ;`)
     is dropped even if it contains the drug, so "Ticagrelor Plus Aspirin" is not credited to aspirin alone (`combination_drug`);
  4. the Disease mention resolves through `DiseaseResolver` by name to a canonical disease, using the exact-label or exact-synonym rule
     already in force (`unresolved_disease`);
  5. a Gene mention matches an existing `TARGET` node by symbol, case-insensitively (the transformer title-cases node ids, e.g. "Nf-Kb"). Aliases such as COX-1 for PTGS1 are **not** resolved in this version (`unresolved_gene`);
  6. a Pathway mention matches an existing `PATHWAY` node by normalized label (`unresolved_pathway`).
- F5. **Quarantine.** Mentions that fail steps 4-6 are recorded as `Unresolved` nodes linked to the chunk, with mention text and type,
  so they can be reviewed. Nothing reads `Unresolved` nodes during ranking.
- F6. **Edge model.** Relationship types `TREATS`, `PREVENTS`, `NO_EFFECT_ON`, `CONTRAINDICATED_FOR`, `CAUSES` are added to `EdgeType`.
  Extracted edges use `source_api = "llm_extract"`, so one triple yields one edge regardless of how many chunks support it.
- F7. **Aggregation.** When several chunks support the same triple, the edge keeps the union of `chunk_ids` and `pmids`, up to three
  `quotes`, the strongest `evidence_strength`, and a `support_count`. If polarities disagree, polarity is `conflicting` and the edge is
  kept, not resolved.
- F8. **Provenance on every extracted edge:** `evidence_type = "literature_extracted"`, `chunk_ids`, `pmids`, `quotes`, `polarity`,
  `evidence_strength`, `support_count`, `extractor_model`, `extracted_at`.
- F9. **New disease nodes.** A resolved disease not yet in the graph is added as a `Disease` node carrying the same attributes the
  canonicalization feature gives other diseases (`mesh_ids`, `umls_cuis`, `ancestors`, `canonical`).
- F10. **Vector payload.** Each chunk's payload gains `extracted_edge_ids`, plus the disease and target IDs of its extracted edges
  added to `disease_ids` / `target_ids` with tag method `extract`. This happens before indexing.
- F11. **Cache.** Raw extractor output is cached on disk by hash of (chunk text, schema version, provider and model, prompt version). The prompt version is bumped whenever the prompt changes (now 2).
  Unchanged chunks are not re-sent to the LLM.
- F12. **Concurrency and cost bounds.** At most `extraction_concurrency` chunks in flight; at most `extraction_max_chunks` chunks per
  drug (default 60); chunks beyond the cap are skipped and counted.
- F13. **Failure isolation.** An LLM or parsing error on a chunk is logged and counted (`extract_error`); the chunk simply yields no
  edges. A failure of the whole stage logs a warning and ingestion continues without literature edges.
- F14. **Audit output.** After the stage, print: chunks processed, from cache, errors; relationships proposed; dropped per reason;
  quarantined mentions; edges written by type.
- F15. **Switch.** `Settings.extract_literature_graph` (default off until validated by a manual run), so existing ingestion is unchanged.
- F16. **Idempotent writes.** Re-ingestion updates the same edges; list properties are unioned, not overwritten.

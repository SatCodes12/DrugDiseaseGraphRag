# High-Level Design

One flag, `Settings.mask_known_indications`, read in three places:

```
CLI --mask-known -> Settings
   |-> Neo4jGraphReader        : known indications hidden (graph)
   |-> vector_tools            : exclude_evidence_types=["clinical_trial"] -> store.hybrid_search must_not (vector)
   |-> pipeline context block  : "withheld for evaluation" wording
```

Design choices
- Single source of truth in settings, so graph and vector masking cannot drift apart.
- Masking is a retrieval-time filter, not a re-ingestion: the same stores serve both modes.
- Qdrant `must_not` on the existing `evidence_type` payload field; no schema change.
- Candidate paths are unaffected: they traverse Drug -> Target -> Disease and never use `INDICATED_FOR`.

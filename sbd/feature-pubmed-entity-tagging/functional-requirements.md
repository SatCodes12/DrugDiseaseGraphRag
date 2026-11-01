# Functional Requirements

- F1. **PMID join.** For every graph edge carrying a `pmid`, the chunks of that PMID inherit the
  edge's endpoint IDs (target and/or disease) and the edge's `edge_id`
  (`source|RELATIONSHIP|target|source_api`, relationship upper-cased, matching Neo4j).
  Method label: `edge`.
- F2. **MeSH heading match.** PubMed MeSH headings are parsed from the eFetch XML into
  `EvidenceDocument.metadata["mesh_terms"]`. A heading equal (normalized) to a graph disease label
  tags that disease. Method label: `mesh`.
- F3. **Dictionary match.** Labels of the drug's own graph targets and diseases are matched in
  title+abstract with word boundaries. Target symbols shorter than 3 characters are skipped; target
  symbols are matched case-sensitively; disease labels case-insensitively. Method label: `dict`.
- F4. **Cited-PMID fetch.** PMIDs cited by graph edges but absent from the fetched documents are
  fetched from PubMed and added to the vector-eligible set.
- F5. **Payload.** Each chunk payload gains `edge_ids` (list) and `tag_methods`
  (`{entity_or_edge_id: "edge"|"mesh"|"dict"}`); `edge_ids` is populated from F1 only, never from
  text matching (B3). `edge_ids` is a keyword payload index; `ensure_collection` creates missing
  payload indexes on an existing collection.
- F6. **Tiered path retrieval.** `get_path_evidence` returns, in order, chunks tagged with BOTH
  the path's target and disease, then either, then (backfill) drug-only chunks, deduplicated, up to
  `k`. Each result records its tier in `payload["_match_tier"]`.
- F7. **Reporting.** `push_hybrid` prints how many chunks have target tags, disease tags, and
  which methods contributed.
- F8. Re-running `push_hybrid` refreshes existing points (deterministic chunk IDs).

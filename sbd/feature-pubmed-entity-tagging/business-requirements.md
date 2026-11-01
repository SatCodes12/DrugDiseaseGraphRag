# Business Requirements: PubMed entity tagging for path-scoped retrieval

## Problem
PubMed chunks in Qdrant carry only `drug_ids`; `target_ids` and `disease_ids` are always empty
(`PubMedClient` builds documents with no target or disease, and the chunker derives those IDs from
those fields). Path-scoped retrieval therefore degenerates to "any chunk for this drug", so every
candidate path for a drug draws from the same pool and only query text separates them. The
graph-to-text join promised in hybrid-graphrag-architecture.md §6 is not live for PubMed.

## Goals
- B1. Literature attached to a `Drug -> Target -> Disease` path should actually concern that
  target and disease.
- B2. Keep a record of how each tag was assigned, so tag quality can be measured and weighted.
- B3. Do not overstate evidence: a text mention is not proof a paper supports a graph edge.

## Non-goals
- Strict PMID-to-edge citation checking in SelfCheck (separate feature).
- LLM-based or PubTator-based tagging.
- Changing `EvidenceDocument` / `DrugDiseasePrediction` contracts.

## Success criteria
- After re-ingesting a drug, a majority of its PubMed chunks have non-empty `target_ids` or
  `disease_ids` (reported by `push_hybrid`).
- For a candidate path, the top retrieved chunks are tagged with that path's target and disease
  when such chunks exist.

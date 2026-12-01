# Business Requirements: Literature graph extraction

Status: proposed. Parent design: `agent-architecture-v3-proposal.md` §3.

## Problem
The graph is built only from structured sources (ChEMBL, OpenTargets, DGIdb, PharmGKB, Reactome, DisGeNET). PubMed and PharmGKB prose goes
to Qdrant and is joined to the graph only by dictionary tagging. Consequences seen in the aspirin run:

- No edge says a drug treats, prevents, causes or has no effect on a disease. A gene-disease link cannot be told from a therapeutic one,
  so Olmsted syndrome (TRPV3 gain-of-function) ranked first.
- The literature layer contributes almost nothing to ranking (0 PMIDs cited).
- Diseases that only appear in the literature cannot be reached by graph traversal at all.

## Goals
- B1. Turn drug-relevant literature text into typed, directed graph edges (treats, prevents, inhibits, activates, adverse event,
  contraindicated, no effect, gene-disease, gene-pathway) using `LLMGraphTransformer`.
- B2. Every extracted edge is traceable: source chunk, PMID, a verbatim supporting quote, polarity, and the model that produced it.
- B3. Extracted edges join the existing graph on the same canonical IDs (`DRUG:`, `TARGET:`, `PATHWAY:`, `DISEASE:`), never as free-text nodes.
- B4. The graph and the vector store reference each other: each extracted edge lists its chunks; each chunk lists its extracted edges.
- B5. Ingestion shows how much the extractor produced and how much was rejected, so a bad prompt or model is visible immediately.

## Non-goals
- Clustering similar diseases and `SIMILAR_TO` links (separate feature: concept clustering).
- Changing candidate generation, scoring or the agent (separate features, per `agent-architecture-v3-proposal.md` §4).
- Extracting relations between drugs other than the one being ingested.
- Creating new Target or Pathway nodes from text. Only mentions that match nodes already in the graph are kept in this version.
- Any evaluation of extraction accuracy (the project has dropped the evaluation track). Quality control is by provenance and rejection counters.

## Success criteria
- Ingesting a drug writes `literature_extracted` edges to Neo4j, each with `chunk_ids`, `pmids` and at least one verbatim `quote`.
- No extracted edge exists whose endpoints are not canonical graph nodes.
- Re-ingesting the same drug creates no duplicate edges and makes no LLM calls for unchanged chunks.
- Ingestion completes (graph and vector store intact) when the extractor or the LLM fails.
- The printed audit lists edges proposed, dropped for each reason, and written.

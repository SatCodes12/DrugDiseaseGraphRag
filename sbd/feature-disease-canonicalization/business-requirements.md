# Business Requirements: Disease canonicalization

## Problem
Disease node IDs are built from whichever ontology each source uses: OpenTargets gives EFO/MONDO ids,
DisGeNET gives `UMLS:Cxxxx`, PharmGKB gives only a name. One real disease therefore becomes several
graph nodes (`DISEASE:EFO_...`, `DISEASE:UMLS:C...`, `DISEASE:<name>`). Consequences seen in the aspirin run:

- A known indication (OpenTargets node) and a gene-disease link (DisGeNET node) for the same disease never join.
- The same condition occupies several of the top-10 slots.
- CTD evaluation cannot match by MeSH ID (0 ID matches, 3 fuzzy), so metrics depend on string similarity.

## Goals
- B1. One graph node per disease concept for every source the graph ingests.
- B2. Each Disease node carries cross-references (MeSH, UMLS) and ancestors, so evaluation can match by ID and a later stage can cluster near-synonyms.
- B3. Qdrant chunks and Neo4j use the same canonical disease IDs (the shared-ID contract in `hybrid-graphrag-architecture.md` §6).

## Non-goals
- Clustering sibling concepts (venous thrombosis vs venous thromboembolism). Ancestors are stored now; clustering is a later selection-stage decision.
- Migrating already-ingested drugs in place. The supported path is re-ingestion.

## Success criteria
- Re-ingesting aspirin yields no two Disease nodes that share a MeSH ID.
- CTD matching reports a non-zero MeSH-ID match count.
- Ingestion still completes when the OpenTargets disease lookups fail (graceful fallback to source ids).

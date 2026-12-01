# Low-Level Design

## Dependencies and settings
- `pyproject.toml`: add `langchain-experimental`, `langchain-openai` (pin after checking installability on this environment's Python).
  **Unverified:** the exact `LLMGraphTransformer` signature (`allowed_nodes`, `allowed_relationships` as tuples,
  `relationship_properties`, `strict_mode`, `additional_instructions`) and whether `aconvert_to_graph_documents` is available.
  First task of implementation is a throwaway script that runs it on three real chunks and prints the raw `GraphDocument`s.
- `Settings`: `extract_literature_graph: bool = False`, `extraction_provider: str = "openai"` (`openai` or `groq`), `extraction_model: str = ""` (empty = `gpt-4.1-mini` for openai, `model_gpt_oss` for groq), `extraction_concurrency: int = 4`,
  `extraction_max_chunks: int = 60`, `extraction_cache_path: str = "data/extraction_cache.json"`,
  `extraction_schema_version: str = "1"`. Uses the existing `OPENAI_API_KEY`.

## `src/schemas/graph.py`
- `EdgeType` += `TREATS`, `PREVENTS`, `NO_EFFECT_ON`, `CONTRAINDICATED_FOR`, `CAUSES`.
  Add the matching lower-case strings so `coerce_edge_type` accepts them.
- `GraphEdge` += optional `evidence_type: str | None`, `pmids: list[str]`, `chunk_ids: list[str]`, `quotes: list[str]`,
  `polarity: str | None`, `evidence_strength: str | None`, `support_count: int | None`, `extractor_model: str | None`,
  `extracted_at: str | None`. Existing single `pmid` stays; the first of `pmids` is mirrored into it so `EntityTagger` keeps working.

## `src/schemas/extraction.py` (new)
```python
@dataclass
class RawTriple:            # one relationship from one chunk, before the gate
    chunk_id: str; pmid: str | None
    subject: str; subject_type: str
    relation: str
    obj: str; obj_type: str
    props: dict[str, str]

@dataclass
class ExtractionAudit:      # all counters printed by F14
    chunks_total: int; chunks_cached: int; chunks_errored: int; chunks_skipped_cap: int
    proposed: int
    dropped: Counter        # bad_quote, bad_property, other_drug, unresolved_disease, unresolved_gene, unresolved_pathway
    quarantined: int
    written_by_type: Counter

@dataclass
class ExtractionResult:
    edges: list[GraphEdge]
    new_entities: list[Entity]
    unresolved: list[dict]                      # {mention, type, chunk_id}
    chunk_edge_ids: dict[str, set[str]]         # chunk_id -> extracted edge ids
    audit: ExtractionAudit
```

## `src/graph/text_extractor.py` (new)
```python
class LiteratureExtractor:
    def __init__(self, settings, resolver: DiseaseResolver | None = None)
    async def run(self, chunks: list[EvidenceChunk], graph: KnowledgeGraph, norm: NormalizedDrug) -> ExtractionResult
```
Steps inside `run`:
1. **Select** chunks with `payload["source"] in {"pubmed", "pharmgkb"}` and non-empty text; keep the first `extraction_max_chunks`
   (stable order), count the rest as `chunks_skipped_cap`.
2. **Cache key** = sha256 of `chunk text | extraction_schema_version | extraction_model | PROMPT_VERSION`. Cache stores raw triples
   (`list[RawTriple]` as dicts), so a gate or resolver change does not force new LLM calls.
3. **Transformer**: build one `LLMGraphTransformer` (schema from F3, constants `ALLOWED_NODES`, `ALLOWED_RELATIONSHIPS`,
   `RELATIONSHIP_PROPERTIES`, `INSTRUCTIONS` at module top). Convert uncached chunks under a semaphore; wrap each call in try/except
   (`chunks_errored`). Read `GraphDocument.nodes` / `.relationships`; each relationship becomes a `RawTriple` using its source and target node
   ids and types and its `properties`. The chunk is identified by `graph_doc.source.metadata["chunk_id"]`.
4. **Gate** (`_ground(triple, chunk_text, ctx) -> GraphEdge | Rejection`), in this order so cheap checks run first:
   `bad_quote` (normalize both with `" ".join(text.lower().split())`, require substring), `bad_property` (enum maps in
   `_POLARITY`, `_STRENGTH`), `other_drug` (normalized subject in the drug's name set built from `norm.preferred_name`, ChEMBL name,
   synonyms), then object resolution:
   - Disease: batch all distinct names through `DiseaseResolver.resolve_many([(None, name), ...])`, merge with `merge_resolved`,
     id `DISEASE:<canonical_id>`; unresolved -> `unresolved_disease` and quarantine.
   - Gene: normalized symbol match against `graph.entities_by_type(TARGET)` labels; else `unresolved_gene`.
   - Pathway: normalized label match against PATHWAY entities; else `unresolved_pathway`.
   Gene -> Disease and Gene -> Pathway triples resolve both ends; Drug is always the ingested drug.
5. **Aggregate** by `(source_id, relationship, target_id)`: union `chunk_ids`, `pmids`; keep up to 3 distinct `quotes`;
   `evidence_strength` = max by `high > medium > low`; `support_count` = number of distinct chunks; polarity = the shared value or
   `conflicting`. Build `GraphEdge(source_api="llm_extract", evidence_type="literature_extracted", ...)`. Also set `evidence_snippet`
   to the first quote and `normalized_score` to a plain mapping of strength (`high` 0.9, `medium` 0.6, `low` 0.3), documented as
   an ordinal mapping and not a calibrated probability.
6. **New diseases**: for resolved diseases absent from the graph, create `Entity(type=DISEASE, attrs={mesh_ids, umls_cuis, ancestors,
   canonical: True, source_ids: ["llm_extract"]})`, mirroring `GraphBuilder._normalize_to_graph`.
7. Build `chunk_edge_ids` from the aggregated edges; fill `audit`; return.

`edge_id_of(edge)` is unchanged and yields `source|REL|target|llm_extract`.

## `src/graph/neo4j_writer.py`
- `_write_edge`: when `edge.evidence_type == "literature_extracted"` use a second query that unions list properties:
  ```
  MERGE (a)-[r:`{relationship}` {source_api: $source_api}]->(b)
  SET r += $scalar_props
  SET r.chunk_ids = reduce(acc = [], x IN coalesce(r.chunk_ids, []) + $chunk_ids |
        CASE WHEN x IN acc THEN acc ELSE acc + x END)
  ```
  Plain Cypher, no APOC. Same for `pmids` and `quotes` (the latter truncated to 3 with `[0..3]`). `support_count` is then set to
  `size(r.chunk_ids)`.
- New `write_unresolved(items, drug_id)`: `MERGE (u:Unresolved {id: $id})` with `mention`, `type`; `MERGE (u)-[:MENTIONED_IN]->(c:ChunkRef {id: $chunk_id})`.
  `id` is a hash of normalized mention + type. These nodes are never matched by the reader.
- `ensure_constraints` adds `Unresolved` and `ChunkRef` uniqueness constraints.

## `src/graph/push_to_qdrant.py` and `push_hybrid.py`
- Extract `prepare_chunks(settings, graph, norm, all_docs, drug_name) -> list[EvidenceChunk]` from the first half of `push_to_qdrant`
  (eligible docs, cited-PMID backfill, `chunk_evidence`); `push_to_qdrant` keeps its signature and calls it, so the standalone
  Qdrant-only entry point behaves as before.
- `push_hybrid._run`: `chunks = prepare_chunks(...)`; if `settings.extract_literature_graph`, `result = await LiteratureExtractor(settings).run(chunks, graph, norm)`
  inside try/except, merging `result` into `graph`; write Neo4j (including `write_unresolved`); `apply_extracted_tags(chunks, result)`;
  then embed and index. Print the audit.

## `src/vector/chunker.py`
- `apply_extracted_tags(chunks, result)`: for each chunk with extracted edges set `payload["extracted_edge_ids"]` and add the edges'
  disease and target IDs to `disease_ids` / `target_ids`, with `tag_methods[id] = "extract"` unless a stronger method (`edge`) exists.
  All chunks get `extracted_edge_ids` (empty list by default) so the field is always present for filtering.
- `_METHOD_RANK` in `entity_tagger.py` gains `extract` ranked after `edge` and before `mesh`.

## Verification (no evaluation track)
- `scripts/check_literature_extraction.py`, offline, with a stub transformer returning canned `GraphDocument`s and a stub resolver:
  quote check accepts a verbatim sentence and rejects an altered one; polarity and strength normalization; `other_drug` drop;
  unresolved disease quarantined, resolved disease accepted; two chunks supporting one triple aggregate to one edge with two chunk ids;
  disagreeing polarity gives `conflicting`; cache hit avoids a transformer call; a transformer exception increments `chunks_errored` and does not raise;
  `chunk_edge_ids` and `apply_extracted_tags` produce the expected payload.
- Live check by the user: run the prototype script on three chunks, then ingest aspirin with the switch on and read the audit.
  Expect non-zero written edges; inspect five edges in Neo4j Browser and confirm each quote appears in its PMID's abstract.
  A high `bad_quote` or `unresolved_disease` share is the signal to revise the prompt or model before relying on the layer.
- Re-ingest the same drug: written-edge count unchanged, no transformer calls (cache), `chunk_ids` not duplicated.

## Prototype findings (2026-11-07, 3 aspirin abstracts, gpt-4.1-mini, `langchain-experimental` 0.4.2, `langchain-core` 1.7.6)
Confirmed:
- Constructor accepts `allowed_nodes`, tuple `allowed_relationships`, `relationship_properties`, `strict_mode`, `additional_instructions`; `aconvert_to_graph_documents` exists.
- Relationship `properties` (`quote`, `polarity`, `evidence_strength`) are returned, and `GraphDocument.source.metadata` preserves `chunk_id` and `pmid`.
- All 15 returned quotes were verbatim substrings of their abstracts.
- 15 relationships from 3 abstracts. The package prints a deprecation warning: `langchain-experimental` is being sunset and is no longer maintained.

Observed problems the design must absorb:
- The quote check proves provenance, not correctness. Examples: `Aspirin ADVERSE_EVENT_OF Tumor Development` and `... Metastasis` (the text says aspirin hinders them);
  `Aspirin TREATS Pre-Eclampsia` from a sentence that mixes two claims. Hence the relation was renamed `CAUSES` with a prompt guard (F3), and the judge stage stays responsible for correctness.
- Node ids are title-cased: "Cox", "Cox-1", "Nf-Kb", "Jak2 Gene Variant". Gene matching must be case-insensitive, and aliases (COX-1 -> PTGS1) will not resolve in this version, so most gene edges will be quarantined. Drug-target edges already come from curated sources.
- Drug subjects include other drugs ("Hydroxyurea") and variants ("Low-Dose Aspirin"); the drug gate uses whole-word containment (F4.3).
- Disease resolution through `DiseaseResolver` by name: 7 of 10 test names resolved plausibly ("Myocardial Infarct" -> myocardial infarction, "Pre-Eclampsia" -> preeclampsia);
  "Tumor Development" did not resolve (correctly). "Inflammation" resolved to a mouse-phenotype term (`MP_0001845`), and "Venous Thrombosis" and "Thromboembolism" resolved to separate HP terms with no MeSH id, one of them separate from the MONDO venous thromboembolism concept: this is the near-duplicate case that `feature-concept-clustering` addresses.

Dependency risk: the library is unmaintained. It is isolated behind `LiteratureExtractor`, so it can be swapped for another extractor with the same triple output without touching the gate, the writer or the vector tags.

## Provider comparison (2026-11-07, same 5 aspirin abstracts, real transformer and gate)
- OpenAI `gpt-4.1-mini`: 17 relationships proposed, 0 `bad_quote`, 1 edge accepted, 11.7 s for 5 chunks.
- Groq `openai/gpt-oss-120b` (via `langchain-groq`): works with no code change beyond `build_transformer`. Two runs proposed 12 and 19 relationships (not deterministic);
  the second dropped 7 of 19 as `bad_quote` (paraphrased quotes), so more of its output is lost to the gate than OpenAI's. 39 s for 5 chunks.
- Groq's on-demand tier caps tokens per minute (8000 for this model); one 400-word chunk request is about 4000 tokens, so parallel requests return HTTP 429.
  Groq therefore runs one chunk at a time with 8 retries; a 60-chunk drug will take many minutes. OpenAI runs `extraction_concurrency` chunks in parallel.
- Most `other_drug` drops were correct: the PubMed query returns many abstracts about other drugs (polycythemia vera, ticagrelor trials).
- Known gate leak: a combination subject such as "Ticagrelor Plus Aspirin" passes whole-word containment and would be attributed to aspirin alone.

## First live ingestion (2026-11-08, aspirin, `gpt-4.1-mini`, Neo4j Aura 5.27 + Qdrant Cloud)
- 43 prose chunks extracted, 0 errors. 105 relationships proposed; dropped: bad_quote 1, other_drug 14, unresolved_disease 21, unresolved_gene 17; 36 mentions quarantined; 35 edges written
  (PREVENTS 16, TREATS 9, CAUSES 7, NO_EFFECT_ON 3). 30 chunks tagged with extracted edge ids.
- Provenance works end to end: every edge has quotes, polarity, strength and, where the chunk had one, PMIDs.
- Problems found by reading all 35 edges:
  - **PharmGKB chunks are poor extraction input.** At least five edges have no PMID and come from structured variant annotations ("rs7572857 (CEP68); aspirin; Asthma (level 3 Toxicity)"). They describe how a genetic variant changes drug response, not that aspirin treats or causes the disease.
    Their gene mentions are SNP strings ("Rs1799983 (Nos3)"), which fill the quarantine. These records already become graph edges from structured fields, so F1 should be revisited to send only PubMed text.
  - **Two diagnoses made at first were wrong.** (1) "Resolver false match": the extractor labelled the drug effect "Analgesia" a Disease and the resolver matched it by exact ontology synonym to `pain agnosia`
    (its exact synonyms are "agnosia for pain" and "analgesia"), so the fix belongs in the prompt, not the resolver. (2) "Generic thrombosis resolved to Arterial thrombosis": the extractor itself wrote "Arterial Thrombosis" from a sentence that says only "thrombosis"; the resolver resolved what it was given.
  - **Attribution error the gate cannot catch:** a historical sentence about willow-leaf decoction was extracted as `Aspirin TREATS` pain, with a verbatim quote.
  - **Conflicting evidence is stored as separate edges**: from one meta-analysis (PMID 40382433), `PREVENTS` and `NO_EFFECT_ON` both exist for DVT, PE and VTE (different subgroups). The judge and scorer must weigh both.

## Fixes after the first live run (2026-11-09)
- PubMed only: `_EXTRACTABLE_SOURCES = {"pubmed"}`; PharmGKB chunks are no longer sent (F1).
- Prompt version 2: a Disease is a condition, never a drug effect, class or procedure; a Drug is a single agent, never a combination or regimen (F3). Cache entries from prompt version 1 are not reused.
- New gate reason `combination_drug` (F4.3); word-boundary regex, so "Candesartan" and "Low-Dose Aspirin" pass and "Ticagrelor Plus Aspirin" does not.
- Not done, deliberately: a string-similarity gate on synonym-only disease matches. On the 12 synonym-only matches in the live run the false one ("Analgesia" -> "pain agnosia", WRatio 67) scores higher than correct ones
  ("Bleeding" -> "hemorrhage" 22, "Tumor" -> "neoplasm" 30, "Colon Cancer" -> "malignant colon neoplasm" 59-85 depending on the measure), so no threshold separates them.
- Not done: gene aliases (COX-1 for PTGS1), widening the PubMed query, and the over-specific wording the extractor chooses ("Arterial Thrombosis" for "thrombosis"), which only the judge stage can catch.

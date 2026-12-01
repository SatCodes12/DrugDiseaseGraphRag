# Agent Architecture, Revision 3 (proposal): literature graph + dual-store retrieval

**Status: proposal, nothing built.** Supersedes the retrieval and ranking sections of `agent-architecture.md` Revision 2 if approved. Ingestion of structured sources, the Neo4j/Qdrant shared-ID contract, `DrugDiseasePrediction` and the 10-answer cap are unchanged.

- **Date:** 7 November 2026
- **Decisions taken by the project owner:** (1) the new layer is an **LLM extractor** that turns text into a graph; (2) it uses **LangChain `LLMGraphTransformer`**; (3) **no evaluation track** in the long run, so the design must stand on built-in checks, not on measured scores; (4) `LLMGraphTransformer` is the **only** extractor (no parallel PydanticAI extraction path); (5) entity embeddings live in the **Neo4j vector index** for now.
- **Legend:** **[shipped]** exists today · **[kept]** from Revision 2 · **[new]** introduced here · **[unverified]** an assumption to confirm before building.

---

## 1. Why change

Revision 2 improved ranking inside the existing graph, but the graph itself is thin in the places that matter:

| Gap | Consequence |
|---|---|
| Literature lives only in Qdrant, tied to the graph by dictionary tags | The literature layer contributes nothing visible (D10: 0 PMIDs cited) |
| No edge says "treats", "causes", "no effect" | A gene-disease link cannot be told from a therapeutic one (D4); Olmsted syndrome outranks real indications |
| Related diseases are separate nodes | Venous thrombosis, venous thromboembolism and thromboembolism fill several slots (D3) |

Revision 3 puts literature **into** the graph, keeps the text in the vector store, links the two both ways, and lets the agent retrieve from either side.

---

## 2. Two halves

```mermaid
flowchart LR
  subgraph Offline[Build time: per drug]
    S[Structured sources<br/>ChEMBL, OpenTargets, DGIdb,<br/>PharmGKB, Reactome, DisGeNET] --> G[(Neo4j)]
    P[PubMed + PharmGKB text] --> C[Chunker]
    C --> V[(Qdrant: chunks)]
    C --> X[LLMGraphTransformer]
    X --> GR[Grounding gate]
    GR --> G
    G --> CL[Concept clustering]
    CL --> G
    CL --> E[(Entity embeddings)]
  end
  subgraph Online[Query time: the agent]
    Q[Drug] --> R[Resolve]
    R --> GF[Graph-first candidates]
    R --> VF[Vector-first candidates]
    GF --> F[Fuse + concept merge]
    VF --> F
    F --> SC[Feature score]
    SC --> EV[Evidence assembly]
    EV --> J[LLM judge]
    J --> T[Tool loop, bounded]
    T --> SEL[Select top 10]
    SEL --> CHK[SelfCheck]
  end
  G --> GF
  V --> VF
  E --> GF
```

---

## 3. Build time: literature to graph **[new]**

### 3.1 Extraction with `LLMGraphTransformer`

One call per chunk (400 words, as today), batched and cached by chunk hash.

```python
# sketch, not final code
LLMGraphTransformer(
    llm=ChatOpenAI(model=settings.extraction_model, temperature=0),   # a cheaper model than the judge
    allowed_nodes=["Drug", "Gene", "Disease", "Pathway"],
    allowed_relationships=[
        ("Drug", "TREATS", "Disease"),          ("Drug", "PREVENTS", "Disease"),
        ("Drug", "INHIBITS", "Gene"),           ("Drug", "ACTIVATES", "Gene"),
        ("Drug", "CAUSES", "Disease"),("Drug", "CONTRAINDICATED_FOR", "Disease"),
        ("Drug", "NO_EFFECT_ON", "Disease"),    ("Gene", "ASSOCIATED_WITH", "Disease"),
        ("Gene", "PART_OF", "Pathway"),
    ],
    relationship_properties=["polarity", "quote", "evidence_strength"],
    strict_mode=True,
    additional_instructions="Extract only relations stated in the text; copy the supporting sentence verbatim into `quote`; do not infer.",
)
```

Facts about the library that shape the design **[unverified: confirm against the installed version before coding]**:
- It lives in `langchain-experimental` (a new dependency, plus `langchain-openai`).
- It returns `GraphDocument`s whose nodes are identified by **free text** and whose relationship properties are strings. It does not produce canonical IDs, does not check quotes and does not link back to our chunk IDs.

So the transformer is the **extractor only**. Everything that makes the output trustworthy is our code, in the next two sections.

### 3.2 Grounding gate (never skipped)

Applied to every `GraphDocument` before any write to Neo4j:

1. **Resolve** each Disease mention through `disease_resolver` (MONDO/EFO/MeSH/UMLS) and each Gene mention to a symbol/Ensembl ID. Drug mentions resolve to the drug being ingested or are dropped.
2. **Quarantine** unresolved mentions under a separate label (`:Unresolved`). They never feed candidate generation or ranking.
3. **Verify the quote** is a substring of the source chunk; otherwise drop the edge.
4. **Normalize polarity** to an enum (`positive`, `negative`, `neutral`) and `evidence_strength` to a small ordinal; anything else is dropped.
5. **Attach provenance**: `chunk_id`, `pmid`, `evidence_type = "literature_extracted"`, `extractor_model`, `extracted_at`. Edge IDs are deterministic (hash of subject, relation, object, chunk) so re-ingestion is idempotent.

An edge that fails any step is dropped, not repaired. The curated sources keep their own `evidence_type` so the scorer can weight them differently.

### 3.3 Putting related concepts close together

**`LLMGraphTransformer` does not do this by itself.** It names each node with the text string it saw in that chunk and does no entity resolution. "Venous thrombosis", "venous thromboembolism", "VTE" and "thromboembolism" come out as separate nodes, and nothing in the library connects them, even within one document. The extractor only supplies mentions. Closeness has to be built after extraction, with no further LLM extraction involved:

1. each mention is resolved to an ontology ID by `disease_resolver` (already built); mentions sharing an ID become one concept;
2. mentions the ontology cannot merge are embedded and linked by `SIMILAR_TO` (below).

Two layers with different jobs:

| Layer | Mechanism | Decides |
|---|---|---|
| Ontology | Shared MeSH/MONDO/UMLS id merges nodes into a `concept_id`; `SUBCLASS_OF` edges from stored ancestors | **Merging.** One concept, one row |
| Embedding | Disease labels embedded with a biomedical encoder (MedCPT, already in the repo, or SapBERT), indexed in the **Neo4j vector index** (decided); nearest neighbours above a threshold become `SIMILAR_TO {score, inferred: true}` | **Expansion only.** Suggests neighbours; never merges |

Reason for the split: embeddings place "venous thrombosis" near "arterial thrombosis" and sometimes near its opposite. Used alone they would merge things that should stay apart.

### 3.4 Vector store, linked both ways **[kept, extended]**

- Qdrant chunk payload (shipped): `drug_ids`, `target_ids`, `disease_ids`, `edge_ids`, `tag_methods`.
- Added: `extracted_edge_ids`, written after the grounding gate so tags come from resolved extraction, not only the dictionary. A separate `concept_ids` field is **not** added: the canonical disease ID already in `disease_ids` is the concept ID (`sbd/feature-concept-clustering`, F1).
- Each Neo4j extracted edge stores `chunk_ids`. Either side can reach the other by ID with no text matching.

---

## 4. Query time: the agent

Same funnel and the same **10-answer cap** as Revision 2. What changes is candidate generation, the features, and what the judge and tool loop can see.

| Stage | LLM? | Change |
|---|---|---|
| 0 Resolve drug | no | **[shipped]** |
| 1a Graph-first candidates | no | **[new]** Diseases reached through curated edges **and** extracted `TREATS`/`PREVENTS`/`INHIBITS` edges, expanded across `concept_id` and `SIMILAR_TO`. Ranked in Cypher before any `LIMIT`. |
| 1b Vector-first candidates | no | **[new]** Drug query over Qdrant (dense + sparse), top chunks, then the extracted edges and `concept_ids` on those chunks. This finds diseases the structured sources never linked. |
| 2 Fuse and merge | no | **[new]** Reciprocal-rank fusion of 1a and 1b at the candidate level, then merge to one row per concept; aliases recorded. Target pool about 100. |
| 3 Feature score | no | **[new]**, features below, hand-set weights |
| 4 Evidence assembly | no | **[kept]**, now returns graph paths, extracted edges with their quotes, and chunks, all with stable IDs |
| 5 Judge | yes, parallel | **[kept]** pointwise `CandidateJudgment` per short-list candidate (about 30), cites chunk and edge IDs |
| 5b Tool loop | yes, bounded | **[new default for weak candidates]**, richer than before (§4.2) |
| 6 Select | no | **[kept]** blend, dedupe by concept, `known_cap`, top 10 |
| 7 SelfCheck | no | **[kept]**, extended (§4.3) |

### 4.1 Features (replace the Revision 2 list where they overlap)

| Feature | Source |
|---|---|
| `n_targets`, `dt_strength`, `td_strength`, `pathway_overlap`, `degree_penalty`, `clinical_phase` | curated graph (as before) |
| `lit_treats_support` | count and strength of extracted `TREATS`/`PREVENTS` edges, positive polarity, distinct PMIDs |
| `lit_negative` | extracted `NO_EFFECT_ON`, `CONTRAINDICATED_FOR`, or negative-polarity edges. Acts as a demotion, never ignored. |
| `direction_ok` | now computable from `INHIBITS`/`ACTIVATES` plus `Gene ASSOCIATED_WITH Disease` polarity; `null` when either side is missing (do not guess) |
| `vector_rank` | rank of the concept from stage 1b |
| `n_sources`, `source_mix` | how many of {curated, literature_extracted, vector-only} support it |

With no evaluation track the weights stay **hand-set and documented**. They are not tuned, and every score is accompanied by its feature breakdown in the output, so a reader can see why a disease ranked where it did.

### 4.2 Bounded tool loop

Closed toolset, never free-form Cypher, budget `tool_loop_max_calls = 8`:

| Tool | Returns |
|---|---|
| `expand_concept(concept_id)` | members, aliases, `SUBCLASS_OF` parents and children |
| `neighbors(concept_id, k)` | `SIMILAR_TO` neighbours with scores |
| `edge_provenance(edge_id)` | quote, PMID, chunk, extractor model |
| `search_chunks(query, concept_id?)` | hybrid Qdrant hits, scoped optionally |
| `drug_target_paths(concept_id)` | curated and extracted paths to one concept |

Runs for candidates the judge marks `weak` while the feature score is high, or where evidence is thin. This is where the new graph pays off most: the agent can walk from one disease concept to its relatives and check their evidence instead of reasoning from a flat list.

### 4.3 SelfCheck additions

- every cited `edge_id` exists; for `literature_extracted` edges the stored `quote` must still be a substring of the stored chunk text;
- every cited `chunk_id` was shown to the judge; PMIDs are read from payloads, not typed by the model;
- a final answer whose only support is `literature_extracted` is tagged `evidence_basis: literature_only` in the output, not hidden.

### 4.4 "Known" versus "novel" after this change

Extracted `TREATS` edges mean a disease may already be established in the literature without being an `INDICATED_FOR` edge. Each answer carries `known_status`: `approved_indication` (curated), `literature_reported` (extracted only), or `novel` (neither). `known_cap` applies to the first two together. This is what makes the output useful for repurposing rather than for rediscovering known labels.

---

## 5. Without an evaluation track: what replaces measurement

This is a deliberate trade-off. The batch CTD evaluation, arms A-G and the learned scorer in Revision 2 §7 are dropped from the plan. The existing `src/evaluation/` code stays, unchanged, and the single-drug CTD printout remains as an optional sanity check, not a gate.

What we rely on instead, all cheap and deterministic:

- the grounding gate (§3.2) and SelfCheck (§4.3): provenance on every edge, verbatim quotes, resolved IDs;
- per-answer feature breakdown and `source_mix` in the output;
- extraction audit counters printed at ingestion: edges proposed, dropped (quote), quarantined (unresolved), written; a visible drop rate is the early warning for a bad extractor prompt;
- manual spot review of a handful of drugs per extractor or prompt change.

**Stated limit:** nothing here tells us whether the literature layer improves ranking, only that its edges are traceable. Hand-set weights cannot be justified empirically. If that ever matters (for example for a paper), the evaluation track would need to come back.

---

## 6. What this changes in the code

| Area | Change |
|---|---|
| New | `src/schemas/extraction.py`, `src/graph/text_extractor.py` (transformer + grounding gate), `src/graph/concepts.py` (clustering, `SIMILAR_TO`) |
| Extend | `src/data/disease_resolver.py` (gene and drug mention linking); `src/graph/builder.py` and `neo4j_writer.py` (extracted-edge properties, `:Unresolved`, `concept_id`); `src/graph/push_hybrid.py` (extraction step after chunking) |
| Extend | `src/vector/entity_tagger.py` and `store.py` (`extracted_edge_ids`, `concept_ids`) |
| Rewrite | `src/retrieval/graph_tools.py` candidate generation (1a), new `vector_tools` candidate generation (1b) |
| Rewrite | `src/agents/pipeline.py`: funnel stages, pointwise judge, tool loop, selection. Replaces the synthesize + assess calls. |
| Dependencies | `langchain-experimental`, `langchain-openai` (versions to be pinned after checking compatibility with Python 3.14 **[unverified]**) |

---

## 7. Build order (no evaluation phase)

| Phase | Scope |
|---|---|
| A | Spec chain `sbd/feature-literature-graph-extraction/`; add dependencies; prototype extraction on one drug's chunks and read the drop and quarantine counters |
| B | Grounding gate, writer changes, re-ingest aspirin |
| C | Concept clustering and `SIMILAR_TO`; entity embeddings |
| D | Candidate generation 1a and 1b, fusion, feature scorer |
| E | Pointwise judge, selection with `known_status`, SelfCheck additions |
| F | Tool loop |

Each phase from A onward gets its `sbd/` chain first (per `CLAUDE.md`). Phase 1 of Revision 2 (canonicalization and masking) is a prerequisite and still needs its first end-to-end run and re-ingestion.

---

## 8. Open questions

1. **Extraction model.** A cheaper model for extraction and `gpt-4.1` for the judge, or one model for both? Cost per drug scales with chunk count.
2. **Scope of text.** Extract from the 20 PubMed abstracts per drug as now, or widen the PubMed query first? Extraction quality is bounded by what is retrieved.
3. **Entity embedding home.** **Resolved:** Neo4j vector index.
4. **Default `known_cap`** (carried over): 5 of 10, or 0 in user-facing output with known status used only as an internal signal?
5. **Does `LLMGraphTransformer` hold up on abstracts?** Its relationship properties and strict mode need a quick test on real chunks (phase A) before the rest is committed.

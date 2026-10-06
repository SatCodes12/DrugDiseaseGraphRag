# Hybrid GraphRAG for Drug–Disease Association Discovery

**Architecture proposal · Draft for review**

- **Repository:** DrugDiseaseGraphRag
- **Baseline:** DrugDiseasePrevImpl (v2 pipeline)
- **Date:** 29 September 2026

This proposal extends the current vector-only pipeline. In the new design, a Neo4j knowledge graph proposes mechanistic hypotheses and a Qdrant vector store supplies the literature that supports them.

---

## Summary

- **One ingestion pass per drug.** The biomedical APIs are called once, producing uniform `EvidenceDocument` records with stable IDs.
- **Two stores.**
  - Structured facts from those records become nodes and edges in **Neo4j**.
  - Free text (abstracts, text-mined sentences, annotation summaries) is embedded in **Qdrant**.
- **Shared IDs.** Both stores use one entity ID scheme. Each graph edge lists the documents that support it, and each vector chunk lists the entities it mentions. This link is what makes the system a hybrid rather than two retrievers side by side.
- **Graph-first retrieval.** At query time, the agent:
  1. retrieves candidate `Drug → Target → Pathway → Disease` paths from the graph;
  2. fetches vector evidence for each path;
  3. returns chains whose edges point back to graph edges and PMIDs.
- **Evaluation.** The design is tested against CTD with vector-only, graph-only and hybrid arms. Drug-indication edges are held out so the graph cannot pass the answer to the model.

---

## 1. Starting point

### 1.1 The v2 pipeline

`DrugDiseasePrevImpl` works in these steps:

1. **Normalise** the drug name through PubChem and ChEMBL.
2. **Query five sources:** ChEMBL, DGIdb, OpenTargets, PubChem and PharmGKB.
3. **Follow up** with Reactome (pathways for OpenTargets targets) and PubMed (abstracts for every cited PMID).
4. **Index:** each record becomes an `EvidenceDocument`, is split into 512-word chunks, and is indexed in Qdrant. Dense vectors come from MedCPT and sparse vectors from SPLADE, fused by reciprocal rank fusion.
5. **Predict:** a PydanticAI agent searches this index and returns a `DrugDiseasePrediction` made of mechanistic evidence chains.

The only graph in that system is the one the LLM writes in its output. Multi-hop reasoning happens inside the model, from retrieved text.

### 1.2 Limitations this proposal addresses

| Observed in v2 | Consequence | Addressed by |
|---|---|---|
| No persistent graph | The LLM reconstructs drug–target–pathway–disease paths from text on every run. | Neo4j path queries (§4, §7) |
| Most vector documents are template sentences, e.g. *"Drug-gene interaction: aspirin inhibitor PTGS2."* | Structured facts crowd real literature out of the top-k results. | Structured facts go to the graph only (§3) |
| Disease candidates come mainly from OpenTargets `knownDrugs`, which lists the drug's indications | These overlap with CTD's therapeutic labels, so retrieval can reveal the answer. | Held-out indication edges; drug-independent target–disease edges (§4, §8) |
| Chunks are split at 512 words, but MedCPT truncates input at 512 tokens | The end of long chunks never reaches the dense encoder. | Token-based chunking (§5) |
| PubMed abstracts carry the drug name only, with no target or disease tags | Literature cannot be filtered to a specific mechanism. | Entity tagging from citing edges (§5, §6) |
| Vector search filters on a case-sensitive drug-name string | Records staged under the ChEMBL preferred name (upper case) may not match the query name. | Filter on canonical IDs (§6) |
| A failing source silently returns an empty list | A drug can be indexed with a source missing, and no one is told. | Per-source status recorded at ingestion (§3) |

### 1.3 What already exists in DrugDiseaseGraphRag

| Component | Status | Notes |
|---|---|---|
| Source clients (ChEMBL, DGIdb, OpenTargets, PharmGKB, Reactome) | Ported | Same `EvidenceDocument` contract as v2. |
| DisGeNET and NCBI Gene clients | New | Curated gene–disease associations, keyed by NCBI Gene ID. |
| Graph schema and builder | Built | Four node types. Edges for Drug→Target, Target→Pathway, Target→Disease (PharmGKB, DisGeNET) and Drug→Disease (`INDICATED_FOR`). Scores rescaled to 0–1. |
| Neo4j writer | Built | Idempotent `MERGE` on node IDs, with uniqueness constraints. |
| Canonical entity IDs | Partial | Targets fall back from Ensembl ID to symbol; diseases fall back from ontology ID to name. So the same gene or disease can become two nodes. |
| PubMed ingestion, vector store, document store | Not started | Can be ported from v2 with the changes in §5. |
| Agent, retrieval tools, CTD evaluation | Not started | The v2 runner, schemas and `accuracy.py` are reusable. |

---

## 2. Architecture

The system has five layers:
- **Ingestion** runs once per drug and writes to both stores.
- **Retrieval** and **reasoning** run per query.
- **Evaluation** compares configurations against CTD.

```mermaid
flowchart TB
  A["Drug name"] --> N["Normalise: PubChem + ChEMBL"]
  N --> F["Source fan-out: ChEMBL, DGIdb, OpenTargets, PharmGKB"]
  F --> H["Second hop: Reactome, DisGeNET, PubMed"]
  H --> D[("Document store: EvidenceDocument + doc_id + source status")]
  D --> R{"Router"}
  R -- "structured fields" --> G[("Neo4j knowledge graph")]
  R -- "free text" --> V[("Qdrant hybrid vectors")]
  G <-. "shared entity IDs and doc_ids" .-> V
  G --> T["Agent tools"]
  V --> T
  T --> L["LLM agent (PydanticAI)"]
  L --> O["DrugDiseasePrediction"]
  O --> C["CTD evaluation"]
```

*Figure 1. One ingestion path feeds both stores. The dotted link is the shared ID contract described in §6.*

| Layer | Responsibility | Main components |
|---|---|---|
| Ingestion | Resolve the drug, call sources, assign stable IDs, record source status | Normaliser, source clients, aggregator, document store |
| Storage | Hold structured facts and prose separately, linked by IDs | Neo4j, Qdrant |
| Retrieval | Give the agent typed, parameterised access to both stores | Graph tools, vector tools, path ranking |
| Reasoning | Select and justify drug–disease associations as mechanistic chains | PydanticAI agent, `DrugDiseasePrediction` schema |
| Evaluation | Measure accuracy and grounding against CTD across ablation arms | CTD loader, metrics, reports |

---

## 3. Ingestion

### 3.1 One pass, one record format

Each drug's APIs are called once. Every result is normalised to an `EvidenceDocument` and saved to a document store before anything is written to either index.

Building both stores from these saved records has two benefits:
- Neo4j and Qdrant can be rebuilt without calling the APIs again.
- The evidence for a given experiment stays fixed, even though the upstream databases change over time.

Three additions support this:
- **Stable document ID:** `doc_id = sha256(source, source_record_id, text)`. The same record fetched twice gets the same ID.
- **Source status:** for each source, a drug stores `ok`, `empty`, `error` or `skipped_no_chembl`. Evaluation reports can then separate "no evidence exists" from "the call failed".
- **Document store:** v2's MongoDB `EvidenceStore` can be reused as is. Whether a separate store is needed at all is an open question (§10).

### 3.2 Entity resolution

Every entity must resolve to one canonical ID before it reaches either store. Otherwise the same gene or disease appears as several unconnected nodes, and path queries miss connections.

| Entity | Canonical ID | Resolved from |
|---|---|---|
| Drug | `DRUG:CHEMBL25` | ChEMBL molecule ID; PubChem CID kept as a property |
| Target | `TARGET:ENSG00000073756` | Ensembl gene ID, with HGNC symbol and NCBI Gene ID as properties. ChEMBL target IDs and DGIdb gene names are mapped to Ensembl before writing. |
| Pathway | `PATHWAY:R-HSA-2162123` | Reactome stable ID |
| Disease | `DISEASE:MONDO:0005575` | MONDO, with cross-references to EFO (OpenTargets), UMLS (DisGeNET) and MeSH (CTD) stored as properties |

The MeSH cross-reference on disease nodes matters for evaluation, because CTD labels diseases with MeSH IDs.

### 3.3 Routing records to the stores

Each source contributes structured facts, prose, or both:
- Structured facts go to the graph only.
- Text is embedded only when it adds something the graph cannot hold.

| Source | Graph contribution | Vector contribution |
|---|---|---|
| ChEMBL mechanisms | Drug –[inhibits / activates / …]→ Target | — |
| ChEMBL activities | Drug –binds→ Target, with pChEMBL | — |
| DGIdb | Drug –[interaction type]→ Target, with interaction score | — |
| OpenTargets known drugs | **Held out:** Drug –indicated_for→ Disease | — |
| OpenTargets literature evidence | Target –associated_with→ Disease, with score | Text-mined sentences |
| Reactome | Target –participates_in→ Pathway | — |
| DisGeNET (curated) | Target –associated_with→ Disease, with score | — |
| PharmGKB clinical annotations | Target –associated_with→ Disease, with evidence level | Annotation summary |
| PharmGKB drug labels | — | Label summary |
| PubMed | PMIDs attached to the edges that cite them | Title and abstract |

Target–disease edges should come from drug-independent queries, such as DisGeNET and OpenTargets target-level associations. In v2, OpenTargets evidence was fetched only for target–disease pairs seeded by the drug's own indications. That carries the same leakage risk as the indication edges themselves.

---

## 4. Knowledge graph (Neo4j)

All drugs share a single graph. Targets, pathways and diseases are merged on their canonical IDs, so two drugs that hit the same target share that node. The shared graph is also what makes the disease-to-drug direction in `plan.md` §2.5 possible later.

### 4.1 Nodes

| Label | Key | Properties |
|---|---|---|
| `Drug` | `id` | name, chembl_id, pubchem_cid, inchi_key, synonyms |
| `Target` | `id` | symbol, ensembl_id, ncbi_gene_id, name |
| `Pathway` | `id` | name, reactome_id |
| `Disease` | `id` | name, mondo_id, efo_ids, mesh_ids, umls_ids |

### 4.2 Edges

| Type | From → To | Sources |
|---|---|---|
| `INHIBITS`, `ACTIVATES`, `BINDS`, `MODULATES`, … | Drug → Target | ChEMBL, DGIdb |
| `PARTICIPATES_IN` | Target → Pathway | Reactome |
| `ASSOCIATED_WITH` | Target → Disease | DisGeNET, OpenTargets, PharmGKB |
| `INDICATED_FOR` | Drug → Disease | OpenTargets known drugs (held out, see §8) |

Every edge carries the same properties:

```text
edge_id            "E:" + sha256(from_id, type, to_id, source_api)
source_api         "chembl" | "dgidb" | "disgenet" | ...
score              raw source score, unchanged
normalized_score   0–1, or null when the source gives no score
pmids              list of supporting PubMed IDs
doc_ids            list of EvidenceDocument IDs that produced this edge
label_risk         true for INDICATED_FOR, false otherwise
```

- **One edge per source.** Each `(from, type, to, source_api)` combination gets a single edge. Repeated evidence adds to its `pmids` and `doc_ids` lists instead of creating parallel edges.
- **Agreement is visible.** When several sources agree, the same pair has several edges with different `source_api` values, which path ranking can count.

---

## 5. Vector store (Qdrant)

The v2 `HybridVectorStore` is kept:
- MedCPT article and query encoders for 768-dimensional dense vectors;
- SPLADE for sparse vectors;
- reciprocal rank fusion inside a single Qdrant query.

Three things change: what is embedded, how it is chunked, and what each point's payload records.

### 5.1 What is embedded

Only prose goes in:
- PubMed titles and abstracts;
- OpenTargets text-mined sentences;
- PharmGKB annotation and label summaries.

Records that only restate a structured fact are not embedded. The graph already holds them in a form that can be queried exactly.

### 5.2 Chunking

- Chunks are measured in MedCPT tokens rather than words: about 400 tokens with 50 tokens of overlap. No chunk exceeds the encoder's 512-token limit.
- The article title is added to the start of every chunk of an abstract.
- Most abstracts will fit in one chunk.

### 5.3 Payload

```json
{
  "chunk_id":    "c:9f2e…",
  "doc_id":      "d:41ab…",
  "source":      "pubmed",
  "pmid":        "30012345",
  "year":        2019,
  "drug_ids":    ["DRUG:CHEMBL25"],
  "target_ids":  ["TARGET:ENSG00000073756"],
  "pathway_ids": [],
  "disease_ids": ["DISEASE:MONDO:0005575"],
  "edge_ids":    ["E:77c1…"],
  "text":        "…"
}
```

- **Where entity IDs come from:**
  - For most records, from the record's own fields.
  - For a PubMed abstract, from the edges that cite its PMID. The abstract inherits both endpoints of each citing edge, plus the edge ID.
- **Optional extra tagging:** matching graph node names and synonyms against the text can add more entity IDs. This is optional for the first version.
- **Shared collection:** all drugs use one collection. An abstract cited for two drugs is stored once, with both drug IDs in its payload.
- **Filtering:** keyword payload indexes are created on all ID fields, and filters use `MatchAny` on IDs rather than names.

---

## 6. Linking the stores

The two stores are only useful together if the agent can move between them without string matching. The contract is:

| From | To | Via |
|---|---|---|
| Graph edge | Supporting text | Qdrant filter `edge_ids ∋ edge_id`, or `doc_id ∈ edge.doc_ids` |
| Graph node | Text that mentions it | Qdrant filter on `target_ids`, `disease_ids`, … |
| Text chunk | Graph context | Neo4j lookup of the IDs in the chunk's payload |
| Free-text mention ("COX-2") | Graph node | Entity linking over node names and synonyms |

After each ingestion run, a consistency job checks two invariants:

1. Every graph edge with literature support has at least one `doc_id` that exists in the document store.
2. Every Qdrant point references at least one entity ID that exists in Neo4j.

---

## 7. Retrieval and reasoning

### 7.1 Agent tools

The agent gets tools with fixed parameters and cannot write its own Cypher. This keeps queries safe and predictable, and a run can be reproduced from its tool log.

| Tool | Store | Returns |
|---|---|---|
| `get_drug_overview(drug_id)` | Graph | Counts of targets, pathways and reachable diseases; source status |
| `find_candidate_paths(drug_id, max_hops=3, limit=50)` | Graph | Ranked Drug → Target → (Pathway) → Disease paths, each with edge IDs, scores and sources |
| `expand_entity(entity_id, edge_types)` | Graph | Neighbours of a node, for following up a specific hypothesis |
| `get_edge_evidence(edge_id, query=None, k=5)` | Vector | Chunks linked to that edge, ranked by hybrid search when a query is given |
| `search_literature(query, entity_ids=None, k=10)` | Vector | Open hybrid search, optionally restricted to given entities |
| `link_entity(text, type)` | Both | Canonical ID for a free-text mention |
| `validate_pmids(pmids)` | PubMed | Which cited PMIDs exist (carried over from v2) |

### 7.2 Retrieval order

The graph proposes which hypotheses to consider, and the vector store supplies the evidence for each one. Open literature search is a fallback for mechanisms that the graph does not contain.

```mermaid
sequenceDiagram
  participant A as Agent
  participant G as Neo4j
  participant V as Qdrant
  A->>G: get_drug_overview(DRUG:CHEMBL25)
  A->>G: find_candidate_paths(max_hops=3)
  G-->>A: ranked paths with edge IDs
  loop For each promising path
    A->>V: get_edge_evidence(edge_id)
    V-->>A: abstracts and sentences with PMIDs
  end
  opt Mechanism missing from the graph
    A->>V: search_literature(query)
  end
  A->>A: assemble evidence chains
```

*Figure 2. Graph-first retrieval for one drug.*

### 7.3 Path ranking

This is a starting rule, to be tuned with the existing sensitivity analysis module:

```text
path_score = geometric_mean(normalized_score of each scored edge)
           × (1 + 0.1 × number of distinct sources on the path)
           ÷ log(2 + degree of the disease node)
```

- **Unscored edges are neutral:** they neither raise nor lower the mean.
- **Degree penalty:** the last term stops diseases linked to thousands of genes from dominating every drug's candidate list.

### 7.4 Output

- **Schema:** the v2 `DrugDiseasePrediction` schema is kept, so results stay comparable.
- **New field:** `MechanisticEdge` gets an optional `graph_edge_id`. When the model states an edge that exists in the graph, it cites the ID, and the edge can be checked automatically.
- **Literature-only chains:** chains without graph support are allowed, but are reported as literature-only.
- **Run limits:** the v2 limits carry over — at most 25 tool calls. If the limit is reached, the model must give a final answer from the evidence gathered so far.

---

## 8. Evaluation

- **Ground truth:** CTD chemical–disease pairs with *therapeutic* direct evidence.
- **Matching:** predictions are matched to CTD by MeSH ID through the disease cross-references, with v2's fuzzy name matching as a fallback. The report states what share of matches used each method.

### 8.1 Arms

All arms use the same model and the same drugs, so any difference comes from retrieval alone. A sweep over models can follow once the retrieval comparison is settled.

| Arm | Tools available | Question it answers |
|---|---|---|
| A. Vector only | Literature search | Baseline, close to the v2 pipeline |
| B. Graph only | Graph tools, no vector tools | How far structured paths go without text |
| C. Hybrid | All tools, indication edges hidden | The proposed system |
| D. Hybrid with indications | All tools, indication edges visible | How much of the score comes from label leakage |

> **Leakage control.** OpenTargets indication edges and CTD therapeutic labels describe largely the same facts.
> - Arm C is the headline result.
> - The gap between C and D shows how much the indication edges would inflate it.
> - The report should also state how many CTD positives are reachable in the graph without indication edges. That number is an upper bound on graph recall.

### 8.2 Metrics

- **Accuracy:** precision and recall at 1 and 10, and ROC-AUC, reusing v2's `accuracy.py`.
- **Groundedness:** the share of predicted edges that match a graph edge, and the share of chains fully supported by the graph.
- **Citation validity:** the share of cited PMIDs that exist and are linked to the edge they are cited for.
- **Candidate novelty:** predictions absent from CTD but supported by a high-scoring path. These are listed for manual review rather than counted as errors.

---

## 9. Implementation plan

| Phase | Scope | Main changes |
|---|---|---|
| 1. Entity resolution and ID contract | Canonical target and disease IDs, including MONDO and MeSH cross-references; edge IDs; `pmids` and `doc_ids` lists on edges | `graph/builder.py`, `schemas/graph.py`, `graph/neo4j_writer.py` |
| 2. Document store and literature | Port the PubMed client and MongoDB `EvidenceStore`; add `doc_id`, per-source status and drug-independent target–disease queries | `data/` |
| 3. Vector layer | Port `vector/` from v2; add the router, token-based chunking, the ID payload, payload indexes and the consistency job from §6 | `vector/` |
| 4. Retrieval tools and agent | Graph and vector tools, path ranking and the `graph_edge_id` field; port the v2 runner, including its tool-call limit and rate-limit handling | `agents/`, `experiment/` |
| 5. Evaluation | Port the CTD loader and metrics; run arms A–D on the existing 50-drug target set, then extend to the larger set | `evaluation/` |
| Later | Extensions from `plan.md`: BioGRID protein–protein interactions, disease-to-drug queries, web search as an extra source, MMR for more varied evidence | — |

---

## 10. Risks and open questions

### 10.1 Risks

| Risk | Mitigation |
|---|---|
| Incomplete MONDO ↔ MeSH mapping loses true matches in evaluation | Keep fuzzy name matching as a fallback and report the ID-match rate. |
| Sparse target–disease edges: curated DisGeNET is small and needs an API key | Add OpenTargets target-level associations; report graph reachability per drug. |
| Highly connected genes and diseases dominate path ranking | Degree penalty in the ranking rule; cap candidates per hop. |
| The number of paths grows sharply at three hops | Limit results per hop and rank before returning to the agent. |
| Upstream API data changes between runs | Build both stores from the saved document store, and record the ingestion date with results. |
| Three services to run (Neo4j, Qdrant, MongoDB) | Qdrant already has an embedded mode; see open question 1. |

### 10.2 Open questions for review

1. Should the document store stay in MongoDB? The alternative is to treat Qdrant payloads and Neo4j properties as the record of truth, with raw API responses kept as files.
2. Which model should be used for the first comparison of arms A to D?
3. Should BioGRID protein–protein interactions be part of the first version, or wait until the hybrid result is established?
4. Should the evaluation drug set stay at the existing 50 drugs, or move to the 200-drug set used in the v2 revision?

---

*Draft proposal for DrugDiseaseGraphRag. Based on the code in DrugDiseasePrevImpl and the current state of DrugDiseaseGraphRag as of 29 September 2026.*

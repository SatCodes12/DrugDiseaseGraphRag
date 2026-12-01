# Agent Architecture for Hybrid GraphRAG Retrieval

**Companion to `hybrid-graphrag-architecture.md` · Revision 2 (supersedes the 6 October 2026 draft)**

- **Repository:** DrugDiseaseGraphRag
- **Scope:** The retrieval, ranking and reasoning layer only (`hybrid-graphrag-architecture.md` §2, §7). Ingestion, the Neo4j and Qdrant schemas and the shared-ID contract are unchanged; see that document for §1-§6.
- **Date:** 6 November 2026
- **Status legend:** **[shipped]** exists in `src/` today · **[planned]** designed here, not built · **[bug]** shipped and wrong

## What changed from the first draft

The first draft specified a typed state machine in which the LLM ran once, at the end. The shipped v1 followed that shape, and review of a real run (aspirin, `output.txt`) showed it ranks poorly. The failures are structural (§2), not prompt-tuning problems:

1. Candidate generation discards almost all of the graph (8 paths kept out of 216 reachable diseases).
2. The final score is a gene-disease score that overwrites the LLM's judgment, so the LLM does not affect the ranking.
3. Disease nodes are not canonicalized, so one condition fills several top-10 slots.
4. Evaluation numbers are computed on a different ordering than the one displayed, and are contaminated by `INDICATED_FOR` leakage.

This revision keeps what worked (typed stages, deterministic retrieval, PydanticAI, SelfCheck gating, `DrugDiseasePrediction` as the stable output contract) and replaces the middle of the pipeline with a **funnel**: wide deterministic candidate generation, feature scoring, LLM judgment on a short list, and a hard cap of **10 final answers**.

---

## Summary of the design

- **Funnel, not a single prompt.** About 100 candidate diseases are generated deterministically, scored on features, cut to about 30, judged by the LLM with retrieved evidence, then reduced to exactly **10** returned answers. Only the final 10 are visible to the user.
- **The LLM judges; it does not search the whole graph, and it does not set the score alone.** The final score blends deterministic features with the LLM verdict. A non-LLM score may no longer silently override the LLM (the v1 defect), and the LLM may no longer promote a candidate with no support.
- **One disease concept, one row.** Diseases are canonicalized to a concept (MONDO/MeSH cross-references) before ranking and before evaluation.
- **Known indications are a signal, not a free pass.** They enter the candidate pool, are scored like everything else, and are capped in the final 10 (default 5; 0 in evaluation mode).
- **Citations are chunk IDs, not model-typed PMIDs.** The model cites the evidence chunks it was shown. PMIDs are read from chunk payloads, and quotes are verified against chunk text.
- **Framework unchanged:** PydanticAI for the LLM calls. Stages remain plain async functions over typed dataclasses (`pydantic-graph` was evaluated and not adopted; see §9).
- **Output contract unchanged in shape:** `DrugDiseasePrediction`, with `associations` bounded to at most 10.

---

## 1. Lineage: what the previous implementations did

| | `DrugDiseasePrevImpl` (v2) | First draft of this repo | Shipped v1 (`src/agents/pipeline.py`) | **This revision** |
|---|---|---|---|---|
| Control flow | One ReAct-style tool-calling agent, ~9 tools, global 25-call cap | Typed stage graph | Plain async functions per stage | Typed stages plus a bounded optional tool loop |
| Retrieval | Model chooses tools over flat evidence (MongoDB or live APIs + Qdrant) | Graph first, then vector | Graph first (8 paths), then vector | Wide graph funnel, then vector for the short list |
| Graph | None (`Drug -> Target -> Pathway` was a loose structure) | Neo4j | Neo4j | Neo4j plus canonical disease concepts |
| LLM calls | Many (agent loop) | 1 (+ retries) | 2 (synthesize, then assess) | N parallel pointwise judgments (short list) plus 1 bounded loop, only if needed |
| Output size | Unbounded ("include ALL diseases") | Unbounded | Unbounded | **Exactly 10** |
| Known indications | Not present | Held out or included by arm | Always shown to the LLM, 50 of them | Candidate source, capped, maskable |
| Baselines | 4 models x (pipeline, Tavily web search) | Arms A-D | None wired | Keep v2's web-search arm; add arms in §7 |

What v2 did well and v1 lost: the model could iterate on retrieval and decide what to look up. What v1 fixed: grounding and traceability through shared IDs. The new design keeps v1's grounding and restores a bounded form of v2's iteration (§4.6).

---

## 2. Diagnosis of shipped v1 (from the aspirin run)

Observed: 8 candidate paths from 216 reachable diseases; 50 known indications, of which 2 appear in the top 10; Olmsted syndrome ranked #1, three Olmsted rows and four VTE rows in the top 10; 0 PMIDs cited; P@10 = 0.30, Recall@10 = 0.02, ROC-AUC = 0.929.

| # | Defect | Where | Effect |
|---|---|---|---|
| D1 **[bug]** | `LIMIT $limit` is applied in Cypher **before** the Python ranking, on one row per (target, disease) pair. The ranked order is computed over an arbitrary slice. | `graph_tools.py` `find_candidate_paths` | The LLM sees about 8 arbitrary pairs. Real indications (MI, stroke, CAD) never reach it. |
| D2 **[bug]** | When a DisGeNET edge exists, `confidence` is overwritten with the DisGeNET **gene-disease** score, and DisGeNET-backed rows are sorted first. The assess prompt says the opposite (a gene-disease link must not raise confidence on its own). | `pipeline.py` `_assess_answers` | Ranking is a gene-disease lookup. Olmsted syndrome (TRPV3 gain-of-function) is #1. |
| D3 | `Disease` nodes are not canonicalized; no MeSH/MONDO cross-references are stored. | ingestion, `graph/builder.py` | Duplicates fill slots; CTD ID-matching never fires (0 ID matches, 3 fuzzy). |
| D4 | No direction of effect. `INHIBITS` a target is treated as equivalent to any `ASSOCIATED_WITH` gene-disease link. | schema | Loss-of-function and gain-of-function disease genetics are indistinguishable. |
| D5 | Known indications are appended to the name (`"... (known indication)"`), producing duplicate rows, and only 2 of 50 are used. | `cli.py`, prompt | Wasted signal and noisy output. |
| D6 | Table order and metric order differ. The table sorts by `gene_pathway_found`; metrics sort by `predicted` then `confidence`. | `cli.py` vs `accuracy.py` | P@1 = 1.0 while the displayed #1 is wrong. |
| D7 | ROC-AUC is computed over only the agent's own ~10 outputs, not the disease universe. | `accuracy.py` | 0.929 is not comparable to any published number. |
| D8 | `INDICATED_FOR` (OpenTargets/ChEMBL) is visible to the agent while being scored against CTD, which overlaps it. | pipeline + eval | Partly measures label copying (the leakage already named in `hybrid-graphrag-architecture.md` §8.1). |
| D9 | Groundedness = share of cited edge IDs that exist in Neo4j. The model copies IDs it was handed, so this is near-vacuous. | `cli.py` | "1.00" carries little information. |
| D10 | 0 PMIDs cited though 8 paths had literature. Likely the tier-3 drug-level backfill dominates (**unverified**; log `_match_tier` to confirm). The model free-types PMIDs and the pipeline filters them against what was shown. | `vector_tools.py`, prompt | The literature layer contributes nothing visible. |
| D11 | Two LLM calls where the second overwrites the first. | `pipeline.py` | The synthesize stage's chains and confidences are mostly discarded. |

---

## 3. Funnel overview

```mermaid
flowchart TD
  A[Resolve drug] --> B[Candidate generation<br/>~100 diseases]
  B --> C[Canonicalize to disease concepts]
  C --> D[Feature scoring, no LLM]
  D --> E[Short list ~30]
  E --> F[Evidence retrieval per candidate]
  F --> G[LLM pointwise judgment, parallel]
  G --> H[Optional bounded tool loop<br/>uncertain candidates only]
  H --> I[Blend scores, apply known-indication cap]
  I --> J[Top 10]
  J --> K[SelfCheck: deterministic]
  K --> L[DrugDiseasePrediction, at most 10]
```

| Stage | Store(s) | LLM? | Output | Status |
|---|---|---|---|---|
| 0 Resolve | Graph | no | `drug_id`, synonyms | **[shipped]** |
| 1 Generate | Graph | no | ~100 `CandidateDisease` | **[planned]** (replaces D1) |
| 2 Canonicalize | Graph (xrefs) | no | one row per disease concept | **[planned]** (needs ingestion work) |
| 3 Score | Graph, Qdrant counts | no | feature vector and score per candidate | **[planned]** |
| 4 Evidence | Qdrant | no | chunks with stable IDs for the short list | **[shipped]**, to be rescoped per candidate |
| 5 Judge | - | yes (parallel) | verdict, chain, cited chunk IDs | **[planned]** (replaces synthesize + assess) |
| 5b Tool loop | Graph, Qdrant | yes (bounded) | refined verdicts | **[planned]**, optional |
| 6 Select | - | no | top 10, known-indication cap | **[planned]** |
| 7 SelfCheck | Graph, Qdrant payloads | no | verified or repaired output | **[shipped]**, to be rewritten |

Budgets (settings, with defaults): `candidate_pool = 100`, `rerank_k = 30`, `final_n = 10`, `known_cap = 5`, `tool_loop_max_calls = 8`.

---

## 4. Stage specifications

### 4.1 Candidate generation (replaces `find_candidate_paths`)

Each candidate is a **disease**, not a (target, disease) pair. Union of these sources, each tagged on the candidate (`sources: set[str]`):

| Source | Method | Notes |
|---|---|---|
| `target_mediated` | Aggregate by disease: all targets of the drug that have an `ASSOCIATED_WITH` edge to the disease, with edge scores. Rank **in Cypher before `LIMIT`**. | Fixes D1. Keep all supporting targets per disease. |
| `k_paths` | K diverse shortest loopless paths between the drug and candidate diseases (K-Paths, Yen's algorithm with a relational-diversity penalty). | Training-free; adds multi-hop routes through pathways. |
| `similar_drugs` | Drugs sharing targets (Jaccard on target sets) and the diseases they treat. | **Only works if the graph holds many drugs.** Ingestion is per drug (`push_hybrid`), so this requires broader ingestion or a PrimeKG-style base graph. Skip gracefully if the graph has fewer than about 50 drugs. |
| `known_indication` | Direct `INDICATED_FOR` edges. | Flagged `is_known = True`; removed from the pool entirely in mask mode (§7). |
| `kge_prior` (optional) | Link-prediction score from a KGE model trained on the graph, or TxGNN scores. | Cheap recall booster; also an evaluation arm. |

### 4.2 Canonicalization

- Ingestion stores cross-references on every `Disease` node: `mondo_id`, `efo_id`, `mesh_ids`, `umls_cui`, plus ancestors at a fixed level.
- Candidates are merged into **concepts** by shared xref, then by ontology ancestor when siblings are near-synonyms (for example venous thrombosis, venous thromboembolism, thromboembolism). The representative is the most specific, best-supported member; the others are recorded as `aliases`.
- This is the prerequisite for ID-based CTD matching and for a meaningful top 10.

### 4.3 Feature scoring (no LLM)

Per candidate concept, computed from the graph and Qdrant counts:

| Feature | Meaning |
|---|---|
| `n_targets` | distinct drug targets linked to the disease |
| `dt_strength` | strength of drug-target edges (potency or normalized score) |
| `td_strength` | gene-disease association strength (OpenTargets overall and genetic scores; DisGeNET) **as one feature among many** |
| `direction_ok` | whether drug action (inhibit or activate) is compatible with disease mechanism; `null` when the source gives no direction (**do not guess**) |
| `pathway_overlap` | shared Reactome pathways between targets and the disease |
| `similar_drug_support` | similar drugs (4.1) that treat it |
| `literature_cooccur` | count of Qdrant chunks tagged with both drug and disease IDs |
| `n_sources` | independent sources supporting the candidate |
| `degree_penalty` | log of disease node degree (popularity correction) |
| `is_known`, `clinical_phase` | known-indication status and highest phase if the edge carries it (**verify what `normalized_score` encodes on `INDICATED_FOR` edges**) |

Scoring model: start with hand-set weights; replace with logistic regression fit on other drugs with leave-drug-out validation once the batch evaluation (§7) exists. The score is the sole basis for the cut from ~100 to ~30. It also provides the AUPRC and Recall@50 reported in §7.

### 4.4 Evidence retrieval

Reuse the shipped tiered `get_path_evidence`, but scoped per candidate concept and with:
- every chunk given a stable `chunk_id` that is shown to the model;
- the match tier logged (D10), and tier-3 (drug-only) chunks labeled as such in the prompt so the model cannot treat them as disease-specific evidence.

### 4.5 LLM judgment (replaces synthesize + assess)

One PydanticAI call **per short-list candidate**, run concurrently (bounded by a semaphore). Input: the drug, the candidate's graph paths with edge IDs, its features, and its labeled chunks. Output, validated by Pydantic:

```python
class CandidateJudgment(BaseModel):
    disease_concept_id: str
    verdict: Literal["supported", "weak", "unsupported", "contraindicated"]
    mechanism_consistent: bool          # drug action compatible with disease mechanism
    chain: list[MechanisticEdge]        # reuse existing edge type; graph_edge_id only if copied
    cited_chunk_ids: list[str]          # must be a subset of the chunks shown
    key_quote: str | None               # must be a substring of a cited chunk
    justification: str                  # 1-3 sentences
```

Rules in the prompt:
- Gene-disease association alone does not establish therapeutic relevance.
- A known indication is reported as known; do not present it as a discovery.
- Cite chunk IDs only; PMIDs are derived from chunk payloads by code.
- `unsupported` or `contraindicated` verdicts demote the candidate regardless of feature score.

Optional **refute pass** (adversarial, after RareAgent): a second call per top candidate asked to argue against the association using the same evidence; a strong refutation lowers the verdict. Enable only if the evaluation shows judge over-confidence.

### 4.6 Bounded tool loop (optional)

For candidates the judge marks `weak` with high feature score, or where chunks are thin, run a PydanticAI agent with a budget (`tool_loop_max_calls`) and a closed toolset: `expand_entity`, `get_edge_evidence`, `search_literature`, `link_entity`, a few **templated** Cypher queries (never free-form Cypher). This restores v2's iterative retrieval without v2's unbounded exploration. Build last; evaluate it as its own arm.

### 4.7 Selection

1. Final score = calibrated blend of the feature score and the judgment (verdict-mapped), fixed by validation, never a single source overriding.
2. Deduplicate by concept.
3. Apply `known_cap` to concepts with `is_known`; unfilled slots go to novel candidates.
4. Take the top **10**. Tag each `known` or `novel`.
5. Table order, `DrugDiseasePrediction.associations` order and metric order all use this one `rank_key` (fixes D6).

### 4.8 SelfCheck (deterministic, no retry loop)

- `graph_edge_id` values exist in Neo4j (kept).
- `cited_chunk_ids` are a subset of the chunks shown; PMIDs are taken from payloads.
- `key_quote` is a substring of a cited chunk; otherwise the quote is dropped and the candidate's evidence downgraded.
- On failure, repair by dropping the invalid field rather than re-prompting. The old synthesize-retry loop is removed.

Reported metrics:
- **Groundedness:** share of non-null `graph_edge_id`s that exist.
- **Evidence support:** share of final answers with at least one valid cited chunk from a disease-specific tier.
- **Citation validity:** cited PMIDs that exist and appear in the cited chunk's own payload.

---

## 5. Output contract

`DrugDiseasePrediction` is unchanged except:

- `associations: list[ScoredAssociation]` with `max_length = 10`.
- `ScoredAssociation` gains `is_known: bool`, `aliases: list[str]`, `sources: list[str]`, `cited_chunk_ids: list[str]`, and drops the DisGeNET-override fields (`disgenet_score` becomes an informational feature, `gene_pathway_found` is removed).
- `confidence` is the final blended score; it is never overwritten after selection.
- The wide scored pool (~100) is written to a separate internal artifact (`CandidatePool`), not to the prediction, so wide metrics can be computed without widening the answer.

---

## 6. Where web search fits

Unchanged in intent: Tavily is a fallback and an evaluation baseline, not a first-class path. It is available only inside the optional tool loop (4.6) and in the web-search baseline arm, domain-restricted as in v2 (`ArmConfig.allowed_search_domains`). Web results carry no `graph_edge_id` and are labeled literature-only.

---

## 7. Evaluation

CTD runs outside the agent, as a batch step. The agent must never see CTD.

**Modes.**
- **Mask mode (prediction):** `INDICATED_FOR` edges for the evaluated drug are removed from candidate generation and from the LLM's view. This is the clean measure of mechanism and literature reasoning, and `known_cap = 0`.
- **Open mode (recovery):** known indications are visible. Measures how well the system reproduces and prioritizes what is already known.

**Matching.** MeSH ID via the canonical concept's `mesh_ids` first (after 4.2), fuzzy name as fallback; report the share of matches by tier.

**Metrics.**

| Metric | Computed on | Why |
|---|---|---|
| Precision@10, Hits@10, MRR | final 10 | what the user sees |
| Recall@50/100, AUPRC, AUROC | the internal scored pool (~100) plus sampled negatives from the reachable-disease universe | separates candidate-generation quality from LLM ranking |
| Groundedness, evidence support, citation validity | final 10 (4.8) | grounding |
| Novelty | final 10 not in CTD but backed by a graph path above threshold | surfaced for manual review, never penalized |
| Known fraction | final 10 | confirms the cap works |

Recall@10 is capped at 10 / |CTD set| and is not the headline number.

**Scale.** Single-drug results are noise. Run a drug set with leave-drug-out fitting of the scorer (4.3).

**Arms** (each is an entry point or toggle on the same pipeline):

| Arm | Description |
|---|---|
| A. Web search only | v2 baseline, retained |
| B. Vector only | skip graph stages; open literature search |
| C. Graph features only | stages 1-4.3 with no LLM; top 10 by score |
| D. Graph + LLM judge, mask mode | the proposed system, clean read |
| E. Graph + LLM judge, open mode | recovery |
| F. D + tool loop / refute | measures the optional stages |
| G. Similar-drug or KGE or TxGNN only | external-style baseline |

C vs D isolates the LLM's contribution. G tests whether the graph reasoning adds anything over standard link prediction.

---

## 8. Research basis

Read from abstracts only; none of these was reproduced here.

| Work | Idea used |
|---|---|
| K-Paths (arXiv 2502.13344) | Diverse K-shortest loopless drug-to-disease paths as LLM context; training-free; zero-shot gains on drug repurposing |
| DrugKLM (arXiv 2604.19815) | KG structure plus LLM mechanistic reasoning; guards against ranking well-connected rather than plausible candidates; beats TxGNN on its benchmarks |
| TxGNN (Nature Medicine) | Zero-shot GNN prior; evaluation arm G |
| DrugMCTS (arXiv 2507.07426), ESCARGOT (PMC12326721) | Iterative, feedback-driven retrieval; LLM-issued graph queries (basis of 4.6) |
| RareAgent (arXiv 2510.05764) | Adversarial support-versus-refute evidence building (basis of the refute pass) |
| DeepRoot (arXiv 2606.15931) | Tool-using LLMs without KG verification hallucinate evidence on most claims; KG-verified claims much less (basis of 4.8) |
| UniD3, DrugReX | LLM extraction of drug-disease triples from PubMed; a route to add treats / no-effect / contraindicated edges |
| Topology-bias preprint (bioRxiv 2026.01.12.699148) | GNN popularity bias toward high-degree nodes (basis of `degree_penalty`) |

---

## 9. Framework decision

PydanticAI for the LLM calls; stages as plain async functions over typed dataclasses. `pydantic-graph` 2.54 ships a fork/join/decision builder API that is more involved than the node-return-type model the first draft assumed, and this pipeline needs no replay or checkpointing. Revisit if durability or genuinely separate cooperating agents (disease-to-drug direction, clinician-review gates) become requirements. LangGraph remains the better fit in that case.

Observability: PydanticAI's Logfire integration should be enabled so per-stage latency, per-candidate judgment calls and budget use are inspectable.

---

## 10. Implementation plan

**Status (6 November 2026):** phase 0 **done**. Phase 1 **done in code, not yet exercised end to end** (specs in `sbd/feature-disease-canonicalization/` and `sbd/feature-indication-masking/`; offline checks pass; needs a re-ingest of each drug to take effect). Phase 1 limits found: only some resolved diseases carry a MeSH id (HP/EFO phenotype records often have none, so those still fall back to name matching), and sibling concepts are not clustered, only their ancestors are stored.

| Phase | Scope | Fixes |
|---|---|---|
| 0 | Quick fixes in place: aggregate per disease and rank before `LIMIT`; remove the DisGeNET override and `gene_pathway_found` sort; merge duplicate diseases by normalized name as a stopgap; single `rank_key` for table and metrics; strip the "(known indication)" name suffix | D1, D2, D5, D6 |
| 1 | Ingestion: store disease xrefs and ancestors; concept merge; `INDICATED_FOR` mask flag | D3, D8 |
| 2 | Batch evaluation over a drug set; mask/open modes; Recall@50, AUPRC, AUROC on the internal pool; log `_match_tier` | D7, D10 |
| 3 | Feature scorer; arm C (no LLM) and arm G baselines | D4 (partly) |
| 4 | Pointwise LLM judge with chunk-ID citations; 10-answer cap and known-indication cap; deterministic SelfCheck | D9, D10, D11 |
| 5 | K-Paths and similar-drug sources (needs broader ingestion) | recall |
| 6 | Tool loop and refute pass; evaluate as arm F | optional |

Spec-based development applies (`CLAUDE.md`): each phase from 1 onward gets an `sbd/feature-<name>/` chain before code. Phase 0 is bug fixes and does not.

---

## 11. Open questions

1. Does the graph hold enough drugs for `similar_drugs` (4.1)? If not, is broader ingestion or loading PrimeKG as a base graph in scope?
2. **Answered:** `normalized_score` on `INDICATED_FOR` edges is the OpenTargets `maxClinicalStage` mapped to 0-1 (APPROVAL 1.0, PHASE_3 0.8, ... EARLY_PHASE_1 0.2), so `clinical_phase` is available as a feature. Note the client also truncates indications to the first 50 rows (`max_indications=50`), so "50 known indications" is a cap, not the true count, and includes Phase 1-3 candidates, not only approvals.
3. Source of direction of effect (`direction_ok`): OpenTargets genetic evidence with effect direction, or literature extraction? If neither is ingested, the feature stays `null`.
4. Default `known_cap`: 5 of 10, or zero in the user-facing output with known indications used only as an internal signal?
5. Should the refute pass be on by default, or only after the evaluation shows judge over-confidence?
6. MONDO-to-MeSH coverage: if cross-references are incomplete, add EFO/UMLS before the fuzzy fallback, or accept a lower ID-match rate?

---

*Revision 2 of DrugDiseaseGraphRag's agent layer. Builds on `hybrid-graphrag-architecture.md` (29 September 2026), the v2 agent in `DrugDiseasePrevImpl`, and a review of the shipped v1 pipeline on 6 November 2026.*

# Agent Architecture for Hybrid GraphRAG Retrieval

**Companion to `hybrid-graphrag-architecture.md` · Draft for review**

- **Repository:** DrugDiseaseGraphRag
- **Scope:** The retrieval + reasoning layer only (`hybrid-graphrag-architecture.md` §2, §7). Ingestion, Neo4j schema, Qdrant schema and the shared-ID contract are unchanged and are not repeated here — see that document for §1–§6.
- **Date:** 6 October 2026

This document goes one level deeper than §7 of the architecture proposal: it specifies *how* the agent is built, not just which tools it has. It answers two questions the prior doc left open: what control flow turns "a graph and a vector store" into one hybrid retriever rather than two retrievers bolted together, and which orchestration framework should run it.

---

## Summary

- **The agent is one typed state machine, not a free-form ReAct loop.** Stages are explicit nodes: overview → candidate paths (graph) → per-path evidence (vector) → gap-filling search → entity linking → synthesis → self-check. This is what makes the hybrid property structural instead of a prompting convention — the agent *cannot* synthesize before it has walked the graph, because the graph step is a typed predecessor node, not a tool it might skip.
- **Framework: PydanticAI for the agent and tools, `pydantic-graph` for the stage control flow.** Not LangGraph. Reasons, in order of weight: (1) this is a single-agent, no-human-in-the-loop, no-concurrent-sub-agent workflow — the problem LangGraph is strongest at (multi-agent coordination, interrupts, long-running durability across process restarts) doesn't exist here; (2) `DrugDiseasePrevImpl` already runs on PydanticAI (`evidence_agent.py`), so staying on it keeps the tool layer, `DrugDiseasePrediction` schema, and the arm-comparison harness (`experiment/arms.py`) unchanged; (3) `pydantic-graph` gives the explicit staged flow above with typed inter-node state, which a bare PydanticAI `Agent.run` tool loop cannot express, closing the gap to LangGraph's main advantage for this use case. §9 has the full comparison and what would change the answer.
- **Graph-RAG property preserved:** candidate `Drug → Target → (Pathway) → Disease` paths are proposed by Neo4j traversal before any LLM call, ranked by the §7.3 rule, and the LLM only ever reasons over paths it already has IDs for.
- **Vector-RAG property preserved:** every candidate path is backed by a live hybrid (dense + sparse) Qdrant query scoped to that path's entity IDs, plus an open-ended fallback search for mechanisms the graph doesn't contain.
- **Hybrid-ness is enforced by the state machine, not by instructions.** The LLM only sees evidence the pipeline has already joined across stores (`edge_id → doc_ids → chunk payload`); it does not independently decide whether to "use the graph" or "use the vector store."
- **Output contract is unchanged:** `DrugDiseasePrediction` plus the `graph_edge_id` field already proposed in §7.4, so arms A–D in §8 of the architecture doc stay comparable.

---

## 1. Why not a bare tool-calling loop

`DrugDiseasePrevImpl`'s `evidence_agent.py` gives the LLM nine-odd tools and a system prompt that *describes* a workflow ("start with get_evidence_overview, then search...") but does not *enforce* it. Two consequences, both visible in that codebase:

- Nothing stops the model from calling `search_evidence` first and never touching the structured lookups, or vice versa — the "hybrid" property is a suggestion in the prompt, not a property of the system. The separate `GroqReActAgent` baseline in `react_instructor_agent.py` shows the other extreme: a hand-rolled ReAct loop needed just to get *any* structure (`sufficient_information`, explicit `tool_calls`) out of a model that doesn't support native function calling.
- The v2 runner caps tool calls at 25 as a blunt backstop against the model looping. There's no way to say "graph exploration gets at most 8 calls, evidence lookup gets at most 15" — the budget is global and flat.

For a hybrid retriever specifically, that matters more than for a single-store RAG agent: if the model can reach `search_literature` before it has any graph paths, it will fall back to the old vector-only behavior whenever a query is easy to answer from text alone, and the graph becomes decorative. The fix is to make "propose paths first" a structural precondition, not a prompt instruction — which is what a typed graph of stages gives you and a tool loop doesn't.

---

## 2. Stage graph

```mermaid
stateDiagram-v2
  [*] --> Overview
  Overview --> ProposePaths
  ProposePaths --> NoPaths: zero candidate paths
  ProposePaths --> GatherEvidence: paths found
  NoPaths --> OpenSearch
  GatherEvidence --> OpenSearch: coverage gap
  GatherEvidence --> LinkEntities
  OpenSearch --> LinkEntities
  LinkEntities --> Synthesize
  Synthesize --> SelfCheck
  SelfCheck --> Synthesize: citation/edge check failed, retries left
  SelfCheck --> [*]: emit DrugDiseasePrediction
```

| Node | Store(s) touched | Purpose | Typical tool calls |
|---|---|---|---|
| `Overview` | Graph | `get_drug_overview` — confirms the drug resolved, source status, rough reachability | 1 |
| `ProposePaths` | Graph | `find_candidate_paths` — ranked Drug→Target→(Pathway)→Disease paths per §7.3 | 1 |
| `GatherEvidence` | Vector | `get_edge_evidence` per surviving path (parallelizable); drops paths with no literature support below a floor | ≤ `top_k_paths` |
| `OpenSearch` | Vector | `search_literature` — fallback when `ProposePaths` returned nothing, or a high-ranked path has thin literature coverage | 1–3 |
| `LinkEntities` | Both | `link_entity` on any free-text mention the LLM introduces in its draft reasoning that isn't already an ID (e.g. a mechanism named in a fetched abstract but absent from the graph) | 0–5 |
| `Synthesize` | — (LLM only) | One PydanticAI agent call with `output_type=DrugDiseasePrediction`, given only the joined evidence assembled so far | 1 |
| `SelfCheck` | PubMed, Graph | `validate_pmids` on every cited PMID; checks every `graph_edge_id` the model stated actually exists; loops back to `Synthesize` with a correction prompt on failure (bounded retries) | 1–2 |

This is the same sequence as the architecture doc's §7.2 sequence diagram, made explicit as typed nodes with typed state passed between them instead of a sequence of tool calls the model chooses on its own.

---

## 3. Typed state

`pydantic-graph` nodes share a single typed state object across the run — this is the part a bare PydanticAI `Agent` cannot express, and the main thing LangGraph would otherwise be reached for.

```python
@dataclass
class RetrievalState:
    drug_id: str
    drug_name: str

    # filled by Overview
    source_status: dict[str, str] = field(default_factory=dict)

    # filled by ProposePaths
    candidate_paths: list[RankedPath] = field(default_factory=list)

    # filled by GatherEvidence / OpenSearch
    evidence_by_path: dict[str, list[EvidenceChunk]] = field(default_factory=list)
    open_search_hits: list[EvidenceChunk] = field(default_factory=list)

    # filled by LinkEntities
    resolved_mentions: dict[str, str] = field(default_factory=dict)  # text -> canonical ID

    # budgets, decremented by each node
    tool_calls_remaining: int = 25
    synth_retries_remaining: int = 2

    # SelfCheck findings, consumed by the Synthesize retry
    validation_errors: list[str] = field(default_factory=list)
```

- `RankedPath` and `EvidenceChunk` are thin wrappers around the existing `GraphEdge` (`src/schemas/graph.py`) and the Qdrant payload shape from §5.3 of the architecture doc — no new entity schema, just the join already specified in §6.
- Each node receives `GraphRunContext[RetrievalState, AgentDeps]`, where `AgentDeps` is the existing-shaped dependency container (Neo4j driver, Qdrant client, settings) — a direct extension of `EvidenceDeps` in `DrugDiseasePrevImpl/src/agents/deps.py`, not a replacement.
- Per-node budgets (last row of the table in §2) are enforced by decrementing `tool_calls_remaining` inside each node and routing to `Synthesize` early if it hits zero, rather than the global 25-call cap applied uniformly across every tool as in v2.

---

## 4. Tool contracts

Unchanged from architecture doc §7.1, restated here as the actual function signatures the `GatherEvidence` / `OpenSearch` / `LinkEntities` nodes call (these remain plain PydanticAI tools — `pydantic-graph` nodes call into a PydanticAI `Agent` or into typed functions directly, they don't need to re-implement retrieval):

```python
async def get_drug_overview(drug_id: str) -> DrugOverview: ...

async def find_candidate_paths(
    drug_id: str, max_hops: int = 3, limit: int = 50
) -> list[RankedPath]: ...

async def expand_entity(
    entity_id: str, edge_types: list[EdgeType] | None = None
) -> list[GraphEdge]: ...

async def get_edge_evidence(
    edge_id: str, query: str | None = None, k: int = 5
) -> list[EvidenceChunk]: ...

async def search_literature(
    query: str, entity_ids: list[str] | None = None, k: int = 10
) -> list[EvidenceChunk]: ...

async def link_entity(text: str, entity_type: EntityType) -> str | None: ...

async def validate_pmids(pmids: list[str]) -> dict[str, bool]: ...
```

Only `Synthesize` runs an LLM. Every other node is deterministic retrieval code with no model call — which is also why per-node tool budgets are meaningful: a graph or vector lookup doesn't "decide" to call itself twice, so most of the 25-call budget concern from v2 disappears outside `GatherEvidence`'s fan-out over paths.

---

## 5. Where web search fits

`plan.md` §2.4 and the v2 `GroqReActAgent`'s `build_tavily_tool` already establish the pattern: Tavily is a *fallback* source, not a replacement for the structured APIs. In this architecture it sits inside `OpenSearch`, gated the same way the architecture doc's §7.2 "mechanism missing from the graph" branch describes:

- `OpenSearch` is only entered when `ProposePaths` returns zero paths, or when a path that ranked highly has fewer than some threshold of supporting chunks from `get_edge_evidence`.
- It is domain-restricted the same way `ArmConfig.allowed_search_domains` restricts it in v2 (PubMed, ClinicalTrials.gov, OpenTargets, DGIdb, PharmGKB, EBI, UniProt) so it supplements rather than competes with the curated sources.
- Results from `OpenSearch` carry no `graph_edge_id` and are surfaced to `Synthesize` as literature-only evidence, same as the architecture doc's §7.4 "literature-only chains" rule — so arm comparisons (§8) aren't contaminated by web results masquerading as graph-grounded ones.

This keeps Tavily as the extension point `plan.md` scoped it to be, without making it a first-class retrieval path that the graph/vector hybrid has to account for in ranking.

---

## 6. Output and evaluation compatibility

- `Synthesize` still targets `output_type=DrugDiseasePrediction` (`DrugDiseasePrevImpl/src/schemas/prediction.py`), extended with `MechanisticEdge.graph_edge_id: str | None` exactly as architecture doc §7.4 specifies.
- `SelfCheck` is new relative to v2: it runs `validate_pmids` and a `graph_edge_id` existence check *before* the run ends, and on failure re-enters `Synthesize` with the specific failures listed (bounded by `synth_retries_remaining`). v2 validates PMIDs as just another tool the model may or may not call; here it's a mandatory gate, which should reduce the "do not fabricate PMIDs" failure mode the v2 prompt currently only asks nicely for.
- Arms A–D (architecture doc §8.1) map onto this graph by disabling nodes rather than tools:
  - **A. Vector only** — skip `Overview`/`ProposePaths`/`GatherEvidence`, enter directly at `OpenSearch`.
  - **B. Graph only** — skip `OpenSearch`/vector calls inside `GatherEvidence` (paths proposed but unevidenced, or evidenced only by graph edge properties).
  - **C. Hybrid** — full graph above, `INDICATED_FOR` edges excluded from `ProposePaths`.
  - **D. Hybrid + indications** — full graph, `INDICATED_FOR` included.
  
  This is a cleaner ablation mechanism than v2's `ArmConfig(uses_web_search=...)` flag toggling, because each arm is a different entry point into the same typed graph rather than a different tool allowlist layered onto one prompt.

**Implementation note (2026-10-07):** the shipped v1 (`src/agents/pipeline.py`, `src/retrieval/graph_tools.py`) does not implement the A–D entry-point toggle above. It runs what's closest to **Arm D** unconditionally: `get_known_indications` fetches the direct `INDICATED_FOR` edges and feeds them into the agent's context as a clearly-labeled, separate "KNOWN INDICATIONS" section (distinct from the mechanistic `CANDIDATE GRAPH PATHS`), rather than holding them out. This was a deliberate choice after review — holding out information the graph actually contains, with no way to see or use it, didn't make sense as a default for a single-drug exploratory tool; the arms A–D framing is more valuable as an *evaluation* tool (comparing configurations against CTD, §7) than as the retrieval agent's everyday behavior. The CLI's results table flags which predicted associations matched a known-indication edge, and prints a reminder that CTD precision/recall partly measures whether the agent can see a label CTD effectively duplicates (architecture doc §8.1's exact leakage concern) rather than purely measuring graph+vector reasoning. Arm-style ablation (hide `INDICATED_FOR` for a clean Arm C read) remains future work, not yet wired to a flag.

---

## 7. CTD ground-truth evaluation

This closes the loop the project memory has had marked as deferred: CTD evaluation runs against the agent's **final** `DrugDiseasePrediction`, the same point `DrugDiseasePrevImpl/src/evaluation/accuracy.py` already consumes — nothing about this section changes once the graph in §2 exists, because evaluation only ever sees the output, never the run.

**Where it sits.** Outside the agent graph entirely, as a batch step after the orchestrator finishes a drug set — not a `pydantic-graph` node, and not something `SelfCheck` calls. The agent must never see CTD during a run: that's the same leakage boundary architecture doc §8.1 already draws around OpenTargets `INDICATED_FOR` edges, extended to the ground truth itself. This matches the "Evaluation" layer already named (but unbuilt) in architecture doc §2's layer table and scheduled in architecture doc §9 Phase 5.

**Ground truth loader.** Port `DrugDiseasePrevImpl/src/data/ctd.py` (`CTDClient`) essentially unchanged — it already parses `CTDRecord.disease_id` (a MeSH ID, e.g. `MESH:D003920`) out of the TSV, it's just unused for lookup today since v2 only indexed by drug/disease *name*. The one addition: also index `drug_lower -> {mesh_id}` so the therapeutic set can be joined against `Disease.mesh_ids` from the graph schema (architecture doc §3.2, §4.1) instead of only matching name strings.

**Matching — two tiers, same intent as architecture doc §8 ("report what share of matches used each method"):**

1. **ID match (new).** For each `ScoredAssociation`, resolve its `disease_id` to a graph `Disease` node and read its `mesh_ids` property. If any of them intersects the drug's CTD therapeutic MeSH-ID set, it's a match — exact, no fuzzing, and no dependency on how either side spelled the disease name.
2. **Fuzzy fallback (ported as-is).** For associations where `disease_id` didn't resolve to a graph node at all — most likely literature-only chains from `OpenSearch`, or anything `LinkEntities` couldn't link — fall back to `accuracy.py`'s `_deep_normalize_disease` + `rapidfuzz.fuzz.token_sort_ratio` (threshold 80) exactly as it runs today.
3. The evaluation report records which tier matched each hit, so the ID-match rate is visible per architecture doc §10.1's risk about incomplete MONDO↔MeSH mapping.

**Metrics — reusing v2 unchanged, plus two new ones this design makes computable:**

- **Accuracy**, verbatim from `accuracy.py`: `DrugMetrics` / `AggregateMetrics` / `aggregate_metrics` — Precision@1, Precision@10, Recall@1, Recall@10, ROC-AUC over `ScoredAssociation.confidence`. These functions only read `DrugDiseasePrediction`, so porting them requires no change for this agent's output beyond the `graph_edge_id` field already specified in §6.
- **Groundedness** (architecture doc §8.2, now concretely wired): share of `MechanisticEdge`s with a non-null `graph_edge_id` that `SelfCheck` confirmed actually exists in Neo4j — i.e. this metric is a report of `SelfCheck`'s own gate outcomes, not a second independent check.
- **Citation validity**, stricter than v2's "PMID exists": share of cited PMIDs that both pass `validate_pmids` *and* appear in the `doc_ids` of the specific `graph_edge_id` they were cited for (architecture doc §6's consistency contract). v2 only checked the PMID was real, not that it supported the claimed edge.
- **Candidate novelty** (architecture doc §8.2): predictions absent from CTD but backed by a `graph_edge_id` path above a ranking threshold — surfaced for manual review, never penalized.

**Per-arm reporting**, matching architecture doc §8.1 exactly: arms A–D (mapped to entry points per §6 of this doc) each get an independent `AggregateMetrics`. The one number that is *not* per-arm is graph reachability — "how many CTD positives are reachable via the graph without `INDICATED_FOR` edges" is computed once, directly from Neo4j, since it's a property of the graph, not of any arm's run.

---

## 8. Observability

`DrugDiseasePrevImpl`'s `.venv` already has `logfire` and `pai` (Pydantic AI's CLI) installed, suggesting Logfire was evaluated or used for tracing. PydanticAI's native Logfire integration instruments both `Agent.run` calls and `pydantic-graph` node transitions with no extra code, which is relevant here specifically because this architecture introduces multiple nodes with budgets and retries where "why did this drug take 40 seconds and 3 retries" needs to be answerable per-node, not just per-run. This is a reason in favor of staying in the PydanticAI ecosystem rather than a point specific to graphs.

---

## 9. Implementation plan (design only — no code in this pass)

| Phase | Scope |
|---|---|
| 1 | Define `RetrievalState`, `RankedPath`, `EvidenceChunk` as `pydantic-graph` state types; stub all seven nodes with their typed transitions, no tool bodies yet |
| 2 | Wire existing/ported tool implementations (§4) into `ProposePaths`, `GatherEvidence`, `OpenSearch`, `LinkEntities` |
| 3 | `Synthesize` as a PydanticAI `Agent[AgentDeps, DrugDiseasePrediction]` called from inside the graph node, reusing the existing system prompt structure from `evidence_agent.py` with the workflow section removed (the graph now enforces order, so the prompt only needs to describe the output contract) |
| 4 | `SelfCheck` gate + bounded retry back to `Synthesize` |
| 5 | Arm wiring per §6 of this document; verify arms A–D still produce comparable `DrugDiseasePrediction` outputs for the CTD evaluation in §7 |
| 6 | Port `CTDClient` and `accuracy.py` per §7; add MeSH-ID indexing to the ground-truth loader |

This sequencing is deliberately left unscheduled relative to the architecture doc's own §9 (entity resolution, document store, vector layer) — this agent cannot be built until those phases land, since `ProposePaths` and `GatherEvidence` depend on the Neo4j/Qdrant schemas those phases produce.

---

## 10. Framework comparison: PydanticAI (+ `pydantic-graph`) vs LangGraph

| Dimension | PydanticAI + `pydantic-graph` | LangGraph |
|---|---|---|
| Fit for this workload | Single agent, single LLM call per run (`Synthesize`), deterministic retrieval nodes around it — exactly `pydantic-graph`'s target shape: typed nodes, typed shared state, no concurrency between agents | Built for stateful multi-agent coordination, cyclical multi-LLM workflows, human-in-the-loop interrupts — all absent from this design |
| Continuity with existing code | Direct extension of `evidence_agent.py`, `deps.py`, `prediction.py` — no rewrite of the tool layer or output schema | Would require re-expressing tools, deps and the agent loop in LangGraph's node/edge model; `DrugDiseasePrediction` as `output_type` has no direct LangGraph equivalent (structured output is bolted on via a model wrapper, not native) |
| Type safety | Pydantic models end-to-end: tool args, tool returns, state, output. Matches this project's existing style (every schema in `src/schemas/` is already Pydantic) | Possible but not the framework's center of gravity; state is typically a `TypedDict`/dict passed through nodes |
| Durability across process restarts | Available via third-party integration (Temporal, DBOS, Prefect, Restate) if ever needed, but not required here — one drug's retrieval run completes in seconds to low minutes | Native strength — checkpointing, resumable graphs, replay. Valuable for long-running or human-reviewed workflows; this pipeline is neither |
| Operational cost | Reported as the lighter-weight, lower-latency option for single-agent extraction/retrieval workloads in current framework comparisons | Heavier runtime and steeper learning curve, which pays off specifically for multi-agent/human-review cases |
| When this answer would flip | If `plan.md` §2.5's disease→drug reasoning direction, or §3.1's EHR integration, turns into genuinely separate cooperating agents (e.g. a drug-centric agent and a disease-centric agent negotiating over shared state, or a clinician-review interrupt step) — that is squarely LangGraph's strength and PydanticAI's graph module does not aim to cover it |

**Recommendation:** PydanticAI for the agent and tools, `pydantic-graph` for the stage control flow in §2. Revisit only if the roadmap items above (multi-agent negotiation, human review gates, cross-process durability) become real requirements rather than `plan.md` possibilities.

Sources consulted: [LangGraph vs PydanticAI: Key Differences (2026)](https://agentsindex.ai/compare/langgraph-vs-pydanticai), [PydanticAI vs LangGraph: Two Production Bets](https://automationswitch.com/ai-workflows/pydanticai-vs-langgraph), [Pydantic AI multi-agent applications guide](https://pydantic.dev/docs/ai/guides/multi-agent-applications/), [Build durable agents with Restate and Pydantic AI](https://pydantic.dev/articles/restate-durable-execution-pydanticai).

---

## 11. Open questions for review

1. Should `GatherEvidence`'s per-path fan-out (`get_edge_evidence` for each surviving candidate path) run concurrently, and if so, is there a Qdrant Cloud free-tier rate limit worth budgeting for (same 1 GiB RAM constraint noted in architecture doc's README excerpt)?
2. What is the evidence-count floor below which `GatherEvidence` considers a path's literature support "thin" and triggers `OpenSearch`? This is a new tunable this design introduces that v2/architecture-doc didn't need, since v2 had no graph-first gating.
3. Should `SelfCheck` failures that exhaust `synth_retries_remaining` emit a prediction with a flagged `low_confidence`/`unverified_citations` marker, or drop the offending chain entirely? Affects how arms A–D's groundedness metric (architecture doc §8.2) should be read.
4. Does the arm-as-entry-point design in §6 fully replace `ArmConfig.arm_type`/`uses_web_search`, or should the existing `ArmConfig` model be kept as a thin wrapper that picks an entry node, to avoid touching `experiment/orchestrator.py` and `runner.py`?
5. When a predicted disease's `mesh_ids` is empty (MONDO node never got an MeSH cross-reference), should §7's fuzzy fallback also try EFO/UMLS cross-references before falling back to name matching, or is that extra tier not worth the complexity versus just reporting a lower ID-match rate?

---

*Draft proposal for DrugDiseaseGraphRag's agent layer. Builds on `hybrid-graphrag-architecture.md` (29 September 2026) and the agent code in `DrugDiseasePrevImpl` as of 6 October 2026.*

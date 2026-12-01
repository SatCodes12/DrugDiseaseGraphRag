# Low-Level Design

## Settings (`src/config/settings.py`)
```
funnel_candidate_pool: int = 100
funnel_shortlist_n: int = 30
funnel_vector_k: int = 40
funnel_rrf_k: int = 60
funnel_evidence_per_candidate: int = 3
```

## `src/retrieval/candidates.py`
```python
@dataclass
class Signals:
    known: bool = False
    clinical_phase: float | None = None          # INDICATED_FOR normalized_score
    known_edge_ids: list[str] = field(default_factory=list)
    lit_pmids: list[str] = field(default_factory=list)       # positive TREATS/PREVENTS only
    lit_strength: str | None = None                          # strongest of high > medium > low
    lit_edge_ids: list[str] = field(default_factory=list)
    lit_chunk_ids: list[str] = field(default_factory=list)
    quotes: list[str] = field(default_factory=list)
    neg_types: list[str] = field(default_factory=list)       # CAUSES, CONTRAINDICATED_FOR, NO_EFFECT_ON
    neg_strength: str | None = None
    n_targets: int = 0
    mech_edge_ids: list[str] = field(default_factory=list)
    gd_sources: list[str] = field(default_factory=list)
    vector_chunks: int = 0
    vector_score: float = 0.0
    # derived
    has_K / has_L / has_M / has_V (properties)

@dataclass
class Candidate:
    representative_id: str; label: str
    disease_ids: list[str]; aliases: list[str]
    signals: Signals; tier: int = 0; flags: set[str] = field(default_factory=set)
    graph_rank: int | None = None; vector_rank: int | None = None; fused: float = 0.0
    evidence: list = field(default_factory=list)             # short list only

def graph_first(reader, drug_id) -> dict[str, Candidate]     # keyed by disease id
def vector_first(store, drug_label, drug_id, *, k, rrf_k, exclude_types) -> dict[str, Candidate]
def fuse(graph: dict, vector: dict, *, rrf_k, pool) -> list[Candidate]
```
- `graph_first` uses one new reader method (below) returning one row per disease with all three signal groups, so no per-disease queries.
- `vector_first`: `store.hybrid_search(f"{drug_label} treatment of disease", limit=k, source_filter="pubmed", exclude_evidence_types=...)`. For each hit at rank `r` (0-based), for each id in `payload["disease_ids"]` with
  method `m = payload["tag_methods"].get(id, "dict")`: `score[id] += W[m] / (rrf_k + r)`, `chunks[id] += 1`. `W = {"edge": 1.0, "extract": 1.0, "mesh": 0.7, "dict": 0.4}`. Disease labels are filled from the graph reader in one call.
- `fuse`: graph order = candidates sorted by (number of K, L, M classes present descending, then label) giving `graph_rank`; vector order by score giving `vector_rank`. `fused = sum(1 / (rrf_k + rank))` over the orderings the candidate appears in.
  Keep the `pool` highest fused candidates, plus every candidate that has any of K, L, M (so no supported candidate is lost to the cap unless the pool overflows; overflow is dropped lowest fused first and counted in the audit).

## `src/retrieval/grouping.py` (pure)
```python
def group_candidates(ordered: list[Candidate], links: dict[str, set[str]], parent_of: dict[str, set[str]]) -> list[Candidate]
def merge_signals(members: list[Candidate]) -> Signals
```
- `ordered` is the pool in current rank order; `links[id]` is the set of directly linked ids (`SIMILAR_TO` neighbours plus direct `SUBCLASS_OF` parents and children); `parent_of[id]` lists direct parents, used to pick the more specific member.
- Algorithm: `assigned = set()`; for `c` in `ordered`: if `c` assigned, skip; members = [c] plus every unassigned candidate in the pool whose id is in `links[c.id]`; mark all assigned; do not expand from the absorbed members.
- `merge_signals`: union of id and PMID lists (stable order, deduplicated), `known` = any, `clinical_phase` = max, `lit_strength` and `neg_strength` = strongest, `n_targets` = sum of distinct targets (target ids are unioned and counted),
  `vector_chunks` = sum, `vector_score` = max.
- Representative: the member with the best tier (computed per member before merging). Ties go to the more specific disease, meaning a member that has a direct `SUBCLASS_OF` parent inside the group
  (the child is more specific than its parent); then to the member with more `lit_pmids`; then by label. The other members' labels become `aliases`.

## `src/retrieval/funnel.py`
```python
TIER_RULES ... 
def classify(c: Candidate, *, mask_known: bool) -> None      # sets c.tier and c.flags
def rank_key(c: Candidate) -> tuple
def run_funnel(drug_id, drug_label, reader, store, settings, *, mask_known=False) -> FunnelResult
```
- `classify`: `K = signals.known and not mask_known`; `L = len(lit_pmids) > 0` (positive literature only); `M = n_targets > 0`; `n = K + L + M`; `tier = 1 if n >= 2 else 2 if n == 1 else 3`.
  Flags: `mechanism_only` (M and not K and not L), `vector_only` (n == 0), `adverse_only` (`neg_types` contains CAUSES or CONTRAINDICATED_FOR and the candidate has no therapeutic signal at all: none of K, L, M),
  `conflicting_evidence` (L and NO_EFFECT_ON with neg_strength medium or higher). `NO_EFFECT_ON` at medium or higher with no L moves the candidate down one tier (max 3).
- `rank_key(c)` returns `(tier, class_order, -len(lit_pmids), -strength_rank(lit_strength), -(clinical_phase or 0), -n_targets, -vector_chunks, label)` where `class_order` is 0 for L-present, 1 for K-only, 2 for M-only, 3 otherwise.
- `run_funnel` order: graph_first -> vector_first (try/except; audit notes a skipped side) -> remove known groups when `mask_known` (the known set is read once from the graph) -> fuse -> read links for pool ids
  (`reader.expand_concepts`-style single query, see below) -> group -> classify -> sort by `rank_key` -> build the short list: all tier 1 and tier 2 candidates without `mechanism_only` or `adverse_only`, in order,
  up to `shortlist_n`; if that gives fewer than `settings.agent_final_n` (10), add `mechanism_only` candidates and then `vector_only` ones, in rank order, until the list has `agent_final_n` entries; `adverse_only` never enters -> evidence for the short list -> return.
- Evidence: for each member disease id: `store.hybrid_search(f"{drug_label} {label} treatment", limit=k, all_entity_ids=[drug_id, disease_id], source_filter="pubmed", exclude_evidence_types=...)`; merge by best score,
  keep `funnel_evidence_per_candidate`; label tier 1 if `chunk_id in signals.lit_chunk_ids` else tier 2. Searches run sequentially (30 short-list entries; the store call dominates).
- Audit counters: generated (graph, vector), pool, groups, tier counts, flag counts, short-list size, dropped by cap, vector side skipped.

## `src/retrieval/graph_tools.py` additions
```python
def get_drug_disease_signals(self, drug_id: str) -> list[dict]
def get_concept_links(self, disease_ids: list[str]) -> dict[str, set[str]]      # SIMILAR_TO + direct SUBCLASS_OF, both directions
```
- `get_drug_disease_signals`: one query returning, per `Disease`, the `INDICATED_FOR` edge (phase, edge id), the `llm_extract` edges from the drug (type, polarity, strength, pmids, chunk_ids, quotes, edge id),
  and an aggregated target-mediated section (`collect(DISTINCT t.id)` of targets reached by any drug-target edge, `collect(DISTINCT a.source_api)` of gene-disease sources, edge ids). Aggregated per disease in Cypher,
  with no `LIMIT` before aggregation. Edge ids use the same format as `edge_id_of` (`source|REL|target|source_api`).
- `get_concept_links`: single Cypher over the given ids; returns an adjacency dict. Parents of each id are returned separately via a second small query for representative choice.

## `src/retrieval/funnel_cli.py`
Resolves the drug through `Neo4jGraphReader.resolve_drug`, builds `HybridVectorStore.from_settings` (loading the query encoder only), runs `run_funnel`, prints the audit and a `tabulate` table of the short list
(rank, label, aliases, tier, K/L/M/V/N counts, flags). `--mask-known`, `--json PATH`, `--limit N` for printed rows.

## Verification (no evaluation track)
- Offline `scripts/check_retrieval_funnel.py` with a stub reader and stub store (hand-built signals and links):
  - tier assignment for every combination of K, L, M; V-only is tier 3;
  - gate: M-only ranks after L-only and K-only, enters the short list only for leftover slots; `adverse_only` never enters; `NO_EFFECT_ON` demotion and the `conflicting_evidence` flag;
  - grouping: a chain A-B-C where A links B and B links C yields {A, B} and {C}, not one group; a child is preferred as representative; signals are unioned; aliases kept;
  - fusion: a candidate present in both orderings outranks one present in one; pool cap drops lowest fused but never a K/L/M candidate until overflow, which is counted;
  - vector votes weighted by tag method; mask mode removes every group containing a known disease and ignores K;
  - determinism: two runs on the same stubs give identical order;
  - failure isolation: a vector search that raises still returns graph-first results with the skip noted.
- Live and read-only, by the user or me: `uv run python -m src.retrieval.funnel_cli "aspirin"` against the ingested graph. Check the audit against the measured funnel (92 diseases; 13 with two or more signals; 23 mechanism-only;
  no giant group), read the 30 rows, and look at where the thrombosis family and the known indications land. Re-run with `--mask-known`.
- The funnel makes no LLM call and executes no write query; the CLI opens Neo4j sessions in READ mode.

## Implementation notes (2026-11-09)
- `get_drug_disease_signals` runs three aggregated read queries (known, literature, mechanism) and merges them by disease id in Python, instead of one combined query. Still no `LIMIT` before aggregation.
  Added `get_disease_labels` (labels for vector-only diseases) and `get_concept_links` returns `(links, parent_of)` in one query.
- Negative literature also includes `TREATS` / `PREVENTS` edges whose polarity is `negative` (recorded as `PREVENTS:negative`), not only `CAUSES` / `CONTRAINDICATED_FOR` / `NO_EFFECT_ON`.
  Such an edge is not counted as positive literature. Positive literature requires polarity `positive` or `conflicting` (a conflicting edge also sets `conflicting_evidence`).
- The pool cap keeps up to `funnel_candidate_pool` supported (K/L/M) candidates by fused rank, then unsupported ones only if room remains; overflow is counted in `dropped_by_cap`.
- Short-list evidence queries use the representative's label for every member disease id (the filter is by member id).
- Files: `src/retrieval/candidates.py`, `grouping.py`, `funnel.py`, `funnel_cli.py`; settings `funnel_*`; offline checks `scripts/check_retrieval_funnel.py` (44 checks).

## First live run (2026-11-09, aspirin, Neo4j Aura + Qdrant Cloud)
- Open mode: 84 graph-first and 44 vector-first candidates, pool 99, 83 candidates after grouping (14 groups, largest 3), tiers 11 / 55 / 17, 20 `mechanism_only`, 2 `adverse_only`, short list 30 with no fillers. Evidence retrieval works (32 chunks, 18 labelled tier 1).
- Mask mode: 42 of 84 groups removed as known; 4 supported candidates remain, so 6 `mechanism_only` fillers bring the list to 10.
- Two bugs found and fixed: (1) `SearchResult.chunk_id` is the Qdrant point id (a UUID derived from the chunk id), not the raw chunk id kept in `payload["chunk_id"]`, so tier-1 labelling never matched; evidence now reports the payload chunk id.
  (2) Qdrant Cloud rejected the `evidence_type` filter used by masking because the field had no payload index (also affects `--mask-known` in the shipped agent); `evidence_type` is now in `_KEYWORD_INDEX_FIELDS` and the index was created on the collection.
- Known limitation: a gene-disease link built from PharmGKB toxicity annotations makes an adverse reaction look like a mechanism candidate (`Aspirin-induced asthma` ranks first among mechanism-only fillers in mask mode). The funnel only treats extracted `CAUSES` / `CONTRAINDICATED_FOR` edges as adverse evidence.

## PharmGKB toxicity as adverse evidence (2026-11-10)
- Of the 20 PharmGKB gene-disease edges on the aspirin graph, 12 are tagged Toxicity and 8 Efficacy in the annotation text (`(level N Toxicity|Efficacy)`). `aggregate_mechanism_rows` marks a disease `toxicity`-only when every PharmGKB edge to it is Toxicity;
  those edges are removed from the mechanism record and returned as `tox_edges`; edges from other sources stay. Diseases with any Efficacy annotation (myocardial infarction, coronary artery disorder) and unreadable categories are left alone.
- First version kept a toxicity-only disease with a DisGeNET link as `mechanism_only`; live, the asthma / aspirin-induced asthma group still ranked 7th among the mask-mode fillers. The rule is now: any adverse evidence (`CAUSES`, `CONTRAINDICATED_FOR`, `TOXICITY`) without a known indication or positive literature makes the candidate `adverse_only`
  regardless of its mechanism signal. Positive literature or a known indication rescues it. Verified live (graph-first, mask mode): the group no longer enters the short list.
- Limits: depends on the "(level N Category)" suffix, present on all 20 edges here but unchecked for other drugs; a variant that raises the risk of a bad outcome on a "Toxicity" annotation (for example myocardial infarction) stays ambiguous, so mixed diseases are not flagged.

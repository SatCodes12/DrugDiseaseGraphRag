# Low-Level Design

## Settings (`src/config/settings.py`)
```
judge_concurrency: int = 5
judge_chunk_chars: int = 900
agent_known_cap: int = 5
```
Model id: `--model` or `Settings.model_gpt_4_1`, passed to PydanticAI as `openai:<id>` as `cli.py` does.

## `src/schemas/prediction.py` (additive)
`ScoredAssociation` gains, all with defaults: `known_status: str | None = None`, `aliases: list[str] = []`, `tier: int | None = None`, `flags: list[str] = []`,
`verdict: str | None = None`, `cited_chunk_ids: list[str] = []`, `rationale: str = ""`. Nothing else changes. `rank_key` and `merge_duplicate_associations` are not used by the new engine.

## `src/agents/judge.py`
```python
class Judgment(BaseModel):
    verdict: Literal["supported", "weak", "unsupported", "contraindicated"]
    mechanism_consistent: bool | None = None
    rationale: str = Field(max_length=600)
    cited_chunk_ids: list[str] = []
    cited_edge_ids: list[str] = []
    key_quote: str | None = None

@dataclass
class JudgePacket:                # everything the model sees, and the sets used to verify its citations
    disease_id: str; label: str; aliases: list[str]
    text: str                     # rendered prompt block
    shown_chunk_ids: set[str]; shown_edge_ids: set[str]; shown_quotes: list[str]
    chunk_pmids: dict[str, str]   # raw chunk id -> pmid from payload
    edge_pmids: dict[str, list[str]]

def build_packet(drug_label, cand, known_status) -> JudgePacket
async def judge_candidates(packets, *, model_id, concurrency) -> dict[str, Judgment | None]
def check_judgment(j: Judgment, packet: JudgePacket) -> tuple[Judgment, dict]    # pure; returns cleaned judgment and drop counts
```
- `build_packet` renders: header (drug, candidate, aliases, KNOWN STATUS and clinical phase), a "LITERATURE EDGES" block (edge id, relation, polarity, strength, PMIDs, quotes), "NEGATIVE EVIDENCE" block, "MECHANISM" block
  (target symbols and counts, gene-disease sources, edge ids, with the explicit sentence "a target-disease association alone does not show the drug helps" when the candidate is `mechanism_only`), and "RETRIEVED CHUNKS"
  (raw chunk id, tier label, PMID, text truncated to `judge_chunk_chars`). Tier-2 chunks are labelled as disease-tagged text that may not mention the drug-disease relation.
- System prompt (constant): the F6 rules; asks for one `Judgment`; says to cite IDs exactly as shown, never write PMIDs, and to use `unsupported` when the shown evidence does not address whether the drug helps this disease.
- `judge_candidates`: `asyncio.Semaphore(concurrency)`; each task builds a PydanticAI `Agent(model_id, output_type=Judgment, instructions=PROMPT, retries=1)` once and runs `agent.run(packet.text)`; exceptions are caught per candidate and returned as `None`.
- `check_judgment`: `cited_chunk_ids &= shown_chunk_ids`; `cited_edge_ids &= shown_edge_ids`; `key_quote` kept only if `squash(key_quote)` is a substring of `squash(text)` of a cited chunk or of a shown stored quote (`squash` = lower-case, collapse whitespace);
  a `supported` verdict with no cited chunk and no cited edge left is downgraded to `weak` and the drop counts note `no_valid_citation`. Returns the cleaned judgment and `{"dropped_chunk_ids": n, "dropped_edge_ids": n, "dropped_quote": 0|1, "downgraded": 0|1}`.

## `src/agents/selection.py` (pure)
```python
KNOWN_CAPPED = {"approved_indication", "literature_reported"}
def known_status(cand: Candidate, *, mask_known: bool) -> str
def confidence_for(verdict: str, tier: int) -> float          # constants per F14
def select(cands: list[Candidate], judgments: dict[str, Judgment], *, final_n: int, known_cap: int, mask_known: bool) -> SelectionResult
def to_association(cand, judgment, packet, labels, status) -> ScoredAssociation
```
- `known_status`: `approved_indication` if `signals.known and not mask_known and (clinical_phase or 0) >= 0.99`; `investigational` if known with lower phase; `literature_reported` if `lit_edge_ids` and not known; else `novel`.
- `select`: eligible = candidates whose judgment is `supported` or `weak` (a missing judgment is treated as `weak` with flag `judge_failed`); sort by `(verdict_rank, funnel.rank_key(cand, mask_known))`; walk, adding a candidate unless its status is in `KNOWN_CAPPED` and the cap is reached,
  in which case it is held aside; stop at `final_n`; if fewer than `final_n` were taken, append held-aside candidates in order (recording `known_cap_relaxed = True`). Excluded list: `unsupported` / `contraindicated` with rationale. Guarantee: no two selected share a disease id or alias.
- `to_association`: `disease_name` = label, `disease_id` = representative id, `predicted` = verdict `supported`, `confidence` = `confidence_for`, `justification` = rationale, `literature_pmids` = PMIDs of valid cited chunks plus literature-edge PMIDs of valid cited edges (deduplicated, order kept),
  `evidence_chains` from the cited edges: a literature edge becomes a one-edge chain Drug -> Disease with the stored quote and PMID; a known-indication edge a chain with `INDICATED_FOR`; mechanism edges a Drug -> Target -> Disease chain using the two edge ids;
  `graph_edge_id` is the real id; entity names come from one label lookup (`labels`), falling back to the id text. New optional fields are filled from the candidate and judgment.

## `src/agents/funnel_agent.py`
```python
@dataclass
class FunnelAnswer: prediction; funnel; judgments; check: CitationReport; audit: dict; excluded: list[dict]

async def run_funnel_agent(drug_name, *, settings, mask_known=False, model=None, graph_reader=None, vector_store=None) -> FunnelAnswer
```
Steps: resolve drug (`resolve_drug`, error if absent) -> `run_funnel` in a thread -> packets for the short list -> `judge_candidates` -> `check_judgment` each -> `select` -> `to_association` x n -> `CitationReport`
(`edge_exists` for every cited edge id, in a thread) -> reasoning text from the audit -> `FunnelAnswer`. Audit: generated, short list, judged, failed, verdict counts, dropped citations, downgrades, cap status and whether relaxed, selected count and any reason it is below 10.

## `src/agents/funnel_cli.py`
Mirrors `cli.py` startup (settings, embeddings `load_query_only`, store, reader). Prints the audit, the final table via `tabulate` (rank, disease, status, verdict, confidence, signals string reused from `funnel_cli._signals`, PMIDs, flags),
the excluded candidates (up to 10, label + verdict + rationale), the citation report, and with `--ctd` the existing CTD printout. `--json PATH` dumps `FunnelAnswer` (prediction via `model_dump`).

## Verification (no evaluation track)
- Offline `scripts/check_judge_selection.py`, with hand-built candidates and canned `Judgment`s (the LLM is not called):
  - `known_status` for every case, including phase boundaries and mask mode; `confidence_for` constants;
  - `check_judgment`: unseen chunk and edge ids dropped, an altered quote dropped, a `supported` verdict with no valid citation downgraded;
  - PMIDs derived only from valid cited chunks and edges (a PMID in the rationale is ignored);
  - `select`: supported before weak; funnel order within a verdict; `unsupported`/`contraindicated` excluded and never used to pad; at most `final_n`; known cap respected when enough novel candidates exist, relaxed (and flagged) when not;
    no duplicate disease ids or aliases; a missing judgment becomes `weak` + `judge_failed` and sorts below judged `supported`;
  - `to_association`: contract fields valid under pydantic, `graph_edge_id` equals the cited edge id, chains built from literature, known and mechanism edges;
  - judge failure isolation with a canned runner that raises for one candidate.
- A judge test with a fake PydanticAI model (`pydantic_ai.models.test.TestModel` or `FunctionModel`) to exercise the real `Agent` wiring without network.
- Live, by the owner or me: `uv run python -m src.agents.funnel_cli "aspirin"` and with `--mask-known`. Read the final 10 against their rationales and quotes, confirm every cited chunk id is among the shown ones, and look at the excluded list and the cap audit.
  This is a manual read, not a measurement; the first live run is also the first time the prompt meets real evidence, so expect to revise it.
- The old `uv run python -m src.agents.cli "aspirin"` still runs unchanged.

## First live run (2026-11-10, aspirin, gpt-4.1, 30 judge calls open mode, 10 mask mode)
- Open mode: 30 judged, 0 failed; verdicts 28 supported / 2 weak (colorectal carcinoma: mixed prevention vs survival-in-diagnosed evidence; Alzheimer disease: low-strength literature). Zero citations dropped (14/14 chunk ids, 17/17 edge ids valid and verified in Neo4j);
  evidence support 10/10. Final 10: 2 approved_indication, 6 investigational, 2 literature_reported; cap not reached. All ten have confidence 0.85 (tier 1 supported), so ordering within them is the funnel's rules.
- Mask mode: 10 judged (6 fillers), verdicts 3 supported / 7 weak. The judge correctly rated every mechanism-only filler weak and said why ("mechanism-only links are insufficient"), but they still appear in the final 10 as weak, flagged answers:
  coronary artery disorder, rheumatoid arthritis, type 2 diabetes, Alexander disease, psoriatic arthritis, CLOVES syndrome. Final statuses: 4 literature_reported, 6 novel (all mechanism-only).
- Observations: (1) known-only candidates (no literature, no chunks) are rated supported because the recorded indication itself is treated as evidence; (2) the citation check never fired live, so its drop paths are verified offline only;
  (3) the judge's "choose weak unless one clearly dominates" rule demoted colorectal carcinoma (4 positive PMIDs vs one no-effect finding about survival in diagnosed patients) below weaker-evidence candidates because verdict outranks funnel order.

# Skills & Reference Notes — Drug-Disease GraphRAG

Reference doc for how this project is built and how work here should be organized.
Not a replacement for `plan.md` (the roadmap) — this file is about *how we work* and
*what already exists to reuse*, so future sessions don't have to re-derive it.

---

## 1. Repo relationship

- `DrugDiseasePrevImpl/` — the existing, working v2 implementation (separate git repo).
  Treat as the **reusable baseline**. Don't duplicate its logic; import/extend it or
  port pieces forward deliberately.
- `DrugDiseaseGraphRag/` (this repo) — where the extensions described in `plan.md`
  are designed and built (graph expansion, Neo4j persistence, bidirectional reasoning,
  caching, web search, evaluation, etc).

## 2. Baseline architecture (`DrugDiseasePrevImpl`)

Python 3.14, managed with `uv` (no pip/requirements.txt). Pydantic-first throughout.

```
src/
  config/       Settings (BaseSettings) + ModelSpec registry (6 LLMs: OpenAI, Anthropic, Groq)
  schemas/      EvidenceDocument (uniform per-source record), DrugDiseasePrediction
                (drug -> ScoredAssociation[] -> EvidenceChain[] -> MechanisticEdge[])
  data/         One async client per API: OpenTargets, DGIdb, PubChem, PharmGKB,
                ChEMBL, PubMed, Reactome, CTD (ground truth) + EvidenceAggregator
                (fans out concurrently via asyncio.TaskGroup, dedupes)
  vector/       HybridVectorStore on Qdrant: dense (MedCPT 768d) + sparse (SPLADE),
                RRF fusion. Backend cascade: remote -> on-disk -> in-memory.
  agents/       PydanticAI Agent[EvidenceDeps, DrugDiseasePrediction].
                Two tool sets: staged (MongoDB, reproducible) vs live (real APIs + Qdrant).
                System prompt enforces mechanistic chains: drug -> target -> pathway -> disease.
  experiment/   ExperimentRunner: two-phase (build shared Qdrant index for ALL drugs
                first, then run all 8 arms per drug: 4 pipeline models x 4 websearch
                baselines). Result caching, post-hoc difficulty classification
                (covariate, not a filter).
  evaluation/   accuracy (P@K/R@K/AUC), evidence_quality, false_negatives, sensitivity
  viz/          plots, markdown report, CSV/JSON export
  main.py       CLI entry point
```

Key data flow: `CTD ground truth -> normalize drug -> aggregate evidence (6-7 APIs)
-> chunk -> index into Qdrant -> agent extracts DrugDiseasePrediction -> evaluate
accuracy/evidence quality -> report`.

Current graph is a simplified `Drug -> Target -> Pathway` structure (no persistent
graph DB — reasoning happens via vector retrieval + LLM, not real graph traversal).

**Reuse points when extending:**
- `EvidenceDocument` / `DrugDiseasePrediction` schemas — keep these stable; every new
  data source or graph layer should still normalize down to `EvidenceDocument`.
- `EvidenceAggregator` fan-out pattern — model any new source client (BioGRID,
  DisGeNET) the same way: async client returning `list[EvidenceDocument]`, wired into
  the aggregator's `TaskGroup`.
- `EvidenceDeps` / PydanticAI tool registration pattern in `agents/` — new graph-query
  tools (e.g. Cypher lookups once Neo4j lands) should be added as agent tools the same
  way staged/live tools are today.
- `ExperimentRunner` two-phase + caching design — any new arm (e.g. graph-enhanced vs
  vector-only) slots in as another `ArmConfig`, evaluated with the existing
  `evaluation/` metrics for apples-to-apples comparison against the baseline.

## 3. Roadmap (see `plan.md` for full detail)

Not yet implemented; ordered roughly by dependency:

1. **Knowledge graph expansion** — BioGRID/DisGeNET, richer entities (genes, proteins,
   PPIs) beyond `Drug -> Target -> Pathway`.
2. **Graph DB persistence (Neo4j)** — real multi-hop Cypher traversal, centrality,
   community detection. Foundational for #5.
3. **Retrieval/caching optimization** — cache-first (graph/vector before API calls),
   MMR for diverse retrieval.
4. **External web search (Tavily)** — as an evidence source for pipeline arms
   themselves, not just baselines.
5. **Bidirectional reasoning** — Disease -> Drug (repurposing/discovery) in addition
   to current Drug -> Disease.
6. **Long-term** — EHR/patient-history integration, CTD-based ground-truth
   benchmarking, full retrieval/generation/graph-reasoning evaluation framework.

## 4. Working conventions for this project

### Spec-based development (SBD)
Every feature gets a full requirement chain before code, stored under its own folder:

```
sbd/feature-<name>/
  business-requirements.md
  functional-requirements.md
  hld.md              (high-level design)
  lld.md              (low-level design)
```

Code for the feature is written only after this chain exists and is reasonably
settled. Update the docs if the design changes mid-implementation — they should stay
truthful, not just be a historical artifact.

### Prompt / action logging
All prompts given and the brief actions taken in response are recorded under:

```
claude/
```

(one file/entry per session or feature — keep it lightweight: what was asked, what
was done, not a full transcript).

### General
- Prefer reusing baseline (`DrugDiseasePrevImpl`) code/schemas over reinventing them.
- Keep `DrugDiseasePrediction` and `EvidenceDocument` as the stable contract between
  old and new components unless a feature's LLD explicitly proposes changing them.

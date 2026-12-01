# Drug-Disease GraphRAG

A hybrid graph + vector retrieval system that predicts which diseases a drug is
likely to be relevant for, with citations that can be checked against the
stored evidence.

Give it a drug name and it:

1. **Normalizes** the name (PubChem / ChEMBL) to a canonical drug identity.
2. **Fans out** to biomedical APIs (ChEMBL, OpenTargets, DGIdb, PharmGKB,
   Reactome, DisGeNET, NCBI Gene, PubChem, PubMed) and collects evidence.
3. **Builds a hybrid store**:
   - Structured facts (`Drug -> Target -> Pathway`, `Target -> Disease`,
     `Drug -> Disease`) go to **Neo4j**.
   - Prose evidence (PubMed abstracts, PharmGKB clinical-annotation summaries)
     is chunked, embedded (MedCPT dense + SPLADE sparse) and indexed in
     **Qdrant**, tagged with the same canonical entity IDs the graph uses
     (`DRUG:...`, `TARGET:...`, `DISEASE:...`) so the two stores can be joined.
4. **Answers queries** with a staged retrieval agent that proposes
   `Drug -> Target -> Disease` paths from the graph, gathers literature
   evidence from Qdrant for each path, has an LLM synthesize a structured
   prediction, verifies every cited PMID and graph edge, and scores the result
   against the CTD ground truth.

Design documents: [hybrid-graphrag-architecture.md](hybrid-graphrag-architecture.md)
(storage design) and [agent-architecture.md](agent-architecture.md) (retrieval
agent and evaluation). [plan.md](plan.md) holds the roadmap and
[agent-runbook.md](agent-runbook.md) holds operational notes for the agent.

---

## Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.12+ | `.python-version` pins 3.12. |
| [uv](https://docs.astral.sh/uv/) | Recommended; `uv.lock` is the source of truth for versions. |
| Neo4j database | A free [Neo4j AuraDB](https://neo4j.com/cloud/aura/) instance works. Any Neo4j 5.x reachable over `bolt`/`neo4j+s` also works. |
| Qdrant Cloud cluster | The free tier works (1 node, 1 GiB RAM). The collection is created with on-disk, quantized vectors to fit that limit. A Qdrant Cloud endpoint is required: there is no local or in-memory fallback. |
| OpenAI API key | Only for the retrieval agent (`src.agents.cli`). Ingestion does not use an LLM. |
| DisGeNET API key | Needed for gene-disease associations. Without it that step is skipped and the rest of the pipeline still runs. |
| Disk and network | The first ingestion downloads the MedCPT and SPLADE model weights (a few hundred MB), and Reactome data is cached under `data/reactome/`. The first agent run downloads `CTD_chemicals_diseases.tsv.gz` (~160 MB) into `data/`. |

A GPU is not required. SPLADE encoding on CPU is slow on the first run.

---

## Installation

```bash
git clone https://github.com/SatCodes12/DrugDiseaseGraphRag.git
cd DrugDiseaseGraphRag
```

### With uv (recommended)

```bash
uv sync
```

This creates `.venv` and installs the exact versions in `uv.lock`. Prefix the
commands below with `uv run`, or activate the environment yourself.

### With pip

`requirements.txt` only lists the lightweight graph-construction dependencies.
The vector store and agent need the full set from `pyproject.toml`, so install
those:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux
pip install "httpx>=0.27" "pydantic>=2.7" "pydantic-settings>=2.15.0" \
  "tenacity>=8.2" "neo4j>=5.24" "python-dotenv>=1.0" "qdrant-client>=1.12" \
  "sentence-transformers>=3.3" "transformers>=4.46" "torch>=2.5" "numpy>=1.26" \
  "pydantic-ai[groq]>=2.54.0" "rapidfuzz>=3.14.6" "tabulate>=0.10.0"
```

Then run commands with plain `python -m ...` instead of `uv run python -m ...`.

---

## Configuration (`.env`)

Create a file named `.env` in the project root (it is gitignored). Settings
are read from it by `src/config/settings.py` (`pydantic-settings`), and the
CLIs also call `load_dotenv()`. Unknown variables are ignored.

### Required for ingestion

| Variable | Purpose | Example |
|---|---|---|
| `NEO4J_URI` | Neo4j connection URI | `neo4j+s://<instance-id>.databases.neo4j.io` |
| `NEO4J_USERNAME` | Neo4j user | `neo4j` |
| `NEO4J_PASSWORD` | Neo4j password | `<password>` |
| `NEO4J_DATABASE` | Database name (default `neo4j`; on AuraDB it is usually the instance ID) | `<database-name>` |
| `QDRANT_CLUSTER_ENDPOINT` | Qdrant Cloud cluster URL | `https://<cluster-id>.<region>.cloud.qdrant.io` |
| `QDRANT_API_KEY` | Qdrant Cloud API key | `<qdrant-api-key>` |
| `ENTREZ_EMAIL` | Contact email sent to NCBI E-utilities (PubMed, NCBI Gene), per NCBI usage guidelines | `you@example.com` |
| `DISGENET_API_KEY` | DisGeNET API key. Optional in practice: if missing, gene-disease edges are skipped. | `<key>` |

`src.graph.main` (print only) needs no Neo4j or Qdrant credentials. Neo4j is
needed by `push_to_neo4j` and `push_hybrid`; Qdrant by `push_to_qdrant`,
`push_hybrid` and the agent.

### Required for the retrieval agent

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` | Used by the agent's synthesis model (default `gpt-4.1`). |

### Optional overrides

All have defaults in `src/config/settings.py`.

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_GPT_4_1` | `gpt-4.1` | OpenAI model id used by the agent (also settable with `--model`). |
| `GROQ_API_KEY` | empty | Groq-hosted model access. |
| `MODEL_GPT_OSS` | `openai/gpt-oss-120b` | Groq model id. |
| `QDRANT_COLLECTION` | `evidence_hybrid` | Collection name. All drugs share one collection. |
| `DENSE_MODEL_QUERY` | `ncbi/MedCPT-Query-Encoder` | Dense query encoder. |
| `DENSE_MODEL_DOC` | `ncbi/MedCPT-Article-Encoder` | Dense document encoder. |
| `DENSE_VECTOR_SIZE` | `768` | Must match the dense encoder. |
| `SPARSE_MODEL` | `naver/splade-cocondenser-ensembledistil` | Sparse encoder. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `400` / `50` | Chunking, in words. |
| `RRF_K` | `60` | Reciprocal-rank-fusion constant. |
| `QDRANT_PREFETCH_LIMIT` | `25` | Candidates prefetched per index before fusion. |
| `AGENT_TOP_K_PATHS` | `8` | Candidate graph paths kept after ranking. |
| `AGENT_EVIDENCE_PER_PATH` | `4` | Qdrant hits fetched per candidate path. |
| `AGENT_OPEN_SEARCH_K` | `10` | Hits fetched by the open-search fallback. |
| `AGENT_SYNTH_RETRIES` | `1` | Synthesize-then-self-check correction retries. |
| `AGENT_TOP_N_RESULTS` | `10` | Rows in the results table (also `--top-n`). |
| `HTTP_TIMEOUT_SECONDS` | `20.0` | Timeout for biomedical API calls. |
| `REACTOME_DOWNLOAD_BASE` | `https://reactome.org/download/current` | Reactome download source. |
| `REACTOME_CACHE_DIR` | `data/reactome` | Local Reactome cache. |

### Example `.env`

```dotenv
# Graph store
NEO4J_URI=neo4j+s://<instance-id>.databases.neo4j.io
NEO4J_USERNAME=<username>
NEO4J_PASSWORD=<password>
NEO4J_DATABASE=<database-name>

# Vector store
QDRANT_CLUSTER_ENDPOINT=https://<cluster-id>.<region>.cloud.qdrant.io
QDRANT_API_KEY=<qdrant-api-key>

# Data sources
ENTREZ_EMAIL=you@example.com
DISGENET_API_KEY=<disgenet-key>

# Retrieval agent
OPENAI_API_KEY=<openai-key>
```

---

## Data ingestion

All commands run from the project root. Multi-word drug names are passed as a
single quoted argument.

### 1. Dry run (no databases touched)

Builds the graph for a drug and prints entities, edges and paths. Use it to
check that your API access works.

```bash
uv run python -m src.graph.main "aspirin"
```

### 2. Graph only (Neo4j)

```bash
uv run python -m src.graph.push_to_neo4j "aspirin"
```

Runs API calls -> normalization -> graph construction -> write to Neo4j.
It ensures per-type uniqueness constraints exist (`Drug`, `Target`, `Pathway`,
`Disease`) and `MERGE`s every entity and edge, so reruns are idempotent.

### 2b. Vector store only (Qdrant)

```bash
uv run python -m src.graph.push_to_qdrant "aspirin"
```

Runs API calls -> graph construction (in memory, only to tag chunks with entity
ids) -> chunk and embed every evidence record -> upsert into Qdrant. No Neo4j
connection needed.

### 3. Full hybrid pipeline (Neo4j + Qdrant)

```bash
uv run python -m src.graph.push_hybrid "aspirin"
```

This is the command to use before querying the agent. It:

1. Builds the graph as in step 2 and writes it to Neo4j.
2. Filters the fetched evidence to the vector-eligible subset: PubMed
   abstracts and PharmGKB annotations (`src/vector/router.py`). Structured
   facts from ChEMBL, DGIdb, Reactome, OpenTargets and DisGeNET are graph-only
   and never embedded.
3. Chunks the text (`src/vector/chunker.py`) and tags each chunk with the
   canonical entity IDs used in the graph.
4. Loads the MedCPT (dense) and SPLADE (sparse) encoders and upserts the chunks
   into the `evidence_hybrid` collection, creating it on first run.

Expected final output:

```
Wrote 208 entities and 226 edges to Neo4j database '<database-name>'.
248 total evidence docs fetched; 20 are vector-eligible (PubMed abstracts + PharmGKB annotations).
Indexed 23 chunks into Qdrant collection 'evidence_hybrid' (total points now: 23, points for DRUG:CHEMBL25: 23).
```

Notes:

- The first run downloads the encoder weights and can take a while.
- Reruns are safe. Neo4j writes are idempotent, and Qdrant points are upserted
  by a deterministic chunk ID, so reruns refresh existing points.
- All drugs share one collection. An abstract cited for two drugs is stored
  once and tagged with both drugs' IDs.
- Ingest each drug you want to query. The graph and vector indexes only hold
  drugs you have pushed.

---

## Querying (the retrieval agent)

After a drug has been ingested with `push_hybrid`:

```bash
uv run python -m src.agents.cli "aspirin"
uv run python -m src.agents.cli "aspirin" --top-n 10 --model gpt-4.1
```

| Option | Meaning |
|---|---|
| `drug` | Drug name (positional; multi-word names allowed). |
| `--top-n N` | Rows in the results table (default `AGENT_TOP_N_RESULTS`). |
| `--model ID` | OpenAI model id (default `MODEL_GPT_4_1`). |

Pipeline stages: Overview -> ProposePaths -> GatherEvidence -> OpenSearch ->
Synthesize -> SelfCheck (see [agent-architecture.md](agent-architecture.md) §2).

Output:

- A stage log for the run.
- A confidence-sorted table of the top-N predicted disease associations, with
  evidence chain counts, graph-grounded edges, whether the disease is a known
  indication, and supporting PMIDs.
- A SelfCheck summary: verified vs invalid graph edges and PMIDs,
  groundedness, citation validity, and correction retries used.
- A CTD evaluation: Precision@1/@10, Recall@1/@10, ROC-AUC and match counts
  (by MeSH ID and by fuzzy name) against therapeutic associations in the
  Comparative Toxicogenomics Database. The first run downloads
  `CTD_chemicals_diseases.tsv.gz` into `data/`.

If the drug was never pushed to Neo4j the agent still runs. The graph step
comes back empty and it falls back to an open Qdrant literature search.

---

## Data model

- **Nodes**: one label per type (`Drug`, `Target`, `Pathway`, `Disease`), with
  no shared generic label, so tools like Neo4j Bloom categorize them correctly.
- **Edges**: carry provenance (`source_api`, `pmid`, `score`) and a
  `normalized_score` (0-1, rescaled per source) where the source provides a
  confidence score, used for path ranking.
- **Qdrant points**: dense (768-d) and sparse vectors fused with reciprocal
  rank fusion at query time, with payloads carrying the canonical entity IDs.

## Project layout

```
src/
  config/      Settings loaded from .env
  data/        One async client per source API, plus the drug-name normalizer
  schemas/     Evidence, graph and prediction models
  graph/       Graph builder, Neo4j writer, and the ingestion entry points
               (main, push_to_neo4j, push_to_qdrant, push_hybrid)
  vector/      Router, chunker, entity tagger, embeddings, Qdrant store
  retrieval/   Graph (Cypher), vector and PMID tools used by the agent
  agents/      Staged retrieval pipeline and CLI
  evaluation/  CTD ground-truth client and accuracy metrics
scripts/       Utility scripts
data/          Local caches (Reactome, CTD)
sbd/           Spec-based development docs per feature
```

## Troubleshooting

- `Qdrant Cloud is not configured -- set QDRANT_CLUSTER_ENDPOINT and QDRANT_API_KEY in .env`:
  both variables are required for `push_hybrid` and the agent.
- No gene-disease edges: `DISGENET_API_KEY` is missing or invalid.
- Neo4j authentication or routing errors: check `NEO4J_URI` scheme
  (`neo4j+s://` for Aura) and that `NEO4J_DATABASE` matches your instance.
- Agent returns an empty graph step: the drug was not ingested with
  `push_to_neo4j` or `push_hybrid`.
- CTD metrics report no ground truth: CTD has no therapeutic associations
  under that drug name, so accuracy numbers are not meaningful.
- Keep `.env` out of version control. It holds credentials.

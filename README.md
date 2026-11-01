# Drug-Disease GraphRAG

Knowledge graph construction over biomedical APIs (ChEMBL, OpenTargets, DGIdb,
PharmGKB, Reactome, DisGeNET, NCBI Gene, PubChem, PubMed): give it a drug
name, it normalizes the name, fans out to those APIs, and builds a **hybrid
store**:

- Structured facts (`Drug -> Target -> Pathway` / `Target -> Disease` /
  `Drug -> Disease`) go to **Neo4j**.
- Prose evidence (PubMed abstracts, PharmGKB clinical-annotation summaries)
  is chunked, embedded (MedCPT dense + SPLADE sparse), and indexed in
  **Qdrant**, tagged with the same canonical entity IDs the graph uses.

See `hybrid-graphrag-architecture.md` for the full design.

## Setup

1. Copy `.env.example` (if present) or create `.env` in the project root with
   at least:

   ```
   ENTREZ_EMAIL=you@example.com
   DISGENET_API_KEY=...

   NEO4J_URI=neo4j+s://<instance-id>.databases.neo4j.io
   NEO4J_USERNAME=<username>
   NEO4J_PASSWORD=<password>
   NEO4J_DATABASE=<database-name>

   QDRANT_CLUSTER_ENDPOINT=https://<cluster-id>.<region>.cloud.qdrant.io
   QDRANT_API_KEY=<qdrant-cloud-api-key>
   ```

   `QDRANT_CLUSTER_ENDPOINT`/`QDRANT_API_KEY` are for a Qdrant Cloud cluster
   (the free tier works — the collection is created with on-disk,
   quantized vectors specifically to fit its 1GiB RAM limit; see
   `src/vector/store.py`).

2. Install dependencies.

   **With [uv](https://docs.astral.sh/uv/) (recommended, matches `uv.lock`):**

   ```bash
   uv sync
   ```

   **With plain pip:**

   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   # source .venv/bin/activate   # macOS/Linux
   pip install -r requirements.txt
   ```

## Running the pipeline

Build the graph for a drug and print it, without touching Neo4j:

```bash
uv run python -m src.graph.main "aspirin"
# or, with a plain venv:
python -m src.graph.main "aspirin"
```

Build the graph **and** push it to Neo4j (the full pipeline: API calls ->
normalization -> graph construction -> write to Neo4j):

```bash
uv run python -m src.graph.push_to_neo4j "aspirin"
# or, with a plain venv:
python -m src.graph.push_to_neo4j "aspirin"
```

This prints the same entity/edge/path summary as `src.graph.main`, then
connects to the Neo4j database configured in `.env`, ensures the per-type
uniqueness constraints exist (`Drug`, `Target`, `Pathway`, `Disease`), and
`MERGE`s every entity and edge in. Reruns for the same drug are idempotent —
they update existing nodes/edges rather than duplicating them.

Multi-word drug names: just pass them as one argument.

```bash
uv run python -m src.graph.push_to_neo4j "Ethosuximide"
```

### Populating both Neo4j and Qdrant (the hybrid pipeline)

`src.graph.push_hybrid` runs the full pipeline in one pass: it fans out to
the biomedical APIs once (including PubMed), writes structured facts to
Neo4j, and chunks/embeds/indexes prose evidence into Qdrant.

```bash
uv run python -m src.graph.push_hybrid "aspirin"
# or, with a plain venv:
python -m src.graph.push_hybrid "aspirin"
```

This:

1. Builds the graph exactly like `push_to_neo4j` and writes it to Neo4j.
2. Filters the fetched evidence down to the vector-eligible subset (PubMed
   abstracts + PharmGKB annotations — see `src/vector/router.py`; structured
   facts from ChEMBL/DGIdb/Reactome/OpenTargets/DisGeNET are graph-only and
   never embedded).
3. Chunks that text (`src/vector/chunker.py`), tagging each chunk with the
   same canonical entity IDs used in the graph (`DRUG:...`, `TARGET:...`,
   `DISEASE:...`) so both stores can be joined on ID later.
4. Loads the MedCPT (dense) + SPLADE (sparse) encoders and upserts the
   chunks into the `evidence_hybrid` Qdrant collection (created
   automatically on first run).

The first run downloads the encoder model weights (a few hundred MB) and
can take a while, especially SPLADE encoding on CPU. Reruns for the same
drug are safe — Neo4j writes stay idempotent, and Qdrant points are
upserted by a deterministic chunk id, so re-running just refreshes existing
points rather than duplicating them.

At the end it prints how many entities/edges landed in Neo4j and how many
chunks/points landed in Qdrant (both total and for that drug), e.g.:

```
Wrote 208 entities and 226 edges to Neo4j database 'ed99eeaf'.
248 total evidence docs fetched; 20 are vector-eligible (PubMed abstracts + PharmGKB annotations).
Indexed 23 chunks into Qdrant collection 'evidence_hybrid' (total points now: 23, points for DRUG:CHEMBL25: 23).
```

## Querying a drug (the retrieval agent)

Once a drug has been pushed via `push_hybrid` (above), ask the agent what
diseases it's predicted to be relevant for:

```bash
uv run python -m src.agents.cli "aspirin"
# optional: uv run python -m src.agents.cli "aspirin" --top-n 10 --model gpt-4.1
```

This runs the staged retrieval pipeline from `agent-architecture.md` §2
(Overview -> ProposePaths -> GatherEvidence -> OpenSearch -> Synthesize ->
SelfCheck): it proposes `Drug -> Target -> Disease` paths from Neo4j, pulls
Qdrant literature evidence for each one, has GPT-4.1 (`OPENAI_API_KEY`
required in `.env`) synthesize a `DrugDiseasePrediction`, and verifies every
cited PMID and `graph_edge_id` before printing. Output is a confidence-sorted
table of the top-N predicted associations plus a CTD ground-truth evaluation
(Precision/Recall@1/@10, ROC-AUC, groundedness, citation validity) — see
`agent-architecture.md` §7. The first CTD run downloads
`CTD_chemicals_diseases.tsv.gz` (~tens of MB) into `data/`.

If the drug was never pushed to Neo4j, the agent still runs — the graph step
just comes back empty and it falls back to an open Qdrant literature search.

## Notes

- Each node gets exactly one label matching its type (`Drug`, `Target`,
  `Pathway`, `Disease`) — no shared generic label — so graph browsers like
  Neo4j Bloom categorize nodes correctly out of the box.
- Edges carry provenance (`source_api`, `pmid`, `score`) and a
  `normalized_score` (0-1, rescaled per source) where the source API
  provides a confidence/association score, for later path ranking.
- `DISGENET_API_KEY` is required to fetch gene-disease associations; without
  it that step is skipped and the rest of the pipeline still runs.
- All drugs share **one** Qdrant collection (`evidence_hybrid`), not one per
  drug — an abstract cited for two drugs is stored once, tagged with both
  drugs' IDs in its payload.

# Drug-Disease GraphRAG

Knowledge graph construction over biomedical APIs (ChEMBL, OpenTargets, DGIdb,
PharmGKB, Reactome, DisGeNET, NCBI Gene, PubChem): give it a drug name, it
normalizes the name, fans out to those APIs, folds the results into a
deduplicated `Drug -> Target -> Pathway` / `Target -> Disease` graph, and
writes it to Neo4j.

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
   ```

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

## Notes

- Each node gets exactly one label matching its type (`Drug`, `Target`,
  `Pathway`, `Disease`) — no shared generic label — so graph browsers like
  Neo4j Bloom categorize nodes correctly out of the box.
- Edges carry provenance (`source_api`, `pmid`, `score`) and a
  `normalized_score` (0-1, rescaled per source) where the source API
  provides a confidence/association score, for later path ranking.
- `DISGENET_API_KEY` is required to fetch gene-disease associations; without
  it that step is skipped and the rest of the pipeline still runs.

"""End-to-end pipeline: drug name in -> graph built from biomedical APIs -> pushed to Neo4j.

Usage
-----
    uv run python -m src.graph.push_to_neo4j "aspirin"

or, with plain pip/venv (see requirements.txt):

    python -m src.graph.push_to_neo4j "aspirin"

Reads Neo4j connection details (NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD,
NEO4J_DATABASE) from .env via src.config.settings.Settings. Builds the
in-memory graph the same way src.graph.main does, prints a summary, then
MERGEs every entity/edge into Neo4j (safe to re-run for the same drug).
"""

from __future__ import annotations

import asyncio
import logging
import sys

from src.config.settings import Settings
from src.graph.builder import GraphBuilder
from src.graph.neo4j_writer import Neo4jWriter
from src.graph.print_graph import print_graph

logger = logging.getLogger(__name__)


async def _run(drug_name: str) -> None:
    settings = Settings()

    builder = GraphBuilder(settings)
    graph, norm, _all_docs = await builder.build(drug_name, fetch_literature=False)

    print(f"Drug query: '{drug_name}'")
    print(
        f"Resolved -> preferred_name={norm.preferred_name}, chembl_id={norm.chembl_id}, "
        f"pubchem_cid={norm.pubchem_cid}"
    )

    drug_id = GraphBuilder._drug_id(norm)
    print_graph(graph, drug_id)

    if not graph.entities:
        print("\nNo entities were built; skipping Neo4j write.")
        return

    print("\nConnecting to Neo4j...")
    with Neo4jWriter(settings) as writer:
        writer.verify_connectivity()
        writer.ensure_constraints()
        writer.write_graph(graph)
    print(
        f"Wrote {len(graph.entities)} entities and {len(graph.edges)} edges to "
        f"Neo4j database '{settings.neo4j_database}'."
    )


def main() -> None:
    # Windows consoles default to a legacy codepage (cp1252) that can't encode
    # every character biomedical names contain -- force UTF-8 on stdout.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("neo4j").setLevel(logging.WARNING)

    if len(sys.argv) < 2:
        print("Usage: python -m src.graph.push_to_neo4j <drug name>")
        sys.exit(1)

    drug_name = " ".join(sys.argv[1:])
    asyncio.run(_run(drug_name))


if __name__ == "__main__":
    main()

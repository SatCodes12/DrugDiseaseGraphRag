"""CLI entry point: drug name in -> constructed graph printed out.

Usage
-----
    uv run python -m src.graph.main "aspirin"

No Neo4j write-back yet (see plan.md 2.2) -- this only builds the in-memory
graph and prints it, as the first step of validating path construction
before persistence is added.
"""

from __future__ import annotations

import asyncio
import logging
import sys

from src.graph.builder import GraphBuilder
from src.graph.print_graph import print_graph


async def _run(drug_name: str) -> None:
    builder = GraphBuilder()
    graph, norm, _all_docs = await builder.build(drug_name, fetch_literature=False)

    print(f"Drug query: '{drug_name}'")
    print(f"Resolved -> preferred_name={norm.preferred_name}, chembl_id={norm.chembl_id}, "
          f"pubchem_cid={norm.pubchem_cid}")

    drug_id = GraphBuilder._drug_id(norm)
    print_graph(graph, drug_id)


def main() -> None:
    # Windows consoles default to a legacy codepage (cp1252) that can't encode
    # every character biomedical names contain (e.g. Greek letters in lipid
    # mediator names). Force UTF-8 on stdout so print() doesn't crash.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if len(sys.argv) < 2:
        print("Usage: uv run python -m src.graph.main <drug name>")
        sys.exit(1)

    drug_name = " ".join(sys.argv[1:])
    asyncio.run(_run(drug_name))


if __name__ == "__main__":
    main()

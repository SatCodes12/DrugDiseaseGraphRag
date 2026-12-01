"""Link similar diseases (sbd/feature-concept-clustering).

Usage
-----
    # Read-only review: build the drug's graph in memory from the public APIs, plan the links, print the audit.
    # Touches no database.
    uv run python -m src.graph.link_concepts --drug aspirin --dry-run

    # Plan from the Disease nodes already in Neo4j (reads only; writes nothing):
    uv run python -m src.graph.link_concepts --plan-only

    # Write links for diseases that have no embedding yet / for every disease:
    uv run python -m src.graph.link_concepts
    uv run python -m src.graph.link_concepts --all
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from src.config.settings import Settings
from src.graph.concepts import ConceptLinker, dry_run_for_graph, render_audit


async def _dry_run(drug: str) -> None:
    from src.graph.builder import GraphBuilder

    settings = Settings()
    graph, norm, _docs = await GraphBuilder(settings).build(drug)
    print(f"Built in-memory graph for '{drug}' ({norm.preferred_name}): "
          f"{sum(1 for e in graph.entities.values() if e.type.value == 'Disease')} diseases. No database is touched.")
    print(render_audit(dry_run_for_graph(settings, graph)))


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "neo4j", "qdrant_client"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--drug", help="drug name to build an in-memory graph for (with --dry-run)")
    p.add_argument("--dry-run", action="store_true", help="plan from an in-memory graph; no database access")
    p.add_argument("--plan-only", action="store_true", help="read Disease nodes from Neo4j and plan; write nothing")
    p.add_argument("--all", action="store_true", help="relink every disease (default: only those without an embedding)")
    args = p.parse_args()

    if args.dry_run:
        if not args.drug:
            p.error("--dry-run needs --drug")
        asyncio.run(_dry_run(args.drug))
        return

    settings = Settings()
    linker = ConceptLinker(settings)
    try:
        if args.plan_only:
            plan = linker.run(None, write=False)
        else:
            nodes = linker.read_nodes()
            touched = None if args.all else [n.id for n in nodes if n.embedding is None]
            plan = linker.run(touched, write=True)
    finally:
        linker.close()
    print(render_audit(plan))


if __name__ == "__main__":
    main()

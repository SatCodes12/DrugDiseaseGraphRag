"""Remove everything literature extraction wrote to Neo4j, so a fixed extractor can be re-ingested cleanly.

    uv run python -m scripts.cleanup_literature_extraction            # dry run: counts only, deletes nothing
    uv run python -m scripts.cleanup_literature_extraction --apply    # delete

Re-ingestion MERGEs and never deletes, so edges from an earlier extractor version or prompt persist unless removed here.
Deleted (all drugs, since extraction edges are not scoped to one drug):
  * relationships with source_api = 'llm_extract'
  * ``Unresolved`` and ``ChunkRef`` quarantine nodes
  * ``Disease`` nodes left with no curated relationship once those edges (and concept links) are gone, i.e. diseases that
    existed only because extraction added them. Concept links (SUBCLASS_OF / SIMILAR_TO, source_api 'concept_link') are
    recomputed by the next ingestion with LINK_CONCEPTS on.
Curated nodes and edges (ChEMBL, OpenTargets, DGIdb, PharmGKB, Reactome, DisGeNET) are never touched.
"""

from __future__ import annotations

import argparse
import sys


from src.config.settings import Settings
from src.graph.neo4j_connect import make_driver

COUNT_EDGES = "MATCH ()-[r {source_api: 'llm_extract'}]->() RETURN type(r) AS t, count(*) AS n ORDER BY n DESC"
COUNT_QUARANTINE = "MATCH (n) WHERE n:Unresolved OR n:ChunkRef RETURN labels(n)[0] AS l, count(*) AS n"
# Diseases whose every relationship is an extraction edge or a concept link (or that have none at all).
ORPHANS = """
MATCH (d:Disease)
WHERE NOT EXISTS {
  MATCH (d)-[r]-()
  WHERE NOT (r.source_api IN ['llm_extract', 'concept_link'])
}
RETURN d.id AS id, d.label AS label
"""
DELETE_EDGES = "MATCH ()-[r {source_api: 'llm_extract'}]->() DELETE r"
DELETE_QUARANTINE = "MATCH (n) WHERE n:Unresolved OR n:ChunkRef DETACH DELETE n"
DELETE_ORPHANS = "MATCH (d:Disease) WHERE d.id IN $ids DETACH DELETE d"


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--apply", action="store_true", help="actually delete (default: count only)")
    args = p.parse_args()

    s = Settings()
    driver = make_driver(s.neo4j_uri, s.neo4j_username, s.neo4j_password)
    try:
        with driver.session(database=s.neo4j_database) as sess:
            edges = sess.run(COUNT_EDGES).data()
            quarantine = sess.run(COUNT_QUARANTINE).data()
            # Orphans are evaluated as if the extraction edges were already gone (the predicate ignores them).
            orphans = sess.run(ORPHANS).data()
            print("llm_extract relationships:", {r["t"]: r["n"] for r in edges} or "none")
            print("quarantine nodes:", {r["l"]: r["n"] for r in quarantine} or "none")
            print(f"diseases left with no curated relationship: {len(orphans)}", [r["label"] for r in orphans][:20])
            if not args.apply:
                print("\nDry run: nothing deleted. Re-run with --apply to delete the above.")
                return
            sess.run(DELETE_EDGES)
            sess.run(DELETE_QUARANTINE)
            if orphans:
                sess.run(DELETE_ORPHANS, ids=[r["id"] for r in orphans])
            print("\nDeleted. After:")
            print("  llm_extract relationships:", sess.run(COUNT_EDGES).data() or "none")
            print("  quarantine nodes:", sess.run(COUNT_QUARANTINE).data() or "none")
            print("  diseases left:", sess.run("MATCH (d:Disease) RETURN count(d) AS n").single()["n"])
    finally:
        driver.close()


if __name__ == "__main__":
    main()

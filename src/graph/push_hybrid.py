"""End-to-end hybrid pipeline: drug name in -> Neo4j graph + Qdrant vectors out.

Usage
-----
    uv run python -m src.graph.push_hybrid "aspirin"

One ingestion pass (architecture §2, §3): ``GraphBuilder.build()`` fans out
to the biomedical APIs once, producing both the structured graph (ChEMBL,
DGIdb, Reactome, OpenTargets, PharmGKB, DisGeNET) and the PubMed literature
pull. Structured facts are written to Neo4j; every evidence record -- the
associations from all sources as well as PubMed abstracts -- is
chunked, embedded (MedCPT dense + SPLADE sparse) and upserted into the
Qdrant Cloud collection. Both stores share the same canonical entity IDs
(``DRUG:...``, ``TARGET:...``, ``DISEASE:...``), which is what makes this a
hybrid store rather than two indexes built independently.
"""

from __future__ import annotations

import asyncio
import logging
import sys

from src.config.settings import Settings
from src.graph.builder import GraphBuilder
from src.graph.concepts import ConceptLinker, render_audit
from src.graph.literature_relations import build_literature_relations
from src.graph.neo4j_writer import Neo4jWriter
from src.schemas.graph import EntityType
from src.graph.print_graph import print_graph
from src.graph.push_to_qdrant import index_chunks_to_qdrant, prepare_chunks
from src.graph.text_extractor import LiteratureExtractor, merge_into_graph
from src.vector.chunker import apply_extracted_tags

logger = logging.getLogger(__name__)


async def _run(drug_name: str) -> None:
    settings = Settings()

    builder = GraphBuilder(settings)
    graph, norm, all_docs = await builder.build(drug_name)

    print(f"Drug query: '{drug_name}'")
    print(
        f"Resolved -> preferred_name={norm.preferred_name}, chembl_id={norm.chembl_id}, "
        f"pubchem_cid={norm.pubchem_cid}"
    )
    drug_id = GraphBuilder._drug_id(norm)
    print_graph(graph, drug_id)

    # -- Literature relation layer (sbd/feature-literature-relation-layer): PubTator3 treat/cause counts ----
    # Before chunking, so the evidence PMIDs on these edges are fetched, tagged and indexed by prepare_chunks.
    if settings.pubtator_enabled:
        try:
            litrel = await build_literature_relations(settings, graph, norm, drug_id)
            print("\n" + litrel.render())
        except Exception:
            logger.exception("Literature relation layer failed; continuing without PubTator relations")

    # -- Chunks first: literature extraction reads them, and its edges must reach both stores --
    chunks = await prepare_chunks(settings, graph, norm, all_docs, drug_name)

    # -- Literature graph extraction (sbd/feature-literature-graph-extraction), optional ------
    extraction = None
    if settings.extract_literature_graph and chunks:
        try:
            extraction = await LiteratureExtractor(settings).run(chunks, graph, norm)
            merge_into_graph(graph, extraction)
            print("\n" + extraction.audit.render())
        except Exception:
            logger.exception("Literature graph extraction failed; continuing without literature edges")
            extraction = None

    # -- Neo4j: structured facts (+ extracted edges) ----------------------
    if not graph.entities:
        print("\nNo entities were built; skipping Neo4j write.")
    else:
        print("\nConnecting to Neo4j...")
        with Neo4jWriter(settings) as writer:
            writer.verify_connectivity()
            writer.ensure_constraints()
            writer.write_graph(graph)
            if extraction is not None:
                writer.write_unresolved(extraction.unresolved)
        print(
            f"Wrote {len(graph.entities)} entities and {len(graph.edges)} edges to "
            f"Neo4j database '{settings.neo4j_database}'."
        )

        # -- Concept links between diseases (sbd/feature-concept-clustering), optional ----
        if settings.link_concepts:
            try:
                linker = ConceptLinker(settings)
                try:
                    disease_ids = [e.id for e in graph.entities_by_type(EntityType.DISEASE)]
                    print("\n" + render_audit(linker.run(disease_ids, write=True)))
                finally:
                    linker.close()
            except Exception:
                logger.exception("Concept linking failed; continuing without disease links")

    # -- Qdrant: all evidence (associations + literature) ---------------
    if extraction is not None:
        n_tagged = apply_extracted_tags(chunks, extraction.chunk_edge_ids, extraction.edges)
        print(f"Tagged {n_tagged} chunks with extracted edge ids.")
    if not (settings.qdrant_cluster_endpoint and settings.qdrant_api_key):
        print("\nQdrant is not configured (QDRANT_CLUSTER_ENDPOINT / QDRANT_API_KEY): skipping the vector index. "
              "The graph, extracted edges and concept links above were still written.")
    else:
        index_chunks_to_qdrant(settings, drug_id, chunks)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("neo4j").setLevel(logging.WARNING)
    logging.getLogger("qdrant_client").setLevel(logging.WARNING)

    if len(sys.argv) < 2:
        print("Usage: uv run python -m src.graph.push_hybrid <drug name>")
        sys.exit(1)

    drug_name = " ".join(sys.argv[1:])
    asyncio.run(_run(drug_name))


if __name__ == "__main__":
    main()

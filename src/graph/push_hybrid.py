"""End-to-end hybrid pipeline: drug name in -> Neo4j graph + Qdrant vectors out.

Usage
-----
    uv run python -m src.graph.push_hybrid "aspirin"

One ingestion pass (architecture §2, §3): ``GraphBuilder.build()`` fans out
to the biomedical APIs once, producing both the structured graph (ChEMBL,
DGIdb, Reactome, OpenTargets, PharmGKB, DisGeNET) and the PubMed literature
pull. Structured facts are written to Neo4j; prose (PubMed abstracts,
PharmGKB clinical-annotation summaries -- see ``src.vector.router``) is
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
from src.data.pubmed import PubMedClient
from src.graph.builder import GraphBuilder
from src.graph.neo4j_writer import Neo4jWriter
from src.graph.print_graph import print_graph
from src.vector.chunker import chunk_evidence
from src.schemas.evidence import assign_doc_id
from src.vector.embeddings import EmbeddingManager
from src.vector.entity_tagger import EntityTagger
from src.vector.router import vector_eligible_docs
from src.vector.store import HybridVectorStore

logger = logging.getLogger(__name__)


def _print_tag_coverage(chunks: list) -> None:
    n = len(chunks)
    with_target = sum(1 for c in chunks if c.payload["target_ids"])
    with_disease = sum(1 for c in chunks if c.payload["disease_ids"])
    with_edge = sum(1 for c in chunks if c.payload["edge_ids"])
    methods: dict[str, int] = {}
    for c in chunks:
        for m in set(c.payload["tag_methods"].values()):
            methods[m] = methods.get(m, 0) + 1
    print(
        f"Entity tags over {n} chunks: target={with_target}, disease={with_disease}, "
        f"edge-cited={with_edge}; chunks touched by method: {methods or 'none'}"
    )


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

    # -- Neo4j: structured facts -----------------------------------------
    if not graph.entities:
        print("\nNo entities were built; skipping Neo4j write.")
    else:
        print("\nConnecting to Neo4j...")
        with Neo4jWriter(settings) as writer:
            writer.verify_connectivity()
            writer.ensure_constraints()
            writer.write_graph(graph)
        print(
            f"Wrote {len(graph.entities)} entities and {len(graph.edges)} edges to "
            f"Neo4j database '{settings.neo4j_database}'."
        )

    # -- Qdrant: prose evidence -------------------------------------------
    eligible = vector_eligible_docs(all_docs)
    print(f"\n{len(all_docs)} total evidence docs fetched; {len(eligible)} are vector-eligible "
          f"(PubMed abstracts + PharmGKB annotations).")

    # -- Tag prose with the graph entities it concerns (src.vector.entity_tagger) --
    tagger = EntityTagger(graph)

    # PMIDs cited by graph edges but not already in the literature pull: fetch them
    # so edge-derived tags reach their abstracts too.
    have_pmids = {d.citation.pmid for d in eligible if d.citation.pmid}
    missing = sorted(tagger.cited_pmids() - have_pmids)
    if missing:
        extra = await PubMedClient(settings).fetch_by_pmids(
            missing, norm.preferred_name or drug_name, norm.chembl_id
        )
        for doc in extra:
            assign_doc_id(doc)
        eligible.extend(extra)
        print(f"Fetched {len(extra)} abstracts for {len(missing)} PMIDs cited by graph edges.")

    if not eligible:
        print("No vector-eligible documents; skipping Qdrant write.")
        return

    chunks = chunk_evidence(
        eligible,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        tagger=tagger,
    )
    _print_tag_coverage(chunks)
    print(f"Chunked into {len(chunks)} pieces. Loading MedCPT + SPLADE encoders "
          f"(first run downloads model weights, this can take a while)...")

    embeddings = EmbeddingManager.from_settings(settings)
    embeddings.load()

    store = HybridVectorStore.from_settings(settings, embeddings)
    n_indexed = store.index_chunks(chunks)
    info = store.collection_info()
    n_for_drug = store.count(drug_id=drug_id)
    print(
        f"Indexed {n_indexed} chunks into Qdrant collection '{info['name']}' "
        f"(total points now: {info['points_count']}, points for {drug_id}: {n_for_drug})."
    )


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

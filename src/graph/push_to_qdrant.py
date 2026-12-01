"""Drug name in -> evidence embedded and pushed to Qdrant only (no Neo4j).

Usage
-----
    uv run python -m src.graph.push_to_qdrant "aspirin"

Counterpart of ``src.graph.push_to_neo4j`` for the vector side. Builds the
in-memory graph (used only to tag chunks with canonical entity ids, so no
Neo4j connection is needed), then chunks every evidence record, embeds it
(MedCPT dense + SPLADE sparse) and upserts it into the Qdrant Cloud
collection. Needs QDRANT_CLUSTER_ENDPOINT and QDRANT_API_KEY in .env. Safe
to re-run for the same drug. ``src.graph.push_hybrid`` runs this same step
after writing Neo4j.
"""

from __future__ import annotations

import asyncio
import logging
import sys

from src.config.settings import Settings
from src.data.normalizer import NormalizedDrug
from src.data.pubmed import PubMedClient
from src.graph.builder import GraphBuilder, KnowledgeGraph
from src.graph.print_graph import print_graph
from src.schemas.evidence import EvidenceDocument, assign_doc_id
from src.vector.chunker import EvidenceChunk, chunk_evidence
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


async def prepare_chunks(
    settings: Settings,
    graph: KnowledgeGraph,
    norm: NormalizedDrug,
    all_docs: list[EvidenceDocument],
    drug_name: str,
) -> list[EvidenceChunk]:
    """Select vector-eligible docs, back-fill cited PMIDs, tag and chunk them (no embedding yet).

    Split out of ``push_to_qdrant`` so literature graph extraction can read the chunks (and add its
    own tags) before they are indexed.
    """
    eligible = vector_eligible_docs(all_docs)
    print(f"\n{len(all_docs)} total evidence docs fetched; {len(eligible)} are vector-eligible "
          f"(all sources: associations + literature).")

    # -- Tag evidence with the graph entities it concerns (src.vector.entity_tagger) --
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
        return []

    chunks = chunk_evidence(
        eligible,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        tagger=tagger,
    )
    _print_tag_coverage(chunks)
    return chunks


def index_chunks_to_qdrant(settings: Settings, drug_id: str, chunks: list[EvidenceChunk]) -> None:
    """Embed (MedCPT dense + SPLADE sparse) and upsert already-prepared chunks into Qdrant."""
    if not chunks:
        return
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


async def push_to_qdrant(
    settings: Settings,
    graph: KnowledgeGraph,
    norm: NormalizedDrug,
    all_docs: list[EvidenceDocument],
    drug_name: str,
) -> None:
    """Tag, chunk, embed and upsert all evidence documents into Qdrant."""
    chunks = await prepare_chunks(settings, graph, norm, all_docs, drug_name)
    index_chunks_to_qdrant(settings, GraphBuilder._drug_id(norm), chunks)


async def _run(drug_name: str) -> None:
    settings = Settings()

    builder = GraphBuilder(settings)
    graph, norm, all_docs = await builder.build(drug_name)

    print(f"Drug query: '{drug_name}'")
    print(
        f"Resolved -> preferred_name={norm.preferred_name}, chembl_id={norm.chembl_id}, "
        f"pubchem_cid={norm.pubchem_cid}"
    )
    print_graph(graph, GraphBuilder._drug_id(norm))

    await push_to_qdrant(settings, graph, norm, all_docs, drug_name)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("qdrant_client").setLevel(logging.WARNING)

    if len(sys.argv) < 2:
        print("Usage: python -m src.graph.push_to_qdrant <drug name>")
        sys.exit(1)

    drug_name = " ".join(sys.argv[1:])
    asyncio.run(_run(drug_name))


if __name__ == "__main__":
    main()

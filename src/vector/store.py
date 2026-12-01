"""Qdrant Cloud hybrid vector store -- dense MedCPT + sparse SPLADE + RRF fusion.

Adapted from ``DrugDiseasePrevImpl/src/vector/store.py`` for a Qdrant Cloud
**free-tier** cluster (1 node, 1GiB RAM, 4GiB disk, 0.5 vCPU -- see
hybrid-graphrag-architecture.md §5, §9). The free tier has no local-disk or
in-memory fallback cascade (this repo only ever talks to the cloud
cluster), and every knob below trades query latency for staying inside 1GiB
of RAM as the collection grows across many drugs:

* Both the dense and sparse vector indexes are stored **on disk**
  (``on_disk=True``) rather than kept resident in RAM.
* Dense vectors are additionally **int8 scalar-quantized**, with the
  quantized copy also kept on disk (``always_ram=False``) -- Qdrant uses
  the small quantized vectors for the initial HNSW search and only reads
  full-precision vectors off disk for oversampled rescoring, so RAM usage
  stays roughly constant regardless of collection size.
* Payload indexes are created only for the few keyword fields the agent
  tools actually filter on (``doc_id``, ``source``, ``drug_ids``,
  ``target_ids``, ``disease_ids``) -- an index is memory a free cluster
  doesn't have to spend on fields nothing queries.

Collection layout
------------------
* Named vector  ``"dense"``   -- ``VectorParams(size=768, distance=Cosine, on_disk=True)``
* Sparse vector ``"splade"``  -- ``SparseVectorParams(on_disk=True, modifier=Modifier.IDF)``
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from qdrant_client import QdrantClient, models

from src.vector.chunker import EvidenceChunk
from src.vector.embeddings import EmbeddingManager

if TYPE_CHECKING:
    from src.config.settings import Settings

logger = logging.getLogger(__name__)

# Payload fields the retrieval tools (architecture §7.1) actually filter on.
# ``evidence_type`` is filtered on (known-indication masking excludes clinical_trial chunks), and Qdrant Cloud rejects
# a filter on an unindexed field.
_KEYWORD_INDEX_FIELDS = ["doc_id", "source", "drug_ids", "target_ids", "disease_ids", "edge_ids", "extracted_edge_ids", "evidence_type"]
_ENTITY_ID_FIELDS = ("drug_ids", "target_ids", "disease_ids")


@dataclass
class SearchResult:
    """A single result from hybrid search."""

    chunk_id: str
    score: float
    text: str
    payload: dict = field(default_factory=dict)


class HybridVectorStore:
    """Qdrant Cloud-backed hybrid vector store with dense + sparse + RRF fusion."""

    def __init__(
        self,
        client: QdrantClient,
        embeddings: EmbeddingManager,
        collection_name: str = "evidence_hybrid",
        dense_size: int = 768,
        rrf_k: int = 60,
        prefetch_limit: int = 25,
    ) -> None:
        self._client = client
        self._embeddings = embeddings
        self._collection_name = collection_name
        self._dense_size = dense_size
        self._rrf_k = rrf_k
        self._prefetch_limit = prefetch_limit

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_settings(cls, settings: Settings, embeddings: EmbeddingManager) -> HybridVectorStore:
        """Create a store connected to the configured Qdrant Cloud cluster.

        Requires ``QDRANT_CLUSTER_ENDPOINT`` and ``QDRANT_API_KEY`` in the
        environment -- no on-disk/in-memory fallback, since this repo only
        targets the managed free-tier cluster.
        """
        if not settings.qdrant_cluster_endpoint or not settings.qdrant_api_key:
            raise RuntimeError(
                "Qdrant Cloud is not configured -- set QDRANT_CLUSTER_ENDPOINT and "
                "QDRANT_API_KEY in .env"
            )
        client = QdrantClient(
            url=settings.qdrant_cluster_endpoint,
            api_key=settings.qdrant_api_key,
        )
        logger.info("Connected to Qdrant Cloud at %s", settings.qdrant_cluster_endpoint)

        return cls(
            client=client,
            embeddings=embeddings,
            collection_name=settings.qdrant_collection,
            dense_size=settings.dense_vector_size,
            rrf_k=settings.rrf_k,
            prefetch_limit=settings.qdrant_prefetch_limit,
        )

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    def ensure_collection(self) -> None:
        """Create the hybrid collection (free-tier-tuned) if missing."""
        if self._client.collection_exists(self._collection_name):
            logger.info("Collection '%s' already exists.", self._collection_name)
            self._ensure_payload_indexes()
            return

        self._client.create_collection(
            collection_name=self._collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=self._dense_size,
                    distance=models.Distance.COSINE,
                    on_disk=True,
                    quantization_config=models.ScalarQuantization(
                        scalar=models.ScalarQuantizationConfig(
                            type=models.ScalarType.INT8,
                            quantile=0.99,
                            always_ram=False,
                        )
                    ),
                ),
            },
            sparse_vectors_config={
                "splade": models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                    index=models.SparseIndexParams(on_disk=True),
                ),
            },
            hnsw_config=models.HnswConfigDiff(on_disk=True),
        )
        self._ensure_payload_indexes()
        logger.info(
            "Created collection '%s' (dense=%d-d Cosine, int8-quantized, on-disk; "
            "sparse=SPLADE+IDF, on-disk; %d keyword payload indexes).",
            self._collection_name,
            self._dense_size,
            len(_KEYWORD_INDEX_FIELDS),
        )

    def _ensure_payload_indexes(self) -> None:
        """Create any keyword payload index that is missing (idempotent), so a
        collection created before a field was added (e.g. ``edge_ids``) is upgraded
        in place instead of needing to be rebuilt."""
        existing = set(self._client.get_collection(self._collection_name).payload_schema or {})
        for field_name in _KEYWORD_INDEX_FIELDS:
            if field_name in existing:
                continue
            self._client.create_payload_index(
                collection_name=self._collection_name,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )

    def delete_collection(self) -> None:
        self._client.delete_collection(self._collection_name)
        logger.info("Deleted collection '%s'.", self._collection_name)

    def collection_info(self) -> dict:
        info = self._client.get_collection(self._collection_name)
        return {
            "name": self._collection_name,
            "points_count": info.points_count,
            "status": str(info.status),
        }

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def index_chunks(self, chunks: list[EvidenceChunk], batch_size: int = 16) -> int:
        """Embed and upsert evidence chunks into the collection."""
        if not chunks:
            return 0

        self.ensure_collection()
        total = 0
        n_batches = (len(chunks) + batch_size - 1) // batch_size
        logger.info(
            "Indexing %d chunks in %d batches (batch_size=%d)", len(chunks), n_batches, batch_size
        )

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            batch_num = i // batch_size + 1
            texts = [c.text for c in batch]
            logger.info("  Batch %d/%d: dense encoding %d texts ...", batch_num, n_batches, len(texts))
            dense_vecs = self._embeddings.embed_documents(texts)
            logger.info("  Batch %d/%d: sparse (SPLADE) encoding ...", batch_num, n_batches)
            sparse_vecs = self._embeddings.embed_documents_sparse(texts)

            points = []
            for j, chunk in enumerate(batch):
                point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.chunk_id))
                sv = sparse_vecs[j]
                points.append(
                    models.PointStruct(
                        id=point_id,
                        vector={
                            "dense": dense_vecs[j].tolist(),
                            "splade": models.SparseVector(
                                indices=sv.indices.tolist(), values=sv.values.tolist()
                            ),
                        },
                        payload=chunk.payload,
                    )
                )

            self._client.upsert(collection_name=self._collection_name, points=points)
            total += len(points)

        logger.info("Indexed %d chunks into '%s'.", total, self._collection_name)
        return total

    # ------------------------------------------------------------------
    # Hybrid search
    # ------------------------------------------------------------------

    def hybrid_search(
        self,
        query: str,
        *,
        limit: int = 10,
        entity_ids: list[str] | None = None,
        all_entity_ids: list[str] | None = None,
        source_filter: str | None = None,
        score_threshold: float | None = None,
        exclude_evidence_types: list[str] | None = None,
    ) -> list[SearchResult]:
        """Run hybrid dense+sparse search with RRF fusion.

        ``exclude_evidence_types`` drops chunks whose ``evidence_type`` payload is listed
        (e.g. ``["clinical_trial"]`` to withhold direct drug->disease labels;
        sbd/feature-indication-masking).

        ``entity_ids`` matches ANY of the ids in ``drug_ids``/``target_ids``/
        ``disease_ids`` (``MatchAny``) -- this is the graph-node -> text lookup
        in architecture §6. ``all_entity_ids`` is stricter: EVERY listed id must
        appear in one of those three fields. ``source_filter`` is always ANDed.
        """
        dense_vec, sparse_vec = self._embeddings.embed_query_hybrid(query)

        must: list[models.Condition] = []
        should: list[models.Condition] = []
        if all_entity_ids:
            for eid in all_entity_ids:
                must.append(
                    models.Filter(
                        should=[
                            models.FieldCondition(key=f, match=models.MatchValue(value=eid))
                            for f in _ENTITY_ID_FIELDS
                        ]
                    )
                )
        if entity_ids:
            should = [
                models.FieldCondition(key=f, match=models.MatchAny(any=entity_ids))
                for f in _ENTITY_ID_FIELDS
            ]
        if source_filter:
            must.append(
                models.FieldCondition(key="source", match=models.MatchValue(value=source_filter))
            )
        must_not: list[models.Condition] = []
        if exclude_evidence_types:
            must_not.append(
                models.FieldCondition(key="evidence_type", match=models.MatchAny(any=exclude_evidence_types))
            )
        qdrant_filter = (
            models.Filter(must=must or None, should=should or None, must_not=must_not or None)
            if (must or should or must_not)
            else None
        )

        results = self._client.query_points(
            collection_name=self._collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_vec.tolist(),
                    using="dense",
                    limit=self._prefetch_limit,
                    filter=qdrant_filter,
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_vec.indices.tolist(), values=sparse_vec.values.tolist()
                    ),
                    using="splade",
                    limit=self._prefetch_limit,
                    filter=qdrant_filter,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            score_threshold=score_threshold,
        )

        return [
            SearchResult(
                chunk_id=str(pt.id),
                score=pt.score,
                text=pt.payload.get("text", "") if pt.payload else "",
                payload=pt.payload or {},
            )
            for pt in results.points
        ]

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def count(self, drug_id: str | None = None) -> int:
        if drug_id:
            result = self._client.count(
                collection_name=self._collection_name,
                count_filter=models.Filter(
                    must=[models.FieldCondition(key="drug_ids", match=models.MatchAny(any=[drug_id]))]
                ),
            )
        else:
            result = self._client.count(collection_name=self._collection_name)
        return result.count

    def scroll_all(self, limit: int = 100, drug_id: str | None = None) -> list[dict]:
        qdrant_filter = None
        if drug_id:
            qdrant_filter = models.Filter(
                must=[models.FieldCondition(key="drug_ids", match=models.MatchAny(any=[drug_id]))]
            )
        points, _ = self._client.scroll(
            collection_name=self._collection_name,
            scroll_filter=qdrant_filter,
            limit=limit,
            with_payload=True,
        )
        return [p.payload for p in points if p.payload]

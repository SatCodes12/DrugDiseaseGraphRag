"""Vector-side retrieval tools: GatherEvidence + OpenSearch (agent-architecture.md §2, §4).

Thin wrappers over ``HybridVectorStore.hybrid_search`` -- no new retrieval
logic, just the two call shapes the pipeline needs: evidence scoped to a
specific candidate path's entity IDs, and an open, unscoped literature
search for the fallback node.

Both accept ``exclude_evidence_types`` so known-indication masking can drop
``clinical_trial`` chunks (sbd/feature-indication-masking).
"""

from __future__ import annotations

from src.retrieval.graph_tools import RankedPath
from src.vector.store import HybridVectorStore, SearchResult


def get_path_evidence(
    store: HybridVectorStore,
    path: RankedPath,
    *,
    k: int = 4,
    exclude_evidence_types: list[str] | None = None,
) -> list[SearchResult]:
    """Evidence scoped to one candidate path, best-matching chunks first.

    This is the practical stand-in for the architecture doc's edge-id-scoped
    ``get_edge_evidence`` (§7.1): evidence is joined on the entity IDs both
    stores agree on (architecture §6). Chunks are tagged with target/disease
    IDs at ingestion (``src.vector.entity_tagger``), so the search is tiered:

    1. chunks tagged with BOTH the path's target and disease,
    2. chunks tagged with EITHER of them,
    3. drug-level chunks (backfill, so a path is never left without context).

    Each result's ``payload["_match_tier"]`` records which tier produced it.
    """
    query = f"{path.target_label} {path.disease_label} mechanism"
    pair = [eid for eid in (path.target_id, path.disease_id) if eid]
    tiers: list[dict] = []
    if len(pair) == 2:
        tiers.append({"all_entity_ids": pair})
    if pair:
        tiers.append({"entity_ids": pair})
    tiers.append({"entity_ids": [eid for eid in (path.drug_id, path.target_id, path.disease_id) if eid]})

    results: list[SearchResult] = []
    seen: set[str] = set()
    for tier_no, kwargs in enumerate(tiers, start=1):
        for hit in store.hybrid_search(
            query, limit=k, exclude_evidence_types=exclude_evidence_types, **kwargs
        ):
            if hit.chunk_id in seen:
                continue
            seen.add(hit.chunk_id)
            hit.payload = {**hit.payload, "_match_tier": _tier_label(len(tiers), tier_no)}
            results.append(hit)
            if len(results) >= k:
                return results
    return results


def _tier_label(n_tiers: int, tier_no: int) -> int:
    """Tier number as documented (1=both, 2=either, 3=drug) even when the
    "both" tier is skipped because a path has only one of target/disease."""
    return tier_no + (3 - n_tiers)


def search_literature(
    store: HybridVectorStore,
    query: str,
    *,
    entity_ids: list[str] | None = None,
    k: int = 10,
    exclude_evidence_types: list[str] | None = None,
) -> list[SearchResult]:
    """Open hybrid search, optionally restricted to given entities (OpenSearch node)."""
    return store.hybrid_search(
        query, limit=k, entity_ids=entity_ids, exclude_evidence_types=exclude_evidence_types
    )

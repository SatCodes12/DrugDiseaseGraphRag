"""Resolve source-specific disease ids/names to one canonical disease concept.

See ``sbd/feature-disease-canonicalization/``. Each source names diseases in its
own namespace (OpenTargets: EFO/MONDO ids; DisGeNET: ``UMLS:Cxxxx``; PharmGKB:
name only), so one disease used to become several graph nodes. This module maps
all of them onto OpenTargets disease records, which carry MeSH/UMLS
cross-references and ancestors, and merges records that are the same concept.

Precision over recall: a disease is only resolved on an id hit, a UMLS CUI
confirmed by the returned record's cross-references, or an exact normalized
name/synonym match. A fuzzy top search hit is never accepted; an unresolved
disease keeps its source id.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.config.settings import Settings
from src.data.http import cached_async_client

logger = logging.getLogger(__name__)

_GRAPHQL_URL = "https://api.platform.opentargets.org/api/v4/graphql"
_DATA_DIR = Path(__file__).resolve().parents[2] / "data"

_RECORD_QUERY = """
query($id: String!) {
  disease(efoId: $id) {
    id name dbXRefs ancestors
    synonyms { relation terms }
  }
}
"""

_SEARCH_QUERY = """
query($q: String!) {
  search(queryString: $q, entityNames: ["disease"], page: {index: 0, size: 5}) {
    hits { id name }
  }
}
"""

# OpenTargets-style ontology ids, e.g. EFO_0003777, MONDO_0005399, Orphanet_68336, HP_0004936.
_OT_ID_RE = re.compile(r"^(EFO|MONDO|HP|Orphanet|OTAR|DOID|NCIT|MP|GO)_\w+$")
_ID_PREFERENCE = {"MONDO": 0, "EFO": 1}


@dataclass
class ResolvedDisease:
    canonical_id: str
    label: str
    mesh_ids: list[str] = field(default_factory=list)
    umls_cuis: list[str] = field(default_factory=list)
    xrefs: list[str] = field(default_factory=list)
    ancestors: list[str] = field(default_factory=list)
    synonyms: list[str] = field(default_factory=list)
    method: str = "id"  # id | umls | name


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def _xref_to_id(xref: str) -> str:
    """``MONDO:0005399`` -> ``MONDO_0005399`` so cross-references compare to node ids."""
    return xref.replace(":", "_", 1) if xref.split(":", 1)[0] in _ID_PREFERENCE else xref


def _record_to_resolved(rec: dict, method: str) -> ResolvedDisease:
    xrefs = list(rec.get("dbXRefs") or [])
    synonyms: list[str] = []
    for s in rec.get("synonyms") or []:
        if s.get("relation") == "hasExactSynonym":
            synonyms.extend(s.get("terms") or [])
    return ResolvedDisease(
        canonical_id=rec["id"],
        label=rec.get("name") or rec["id"],
        mesh_ids=sorted({x for x in xrefs if x.startswith("MESH:")}),
        umls_cuis=sorted({x for x in xrefs if x.startswith("UMLS:")}),
        xrefs=xrefs,
        ancestors=list(rec.get("ancestors") or []),
        synonyms=synonyms,
        method=method,
    )


def merge_resolved(resolved: Iterable[ResolvedDisease]) -> dict[str, ResolvedDisease]:
    """Map every ``canonical_id`` to its merged concept.

    Records are the same concept when they share a MeSH id or one lists the other's id among
    its cross-references. The representative prefers ``MONDO_`` over ``EFO_`` over other
    prefixes (ties broken by id) and carries the union of cross-references.
    """
    records = {r.canonical_id: r for r in resolved}
    parent = {cid: cid for cid in records}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_mesh: dict[str, str] = {}
    for cid, rec in records.items():
        for mesh in rec.mesh_ids:
            if mesh in by_mesh:
                union(by_mesh[mesh], cid)
            else:
                by_mesh[mesh] = cid
        for xref in rec.xrefs:
            other = _xref_to_id(xref)
            if other in records:
                union(cid, other)

    groups: dict[str, list[ResolvedDisease]] = {}
    for cid, rec in records.items():
        groups.setdefault(find(cid), []).append(rec)

    out: dict[str, ResolvedDisease] = {}
    for members in groups.values():
        members.sort(key=lambda r: (_ID_PREFERENCE.get(r.canonical_id.split("_", 1)[0], 9), r.canonical_id))
        rep = members[0]
        merged = ResolvedDisease(
            canonical_id=rep.canonical_id,
            label=rep.label,
            mesh_ids=sorted({m for r in members for m in r.mesh_ids}),
            umls_cuis=sorted({u for r in members for u in r.umls_cuis}),
            xrefs=sorted({x for r in members for x in r.xrefs}),
            ancestors=sorted({a for r in members for a in r.ancestors}),
            synonyms=sorted({s for r in members for s in r.synonyms}),
            method=rep.method,
        )
        for r in members:
            out[r.canonical_id] = merged
    return out


class DiseaseResolver:
    """Concurrent, disk-cached resolver backed by the OpenTargets GraphQL API."""

    def __init__(
        self,
        settings: Settings | None = None,
        cache_path: Path | None = None,
        concurrency: int = 8,
    ) -> None:
        self._settings = settings or Settings()
        self._cache_path = cache_path or Path(
            getattr(self._settings, "disease_cache_path", "") or (_DATA_DIR / "disease_cache.json")
        )
        self._sem = asyncio.Semaphore(concurrency)
        self._records: dict[str, dict | None] = {}
        self._search: dict[str, list[str]] = {}
        self._load_cache()

    # -- cache ----------------------------------------------------------

    def _load_cache(self) -> None:
        try:
            data = json.loads(self._cache_path.read_text(encoding="utf-8"))
            self._records = data.get("records", {})
            self._search = data.get("search", {})
        except (OSError, ValueError):
            pass

    def _save_cache(self) -> None:
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._cache_path.write_text(
                json.dumps({"records": self._records, "search": self._search}), encoding="utf-8"
            )
        except OSError:
            logger.warning("Could not write disease cache to %s", self._cache_path)

    # -- network --------------------------------------------------------

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception_type((httpx.ConnectError, httpx.ReadTimeout)),
        reraise=True,
    )
    async def _post(self, client: httpx.AsyncClient, query: str, variables: dict) -> dict:
        resp = await client.post(
            _GRAPHQL_URL, json={"query": query, "variables": variables}, timeout=httpx.Timeout(15.0)
        )
        resp.raise_for_status()
        return resp.json().get("data") or {}

    async def _fetch_record(self, client: httpx.AsyncClient, disease_id: str) -> dict | None:
        if disease_id in self._records:
            return self._records[disease_id]
        async with self._sem:
            data = await self._post(client, _RECORD_QUERY, {"id": disease_id})
        rec = data.get("disease")
        self._records[disease_id] = rec
        return rec

    async def _search_ids(self, client: httpx.AsyncClient, name: str) -> list[str]:
        key = _norm(name)
        if key in self._search:
            return self._search[key]
        async with self._sem:
            data = await self._post(client, _SEARCH_QUERY, {"q": name})
        ids = [h["id"] for h in (data.get("search") or {}).get("hits") or []]
        self._search[key] = ids
        return ids

    # -- resolution -----------------------------------------------------

    async def _resolve_one(
        self, client: httpx.AsyncClient, disease_id: str | None, name: str | None
    ) -> ResolvedDisease | None:
        # 1. Direct OpenTargets-style id.
        if disease_id and _OT_ID_RE.match(disease_id):
            rec = await self._fetch_record(client, disease_id)
            if rec:
                return _record_to_resolved(rec, "id")

        if not name:
            return None

        # 2. UMLS CUI: confirmed against the candidate record's own cross-references.
        if disease_id and disease_id.startswith("UMLS:"):
            for hit_id in await self._search_ids(client, name):
                rec = await self._fetch_record(client, hit_id)
                if rec and disease_id in (rec.get("dbXRefs") or []):
                    return _record_to_resolved(rec, "umls")

        # 3. Exact normalized name or exact synonym; never a fuzzy top hit.
        target = _norm(name)
        for hit_id in await self._search_ids(client, name):
            rec = await self._fetch_record(client, hit_id)
            if not rec:
                continue
            resolved = _record_to_resolved(rec, "name")
            if _norm(resolved.label) == target or target in {_norm(s) for s in resolved.synonyms}:
                return resolved
        return None

    async def resolve_many(
        self, pairs: Iterable[tuple[str | None, str | None]]
    ) -> dict[tuple[str | None, str | None], ResolvedDisease | None]:
        unique = list(dict.fromkeys(pairs))
        out: dict[tuple[str | None, str | None], ResolvedDisease | None] = {}

        async with cached_async_client(self._settings) as client:

            async def one(pair: tuple[str | None, str | None]) -> None:
                try:
                    out[pair] = await self._resolve_one(client, pair[0], pair[1])
                except Exception:
                    logger.exception("Disease resolution failed for %s; keeping source id", pair)
                    out[pair] = None

            await asyncio.gather(*(one(p) for p in unique))

        self._save_cache()
        n_ok = sum(1 for v in out.values() if v is not None)
        logger.info("Disease resolver: %d/%d diseases resolved", n_ok, len(unique))
        return out

"""PubTator3 client: literature-scale chemical -> disease relations (sbd/feature-literature-relation-layer).

PubTator 3.0 (Wei et al., NAR 2024, PMID 38572754) runs NER, normalisation and relation extraction over all of PubMed
and exposes the result as typed relations with publication counts. For one chemical it returns every disease it is
reported to ``treat`` or ``cause``, how many articles say so, and the sentence each article says it in.

This gives the funnel what the 20-abstract LLM extraction cannot: how established a drug-disease relation is across
the whole literature, plus an adverse-effect counter signal (``cause``) for the same pair.

Endpoints used (public, no key; NCBI asks for at most 3 requests per second):
  /entity/autocomplete/?query=..&concept=chemical|disease   -> entity id (``@CHEMICAL_Aspirin``) and MeSH id
  /relations?e1=<chem>&type=treat|cause&e2=Disease           -> [{target, publications}]
  /search/?text=relations:<type>|<chem>|<disease>            -> PMIDs with the highlighted evidence sentence

Responses are cached on disk (``data/pubtator_cache.json``) so re-ingestion makes no calls.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

_BASE = "https://www.ncbi.nlm.nih.gov/research/pubtator3-api"
_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
_MIN_INTERVAL = 0.36  # seconds between requests: just under 3 per second

# Highlight markup in ``text_hl``: "@<m>DISEASE_Headache</m> @DISEASE_MESH:D006261 @@@headache@@@" -> "headache".
_HL_TRIPLE = re.compile(r"@?<m>[^<]*</m>\s+(?:@\S+\s+)*@@@(.*?)@@@")
_HL_LEFTOVER = re.compile(r"@@@|</?m>|@(?:CHEMICAL|DISEASE|GENE|SPECIES|VARIANT|CELLLINE)_\S+")


def clean_highlight(text: str) -> str:
    """Strip PubTator highlight markup, keeping the surface text of each mention."""
    out = _HL_TRIPLE.sub(lambda m: m.group(1), text or "")
    out = _HL_LEFTOVER.sub("", out)
    return " ".join(out.split())


def entity_name(entity_id: str) -> str:
    """``@DISEASE_Arthritis_Rheumatoid`` -> ``Arthritis Rheumatoid`` (display fallback only)."""
    return entity_id.split("_", 1)[-1].replace("_", " ") if "_" in entity_id else entity_id


@dataclass
class Relation:
    disease_entity: str      # "@DISEASE_Stroke"
    publications: int


@dataclass
class EvidenceSentence:
    pmid: str
    title: str
    sentence: str
    year: str | None = None


@dataclass
class _Cache:
    path: Path
    data: dict = field(default_factory=dict)

    def load(self) -> None:
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.data = {}

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data), encoding="utf-8")
        except OSError:
            logger.warning("Could not write PubTator cache to %s", self.path)


class PubTatorClient:
    """Async, rate-limited, disk-cached PubTator3 client. Use as ``async with PubTatorClient() as pt:``."""

    def __init__(self, cache_path: Path | None = None, timeout: float = 30.0) -> None:
        self._cache = _Cache(cache_path or (_DATA_DIR / "pubtator_cache.json"))
        self._cache.load()
        self._timeout = timeout
        self._client: httpx.AsyncClient | None = None
        self._lock = asyncio.Lock()
        self._last = 0.0

    async def __aenter__(self) -> "PubTatorClient":
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(self._timeout), follow_redirects=True)
        return self

    async def __aexit__(self, *exc) -> None:
        if self._client is not None:
            await self._client.aclose()
        self._cache.save()

    # -- transport ------------------------------------------------------

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=15),
        retry=retry_if_exception_type((httpx.TransportError, httpx.HTTPStatusError)),
        reraise=True,
    )
    async def _get(self, path: str, params: dict) -> object:
        assert self._client is not None, "use PubTatorClient as an async context manager"
        async with self._lock:  # serialise to respect the rate limit
            wait = _MIN_INTERVAL - (time.monotonic() - self._last)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last = time.monotonic()
        resp = await self._client.get(f"{_BASE}{path}", params=params)
        if resp.status_code == 429 or resp.status_code >= 500:
            resp.raise_for_status()
        if resp.status_code >= 400:
            return None
        return resp.json()

    async def _cached(self, key: str, path: str, params: dict) -> object:
        if key in self._cache.data:
            return self._cache.data[key]
        value = await self._get(path, params)
        self._cache.data[key] = value
        return value

    # -- API ------------------------------------------------------------

    async def resolve_entity(self, name: str, concept: str) -> dict | None:
        """Best autocomplete hit for ``name``: exact (case-insensitive) name match first, else the top hit."""
        hits = await self._cached(
            f"ac|{concept}|{name.lower()}", "/entity/autocomplete/", {"query": name, "concept": concept, "limit": 5}
        )
        if not isinstance(hits, list) or not hits:
            return None
        exact = [h for h in hits if (h.get("name") or "").lower() == name.lower()]
        return (exact or hits)[0]

    async def mesh_for(self, entity_id: str, concept: str = "disease") -> str | None:
        """MeSH id (``MESH:D006261``) for a PubTator entity id, via autocomplete on its name."""
        hits = await self._cached(
            f"ac|{concept}|{entity_name(entity_id).lower()}", "/entity/autocomplete/",
            {"query": entity_name(entity_id), "concept": concept, "limit": 5},
        )
        for h in hits if isinstance(hits, list) else []:
            if h.get("_id") == entity_id and h.get("db") == "ncbi_mesh" and h.get("db_id"):
                return f"MESH:{h['db_id']}"
        return None

    async def relations(self, chemical_id: str, rel_type: str) -> list[Relation]:
        rows = await self._cached(
            f"rel|{chemical_id}|{rel_type}", "/relations", {"e1": chemical_id, "type": rel_type, "e2": "Disease"}
        )
        out = [
            Relation(disease_entity=r["target"], publications=int(r.get("publications") or 0))
            for r in (rows if isinstance(rows, list) else [])
            if r.get("source") == chemical_id and str(r.get("target", "")).startswith("@DISEASE_")
        ]
        out.sort(key=lambda r: -r.publications)
        return out

    async def evidence(self, chemical_id: str, disease_entity: str, rel_type: str = "treat", n: int = 3) -> list[EvidenceSentence]:
        """Top ``n`` articles (PubTator relevance order) asserting the relation, each with its evidence sentence."""
        text = f"relations:{rel_type}|{chemical_id}|{disease_entity}"
        data = await self._cached(f"ev|{text}", "/search/", {"text": text, "page": 1})
        out: list[EvidenceSentence] = []
        for r in (data or {}).get("results", []) if isinstance(data, dict) else []:
            pmid = str(r.get("pmid") or r.get("_id") or "")
            sentence = clean_highlight(r.get("text_hl") or "")
            if not pmid or not sentence:
                continue
            out.append(EvidenceSentence(pmid=pmid, title=r.get("title") or "", sentence=sentence,
                                        year=(r.get("date") or "")[:4] or None))
            if len(out) >= n:
                break
        return out

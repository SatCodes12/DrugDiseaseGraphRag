"""CTD (Comparative Toxicogenomics Database) ground-truth loader.

Ported from ``DrugDiseasePrevImpl/src/data/ctd.py`` (agent-architecture.md
§7). Downloads the CTD chemicals-diseases association file and indexes
*therapeutic*-evidence drug -> disease pairs by both drug name and the
disease's MeSH ID (``CTDRecord.disease_id``, e.g. ``MESH:D003920`` --
parsed already in v2 but never indexed on, since v2 only ever matched by
name).

The MeSH-ID tier this enables (``src/evaluation/accuracy.py``) will rarely
fire today: the graph's ``Disease`` nodes (``src/graph/builder.py``) only
carry whatever ontology id the source API gave (EFO/MONDO/UMLS/plain name),
not a MeSH cross-reference -- adding that mapping is still open work
(hybrid-graphrag-architecture.md §3.2, §10.1). The tier is implemented now
so nothing about the matching code needs to change once that mapping lands.
"""

from __future__ import annotations

import gzip
import logging
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.config.settings import Settings
from src.data.http import cached_async_client

logger = logging.getLogger(__name__)

_CTD_URL = "https://ctdbase.org/reports/CTD_chemicals_diseases.tsv.gz"
_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@dataclass
class CTDRecord:
    chemical_name: str
    chemical_id: str
    disease_name: str
    disease_id: str  # e.g. "MESH:D003920"
    direct_evidence: str  # "marker/mechanism" or "therapeutic"


class CTDClient:
    """Load and query CTD ground-truth associations."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()
        self._records: list[CTDRecord] = []
        self._therapeutic_names: dict[str, set[str]] = {}  # drug_lower -> {disease_name}
        self._therapeutic_mesh: dict[str, set[str]] = {}  # drug_lower -> {MESH:Dxxxxx}

    @property
    def is_loaded(self) -> bool:
        return len(self._records) > 0

    async def load(self, cache_path: Path | None = None) -> None:
        cache_path = cache_path or (_DATA_DIR / "CTD_chemicals_diseases.tsv.gz")
        cache_path.parent.mkdir(parents=True, exist_ok=True)

        if not cache_path.exists():
            await self._download(cache_path)

        self._parse(cache_path)
        self._index()
        logger.info(
            "CTD loaded: %d records, %d drugs with therapeutic evidence",
            len(self._records),
            len(self._therapeutic_names),
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        retry=retry_if_exception_type((httpx.ConnectError, httpx.ReadTimeout)),
        reraise=True,
    )
    async def _download(self, dest: Path) -> None:
        logger.info("Downloading CTD chemicals-diseases file ...")
        async with cached_async_client(
            self._settings, timeout=httpx.Timeout(120.0), follow_redirects=True
        ) as client:
            resp = await client.get(_CTD_URL)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
        logger.info("CTD file saved to %s (%d bytes)", dest, dest.stat().st_size)

    def _parse(self, path: Path) -> None:
        records: list[CTDRecord] = []
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                parts = line.strip().split("\t")
                if len(parts) < 6:
                    continue
                # Columns: ChemicalName, ChemicalID, CasRN, DiseaseName,
                #          DiseaseID, DirectEvidence, ...
                direct_ev = parts[5].strip()
                if not direct_ev:
                    continue  # skip inferred-only rows
                records.append(
                    CTDRecord(
                        chemical_name=parts[0].strip(),
                        chemical_id=parts[1].strip(),
                        disease_name=parts[3].strip(),
                        disease_id=parts[4].strip(),
                        direct_evidence=direct_ev,
                    )
                )
        self._records = records

    def _index(self) -> None:
        names: dict[str, set[str]] = {}
        mesh: dict[str, set[str]] = {}
        for rec in self._records:
            if "therapeutic" not in rec.direct_evidence.lower():
                continue
            key = rec.chemical_name.lower()
            names.setdefault(key, set()).add(rec.disease_name)
            if rec.disease_id:
                mesh.setdefault(key, set()).add(rec.disease_id)
        self._therapeutic_names = names
        self._therapeutic_mesh = mesh

    # ------------------------------------------------------------------
    # Query API
    # ------------------------------------------------------------------

    def get_therapeutic_diseases(self, drug_name: str) -> set[str]:
        """Disease *names* with therapeutic evidence for *drug_name*."""
        return self._therapeutic_names.get(drug_name.lower(), set())

    def get_therapeutic_mesh_ids(self, drug_name: str) -> set[str]:
        """Disease MeSH IDs (``MESH:Dxxxxx``) with therapeutic evidence for *drug_name*."""
        return self._therapeutic_mesh.get(drug_name.lower(), set())

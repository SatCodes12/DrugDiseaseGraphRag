"""PharmGKB REST client (clinical annotations only).

Ported from ``DrugDiseasePrevImpl/src/data/pharmgkb.py`` -- keeps the
clinical-annotation lookup, which is the source's one endpoint that names a
gene *and* a disease/phenotype together in the same record. The baseline's
drug-label annotations are dropped here since they don't name a target or
disease, so they can't contribute a graph edge.
"""

from __future__ import annotations

import logging

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.config.settings import Settings
from src.data.http import cached_async_client
from src.schemas.evidence import Citation, EvidenceDocument, EvidenceSource, EvidenceType

logger = logging.getLogger(__name__)

_BASE = "https://api.clinpgx.org/v1/data"


class PharmGKBClient:
    """Fetch clinical annotations from PharmGKB."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()
        self._timeout = httpx.Timeout(20.0)
        self._headers = {"Accept": "application/json"}

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.ConnectError, httpx.ReadTimeout)),
        reraise=True,
    )
    async def _get_json(self, client: httpx.AsyncClient, url: str) -> dict | list:
        resp = await client.get(url, timeout=self._timeout, headers=self._headers)
        resp.raise_for_status()
        return resp.json()

    async def fetch(self, drug_name: str, chembl_id: str | None = None) -> list[EvidenceDocument]:
        docs: list[EvidenceDocument] = []

        async with cached_async_client(self._settings) as client:
            drug_id = await self._resolve_drug(client, drug_name)
            if drug_id is None:
                logger.info("PharmGKB: drug not found: %s", drug_name)
                return docs

            url = f"{_BASE}/summaryAnnotation?relatedChemicals.accessionId={drug_id}"
            try:
                result = await self._get_json(client, url)
            except httpx.HTTPStatusError:
                return docs

        items = result if isinstance(result, list) else result.get("data", [])

        for ann in items[:30]:
            ann_id = ann.get("accessionId") or ann.get("id", "")
            level = (ann.get("levelOfEvidence") or {}).get("term", "")
            genes = (ann.get("location") or {}).get("genes") or []
            phenotypes = ann.get("relatedDiseases") or []
            gene_symbols = [g.get("symbol", "") for g in genes if g.get("symbol")]
            disease_names = [p.get("name", "") for p in phenotypes if p.get("name")]

            if not gene_symbols or not disease_names:
                continue

            summary = ann.get("name", "") or ann.get("summary", "") or ann.get("text", "") or (
                f"Clinical annotation for {drug_name} involving {gene_symbols[0]}"
            )
            text = f"PharmGKB clinical annotation (level {level}): {summary}"

            docs.append(
                EvidenceDocument(
                    text=text,
                    source=EvidenceSource.PHARMGKB,
                    evidence_type=EvidenceType.CLINICAL_ANNOTATION,
                    citation=Citation(url=f"https://www.pharmgkb.org/clinicalAnnotation/{ann_id}"),
                    drug_name=drug_name,
                    drug_chembl_id=chembl_id,
                    target_symbol=gene_symbols[0],
                    disease_name=disease_names[0],
                    score=ann.get("score"),
                    metadata={
                        "pharmgkb_id": ann_id,
                        "evidence_level": level,
                        "all_genes": gene_symbols,
                        "all_diseases": disease_names,
                    },
                )
            )

        logger.info("PharmGKB: fetched %d clinical annotation docs for %s", len(docs), drug_name)
        return docs

    async def _resolve_drug(self, client: httpx.AsyncClient, drug_name: str) -> str | None:
        # ClinPGx's name match is case-sensitive ("aspirin" hits, "ASPIRIN" 404s).
        url = f"{_BASE}/chemical?name={drug_name.lower()}"
        try:
            result = await self._get_json(client, url)
        except httpx.HTTPStatusError:
            return None

        items = result if isinstance(result, list) else result.get("data", [])
        if not items:
            return None

        for item in items:
            if item.get("name", "").lower() == drug_name.lower():
                return item.get("id")
        return items[0].get("id") if items else None

"""ChEMBL REST client (mechanism-of-action only).

Ported from ``DrugDiseasePrevImpl/src/data/chembl.py`` -- keeps the
``mechanism.json`` lookup (Drug->Target with an explicit ``action_type``,
e.g. "INHIBITOR"), which is the cleanest source of typed Drug->Target edges.
The baseline's ``activity.json`` (raw binding assays) is dropped here since
it doesn't add a new *entity*, only a confidence signal on an edge that
mechanism-of-action already provides.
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

_BASE = "https://www.ebi.ac.uk/chembl/api/data"


class ChEMBLClient:
    """Fetch mechanism-of-action evidence from ChEMBL."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()
        self._timeout = httpx.Timeout(20.0)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.ConnectError, httpx.ReadTimeout)),
        reraise=True,
    )
    async def _get_json(self, client: httpx.AsyncClient, url: str) -> dict:
        resp = await client.get(url, timeout=self._timeout, headers={"Accept": "application/json"})
        resp.raise_for_status()
        return resp.json()

    async def fetch(self, drug_name: str, chembl_id: str) -> list[EvidenceDocument]:
        docs: list[EvidenceDocument] = []
        url = f"{_BASE}/mechanism.json?molecule_chembl_id={chembl_id}&limit=20"

        async with cached_async_client(self._settings) as client:
            try:
                data = await self._get_json(client, url)
            except httpx.HTTPStatusError:
                return docs

        for mech in data.get("mechanisms", []):
            action_type = mech.get("action_type", "")
            target_name = mech.get("target_pref_name", "") or mech.get("target_name", "")
            if not target_name:
                continue
            mech_desc = mech.get("mechanism_of_action", "")
            mech_refs = mech.get("mechanism_refs") or []
            pmids = [ref.get("ref_id", "") for ref in mech_refs if ref.get("ref_type") == "PubMed"]

            text = f"ChEMBL mechanism of action: {drug_name} {action_type} {target_name}. {mech_desc}".strip()

            docs.append(
                EvidenceDocument(
                    text=text,
                    source=EvidenceSource.CHEMBL,
                    evidence_type=EvidenceType.MECHANISM_OF_ACTION,
                    citation=Citation(
                        pmid=pmids[0] if pmids else None,
                        url=f"https://www.ebi.ac.uk/chembl/compound_report_card/{chembl_id}/",
                    ),
                    drug_name=drug_name,
                    drug_chembl_id=chembl_id,
                    target_symbol=target_name,
                    metadata={"action_type": action_type, "all_pmids": pmids},
                )
            )

        logger.info("ChEMBL: fetched %d mechanism docs for %s (%s)", len(docs), drug_name, chembl_id)
        return docs

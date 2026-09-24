"""DisGeNET GDA (Gene-Disease Association) client.

New client -- no baseline-repo equivalent. Introduces gene-disease evidence
per ``plan.md`` section 2.1. DisGeNET's GDA endpoint is gene-centric (it
takes NCBI Gene IDs, not a drug or disease name), so this is called with the
NCBI Gene IDs resolved by ``src/data/ncbi_gene.py`` for the targets already
discovered from the other sources (OpenTargets/DGIdb/ChEMBL/PharmGKB) --
mirroring how ``src/data/reactome.py`` is only invoked once target IDs are
known from the earlier fan-out.

All resolved gene IDs are sent as one comma-separated ``gene_ncbi_id`` query
in a single request per drug (rather than one request per gene), since
DisGeNET enforces per-key rate limits and the GDA summary endpoint accepts a
batch of gene IDs natively.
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

_BASE = "https://api.disgenet.com/api/v1/gda/summary"

# Only keep well-supported, high-confidence associations per gene batch --
# DisGeNET's CURATED source with a minimum score keeps the per-drug edge
# count small and avoids pulling in every loosely-scored association.
_SOURCE = "CURATED"
_MIN_SCORE = 0.3
_MAX_ASSOCIATIONS_PER_GENE = 5


class DisGeNETClient:
    """Fetch curated gene-disease associations from DisGeNET's GDA API."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()
        self._timeout = httpx.Timeout(20.0)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.ConnectError, httpx.ReadTimeout)),
        reraise=True,
    )
    async def _get_json(self, client: httpx.AsyncClient, params: dict) -> dict | list:
        resp = await client.get(
            _BASE,
            params=params,
            headers={"Authorization": self._settings.disgenet_api_key, "accept": "*/*"},
            timeout=self._timeout,
        )
        resp.raise_for_status()
        return resp.json()

    async def fetch(
        self,
        gene_ncbi_ids: dict[str, int],
        drug_name: str,
        chembl_id: str | None = None,
    ) -> list[EvidenceDocument]:
        """Fetch gene-disease associations for the given genes.

        Parameters
        ----------
        gene_ncbi_ids
            Map of gene symbol -> NCBI Gene ID (from ``NCBIGeneClient.resolve``).
        drug_name
            Drug name for metadata tagging (DisGeNET itself is gene-centric).
        chembl_id
            Optional ChEMBL ID (metadata).
        """
        docs: list[EvidenceDocument] = []
        if not gene_ncbi_ids:
            return docs
        if not self._settings.disgenet_api_key:
            logger.warning("DisGeNET: DISGENET_API_KEY not configured; skipping")
            return docs

        ncbi_id_to_symbol = {v: k for k, v in gene_ncbi_ids.items()}
        params = {
            "gene_ncbi_id": ",".join(str(gid) for gid in ncbi_id_to_symbol),
            "source": _SOURCE,
            "min_score": str(_MIN_SCORE),
            "order_by": "score",
            "order": "DESC",
        }

        async with cached_async_client(self._settings) as client:
            try:
                result = await self._get_json(client, params)
            except httpx.HTTPStatusError as exc:
                logger.warning("DisGeNET: request failed (%s)", exc.response.status_code)
                return docs

        payload = result.get("payload", result) if isinstance(result, dict) else result
        items = payload if isinstance(payload, list) else payload.get("results", [])

        per_gene_count: dict[int, int] = {}
        for assoc in items:
            gene_ncbi_id = assoc.get("geneNcbiID")
            if gene_ncbi_id is None:
                continue
            seen = per_gene_count.get(gene_ncbi_id, 0)
            if seen >= _MAX_ASSOCIATIONS_PER_GENE:
                continue
            per_gene_count[gene_ncbi_id] = seen + 1

            symbol = assoc.get("symbolOfGene") or ncbi_id_to_symbol.get(gene_ncbi_id, "")
            disease_name = assoc.get("diseaseName", "")
            disease_cui = assoc.get("diseaseUMLSCUI")
            score = assoc.get("score")

            if not symbol or not disease_name:
                continue

            text = (
                f"DisGeNET gene-disease association: {symbol} is associated with "
                f"{disease_name} (score={score}, evidence level={assoc.get('el', 'n/a')})."
            )

            docs.append(
                EvidenceDocument(
                    text=text,
                    source=EvidenceSource.DISGENET,
                    evidence_type=EvidenceType.GENE_DISEASE_ASSOCIATION,
                    citation=Citation(
                        url=f"https://www.disgenet.com/browser/0/1/0/{disease_cui}/"
                        if disease_cui
                        else None
                    ),
                    drug_name=drug_name,
                    drug_chembl_id=chembl_id,
                    target_symbol=symbol,
                    target_ncbi_gene_id=gene_ncbi_id,
                    disease_name=disease_name,
                    disease_id=f"UMLS:{disease_cui}" if disease_cui else None,
                    score=score,
                    metadata={
                        "assoc_id": assoc.get("assocID"),
                        "disease_type": assoc.get("diseaseType"),
                        "num_pmids": assoc.get("numPMIDs"),
                        "evidence_level": assoc.get("el"),
                    },
                )
            )

        logger.info(
            "DisGeNET: fetched %d gene-disease association docs for %s (%d genes queried)",
            len(docs),
            drug_name,
            len(gene_ncbi_ids),
        )
        return docs

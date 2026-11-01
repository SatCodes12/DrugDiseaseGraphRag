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
# Hard ceiling across all of a drug's genes: the per-gene cap alone still lets
# a many-target drug add (targets x 5) Target->Disease edges. Highest scores win.
_MAX_ASSOCIATIONS_PER_DRUG = 30

# One request with ~100 gene IDs is rejected (HTTP 413); 40 was accepted when
# probed, so stay well under that. Results page at 100 rows, 0-indexed.
_GENE_BATCH_SIZE = 25
_MAX_PAGES_PER_BATCH = 10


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

    async def _fetch_batch(self, client: httpx.AsyncClient, gene_ids: list[int]) -> list[dict]:
        """All GDA rows for one batch of genes, following the API's 0-indexed paging."""
        rows: list[dict] = []
        for page in range(_MAX_PAGES_PER_BATCH):
            result = await self._get_json(
                client,
                {
                    "gene_ncbi_id": ",".join(str(gid) for gid in gene_ids),
                    "source": _SOURCE,
                    "min_score": str(_MIN_SCORE),
                    "order_by": "score",
                    "order": "DESC",
                    "page_number": str(page),
                },
            )
            payload = result.get("payload", result) if isinstance(result, dict) else result
            page_rows = payload if isinstance(payload, list) else payload.get("results", [])
            rows.extend(page_rows)
            total = result.get("paging", {}).get("totalElements", 0) if isinstance(result, dict) else 0
            if not page_rows or len(rows) >= total:
                break
        return rows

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
        all_ids = list(ncbi_id_to_symbol)

        items: list[dict] = []
        async with cached_async_client(self._settings) as client:
            for start in range(0, len(all_ids), _GENE_BATCH_SIZE):
                batch = all_ids[start : start + _GENE_BATCH_SIZE]
                try:
                    items.extend(await self._fetch_batch(client, batch))
                except httpx.HTTPStatusError as exc:
                    logger.warning(
                        "DisGeNET: batch %d-%d failed (%s)",
                        start, start + len(batch), exc.response.status_code,
                    )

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

        if len(docs) > _MAX_ASSOCIATIONS_PER_DRUG:
            docs.sort(key=lambda d: d.score or 0.0, reverse=True)
            docs = docs[:_MAX_ASSOCIATIONS_PER_DRUG]

        logger.info(
            "DisGeNET: fetched %d gene-disease association docs for %s (%d genes queried)",
            len(docs),
            drug_name,
            len(gene_ncbi_ids),
        )
        return docs

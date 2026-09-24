"""NCBI Gene eSearch client -- resolve gene symbols to NCBI Gene IDs.

New client -- no baseline-repo equivalent. DisGeNET's GDA endpoint
(``src/data/disgenet.py``) keys genes by NCBI Gene ID rather than symbol or
Ensembl ID, so this resolves each ``target_symbol`` collected from the other
data sources (OpenTargets/DGIdb/ChEMBL/PharmGKB) via NCBI's eSearch
(``db=gene``), the same E-utilities family
``DrugDiseasePrevImpl/src/data/pubmed.py`` uses for PubMed. eSearch has no
batch-by-symbol mode, so this issues one request per symbol; results are
sorted by relevance and only the top (closest-matching) hit is kept per
symbol to stay within NCBI's rate limits (3 req/sec without an API key) and
avoid pulling in loosely-related gene records.
"""

from __future__ import annotations

import asyncio
import logging

import httpx
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
)

from src.config.settings import Settings
from src.data.http import cached_async_client

logger = logging.getLogger(__name__)

_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"

# NCBI allows 3 req/sec without an API key (10 req/sec with one); stay
# comfortably under that since eSearch is called once per gene symbol.
_REQUEST_DELAY_SECONDS = 0.34


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.ConnectError, httpx.ReadTimeout)):
        return True
    if isinstance(exc, httpx.HTTPStatusError) and (
        exc.response.status_code >= 500 or exc.response.status_code == 429
    ):
        return True
    return False


class NCBIGeneClient:
    """Resolve human gene symbols to NCBI Gene IDs via E-utilities eSearch."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()
        self._timeout = httpx.Timeout(20.0)

    async def resolve(self, symbols: list[str]) -> dict[str, int]:
        """Map each gene symbol to its NCBI Gene ID (human, best match only).

        Symbols that can't be resolved are omitted from the result.
        """
        unique_symbols = list(dict.fromkeys(s for s in symbols if s))
        if not unique_symbols:
            return {}

        resolved: dict[str, int] = {}
        async with cached_async_client(self._settings) as client:
            for i, symbol in enumerate(unique_symbols):
                if i > 0:
                    await asyncio.sleep(_REQUEST_DELAY_SECONDS)
                gene_id = await self._esearch_one(client, symbol)
                if gene_id is not None:
                    resolved[symbol] = gene_id

        logger.info(
            "NCBI Gene: resolved %d/%d symbols to NCBI Gene IDs",
            len(resolved),
            len(unique_symbols),
        )
        return resolved

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=_is_retryable,
        reraise=True,
    )
    async def _esearch_one(self, client: httpx.AsyncClient, symbol: str) -> int | None:
        params = {
            "db": "gene",
            "term": f"{symbol}[sym] AND Homo sapiens[orgn]",
            "retmode": "json",
            "retmax": "1",
            "sort": "relevance",
        }
        if self._settings.entrez_email:
            params["email"] = self._settings.entrez_email

        resp = await client.get(_ESEARCH_URL, params=params, timeout=self._timeout)
        resp.raise_for_status()
        data = resp.json()
        id_list = data.get("esearchresult", {}).get("idlist", [])
        if not id_list:
            logger.debug("NCBI Gene: no match for symbol '%s'", symbol)
            return None

        try:
            return int(id_list[0])
        except ValueError:
            return None

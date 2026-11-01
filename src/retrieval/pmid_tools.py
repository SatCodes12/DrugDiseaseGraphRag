"""PMID validation tool (architecture §7.1 ``validate_pmids``, used by SelfCheck)."""

from __future__ import annotations

from src.data.pubmed import PubMedClient


async def validate_pmids(pubmed: PubMedClient, pmids: list[str], drug_name: str) -> dict[str, bool]:
    """Return which cited PMIDs exist, by attempting to fetch each one.

    Empty/blank PMIDs are not looked up and are reported as invalid.
    """
    clean = [p.strip() for p in pmids if p and p.strip()]
    result: dict[str, bool] = {p: False for p in pmids if p}
    if not clean:
        return result

    docs = await pubmed.fetch_by_pmids(clean, drug_name=drug_name)
    found = {d.citation.pmid for d in docs if d.citation.pmid}
    for p in clean:
        result[p] = p in found
    return result

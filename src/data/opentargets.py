"""OpenTargets Platform GraphQL client.

Adapted from ``DrugDiseasePrevImpl/src/data/opentargets.py``. The baseline's
query used ``drug(chemblId).knownDrugs`` to get combined target+disease rows
in one shot; that field has since been removed from the live OpenTargets v4
schema (confirmed via introspection -- ``Cannot query field 'knownDrugs' on
type 'Drug'``). The same information now lives in two separate fields:

    mechanismsOfAction -> Drug -> Target  (with actionType, e.g. INHIBITOR)
    indications         -> Drug -> Disease (with maxClinicalStage)

so this client issues both and returns two evidence-type buckets instead of
one combined row.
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

_GRAPHQL_URL = "https://api.platform.opentargets.org/api/v4/graphql"

_DRUG_QUERY = """
query($chemblId: String!) {
  drug(chemblId: $chemblId) {
    name
    mechanismsOfAction {
      rows {
        mechanismOfAction
        actionType
        targetName
        targets { id approvedSymbol }
        references { source urls }
      }
    }
    indications {
      rows {
        maxClinicalStage
        disease { id name }
      }
    }
  }
}
"""


class OpenTargetsClient:
    """Fetch drug-target mechanisms and drug-disease indications from OpenTargets."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()
        self._timeout = httpx.Timeout(15.0)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.ConnectError, httpx.ReadTimeout)),
        reraise=True,
    )
    async def _post_graphql(self, client: httpx.AsyncClient, variables: dict) -> dict:
        resp = await client.post(
            _GRAPHQL_URL,
            json={"query": _DRUG_QUERY, "variables": variables},
            timeout=self._timeout,
        )
        resp.raise_for_status()
        return resp.json()

    async def fetch(
        self,
        drug_name: str,
        chembl_id: str,
        *,
        max_indications: int = 150,
    ) -> list[EvidenceDocument]:
        """Retrieve Drug->Target mechanism-of-action and Drug->Disease indication evidence."""
        docs: list[EvidenceDocument] = []

        async with cached_async_client(self._settings) as client:
            try:
                result = await self._post_graphql(client, {"chemblId": chembl_id})
            except httpx.HTTPStatusError:
                return docs

        data = result.get("data") or {}
        drug = data.get("drug") or {}
        if not drug:
            logger.info("OpenTargets: no drug entity found for %s", chembl_id)
            return docs

        docs.extend(self._parse_mechanisms(drug_name, chembl_id, drug))
        docs.extend(self._parse_indications(drug_name, chembl_id, drug, max_indications))

        logger.info(
            "OpenTargets: fetched %d docs (%d mechanism, %d indication) for %s",
            len(docs),
            sum(1 for d in docs if d.evidence_type == EvidenceType.MECHANISM_OF_ACTION),
            sum(1 for d in docs if d.evidence_type == EvidenceType.CLINICAL_TRIAL),
            drug_name,
        )
        return docs

    # ------------------------------------------------------------------
    # Internal parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_mechanisms(drug_name: str, chembl_id: str, drug: dict) -> list[EvidenceDocument]:
        docs: list[EvidenceDocument] = []
        rows = (drug.get("mechanismsOfAction") or {}).get("rows") or []

        for row in rows:
            action_type = row.get("actionType") or ""
            moa = row.get("mechanismOfAction") or ""
            targets = row.get("targets") or []

            pmid = None
            for ref in row.get("references") or []:
                if ref.get("source") == "PubMed":
                    for url in ref.get("urls") or []:
                        if url.rsplit("/", 1)[-1].isdigit():
                            pmid = url.rsplit("/", 1)[-1]
                            break
                if pmid:
                    break

            for target in targets:
                symbol = target.get("approvedSymbol")
                if not symbol:
                    continue
                text = f"OpenTargets mechanism of action: {drug_name} {action_type} {symbol}. {moa}".strip()
                docs.append(
                    EvidenceDocument(
                        text=text,
                        source=EvidenceSource.OPENTARGETS,
                        evidence_type=EvidenceType.MECHANISM_OF_ACTION,
                        citation=Citation(pmid=pmid),
                        drug_name=drug_name,
                        drug_chembl_id=chembl_id,
                        target_symbol=symbol,
                        target_ensembl_id=target.get("id"),
                        metadata={"action_type": action_type},
                    )
                )
        return docs

    @staticmethod
    def _parse_indications(
        drug_name: str, chembl_id: str, drug: dict, max_indications: int
    ) -> list[EvidenceDocument]:
        docs: list[EvidenceDocument] = []
        rows = (drug.get("indications") or {}).get("rows") or []

        # Rough phase mapping for a 0-1 confidence score.
        phase_score = {
            "APPROVAL": 1.0,
            "PHASE_3": 0.8,
            "PHASE_2_3": 0.7,
            "PHASE_2": 0.6,
            "PHASE_1_2": 0.4,
            "PHASE_1": 0.3,
            "EARLY_PHASE_1": 0.2,
            "UNKNOWN": None,
        }

        # Most advanced stage first, so the cap never drops an approved indication. OpenTargets returns rows in no
        # clinical order: with a plain first-50 cut, metformin lost type 2 diabetes (APPROVAL, row > 50 of 247) and
        # aspirin kept few of its 30 approved indications (pain, back pain were lost). Fixed 2026-12-01.
        stage_rank = {s: i for i, s in enumerate(
            ["APPROVAL", "PHASE_3", "PHASE_2_3", "PHASE_2", "PHASE_1_2", "PHASE_1", "EARLY_PHASE_1", "UNKNOWN"])}
        rows = sorted(rows, key=lambda r: stage_rank.get(r.get("maxClinicalStage"), len(stage_rank)))
        for row in rows[:max_indications]:
            disease = row.get("disease") or {}
            d_name = disease.get("name")
            if not d_name:
                continue
            stage = row.get("maxClinicalStage")
            text = (
                f"OpenTargets clinical indication: {drug_name} indicated for {d_name} "
                f"(max clinical stage {stage})."
            )
            docs.append(
                EvidenceDocument(
                    text=text,
                    source=EvidenceSource.OPENTARGETS,
                    evidence_type=EvidenceType.CLINICAL_TRIAL,
                    drug_name=drug_name,
                    drug_chembl_id=chembl_id,
                    disease_name=d_name,
                    disease_id=disease.get("id"),
                    score=phase_score.get(stage),
                    metadata={"max_clinical_stage": stage},
                )
            )
        return docs

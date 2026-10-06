"""Graph construction -- normalize evidence documents into entities + edges.

Reuses the fan-out pattern from ``DrugDiseasePrevImpl/src/data/aggregator.py``
(``asyncio.TaskGroup`` + a ``_safe_fetch`` wrapper so one API failing doesn't
sink the whole run), but instead of returning a flat
``list[EvidenceDocument]`` for vector indexing, it folds every document down
into a deduplicated node/edge graph:

    Drug --binds/inhibits/...--> Target --participates_in--> Pathway
    Target --associated_with--> Disease
    Drug --indicated_for--> Disease   (direct clinical-trial edge)

This mirrors the baseline's ``Drug -> Target -> Pathway`` structure
(plan.md section 1) plus the Disease leg the roadmap calls for.
"""

from __future__ import annotations

import asyncio
import logging

from src.config.settings import Settings
from src.data.chembl import ChEMBLClient
from src.data.dgidb import DGIdbClient
from src.data.disgenet import DisGeNETClient
from src.data.ncbi_gene import NCBIGeneClient
from src.data.normalizer import DrugNormalizer, NormalizedDrug
from src.data.opentargets import OpenTargetsClient
from src.data.pharmgkb import PharmGKBClient
from src.data.pubmed import PubMedClient
from src.data.reactome import ReactomeClient
from src.schemas.evidence import EvidenceDocument, EvidenceSource, EvidenceType, assign_doc_id
from src.schemas.graph import EdgeType, Entity, EntityType, GraphEdge, coerce_edge_type

logger = logging.getLogger(__name__)


async def _safe_fetch(coro, source_name: str) -> list[EvidenceDocument]:
    """Run a data-source fetch, returning [] on any failure (from aggregator.py)."""
    try:
        return await coro
    except Exception:
        logger.exception("Data source '%s' failed; returning empty list", source_name)
        return []


class KnowledgeGraph:
    """In-memory graph: deduplicated entities + edges for a single drug."""

    def __init__(self) -> None:
        self.entities: dict[str, Entity] = {}
        self.edges: list[GraphEdge] = []
        self._edge_keys: set[tuple[str, str, EdgeType, str]] = set()

    def add_entity(self, entity: Entity) -> Entity:
        existing = self.entities.get(entity.id)
        if existing is None:
            self.entities[entity.id] = entity
            return entity
        existing.attrs.update(entity.attrs)
        return existing

    def add_edge(self, edge: GraphEdge) -> None:
        key = (edge.source_id, edge.target_id, edge.relationship, edge.source_api)
        if key in self._edge_keys:
            return
        self._edge_keys.add(key)
        self.edges.append(edge)

    def edges_from(self, node_id: str) -> list[GraphEdge]:
        return [e for e in self.edges if e.source_id == node_id]

    def entities_by_type(self, entity_type: EntityType) -> list[Entity]:
        return [e for e in self.entities.values() if e.type == entity_type]


class GraphBuilder:
    """Fan out to biomedical APIs for one drug and normalize into a KnowledgeGraph."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()
        self._normalizer = DrugNormalizer(self._settings)
        self._opentargets = OpenTargetsClient(self._settings)
        self._dgidb = DGIdbClient(self._settings)
        self._chembl = ChEMBLClient(self._settings)
        self._pharmgkb = PharmGKBClient(self._settings)
        self._reactome = ReactomeClient(self._settings)
        self._ncbi_gene = NCBIGeneClient(self._settings)
        self._disgenet = DisGeNETClient(self._settings)
        self._pubmed = PubMedClient(self._settings)

    async def build(
        self, drug_name: str, *, fetch_literature: bool = True
    ) -> tuple[KnowledgeGraph, NormalizedDrug, list[EvidenceDocument]]:
        # Step 1: normalize the free-text drug name to canonical IDs.
        norm = await self._normalizer.normalize(drug_name)
        chembl_id = norm.chembl_id
        preferred_name = norm.preferred_name or drug_name
        synonyms = list(norm.synonyms)

        # Step 2: fan out to data sources concurrently.
        all_docs: list[EvidenceDocument] = []
        tasks: list[asyncio.Task] = []

        async with asyncio.TaskGroup() as tg:
            if chembl_id:
                tasks.append(
                    tg.create_task(
                        _safe_fetch(self._opentargets.fetch(preferred_name, chembl_id), "opentargets"),
                        name="opentargets",
                    )
                )
                tasks.append(
                    tg.create_task(
                        _safe_fetch(self._chembl.fetch(preferred_name, chembl_id), "chembl"),
                        name="chembl",
                    )
                )
            tasks.append(
                tg.create_task(
                    _safe_fetch(
                        self._dgidb.fetch(preferred_name, chembl_id, synonyms=synonyms), "dgidb"
                    ),
                    name="dgidb",
                )
            )
            tasks.append(
                tg.create_task(
                    _safe_fetch(self._pharmgkb.fetch(preferred_name, chembl_id), "pharmgkb"),
                    name="pharmgkb",
                )
            )

        for task in tasks:
            all_docs.extend(task.result())

        # Step 3: enrich with Reactome pathway mappings for every target seen so far.
        ensembl_to_symbol: dict[str, str] = {
            doc.target_ensembl_id: doc.target_symbol or ""
            for doc in all_docs
            if doc.target_ensembl_id
        }
        if ensembl_to_symbol:
            reactome_docs = await _safe_fetch(
                self._reactome.fetch(preferred_name, chembl_id, ensembl_to_symbol), "reactome"
            )
            all_docs.extend(reactome_docs)

        # Step 3b: enrich with DisGeNET gene-disease associations for every
        # target symbol seen so far. DisGeNET's GDA endpoint is gene-centric
        # (keyed by NCBI Gene ID), so symbols are resolved via NCBI eSearch
        # first, then queried in a single batched DisGeNET call.
        target_symbols = sorted({doc.target_symbol for doc in all_docs if doc.target_symbol})
        if target_symbols and self._settings.disgenet_api_key:
            gene_ncbi_ids = await _safe_fetch(
                self._ncbi_gene.resolve(target_symbols), "ncbi_gene"
            )
            if gene_ncbi_ids:
                disgenet_docs = await _safe_fetch(
                    self._disgenet.fetch(gene_ncbi_ids, preferred_name, chembl_id), "disgenet"
                )
                all_docs.extend(disgenet_docs)

        logger.info("Fetched %d raw evidence docs for %s", len(all_docs), preferred_name)

        # Step 4: normalize the structured-fact subset into a deduplicated graph.
        # (PubMed contributes prose only -- see architecture §3.3 -- so it must
        # not be part of this call or it would need graph-side handling too.)
        graph = self._normalize_to_graph(preferred_name, norm, all_docs)

        # Step 5: literature is fetched after the graph is built and is never
        # written to it -- it is vector-only evidence (architecture §5.1).
        if fetch_literature:
            pubmed_docs = await _safe_fetch(
                self._pubmed.search_and_fetch(preferred_name, chembl_id, max_results=20),
                "pubmed",
            )
            all_docs.extend(pubmed_docs)

        for doc in all_docs:
            assign_doc_id(doc)

        return graph, norm, all_docs

    # ------------------------------------------------------------------
    # Normalization: EvidenceDocument[] -> entities + edges
    # ------------------------------------------------------------------

    @staticmethod
    def _drug_id(norm: NormalizedDrug) -> str:
        return f"DRUG:{norm.chembl_id or norm.pubchem_cid or norm.preferred_name or norm.query}"

    @staticmethod
    def _target_id(doc: EvidenceDocument) -> str | None:
        if doc.target_ensembl_id:
            return f"TARGET:{doc.target_ensembl_id}"
        if doc.target_symbol:
            return f"TARGET:{doc.target_symbol}"
        return None

    @staticmethod
    def _disease_id(doc: EvidenceDocument) -> str | None:
        if doc.disease_id:
            return f"DISEASE:{doc.disease_id}"
        if doc.disease_name:
            return f"DISEASE:{doc.disease_name}"
        return None

    def _normalize_to_graph(
        self, drug_name: str, norm: NormalizedDrug, docs: list[EvidenceDocument]
    ) -> KnowledgeGraph:
        graph = KnowledgeGraph()

        drug_id = self._drug_id(norm)
        graph.add_entity(
            Entity(
                id=drug_id,
                type=EntityType.DRUG,
                label=drug_name,
                attrs={
                    "chembl_id": norm.chembl_id,
                    "pubchem_cid": norm.pubchem_cid,
                    "inchi_key": norm.inchi_key,
                    "synonyms": norm.synonyms[:5],
                },
            )
        )

        for doc in docs:
            target_id = self._target_id(doc)
            pathway_id = None
            disease_id = self._disease_id(doc)

            if doc.metadata.get("pathway_id"):
                pathway_id = f"PATHWAY:{doc.metadata['pathway_id']}"
                graph.add_entity(
                    Entity(
                        id=pathway_id,
                        type=EntityType.PATHWAY,
                        label=doc.metadata.get("pathway_name") or pathway_id,
                        attrs={"reactome_id": doc.metadata["pathway_id"]},
                    )
                )

            if target_id:
                graph.add_entity(
                    Entity(
                        id=target_id,
                        type=EntityType.TARGET,
                        label=doc.target_symbol or doc.target_ensembl_id or target_id,
                        attrs={
                            "ensembl_id": doc.target_ensembl_id,
                            "ncbi_gene_id": doc.target_ncbi_gene_id,
                        },
                    )
                )

            if disease_id:
                graph.add_entity(
                    Entity(
                        id=disease_id,
                        type=EntityType.DISEASE,
                        label=doc.disease_name or disease_id,
                        attrs={"disease_ontology_id": doc.disease_id},
                    )
                )

            # -- Edge: Drug -> Target (ChEMBL/OpenTargets mechanism-of-action, DGIdb interactions) --
            is_drug_target_evidence = (
                doc.source in (EvidenceSource.CHEMBL, EvidenceSource.OPENTARGETS)
                and doc.evidence_type == EvidenceType.MECHANISM_OF_ACTION
            ) or doc.source == EvidenceSource.DGIDB
            if target_id and is_drug_target_evidence:
                relationship = self._infer_drug_target_relationship(doc)
                graph.add_edge(
                    GraphEdge(
                        source_id=drug_id,
                        target_id=target_id,
                        relationship=relationship,
                        source_api=doc.source.value,
                        evidence_snippet=doc.text,
                        pmid=doc.citation.pmid,
                        score=doc.score,
                        normalized_score=self._normalize_score(doc),
                    )
                )

            # -- Edge: Target -> Pathway --
            if target_id and pathway_id:
                graph.add_edge(
                    GraphEdge(
                        source_id=target_id,
                        target_id=pathway_id,
                        relationship=EdgeType.PARTICIPATES_IN,
                        source_api=doc.source.value,
                        evidence_snippet=doc.text,
                    )
                )

            # -- Edge: Target -> Disease (PharmGKB clinical annotations and DisGeNET
            # gene-disease associations both name a gene and a disease in one record) --
            if target_id and disease_id and doc.source in (
                EvidenceSource.PHARMGKB,
                EvidenceSource.DISGENET,
            ):
                graph.add_edge(
                    GraphEdge(
                        source_id=target_id,
                        target_id=disease_id,
                        relationship=EdgeType.ASSOCIATED_WITH,
                        source_api=doc.source.value,
                        evidence_snippet=doc.text,
                        pmid=doc.citation.pmid,
                        score=doc.score,
                        normalized_score=self._normalize_score(doc),
                    )
                )

            # -- Edge: Drug -> Disease (direct clinical-trial signal) --
            if disease_id and doc.evidence_type == EvidenceType.CLINICAL_TRIAL:
                graph.add_edge(
                    GraphEdge(
                        source_id=drug_id,
                        target_id=disease_id,
                        relationship=EdgeType.INDICATED_FOR,
                        source_api=doc.source.value,
                        evidence_snippet=doc.text,
                        pmid=doc.citation.pmid,
                        score=doc.score,
                        normalized_score=self._normalize_score(doc),
                    )
                )

        return graph

    @staticmethod
    def _normalize_score(doc: EvidenceDocument) -> float | None:
        """Rescale a source's raw ``doc.score`` onto a comparable [0, 1] range.

        Sources report confidence on incompatible scales: OpenTargets
        (clinical-phase-derived) and DisGeNET already publish 0-1 scores;
        DGIdb's ``interactionScore`` is an unbounded specificity metric with
        no fixed ceiling. ChEMBL/PharmGKB/Reactome edges carry no numeric
        score at all -- ``None`` is returned rather than fabricating a
        confidence value, so path-ranking logic can distinguish "no
        evidence-strength signal" from "weak signal".
        """
        if doc.score is None:
            return None
        if doc.source == EvidenceSource.DGIDB:
            # Saturating transform (score / (score + 1)) maps any
            # non-negative score onto (0, 1) without needing a global
            # min/max over the batch, so it stays stable across runs.
            return doc.score / (doc.score + 1.0) if doc.score >= 0 else 0.0
        # OpenTargets / DisGeNET already report 0-1; clamp defensively.
        return max(0.0, min(1.0, doc.score))

    @staticmethod
    def _infer_drug_target_relationship(doc: EvidenceDocument) -> EdgeType:
        if doc.source in (EvidenceSource.CHEMBL, EvidenceSource.OPENTARGETS):
            return coerce_edge_type(doc.metadata.get("action_type"))
        if doc.source == EvidenceSource.DGIDB:
            types = doc.metadata.get("interaction_types") or []
            return coerce_edge_type(types[0] if types else None)
        return EdgeType.INTERACTS_WITH

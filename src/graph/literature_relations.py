"""Literature relation layer (sbd/feature-literature-relation-layer): PubTator3 treat/cause counts into the graph.

Runs at ingestion, after ``GraphBuilder.build`` and before the Neo4j write and chunk preparation. It adds:

* ``Drug -[TREATS {source_api: 'pubtator3'}]-> Disease`` for the drug's most-published treat relations, with the
  publication count, the adverse (``cause``) count for the same disease, and up to N evidence articles (PMID + sentence);
* ``Drug -[CAUSES {source_api: 'pubtator3'}]-> Disease`` for cause relations of kept diseases, and for frequent adverse
  effects outside the treat set (so the funnel can demote them);
* Disease nodes for diseases the curated sources never linked.

Disease mapping, strictest first, so a name collision can never merge two different diseases:
  1. an existing graph disease whose stored MeSH ids contain PubTator's MeSH id;
  2. ``DiseaseResolver`` by name, accepted only if the resolved concept's MeSH cross-references contain that MeSH id;
  3. otherwise a ``DISEASE:MESH_Dxxxxxx`` node labelled with PubTator's name.

Evidence PMIDs go on the edge (``pmids``); the existing cited-PMID fetch in ``prepare_chunks`` then pulls those abstracts
into the vector store, tagged with the disease, so the judge sees real text for these candidates.
"""

from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass, field

from src.config.settings import Settings
from src.data.disease_resolver import DiseaseResolver
from src.data.normalizer import NormalizedDrug
from src.data.pubtator import PubTatorClient, Relation, entity_name
from src.graph.builder import KnowledgeGraph
from src.schemas.graph import EdgeType, Entity, EntityType, GraphEdge

logger = logging.getLogger(__name__)

SOURCE_API = "pubtator3"
EVIDENCE_TYPE = "literature_mined"
# Entities PubTator types as Disease that are outcomes or study artefacts, not diseases a drug can treat.
_NOT_A_DISEASE = {"@DISEASE_Death", "@DISEASE_Disease_Progression", "@DISEASE_Drug_Related_Side_Effects_and_Adverse_Reactions",
                  "@DISEASE_Disease_Models_Animal", "@DISEASE_Body_Weight", "@DISEASE_Weight_Loss"}


@dataclass
class LitRelAudit:
    chemical_id: str | None = None
    treat_total: int = 0
    cause_total: int = 0
    treat_kept: int = 0
    cause_written: int = 0
    mapped_existing: int = 0
    mapped_resolver: int = 0
    mapped_mesh_node: int = 0
    no_mesh: int = 0
    evidence_pairs: int = 0
    evidence_pmids: int = 0
    skipped_not_disease: list[str] = field(default_factory=list)

    def render(self) -> str:
        return (
            f"Literature relation layer (PubTator3, chemical {self.chemical_id}): treat relations {self.treat_total}, "
            f"kept {self.treat_kept}; cause relations {self.cause_total}, CAUSES edges written {self.cause_written}.\n"
            f"  disease mapping: existing node {self.mapped_existing}, resolver (MeSH-confirmed) {self.mapped_resolver}, "
            f"new MeSH node {self.mapped_mesh_node}, no MeSH id {self.no_mesh}\n"
            f"  evidence: {self.evidence_pairs} pairs, {self.evidence_pmids} PMIDs attached; "
            f"skipped non-diseases: {self.skipped_not_disease or 'none'}"
        )


def _strength(publications: int) -> float:
    """Publication count on a 0-1 scale (log10; 1000+ articles = 1.0). Display and normalized_score only."""
    return min(1.0, math.log10(1 + publications) / 3.0)


async def _map_diseases(
    settings: Settings, graph: KnowledgeGraph, pt: PubTatorClient, entities: list[str], audit: LitRelAudit
) -> dict[str, tuple[str, str, str | None]]:
    """PubTator disease entity -> (graph node id, label, MeSH id)."""
    by_mesh: dict[str, str] = {}
    for e in graph.entities_by_type(EntityType.DISEASE):
        for m in e.attrs.get("mesh_ids") or []:
            by_mesh.setdefault(m, e.id)

    mesh_of: dict[str, str | None] = {}
    for ent in entities:  # sequential: the client serialises requests for the rate limit anyway
        mesh_of[ent] = await pt.mesh_for(ent)

    out: dict[str, tuple[str, str, str | None]] = {}
    to_resolve: list[str] = []
    for ent in entities:
        mesh = mesh_of[ent]
        if mesh and mesh in by_mesh:
            node_id = by_mesh[mesh]
            out[ent] = (node_id, graph.entities[node_id].label, mesh)
            audit.mapped_existing += 1
        else:
            to_resolve.append(ent)

    resolved = {}
    if to_resolve:
        try:
            resolved = await DiseaseResolver(settings).resolve_many([(None, entity_name(e)) for e in to_resolve])
        except Exception:
            logger.exception("Disease resolution failed for PubTator diseases; falling back to MeSH nodes")
    for ent in to_resolve:
        mesh = mesh_of[ent]
        r = resolved.get((None, entity_name(ent)))
        if r is not None and mesh and mesh in r.mesh_ids:
            node_id = f"DISEASE:{r.canonical_id}"
            if node_id not in graph.entities:
                graph.add_entity(Entity(id=node_id, type=EntityType.DISEASE, label=r.label, attrs={
                    "disease_ontology_id": r.canonical_id, "canonical": True, "mesh_ids": r.mesh_ids,
                    "umls_cuis": r.umls_cuis, "ancestors": r.ancestors, "source_ids": [SOURCE_API],
                }))
            out[ent] = (node_id, graph.entities[node_id].label, mesh)
            by_mesh.setdefault(mesh, node_id)
            audit.mapped_resolver += 1
            continue
        if mesh:
            node_id = f"DISEASE:{mesh.replace(':', '_')}"
            audit.mapped_mesh_node += 1
        else:
            node_id = f"DISEASE:PUBTATOR_{ent.removeprefix('@DISEASE_')}"
            audit.no_mesh += 1
        if node_id not in graph.entities:
            graph.add_entity(Entity(id=node_id, type=EntityType.DISEASE, label=entity_name(ent), attrs={
                "mesh_ids": [mesh] if mesh else [], "canonical": False, "source_ids": [SOURCE_API],
            }))
        out[ent] = (node_id, graph.entities[node_id].label, mesh)
    return out


async def build_literature_relations(
    settings: Settings, graph: KnowledgeGraph, norm: NormalizedDrug, drug_id: str
) -> LitRelAudit:
    audit = LitRelAudit()
    names = [n for n in (norm.preferred_name, norm.query) if n]
    async with PubTatorClient() as pt:
        chem = None
        for n in names:
            hit = await pt.resolve_entity(n.lower(), "chemical")
            if hit and (hit.get("name") or "").lower() == n.lower():
                chem = hit
                break
            chem = chem or hit
        if not chem:
            logger.warning("PubTator: no chemical entity for %s; skipping the literature relation layer", names)
            return audit
        chem_id = chem["_id"]
        audit.chemical_id = chem_id

        treat = await pt.relations(chem_id, "treat")
        cause = await pt.relations(chem_id, "cause")
        audit.treat_total, audit.cause_total = len(treat), len(cause)
        cause_by = {r.disease_entity: r.publications for r in cause}

        kept: list[Relation] = []
        for r in treat:
            if r.disease_entity in _NOT_A_DISEASE:
                audit.skipped_not_disease.append(entity_name(r.disease_entity))
                continue
            if r.publications < settings.pubtator_min_publications:
                break
            kept.append(r)
            if len(kept) >= settings.pubtator_max_diseases:
                break
        audit.treat_kept = len(kept)
        kept_ents = {r.disease_entity for r in kept}
        extra_cause = [r for r in cause if r.disease_entity not in kept_ents and r.disease_entity not in _NOT_A_DISEASE
                       and r.publications >= settings.pubtator_min_cause_publications]

        mapping = await _map_diseases(settings, graph, pt, [r.disease_entity for r in kept + extra_cause], audit)

        evid: dict[str, list] = {}
        for r in kept[: settings.pubtator_evidence_diseases]:
            evid[r.disease_entity] = await pt.evidence(chem_id, r.disease_entity, "treat", settings.pubtator_evidence_per_disease)
        audit.evidence_pairs = sum(1 for v in evid.values() if v)
        audit.evidence_pmids = len({s.pmid for v in evid.values() for s in v})

    for r in kept:
        node_id, _label, _mesh = mapping[r.disease_entity]
        ev = evid.get(r.disease_entity, [])
        n_cause = cause_by.get(r.disease_entity, 0)
        graph.add_edge(GraphEdge(
            source_id=drug_id, target_id=node_id, relationship=EdgeType.TREATS, source_api=SOURCE_API,
            evidence_snippet=ev[0].sentence if ev else None, pmid=ev[0].pmid if ev else None,
            score=float(n_cause), normalized_score=_strength(r.publications), evidence_type=EVIDENCE_TYPE,
            pmids=[s.pmid for s in ev], quotes=[s.sentence for s in ev], polarity="positive",
            support_count=r.publications,
        ))
        if n_cause >= settings.pubtator_min_publications:
            graph.add_edge(GraphEdge(
                source_id=drug_id, target_id=node_id, relationship=EdgeType.CAUSES, source_api=SOURCE_API,
                score=float(r.publications), normalized_score=_strength(n_cause), evidence_type=EVIDENCE_TYPE,
                polarity="negative", support_count=n_cause,
            ))
            audit.cause_written += 1
    for r in extra_cause:
        node_id, _label, _mesh = mapping[r.disease_entity]
        graph.add_edge(GraphEdge(
            source_id=drug_id, target_id=node_id, relationship=EdgeType.CAUSES, source_api=SOURCE_API,
            score=0.0, normalized_score=_strength(r.publications), evidence_type=EVIDENCE_TYPE,
            polarity="negative", support_count=r.publications,
        ))
        audit.cause_written += 1
    return audit


def run_sync(settings: Settings, graph: KnowledgeGraph, norm: NormalizedDrug, drug_id: str) -> LitRelAudit:
    return asyncio.run(build_literature_relations(settings, graph, norm, drug_id))

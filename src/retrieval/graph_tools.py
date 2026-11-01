"""Graph-side retrieval tools: Overview + ProposePaths (agent-architecture.md §2, §4).

Deterministic Cypher, no LLM involved -- mirrors ``get_drug_overview`` and
``find_candidate_paths`` from hybrid-graphrag-architecture.md §7.1. Uses the
same sync ``neo4j`` driver pattern as ``src/graph/neo4j_writer.py``; the
retrieval pipeline (``src/agents/pipeline.py``) runs these in a thread since
the rest of the pipeline is async.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

from neo4j import GraphDatabase

from src.config.settings import Settings
from src.schemas.graph import EdgeType as GraphEdgeType

logger = logging.getLogger(__name__)

# Relationship names actually written by the builder (schemas/graph.py
# EdgeType, upper-cased -- see neo4j_writer.py). edge_exists() interpolates
# the relationship name into Cypher (Neo4j doesn't allow parameterized
# relationship types), so it is validated against this fixed set first --
# the string ultimately comes from a graph_edge_id the LLM echoed back, and
# must not be trusted blindly even though it's drawn from a closed vocabulary.
_KNOWN_RELATIONSHIPS = frozenset(t.value.upper() for t in GraphEdgeType)

# Relationship names used directly in Cypher below.
_ASSOCIATED_WITH = "ASSOCIATED_WITH"
_PARTICIPATES_IN = "PARTICIPATES_IN"
_INDICATED_FOR = "INDICATED_FOR"


@dataclass
class DrugOverview:
    drug_id: str
    in_graph: bool
    drug_label: str | None = None
    n_targets: int = 0
    n_reachable_diseases: int = 0
    n_pathways: int = 0
    n_known_indications: int = 0


@dataclass
class EdgeRef:
    """One graph edge along a candidate path, with a synthetic checkable id."""

    relationship: str
    source_api: str | None
    normalized_score: float | None
    pmid: str | None

    def edge_id(self, source_id: str, target_id: str) -> str:
        return f"{source_id}|{self.relationship}|{target_id}|{self.source_api or ''}"


@dataclass
class KnownIndication:
    """A direct Drug -INDICATED_FOR-> Disease edge (the other half of the graph's
    drug->disease coverage, alongside the Target-mediated ``RankedPath`` below)."""

    drug_id: str
    disease_id: str
    disease_label: str
    source_api: str | None
    normalized_score: float | None
    pmid: str | None

    def edge_id(self) -> str:
        return f"{self.drug_id}|{_INDICATED_FOR}|{self.disease_id}|{self.source_api or ''}"


@dataclass
class RankedPath:
    """A candidate Drug -> Target -> (Pathway) -> Disease path (architecture §7.1/§7.3)."""

    drug_id: str
    target_id: str
    target_label: str
    disease_id: str
    disease_label: str
    dt_edges: list[EdgeRef]
    td_edges: list[EdgeRef]
    pathway_id: str | None = None
    pathway_label: str | None = None
    pathway_labels: list[str] = field(default_factory=list)
    disease_degree: int = 0
    path_score: float = 0.0
    evidence: list = field(default_factory=list)  # list[src.vector.store.SearchResult]

    def all_edge_ids(self) -> list[str]:
        ids = [e.edge_id(self.drug_id, self.target_id) for e in self.dt_edges]
        ids += [e.edge_id(self.target_id, self.disease_id) for e in self.td_edges]
        return ids


def _path_score(dt_edges: list[EdgeRef], td_edges: list[EdgeRef], disease_degree: int) -> float:
    """Architecture doc §7.3 ranking rule.

    geometric_mean(normalized_score of each scored edge)
        * (1 + 0.1 * number of distinct sources on the path)
        / log(2 + degree of the disease node)

    Unscored edges are neutral -- excluded from the geometric mean rather than
    counted as zero. If no edge on the path carries a score at all, the mean
    falls back to a neutral 0.5 so the path isn't dropped outright.
    """
    all_edges = dt_edges + td_edges
    scored = [e.normalized_score for e in all_edges if e.normalized_score is not None]
    if scored:
        product = 1.0
        for s in scored:
            product *= max(s, 1e-6)
        geo_mean = product ** (1.0 / len(scored))
    else:
        geo_mean = 0.5

    distinct_sources = len({e.source_api for e in all_edges if e.source_api})
    bonus = 1 + 0.1 * distinct_sources
    penalty = math.log(2 + max(disease_degree, 0))
    return (geo_mean * bonus) / penalty if penalty > 0 else geo_mean * bonus


class Neo4jGraphReader:
    """Read-only Neo4j access for the retrieval pipeline."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()
        if not (self._settings.neo4j_uri and self._settings.neo4j_username and self._settings.neo4j_password):
            raise RuntimeError(
                "Neo4j connection is not configured -- set NEO4J_URI, NEO4J_USERNAME, "
                "and NEO4J_PASSWORD in .env"
            )
        self._driver = GraphDatabase.driver(
            self._settings.neo4j_uri,
            auth=(self._settings.neo4j_username, self._settings.neo4j_password),
        )

    def close(self) -> None:
        self._driver.close()

    def __enter__(self) -> "Neo4jGraphReader":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Drug resolution (by name, against what ingestion already wrote)
    # ------------------------------------------------------------------

    def resolve_drug(self, name: str) -> dict | None:
        """Look up an already-ingested ``Drug`` node by label or synonym.

        Ingestion (``src/graph/push_hybrid.py``) already resolved the drug
        name to ``chembl_id``/``pubchem_cid``/``preferred_name``/``synonyms``
        via live PubChem+ChEMBL calls and wrote them onto the node. Retrieval
        has no business re-running those API calls on every run just to
        recompute the same ``drug_id`` -- that only belongs to ingestion. This
        is a pure graph read; ``run_retrieval_pipeline`` falls back to the
        live normalizer only if this returns ``None`` (drug never ingested).
        """
        query = """
        MATCH (d:Drug)
        WHERE toLower(d.label) = toLower($name)
           OR toLower($name) IN [s IN coalesce(d.synonyms, []) | toLower(s)]
        RETURN d.id AS id, d.label AS label, d.chembl_id AS chembl_id,
               d.pubchem_cid AS pubchem_cid, d.inchi_key AS inchi_key,
               coalesce(d.synonyms, []) AS synonyms
        LIMIT 1
        """
        with self._driver.session(database=self._settings.neo4j_database) as session:
            record = session.run(query, name=name).single()
        return dict(record) if record else None

    # ------------------------------------------------------------------
    # Overview
    # ------------------------------------------------------------------

    def get_drug_overview(self, drug_id: str) -> DrugOverview:
        query = """
        MATCH (d:Drug {id: $drug_id})
        OPTIONAL MATCH (d)-[dt]->(t:Target)
        OPTIONAL MATCH (t)-[:ASSOCIATED_WITH]->(dis:Disease)
        OPTIONAL MATCH (t)-[:PARTICIPATES_IN]->(pw:Pathway)
        OPTIONAL MATCH (d)-[:INDICATED_FOR]->(known:Disease)
        RETURN d.label AS drug_label,
               count(DISTINCT t) AS n_targets,
               count(DISTINCT dis) AS n_reachable_diseases,
               count(DISTINCT pw) AS n_pathways,
               count(DISTINCT known) AS n_known_indications
        """
        with self._driver.session(database=self._settings.neo4j_database) as session:
            record = session.run(query, drug_id=drug_id).single()

        if record is None or record["drug_label"] is None and record["n_targets"] == 0:
            # Either the drug node doesn't exist, or it exists with no edges at
            # all -- distinguish the two with a cheap existence check.
            exists = self._node_exists(drug_id)
            if not exists:
                return DrugOverview(drug_id=drug_id, in_graph=False)

        with self._driver.session(database=self._settings.neo4j_database) as session:
            label_rec = session.run(
                "MATCH (d:Drug {id: $drug_id}) RETURN d.label AS label", drug_id=drug_id
            ).single()
        drug_label = label_rec["label"] if label_rec else None

        return DrugOverview(
            drug_id=drug_id,
            in_graph=True,
            drug_label=drug_label,
            n_targets=record["n_targets"] if record else 0,
            n_reachable_diseases=record["n_reachable_diseases"] if record else 0,
            n_pathways=record["n_pathways"] if record else 0,
            n_known_indications=record["n_known_indications"] if record else 0,
        )

    def _node_exists(self, entity_id: str) -> bool:
        with self._driver.session(database=self._settings.neo4j_database) as session:
            rec = session.run(
                "MATCH (n {id: $id}) RETURN count(n) AS c", id=entity_id
            ).single()
        return bool(rec and rec["c"] > 0)

    # ------------------------------------------------------------------
    # Known indications (direct Drug -INDICATED_FOR-> Disease edges)
    # ------------------------------------------------------------------

    def get_known_indications(self, drug_id: str) -> list["KnownIndication"]:
        """Direct Drug -INDICATED_FOR-> Disease edges (OpenTargets known drugs).

        Previously only counted (``DrugOverview.n_known_indications``) and
        never surfaced -- the graph captures drug->disease two ways (this
        direct edge, and the 2-hop Drug->Target->Disease path from
        ``find_candidate_paths``) and the agent should see both. Fed into the
        agent's context like any other graph evidence; still a real signal
        the model could lean on too heavily relative to CTD, which is the
        same underlying fact (see architecture doc §8.1's "Arm C vs Arm D"
        framing) -- the prompt labels this section explicitly so the model
        (and SelfCheck's verification) can tell it apart from a mechanistic
        path.
        """
        query = """
        MATCH (d:Drug {id: $drug_id})-[r:INDICATED_FOR]->(dis:Disease)
        RETURN dis.id AS disease_id, dis.label AS disease_label,
               r.source_api AS source_api, r.normalized_score AS score, r.pmid AS pmid
        """
        with self._driver.session(database=self._settings.neo4j_database) as session:
            records = session.run(query, drug_id=drug_id).data()

        return [
            KnownIndication(
                drug_id=drug_id,
                disease_id=rec["disease_id"],
                disease_label=rec["disease_label"],
                source_api=rec["source_api"],
                normalized_score=rec["score"],
                pmid=rec["pmid"],
            )
            for rec in records
        ]

    # ------------------------------------------------------------------
    # ProposePaths
    # ------------------------------------------------------------------

    def find_candidate_paths(self, drug_id: str, *, limit: int = 50) -> list[RankedPath]:
        """Rank Drug -> Target -> (Pathway) -> Disease paths (architecture §7.1/§7.3).

        This is the *mechanistic* half of the graph's drug->disease coverage;
        ``get_known_indications`` above is the direct half. This query only
        traverses through a ``Target`` node, so it never returns an
        ``INDICATED_FOR`` edge -- those are fetched separately and labeled
        distinctly in the agent's context (``src/agents/pipeline.py``) so the
        model can tell "the graph says this is already a known indication"
        apart from "I derived this from a target/pathway mechanism".
        """
        query = """
        MATCH (d:Drug {id: $drug_id})-[dt]->(t:Target)-[td:ASSOCIATED_WITH]->(dis:Disease)
        OPTIONAL MATCH (t)-[:PARTICIPATES_IN]->(pw:Pathway)
        WITH t, dis,
             collect(DISTINCT {rel: type(dt), source: dt.source_api,
                                score: dt.normalized_score, pmid: dt.pmid}) AS dt_edges,
             collect(DISTINCT {rel: type(td), source: td.source_api,
                                score: td.normalized_score, pmid: td.pmid}) AS td_edges,
             head(collect(DISTINCT pw.id)) AS pathway_id,
             head(collect(DISTINCT pw.label)) AS pathway_label
        RETURN t.id AS target_id, t.label AS target_label,
               dis.id AS disease_id, dis.label AS disease_label,
               dt_edges, td_edges, pathway_id, pathway_label,
               COUNT { (dis)--() } AS disease_degree
        LIMIT $limit
        """
        with self._driver.session(database=self._settings.neo4j_database) as session:
            records = session.run(query, drug_id=drug_id, limit=limit).data()

        paths: list[RankedPath] = []
        for rec in records:
            dt_edges = [
                EdgeRef(relationship=e["rel"], source_api=e["source"], normalized_score=e["score"], pmid=e["pmid"])
                for e in rec["dt_edges"]
                if e["rel"]
            ]
            td_edges = [
                EdgeRef(relationship=e["rel"], source_api=e["source"], normalized_score=e["score"], pmid=e["pmid"])
                for e in rec["td_edges"]
                if e["rel"]
            ]
            score = _path_score(dt_edges, td_edges, rec["disease_degree"])
            paths.append(
                RankedPath(
                    drug_id=drug_id,
                    target_id=rec["target_id"],
                    target_label=rec["target_label"],
                    disease_id=rec["disease_id"],
                    disease_label=rec["disease_label"],
                    dt_edges=dt_edges,
                    td_edges=td_edges,
                    pathway_id=rec["pathway_id"],
                    pathway_label=rec["pathway_label"],
                    disease_degree=rec["disease_degree"],
                    path_score=score,
                )
            )

        paths.sort(key=lambda p: p.path_score, reverse=True)
        logger.info("find_candidate_paths(%s) -> %d paths", drug_id, len(paths))
        return paths

    def find_inhibition_paths(
        self, drug_id: str, disease_ids: list[str], disease_names: list[str]
    ) -> list[RankedPath]:
        """Drug -INHIBITS-> Target -ASSOCIATED_WITH-> Disease paths for specific diseases.

        Used to check each answer the agent proposed against the strict
        inhibition mechanism. Diseases are matched by graph id or
        case-insensitive label, since the model's ``disease_id`` is optional.
        """
        query = """
        MATCH (d:Drug {id: $drug_id})-[dt:INHIBITS]->(t:Target)-[td:ASSOCIATED_WITH]->(dis:Disease)
        WHERE dis.id IN $disease_ids OR toLower(dis.label) IN $disease_names
        OPTIONAL MATCH (t)-[:PARTICIPATES_IN]->(pw:Pathway)
        WITH t, dis, collect(DISTINCT pw.label)[..5] AS pathway_labels,
             collect(DISTINCT {rel: type(dt), source: dt.source_api,
                                score: dt.normalized_score, pmid: dt.pmid}) AS dt_edges,
             collect(DISTINCT {rel: type(td), source: td.source_api,
                                score: td.normalized_score, pmid: td.pmid}) AS td_edges
        RETURN t.id AS target_id, t.label AS target_label,
               dis.id AS disease_id, dis.label AS disease_label,
               dt_edges, td_edges, pathway_labels, COUNT { (dis)--() } AS disease_degree
        """
        with self._driver.session(database=self._settings.neo4j_database) as session:
            records = session.run(
                query,
                drug_id=drug_id,
                disease_ids=disease_ids,
                disease_names=[n.lower() for n in disease_names],
            ).data()

        paths: list[RankedPath] = []
        for rec in records:
            dt_edges = [
                EdgeRef(relationship=e["rel"], source_api=e["source"], normalized_score=e["score"], pmid=e["pmid"])
                for e in rec["dt_edges"]
            ]
            td_edges = [
                EdgeRef(relationship=e["rel"], source_api=e["source"], normalized_score=e["score"], pmid=e["pmid"])
                for e in rec["td_edges"]
            ]
            paths.append(
                RankedPath(
                    drug_id=drug_id,
                    target_id=rec["target_id"],
                    target_label=rec["target_label"],
                    disease_id=rec["disease_id"],
                    disease_label=rec["disease_label"],
                    dt_edges=dt_edges,
                    td_edges=td_edges,
                    pathway_labels=[p for p in rec["pathway_labels"] if p],
                    disease_degree=rec["disease_degree"],
                    path_score=_path_score(dt_edges, td_edges, rec["disease_degree"]),
                )
            )
        paths.sort(key=lambda p: p.path_score, reverse=True)
        logger.info("find_inhibition_paths(%s) -> %d paths", drug_id, len(paths))
        return paths

    # ------------------------------------------------------------------
    # SelfCheck: edge existence
    # ------------------------------------------------------------------

    def edge_exists(self, source_id: str, relationship: str, target_id: str, source_api: str | None) -> bool:
        """Re-check that a ``graph_edge_id`` the model cited still resolves (architecture §7.4)."""
        if relationship not in _KNOWN_RELATIONSHIPS:
            return False
        query = f"""
        MATCH (a {{id: $source_id}})-[r:`{relationship}`]->(b {{id: $target_id}})
        WHERE $source_api IS NULL OR r.source_api = $source_api
        RETURN count(r) AS c
        """
        with self._driver.session(database=self._settings.neo4j_database) as session:
            rec = session.run(
                query, source_id=source_id, target_id=target_id, source_api=source_api
            ).single()
        return bool(rec and rec["c"] > 0)

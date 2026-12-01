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
import re
from dataclasses import dataclass, field


from src.config.settings import Settings
from src.schemas.graph import EdgeType as GraphEdgeType
from src.graph.neo4j_connect import make_driver

logger = logging.getLogger(__name__)

# Relationship names actually written by the builder (schemas/graph.py
# EdgeType, upper-cased -- see neo4j_writer.py). edge_exists() interpolates
# the relationship name into Cypher (Neo4j doesn't allow parameterized
# relationship types), so it is validated against this fixed set first --
# the string ultimately comes from a graph_edge_id the LLM echoed back, and
# must not be trusted blindly even though it's drawn from a closed vocabulary.
_KNOWN_RELATIONSHIPS = frozenset(t.value.upper() for t in GraphEdgeType)

# PharmGKB clinical annotations end with "(level 3 Toxicity)" / "(level 2A Efficacy)" etc.
_PGKB_CATEGORY_RE = re.compile(r"\(level [^)]*?\s([A-Za-z]+)\)")


def pgkb_category(snippet: str | None) -> str | None:
    """Annotation category (Toxicity, Efficacy, Dosage, ...) from a PharmGKB edge's evidence snippet, or None."""
    m = _PGKB_CATEGORY_RE.search(snippet or "")
    return m.group(1) if m else None


def _unique(items) -> list:
    seen: set = set()
    out = []
    for x in items:
        if x is not None and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def aggregate_mechanism_rows(rows: list[dict]) -> dict[str, dict]:
    """Fold per-(target, gene-disease edge) rows into one mechanism record per disease.

    A disease whose every PharmGKB gene-disease edge is a Toxicity annotation is ``toxicity``-only: those edges
    describe how a variant changes an adverse reaction to the drug, not a mechanism by which the drug helps,
    so they are removed from the mechanism record and returned as ``tox_edges``. Diseases with any Efficacy
    annotation (or an unreadable category) are left untouched, and edges from other sources always stay.
    """
    by: dict[str, dict] = {}
    for r in rows:
        by.setdefault(r["id"], {"label": r["label"], "rows": []})["rows"].append(r)
    out: dict[str, dict] = {}
    for disease_id, rec in by.items():
        pg = [r for r in rec["rows"] if r.get("gd_source") == "pharmgkb"]
        tox_only = bool(pg) and all(pgkb_category(r.get("snippet")) == "Toxicity" for r in pg)
        keep = [r for r in rec["rows"] if not (tox_only and r.get("gd_source") == "pharmgkb")]
        mech = None
        if keep:
            mech = {
                "targets": _unique(r["target"] for r in keep),
                "dt_edges": _unique(r["dt_edge"] for r in keep),
                "td_edges": _unique(r["td_edge"] for r in keep),
                "gd_sources": _unique(r.get("gd_source") for r in keep),
            }
        out[disease_id] = {
            "label": rec["label"],
            "mech": mech,
            "toxicity": tox_only,
            "tox_edges": _unique(r["td_edge"] for r in pg) if tox_only else [],
        }
    return out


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
class ConceptNeighbor:
    """A ``SIMILAR_TO`` neighbour of a disease (inferred from names; sbd/feature-concept-clustering)."""

    id: str
    label: str
    score: float
    shared_ancestors: list[str] = field(default_factory=list)


@dataclass
class ConceptFamily:
    """Parents and children of a disease via ``SUBCLASS_OF`` as ``(id, label)`` pairs."""

    parents: list[tuple[str, str]] = field(default_factory=list)
    children: list[tuple[str, str]] = field(default_factory=list)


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
    supporting_targets: list[str] = field(default_factory=list)  # all targets reaching this disease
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
        self._driver = make_driver(self._settings.neo4j_uri, self._settings.neo4j_username, self._settings.neo4j_password)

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

        n_known = 0 if self._settings.mask_known_indications else (
            record["n_known_indications"] if record else 0
        )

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
            n_known_indications=n_known,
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

        Returns ``[]`` when ``Settings.mask_known_indications`` is on (sbd/feature-indication-masking):
        the labels are withheld so the run measures prediction rather than label recovery.
        """
        if self._settings.mask_known_indications:
            return []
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
        """
        # No LIMIT in Cypher: truncating before the Python ranking kept an arbitrary
        # slice of (target, disease) rows. Rank everything, collapse to one path per
        # disease, and only then truncate to ``limit``.
        with self._driver.session(database=self._settings.neo4j_database) as session:
            records = session.run(query, drug_id=drug_id).data()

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

        # One path per disease (the best one), remembering every target that reaches it,
        # so a few promiscuous targets cannot fill the quota with the same disease.
        by_disease: dict[str, RankedPath] = {}
        for p in paths:
            best = by_disease.get(p.disease_id)
            if best is None:
                p.supporting_targets = [p.target_label]
                by_disease[p.disease_id] = p
            elif p.target_label not in best.supporting_targets:
                best.supporting_targets.append(p.target_label)
        collapsed = list(by_disease.values())[:limit]
        logger.info(
            "find_candidate_paths(%s) -> %d (target, disease) paths, %d diseases, %d kept",
            drug_id, len(paths), len(by_disease), len(collapsed),
        )
        return collapsed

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
    # Evaluation support: disease cross-references
    # ------------------------------------------------------------------

    def get_target_path_rows(self, drug_id: str, disease_ids: list[str] | None = None) -> list[dict]:
        """Every Drug -> Target -> Disease path for ``drug_id`` (sbd/feature-target-pathway).

        ``disease_ids`` limits the diseases; ``None`` returns paths to every disease reachable through a target.
        One row per (drug-target edge, target-disease edge).
        """
        query = """
        MATCH (d:Drug {id: $drug_id})-[dt]->(t:Target)-[td:ASSOCIATED_WITH]->(dis:Disease)
        WHERE $ids IS NULL OR dis.id IN $ids
        RETURN d.label AS drug_label, type(dt) AS dt_rel, dt.source_api AS dt_source,
               t.id AS target_id, t.label AS target_label,
               dis.id AS disease_id, dis.label AS disease_label,
               td.source_api AS td_source, td.evidence_snippet AS td_snippet
        """
        ids = [x for x in disease_ids if x] if disease_ids is not None else None
        if ids == []:
            return []
        with self._driver.session(database=self._settings.neo4j_database) as session:
            return session.run(query, drug_id=drug_id, ids=ids).data()

    def get_drug_disease_ids(self, drug_id: str) -> dict[str, str]:
        """Every disease linked to the drug by any path of length 1 or 2 (direct edge, or through one node): id -> label."""
        query = """
        MATCH (d:Drug {id: $drug_id})-[*1..2]->(dis:Disease)
        RETURN DISTINCT dis.id AS id, dis.label AS label
        """
        with self._driver.session(database=self._settings.neo4j_database) as session:
            return {r["id"]: r["label"] for r in session.run(query, drug_id=drug_id).data()}

    def get_disease_mesh_ids(self, disease_ids: list[str]) -> dict[str, set[str]]:
        """``Disease.id -> {MESH:Dxxxxxx}`` for canonicalized disease nodes (sbd/feature-disease-canonicalization)."""
        ids = [d for d in disease_ids if d]
        if not ids:
            return {}
        query = """
        MATCH (dis:Disease) WHERE dis.id IN $ids
        RETURN dis.id AS id, coalesce(dis.mesh_ids, []) AS mesh_ids
        """
        with self._driver.session(database=self._settings.neo4j_database) as session:
            records = session.run(query, ids=ids).data()
        return {r["id"]: set(r["mesh_ids"]) for r in records if r["mesh_ids"]}

    # ------------------------------------------------------------------
    # Retrieval funnel inputs (sbd/feature-retrieval-funnel)
    # ------------------------------------------------------------------

    def get_drug_disease_signals(self, drug_id: str) -> dict[str, dict]:
        """Everything the graph says about each disease for one drug, aggregated per disease in Cypher.

        Returns ``{disease_id: {"label", "known": [rows], "lit": [rows], "mech": row | None}}`` with
        known-indication rows, literature rows (``source_api = 'llm_extract'``), mined literature-count rows
        (``source_api = 'pubtator3'``, sbd/feature-literature-relation-layer) and the target-mediated
        aggregate. No ``LIMIT`` is applied before aggregation. Read-only; ignores the masking setting
        (the funnel applies masking itself).
        """
        known_q = """
        MATCH (d:Drug {id: $drug_id})-[k:INDICATED_FOR]->(dis:Disease)
        RETURN dis.id AS id, dis.label AS label, k.source_api AS source_api, k.normalized_score AS phase
        """
        lit_q = """
        MATCH (d:Drug {id: $drug_id})-[r {source_api: 'llm_extract'}]->(dis:Disease)
        RETURN dis.id AS id, dis.label AS label, type(r) AS rel, r.polarity AS polarity,
               r.evidence_strength AS strength, coalesce(r.pmids, []) AS pmids,
               coalesce(r.chunk_ids, []) AS chunk_ids, coalesce(r.quotes, []) AS quotes
        """
        mined_q = """
        MATCH (d:Drug {id: $drug_id})-[r {source_api: 'pubtator3'}]->(dis:Disease)
        RETURN dis.id AS id, dis.label AS label, type(r) AS rel, coalesce(r.publications, 0) AS publications,
               coalesce(r.counter_publications, 0) AS counter, coalesce(r.pmids, []) AS pmids,
               coalesce(r.quotes, []) AS quotes
        """
        mech_q = """
        MATCH (d:Drug {id: $drug_id})-[dt]->(t:Target)-[td:ASSOCIATED_WITH]->(dis:Disease)
        RETURN dis.id AS id, dis.label AS label, t.id AS target,
               d.id + '|' + type(dt) + '|' + t.id + '|' + coalesce(dt.source_api, '') AS dt_edge,
               t.id + '|ASSOCIATED_WITH|' + dis.id + '|' + coalesce(td.source_api, '') AS td_edge,
               td.source_api AS gd_source,
               CASE WHEN td.source_api = 'pharmgkb' THEN td.evidence_snippet END AS snippet
        """
        out: dict[str, dict] = {}

        def slot(row: dict) -> dict:
            return out.setdefault(
                row["id"], {"label": row["label"], "known": [], "lit": [], "mined": [], "mech": None, "toxicity": False,
                            "tox_edges": []}
            )

        with self._driver.session(database=self._settings.neo4j_database, default_access_mode="READ") as session:
            for row in session.run(known_q, drug_id=drug_id).data():
                row["edge_id"] = f"{drug_id}|{_INDICATED_FOR}|{row['id']}|{row['source_api'] or ''}"
                slot(row)["known"].append(row)
            for row in session.run(lit_q, drug_id=drug_id).data():
                row["edge_id"] = f"{drug_id}|{row['rel'].upper()}|{row['id']}|llm_extract"
                slot(row)["lit"].append(row)
            for row in session.run(mined_q, drug_id=drug_id).data():
                row["edge_id"] = f"{drug_id}|{row['rel'].upper()}|{row['id']}|pubtator3"
                slot(row)["mined"].append(row)
            mech_rows = session.run(mech_q, drug_id=drug_id).data()
        for disease_id, agg in aggregate_mechanism_rows(mech_rows).items():
            entry = slot({"id": disease_id, "label": agg["label"]})
            entry["mech"], entry["toxicity"], entry["tox_edges"] = agg["mech"], agg["toxicity"], agg["tox_edges"]
        return out

    def get_disease_embeddings(self, disease_ids: list[str]) -> dict[str, list[float]]:
        """Stored entity embeddings (concept-clustering stage) for the given diseases; missing ids are omitted."""
        ids = [i for i in disease_ids if i]
        if not ids:
            return {}
        with self._driver.session(database=self._settings.neo4j_database, default_access_mode="READ") as session:
            rows = session.run(
                "MATCH (d:Disease) WHERE d.id IN $ids AND d.embedding IS NOT NULL RETURN d.id AS id, d.embedding AS e", ids=ids
            ).data()
        return {r["id"]: r["e"] for r in rows}

    def get_disease_labels(self, disease_ids: list[str]) -> dict[str, str]:
        ids = [i for i in disease_ids if i]
        if not ids:
            return {}
        with self._driver.session(database=self._settings.neo4j_database, default_access_mode="READ") as session:
            rows = session.run("MATCH (d:Disease) WHERE d.id IN $ids RETURN d.id AS id, d.label AS label", ids=ids).data()
        return {r["id"]: r["label"] for r in rows}

    def get_node_labels(self, node_ids: list[str]) -> dict[str, str]:
        """Display label for any node id (Disease, Target, Drug, Pathway)."""
        ids = [i for i in dict.fromkeys(node_ids) if i]
        if not ids:
            return {}
        with self._driver.session(database=self._settings.neo4j_database, default_access_mode="READ") as session:
            rows = session.run("MATCH (n) WHERE n.id IN $ids RETURN n.id AS id, n.label AS label", ids=ids).data()
        return {r["id"]: r["label"] for r in rows if r["label"]}

    def get_concept_links(self, disease_ids: list[str]) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
        """Direct ``SIMILAR_TO`` / ``SUBCLASS_OF`` links among the given diseases.

        Returns ``(links, parent_of)``: ``links[id]`` is every directly linked id (either direction,
        either relation); ``parent_of[child]`` is the child's direct parents among the given ids.
        """
        ids = [i for i in disease_ids if i]
        links: dict[str, set[str]] = {i: set() for i in ids}
        parent_of: dict[str, set[str]] = {i: set() for i in ids}
        if not ids:
            return links, parent_of
        query = """
        MATCH (a:Disease)-[r:SIMILAR_TO|SUBCLASS_OF]->(b:Disease)
        WHERE a.id IN $ids AND b.id IN $ids
        RETURN a.id AS a, b.id AS b, type(r) AS t
        """
        with self._driver.session(database=self._settings.neo4j_database, default_access_mode="READ") as session:
            rows = session.run(query, ids=ids).data()
        for r in rows:
            links[r["a"]].add(r["b"])
            links[r["b"]].add(r["a"])
            if r["t"] == "SUBCLASS_OF":
                parent_of[r["a"]].add(r["b"])
        return links, parent_of

    # ------------------------------------------------------------------
    # Concept links between diseases (sbd/feature-concept-clustering)
    # ------------------------------------------------------------------

    def get_concept_neighbors(
        self, disease_id: str, *, min_score: float | None = None, limit: int = 10
    ) -> list["ConceptNeighbor"]:
        """``SIMILAR_TO`` neighbours of a disease, strongest first. Inferred links, never drug-disease evidence."""
        query = """
        MATCH (d:Disease {id: $id})-[r:SIMILAR_TO]-(n:Disease)
        WHERE $min IS NULL OR r.score >= $min
        RETURN n.id AS id, n.label AS label, r.score AS score, coalesce(r.shared_ancestors, []) AS shared
        ORDER BY r.score DESC LIMIT $limit
        """
        with self._driver.session(database=self._settings.neo4j_database) as session:
            rows = session.run(query, id=disease_id, min=min_score, limit=int(limit)).data()
        return [ConceptNeighbor(r["id"], r["label"], r["score"], list(r["shared"])) for r in rows]

    def get_concept_family(self, disease_id: str, *, up: int = 1, down: int = 1) -> "ConceptFamily":
        """Parents and children via ``SUBCLASS_OF`` within the hop limits (validated small ints: Cypher cannot parameterize them)."""
        up, down = max(0, min(int(up), 5)), max(0, min(int(down), 5))
        parents: list[dict] = []
        children: list[dict] = []
        with self._driver.session(database=self._settings.neo4j_database) as session:
            if up:
                parents = session.run(
                    f"MATCH (:Disease {{id: $id}})-[:SUBCLASS_OF*1..{up}]->(a:Disease) "
                    "RETURN DISTINCT a.id AS id, a.label AS label",
                    id=disease_id,
                ).data()
            if down:
                children = session.run(
                    f"MATCH (:Disease {{id: $id}})<-[:SUBCLASS_OF*1..{down}]-(c:Disease) "
                    "RETURN DISTINCT c.id AS id, c.label AS label",
                    id=disease_id,
                ).data()
        return ConceptFamily(
            parents=[(r["id"], r["label"]) for r in parents], children=[(r["id"], r["label"]) for r in children]
        )

    def expand_concepts(
        self,
        disease_ids: list[str],
        *,
        include_similar: bool = True,
        include_hierarchy: bool = True,
        min_score: float | None = None,
    ) -> dict[str, set[str]]:
        """Map each disease to the diseases related to it (similar and/or one hop up/down), excluding itself."""
        out: dict[str, set[str]] = {d: set() for d in disease_ids if d}
        for d in out:
            if include_similar:
                out[d] |= {n.id for n in self.get_concept_neighbors(d, min_score=min_score, limit=50)}
            if include_hierarchy:
                fam = self.get_concept_family(d, up=1, down=1)
                out[d] |= {i for i, _ in fam.parents} | {i for i, _ in fam.children}
            out[d].discard(d)
        return out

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

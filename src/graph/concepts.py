"""Concept clustering: ``SUBCLASS_OF`` and ``SIMILAR_TO`` links between Disease nodes
(sbd/feature-concept-clustering).

Two relations with different jobs:

* ``SUBCLASS_OF`` -- curated ontology structure, built from the ``ancestors`` already stored on each
  Disease node. Only diseases already in the graph are linked, and only to their nearest present
  ancestor (transitive reduction), so no generic "disease" nodes are imported.
* ``SIMILAR_TO`` -- inferred from disease-name embeddings. Never merges nodes; it only suggests
  neighbours. Accepted only above a score floor, when mutual top-k, and when the pair is not already
  related.

The planning logic (``plan_links``) is pure: it takes nodes and vectors and returns a ``LinkPlan``. The
same plan feeds a dry run (no database writes) and the Neo4j write path, so a read-only review shows
exactly what a real run would write.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from src.config.settings import Settings
from src.schemas.graph import EntityType
from src.graph.neo4j_connect import make_driver

logger = logging.getLogger(__name__)

SOURCE_API = "concept_link"
_MIN_LABEL_LEN = 4
_INDEX_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PREFIX = "DISEASE:"

REJECT_BELOW_SCORE = "below_score"
REJECT_NOT_MUTUAL = "not_mutual"
REJECT_SHORT_LABEL = "short_label"
REJECT_ALREADY_RELATED = "already_related"


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


@dataclass
class DiseaseNode:
    id: str  # "DISEASE:MONDO_0005399"
    label: str
    ancestors: list[str] = field(default_factory=list)  # ontology ids as stored: "EFO_0000540"
    embedding: list[float] | None = None
    embedding_model: str | None = None

    @property
    def ontology_id(self) -> str:
        return self.id[len(_PREFIX):] if self.id.startswith(_PREFIX) else self.id


@dataclass
class SimilarPair:
    a: str  # lower id first
    b: str
    score: float
    shared_ancestors: list[str] = field(default_factory=list)


@dataclass
class LinkPlan:
    subclass_edges: list[tuple[str, str]] = field(default_factory=list)  # (child_id, parent_id)
    similar_pairs: list[SimilarPair] = field(default_factory=list)
    candidate_pairs: int = 0
    rejected: Counter = field(default_factory=Counter)
    labels: dict[str, str] = field(default_factory=dict)
    nodes_total: int = 0
    nodes_embedded: int = 0
    nodes_reused: int = 0


# --------------------------------------------------------------------------- pure functions


def direct_subclass_edges(nodes: list[DiseaseNode]) -> list[tuple[str, str]]:
    """(child_id, parent_id) pairs: each child's nearest ancestors that exist in ``nodes``.

    Transitive reduction over the present nodes: ancestor ``a`` is kept for child ``c`` unless another
    ancestor of ``c`` that is itself present lists ``a`` among its own ancestors.
    """
    by_onto = {n.ontology_id: n for n in nodes}
    edges: list[tuple[str, str]] = []
    for child in nodes:
        present = [a for a in dict.fromkeys(child.ancestors) if a in by_onto and a != child.ontology_id]
        for a in present:
            covered = any(b != a and a in by_onto[b].ancestors for b in present)
            if not covered:
                edges.append((child.id, by_onto[a].id))
    return edges


def shared_ancestors(a: DiseaseNode, b: DiseaseNode) -> list[str]:
    return sorted(set(a.ancestors) & set(b.ancestors))


def score_quantiles(scores: list[float]) -> dict[str, float]:
    if not scores:
        return {}
    arr = np.asarray(scores, dtype=float)
    return {
        "min": float(arr.min()),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "max": float(arr.max()),
    }


def top_k_neighbours(ids: list[str], matrix: np.ndarray, k: int) -> dict[str, list[tuple[str, float]]]:
    """Exact cosine top-k (excluding self) for every row. ``matrix`` rows must be L2-normalized."""
    n = len(ids)
    if n == 0:
        return {}
    sims = matrix @ matrix.T
    np.fill_diagonal(sims, -np.inf)
    k = min(k, n - 1)
    out: dict[str, list[tuple[str, float]]] = {}
    if k <= 0:
        return {i: [] for i in ids}
    for row, node_id in enumerate(ids):
        idx = np.argpartition(-sims[row], k - 1)[:k]
        idx = idx[np.argsort(-sims[row][idx])]
        out[node_id] = [(ids[j], float(sims[row][j])) for j in idx]
    return out


def accept_pairs(
    neighbours: dict[str, list[tuple[str, float]]],
    *,
    min_score: float,
    mutual: bool,
    related: set[frozenset[str]],
    labels: dict[str, str],
    touched: set[str] | None = None,
) -> tuple[list[tuple[str, str, float]], int, Counter]:
    """Apply the acceptance rules. Returns (accepted (a, b, score) with a < b, candidate count, rejections)."""
    rejected: Counter = Counter()
    accepted: dict[tuple[str, str], float] = {}
    seen: set[frozenset[str]] = set()
    candidates = 0
    for a, lst in neighbours.items():
        for b, score in lst:
            key = frozenset((a, b))
            if touched is not None and a not in touched and b not in touched:
                continue
            if key in seen:
                continue
            seen.add(key)
            candidates += 1
            if len(_norm(labels.get(a, ""))) < _MIN_LABEL_LEN or len(_norm(labels.get(b, ""))) < _MIN_LABEL_LEN:
                rejected[REJECT_SHORT_LABEL] += 1
            elif key in related:
                rejected[REJECT_ALREADY_RELATED] += 1
            elif score < min_score:
                rejected[REJECT_BELOW_SCORE] += 1
            elif mutual and not (
                any(n == a for n, _ in neighbours.get(b, [])) and any(n == b for n, _ in neighbours.get(a, []))
            ):
                rejected[REJECT_NOT_MUTUAL] += 1
            else:
                lo, hi = sorted((a, b))
                accepted[(lo, hi)] = score
    return [(a, b, s) for (a, b), s in sorted(accepted.items())], candidates, rejected


def plan_links(
    nodes: list[DiseaseNode],
    vectors: dict[str, np.ndarray],
    settings: Settings,
    touched: set[str] | None = None,
) -> LinkPlan:
    """Compute every link a run would write, without touching any database."""
    plan = LinkPlan(nodes_total=len(nodes), labels={n.id: n.label for n in nodes})
    plan.subclass_edges = direct_subclass_edges(nodes)
    related = {frozenset(e) for e in plan.subclass_edges}

    embedded = [n for n in nodes if n.id in vectors]
    if len(embedded) < 2:
        return plan
    ids = [n.id for n in embedded]
    matrix = np.vstack([vectors[i] for i in ids]).astype(np.float64)
    neighbours = top_k_neighbours(ids, matrix, settings.similar_to_top_k)
    accepted, candidates, rejected = accept_pairs(
        neighbours,
        min_score=settings.similar_to_min_score,
        mutual=settings.similar_to_mutual,
        related=related,
        labels=plan.labels,
        touched=touched,
    )
    by_id = {n.id: n for n in nodes}
    plan.candidate_pairs = candidates
    plan.rejected = rejected
    plan.similar_pairs = [SimilarPair(a, b, s, shared_ancestors(by_id[a], by_id[b])) for a, b, s in accepted]
    return plan


def render_audit(plan: LinkPlan, *, examples: int = 10) -> str:
    q = score_quantiles([p.score for p in plan.similar_pairs])
    quant = ", ".join(f"{k}={v:.3f}" for k, v in q.items()) or "n/a"
    rejected = ", ".join(f"{k}={v}" for k, v in sorted(plan.rejected.items())) or "none"
    lines = [
        "Concept linking audit:",
        f"  diseases: {plan.nodes_total} total, {plan.nodes_embedded} embedded this run, {plan.nodes_reused} reused",
        f"  SUBCLASS_OF edges: {len(plan.subclass_edges)}",
        f"  SIMILAR_TO: {plan.candidate_pairs} candidate pairs, {len(plan.similar_pairs)} accepted; rejected: {rejected}",
        f"  accepted score quantiles: {quant}",
    ]
    ranked = sorted(plan.similar_pairs, key=lambda p: -p.score)

    def fmt(p: SimilarPair) -> str:
        return (f"    {plan.labels.get(p.a, p.a)} | {plan.labels.get(p.b, p.b)} | {p.score:.3f} "
                f"| shared ancestors: {len(p.shared_ancestors)}")

    if ranked:
        lines.append(f"  highest-scoring accepted pairs (up to {examples}):")
        lines += [fmt(p) for p in ranked[:examples]]
        lines.append(f"  lowest-scoring accepted pairs (up to {examples}):")
        lines += [fmt(p) for p in ranked[-examples:]]
    return "\n".join(lines)


# --------------------------------------------------------------------------- model


class EntityEmbedder:
    """Disease-name embeddings: CLS-token pooling, L2-normalized (SapBERT-style entity encoder)."""

    def __init__(self, settings: Settings) -> None:
        self._model_name = settings.entity_embedding_model
        self._tokenizer = None
        self._model = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch  # noqa: F401  (imported here so the pure functions need no model stack)
        from transformers import AutoModel, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
        self._model = AutoModel.from_pretrained(self._model_name).eval()

    def embed(self, labels: list[str]) -> np.ndarray:
        import torch

        self._load()
        out: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(labels), 64):
                batch = self._tokenizer(
                    labels[start:start + 64], padding=True, truncation=True, max_length=25, return_tensors="pt"
                )
                cls = self._model(**batch).last_hidden_state[:, 0]
                out.append(torch.nn.functional.normalize(cls, dim=1).numpy())
        return np.vstack(out) if out else np.zeros((0, 0))


# --------------------------------------------------------------------------- orchestration


def nodes_from_graph(graph) -> list[DiseaseNode]:
    """Disease nodes from an in-memory ``KnowledgeGraph`` (used by the dry run)."""
    return [
        DiseaseNode(id=e.id, label=e.label, ancestors=list(e.attrs.get("ancestors") or []))
        for e in graph.entities_by_type(EntityType.DISEASE)
    ]


def embed_missing(
    nodes: list[DiseaseNode], embedder: EntityEmbedder, plan_stats: LinkPlan | None = None
) -> dict[str, np.ndarray]:
    """Vectors for every node, re-embedding those without one from the current model."""
    vectors: dict[str, np.ndarray] = {}
    todo: list[DiseaseNode] = []
    for n in nodes:
        if n.embedding is not None and n.embedding_model == embedder.model_name:
            vectors[n.id] = np.asarray(n.embedding, dtype=np.float64)
        else:
            todo.append(n)
    if todo:
        mat = embedder.embed([n.label for n in todo])
        for n, v in zip(todo, mat):
            vectors[n.id] = v.astype(np.float64)
            n.embedding = v.tolist()
            n.embedding_model = embedder.model_name
    if plan_stats is not None:
        plan_stats.nodes_embedded = len(todo)
        plan_stats.nodes_reused = len(nodes) - len(todo)
    return vectors


def dry_run_for_graph(settings: Settings, graph, embedder: EntityEmbedder | None = None) -> LinkPlan:
    """Plan links for an in-memory graph. No database access of any kind."""
    nodes = nodes_from_graph(graph)
    embedder = embedder or EntityEmbedder(settings)
    stats = LinkPlan()
    vectors = embed_missing(nodes, embedder, stats)
    plan = plan_links(nodes, vectors, settings)
    plan.nodes_embedded, plan.nodes_reused = stats.nodes_embedded, stats.nodes_reused
    return plan


_READ_NODES = """
MATCH (d:Disease)
RETURN d.id AS id, d.label AS label, coalesce(d.ancestors, []) AS ancestors,
       d.embedding AS embedding, d.embedding_model AS embedding_model
"""
_SET_EMBEDDING = """
MATCH (d:Disease {id: $id})
CALL db.create.setNodeVectorProperty(d, 'embedding', $vec)
SET d.embedding_model = $model
"""
_DELETE_SUBCLASS = "MATCH (:Disease)-[r:SUBCLASS_OF {source_api: 'concept_link'}]->(:Disease) DELETE r"
_DELETE_SIMILAR = """
MATCH (a:Disease)-[r:SIMILAR_TO {source_api: 'concept_link'}]-(b:Disease)
WHERE a.id IN $ids
DELETE r
"""
_MERGE_SUBCLASS = """
MATCH (c:Disease {id: $child}), (p:Disease {id: $parent})
MERGE (c)-[r:SUBCLASS_OF {source_api: 'concept_link'}]->(p)
SET r.method = 'ontology'
"""
_MERGE_SIMILAR = """
MATCH (a:Disease {id: $a}), (b:Disease {id: $b})
MERGE (a)-[r:SIMILAR_TO {source_api: 'concept_link'}]->(b)
SET r.score = $score, r.method = 'embedding', r.model = $model,
    r.shared_ancestors = $shared, r.inferred = true, r.linked_at = $at
"""


def _create_index_query(name: str, dim: int) -> str:
    if not _INDEX_NAME_RE.match(name):
        raise ValueError(f"Invalid vector index name: {name!r}")
    return (
        f"CREATE VECTOR INDEX {name} IF NOT EXISTS FOR (d:Disease) ON (d.embedding) "
        f"OPTIONS {{indexConfig: {{`vector.dimensions`: {int(dim)}, `vector.similarity_function`: 'cosine'}}}}"
    )


class ConceptLinker:
    """Reads Disease nodes from Neo4j, plans links and writes them. ``write=False`` plans only."""

    def __init__(self, settings: Settings | None = None, driver=None, embedder: EntityEmbedder | None = None):

        self._settings = settings or Settings()
        self._embedder = embedder or EntityEmbedder(self._settings)
        if driver is not None:
            self._driver = driver
        else:
            s = self._settings
            if not (s.neo4j_uri and s.neo4j_username and s.neo4j_password):
                raise RuntimeError("Neo4j connection is not configured -- set NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD")
            self._driver = make_driver(s.neo4j_uri, s.neo4j_username, s.neo4j_password)

    def close(self) -> None:
        self._driver.close()

    def read_nodes(self) -> list[DiseaseNode]:
        with self._driver.session(database=self._settings.neo4j_database, default_access_mode="READ") as sess:
            rows = sess.run(_READ_NODES).data()
        return [
            DiseaseNode(
                id=r["id"], label=r["label"] or r["id"], ancestors=list(r["ancestors"] or []),
                embedding=list(r["embedding"]) if r["embedding"] is not None else None,
                embedding_model=r["embedding_model"],
            )
            for r in rows
        ]

    def run(self, touched_ids: list[str] | None = None, *, write: bool = True) -> LinkPlan:
        nodes = self.read_nodes()
        ids = {n.id for n in nodes}
        touched = None if touched_ids is None else {i for i in touched_ids if i in ids}

        stats = LinkPlan()
        vectors: dict[str, np.ndarray] = {}
        embed_ok = True
        stale = {
            n.id for n in nodes
            if not (n.embedding is not None and n.embedding_model == self._embedder.model_name)
        }
        try:
            vectors = embed_missing(nodes, self._embedder, stats)
        except Exception:
            logger.exception("Entity embedding failed; SIMILAR_TO skipped, SUBCLASS_OF still planned")
            embed_ok = False
        plan = plan_links(nodes, vectors, self._settings, touched)
        plan.nodes_embedded, plan.nodes_reused = stats.nodes_embedded, stats.nodes_reused
        if not write:
            return plan

        with self._driver.session(database=self._settings.neo4j_database) as sess:
            if embed_ok:
                for n in nodes:
                    if n.id in stale and n.id in vectors:
                        sess.run(_SET_EMBEDDING, id=n.id, vec=n.embedding, model=self._embedder.model_name)
                try:
                    sess.run(_create_index_query(self._settings.disease_vector_index, self._settings.entity_embedding_dim))
                except Exception:
                    logger.exception("Could not create the vector index; links are still written")
            sess.run(_DELETE_SUBCLASS)
            for child, parent in plan.subclass_edges:
                sess.run(_MERGE_SUBCLASS, child=child, parent=parent)
            if embed_ok:
                sess.run(_DELETE_SIMILAR, ids=sorted(touched if touched is not None else ids))
                at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                for p in plan.similar_pairs:
                    sess.run(_MERGE_SIMILAR, a=p.a, b=p.b, score=p.score, model=self._embedder.model_name,
                             shared=p.shared_ancestors, at=at)
        return plan

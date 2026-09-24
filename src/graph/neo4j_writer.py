"""Write a constructed KnowledgeGraph to Neo4j (plan.md section 2.2).

Each entity type gets its own node label (Drug/Target/Pathway/Disease) --
and only that label, no shared generic label -- keyed by the same stable
``id`` used in-memory (e.g. ``DRUG:CHEMBL696``, ``TARGET:CACNA1H``). A
shared label was avoided deliberately: Bloom (and most graph browsers)
treats each label as its own visual category, so a common label across
every node type both shows up as a bogus extra "type" and dilutes Bloom's
per-search node cap across one oversized bucket instead of four normal-
sized ones. Each edge is written with its canonical relationship name
(upper-cased, e.g. ``INHIBITS``) plus provenance (source_api, pmid, score,
normalized_score, evidence snippet) as relationship properties. Writes are
idempotent: nodes/edges are MERGEd on their natural keys, so re-running the
pipeline for the same drug updates rather than duplicates.
"""

from __future__ import annotations

import logging

from neo4j import GraphDatabase

from src.config.settings import Settings
from src.graph.builder import KnowledgeGraph
from src.schemas.graph import Entity, EntityType, GraphEdge

logger = logging.getLogger(__name__)

_MERGE_ENTITY = """
MERGE (n:{label} {{id: $id}})
SET n += $props
"""

_MERGE_EDGE = """
MATCH (a:{source_label} {{id: $source_id}})
MATCH (b:{target_label} {{id: $target_id}})
MERGE (a)-[r:`{relationship}` {{source_api: $source_api}}]->(b)
SET r += $props
"""

# Every entity id is built as "<PREFIX>:<rest>" (see GraphBuilder._drug_id /
# _target_id / _disease_id, and the "PATHWAY:" ids built inline) -- reuse
# that prefix to resolve which label an edge endpoint has without needing a
# shared label to match through.
_PREFIX_TO_LABEL: dict[str, str] = {
    "DRUG": EntityType.DRUG.value,
    "TARGET": EntityType.TARGET.value,
    "PATHWAY": EntityType.PATHWAY.value,
    "DISEASE": EntityType.DISEASE.value,
}


def _label_for_id(entity_id: str) -> str:
    prefix = entity_id.split(":", 1)[0]
    try:
        return _PREFIX_TO_LABEL[prefix]
    except KeyError:
        raise ValueError(f"Cannot infer entity label from id '{entity_id}'") from None


class Neo4jWriter:
    """Thin wrapper around the Neo4j driver for pushing a KnowledgeGraph."""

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

    def verify_connectivity(self) -> None:
        self._driver.verify_connectivity()

    def close(self) -> None:
        self._driver.close()

    def __enter__(self) -> "Neo4jWriter":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def ensure_constraints(self) -> None:
        with self._driver.session(database=self._settings.neo4j_database) as session:
            for entity_type in EntityType:
                name = f"{entity_type.value.lower()}_id_unique"
                session.run(
                    f"CREATE CONSTRAINT {name} IF NOT EXISTS "
                    f"FOR (n:{entity_type.value}) REQUIRE n.id IS UNIQUE"
                )

    def write_graph(self, graph: KnowledgeGraph) -> None:
        with self._driver.session(database=self._settings.neo4j_database) as session:
            for entity in graph.entities.values():
                session.execute_write(self._write_entity, entity)
            for edge in graph.edges:
                session.execute_write(self._write_edge, edge)
        logger.info(
            "Wrote %d entities and %d edges to Neo4j database '%s'",
            len(graph.entities),
            len(graph.edges),
            self._settings.neo4j_database,
        )

    @staticmethod
    def _write_entity(tx, entity: Entity) -> None:
        props = {k: v for k, v in entity.attrs.items() if v is not None}
        props["label"] = entity.label
        query = _MERGE_ENTITY.format(label=entity.type.value)
        tx.run(query, id=entity.id, props=props)

    @staticmethod
    def _write_edge(tx, edge: GraphEdge) -> None:
        props = {
            "evidence_snippet": edge.evidence_snippet,
            "pmid": edge.pmid,
            "score": edge.score,
            "normalized_score": edge.normalized_score,
        }
        props = {k: v for k, v in props.items() if v is not None}
        query = _MERGE_EDGE.format(
            source_label=_label_for_id(edge.source_id),
            target_label=_label_for_id(edge.target_id),
            relationship=edge.relationship.value.upper(),
        )
        tx.run(
            query,
            source_id=edge.source_id,
            target_id=edge.target_id,
            source_api=edge.source_api,
            props=props,
        )

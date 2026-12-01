"""Tag prose evidence with the graph entity IDs it concerns.

PubMed documents carry no target/disease fields, so without this the chunker
tags them with the drug only and path-scoped retrieval cannot tell one
candidate path's literature from another's. The tagger reads the in-memory
``KnowledgeGraph`` for the drug being ingested (so the term dictionary is just
that drug's targets and diseases) and assigns three signals, strongest first:

* ``edge``  -- the document's PMID is cited by a graph edge, so it inherits that
  edge's endpoints and its ``edge_id``. Only this method populates ``edge_ids``:
  a text mention shows a paper discusses an entity, not that it supports a
  specific edge.
* ``mesh``  -- a PubMed MeSH heading equals a graph disease label.
* ``dict``  -- a graph target symbol / disease label appears in title+abstract.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.graph.builder import KnowledgeGraph
from src.schemas.evidence import EvidenceDocument
from src.schemas.graph import EntityType, GraphEdge

_METHOD_RANK = {"edge": 0, "extract": 1, "mesh": 2, "dict": 3}
_MIN_TARGET_LEN = 3
_MIN_DISEASE_LEN = 4
_MIN_CONTAINMENT_LEN = 6


@dataclass
class Tags:
    target_ids: set[str] = field(default_factory=set)
    disease_ids: set[str] = field(default_factory=set)
    edge_ids: set[str] = field(default_factory=set)
    methods: dict[str, str] = field(default_factory=dict)  # id -> edge|mesh|dict

    def add(self, entity_id: str, kind: str, method: str) -> None:
        (self.target_ids if kind == "target" else self.disease_ids).add(entity_id)
        current = self.methods.get(entity_id)
        if current is None or _METHOD_RANK[method] < _METHOD_RANK[current]:
            self.methods[entity_id] = method


def edge_id_of(edge: GraphEdge) -> str:
    """Same format ``Neo4jGraphReader`` emits: ``source|REL|target|source_api``."""
    return f"{edge.source_id}|{edge.relationship.value.upper()}|{edge.target_id}|{edge.source_api or ''}"


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def _term_regex(term: str, *, case_sensitive: bool) -> re.Pattern[str]:
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", flags)


class EntityTagger:
    def __init__(self, graph: KnowledgeGraph) -> None:
        # pmid -> Tags (edge-derived)
        self._by_pmid: dict[str, Tags] = {}
        for edge in graph.edges:
            # ``pmids`` holds every article behind a literature edge (PubTator evidence, extraction); ``pmid`` the first.
            for pmid in dict.fromkeys(([edge.pmid] if edge.pmid else []) + list(edge.pmids or [])):
                tags = self._by_pmid.setdefault(pmid, Tags())
                tags.edge_ids.add(edge_id_of(edge))
                for node_id in (edge.source_id, edge.target_id):
                    entity = graph.entities.get(node_id)
                    if entity is None:
                        continue
                    if entity.type == EntityType.TARGET:
                        tags.add(node_id, "target", "edge")
                    elif entity.type == EntityType.DISEASE:
                        tags.add(node_id, "disease", "edge")

        self._targets: list[tuple[str, re.Pattern[str]]] = []
        self._diseases: list[tuple[str, re.Pattern[str], str]] = []  # id, regex, normalized label
        for entity in graph.entities.values():
            if entity.type == EntityType.TARGET and len(entity.label) >= _MIN_TARGET_LEN:
                self._targets.append((entity.id, _term_regex(entity.label, case_sensitive=True)))
            elif entity.type == EntityType.DISEASE and len(entity.label) >= _MIN_DISEASE_LEN:
                self._diseases.append(
                    (entity.id, _term_regex(entity.label, case_sensitive=False), _norm(entity.label))
                )

    def cited_pmids(self) -> set[str]:
        """PMIDs cited by graph edges (candidates for the cited-PMID fetch)."""
        return set(self._by_pmid)

    def tag(self, doc: EvidenceDocument) -> Tags:
        tags = Tags()
        pmid = doc.citation.pmid
        if pmid and pmid in self._by_pmid:
            src = self._by_pmid[pmid]
            tags.edge_ids |= src.edge_ids
            for tid in src.target_ids:
                tags.add(tid, "target", "edge")
            for did in src.disease_ids:
                tags.add(did, "disease", "edge")

        # Only prose gets text-matched; structured docs already name their entities.
        if doc.source.value != "pubmed":
            return tags

        mesh_norm = [_norm(m) for m in doc.metadata.get("mesh_terms", [])]
        for did, _rx, label in self._diseases:
            for heading in mesh_norm:
                if heading == label or (
                    min(len(heading), len(label)) >= _MIN_CONTAINMENT_LEN
                    and (heading in label or label in heading)
                ):
                    tags.add(did, "disease", "mesh")
                    break

        haystack = doc.text
        for tid, rx in self._targets:
            if rx.search(haystack):
                tags.add(tid, "target", "dict")
        for did, rx, _label in self._diseases:
            if rx.search(haystack):
                tags.add(did, "disease", "dict")
        return tags

"""Print a constructed KnowledgeGraph as entity list, edge list, and full paths.

No Neo4j / persistence here by design -- this is the inspection step before
a graph-DB write-back lands (plan.md section 2.2). Output is plain text so it
can be piped or diffed.
"""

from __future__ import annotations

from src.graph.builder import KnowledgeGraph
from src.schemas.graph import Entity, EntityType, GraphEdge

_TYPE_ORDER = [EntityType.DRUG, EntityType.TARGET, EntityType.PATHWAY, EntityType.DISEASE]


def _fmt_entity(e: Entity) -> str:
    return f"({e.type.value}:{e.label})"


def _fmt_edge(e: GraphEdge, graph: KnowledgeGraph) -> str:
    src = graph.entities[e.source_id]
    dst = graph.entities[e.target_id]
    extras = []
    if e.score is not None:
        extras.append(f"score={e.score:.2f}")
    if e.normalized_score is not None:
        extras.append(f"norm_score={e.normalized_score:.2f}")
    if e.pmid:
        extras.append(f"pmid={e.pmid}")
    extras.append(f"source={e.source_api}")
    extra_str = f" [{', '.join(extras)}]" if extras else ""
    return f"{_fmt_entity(src)} -[{e.relationship.value}]-> {_fmt_entity(dst)}{extra_str}"


def print_entities(graph: KnowledgeGraph) -> None:
    print("=" * 70)
    print("ENTITIES")
    print("=" * 70)
    for etype in _TYPE_ORDER:
        entities = graph.entities_by_type(etype)
        if not entities:
            continue
        print(f"\n[{etype.value}] ({len(entities)})")
        for e in entities:
            attrs = {k: v for k, v in e.attrs.items() if v}
            attr_str = f"  {attrs}" if attrs else ""
            print(f"  - {e.label}  (id={e.id}){attr_str}")


def print_edges(graph: KnowledgeGraph) -> None:
    print("\n" + "=" * 70)
    print(f"EDGES ({len(graph.edges)})")
    print("=" * 70)
    for e in graph.edges:
        print(f"  {_fmt_edge(e, graph)}")


def _walk_paths(
    graph: KnowledgeGraph,
    node_id: str,
    path: list[GraphEdge],
    visited: set[str],
    out: list[list[GraphEdge]],
) -> None:
    outgoing = graph.edges_from(node_id)
    if not outgoing:
        if path:
            out.append(list(path))
        return

    extended = False
    for edge in outgoing:
        if edge.target_id in visited:
            continue
        path.append(edge)
        visited.add(edge.target_id)
        _walk_paths(graph, edge.target_id, path, visited, out)
        visited.discard(edge.target_id)
        path.pop()
        extended = True

    if not extended and path:
        out.append(list(path))


def print_paths(graph: KnowledgeGraph, drug_id: str) -> None:
    print("\n" + "=" * 70)
    print("COMPLETE GRAPH PATHS (every maximal chain starting at the Drug)")
    print("=" * 70)

    all_paths: list[list[GraphEdge]] = []
    _walk_paths(graph, drug_id, [], {drug_id}, all_paths)

    if not all_paths:
        print("  (no outgoing edges from the drug node)")
        return

    # Disease-terminated paths are the mechanistic chains the roadmap
    # describes (plan.md: "Drug -> Target -> Pathway", extended here to
    # -> Disease). Paths that dead-end on a Target/Pathway are printed too,
    # since dropping them would hide exactly which legs of the chain the
    # currently-reachable APIs could not complete (e.g. no Pathway->Disease
    # edge exists yet -- see the run notes on PharmGKB/OpenTargets schema
    # drift).
    def _terminal_type(p: list[GraphEdge]) -> EntityType:
        return graph.entities[p[-1].target_id].type

    ordered = sorted(all_paths, key=lambda p: (_terminal_type(p) != EntityType.DISEASE, len(p)))

    n_disease = sum(1 for p in all_paths if _terminal_type(p) == EntityType.DISEASE)
    n_other = len(all_paths) - n_disease
    print(f"  {len(all_paths)} total paths ({n_disease} reach a Disease, {n_other} stop earlier)\n")

    for i, path in enumerate(ordered, start=1):
        chain = _fmt_entity(graph.entities[drug_id])
        for edge in path:
            dst = graph.entities[edge.target_id]
            chain += f" -[{edge.relationship.value}]-> {_fmt_entity(dst)}"
        print(f"  Path {i} (-> {_terminal_type(path).value}):")
        print(f"    {chain}")
        for edge in path:
            src_label = graph.entities[edge.source_id].label
            dst_label = graph.entities[edge.target_id].label
            evidence = (edge.evidence_snippet or "")[:100]
            print(f"      [{edge.source_api}] {src_label} --{edge.relationship.value}--> {dst_label}: {evidence}")
        print()


def print_graph(graph: KnowledgeGraph, drug_id: str) -> None:
    print_entities(graph)
    print_edges(graph)
    print_paths(graph, drug_id)

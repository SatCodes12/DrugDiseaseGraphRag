# High-Level Design

Selection (unchanged) -> find_target_paths over the selected answers' member ids (one Cypher query) -> column in the table. The check is independent of the funnel's M signal on purpose: it reads Neo4j directly, so it also works for diseases that never entered the funnel, and the standalone CLI shares the same function. Display only; ranking, verdicts and citations are untouched.

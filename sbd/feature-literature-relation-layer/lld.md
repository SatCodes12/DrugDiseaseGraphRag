# LLD: literature relation layer

Files
- `src/data/pubtator.py`: `PubTatorClient` (`resolve_entity`, `mesh_for`, `relations`, `evidence`), `clean_highlight`.
- `src/graph/literature_relations.py`: `build_literature_relations(settings, graph, norm, drug_id) -> LitRelAudit`.
  Mutates the in-memory `KnowledgeGraph` (entities + edges) before the Neo4j write and before `prepare_chunks`.
- `src/schemas/graph.py`: `GraphEdge.evidence_type = "literature_mined"`; publications kept in `support_count`,
  cause count in `score`.
- `src/graph/neo4j_writer.py`: mined edges written through the extracted-edge query plus `publications`, `cause_publications`.
- `src/vector/entity_tagger.py`: also index `edge.pmids` (not only `edge.pmid`), so mined edges tag their abstracts.
- `src/retrieval/graph_tools.py`: `get_drug_disease_signals` adds `mined` rows (`source_api = 'pubtator3'`).
- `src/retrieval/candidates.py`: `Signals.mined_*` fields, merge, `to_dict`; `graph_first` fills them; `n_independent` counts P.
- `src/retrieval/funnel.py`: `classify` (P class, `adverse_dominant`), `evidence_score`, `rank_key` sorts by
  (-score, -n_targets, label); `build_short_list` treats `adverse_dominant` like `adverse_only`.
- `src/agents/judge.py`: packet block + prompt rules.
- `src/agents/funnel_agent.py`: `fuse_ranks(judge_ranks, short_list)`.
- `src/agents/selection.py`: `known_status` uses P.
- Settings: `pubtator_enabled=True`, `pubtator_max_diseases=120`, `pubtator_min_publications=5`,
  `pubtator_min_cause_publications=50`, `pubtator_evidence_diseases=60`, `pubtator_evidence_per_disease=3`,
  `funnel_rank_fusion_k=10`.

Edge id format unchanged: `DRUG:CHEMBL25|TREATS|DISEASE:...|pubtator3`.

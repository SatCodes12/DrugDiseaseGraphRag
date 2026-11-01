# Low-Level Design

## Files
| File | Change |
|---|---|
| `src/vector/entity_tagger.py` | New. `EntityTagger(graph)`, `Tags` dataclass, `tag(doc) -> Tags`, `cited_pmids()`. |
| `src/data/pubmed.py` | Parse `MeshHeadingList/MeshHeading/DescriptorName` into `metadata["mesh_terms"]`. |
| `src/vector/chunker.py` | `chunk_evidence(..., tagger=None)`; merge tagger output into `target_ids`, `disease_ids`; add `edge_ids`, `tag_methods`. |
| `src/vector/store.py` | `edge_ids` in `_KEYWORD_INDEX_FIELDS`; `ensure_collection` creates missing indexes on existing collections; `hybrid_search(all_entity_ids=...)` (each id must match one of the three id fields). |
| `src/retrieval/vector_tools.py` | Tiered `get_path_evidence`. |
| `src/graph/push_hybrid.py` | Build tagger, fetch cited PMIDs, report tag coverage. |

## Tags
```python
@dataclass
class Tags:
    target_ids: set[str]; disease_ids: set[str]; edge_ids: set[str]
    methods: dict[str, str]   # id -> "edge" | "mesh" | "dict"; edge wins over mesh over dict
```

## Matching rules
- Edge id: `f"{src}|{edge.relationship.value.upper()}|{tgt}|{source_api}"`.
- PMID join: Drug->Target edge tags its target; Target->Disease tags both; Drug->Disease tags
  the disease.
- Normalization for names: lowercase, collapse whitespace, strip punctuation.
- Dictionary: compiled regex per term with `(?<![A-Za-z0-9])term(?![A-Za-z0-9])`; targets
  case-sensitive, len>=3; diseases case-insensitive, len>=4.
- MeSH: normalized heading == normalized disease label, or one contains the other when the
  shorter is >= 6 chars.

## Tiered retrieval
1. `hybrid_search(all_entity_ids=[target, disease])`
2. `hybrid_search(entity_ids=[target, disease])` (OR), excluding drug
3. `hybrid_search(entity_ids=[drug, target, disease])` (existing behaviour)
Stop once `k` unique `chunk_id`s are collected; stamp `_match_tier` 1/2/3.

## Tests / verification
Unit-style checks for the tagger on synthetic graph+doc; `py_compile` for all touched files.
Live verification (Qdrant/Neo4j/PubMed) requires credentials and is run by the user.

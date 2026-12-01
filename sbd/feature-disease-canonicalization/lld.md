# Low-Level Design

## `src/data/disease_resolver.py` (new)
```python
@dataclass
class ResolvedDisease:
    canonical_id: str          # e.g. "MONDO_0005399"
    label: str
    mesh_ids: list[str]        # ["MESH:D054556"]
    umls_cuis: list[str]       # ["UMLS:C1861172"]
    xrefs: list[str]
    ancestors: list[str]
    method: str                # "id" | "umls" | "name"

class DiseaseResolver:
    def __init__(self, settings=None, cache_path=None, concurrency=8)
    async def resolve_many(pairs) -> dict[tuple[str|None, str|None], ResolvedDisease | None]
def merge_resolved(resolved: Iterable[ResolvedDisease]) -> dict[str, ResolvedDisease]  # canonical_id -> merged
```
- GraphQL: `disease(efoId)` for `id name dbXRefs synonyms{relation terms} ancestors`; `search(queryString, entityNames:["disease"])` for name hits (top 5).
- Cache file `data/disease_cache.json`: `{"records": {id: record|null}, "search": {normalized name: [ids]}}`, written once per `resolve_many`.
- `_norm(text)`: lowercase, non-alphanumerics to spaces, collapse whitespace.
- `merge_resolved`: union-find over MeSH ids and normalized cross-references (`MONDO:0005399` -> `MONDO_0005399`); representative by prefix preference then id order; merged record unions xrefs/MeSH/UMLS/ancestors.

## `src/graph/builder.py`
- `GraphBuilder.__init__`: `self._disease_resolver = DiseaseResolver(settings)`, `self._disease_info: dict[str, ResolvedDisease] = {}`.
- `build()`: after DisGeNET enrichment, `await self._canonicalize_diseases(all_docs)` when `settings.canonicalize_diseases`.
- `_canonicalize_diseases`: resolve, merge, rewrite docs, fill `_disease_info`; wrapped in try/except.
- `_normalize_to_graph`: Disease `attrs` extended from `_disease_info[doc.disease_id]`.

## Retrieval and evaluation
- `Neo4jGraphReader.get_disease_mesh_ids(ids) -> dict[str, set[str]]` (one Cypher read).
- `accuracy.match_ctd(..., predicted_mesh_ids=None)` ID tier uses that set; `evaluate_prediction(..., disease_mesh_ids=None)`.
- `cli._run` reads the map for the final associations and passes it in.
- `pipeline._assess_answers`: set `a.disease_id` from the first matched path when the model left it empty.

## Settings
`canonicalize_diseases: bool = True`; `disease_cache_path` default `data/disease_cache.json`.

## Verification
- Offline script `scripts/check_disease_resolver.py`: resolver against a stub transport (id, UMLS+name, name-only, no-match, merge by MeSH, cache reuse), plus `match_ctd` ID tier.
- Live check by the user: re-ingest aspirin, then count Disease nodes sharing a MeSH id (expect none).

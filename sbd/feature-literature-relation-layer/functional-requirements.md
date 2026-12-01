# Functional requirements: literature relation layer

- F1 Client `src/data/pubtator.py` for PubTator3: resolve the drug to a PubTator chemical id; fetch `treat` and `cause`
  relations with publication counts; fetch the top N evidence articles (PMID + evidence sentence) per pair. Rate limit
  3 requests/s; disk cache `data/pubtator_cache.json`.
- F2 Ingestion (`src/graph/literature_relations.py`, called from `push_hybrid`, setting `pubtator_enabled`, default on):
  - keep `treat` relations with at least `pubtator_min_publications` articles, top `pubtator_max_diseases` by count;
  - map each disease to a graph node: resolve the name with `DiseaseResolver` and accept the MONDO/EFO concept only if its
    MeSH cross-references contain PubTator's MeSH id; otherwise create `DISEASE:MESH_Dxxxxxx` with PubTator's name;
  - write `Drug -[TREATS {source_api:'pubtator3'}]-> Disease` with `publications`, `cause_publications`, `pmids`, `quotes`;
  - write `Drug -[CAUSES {source_api:'pubtator3'}]-> Disease` for `cause` relations above the same floor, for diseases in
    the treat set or above `pubtator_min_cause_publications`;
  - evidence PMIDs of the top `pubtator_evidence_diseases` treat pairs are attached to the edge, so the existing cited-PMID
    fetch pulls their abstracts into the vector store and tags them with the disease (method `edge`).
- F3 Funnel: new signal P (mined literature): `mined_treat`, `mined_cause`, edge ids, PMIDs, quotes.
  - P counts as an independent signal class when `mined_treat >= pubtator_min_publications` and `mined_treat > mined_cause`.
  - `adverse_dominant` flag when `mined_cause >= 2 * mined_treat` (and cause >= floor).
  - Ranking within the pool is a documented evidence score (F4), replacing the L>K>M lexicographic key.
- F4 Evidence score (hand-set, printed per candidate):
  `1.0*log10(1+treat) + 0.6*known_phase(0.5 if unknown) + 0.4*(0.75 + 0.25*min(lit_pmids,3)/3)*[extracted edge] + 0.15*[mechanism] + 0.1*[vector] - 0.5*log10(1+cause)*[cause>treat]`.
- F5 Judge packet adds a "TEXT-MINED LITERATURE" block: counts, up to 3 evidence sentences with PMIDs, citable by edge id.
  Prompts state that literature volume is evidence of an established relation and adverse counts lower the verdict.
- F6 Final order: reciprocal-rank fusion of the listwise judge rank and the evidence-score rank (k = 10), applied
  before selection; unsupported/contraindicated still excluded.
- F7 `known_status`: `literature_reported` also when a P signal exists; `--known-cap` unchanged (default 5). The
  metric run uses `--known-cap 10`.

  Ties: more targets first, then label. Tiers are still computed and printed but no longer decide the order.
- F8 Optional MMR re-order of the fused ranking (`agent_mmr_lambda`, default 1.0 = off) using the stored SapBERT
  disease embeddings: `lambda*relevance - (1-lambda)*max cosine to placed answers`. Off by default: on aspirin it did not
  change hits@10 and lowered AP@30 (see the claude/ log for 2026-12-01).
- F9 Listwise robustness: listwise packets use `judge_listwise_chunk_chars` (450) and at most 6 mechanism edges; the
  prompt states the item count; candidates the model skips are judged pointwise and ranked after the listwise items.
  (At 900 chars per chunk the prompt was 143k chars and the model returned 5-10 of 30 items.)

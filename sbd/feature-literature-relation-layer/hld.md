# HLD: literature relation layer

```
build time                                    query time
PubTator3 --treat/cause counts--> Neo4j  ---> graph_first: K, L, P, M, N signals
          --evidence PMIDs-------> edge.pmids  vector_first (unchanged)
                                   |           fuse -> classify -> evidence score -> group -> short list (30)
PubMed abstracts (cited-PMID fetch) -> Qdrant  attach_evidence: scoped chunks now exist for P candidates
LLM extraction runs over the larger corpus     judge (listwise) sees P block + chunks
                                               RRF(judge rank, score rank) -> select top 10 -> citation check
```

Why PubTator and not more LLM extraction: PubTator has already run relation extraction over all of PubMed; LLM extraction
over a few hundred abstracts cannot measure how established a relation is. The LLM extractor stays for typed, verbatim,
polarity-labelled edges on the abstracts we hold.

Why RRF of judge and score: listwise verdicts and ranks varied run to run (memory, 2026-11-11); fusing with a
deterministic rank damps that variance (standard RRF, Cormack et al. 2009; used in hybrid biomedical RAG, e.g. Self-MedRAG 2026).

Related literature consulted: PubTator 3.0 (NAR 2024); DrugKLM (Wei et al., arXiv 2604.19815, 2026), KG + LLM therapeutic
prioritization from the same NCBI group; UniD3 (arXiv 2606.01394), literature-scale KG-RAG for drug-disease; K-Paths
(arXiv 2502.13344), diverse path retrieval; Stuhlmann et al. (arXiv 2505.07917), BM25 top-50 then MedCPT rerank.

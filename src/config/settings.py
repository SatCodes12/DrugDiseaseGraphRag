"""Minimal settings for the graph-construction prototype.

Ported down from ``DrugDiseasePrevImpl/src/config/settings.py`` -- keeps only
the knobs this repo's data clients actually need. Most clients used for graph
construction (PubChem, ChEMBL, OpenTargets, DGIdb, Reactome, PharmGKB) hit
free/public endpoints; DisGeNET is the first source here that requires an API
key (``DISGENET_API_KEY``), and NCBI E-utilities (used to resolve gene
symbols to NCBI Gene IDs ahead of the DisGeNET call) asks for a contact email
(``ENTREZ_EMAIL``) per NCBI's usage guidelines.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application-wide configuration."""

    model_config = SettingsConfigDict(
        env_file=str(_PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    reactome_download_base: str = "https://reactome.org/download/current"
    reactome_cache_dir: str = "data/reactome"

    http_timeout_seconds: float = Field(default=20.0)

    entrez_email: str = ""
    disgenet_api_key: str = ""

    neo4j_uri: str = ""
    neo4j_username: str = ""
    neo4j_password: str = ""
    neo4j_database: str = "neo4j"

    # -- Vector store (Qdrant Cloud free tier: 1 node, 1GiB RAM, 4GiB disk,
    # 0.5 vCPU -- see hybrid-graphrag-architecture.md §5. The store must run
    # with vectors/HNSW graph on disk and quantized, never RAM-resident.) ---
    qdrant_cluster_endpoint: str = ""
    qdrant_api_key: str = ""
    qdrant_collection: str = "evidence_hybrid"
    dense_model_query: str = "ncbi/MedCPT-Query-Encoder"
    dense_model_doc: str = "ncbi/MedCPT-Article-Encoder"
    dense_vector_size: int = 768
    sparse_model: str = "naver/splade-cocondenser-ensembledistil"
    chunk_size: int = Field(default=400, description="Word chunk size for evidence docs")
    chunk_overlap: int = Field(default=50, description="Overlap between chunks, in words")
    rrf_k: int = Field(default=60, description="RRF fusion constant")
    qdrant_prefetch_limit: int = Field(
        default=25, description="Candidates to prefetch per index before RRF fusion"
    )

    # -- Agent (agent-architecture.md) -------------------------------------
    openai_api_key: str = ""
    model_gpt_4_1: str = Field(
        default="gpt-4.1",
        description="OpenAI model id used by the retrieval agent (agent-architecture.md §9/§10)",
    )
    groq_api_key: str = ""
    model_gpt_oss: str = Field(
        default="openai/gpt-oss-120b",
        description="Groq-hosted model id used by the retrieval agent",
    )
    agent_top_k_paths: int = Field(
        default=15, description="Candidate diseases (one best path each) kept after ProposePaths ranking"
    )
    canonicalize_diseases: bool = Field(
        default=True,
        description="Resolve disease ids/names to canonical OpenTargets concepts at ingestion "
        "(sbd/feature-disease-canonicalization)",
    )
    disease_cache_path: str = Field(
        default="", description="Disease resolver cache file; empty = data/disease_cache.json"
    )
    mask_known_indications: bool = Field(
        default=False,
        description="Withhold direct Drug->Disease labels (graph and clinical_trial chunks) from the agent "
        "(sbd/feature-indication-masking)",
    )
    agent_final_n: int = Field(
        default=10, description="Maximum associations in the final answer (rest kept only in PipelineResult.pool)"
    )
    agent_evidence_per_path: int = Field(
        default=4, description="Qdrant hits fetched per candidate path in GatherEvidence"
    )
    agent_open_search_k: int = Field(
        default=10, description="Qdrant hits fetched by the OpenSearch fallback node"
    )
    agent_synth_retries: int = Field(
        default=1, description="SelfCheck -> Synthesize correction retries (agent-architecture.md §2)"
    )
    agent_top_n_results: int = Field(
        default=10, description="Rows shown in the final confidence-ranked table"
    )

    # -- Retrieval funnel (sbd/feature-retrieval-funnel) -------------------------
    funnel_candidate_pool: int = Field(default=100, description="Maximum candidates kept after fusion and grouping")
    funnel_shortlist_n: int = Field(default=30, description="Maximum candidates sent to evidence retrieval and the judge")
    funnel_vector_k: int = Field(default=40, description="Chunks fetched by the vector-first generator")
    funnel_rrf_k: int = Field(default=60, description="Reciprocal-rank-fusion constant for the funnel")
    funnel_evidence_per_candidate: int = Field(default=3, description="Chunks retrieved per short-list candidate")

    funnel_rank_fusion_k: int = Field(
        default=10, description="RRF constant fusing the listwise judge rank with the evidence-score rank (0 = judge rank only)"
    )

    agent_mmr_lambda: float = Field(
        default=1.0, description="MMR trade-off for the final order: lambda*relevance - (1-lambda)*max cosine similarity "
        "(SapBERT disease embeddings) to answers already placed. 1.0 = off, the default: on aspirin 0.7 moved fever into the "
        "top 10 but did not change CTD hits@10 (8) and lowered AP@30 0.84 -> 0.79 (sbd/feature-literature-relation-layer F8)"
    )

    # -- Literature relation layer (sbd/feature-literature-relation-layer) -------
    pubtator_enabled: bool = Field(default=True, description="Ingest PubTator3 treat/cause relation counts at build time")
    pubtator_max_diseases: int = Field(default=120, description="Top treat relations (by publication count) kept per drug")
    pubtator_min_publications: int = Field(default=5, description="Minimum articles for a treat relation to be kept")
    pubtator_min_cause_publications: int = Field(
        default=50, description="Cause relations for diseases outside the kept treat set are written only above this count"
    )
    pubtator_evidence_diseases: int = Field(default=60, description="Top treat relations that get evidence articles fetched")
    pubtator_evidence_per_disease: int = Field(default=3, description="Evidence articles (PMID + sentence) per relation")

    # -- Judge and selection (sbd/feature-judge-selection) ----------------------
    judge_concurrency: int = Field(default=5, description="Candidates judged concurrently")
    judge_chunk_chars: int = Field(default=900, description="Characters of each retrieved chunk shown to the judge")
    judge_listwise_chunk_chars: int = Field(
        default=450, description="Chunk characters in listwise mode: 30 packets at 900 chars made a 143k-char prompt and the "
        "model returned only 5-10 of 30 items (2026-12-01)"
    )
    agent_known_head: int = Field(
        default=0, description="Reserve the first N answers for known indications (approved or investigational) that have "
        "literature evidence (a positive literature edge or a validly cited chunk). 0 = off. The known cap applies to the rest."
    )
    agent_known_cap: int = Field(
        default=5, description="Maximum approved-indication plus literature-reported answers among the final top 10"
    )

    # -- Concept clustering (sbd/feature-concept-clustering) --------------------
    link_concepts: bool = Field(
        default=False,
        description="After the Neo4j write, link diseases: SUBCLASS_OF from stored ancestors and SIMILAR_TO "
        "from name embeddings. Off until a manual run has been reviewed.",
    )
    entity_embedding_model: str = Field(
        default="cambridgeltl/SapBERT-from-PubMedBERT-fulltext", description="Encoder for disease-name embeddings"
    )
    entity_embedding_dim: int = Field(default=768, description="Dimension of the entity embedding model")
    disease_vector_index: str = Field(default="disease_embedding", description="Neo4j vector index name")
    similar_to_top_k: int = Field(default=5, description="Nearest neighbours considered per disease")
    similar_to_min_score: float = Field(
        default=0.75, description="Minimum cosine score for a SIMILAR_TO link (uncalibrated; 0.85 linked nothing on the aspirin graph, review the audit)"
    )
    similar_to_mutual: bool = Field(
        default=True, description="Require each disease to be in the other's top-k for a SIMILAR_TO link"
    )

    # -- Literature graph extraction (sbd/feature-literature-graph-extraction) --
    extract_literature_graph: bool = Field(
        default=False,
        description="Extract typed drug-disease/gene edges from PubMed/PharmGKB chunks with LLMGraphTransformer "
        "at ingestion. Off until a manual run has been reviewed.",
    )
    extraction_provider: str = Field(
        default="openai", description="LLM provider for the extractor: 'openai' or 'groq'"
    )
    extraction_model: str = Field(
        default="",
        description="Model id for the extractor; empty = gpt-4.1-mini (openai) or model_gpt_oss (groq)",
    )
    extraction_concurrency: int = Field(default=4, description="Chunks sent to the extractor concurrently")
    extraction_max_chunks: int = Field(default=60, description="Maximum chunks extracted per drug")
    extraction_cache_path: str = Field(
        default="", description="Raw extraction cache file; empty = data/extraction_cache.json"
    )
    extraction_schema_version: str = Field(
        default="1", description="Bump to invalidate the extraction cache when the schema changes"
    )

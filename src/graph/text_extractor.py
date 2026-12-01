"""Literature graph extraction (sbd/feature-literature-graph-extraction).

``LLMGraphTransformer`` reads each prose chunk and proposes typed relationships. It is only the
extractor: it returns free-text node names (title-cased) and string properties, does no entity
resolution and verifies nothing. Everything that makes the output trustworthy is the grounding gate
in this module, applied to every relationship before it can reach Neo4j:

    quote verbatim in the chunk -> valid polarity/strength -> subject is the ingested drug
    -> object resolves to a canonical graph node (disease via ``DiseaseResolver``, gene/pathway by
    match against nodes already in the graph)

A relationship that fails is dropped and counted, never repaired. Unresolved disease/gene/pathway
mentions are quarantined (written as ``Unresolved`` nodes, never read by ranking). The audit
counters are the only quality signal, so they are always returned.

Note: ``langchain-experimental`` is unmaintained. It is imported lazily and isolated behind
``LiteratureExtractor`` so another extractor producing ``RawTriple`` can replace it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from src.config.settings import Settings
from src.data.disease_resolver import DiseaseResolver, ResolvedDisease, merge_resolved
from src.data.normalizer import NormalizedDrug
from src.graph.builder import GraphBuilder, KnowledgeGraph
from src.schemas.extraction import (
    BAD_PROPERTY,
    COMBINATION_DRUG,
    BAD_QUOTE,
    BAD_RELATION,
    OTHER_DRUG,
    UNRESOLVED_DISEASE,
    UNRESOLVED_GENE,
    UNRESOLVED_PATHWAY,
    ExtractionAudit,
    ExtractionResult,
    RawTriple,
)
from src.schemas.graph import Entity, EntityType, GraphEdge
from src.vector.chunker import EvidenceChunk
from src.vector.entity_tagger import edge_id_of

logger = logging.getLogger(__name__)

SOURCE_API = "llm_extract"
EVIDENCE_TYPE = "literature_extracted"
PROMPT_VERSION = "2"
_DATA_DIR = Path(__file__).resolve().parents[2] / "data"

ALLOWED_NODES = ["Drug", "Gene", "Disease", "Pathway"]
ALLOWED_RELATIONSHIPS: list[tuple[str, str, str]] = [
    ("Drug", "TREATS", "Disease"),
    ("Drug", "PREVENTS", "Disease"),
    ("Drug", "INHIBITS", "Gene"),
    ("Drug", "ACTIVATES", "Gene"),
    ("Drug", "CAUSES", "Disease"),
    ("Drug", "CONTRAINDICATED_FOR", "Disease"),
    ("Drug", "NO_EFFECT_ON", "Disease"),
    ("Gene", "ASSOCIATED_WITH", "Disease"),
    ("Gene", "PART_OF", "Pathway"),
]
RELATIONSHIP_PROPERTIES = ["polarity", "quote", "evidence_strength"]
INSTRUCTIONS = (
    "Extract only relationships the text explicitly states; never infer. For every relationship set `quote` "
    "to the single supporting sentence copied verbatim from the text, `polarity` to one of positive, negative "
    "or neutral, and `evidence_strength` to one of high, medium or low. CAUSES is only for harms the drug "
    "produces; a drug that reduces, prevents or treats a condition is never CAUSES. Use NO_EFFECT_ON only when "
    "the text states the drug had no effect. A Disease is a disease, disorder or clinical condition; never use a drug effect or "
    "property (analgesia, anticoagulation, anti-inflammatory action), a drug class or a procedure as a Disease. The Drug in a "
    "relationship must be one single drug; do not create a Drug for a combination, regimen or therapy that includes other agents."
)

# Relation -> edge-type string accepted by ``EdgeType`` (lower-case value).
_RELATION_TO_EDGE = {
    "TREATS": "treats",
    "PREVENTS": "prevents",
    "INHIBITS": "inhibits",
    "ACTIVATES": "activates",
    "CAUSES": "causes",
    "CONTRAINDICATED_FOR": "contraindicated_for",
    "NO_EFFECT_ON": "no_effect_on",
    "ASSOCIATED_WITH": "associated_with",
    "PART_OF": "participates_in",
}
_ALLOWED_TRIPLES = {(s, r, o) for s, r, o in ALLOWED_RELATIONSHIPS}
_POLARITY = {"positive": "positive", "negative": "negative", "neutral": "neutral"}
_STRENGTH_RANK = {"low": 0, "medium": 1, "high": 2}
# Ordinal mapping only; it is not a calibrated probability.
_STRENGTH_SCORE = {"high": 0.9, "medium": 0.6, "low": 0.3}
_MAX_QUOTES = 3
_MIN_SYNONYM_LEN = 4
# A Drug subject naming a combination or regimen ("Ticagrelor Plus Aspirin") must not be credited to the ingested drug alone.
_COMBINATION_RE = re.compile(
    r"\b(?:plus|and|with|without|combined|combination|followed|versus|vs|or|then)\b|[+/&,;]", re.IGNORECASE
)
# PharmGKB records are structured variant annotations ("rs7572857 (CEP68); aspirin; Asthma (level 3 Toxicity)") that already become
# graph edges from their fields; extracting them produced PMID-less edges and SNP ids as "genes" (first live run).
_EXTRACTABLE_SOURCES = {"pubmed"}


def _squash(text: str) -> str:
    """Lower-case and collapse whitespace; used for the verbatim-quote check."""
    return " ".join(text.lower().split())


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def _gene_key(text: str) -> str:
    """Case- and punctuation-insensitive key: the transformer title-cases ids ("Nf-Kb")."""
    return re.sub(r"[^A-Z0-9]+", "", text.upper())


class _Transformer(Protocol):
    async def aconvert_to_graph_documents(self, documents: list[Any], config: Any = None) -> list[Any]: ...


def resolve_extraction_model(settings: Settings) -> str:
    """Model id the extractor uses: the explicit setting, else the provider's default."""
    if settings.extraction_model:
        return settings.extraction_model
    return settings.model_gpt_oss if settings.extraction_provider == "groq" else "gpt-4.1-mini"


def build_transformer(settings: Settings) -> _Transformer:
    """The real ``LLMGraphTransformer`` over OpenAI or Groq (lazy import; the package is deprecated)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from langchain_experimental.graph_transformers import LLMGraphTransformer

    model = resolve_extraction_model(settings)
    if settings.extraction_provider == "groq":
        from langchain_groq import ChatGroq

        # Groq's on-demand tier caps tokens per minute (8000 for gpt-oss-120b at the time of writing), so retry generously.
        llm = ChatGroq(model=model, temperature=0, api_key=settings.groq_api_key or None, max_retries=8)
    elif settings.extraction_provider == "openai":
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(model=model, temperature=0, api_key=settings.openai_api_key or None)
    else:
        raise ValueError(f"Unknown extraction_provider '{settings.extraction_provider}' (use 'openai' or 'groq')")
    return LLMGraphTransformer(
        llm=llm,
        allowed_nodes=ALLOWED_NODES,
        allowed_relationships=ALLOWED_RELATIONSHIPS,
        relationship_properties=RELATIONSHIP_PROPERTIES,
        strict_mode=True,
        additional_instructions=INSTRUCTIONS,
    )


class LiteratureExtractor:
    def __init__(
        self,
        settings: Settings | None = None,
        resolver: DiseaseResolver | None = None,
        transformer: _Transformer | None = None,
        cache_path: Path | None = None,
    ) -> None:
        self._settings = settings or Settings()
        self._resolver = resolver
        self._transformer = transformer
        self._cache_path = cache_path or Path(
            self._settings.extraction_cache_path or (_DATA_DIR / "extraction_cache.json")
        )
        self._cache: dict[str, list[dict]] = {}
        self._load_cache()

    # -- cache ----------------------------------------------------------

    def _load_cache(self) -> None:
        try:
            self._cache = json.loads(self._cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._cache = {}

    def _save_cache(self) -> None:
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._cache_path.write_text(json.dumps(self._cache), encoding="utf-8")
        except OSError:
            logger.warning("Could not write extraction cache to %s", self._cache_path)

    def _cache_key(self, text: str) -> str:
        raw = "|".join(
            [text, self._settings.extraction_schema_version, f"{self._settings.extraction_provider}:{resolve_extraction_model(self._settings)}", PROMPT_VERSION]
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    # -- public ---------------------------------------------------------

    async def run(
        self, chunks: list[EvidenceChunk], graph: KnowledgeGraph, norm: NormalizedDrug
    ) -> ExtractionResult:
        result = ExtractionResult()
        audit = result.audit

        selected = [
            c for c in chunks if c.payload.get("source") in _EXTRACTABLE_SOURCES and c.text.strip()
        ]
        cap = self._settings.extraction_max_chunks
        audit.chunks_skipped_cap = max(0, len(selected) - cap)
        selected = selected[:cap]
        audit.chunks_total = len(selected)

        raw_by_chunk = await self._extract_raw(selected, audit)
        self._save_cache()

        texts = {c.chunk_id: c.text for c in selected}
        await self._ground(raw_by_chunk, texts, graph, norm, result)
        return result

    # -- extraction -----------------------------------------------------

    async def _extract_raw(
        self, chunks: list[EvidenceChunk], audit: ExtractionAudit
    ) -> dict[str, list[RawTriple]]:
        out: dict[str, list[RawTriple]] = {}
        todo: list[EvidenceChunk] = []
        for chunk in chunks:
            cached = self._cache.get(self._cache_key(chunk.text))
            if cached is not None:
                audit.chunks_cached += 1
                out[chunk.chunk_id] = [self._retarget(RawTriple.from_dict(d), chunk) for d in cached]
            else:
                todo.append(chunk)

        if not todo:
            return out

        try:
            if self._transformer is None:
                self._transformer = build_transformer(self._settings)
        except Exception:
            logger.exception("Could not build LLMGraphTransformer; skipping extraction")
            audit.chunks_errored += len(todo)
            return out

        # Groq's token-per-minute cap makes parallel requests fail with 429s, so it runs one chunk at a time.
        concurrency = 1 if self._settings.extraction_provider == "groq" else max(1, self._settings.extraction_concurrency)
        sem = asyncio.Semaphore(concurrency)

        async def one(chunk: EvidenceChunk) -> None:
            async with sem:
                try:
                    triples = await self._transform_chunk(chunk)
                except Exception:
                    logger.exception("Extraction failed for chunk %s", chunk.chunk_id)
                    audit.chunks_errored += 1
                    return
            self._cache[self._cache_key(chunk.text)] = [t.to_dict() for t in triples]
            out[chunk.chunk_id] = triples

        await asyncio.gather(*(one(c) for c in todo))
        return out

    async def _transform_chunk(self, chunk: EvidenceChunk) -> list[RawTriple]:
        from langchain_core.documents import Document

        pmid = chunk.payload.get("pmid") or None
        doc = Document(page_content=chunk.text, metadata={"chunk_id": chunk.chunk_id, "pmid": pmid})
        graph_docs = await self._transformer.aconvert_to_graph_documents([doc])
        triples: list[RawTriple] = []
        for gd in graph_docs:
            for rel in gd.relationships:
                triples.append(
                    RawTriple(
                        chunk_id=chunk.chunk_id,
                        pmid=pmid,
                        subject=str(rel.source.id),
                        subject_type=str(rel.source.type),
                        relation=str(rel.type),
                        obj=str(rel.target.id),
                        obj_type=str(rel.target.type),
                        props={str(k): str(v) for k, v in (rel.properties or {}).items()},
                    )
                )
        return triples

    @staticmethod
    def _retarget(triple: RawTriple, chunk: EvidenceChunk) -> RawTriple:
        """Cached triples are keyed by text; point them at this run's chunk id and pmid."""
        triple.chunk_id = chunk.chunk_id
        triple.pmid = chunk.payload.get("pmid") or None
        return triple

    # -- grounding gate -------------------------------------------------

    async def _ground(
        self,
        raw_by_chunk: dict[str, list[RawTriple]],
        texts: dict[str, str],
        graph: KnowledgeGraph,
        norm: NormalizedDrug,
        result: ExtractionResult,
    ) -> None:
        audit = result.audit
        drug_id = GraphBuilder._drug_id(norm)
        drug_names = self._drug_names(graph, norm, drug_id)
        gene_index = {
            _gene_key(e.label): e.id for e in graph.entities_by_type(EntityType.TARGET) if _gene_key(e.label)
        }
        pathway_index = {
            _norm(e.label): e.id for e in graph.entities_by_type(EntityType.PATHWAY) if _norm(e.label)
        }

        # Pass 1: cheap checks. Survivors carry what the object resolution still needs.
        survivors: list[tuple[RawTriple, str, str, str]] = []  # triple, relation, polarity, strength
        for chunk_id, triples in raw_by_chunk.items():
            haystack = _squash(texts.get(chunk_id, ""))
            for t in triples:
                audit.proposed += 1
                relation = t.relation.strip().upper().replace(" ", "_")
                if (t.subject_type.capitalize(), relation, t.obj_type.capitalize()) not in _ALLOWED_TRIPLES:
                    audit.dropped[BAD_RELATION] += 1
                    continue
                quote = _squash(t.props.get("quote", ""))
                if not quote or quote not in haystack:
                    audit.dropped[BAD_QUOTE] += 1
                    continue
                polarity = _POLARITY.get(t.props.get("polarity", "").strip().lower())
                strength = t.props.get("evidence_strength", "").strip().lower()
                if polarity is None or strength not in _STRENGTH_RANK:
                    audit.dropped[BAD_PROPERTY] += 1
                    continue
                if t.subject_type.capitalize() == "Drug":
                    if not self._is_ingested_drug(t.subject, drug_names):
                        audit.dropped[OTHER_DRUG] += 1
                        continue
                    if _COMBINATION_RE.search(t.subject):
                        audit.dropped[COMBINATION_DRUG] += 1
                        continue
                survivors.append((t, relation, polarity, strength))

        # Pass 2: resolve diseases in one batch.
        disease_names = sorted({t.obj if t.obj_type.capitalize() == "Disease" else t.subject
                                for t, *_ in survivors
                                if "Disease" in (t.subject_type.capitalize(), t.obj_type.capitalize())})
        concepts = await self._resolve_diseases(disease_names)

        # Pass 3: resolve endpoints, build per-triple edges, then aggregate.
        grouped: dict[tuple[str, str, str], list[tuple[RawTriple, str, str]]] = {}
        seen_unresolved: set[tuple[str, str, str]] = set()
        new_entities: dict[str, Entity] = {}

        def quarantine(mention: str, kind: str, chunk_id: str, reason: str) -> None:
            audit.dropped[reason] += 1
            key = (_norm(mention), kind, chunk_id)
            if key in seen_unresolved:
                return
            seen_unresolved.add(key)
            audit.quarantined += 1
            result.unresolved.append({"mention": mention, "type": kind, "chunk_id": chunk_id})

        for t, relation, polarity, strength in survivors:
            ends: dict[str, str] = {}
            ok = True
            for mention, kind, side in ((t.subject, t.subject_type.capitalize(), "s"),
                                        (t.obj, t.obj_type.capitalize(), "o")):
                if kind == "Drug":
                    ends[side] = drug_id
                elif kind == "Disease":
                    concept = concepts.get(mention)
                    if concept is None:
                        quarantine(mention, "Disease", t.chunk_id, UNRESOLVED_DISEASE)
                        ok = False
                        break
                    node_id = f"DISEASE:{concept.canonical_id}"
                    ends[side] = node_id
                    if node_id not in graph.entities and node_id not in new_entities:
                        new_entities[node_id] = self._disease_entity(node_id, concept)
                elif kind == "Gene":
                    node_id = gene_index.get(_gene_key(mention))
                    if node_id is None:
                        quarantine(mention, "Gene", t.chunk_id, UNRESOLVED_GENE)
                        ok = False
                        break
                    ends[side] = node_id
                else:  # Pathway
                    node_id = pathway_index.get(_norm(mention))
                    if node_id is None:
                        quarantine(mention, "Pathway", t.chunk_id, UNRESOLVED_PATHWAY)
                        ok = False
                        break
                    ends[side] = node_id
            if not ok:
                continue
            grouped.setdefault((ends["s"], relation, ends["o"]), []).append((t, polarity, strength))

        extracted_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for (source_id, relation, target_id), items in grouped.items():
            edge = self._aggregate(source_id, relation, target_id, items, extracted_at)
            result.edges.append(edge)
            audit.written_by_type[relation] += 1
            eid = edge_id_of(edge)
            for chunk_id in edge.chunk_ids:
                result.chunk_edge_ids.setdefault(chunk_id, set()).add(eid)
        result.new_entities = list(new_entities.values())

    # -- helpers --------------------------------------------------------

    @staticmethod
    def _drug_names(graph: KnowledgeGraph, norm: NormalizedDrug, drug_id: str) -> set[str]:
        names = {norm.preferred_name or "", norm.query or ""}
        entity = graph.entities.get(drug_id)
        if entity is not None:
            names.add(entity.label)
        out = {_norm(n) for n in names if n and len(_norm(n)) >= _MIN_SYNONYM_LEN}
        out |= {_norm(s) for s in norm.synonyms if len(_norm(s)) >= _MIN_SYNONYM_LEN}
        return {n for n in out if n}

    @staticmethod
    def _is_ingested_drug(subject: str, drug_names: set[str]) -> bool:
        """Whole-word containment, so "Low-Dose Aspirin" matches "aspirin" and "Hydroxyurea" does not."""
        text = f" {_norm(subject)} "
        return any(f" {name} " in text for name in drug_names)

    async def _resolve_diseases(self, names: list[str]) -> dict[str, ResolvedDisease | None]:
        if not names:
            return {}
        if self._resolver is None:
            self._resolver = DiseaseResolver(self._settings)
        try:
            resolved = await self._resolver.resolve_many([(None, n) for n in names])
            merged = merge_resolved(r for r in resolved.values() if r is not None)
        except Exception:
            logger.exception("Disease resolution failed during extraction; all disease mentions quarantined")
            return {n: None for n in names}
        out: dict[str, ResolvedDisease | None] = {}
        for n in names:
            r = resolved.get((None, n))
            out[n] = merged.get(r.canonical_id, r) if r is not None else None
        return out

    @staticmethod
    def _disease_entity(node_id: str, concept: ResolvedDisease) -> Entity:
        return Entity(
            id=node_id,
            type=EntityType.DISEASE,
            label=concept.label,
            attrs={
                "disease_ontology_id": concept.canonical_id,
                "canonical": True,
                "mesh_ids": concept.mesh_ids,
                "umls_cuis": concept.umls_cuis,
                "ancestors": concept.ancestors,
                "source_ids": [SOURCE_API],
            },
        )

    def _aggregate(
        self,
        source_id: str,
        relation: str,
        target_id: str,
        items: list[tuple[RawTriple, str, str]],
        extracted_at: str,
    ) -> GraphEdge:
        chunk_ids = list(dict.fromkeys(t.chunk_id for t, _, _ in items))
        pmids = list(dict.fromkeys(t.pmid for t, _, _ in items if t.pmid))
        quotes: list[str] = []
        for t, _, _ in items:
            q = t.props.get("quote", "").strip()
            if q and q not in quotes:
                quotes.append(q)
        polarities = {p for _, p, _ in items}
        strongest = max((s for _, _, s in items), key=lambda s: _STRENGTH_RANK[s])
        return GraphEdge(
            source_id=source_id,
            target_id=target_id,
            relationship=_RELATION_TO_EDGE[relation],
            source_api=SOURCE_API,
            evidence_snippet=quotes[0] if quotes else None,
            pmid=pmids[0] if pmids else None,
            normalized_score=_STRENGTH_SCORE[strongest],
            evidence_type=EVIDENCE_TYPE,
            pmids=pmids,
            chunk_ids=chunk_ids,
            quotes=quotes[:_MAX_QUOTES],
            polarity=polarities.pop() if len(polarities) == 1 else "conflicting",
            evidence_strength=strongest,
            support_count=len(chunk_ids),
            extractor_model=resolve_extraction_model(self._settings),
            extracted_at=extracted_at,
        )


def merge_into_graph(graph: KnowledgeGraph, result: ExtractionResult) -> None:
    """Add accepted entities and edges to the in-memory graph."""
    for entity in result.new_entities:
        graph.add_entity(entity)
    for edge in result.edges:
        graph.add_edge(edge)

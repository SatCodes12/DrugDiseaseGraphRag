"""Retrieval pipeline: Overview -> ProposePaths -> GatherEvidence -> OpenSearch
-> Synthesize -> SelfCheck (agent-architecture.md §2).

Implemented as a plain async orchestrator over typed dataclasses, one per
stage in that design, rather than literally instantiating
``pydantic_graph.Graph``: the installed ``pydantic-graph`` 2.54.0 ships a
fork/join/decision *builder* API (``GraphBuilder().node(...).add_edge(...)``)
that is materially different from -- and considerably more involved than --
the simple "node's return type picks the next node" shape the architecture
doc assumed from the library's own docs. Reimplementing this linear,
mostly-sequential flow on top of that builder would add real API-mismatch
risk for no behavioural gain, since nothing here forks, joins, or needs
replay/checkpointing. The stage boundaries, typed state, and transitions
below are the same ones specified in the architecture doc -- just expressed
as a function per stage instead of a ``BaseNode`` subclass per stage. Porting
to ``GraphBuilder`` later, if durability/checkpointing is ever needed, does
not require redesigning anything here.

Only ``Synthesize`` calls an LLM (one ``pydantic_ai.Agent.run`` per attempt,
no model-initiated tool loop): every other stage is deterministic retrieval
code that already ran before the model sees anything, so the model only ever
reasons over evidence the pipeline has already joined across Neo4j and
Qdrant by shared entity IDs (architecture doc §1, §6).
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.models import Model

from src.config.settings import Settings
from src.data.normalizer import DrugNormalizer, NormalizedDrug
from src.data.pubmed import PubMedClient
from src.graph.builder import GraphBuilder as GraphIdBuilder
from src.retrieval.graph_tools import DrugOverview, KnownIndication, Neo4jGraphReader, RankedPath
from src.retrieval.pmid_tools import validate_pmids
from src.retrieval.vector_tools import get_path_evidence, search_literature
from src.schemas.evidence import EvidenceSource
from src.schemas.prediction import (
    DrugDiseasePrediction,
    ScoredAssociation,
    merge_duplicate_associations,
    rank_key,
)
from src.vector.store import HybridVectorStore

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# State + result
# ------------------------------------------------------------------

@dataclass
class RetrievalState:
    drug_query: str
    norm: NormalizedDrug
    drug_id: str
    overview: DrugOverview | None = None
    known_indications: list[KnownIndication] = field(default_factory=list)
    candidate_paths: list[RankedPath] = field(default_factory=list)
    open_search_hits: list = field(default_factory=list)
    masked: bool = False  # known indications withheld (sbd/feature-indication-masking)
    stage_log: list[str] = field(default_factory=list)

    def log(self, msg: str) -> None:
        logger.info(msg)
        self.stage_log.append(msg)


@dataclass
class SelfCheckReport:
    verified_edge_ids: set[str] = field(default_factory=set)
    invalid_edge_ids: set[str] = field(default_factory=set)
    verified_pmids: set[str] = field(default_factory=set)
    invalid_pmids: set[str] = field(default_factory=set)
    retries_used: int = 0


@dataclass
class PipelineResult:
    prediction: DrugDiseasePrediction
    state: RetrievalState
    self_check: SelfCheckReport
    elapsed_seconds: float
    # Full ranked list before the top-N cut, for wide metrics (Recall@50, AUPRC).
    pool: list[ScoredAssociation] = field(default_factory=list)


# ------------------------------------------------------------------
# Prompt construction
# ------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a biomedical evidence-synthesis agent. You do NOT have tools -- all \
retrieval has already run. Your only job is to read the evidence block you \
are given and produce a DrugDiseasePrediction.

The knowledge graph captures drug -> disease two different ways, and the \
evidence block gives you both, labeled separately -- do not confuse them:
1. KNOWN INDICATIONS -- direct Drug -> Disease edges already recorded in the \
   graph (from OpenTargets' known-drug data). This is a direct label, not a \
   mechanism: it means "this is already known/approved", not "here is why".
2. CANDIDATE GRAPH PATHS -- Drug -> Target -> Disease (and sometimes Pathway) \
   paths found by traversing the graph, each with a path_score and a list of \
   edges. This IS mechanistic: it shows the target/pathway reasoning.
3. LITERATURE EVIDENCE -- PubMed/PharmGKB text chunks, either attached to a \
   specific candidate path or from an open-ended search when the graph had \
   nothing for this drug.
Every edge in (1) and (2) has a `graph_edge_id` string.

RULES
-----
- If a disease appears in KNOWN INDICATIONS, say so explicitly in that \
  association's reasoning/summary -- don't present a known indication as if \
  you discovered it mechanistically. If you ALSO have a candidate graph path \
  or literature for that same disease, report that chain too (mechanistic \
  evidence is more useful than the label alone); if you have nothing but the \
  label, you may still report it, but its evidence_chain's edge should cite \
  the INDICATED_FOR graph_edge_id and its relationship, not a fabricated one.
- For every MechanisticEdge you write, if it corresponds exactly to one of \
  the graph edges given to you, copy its `graph_edge_id` string VERBATIM into \
  the `graph_edge_id` field. If it does not correspond to a given graph edge \
  (e.g. you inferred it from literature text alone), leave `graph_edge_id` null.
- Do NOT invent a graph_edge_id. Do NOT invent PMIDs -- only cite a `pmid` that \
  appears in the evidence block.
- Prefer associations backed by a graph path with real literature evidence \
  over literature-only chains, but literature-only chains are allowed and \
  should be reported with a lower confidence and no graph_edge_id.
- Include every disease with non-trivial evidence, even low-confidence ones.
- A Target-Disease edge (for example from DisGeNET) only shows that a gene is \
  linked to a disease; it does NOT show that the drug treats it. Do not rank a \
  disease highly on that basis alone. Weigh whether the drug's action on the \
  target (inhibition or activation) plausibly counteracts the disease mechanism, \
  and prefer diseases with literature support or a known indication.
- disease_name must be the plain disease name only. Never append annotations \
  such as "(known indication)"; the pipeline tracks that separately. Report \
  each disease once, using one name for it.
- confidence: 0.0-1.0, reflecting strength of evidence that the drug is \
  therapeutically relevant. predicted: true only if you believe the \
  association is therapeutically relevant.
- reasoning: a concise 2-4 sentence summary of your overall analysis.
- Do not use emojis anywhere in the output.
"""


_ASSESS_PROMPT = """You are a biomedical evidence-assessment agent. You are given a drug and a list of candidate disease answers. For EACH answer you are also given the graph paths Drug -INHIBITS-> Target -ASSOCIATED_WITH-> Disease that were searched for that disease (possibly none).

For every answer return a final confidence (0.0-1.0) and a justification of 1-3 sentences. Confidence is the likelihood that the drug is therapeutically relevant for the disease, NOT how strongly a gene is linked to the disease: a gene-disease association alone (for example from DisGeNET) shows the disease is connected to a target, not that the drug treats it, so it must not raise confidence on its own. The answer header may show a DisGeNET gene-disease score; treat it as one weak input, not as the confidence. Each answer is labelled predicted=true/false (the earlier therapeutic judgement) and KNOWN INDICATION yes/no. Rules: (1) predicted=false means confidence must stay low (at most 0.3), whatever the paths show; (2) a KNOWN INDICATION is established therapeutic use, so do not lower its confidence just because no inhibition path was found -- say in the justification that it is a known indication and that no inhibition path was found; (3) for other answers, multiple targets, multiple independent sources, high scores and supporting literature raise confidence, and no inhibition path with no literature means low confidence. Name the target(s) and edge sources/scores you relied on. Do not invent paths, targets or scores. Each path is followed by literature excerpts retrieved for it: use them to support or weaken the justification, quoting the key finding and citing the PMID, and list every PMID you relied on in cited_pmids. Cite only PMIDs shown in the input; if there is no literature for an answer, say so. Return exactly one assessment per answer, using the disease name exactly as given. Do not use emojis.
"""


# Answers the synthesize stage judged not therapeutic must never outrank predicted ones.
_NOT_PREDICTED_MAX_CONFIDENCE = 0.3


class AnswerAssessment(BaseModel):
    disease_name: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    justification: str
    cited_pmids: list[str] = Field(default_factory=list)


class AssessmentBatch(BaseModel):
    assessments: list[AnswerAssessment]


def _norm_name(name: str) -> str:
    return " ".join(name.lower().split())


def _disgenet_score(paths: list[RankedPath]) -> float | None:
    """Highest DisGeNET score across the Target -> Disease edges of ``paths``.

    Deterministic: read straight off the graph edges the builder wrote from
    DisGeNET's GDA ``score``. ``None`` when no path has a DisGeNET edge.
    """
    scores = [
        e.normalized_score
        for p in paths
        for e in p.td_edges
        if e.source_api == EvidenceSource.DISGENET.value and e.normalized_score is not None
    ]
    return max(scores) if scores else None


def _format_inhibition_paths(assoc, paths: list[RankedPath], is_known_indication: bool = False) -> str:
    score = f"{assoc.disgenet_score:.3f}" if assoc.disgenet_score is not None else "none"
    header = (
        f"ANSWER: {assoc.disease_name} (initial confidence {assoc.confidence:.2f}, "
        f"DisGeNET gene-disease score {score}, "
        f"predicted={str(assoc.predicted).lower()}, "
        f"KNOWN INDICATION {'yes' if is_known_indication else 'no'})"
    )
    if not paths:
        return f"{header}\n  Drug-INHIBITS->Target-ASSOCIATED_WITH->Disease paths: none found"
    lines = [header, f"  Drug-INHIBITS->Target-ASSOCIATED_WITH->Disease paths ({len(paths)}):"]
    for p in paths:
        dt = "; ".join(f"{e.source_api} score={e.normalized_score}" for e in p.dt_edges)
        td = "; ".join(f"{e.source_api} score={e.normalized_score}" for e in p.td_edges)
        lines.append(
            f"  - Drug -INHIBITS-> {p.target_label} ({p.target_id}) [{dt}] "
            f"-ASSOCIATED_WITH-> {p.disease_label} [{td}]  path_score={p.path_score:.3f}"
        )
        if p.pathway_labels:
            lines.append(f"    Target participates in pathways: {', '.join(p.pathway_labels)}")
        if p.evidence:
            lines.append("    Literature for this path:")
            lines.extend(_format_evidence_chunk(c) for c in p.evidence)
        else:
            lines.append("    Literature for this path: (none found)")
    return "\n".join(lines)


def _pathway_trace(drug_name: str, paths: list[RankedPath]) -> list[str]:
    traces = []
    for p in paths:
        t = f"{drug_name} -INHIBITS-> {p.target_label} -ASSOCIATED_WITH-> {p.disease_label}"
        if p.pathway_labels:
            t += f"  [{p.target_label} -PARTICIPATES_IN-> {'; '.join(p.pathway_labels)}]"
        traces.append(t)
    return traces


async def _assess_answers(
    prediction: DrugDiseasePrediction,
    state: RetrievalState,
    graph_reader: Neo4jGraphReader,
    vector_store: HybridVectorStore,
    model: "Model | str",
    *,
    evidence_per_path: int = 3,
    max_paths_per_answer: int = 3,
    exclude_evidence_types: list[str] | None = None,
) -> None:
    """Search Drug-INHIBITS->Target-ASSOCIATED_WITH->Disease for each answer, feed the
    paths to the model, and set each association's confidence + justification."""
    if not prediction.associations:
        return

    assoc_paths: dict[int, list[RankedPath]] = {}
    if state.overview and state.overview.in_graph:
        all_paths = await asyncio.to_thread(
            graph_reader.find_inhibition_paths,
            state.drug_id,
            [a.disease_id for a in prediction.associations if a.disease_id],
            [a.disease_name for a in prediction.associations],
        )
        for i, a in enumerate(prediction.associations):
            name = _norm_name(a.disease_name)
            assoc_paths[i] = [
                p for p in all_paths
                if (a.disease_id and p.disease_id == a.disease_id) or _norm_name(p.disease_label) == name
            ]
    for i, a in enumerate(prediction.associations):
        a.inhibition_paths_found = len(assoc_paths.get(i, []))
        if not a.disease_id and assoc_paths.get(i):
            a.disease_id = assoc_paths[i][0].disease_id  # model left it empty; use the graph's id
        # Score from every path found, before truncating to the few shown to the model.
        a.disgenet_score = _disgenet_score(assoc_paths.get(i, []))  # informational only
        a.gene_pathway_found = "yes" if a.disgenet_score is not None else "no"
        assoc_paths[i] = assoc_paths.get(i, [])[:max_paths_per_answer]
        a.pathway_trace = _pathway_trace(prediction.drug_name, assoc_paths[i])

    # Literature from Qdrant for each kept inhibition path
    for paths in assoc_paths.values():
        for p in paths:
            p.evidence = await asyncio.to_thread(
                get_path_evidence, vector_store, p, k=evidence_per_path,
                exclude_evidence_types=exclude_evidence_types,
            )
    state.log(
        "AssessAnswers: inhibition paths found for "
        f"{sum(1 for a in prediction.associations if a.inhibition_paths_found)}/"
        f"{len(prediction.associations)} answers"
    )

    known_ids = {ind.edge_id() for ind in state.known_indications}
    known_flags = [
        any(e.graph_edge_id in known_ids for chain in a.evidence_chains for e in chain.edges if e.graph_edge_id)
        for a in prediction.associations
    ]
    blocks = [
        _format_inhibition_paths(a, assoc_paths.get(i, []), known_flags[i])
        for i, a in enumerate(prediction.associations)
    ]
    prompt = f"DRUG: {prediction.drug_name}\n\n" + "\n\n".join(blocks)
    agent: Agent[None, AssessmentBatch] = Agent(
        model=model, output_type=AssessmentBatch, instructions=_ASSESS_PROMPT, retries=2
    )
    batch = (await agent.run(prompt)).output
    by_name = {_norm_name(x.disease_name): x for x in batch.assessments}
    for a in prediction.associations:
        x = by_name.get(_norm_name(a.disease_name))
        if x:
            a.confidence = x.confidence if a.predicted else min(x.confidence, _NOT_PREDICTED_MAX_CONFIDENCE)
            a.justification = x.justification
            shown = {
                str(c.payload.get("pmid"))
                for ps in assoc_paths.values() for p in ps for c in p.evidence
                if c.payload.get("pmid")
            }
            a.literature_pmids = [m for m in x.cited_pmids if m in shown]
    prediction.associations.sort(key=rank_key, reverse=True)
    state.log(f"AssessAnswers: {len(by_name)} assessments applied")


def _format_evidence_chunk(chunk) -> str:
    payload = chunk.payload
    pmid = payload.get("pmid") or ""
    source = payload.get("source", "")
    text = chunk.text[:600]
    tag = f"[source={source} pmid={pmid} score={chunk.score:.3f}]"
    return f"  {tag} {text}"


def _format_known_indication(ind: KnownIndication) -> str:
    eid = ind.edge_id()
    return (
        f"- Disease: {ind.disease_label} ({ind.disease_id})  "
        f"(source={ind.source_api}, score={ind.normalized_score}, pmid={ind.pmid})  "
        f"graph_edge_id={eid}"
    )


def _format_path(path: RankedPath) -> str:
    lines = [
        f"- Target: {path.target_label} ({path.target_id})  ->  Disease: "
        f"{path.disease_label} ({path.disease_id})  [path_score={path.path_score:.3f}, "
        f"disease_degree={path.disease_degree}]"
    ]
    if len(path.supporting_targets) > 1:
        lines.append(f"    All drug targets linked to this disease: {', '.join(path.supporting_targets)}")
    if path.pathway_label:
        lines.append(f"    Pathway context: {path.pathway_label}")
    for e in path.dt_edges:
        eid = e.edge_id(path.drug_id, path.target_id)
        lines.append(
            f"    Drug-Target edge: {e.relationship} (source={e.source_api}, "
            f"score={e.normalized_score}, pmid={e.pmid})  graph_edge_id={eid}"
        )
    for e in path.td_edges:
        eid = e.edge_id(path.target_id, path.disease_id)
        lines.append(
            f"    Target-Disease edge: {e.relationship} (source={e.source_api}, "
            f"score={e.normalized_score}, pmid={e.pmid})  graph_edge_id={eid}"
        )
    if path.evidence:
        lines.append("    Literature evidence for this path:")
        for chunk in path.evidence:
            lines.append(_format_evidence_chunk(chunk))
    else:
        lines.append("    Literature evidence for this path: (none found)")
    return "\n".join(lines)


def _build_context_block(state: RetrievalState) -> str:
    parts = [f"DRUG: {state.norm.preferred_name or state.drug_query} (id={state.drug_id})"]

    ov = state.overview
    if ov and ov.in_graph:
        parts.append(
            f"GRAPH OVERVIEW: {ov.n_targets} targets, {ov.n_reachable_diseases} "
            f"target-reachable diseases, {ov.n_pathways} pathways, "
            f"{ov.n_known_indications} known OpenTargets indications (listed below)."
        )
    else:
        parts.append("GRAPH OVERVIEW: this drug was not found in the knowledge graph.")

    if state.known_indications:
        parts.append(f"\nKNOWN INDICATIONS ({len(state.known_indications)}) -- direct graph labels, not mechanisms:")
        parts.extend(_format_known_indication(i) for i in state.known_indications)
    elif state.masked:
        parts.append(
            "\nKNOWN INDICATIONS: withheld for this run (evaluation mode); "
            "do not infer anything from their absence."
        )
    else:
        parts.append("\nKNOWN INDICATIONS: none in the graph for this drug.")

    if state.candidate_paths:
        parts.append(f"\nCANDIDATE GRAPH PATHS ({len(state.candidate_paths)}):")
        parts.extend(_format_path(p) for p in state.candidate_paths)
    else:
        parts.append("\nCANDIDATE GRAPH PATHS: none found.")

    if state.open_search_hits:
        parts.append(f"\nOPEN LITERATURE SEARCH RESULTS ({len(state.open_search_hits)}):")
        parts.extend(_format_evidence_chunk(c) for c in state.open_search_hits)

    return "\n".join(parts)


# ------------------------------------------------------------------
# Pipeline
# ------------------------------------------------------------------

async def run_retrieval_pipeline(
    drug_name: str,
    *,
    settings: Settings,
    graph_reader: Neo4jGraphReader,
    vector_store: HybridVectorStore,
    pubmed_client: PubMedClient,
    model_id: "Model | str",
) -> PipelineResult:
    start = time.monotonic()
    state = RetrievalState(
        drug_query=drug_name,
        norm=NormalizedDrug(query=drug_name),
        drug_id="",
        masked=settings.mask_known_indications,
    )
    # Masked mode also drops clinical_trial chunks: the OpenTargets indication rows are indexed in Qdrant too.
    exclude = ["clinical_trial"] if settings.mask_known_indications else None
    state.log(
        "Mode: MASKED (known indications withheld from graph and vector retrieval)"
        if state.masked
        else "Mode: OPEN (known indications visible)"
    )

    # -- Overview: resolve the drug name against what ingestion already
    # wrote to Neo4j, rather than re-hitting PubChem/ChEMBL on every
    # retrieval run. Live normalization is only a fallback for a drug that
    # was never ingested (pipeline.py module docstring: retrieval should
    # only ever reason over evidence the stores already have). --
    resolved = await asyncio.to_thread(graph_reader.resolve_drug, drug_name)
    if resolved:
        norm = NormalizedDrug(
            query=drug_name,
            preferred_name=resolved["label"],
            chembl_id=resolved["chembl_id"],
            pubchem_cid=resolved["pubchem_cid"],
            inchi_key=resolved["inchi_key"],
            synonyms=resolved["synonyms"],
        )
        state.norm = norm
        state.drug_id = resolved["id"]
        state.log(f"Overview: resolved '{drug_name}' -> {state.drug_id} (from graph, no external API calls)")
    else:
        normalizer = DrugNormalizer(settings)
        norm = await normalizer.normalize(drug_name)
        state.norm = norm
        state.drug_id = GraphIdBuilder._drug_id(norm)
        state.log(
            f"Overview: resolved '{drug_name}' -> {state.drug_id} "
            "(via live PubChem/ChEMBL lookup -- not found in graph, likely not yet ingested)"
        )

    overview = await asyncio.to_thread(graph_reader.get_drug_overview, state.drug_id)
    state.overview = overview
    if overview.in_graph:
        state.log(
            f"Overview: {overview.n_targets} targets, {overview.n_reachable_diseases} "
            f"reachable diseases, {overview.n_pathways} pathways"
        )
        known = await asyncio.to_thread(graph_reader.get_known_indications, state.drug_id)
        state.known_indications = known
        state.log(f"Overview: {len(known)} known indications (direct Drug->Disease edges) fetched")
    else:
        state.log("Overview: drug not found in Neo4j -- graph paths will be empty")

    # -- ProposePaths --------------------------------------------------
    candidate_paths: list[RankedPath] = []
    if overview.in_graph:
        candidate_paths = await asyncio.to_thread(
            graph_reader.find_candidate_paths,
            state.drug_id,
            limit=settings.agent_top_k_paths,
        )
    state.candidate_paths = candidate_paths
    state.log(f"ProposePaths: {len(candidate_paths)} candidate paths kept")

    # -- GatherEvidence ---------------------------------------------------
    thin_paths = 0
    for path in candidate_paths:
        hits = await asyncio.to_thread(
            get_path_evidence, vector_store, path, k=settings.agent_evidence_per_path,
            exclude_evidence_types=exclude,
        )
        path.evidence = hits
        if not hits:
            thin_paths += 1
    if candidate_paths:
        state.log(
            f"GatherEvidence: fetched literature for {len(candidate_paths)} paths "
            f"({thin_paths} came back with no hits)"
        )

    # -- OpenSearch fallback ------------------------------------------------
    needs_open_search = not candidate_paths or thin_paths == len(candidate_paths)
    if needs_open_search:
        query = f"{norm.preferred_name or drug_name} mechanism of action therapeutic disease"
        hits = await asyncio.to_thread(
            search_literature, vector_store, query, k=settings.agent_open_search_k,
            exclude_evidence_types=exclude,
        )
        state.open_search_hits = hits
        state.log(f"OpenSearch: fallback query returned {len(hits)} hits")

    # -- Synthesize + SelfCheck -------------------------------------------
    context_block = _build_context_block(state)
    agent: Agent[None, DrugDiseasePrediction] = Agent(
        model=model_id,
        output_type=DrugDiseasePrediction,
        instructions=_SYSTEM_PROMPT,
        retries=2,
    )

    prompt = (
        f"{context_block}\n\n"
        "Produce the DrugDiseasePrediction now, following the rules above."
    )
    result = await agent.run(prompt)
    prediction = result.output
    state.log("Synthesize: produced initial DrugDiseasePrediction")

    self_check = SelfCheckReport()
    for attempt in range(settings.agent_synth_retries + 1):
        self_check = await _run_self_check(prediction, state, graph_reader, pubmed_client, drug_name)
        if not (self_check.invalid_edge_ids or self_check.invalid_pmids):
            break
        if attempt >= settings.agent_synth_retries:
            state.log("SelfCheck: validation issues remain after max retries; keeping corrected output")
            break

        self_check.retries_used += 1
        correction = _build_correction_prompt(self_check)
        state.log(f"SelfCheck: retry {attempt + 1} -- {correction.strip()[:120]}...")
        retry_prompt = f"{prompt}\n\n{correction}"
        result = await agent.run(retry_prompt)
        prediction = result.output

    prediction = _scrub_prediction(prediction, self_check)

    # Merge same-name duplicates (and strip "(known indication)" suffixes) before the
    # assess call so it never judges the same disease twice.
    n_before = len(prediction.associations)
    prediction.associations = merge_duplicate_associations(prediction.associations)
    if len(prediction.associations) != n_before:
        state.log(f"Dedupe: merged {n_before - len(prediction.associations)} duplicate-name associations")

    await _assess_answers(
        prediction, state, graph_reader, vector_store, model_id,
        evidence_per_path=settings.agent_evidence_per_path,
        exclude_evidence_types=exclude,
    )

    # Final answer is capped; the full ranked list is kept for wide metrics.
    pool = list(prediction.associations)
    prediction.associations = pool[: settings.agent_final_n]
    state.log(f"Select: kept top {len(prediction.associations)} of {len(pool)} assessed associations")

    elapsed = time.monotonic() - start
    state.log(f"Done in {elapsed:.1f}s")
    return PipelineResult(
        prediction=prediction, state=state, self_check=self_check, elapsed_seconds=elapsed, pool=pool
    )


async def _run_self_check(
    prediction: DrugDiseasePrediction,
    state: RetrievalState,
    graph_reader: Neo4jGraphReader,
    pubmed_client: PubMedClient,
    drug_name: str,
) -> SelfCheckReport:
    report = SelfCheckReport()

    cited_pmids: set[str] = set()
    cited_edge_ids: set[str] = set()
    for assoc in prediction.associations:
        for chain in assoc.evidence_chains:
            for edge in chain.edges:
                if edge.pmid:
                    cited_pmids.add(edge.pmid)
                if edge.graph_edge_id:
                    cited_edge_ids.add(edge.graph_edge_id)

    if cited_pmids:
        validity = await validate_pmids(pubmed_client, list(cited_pmids), drug_name)
        for pmid, ok in validity.items():
            (report.verified_pmids if ok else report.invalid_pmids).add(pmid)

    for eid in cited_edge_ids:
        parts = eid.split("|")
        if len(parts) != 4:
            report.invalid_edge_ids.add(eid)
            continue
        source_id, relationship, target_id, source_api = parts
        ok = await asyncio.to_thread(
            graph_reader.edge_exists, source_id, relationship, target_id, source_api or None
        )
        (report.verified_edge_ids if ok else report.invalid_edge_ids).add(eid)

    return report


def _build_correction_prompt(report: SelfCheckReport) -> str:
    lines = ["SELF-CHECK FOUND PROBLEMS WITH YOUR PREVIOUS ANSWER -- fix and resend the full output:"]
    if report.invalid_pmids:
        lines.append(
            f"- These PMIDs do not exist or were not in the evidence block: "
            f"{sorted(report.invalid_pmids)}. Remove them or set pmid=null."
        )
    if report.invalid_edge_ids:
        lines.append(
            f"- These graph_edge_id values do not match a real graph edge: "
            f"{sorted(report.invalid_edge_ids)}. Set graph_edge_id=null for those edges."
        )
    return "\n".join(lines)


def _scrub_prediction(prediction: DrugDiseasePrediction, report: SelfCheckReport) -> DrugDiseasePrediction:
    """Last-resort cleanup if a retry still didn't fix flagged fields."""
    for assoc in prediction.associations:
        for chain in assoc.evidence_chains:
            for edge in chain.edges:
                if edge.pmid in report.invalid_pmids:
                    edge.pmid = None
                if edge.graph_edge_id in report.invalid_edge_ids:
                    edge.graph_edge_id = None
    return prediction

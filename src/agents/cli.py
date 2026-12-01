"""CLI entry point for the hybrid retrieval agent (agent-architecture.md).

Usage
-----
    uv run python -m src.agents.cli "aspirin"
    uv run python -m src.agents.cli "aspirin" --top-n 10 --model gpt-4.1

Assumes the drug has already been ingested via
``uv run python -m src.graph.push_hybrid "<drug>"`` (so Neo4j + Qdrant have
something to retrieve) -- this command only runs retrieval + synthesis +
evaluation, it does not call the biomedical APIs itself.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from dotenv import load_dotenv
from tabulate import tabulate

from src.agents.pipeline import PipelineResult, run_retrieval_pipeline
from src.config.settings import Settings
from src.data.pubmed import PubMedClient
from src.evaluation.accuracy import DrugMetrics, evaluate_prediction
from src.evaluation.ctd import CTDClient
from src.retrieval.graph_tools import Neo4jGraphReader
from src.schemas.prediction import rank_key
from src.vector.embeddings import EmbeddingManager
from src.vector.store import HybridVectorStore

logger = logging.getLogger(__name__)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hybrid GraphRAG drug-disease retrieval agent")
    parser.add_argument("drug", nargs="+", help="Drug name (multi-word names: just pass as-is)")
    parser.add_argument("--top-n", type=int, default=None, help="Rows in the results table (default from settings)")
    parser.add_argument("--model", type=str, default=None, help="OpenAI model id, e.g. gpt-4.1")
    parser.add_argument(
        "--mask-known",
        action="store_true",
        help="Withhold direct Drug->Disease labels (graph edges and clinical_trial chunks) so the run "
        "measures prediction, not label recovery",
    )
    return parser.parse_args(argv)


def _known_indication_ids(result: PipelineResult) -> set[str]:
    """Edge ids of the direct Drug->INDICATED_FOR->Disease edges shown to the agent."""
    return {ind.edge_id() for ind in result.state.known_indications}


def _print_results_table(result: PipelineResult, top_n: int) -> None:
    associations = sorted(result.prediction.associations, key=rank_key, reverse=True)[:top_n]
    known_ids = _known_indication_ids(result)

    rows = []
    for rank, a in enumerate(associations, start=1):
        n_chains = len(a.evidence_chains)
        edge_ids_used = {
            edge.graph_edge_id
            for chain in a.evidence_chains
            for edge in chain.edges
            if edge.graph_edge_id
        }
        graph_edges = sum(1 for eid in edge_ids_used if eid in result.self_check.verified_edge_ids)
        is_known_indication = bool(edge_ids_used & known_ids)
        pmids = sorted(
            {edge.pmid for chain in a.evidence_chains for edge in chain.edges if edge.pmid}
        )
        rows.append(
            [
                rank,
                a.disease_name,
                f"{a.confidence:.2f}",
                "yes" if a.predicted else "no",
                n_chains,
                graph_edges,
                "yes" if is_known_indication else "no",
                ", ".join(pmids[:3]) + (" ..." if len(pmids) > 3 else ""),
            ]
        )

    print(f"\nTop {len(rows)} predicted associations for '{result.prediction.drug_name}' (by confidence):\n")
    print(
        tabulate(
            rows,
            headers=[
                "#",
                "Disease",
                "Confidence",
                "Predicted",
                "#Chains",
                "Graph-grounded edges",
                "Known indication",
                "PMIDs",
            ],
            tablefmt="github",
        )
    )


def _print_self_check(result: PipelineResult) -> None:
    sc = result.self_check
    n_edges = len(sc.verified_edge_ids) + len(sc.invalid_edge_ids)
    n_pmids = len(sc.verified_pmids) + len(sc.invalid_pmids)
    groundedness = len(sc.verified_edge_ids) / n_edges if n_edges else None
    citation_validity = len(sc.verified_pmids) / n_pmids if n_pmids else None

    print("\nSelfCheck:")
    print(f"  Graph edges cited: {n_edges} ({len(sc.verified_edge_ids)} verified, {len(sc.invalid_edge_ids)} invalid)")
    print(f"  PMIDs cited: {n_pmids} ({len(sc.verified_pmids)} valid, {len(sc.invalid_pmids)} invalid)")
    print(f"  Groundedness: {groundedness:.2f}" if groundedness is not None else "  Groundedness: n/a (no graph_edge_id citations)")
    print(
        f"  Citation validity: {citation_validity:.2f}"
        if citation_validity is not None
        else "  Citation validity: n/a (no PMID citations)"
    )
    print(f"  Synthesize->SelfCheck retries used: {sc.retries_used}")
    return groundedness, citation_validity


def _print_ctd_metrics(metrics: DrugMetrics, groundedness: float | None, citation_validity: float | None) -> None:
    print(f"\nCTD evaluation ({metrics.n_ground_truth} ground-truth therapeutic associations in CTD):")
    if metrics.n_ground_truth == 0:
        print("  No CTD ground truth found for this drug name -- accuracy metrics are not meaningful.")
        return

    rows = [
        ["Precision@1", f"{metrics.precision_at_1:.3f}"],
        ["Precision@10", f"{metrics.precision_at_10:.3f}"],
        ["Recall@1", f"{metrics.recall_at_1:.3f}"],
        ["Recall@10", f"{metrics.recall_at_10:.3f}"],
        ["ROC-AUC", f"{metrics.roc_auc:.3f}" if metrics.roc_auc is not None else "n/a"],
        ["CTD matches via MeSH ID", str(metrics.id_match_count)],
        ["CTD matches via fuzzy name", str(metrics.name_match_count)],
        ["Groundedness", f"{groundedness:.2f}" if groundedness is not None else "n/a"],
        ["Citation validity", f"{citation_validity:.2f}" if citation_validity is not None else "n/a"],
    ]
    print(tabulate(rows, headers=["Metric", "Value"], tablefmt="github"))
    if metrics.true_positives_at_10:
        print(f"\n  True positives in top 10: {', '.join(metrics.true_positives_at_10)}")


async def _run(drug_name: str, top_n: int | None, model_override: str | None, mask_known: bool = False) -> None:
    settings = Settings()
    if mask_known:
        settings.mask_known_indications = True
    model_name = model_override or settings.model_gpt_4_1
    model_id = f"openai:{model_name}"
    top_n = top_n or settings.agent_top_n_results

    mode = "MASKED (known indications withheld)" if settings.mask_known_indications else "OPEN (known indications visible)"
    print(f"Running hybrid retrieval agent for '{drug_name}' using {model_id} ... mode: {mode}")

    embeddings = EmbeddingManager.from_settings(settings)
    embeddings.load_query_only()
    vector_store = HybridVectorStore.from_settings(settings, embeddings)
    pubmed_client = PubMedClient(settings)

    with Neo4jGraphReader(settings) as graph_reader:
        result = await run_retrieval_pipeline(
            drug_name,
            settings=settings,
            graph_reader=graph_reader,
            vector_store=vector_store,
            pubmed_client=pubmed_client,
            model_id=model_id,
        )

        print("\nPipeline stages:")
        for line in result.state.stage_log:
            print(f"  - {line}")

        _print_results_table(result, top_n)
        groundedness, citation_validity = _print_self_check(result)

        ctd = CTDClient(settings)
        await ctd.load()
        drug_query_name = result.state.norm.preferred_name or drug_name
        gt_names = ctd.get_therapeutic_diseases(drug_query_name)
        gt_mesh = ctd.get_therapeutic_mesh_ids(drug_query_name)
        # MeSH cross-references stored on the canonical Disease nodes enable the ID-match tier.
        mesh_by_disease = await asyncio.to_thread(
            graph_reader.get_disease_mesh_ids,
            [a.disease_id for a in result.prediction.associations if a.disease_id],
        )
        metrics = evaluate_prediction(result.prediction, gt_names, gt_mesh, mesh_by_disease)
        print(f"\nEvaluation mode: {mode}")
        if settings.mask_known_indications:
            print("  Note: direct labels are withheld, but PubMed/PharmGKB text may still mention indications.")
        _print_ctd_metrics(metrics, groundedness, citation_validity)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "neo4j", "qdrant_client", "openai", "pydantic_ai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    load_dotenv()

    args = _parse_args(sys.argv[1:])
    drug_name = " ".join(args.drug)
    asyncio.run(_run(drug_name, args.top_n, args.model, args.mask_known))


if __name__ == "__main__":
    main()

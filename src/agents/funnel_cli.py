"""Run the funnel engine for an ingested drug (sbd/feature-judge-selection).

    uv run python -m src.agents.funnel_cli "aspirin"
    uv run python -m src.agents.funnel_cli "aspirin" --mask-known --json out.json --ctd

Needs Neo4j, Qdrant and an OpenAI key (the judge makes about one call per short-list candidate). Writes nothing to any
database. The shipped agent (`python -m src.agents.cli`) is unaffected.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys

from dotenv import load_dotenv
from tabulate import tabulate

from src.agents.funnel_agent import FunnelAnswer, run_funnel_agent
from src.config.settings import Settings
from src.retrieval.funnel_cli import _signals
from src.retrieval.graph_tools import Neo4jGraphReader
from src.retrieval.pathway_tools import pathway_cell
from src.vector.embeddings import EmbeddingManager
from src.vector.store import HybridVectorStore


def render(answer: FunnelAnswer) -> str:
    a = answer.audit
    lines = ["Funnel engine audit:"]
    for k in ("judge_mode", "mask_known", "model", "listwise_ignored", "listwise_missing", "listwise_ignored_keys", "listwise_prompt_chars", "listwise_failed", "listwise_backfilled", "mmr", "judged", "judge_failed", "verdicts", "citation_drops", "selected", "known_head", "known_cap",
              "known_cap_relaxed", "adverse_weak_demoted", "answers_with_target_path", "status_counts", "below_final_n_reason"):
        if k in a:
            lines.append(f"  {k}: {a[k]}")
    f = a.get("funnel", {})
    lines.append(f"  funnel: candidates={f.get('candidates')} short_list={f.get('short_list')} fillers_used={f.get('fillers_used')} "
                 f"tiers={f.get('tiers')} vector_skipped={f.get('vector_skipped')}")

    by_id = {c.representative_id: c for c in answer.funnel.short_list}
    rows = []
    for i, assoc in enumerate(answer.prediction.associations, 1):
        cand = by_id.get(assoc.disease_id)
        rows.append([
            i, assoc.disease_name[:40], assoc.known_status, assoc.verdict, f"{assoc.confidence:.2f}",
            _signals(cand) if cand else "", ",".join(assoc.literature_pmids[:3]), ",".join(assoc.flags),
            pathway_cell(answer.target_paths.get(assoc.disease_id, [])),
        ])
    lines.append("")
    lines.append(f"Final answers ({len(answer.prediction.associations)}; confidence is an ordinal mapping, not a probability):")
    lines.append(tabulate(rows, headers=["#", "Disease", "Status", "Verdict", "Conf", "Signals", "PMIDs", "Flags", "Target pathway"], tablefmt="github"))
    lines.append("")
    lines.append("Rationales:")
    for i, assoc in enumerate(answer.prediction.associations, 1):
        lines.append(f"  {i}. {assoc.disease_name}: {assoc.rationale}")

    if answer.excluded:
        lines.append("")
        lines.append(f"Excluded by the judge ({len(answer.excluded)}):")
        for e in answer.excluded[:10]:
            lines.append(f"  - {e['disease']} [{e['verdict']}]: {e['rationale']}")

    c = answer.check
    lines.append("")
    lines.append("Citation report:")
    lines.append(f"  chunk ids cited/valid: {c.cited_chunk_ids}/{c.valid_chunk_ids}   edge ids cited/valid/verified in Neo4j: "
                 f"{c.cited_edge_ids}/{c.valid_edge_ids}/{c.verified_edge_ids}")
    es = c.evidence_support
    lines.append(f"  evidence support (answers with at least one valid citation): "
                 f"{c.answers_with_valid_citation}/{c.answers}" + (f" = {es:.2f}" if es is not None else ""))
    lines.append("")
    lines.append(answer.prediction.reasoning)
    return "\n".join(lines)


async def _run(drug: str, mask_known: bool, model: str | None, known_cap: int | None, json_path: str | None, ctd: bool,
               judge_mode: str = "pointwise", known_head: int | None = None) -> None:
    settings = Settings()
    if known_cap is not None:
        settings.agent_known_cap = known_cap
    if known_head is not None:
        settings.agent_known_head = known_head
    embeddings = EmbeddingManager.from_settings(settings)
    embeddings.load_query_only()
    store = HybridVectorStore.from_settings(settings, embeddings)
    with Neo4jGraphReader(settings) as reader:
        answer = await run_funnel_agent(
            drug, settings=settings, graph_reader=reader, vector_store=store, mask_known=mask_known,
            model=f"openai:{model}" if model else None, judge_mode=judge_mode,
        )
        print(render(answer))
        if json_path:
            payload = {"prediction": answer.prediction.model_dump(), "audit": answer.audit, "excluded": answer.excluded,
                       "funnel": answer.funnel.to_dict(),
                       "judgments": {k: (v.model_dump() if v else None) for k, v in answer.judgments.items()},
                       "target_paths": {k: [p.render() for p in v] for k, v in answer.target_paths.items()}}
            with open(json_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, default=str)
            print(f"\nFull result written to {json_path}")
        if ctd:
            from src.agents.cli import _print_ctd_metrics
            from src.evaluation.accuracy import evaluate_prediction
            from src.evaluation.ctd import CTDClient

            client = CTDClient(settings)
            await client.load()
            name = answer.prediction.drug_name
            mesh = await asyncio.to_thread(
                reader.get_disease_mesh_ids, [x.disease_id for x in answer.prediction.associations if x.disease_id]
            )
            metrics = evaluate_prediction(answer.prediction, client.get_therapeutic_diseases(name),
                                          client.get_therapeutic_mesh_ids(name), mesh)
            print("\n(Optional sanity check; CTD overlaps known indications and is not used by the engine.)")
            _print_ctd_metrics(metrics, None, None)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    load_dotenv()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("drug", nargs="+")
    p.add_argument("--mask-known", action="store_true", help="remove known indications (repurposing view)")
    p.add_argument("--model", default=None, help="OpenAI model id for the judge (default: settings model_gpt_4_1)")
    p.add_argument("--known-head", type=int, default=None,
                   help="reserve the first N answers for known indications with literature evidence (default: settings, 0 = off)")
    p.add_argument("--known-cap", type=int, default=None, help="override agent_known_cap")
    p.add_argument("--judge", choices=["pointwise", "listwise"], default="pointwise",
                   help="pointwise: one call per candidate; listwise: one call for the whole short list, model also ranks")
    p.add_argument("--json", metavar="PATH")
    p.add_argument("--ctd", action="store_true", help="also print the optional CTD sanity check")
    args = p.parse_args()
    asyncio.run(_run(" ".join(args.drug), args.mask_known, args.model, args.known_cap, args.json, args.ctd, args.judge, args.known_head))


if __name__ == "__main__":
    main()

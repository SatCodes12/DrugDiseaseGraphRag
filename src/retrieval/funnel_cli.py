"""Review the retrieval funnel for an ingested drug (sbd/feature-retrieval-funnel F19).

    uv run python -m src.retrieval.funnel_cli "aspirin"
    uv run python -m src.retrieval.funnel_cli "aspirin" --mask-known --limit 40 --json out.json

Read-only: opens Neo4j in READ mode, runs vector searches, makes no LLM call and writes nothing.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from tabulate import tabulate

from src.config.settings import Settings
from src.retrieval.funnel import FunnelResult, run_funnel
from src.retrieval.graph_tools import Neo4jGraphReader


def _signals(c) -> str:
    s = c.signals
    parts = []
    parts.append("K" + (f"({s.clinical_phase:.1f})" if s.clinical_phase is not None else "") if s.known else "-")
    parts.append(f"L{len(s.lit_pmids)}" if s.lit_edge_ids else "-")
    parts.append(f"P{s.mined_treat}" + (f"/c{s.mined_cause}" if s.mined_cause else "") if (s.mined_treat or s.mined_cause) else "-")
    parts.append(f"M{s.n_targets}" if s.n_targets else "-")
    parts.append(f"V{s.vector_chunks}" if s.vector_chunks else "-")
    parts.append("N:" + ",".join(s.neg) if s.neg else "-")
    return " ".join(parts)


def render(result: FunnelResult, limit: int) -> str:
    a = result.audit
    lines = ["Funnel audit:"] + [f"  {k}: {v}" for k, v in a.items() if k not in ("drug_id",)]
    rows = []
    for i, c in enumerate(result.short_list[:limit], 1):
        rows.append([
            i, c.label[:46], ("; ".join(c.aliases))[:44], c.tier, _signals(c), ",".join(sorted(c.flags)),
            len(c.evidence),
        ])
    lines.append("")
    lines.append(f"Short list ({len(result.short_list)}; columns K=known(phase) L=literature(pmids) P=mined articles treat/cause M=mechanism(targets) V=vector chunks N=negative):")
    lines.append(tabulate(rows, headers=["#", "Disease", "Aliases", "Tier", "Signals", "Flags", "Chunks"], tablefmt="github"))
    return "\n".join(lines)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("drug", nargs="+")
    p.add_argument("--mask-known", action="store_true", help="remove known indications (and their groups)")
    p.add_argument("--limit", type=int, default=30, help="rows printed")
    p.add_argument("--json", metavar="PATH", help="write the full result as JSON")
    p.add_argument("--no-vector", action="store_true", help="skip the vector side (graph-first only)")
    args = p.parse_args()
    name = " ".join(args.drug)

    settings = Settings()
    with Neo4jGraphReader(settings) as reader:
        resolved = reader.resolve_drug(name)
        if not resolved:
            raise SystemExit(f"Drug '{name}' not found in Neo4j. Ingest it first (src.graph.push_hybrid).")
        store = None
        if not args.no_vector:
            from src.vector.embeddings import EmbeddingManager
            from src.vector.store import HybridVectorStore

            embeddings = EmbeddingManager.from_settings(settings)
            embeddings.load_query_only()
            store = HybridVectorStore.from_settings(settings, embeddings)
        result = run_funnel(resolved["id"], resolved["label"], reader, store, settings, mask_known=args.mask_known)

    print(render(result, args.limit))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(result.to_dict(), fh, indent=2, default=str)
        print(f"\nFull result written to {args.json}")


if __name__ == "__main__":
    main()

"""Demo: merge the two ways the graph captures drug->disease for one drug.

    uv run python -m scripts.dedup_diseases_demo "aspirin"
    uv run python -m scripts.dedup_diseases_demo "aspirin" --top-n 10

Does exactly the three steps requested:
1. Retrieve all diseases reachable for the drug, via BOTH edge types:
   - direct Drug -INDICATED_FOR-> Disease  (``get_known_indications``)
   - Drug -> Target -ASSOCIATED_WITH-> Disease  (``find_candidate_paths``)
2. Take the top-N candidate paths by ``path_score``.
3. Merge: a disease present in both sources is reported once, flagged as
   coming from both, not counted twice.

The merge itself (``merge_disease_sources``) is pulled out as a standalone,
network-free function so it can be unit tested with synthetic data (see the
bottom of this file / the smoke test run during development) independently
of whether Neo4j is actually reachable.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import dataclass, field

from tabulate import tabulate

from src.config.settings import Settings
from src.data.normalizer import DrugNormalizer
from src.graph.builder import GraphBuilder as GraphIdBuilder
from src.retrieval.graph_tools import KnownIndication, Neo4jGraphReader, RankedPath


@dataclass
class MergedDisease:
    disease_id: str
    disease_label: str
    via_direct: bool = False
    via_mechanistic: bool = False
    direct_score: float | None = None
    best_path_score: float | None = None
    targets: list[str] = field(default_factory=list)

    @property
    def sources(self) -> str:
        if self.via_direct and self.via_mechanistic:
            return "both"
        if self.via_direct:
            return "direct only"
        return "mechanistic only"


def merge_disease_sources(
    known_indications: list[KnownIndication],
    top_paths: list[RankedPath],
) -> list[MergedDisease]:
    """Step 3: union the two disease sets, keyed by disease_id, deduped.

    A disease reached both ways ends up as ONE row with ``sources == "both"``
    -- the point of this function is that nothing downstream has to know or
    care that the graph captures drug->disease two different ways; by the
    time this returns, there's one row per disease.
    """
    merged: dict[str, MergedDisease] = {}

    for ind in known_indications:
        row = merged.setdefault(
            ind.disease_id, MergedDisease(disease_id=ind.disease_id, disease_label=ind.disease_label)
        )
        row.via_direct = True
        row.direct_score = ind.normalized_score

    for path in top_paths:
        row = merged.setdefault(
            path.disease_id, MergedDisease(disease_id=path.disease_id, disease_label=path.disease_label)
        )
        row.via_mechanistic = True
        row.targets.append(path.target_label)
        if row.best_path_score is None or path.path_score > row.best_path_score:
            row.best_path_score = path.path_score

    # "both"-sourced diseases first, then by whichever score is available.
    def sort_key(r: MergedDisease) -> tuple[int, float]:
        both = 1 if (r.via_direct and r.via_mechanistic) else 0
        score = max(r.best_path_score or 0.0, r.direct_score or 0.0)
        return (both, score)

    return sorted(merged.values(), key=sort_key, reverse=True)


async def _run(drug_name: str, top_n: int) -> None:
    settings = Settings()

    print(f"Resolving '{drug_name}' ...")
    norm = await DrugNormalizer(settings).normalize(drug_name)
    drug_id = GraphIdBuilder._drug_id(norm)
    print(f"  -> {drug_id} (chembl_id={norm.chembl_id}, pubchem_cid={norm.pubchem_cid})")

    with Neo4jGraphReader(settings) as reader:
        overview = reader.get_drug_overview(drug_id)
        if not overview.in_graph:
            print(f"\n'{drug_id}' is not in the graph -- run push_hybrid for this drug first.")
            return

        # Step 1: direct Drug -INDICATED_FOR-> Disease edges.
        known = reader.get_known_indications(drug_id)
        print(f"\nStep 1: {len(known)} direct (INDICATED_FOR) diseases found.")

        # Step 2: top-N Drug -> Target -> Disease paths by path_score.
        all_paths = reader.find_candidate_paths(drug_id, limit=top_n * 5)
        top_paths = all_paths[:top_n]
        print(f"Step 2: {len(all_paths)} mechanistic paths found; keeping top {len(top_paths)} by path_score.")

    # Step 3: merge/dedupe.
    merged = merge_disease_sources(known, top_paths)
    both = sum(1 for m in merged if m.sources == "both")
    print(f"Step 3: merged into {len(merged)} unique diseases ({both} appear via both edge types).\n")

    rows = [
        [
            m.disease_label,
            m.disease_id,
            m.sources,
            f"{m.direct_score:.2f}" if m.direct_score is not None else "-",
            f"{m.best_path_score:.3f}" if m.best_path_score is not None else "-",
            ", ".join(dict.fromkeys(m.targets)) or "-",
        ]
        for m in merged
    ]
    print(
        tabulate(
            rows,
            headers=["Disease", "Disease ID", "Source", "Direct score", "Best path score", "Via target(s)"],
            tablefmt="github",
        )
    )


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    parser = argparse.ArgumentParser(description="Merge direct + mechanistic disease sources for one drug")
    parser.add_argument("drug", nargs="+")
    parser.add_argument("--top-n", type=int, default=10)
    args = parser.parse_args()
    asyncio.run(_run(" ".join(args.drug), args.top_n))


if __name__ == "__main__":
    main()

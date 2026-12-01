"""Check Drug -> target gene -> disease paths in Neo4j for a list of diseases (sbd/feature-target-pathway).

    uv run python -m src.retrieval.pathway_cli "aspirin"                       # every disease linked to the drug
    uv run python -m src.retrieval.pathway_cli "aspirin" --disease "asthma" --disease "myocardial infarction"
    uv run python -m src.retrieval.pathway_cli "aspirin" --all-paths          # print every path, not just the best

Read-only, no LLM. Diseases are matched by label or alias-free id, case-insensitively, among the diseases linked to the drug.
"""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv
from tabulate import tabulate

from src.config.settings import Settings
from src.retrieval.graph_tools import Neo4jGraphReader
from src.retrieval.pathway_tools import find_target_paths, pathway_cell


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    load_dotenv()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("drug", nargs="+")
    p.add_argument("--disease", action="append", default=None, help="disease label or id; repeat for several (default: all)")
    p.add_argument("--all-paths", action="store_true", help="print every path per disease")
    args = p.parse_args()

    settings = Settings()
    with Neo4jGraphReader(settings) as reader:
        resolved = reader.resolve_drug(" ".join(args.drug))
        if not resolved:
            raise SystemExit(f"Drug '{' '.join(args.drug)}' not found in Neo4j; ingest it first.")
        drug_id = resolved["id"]
        linked = reader.get_drug_disease_ids(drug_id)          # id -> label
        if args.disease:
            wanted = {w.lower() for w in args.disease}
            chosen = {did: lab for did, lab in linked.items() if did.lower() in wanted or (lab or "").lower() in wanted}
            missing = wanted - {x.lower() for x in chosen} - {(lab or "").lower() for lab in chosen.values()}
        else:
            chosen, missing = linked, set()
        paths = find_target_paths(reader, drug_id, {did: [did] for did in chosen})

    rows = []
    for did, lab in sorted(chosen.items(), key=lambda kv: (not paths.get(kv[0]), (kv[1] or "").lower())):
        ps = paths.get(did, [])
        if args.all_paths and ps:
            for i, path in enumerate(ps):
                rows.append([lab if i == 0 else "", len(ps) if i == 0 else "", path.render()])
        else:
            rows.append([lab, len(ps), pathway_cell(ps)])
    with_path = sum(1 for did in chosen if paths.get(did))
    print(f"{resolved['label']}: {with_path}/{len(chosen)} diseases have a Drug -> Target -> Disease path in Neo4j\n")
    print(tabulate(rows, headers=["Disease", "#Paths", "Target pathway"], tablefmt="github"))
    for m in sorted(missing):
        print(f"\nnot linked to {resolved['label']} in Neo4j: {m}")


if __name__ == "__main__":
    main()

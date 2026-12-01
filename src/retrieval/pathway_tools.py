"""Drug -> target gene -> disease pathway check against Neo4j (sbd/feature-target-pathway).

A separate, read-only tool: for any list of diseases it reports whether the graph holds a path
``Drug -[drug-target edge]-> Target -[ASSOCIATED_WITH]-> Disease`` and, if so, which ones. No LLM.

A path shows only that a target of the drug is linked to the disease; it does not show the drug treats it. PharmGKB
gene-disease links annotated as Toxicity are kept but marked, because they describe an adverse outcome.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.retrieval.graph_tools import pgkb_category

# Drug-target relations that say what the drug does to the target, best first. Anything else sorts after these.
_DT_ORDER = {"INHIBITS": 0, "ACTIVATES": 1, "BINDS": 2, "MODULATES": 3, "INTERACTS_WITH": 4, "METABOLIZES": 5}
_SOURCE_ORDER = {"chembl": 0, "opentargets": 1, "pharmgkb": 2, "disgenet": 3, "dgidb": 4}


@dataclass(frozen=True)
class TargetPath:
    drug_label: str
    dt_rel: str
    dt_source: str | None
    target_id: str
    target_label: str
    disease_id: str
    disease_label: str
    td_source: str | None
    category: str | None = None     # PharmGKB annotation category (Efficacy / Toxicity / ...), when given

    @property
    def toxicity(self) -> bool:
        return (self.category or "").lower() == "toxicity"

    def sort_key(self) -> tuple:
        return (self.toxicity, _DT_ORDER.get(self.dt_rel, 9), _SOURCE_ORDER.get(self.td_source or "", 9), self.target_label)

    def render(self) -> str:
        td = f"ASSOCIATED_WITH({self.td_source}{', toxicity' if self.toxicity else ''})"
        return f"{self.drug_label} -{self.dt_rel}-> {self.target_label} -{td}-> {self.disease_label}"


def _to_path(row: dict) -> TargetPath:
    return TargetPath(
        drug_label=row["drug_label"] or "drug",
        dt_rel=row["dt_rel"],
        dt_source=row.get("dt_source"),
        target_id=row["target_id"],
        target_label=row.get("target_label") or row["target_id"].split(":", 1)[-1],
        disease_id=row["disease_id"],
        disease_label=row.get("disease_label") or row["disease_id"],
        td_source=row.get("td_source"),
        category=pgkb_category(row.get("td_snippet")) if row.get("td_source") == "pharmgkb" else None,
    )


def find_target_paths(reader, drug_id: str, groups: dict[str, list[str]] | None = None) -> dict[str, list[TargetPath]]:
    """``groups``: answer id -> the disease ids it stands for (a grouped candidate covers several). ``None`` checks every
    disease the drug reaches through a target. Returns answer id -> paths, best first; an answer with no path maps to [].
    """
    if groups is None:
        rows = reader.get_target_path_rows(drug_id, None)
        groups = {}
        for r in rows:
            groups.setdefault(r["disease_id"], [r["disease_id"]])
    else:
        members = sorted({m for ids in groups.values() for m in ids})
        rows = reader.get_target_path_rows(drug_id, members)

    by_disease: dict[str, list[TargetPath]] = {}
    for r in rows:
        by_disease.setdefault(r["disease_id"], []).append(_to_path(r))
    out: dict[str, list[TargetPath]] = {}
    for key, ids in groups.items():
        seen, paths = set(), []
        for did in ids:
            for p in by_disease.get(did, []):
                ident = (p.dt_rel, p.target_id, p.disease_id, p.td_source, p.category)
                if ident not in seen:
                    seen.add(ident)
                    paths.append(p)
        out[key] = sorted(paths, key=TargetPath.sort_key)
    return out


def pathway_cell(paths: list[TargetPath], *, max_shown: int = 1) -> str:
    """Table cell: ``None`` when no path exists, else the best path(s) and how many more there are."""
    if not paths:
        return "None"
    shown = "; ".join(p.render() for p in paths[:max_shown])
    extra = len(paths) - max_shown
    targets = sorted({p.target_label for p in paths})
    return shown + (f" (+{extra} more; targets: {', '.join(targets)})" if extra > 0 else "")

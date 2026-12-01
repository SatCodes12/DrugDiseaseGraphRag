"""Accuracy metrics for drug-disease prediction evaluation (agent-architecture.md §7).

Core matching + P@K/R@K/ROC-AUC ported from
``DrugDiseasePrevImpl/src/evaluation/accuracy.py`` essentially unchanged --
it only ever reads a ``DrugDiseasePrediction`` and a ground-truth set, and
that contract hasn't changed. Two additions:

1. A MeSH-ID match tier ahead of the fuzzy-name fallback (see
   ``src/evaluation/ctd.py`` module docstring for why it will rarely fire
   today).
2. ``groundedness`` / ``citation_validity``, computed from the retrieval
   pipeline's ``SelfCheckReport`` rather than re-derived here, since only the
   pipeline knows which edges/PMIDs it actually verified.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from functools import lru_cache

from rapidfuzz import fuzz

from src.schemas.prediction import DrugDiseasePrediction, rank_key

logger = logging.getLogger(__name__)

_FUZZY_THRESHOLD: int = 80

_PAREN_RE = re.compile(r"\s*\(.*?\)\s*")
_DASH_QUALIFIER_RE = re.compile(r"\s+[-–—]{1,2}\s+.*$")
_SLASH_RE = re.compile(r"\s*/\s*")


@lru_cache(maxsize=4096)
def _deep_normalize_disease(name: str) -> str:
    """Aggressive normalisation for CTD <-> LLM disease-name matching.

    1. Strip parenthetical annotations.
    2. De-invert MeSH comma syntax ("Leukemia, Myeloid" -> "myeloid leukemia").
    3. Strip trailing dash qualifiers.
    4. Keep only the first slash-alternative.
    5. Lowercase, collapse whitespace.
    """
    s = _PAREN_RE.sub(" ", name)

    if "," in s:
        parts = [p.strip() for p in s.split(",") if p.strip()]
        if len(parts) >= 2:
            s = " ".join(parts[1:]) + " " + parts[0]

    s = _DASH_QUALIFIER_RE.sub("", s)

    if "/" in s:
        s = _SLASH_RE.split(s)[0]

    return " ".join(s.lower().split())


def _matches_ground_truth(predicted_name: str, gt_deep_norms: set[str]) -> bool:
    norm_pred = _deep_normalize_disease(predicted_name)
    if norm_pred in gt_deep_norms:
        return True
    return any(fuzz.token_sort_ratio(norm_pred, gt) >= _FUZZY_THRESHOLD for gt in gt_deep_norms)


def match_ctd(
    disease_name: str,
    disease_id: str | None,
    ctd_mesh_ids: set[str],
    ctd_names_deep: set[str],
    predicted_mesh_ids: set[str] | None = None,
) -> tuple[bool, str]:
    """Two-tier CTD match (agent-architecture.md §7): MeSH ID first, then fuzzy name.

    ``predicted_mesh_ids`` are the MeSH cross-references stored on the predicted
    disease's graph node (sbd/feature-disease-canonicalization); they are what makes
    the ID tier fire now that disease ids are MONDO/EFO rather than MeSH.

    Returns ``(matched, tier)`` where ``tier`` is ``"id"``, ``"name"``, or
    ``"none"``.
    """
    if predicted_mesh_ids and ctd_mesh_ids and (predicted_mesh_ids & ctd_mesh_ids):
        return True, "id"

    if disease_id and ctd_mesh_ids:
        # Accept either an exact "MESH:Dxxxxx" id, or a bare id CTD-style
        # (some graph sources may store the MeSH id without the prefix).
        candidates = {disease_id, disease_id.removeprefix("MESH:"), f"MESH:{disease_id}"}
        if candidates & ctd_mesh_ids:
            return True, "id"

    if _matches_ground_truth(disease_name, ctd_names_deep):
        return True, "name"

    return False, "none"


# ------------------------------------------------------------------
# Per-drug metric container
# ------------------------------------------------------------------

@dataclass
class DrugMetrics:
    drug_name: str
    n_ground_truth: int = 0
    n_predicted: int = 0

    precision_at_1: float = 0.0
    precision_at_10: float = 0.0
    recall_at_1: float = 0.0
    recall_at_10: float = 0.0
    roc_auc: float | None = None

    true_positives_at_10: list[str] = field(default_factory=list)
    id_match_count: int = 0
    name_match_count: int = 0

    # Filled in from the pipeline's SelfCheckReport, not derived here.
    groundedness: float | None = None
    citation_validity: float | None = None


def _precision_at_k(flags: list[bool], k: int) -> float:
    """``flags``: one bool per predicted answer, in rank order (True = matches CTD by ID or name)."""
    if k <= 0 or not flags:
        return 0.0
    top_k = flags[:k]
    return sum(top_k) / len(top_k)


def _recall_at_k(flags: list[bool], n_ground_truth: int, k: int) -> float:
    """Matched answers in the top K over |CTD set|. Same-name duplicates are already merged
    upstream; a rare many-to-one match is capped at 100%."""
    if k <= 0 or n_ground_truth <= 0:
        return 0.0
    return min(sum(flags[:k]), n_ground_truth) / n_ground_truth


def _roc_auc_manual(scored: list[tuple[bool, float]], has_ground_truth: bool) -> float | None:
    """ROC-AUC over (is_match, score) pairs. NOTE: ranks only the agent's own answers."""
    if not scored or not has_ground_truth:
        return None

    sorted_pairs = sorted(scored, key=lambda x: -x[1])
    labels = [1 if is_match else 0 for is_match, _ in sorted_pairs]

    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    tp = fp = 0
    auc = 0.0
    tp_prev = fp_prev = 0
    prev_score = -math.inf

    for i, label in enumerate(labels):
        score = sorted_pairs[i][1]
        if score != prev_score:
            auc += (fp - fp_prev) * (tp + tp_prev) / 2
            tp_prev, fp_prev, prev_score = tp, fp, score
        if label == 1:
            tp += 1
        else:
            fp += 1
    auc += (fp - fp_prev) * (tp + tp_prev) / 2

    return auc / (n_pos * n_neg)


def evaluate_prediction(
    prediction: DrugDiseasePrediction,
    ground_truth_names: set[str],
    ground_truth_mesh_ids: set[str],
    disease_mesh_ids: dict[str, set[str]] | None = None,
) -> DrugMetrics:
    """Score a prediction against CTD ground truth (names + MeSH IDs)."""
    # Predicted answers always rank above non-predicted ones; confidence orders within each group.
    associations = sorted(prediction.associations, key=rank_key, reverse=True)
    gt_deep = {_deep_normalize_disease(d) for d in ground_truth_names}

    # One match decision per association (MeSH-ID tier first, fuzzy name fallback); every
    # metric below uses it, so an ID match counts toward P@K, Recall@K and AUC too.
    id_matches = 0
    name_matches = 0
    matched_by_assoc: list[bool] = []
    for a in associations:
        pred_mesh = (disease_mesh_ids or {}).get(a.disease_id or "")
        matched, tier = match_ctd(a.disease_name, a.disease_id, ground_truth_mesh_ids, gt_deep, pred_mesh)
        matched_by_assoc.append(matched)
        if matched and tier == "id":
            id_matches += 1
        elif matched and tier == "name":
            name_matches += 1

    predicted = [(a.disease_name, m) for a, m in zip(associations, matched_by_assoc) if a.predicted]
    predicted_names = [n for n, _ in predicted]
    flags = [m for _, m in predicted]
    scored_pairs = [
        (m, a.confidence + (1.0 if a.predicted else 0.0)) for a, m in zip(associations, matched_by_assoc)
    ]
    has_gt = bool(gt_deep or ground_truth_mesh_ids)

    p1 = _precision_at_k(flags, 1)
    p10 = _precision_at_k(flags, 10)
    r1 = _recall_at_k(flags, len(gt_deep), 1)
    r10 = _recall_at_k(flags, len(gt_deep), 10)
    auc = _roc_auc_manual(scored_pairs, has_gt)

    tp_names = [n for n, m in predicted[:10] if m]

    return DrugMetrics(
        drug_name=prediction.drug_name,
        n_ground_truth=len(gt_deep),
        n_predicted=len(predicted_names),
        precision_at_1=p1,
        precision_at_10=p10,
        recall_at_1=r1,
        recall_at_10=r10,
        roc_auc=auc,
        true_positives_at_10=tp_names,
        id_match_count=id_matches,
        name_match_count=name_matches,
    )

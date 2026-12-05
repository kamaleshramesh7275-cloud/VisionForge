"""Minimal-pair counterfactual evaluation for measuring True-Perception Score."""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel

import vtf.families  # noqa: F401
from vtf.core.schema import CounterfactualPair, DifficultyKnobs, TaskFamilyName
from vtf.eval.adapters import VLMClient
from vtf.families.base import get_family
from vtf.verify.pipeline import answers_agree, generate_and_verify


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Compute 95% Wilson score confidence interval (low, high) in [0, 1]."""
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z**2) / total
    center = (p + (z**2) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z**2) / (4.0 * total)) / total)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


class CounterfactualItemResult(BaseModel):
    pair_id: str
    family: TaskFamilyName
    edit_description: str
    orig_gold: str
    orig_pred: str
    orig_correct: bool
    cf_gold: str
    cf_pred: str
    cf_correct: bool
    both_correct: bool
    prediction_flipped: bool


class CounterfactualReport(BaseModel):
    model_name: str
    n_pairs: int
    raw_accuracy: float
    raw_ci: tuple[float, float]
    true_perception_score: float
    true_perception_ci: tuple[float, float]
    shortcut_stickiness_rate: float
    items: list[CounterfactualItemResult]


def generate_counterfactual_pairs(
    families: list[TaskFamilyName],
    n_per_family: int = 2,
    base_seed: int = 200,
    knobs: DifficultyKnobs | None = None,
    require_cv_ocr: bool = False,
) -> list[tuple[CounterfactualPair, bytes, bytes]]:
    """Generate verified minimal-pair counterfactuals across requested families."""
    base_knobs = knobs or DifficultyKnobs(n_elements=5, min_value_gap=6.0, clutter_level=0.2)
    pairs: list[tuple[CounterfactualPair, bytes, bytes]] = []

    for f_idx, fname in enumerate(families):
        fam = get_family(fname)
        collected = 0
        attempt = 0
        while collected < n_per_family and attempt < n_per_family * 6:
            seed = base_seed + f_idx * 100 + attempt
            attempt += 1
            spec = fam.build_spec(seed=seed, knobs=base_knobs)
            orig_rec, orig_ren = generate_and_verify(spec, require_cv_ocr=require_cv_ocr)
            if not orig_rec.verification.passed:
                continue
            cf = fam.mutate_counterfactual(spec)
            if cf is None:
                continue
            cf_spec, edit_desc, edit_prop = cf
            cf_rec, cf_ren = generate_and_verify(cf_spec, require_cv_ocr=require_cv_ocr)
            if not cf_rec.verification.passed:
                continue
            pair = CounterfactualPair(
                pair_id=f"cf_{fname}_{seed}",
                edit_description=edit_desc,
                edited_property=edit_prop,
                original=orig_rec,
                counterfactual=cf_rec,
            )
            pairs.append((pair, orig_ren.png_bytes, cf_ren.png_bytes))
            collected += 1

    return pairs


def evaluate_counterfactuals(
    client: VLMClient,
    pairs: list[tuple[CounterfactualPair, bytes, bytes]],
) -> CounterfactualReport:
    """Evaluate a VLM on minimal-pair counterfactuals and compute True-Perception Score."""
    items: list[CounterfactualItemResult] = []
    raw_hits = 0
    both_hits = 0
    stuck_errors = 0

    for pair, orig_png, cf_png in pairs:
        r_orig = client.query(orig_png, pair.original.spec.question, sample=pair.original)
        r_cf = client.query(cf_png, pair.counterfactual.spec.question, sample=pair.counterfactual)

        ok_orig = answers_agree(pair.original.spec.question, r_orig.parsed_answer)
        ok_cf = answers_agree(pair.counterfactual.spec.question, r_cf.parsed_answer)
        both = ok_orig and ok_cf
        flipped = r_orig.parsed_answer.strip().lower() != r_cf.parsed_answer.strip().lower()

        raw_hits += int(ok_orig) + int(ok_cf)
        both_hits += int(both)
        if ok_orig and not ok_cf and not flipped:
            stuck_errors += 1

        items.append(
            CounterfactualItemResult(
                pair_id=pair.pair_id,
                family=pair.original.spec.family,
                edit_description=pair.edit_description,
                orig_gold=pair.original.spec.question.gold_answer,
                orig_pred=r_orig.parsed_answer,
                orig_correct=ok_orig,
                cf_gold=pair.counterfactual.spec.question.gold_answer,
                cf_pred=r_cf.parsed_answer,
                cf_correct=ok_cf,
                both_correct=both,
                prediction_flipped=flipped,
            )
        )

    n = len(items)
    raw_total = 2 * n
    return CounterfactualReport(
        model_name=client.model_name,
        n_pairs=n,
        raw_accuracy=round(raw_hits / raw_total, 4) if raw_total else 0.0,
        raw_ci=wilson_ci(raw_hits, raw_total),
        true_perception_score=round(both_hits / n, 4) if n else 0.0,
        true_perception_ci=wilson_ci(both_hits, n),
        shortcut_stickiness_rate=round(stuck_errors / n, 4) if n else 0.0,
        items=items,
    )

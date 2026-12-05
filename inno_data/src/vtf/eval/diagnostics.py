"""Automated failure-mode taxonomy and per-model Diagnostic Card."""

from __future__ import annotations

from collections import Counter
from typing import Any, Literal

from pydantic import BaseModel

from vtf.core.schema import BaseSceneSpec
from vtf.eval.axis_trap import AxisTrapReport
from vtf.eval.counterfactual_eval import CounterfactualReport
from vtf.eval.invariance import InvarianceReport

FailureCategory = Literal[
    "shortcut_stickiness",
    "skin_fragility",
    "axis_illusion_error",
    "label_binding_error",
    "resolution_or_reasoning_error",
]


class FailureExample(BaseModel):
    source: str
    id: str
    family: str
    category: FailureCategory
    gold_answer: str
    predicted_answer: str
    detail: str


class DiagnosticCard(BaseModel):
    model_name: str
    total_failures: int
    counts: dict[str, int]
    rates: dict[str, float]
    dominant_failure_mode: str
    top_failing_family: str
    examples: list[FailureExample]


def _extract_distractor_candidates(spec: BaseSceneSpec) -> set[str]:
    """Extract alternative labels/values from the scene payload for label-binding checks."""
    out: set[str] = set()
    p = spec.payload
    for key in ("categories", "row_labels", "nodes", "series_names"):
        vals = p.get(key)
        if isinstance(vals, list):
            for v in vals:
                out.add(str(v).strip().lower())
    for key in ("values", "percentages"):
        vals = p.get(key)
        if isinstance(vals, list):
            for v in vals:
                if isinstance(v, (int, float)):
                    out.add(str(int(round(v))))
                    out.add(str(v))
                elif isinstance(v, list):
                    for sub in v:
                        out.add(str(sub))
    return out


def build_diagnostic_card(
    model_name: str,
    cf_report: CounterfactualReport,
    inv_report: InvarianceReport,
    trap_report: AxisTrapReport,
    cf_specs: dict[str, BaseSceneSpec] | None = None,
) -> DiagnosticCard:
    """Classify every model failure across counterfactual, invariance, and axis-trap probes."""
    counts: Counter[str] = Counter()
    family_failures: Counter[str] = Counter()
    examples: list[FailureExample] = []

    def add_failure(
        source: str,
        item_id: str,
        family: str,
        cat: FailureCategory,
        gold: str,
        pred: str,
        detail: str,
    ) -> None:
        counts[cat] += 1
        family_failures[family] += 1
        if len(examples) < 24:
            examples.append(
                FailureExample(
                    source=source,
                    id=item_id,
                    family=family,
                    category=cat,
                    gold_answer=gold,
                    predicted_answer=pred,
                    detail=detail,
                )
            )

    # 1. Counterfactual probes
    for item in cf_report.items:
        if not item.orig_correct:
            cat: FailureCategory = "resolution_or_reasoning_error"
            if cf_specs and item.pair_id in cf_specs:
                cands = _extract_distractor_candidates(cf_specs[item.pair_id])
                if item.orig_pred.strip().lower() in cands and item.orig_pred.strip().lower() != item.orig_gold.strip().lower():
                    cat = "label_binding_error"
            add_failure("counterfactual_orig", item.pair_id, item.family, cat, item.orig_gold, item.orig_pred, item.edit_description)
        if not item.cf_correct:
            if item.orig_correct and not item.prediction_flipped:
                cat = "shortcut_stickiness"
            elif cf_specs and item.pair_id in cf_specs and item.cf_pred.strip().lower() in _extract_distractor_candidates(cf_specs[item.pair_id]):
                cat = "label_binding_error"
            else:
                cat = "resolution_or_reasoning_error"
            add_failure("counterfactual_edit", item.pair_id, item.family, cat, item.cf_gold, item.cf_pred, item.edit_description)

    # 2. Visual invariance probes
    for item in inv_report.items:
        if item.base_correct and not item.reskinned_correct:
            add_failure("invariance", item.pair_id, item.family, "skin_fragility", item.gold_answer, item.reskinned_pred, item.skin_description)
        elif not item.base_correct and item.reskinned_correct:
            add_failure("invariance", item.pair_id, item.family, "skin_fragility", item.gold_answer, item.base_pred, f"Failed base skin; passed {item.skin_description}")
        elif not item.base_correct and not item.reskinned_correct:
            add_failure("invariance", item.pair_id, item.family, "resolution_or_reasoning_error", item.gold_answer, item.reskinned_pred, item.skin_description)

    # 3. Axis-trap probes
    for item in trap_report.items:
        if item.normal_correct and not item.truncated_correct:
            add_failure("axis_trap", item.pair_id, item.family, "axis_illusion_error", item.gold_answer, item.truncated_pred, "Passed normal y=0 axis; failed truncated axis")
        elif not item.normal_correct:
            add_failure("axis_trap", item.pair_id, item.family, "resolution_or_reasoning_error", item.gold_answer, item.normal_pred, "Failed normal y=0 axis")

    total = sum(counts.values())
    all_cats = [
        "shortcut_stickiness",
        "skin_fragility",
        "axis_illusion_error",
        "label_binding_error",
        "resolution_or_reasoning_error",
    ]
    full_counts = {c: int(counts.get(c, 0)) for c in all_cats}
    full_rates = {c: round(full_counts[c] / total, 4) if total else 0.0 for c in all_cats}
    dom_mode = max(all_cats, key=lambda c: full_counts[c]) if total else "none"
    top_fam = family_failures.most_common(1)[0][0] if family_failures else "none"

    return DiagnosticCard(
        model_name=model_name,
        total_failures=total,
        counts=full_counts,
        rates=full_rates,
        dominant_failure_mode=dom_mode,
        top_failing_family=top_fam,
        examples=examples,
    )

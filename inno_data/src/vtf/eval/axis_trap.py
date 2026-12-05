"""Optical-Illusion / Axis-Trap counterfactuals: normal (zero-based) vs truncated axes."""

from __future__ import annotations

import math

from pydantic import BaseModel

import vtf.families  # noqa: F401
from vtf.core.schema import DifficultyKnobs, SampleRecord, TaskFamilyName
from vtf.eval.adapters import VLMClient
from vtf.eval.counterfactual_eval import wilson_ci
from vtf.families.base import get_family
from vtf.verify.pipeline import answers_agree, generate_and_verify


class AxisTrapPair(BaseModel):
    pair_id: str
    family: TaskFamilyName
    y_min_normal: float
    y_min_truncated: float
    normal_record: SampleRecord
    truncated_record: SampleRecord


class AxisTrapItemResult(BaseModel):
    pair_id: str
    family: TaskFamilyName
    gold_answer: str
    normal_pred: str
    truncated_pred: str
    normal_correct: bool
    truncated_correct: bool
    both_correct: bool


class AxisTrapReport(BaseModel):
    model_name: str
    n_pairs: int
    normal_accuracy: float
    normal_ci: tuple[float, float]
    truncated_accuracy: float
    truncated_ci: tuple[float, float]
    axis_trap_drop: float
    both_correct_rate: float
    items: list[AxisTrapItemResult]


def generate_axis_trap_pairs(
    n_per_family: int = 4,
    base_seed: int = 600,
) -> list[tuple[AxisTrapPair, bytes, bytes]]:
    """Build matched (normal y_min=0 vs truncated y_min>0) pairs for bar and line charts."""
    pairs: list[tuple[AxisTrapPair, bytes, bytes]] = []
    target_families: list[TaskFamilyName] = ["bar", "line"]

    for f_idx, fname in enumerate(target_families):
        fam = get_family(fname)
        collected = 0
        attempt = 0
        while collected < n_per_family and attempt < n_per_family * 6:
            seed = base_seed + f_idx * 100 + attempt
            attempt += 1
            depth = "arithmetic" if collected % 2 == 0 else "lookup"
            norm_knobs = DifficultyKnobs(
                n_elements=5,
                min_value_gap=6.0,
                clutter_level=0.1,
                axis_mode="normal",
                question_depth=depth,  # type: ignore[arg-type]
            )
            norm_spec = fam.build_spec(seed=seed, knobs=norm_knobs)
            norm_rec, norm_ren = generate_and_verify(norm_spec, require_cv_ocr=False)
            if not norm_rec.verification.passed:
                continue

            # Create truncated-axis twin with identical data & gold answer
            payload = dict(norm_spec.payload)
            if fname == "bar":
                vals = list(payload["values"])
            else:
                vals = [v for row in payload["series_values"] for v in row]
            vmin = min(vals)
            trunc_ymin = max(5.0, math.floor((vmin - 4.0) / 5.0) * 5.0)
            if trunc_ymin >= vmin - 1.0:
                trunc_ymin = max(1.0, math.floor(vmin - 3.0))
            if trunc_ymin <= 0.0:
                continue

            payload["y_min"] = float(trunc_ymin)
            trunc_knobs = norm_knobs.model_copy(update={"axis_mode": "truncated"})
            trunc_spec = norm_spec.model_copy(update={"knobs": trunc_knobs, "payload": payload})
            trunc_rec, trunc_ren = generate_and_verify(trunc_spec, require_cv_ocr=False)
            if not trunc_rec.verification.passed:
                continue

            pairs.append(
                (
                    AxisTrapPair(
                        pair_id=f"trap_{fname}_{seed}",
                        family=fname,
                        y_min_normal=float(norm_spec.payload["y_min"]),
                        y_min_truncated=float(trunc_ymin),
                        normal_record=norm_rec,
                        truncated_record=trunc_rec,
                    ),
                    norm_ren.png_bytes,
                    trunc_ren.png_bytes,
                )
            )
            collected += 1
    return pairs


def evaluate_axis_traps(
    client: VLMClient,
    pairs: list[tuple[AxisTrapPair, bytes, bytes]],
) -> AxisTrapReport:
    """Measure accuracy drop when identical chart data is rendered on a truncated axis."""
    items: list[AxisTrapItemResult] = []
    norm_hits = 0
    trunc_hits = 0
    both_hits = 0

    for pair, norm_png, trunc_png in pairs:
        r_n = client.query(norm_png, pair.normal_record.spec.question, sample=pair.normal_record)
        r_t = client.query(trunc_png, pair.truncated_record.spec.question, sample=pair.truncated_record)

        ok_n = answers_agree(pair.normal_record.spec.question, r_n.parsed_answer)
        ok_t = answers_agree(pair.truncated_record.spec.question, r_t.parsed_answer)
        both = ok_n and ok_t

        norm_hits += int(ok_n)
        trunc_hits += int(ok_t)
        both_hits += int(both)

        items.append(
            AxisTrapItemResult(
                pair_id=pair.pair_id,
                family=pair.family,
                gold_answer=pair.normal_record.spec.question.gold_answer,
                normal_pred=r_n.parsed_answer,
                truncated_pred=r_t.parsed_answer,
                normal_correct=ok_n,
                truncated_correct=ok_t,
                both_correct=both,
            )
        )

    n = len(items)
    norm_acc = round(norm_hits / n, 4) if n else 0.0
    trunc_acc = round(trunc_hits / n, 4) if n else 0.0
    return AxisTrapReport(
        model_name=client.model_name,
        n_pairs=n,
        normal_accuracy=norm_acc,
        normal_ci=wilson_ci(norm_hits, n),
        truncated_accuracy=trunc_acc,
        truncated_ci=wilson_ci(trunc_hits, n),
        axis_trap_drop=round(norm_acc - trunc_acc, 4),
        both_correct_rate=round(both_hits / n, 4) if n else 0.0,
        items=items,
    )

"""Adaptive staircase testing to measure per-model breaking-point thresholds."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel

import vtf.families  # noqa: F401
from vtf.core.schema import DifficultyKnobs, TaskFamilyName
from vtf.eval.adapters import VLMClient
from vtf.families.base import get_family
from vtf.verify.pipeline import answers_agree, generate_and_verify

StaircaseKnob = Literal["min_value_gap", "n_elements", "clutter_level"]


class StaircaseTrial(BaseModel):
    step: int
    knob_name: StaircaseKnob
    knob_value: float
    seed: int
    sample_id: str
    gold_answer: str
    predicted_answer: str
    correct: bool
    reversal: bool = False


class StaircaseResult(BaseModel):
    model_name: str
    family: TaskFamilyName
    knob_name: StaircaseKnob
    breaking_point: float
    ci_low: float
    ci_high: float
    reversals: list[float]
    trials: list[StaircaseTrial]


def run_adaptive_staircase(
    client: VLMClient,
    family_name: TaskFamilyName,
    knob_name: StaircaseKnob = "min_value_gap",
    max_steps: int = 14,
    base_seed: int = 1000,
    base_knobs: DifficultyKnobs | None = None,
) -> StaircaseResult:
    """Run a 1-up / 2-down adaptive staircase shrinking/increasing a difficulty knob."""
    fam = get_family(family_name)
    knobs_tpl = base_knobs or DifficultyKnobs(question_depth="comparison", n_elements=5, min_value_gap=12.0)

    # Configure direction: "harder" means smaller gap, more elements, or higher clutter
    if knob_name == "min_value_gap":
        level, step_size, lo, hi, harder_dir = 14.0, 2.5, 1.5, 22.0, -1.0
    elif knob_name == "n_elements":
        level, step_size, lo, hi, harder_dir = 4.0, 1.0, 3.0, 10.0, 1.0
    else:
        level, step_size, lo, hi, harder_dir = 0.2, 0.15, 0.0, 1.0, 1.0

    trials: list[StaircaseTrial] = []
    reversals: list[float] = []
    consecutive_correct = 0
    last_direction: int | None = None

    for step in range(max_steps):
        # Update knob cleanly
        val = int(round(level)) if knob_name == "n_elements" else round(float(level), 3)
        knobs = knobs_tpl.model_copy(update={knob_name: val})

        # Retry seed offsets if an extreme knob triggers ambiguity rejection
        rec = None
        rendered = None
        used_seed = base_seed + step * 13
        for attempt in range(8):
            s = used_seed + attempt
            spec = fam.build_spec(seed=s, knobs=knobs)
            cand_rec, cand_ren = generate_and_verify(spec, require_cv_ocr=False)
            if cand_rec.verification.passed:
                rec, rendered = cand_rec, cand_ren
                used_seed = s
                break
        if rec is None or rendered is None:
            # Step back toward easier if infeasible at this extreme
            level = max(lo, min(hi, level - harder_dir * step_size))
            continue

        resp = client.query(rendered.png_bytes, rec.spec.question, sample=rec)
        correct = answers_agree(rec.spec.question, resp.parsed_answer)

        # 1-up / 2-down staircase rule
        new_direction: int | None = None
        if correct:
            consecutive_correct += 1
            if consecutive_correct >= 2:
                new_direction = 1  # move harder
                consecutive_correct = 0
        else:
            consecutive_correct = 0
            new_direction = -1  # move easier

        is_reversal = (
            new_direction is not None
            and last_direction is not None
            and new_direction != last_direction
        )
        if is_reversal:
            reversals.append(float(val))
        if new_direction is not None:
            last_direction = new_direction

        trials.append(
            StaircaseTrial(
                step=step,
                knob_name=knob_name,
                knob_value=float(val),
                seed=used_seed,
                sample_id=rec.sample_id,
                gold_answer=rec.spec.question.gold_answer,
                predicted_answer=resp.parsed_answer,
                correct=correct,
                reversal=is_reversal,
            )
        )

        if new_direction == 1:
            level = max(lo, min(hi, level + harder_dir * step_size))
        elif new_direction == -1:
            # Decay step size gently after reversals for finer threshold resolution
            eff_step = step_size * (0.7 if len(reversals) >= 2 else 1.0)
            level = max(lo, min(hi, level - harder_dir * eff_step))

    # Estimate breaking point from reversals (or trailing trials if < 2 reversals)
    tail = reversals[-4:] if len(reversals) >= 2 else [t.knob_value for t in trials[-4:]] or [float(level)]
    mean_bp = float(sum(tail) / len(tail))
    if len(tail) >= 2:
        var = sum((x - mean_bp) ** 2 for x in tail) / (len(tail) - 1)
        se = math.sqrt(var / len(tail))
        margin = 1.96 * se
    else:
        margin = step_size * 0.5

    return StaircaseResult(
        model_name=client.model_name,
        family=family_name,
        knob_name=knob_name,
        breaking_point=round(mean_bp, 3),
        ci_low=round(max(lo, mean_bp - margin), 3),
        ci_high=round(min(hi, mean_bp + margin), 3),
        reversals=reversals,
        trials=trials,
    )

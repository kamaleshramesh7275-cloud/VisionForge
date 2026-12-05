"""Failure heatmap generation across 2D difficulty axes with 95% Wilson CIs."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

import vtf.families  # noqa: F401
from vtf.core.schema import DifficultyKnobs, QuestionDepth, TaskFamilyName
from vtf.eval.adapters import VLMClient
from vtf.eval.counterfactual_eval import wilson_ci
from vtf.families.base import get_family
from vtf.verify.pipeline import answers_agree, generate_and_verify


class HeatmapCell(BaseModel):
    row_label: str
    col_label: str
    correct: int
    total: int
    accuracy: float
    ci_low: float
    ci_high: float


class HeatmapReport(BaseModel):
    model_name: str
    row_axis: str
    col_axis: str
    rows: list[str]
    cols: list[str]
    cells: list[HeatmapCell]
    overall_accuracy: float
    overall_ci: tuple[float, float]


def run_failure_heatmap(
    client: VLMClient,
    families: list[TaskFamilyName],
    depths: list[QuestionDepth] | None = None,
    clutter_levels: list[float] | None = None,
    samples_per_cell: int = 3,
    base_seed: int = 500,
) -> HeatmapReport:
    """Evaluate a VLM across (question_depth x clutter_level) or (family x depth) grid."""
    depths = depths or ["lookup", "comparison", "arithmetic", "multi_hop"]
    clutter_levels = clutter_levels or [0.0, 0.4, 0.8]

    cells: list[HeatmapCell] = []
    tot_correct = 0
    tot_count = 0

    for r_idx, depth in enumerate(depths):
        for c_idx, clutter in enumerate(clutter_levels):
            cell_hits = 0
            cell_total = 0
            for s_idx in range(samples_per_cell):
                fname = families[(r_idx + c_idx + s_idx) % len(families)]
                fam = get_family(fname)
                knobs = DifficultyKnobs(
                    n_elements=5,
                    min_value_gap=6.0,
                    clutter_level=clutter,
                    question_depth=depth,
                )
                seed = base_seed + r_idx * 100 + c_idx * 20 + s_idx
                spec = fam.build_spec(seed=seed, knobs=knobs)
                rec, ren = generate_and_verify(spec, require_cv_ocr=False)
                if not rec.verification.passed:
                    continue
                resp = client.query(ren.png_bytes, rec.spec.question, sample=rec)
                ok = answers_agree(rec.spec.question, resp.parsed_answer)
                cell_hits += int(ok)
                cell_total += 1
            ci_lo, ci_hi = wilson_ci(cell_hits, cell_total)
            cells.append(
                HeatmapCell(
                    row_label=depth,
                    col_label=f"clutter={clutter:.1f}",
                    correct=cell_hits,
                    total=cell_total,
                    accuracy=round(cell_hits / cell_total, 4) if cell_total else 0.0,
                    ci_low=ci_lo,
                    ci_high=ci_hi,
                )
            )
            tot_correct += cell_hits
            tot_count += cell_total

    return HeatmapReport(
        model_name=client.model_name,
        row_axis="question_depth",
        col_axis="clutter_level",
        rows=list(depths),
        cols=[f"clutter={c:.1f}" for c in clutter_levels],
        cells=cells,
        overall_accuracy=round(tot_correct / tot_count, 4) if tot_count else 0.0,
        overall_ci=wilson_ci(tot_correct, tot_count),
    )

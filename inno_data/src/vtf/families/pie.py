"""Pie / donut chart task family."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from pydantic import BaseModel

from vtf.core.renderer import RenderedArtifacts, deterministic_style, get_palette, render_figure
from vtf.core.rng import make_rng
from vtf.core.schema import BaseSceneSpec, DifficultyKnobs, QuestionSpec
from vtf.families.base import TaskFamily, register_family
from vtf.verify.ambiguity import (
    check_distinct_labels,
    check_min_numeric_gap,
    check_unique_extrema,
)
from vtf.verify.cv_ocr import color_mask, decode_png, ocr_extract_tokens
from vtf.verify.svg_inspector import element_points, find_elements_by_id_prefix, polygon_area_svg

PIE_CATEGORIES = [
    ["Compute", "Storage", "Network", "Security", "Analytics", "Observability", "AI/ML", "Database", "Auth", "CDN"],
    ["Enterprise", "MidMarket", "SMB", "SelfServe", "PublicSec", "Partner", "OEM", "Academic", "Gov", "Direct"],
    ["Timeout", "AuthErr", "RateLimit", "Schema", "Network", "OOM", "DiskFull", "DNS", "TLS", "Config"],
    ["Retail", "Health", "Finance", "Energy", "Media", "Transit", "Edu", "Agri", "Gov", "Tech"],
]

PIE_TITLES = [
    "Cloud Infrastructure Cost Allocation (%)",
    "Annual Recurring Revenue Mix (%)",
    "Production Incident Root-Cause Share (%)",
    "Enterprise Sector Distribution (%)",
]


class PiePayload(BaseModel):
    """Structured scene spec for pie / donut charts."""

    categories: list[str]
    percentages: list[float]
    colors: list[str]
    donut: bool = False
    start_angle: float = 90.0
    distractor_notes: list[str] = []


def _distinct_slice_colors(palette_name: str, count: int) -> list[str]:
    """Ensure every pie slice has a distinct RGB color for pixel-area verification."""
    base = get_palette(palette_name, max(count, 10))
    seen: set[str] = set()
    unique: list[str] = []
    for c in base:
        if c not in seen:
            seen.add(c)
            unique.append(c)
    # Deterministic fallback colors if palette has fewer than `count` unique colors
    fallback = [
        "#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e",
        "#e6ab02", "#a6761d", "#0072b2", "#cc79a7", "#009e73",
    ]
    for c in fallback:
        if len(unique) >= count:
            break
        if c not in seen:
            seen.add(c)
            unique.append(c)
    return unique[:count]


def _solve_pie(
    categories: list[str],
    percentages: list[float],
    template_id: str,
    target_idx: int,
    pair_indices: tuple[int, int],
    extrema_kind: str,
    knobs: DifficultyKnobs,
) -> QuestionSpec:
    if template_id == "pie_lookup":
        cat = categories[target_idx]
        pct = percentages[target_idx]
        return QuestionSpec(
            question_id=f"{template_id}_{cat}",
            template_id=template_id,
            depth="lookup",
            prompt=f"What percentage share does '{cat}' represent in the chart? Answer with a number.",
            answer_type="number",
            gold_answer=str(int(round(pct))),
            numeric_value=float(round(pct)),
            tolerance=max(1.5, knobs.min_value_gap * 0.25),
        )
    if template_id == "pie_comparison":
        idx = int(np.argmax(percentages)) if extrema_kind == "max" else int(np.argmin(percentages))
        word = "largest" if extrema_kind == "max" else "smallest"
        return QuestionSpec(
            question_id=f"{template_id}_{extrema_kind}",
            template_id=template_id,
            depth="comparison",
            prompt=f"Which category has the {word} slice in the chart? Answer with the category label.",
            answer_type="string",
            gold_answer=categories[idx],
            choices=list(categories),
        )
    if template_id == "pie_arithmetic":
        i_a, i_b = pair_indices
        total = percentages[i_a] + percentages[i_b]
        return QuestionSpec(
            question_id=f"{template_id}_{categories[i_a]}_{categories[i_b]}",
            template_id=template_id,
            depth="arithmetic",
            prompt=(
                f"What is the combined percentage of '{categories[i_a]}' and '{categories[i_b]}'? "
                "Answer with a number."
            ),
            answer_type="number",
            gold_answer=str(int(round(total))),
            numeric_value=float(round(total)),
            tolerance=max(2.0, knobs.min_value_gap * 0.35),
        )
    ref_pct = percentages[target_idx]
    count_gt = sum(1 for p in percentages if p > ref_pct + 1e-6)
    return QuestionSpec(
        question_id=f"pie_multi_hop_{categories[target_idx]}",
        template_id="pie_multi_hop",
        depth="multi_hop",
        prompt=(
            f"How many slices have a strictly larger share than '{categories[target_idx]}'? "
            "Answer with an integer."
        ),
        answer_type="number",
        gold_answer=str(count_gt),
        numeric_value=float(count_gt),
        tolerance=0.0,
    )


class PieFamily(TaskFamily):
    """Pie and donut chart family with area-based SVG and OpenCV verification."""

    name = "pie"

    def make_title(self, seed: int, knobs: DifficultyKnobs) -> str:
        py_rng, _ = make_rng(seed + 23)
        return py_rng.choice(PIE_TITLES)

    def sample_payload(self, seed: int, knobs: DifficultyKnobs) -> dict[str, Any]:
        py_rng, _ = make_rng(seed)
        pool = py_rng.choice(PIE_CATEGORIES)
        n = max(3, min(knobs.n_elements, len(pool), 8))
        categories = list(pool[:n])

        # Build separated integer percentages summing to 100
        effective_gap = max(2, int(round(min(knobs.min_value_gap, max(2.0, (100 - 4 * n) / max(1, n * (n - 1) / 2))))))
        min_sum = n * 4 + effective_gap * (n * (n - 1) // 2)
        if min_sum <= 100:
            vals = [4 + i * effective_gap for i in range(n)]
            rem = 100 - sum(vals)
            # Add remainder to the largest slice (or distribute without breaking gap)
            vals[-1] += rem
        else:
            # Fallback proportional split
            raw = [4 + i * 2 for i in range(n)]
            s = sum(raw)
            vals = [max(3, int(round(r * 100 / s))) for r in raw]
            vals[-1] += 100 - sum(vals)

        py_rng.shuffle(vals)
        colors = _distinct_slice_colors(knobs.palette, n)
        donut = knobs.clutter_level >= 0.45
        start_angle = float((90 + int(round(knobs.rotation_deg))) % 360)
        distractor_notes = [
            f"Ref {i + 1}: target={py_rng.randint(10, 40)}%"
            for i in range(knobs.n_distractors)
        ]

        target_idx = py_rng.randrange(n)
        pair_indices = py_rng.sample(range(n), 2)
        extrema_kind = "max" if seed % 2 == 0 else "min"

        payload = PiePayload(
            categories=categories,
            percentages=[float(v) for v in vals],
            colors=colors,
            donut=donut,
            start_angle=start_angle,
            distractor_notes=distractor_notes,
        ).model_dump()
        payload["_q_params"] = {
            "target_idx": target_idx,
            "pair_indices": pair_indices,
            "extrema_kind": extrema_kind,
        }
        return payload

    def _template_for_depth(self, depth: str) -> str:
        return {
            "lookup": "pie_lookup",
            "comparison": "pie_comparison",
            "arithmetic": "pie_arithmetic",
            "multi_hop": "pie_multi_hop",
        }[depth]

    def solve(self, payload: dict[str, Any], knobs: DifficultyKnobs, seed: int) -> QuestionSpec:
        data = PiePayload.model_validate(payload)
        q_params = payload.get("_q_params", {})
        return _solve_pie(
            categories=data.categories,
            percentages=data.percentages,
            template_id=self._template_for_depth(knobs.question_depth),
            target_idx=int(q_params.get("target_idx", 0)) % len(data.categories),
            pair_indices=tuple(q_params.get("pair_indices", [0, 1])),  # type: ignore[arg-type]
            extrema_kind=str(q_params.get("extrema_kind", "max")),
            knobs=knobs,
        )

    def render(self, spec: BaseSceneSpec) -> RenderedArtifacts:
        data = PiePayload.model_validate(spec.payload)
        with deterministic_style(spec.knobs.font_family):
            fig, ax = plt.subplots(figsize=(6.8, 5.0))
            wedgeprops = {"edgecolor": "#ffffff", "linewidth": 1.5}
            if data.donut:
                wedgeprops["width"] = 0.55

            labels = data.categories if spec.knobs.legend_pos == "none" else None
            wedges, _texts, autotexts = ax.pie(
                data.percentages,
                labels=labels,
                colors=data.colors,
                startangle=data.start_angle,
                autopct="%1.0f%%",
                pctdistance=0.72 if data.donut else 0.65,
                wedgeprops=wedgeprops,
            )
            for idx, w in enumerate(wedges):
                w.set_gid(f"vtf_slice_{idx}")
            for at in autotexts:
                at.set_fontsize(8.5)
                at.set_color("#111111")
                at.set_bbox({"boxstyle": "round,pad=0.15", "facecolor": "#ffffff", "alpha": 0.78, "edgecolor": "none"})

            if spec.knobs.legend_pos != "none":
                loc_map = {
                    "top": "upper left",
                    "right": "center left",
                    "bottom": "lower left",
                    "inside": "lower right",
                }
                bbox = (1.0, 0.5) if spec.knobs.legend_pos == "right" else None
                ax.legend(
                    wedges,
                    data.categories,
                    title="Categories",
                    loc=loc_map.get(spec.knobs.legend_pos, "upper left"),
                    bbox_to_anchor=bbox,
                    fontsize=8,
                )

            for idx, note in enumerate(data.distractor_notes):
                fig.text(0.02, 0.03 + 0.04 * idx, note, fontsize=7.5, color="#666666")

            ax.set_title(spec.title, fontsize=12, fontweight="bold", pad=10)
            ax.axis("equal")
            fig.tight_layout()
            return render_figure(fig)

    def check_ambiguity(self, spec: BaseSceneSpec) -> list[str]:
        data = PiePayload.model_validate(spec.payload)
        issues = check_distinct_labels(data.categories)
        effective_gap = min(spec.knobs.min_value_gap, 4.0) if len(data.percentages) >= 6 else spec.knobs.min_value_gap
        issues.extend(check_min_numeric_gap(data.percentages, min(effective_gap, 3.0), "pie percentages"))
        issues.extend(check_unique_extrema(data.percentages, 1.5, "pie percentages"))
        if any(p < 3.0 for p in data.percentages):
            issues.append("Pie slice smaller than 3% is visually ambiguous.")
        return issues

    def verify_svg(self, spec: BaseSceneSpec, svg_text: str) -> dict[str, Any]:
        data = PiePayload.model_validate(spec.payload)
        slices = find_elements_by_id_prefix(svg_text, "vtf_slice_")
        if len(slices) != len(data.categories):
            return {"answer": None, "error": f"Expected {len(data.categories)} slices, found {len(slices)}."}
        areas: list[float] = []
        for idx in range(len(data.categories)):
            nodes = slices.get(f"vtf_slice_{idx}", [])
            pts = element_points(nodes)
            areas.append(polygon_area_svg(pts))
        total_area = sum(areas)
        if total_area <= 0:
            return {"answer": None, "error": "Zero total SVG slice area."}
        measured_pcts = [100.0 * a / total_area for a in areas]
        q_params = spec.payload.get("_q_params", {})
        re_q = _solve_pie(
            categories=data.categories,
            percentages=measured_pcts,
            template_id=spec.question.template_id,
            target_idx=int(q_params.get("target_idx", 0)) % len(data.categories),
            pair_indices=tuple(q_params.get("pair_indices", [0, 1])),  # type: ignore[arg-type]
            extrema_kind=str(q_params.get("extrema_kind", "max")),
            knobs=spec.knobs,
        )
        return {"answer": re_q.gold_answer, "measured_pcts": [round(p, 2) for p in measured_pcts]}

    def verify_cv_ocr(self, spec: BaseSceneSpec, png_bytes: bytes) -> dict[str, Any]:
        data = PiePayload.model_validate(spec.payload)
        img = decode_png(png_bytes)
        # Exclude white legend/background by measuring pixel area per unique slice color
        px_areas = [int((color_mask(img, col, tolerance=16) > 0).sum()) for col in data.colors]
        total_px = sum(px_areas)
        ocr_ok, ocr_tokens = ocr_extract_tokens(img)
        if total_px <= 0 or any(a == 0 for a in px_areas):
            return {
                "answer": None,
                "px_areas": px_areas,
                "ocr_available": ocr_ok,
                "ocr_labels": ocr_tokens,
                "error": "Failed to detect all colored pie slices via OpenCV.",
            }
        measured_pcts = [100.0 * a / total_px for a in px_areas]
        q_params = spec.payload.get("_q_params", {})
        re_q = _solve_pie(
            categories=data.categories,
            percentages=measured_pcts,
            template_id=spec.question.template_id,
            target_idx=int(q_params.get("target_idx", 0)) % len(data.categories),
            pair_indices=tuple(q_params.get("pair_indices", [0, 1])),  # type: ignore[arg-type]
            extrema_kind=str(q_params.get("extrema_kind", "max")),
            knobs=spec.knobs,
        )
        return {
            "answer": re_q.gold_answer,
            "measured_pcts": [round(p, 2) for p in measured_pcts],
            "ocr_available": ocr_ok,
            "ocr_labels": ocr_tokens,
        }

    def mutate_counterfactual(
        self, spec: BaseSceneSpec
    ) -> tuple[BaseSceneSpec, str, str] | None:
        payload = dict(spec.payload)
        base_pcts = list(payload["percentages"])
        cats = list(payload["categories"])
        q_params = dict(payload.get("_q_params", {}))
        depth = spec.knobs.question_depth

        def try_cand(cand_pcts: list[float], desc: str, prop: str) -> tuple[BaseSceneSpec, str, str] | None:
            cand_payload = dict(payload)
            cand_payload["percentages"] = cand_pcts
            cand_spec = self.rebuild_question(spec.model_copy(update={"payload": cand_payload}))
            if cand_spec.question.gold_answer == spec.question.gold_answer:
                return None
            if self.check_ambiguity(cand_spec):
                return None
            return cand_spec, desc, prop

        if depth == "comparison":
            order = sorted(range(len(base_pcts)), key=lambda i: base_pcts[i])
            extrema = str(q_params.get("extrema_kind", "max"))
            i1, i2 = (order[-1], order[-2]) if extrema == "max" else (order[0], order[1])
            cand = list(base_pcts)
            cand[i1], cand[i2] = cand[i2], cand[i1]
            return try_cand(cand, f"Swap shares of '{cats[i1]}' and '{cats[i2]}'", f"percentages[{i1},{i2}]")

        if depth in ("lookup", "arithmetic"):
            idx = int(q_params.get("target_idx", 0)) % len(base_pcts)
            if depth == "arithmetic":
                i_a, i_b = q_params.get("pair_indices", [0, 1])
                idx = i_a
                others = [j for j in range(len(base_pcts)) if j not in (i_a, i_b)]
            else:
                others = [j for j in range(len(base_pcts)) if j != idx]
            for other in others:
                cand = list(base_pcts)
                cand[idx], cand[other] = cand[other], cand[idx]
                res = try_cand(cand, f"Swap shares of '{cats[idx]}' and '{cats[other]}'", f"percentages[{idx},{other}]")
                if res is not None:
                    return res
            return None

        ref_idx = int(q_params.get("target_idx", 0)) % len(base_pcts)
        for pick in range(len(base_pcts)):
            if pick == ref_idx:
                continue
            cand = list(base_pcts)
            cand[ref_idx], cand[pick] = cand[pick], cand[ref_idx]
            res = try_cand(cand, f"Swap percentages of '{cats[ref_idx]}' and '{cats[pick]}'", f"percentages[{ref_idx},{pick}]")
            if res is not None:
                return res
        return None


register_family(PieFamily())

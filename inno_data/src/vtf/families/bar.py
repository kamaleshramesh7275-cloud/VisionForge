"""Bar chart task family: vertical/horizontal bars, normal/truncated/log/dual axes."""

from __future__ import annotations

import math
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
from pydantic import BaseModel

from vtf.core.renderer import (
    RenderedArtifacts,
    add_clutter,
    deterministic_style,
    get_palette,
    render_figure,
)
from vtf.core.rng import make_rng
from vtf.core.schema import BaseSceneSpec, DifficultyKnobs, QuestionSpec
from vtf.families.base import TaskFamily, register_family
from vtf.verify.ambiguity import (
    check_distinct_labels,
    check_min_numeric_gap,
    check_unique_extrema,
)
from vtf.verify.cv_ocr import decode_png, measure_color_contours, ocr_extract_tokens
from vtf.verify.svg_inspector import (
    element_bbox,
    extract_svg_texts,
    find_elements_by_id_prefix,
)

CATEGORY_POOLS = [
    ["us-east", "us-west", "eu-west", "eu-cent", "ap-south", "ap-east", "ca-cent", "sa-east", "me-cent", "af-south"],
    ["Compute", "Storage", "Network", "Security", "Analytics", "Platform", "Identity", "Support", "Routing", "Caching"],
    ["MMLU", "GSM8K", "MMMU", "DocVQA", "ChartQA", "MathVista", "OCRBench", "RealWorld", "LogicQA", "InfoVQA"],
    ["Solar", "Wind", "Hydro", "Nuclear", "Gas", "Geothermal", "Biomass", "Tidal", "Storage", "Grid"],
    ["North", "South", "East", "West", "Central", "Coastal", "Highland", "Metro", "Valley", "Border"],
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
]

BAR_TITLES = [
    "Regional Cloud Throughput (k req/s)",
    "Q4 Infrastructure Spend by Service ($k)",
    "Multimodal Benchmark Accuracy (%)",
    "Annual Renewable Capacity by Source (MWh)",
    "Regional Fulfillment Volume (k units)",
    "Monthly Production Deployments",
]


class BarPayload(BaseModel):
    """Structured scene specification for a bar chart."""

    categories: list[str]
    values: list[float]
    secondary_values: list[float] | None = None
    orientation: Literal["vertical", "horizontal"] = "vertical"
    y_min: float = 0.0
    y_max: float = 100.0
    unit: str = "units"
    colors: list[str]
    distractor_notes: list[str] = []


def _format_num(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.1f}"


def _solve_from_series(
    categories: list[str],
    values: list[float],
    template_id: str,
    target_idx: int,
    pair_indices: tuple[int, int],
    extrema_kind: str,
    knobs: DifficultyKnobs,
) -> QuestionSpec:
    """Shared solver logic used by both Path A (spec) and Path B (measured)."""
    i_a, i_b = pair_indices
    if template_id == "bar_lookup":
        cat = categories[target_idx]
        val = values[target_idx]
        return QuestionSpec(
            question_id=f"{template_id}_{cat}",
            template_id=template_id,
            depth="lookup",
            prompt=f"What is the value of '{cat}' in the bar chart? Answer with a number.",
            answer_type="number",
            gold_answer=_format_num(val),
            numeric_value=float(val),
            tolerance=max(1.5, knobs.min_value_gap * 0.25),
        )
    if template_id == "bar_comparison":
        if extrema_kind == "max":
            idx = int(np.argmax(values))
            prompt = "Which category has the highest bar value? Answer with the category label."
        else:
            idx = int(np.argmin(values))
            prompt = "Which category has the lowest bar value? Answer with the category label."
        return QuestionSpec(
            question_id=f"{template_id}_{extrema_kind}",
            template_id=template_id,
            depth="comparison",
            prompt=prompt,
            answer_type="string",
            gold_answer=categories[idx],
            choices=list(categories),
        )
    if template_id == "bar_arithmetic":
        cat_a, cat_b = categories[i_a], categories[i_b]
        diff = abs(values[i_a] - values[i_b])
        return QuestionSpec(
            question_id=f"{template_id}_{cat_a}_{cat_b}",
            template_id=template_id,
            depth="arithmetic",
            prompt=(
                f"What is the absolute difference between '{cat_a}' and '{cat_b}'? "
                "Answer with a number."
            ),
            answer_type="number",
            gold_answer=_format_num(diff),
            numeric_value=float(diff),
            tolerance=max(2.0, knobs.min_value_gap * 0.35),
        )
    # multi_hop
    ref_cat = categories[target_idx]
    ref_val = values[target_idx]
    count_above = sum(1 for v in values if v > ref_val + 1e-6)
    return QuestionSpec(
        question_id=f"{template_id}_{ref_cat}",
        template_id="bar_multi_hop",
        depth="multi_hop",
        prompt=(
            f"How many categories have a value strictly greater than '{ref_cat}'? "
            "Answer with an integer."
        ),
        answer_type="number",
        gold_answer=str(count_above),
        numeric_value=float(count_above),
        tolerance=0.0,
    )


class BarFamily(TaskFamily):
    """Bar chart generator, renderer, and dual-path verifier."""

    name = "bar"

    def make_title(self, seed: int, knobs: DifficultyKnobs) -> str:
        py_rng, _ = make_rng(seed + 11)
        return py_rng.choice(BAR_TITLES)

    def sample_payload(self, seed: int, knobs: DifficultyKnobs) -> dict[str, Any]:
        py_rng, np_rng = make_rng(seed)
        pool = py_rng.choice(CATEGORY_POOLS)
        n = min(knobs.n_elements, len(pool))
        categories = list(pool[:n])

        gap = max(2.0, float(knobs.min_value_gap))
        # Generate strictly separated values so gap constraints are satisfied cleanly
        base_start = float(py_rng.randint(15, 35))
        step_extras = np_rng.integers(0, max(2, int(round(gap * 0.6))), size=n).tolist()
        sorted_vals = []
        curr = base_start
        for i in range(n):
            if i > 0:
                curr += gap + float(step_extras[i])
            sorted_vals.append(round(curr, 1))
        py_rng.shuffle(sorted_vals)
        values = [int(round(v)) if gap >= 3.0 else round(v, 1) for v in sorted_vals]

        # Axis bounds depending on axis_mode
        vmin, vmax = min(values), max(values)
        if knobs.axis_mode == "truncated":
            y_min = max(0.0, math.floor((vmin - max(4.0, gap * 0.6)) / 5.0) * 5.0)
            y_max = math.ceil((vmax + gap * 0.8) / 5.0) * 5.0
        elif knobs.axis_mode == "log":
            y_min = max(1.0, math.floor(vmin * 0.5))
            y_max = math.ceil(vmax * 1.4)
        else:
            y_min = 0.0
            y_max = math.ceil((vmax + max(18.0, vmax * 0.28)) / 10.0) * 10.0

        secondary_values = None
        if knobs.axis_mode == "dual":
            secondary_values = [round(py_rng.uniform(10.0, 90.0), 1) for _ in range(n)]

        orientation: Literal["vertical", "horizontal"] = (
            "horizontal" if (seed % 5 == 0 and knobs.axis_mode == "normal") else "vertical"
        )
        colors = get_palette(knobs.palette, n)
        distractor_notes = [
            f"Note {i + 1}: baseline={py_rng.randint(10, 95)}"
            for i in range(knobs.n_distractors)
        ]

        # Deterministic question parameter choices stored in metadata/payload for Path B parity
        target_idx = py_rng.randrange(n)
        idx_pair = py_rng.sample(range(n), 2)
        extrema_kind = "max" if seed % 2 == 0 else "min"

        payload = BarPayload(
            categories=categories,
            values=[float(v) for v in values],
            secondary_values=secondary_values,
            orientation=orientation,
            y_min=float(y_min),
            y_max=float(y_max),
            unit="units",
            colors=colors,
            distractor_notes=distractor_notes,
        ).model_dump()
        payload["_q_params"] = {
            "target_idx": target_idx,
            "pair_indices": idx_pair,
            "extrema_kind": extrema_kind,
        }
        return payload

    def _template_for_depth(self, depth: str) -> str:
        return {
            "lookup": "bar_lookup",
            "comparison": "bar_comparison",
            "arithmetic": "bar_arithmetic",
            "multi_hop": "bar_multi_hop",
        }[depth]

    def solve(self, payload: dict[str, Any], knobs: DifficultyKnobs, seed: int) -> QuestionSpec:
        data = BarPayload.model_validate(payload)
        q_params = payload.get("_q_params", {})
        target_idx = int(q_params.get("target_idx", 0)) % len(data.categories)
        raw_pair = q_params.get("pair_indices", [0, min(1, len(data.categories) - 1)])
        pair_indices = (int(raw_pair[0]), int(raw_pair[1]))
        extrema_kind = str(q_params.get("extrema_kind", "max"))
        template_id = self._template_for_depth(knobs.question_depth)
        return _solve_from_series(
            categories=data.categories,
            values=data.values,
            template_id=template_id,
            target_idx=target_idx,
            pair_indices=pair_indices,
            extrema_kind=extrema_kind,
            knobs=knobs,
        )

    def render(self, spec: BaseSceneSpec) -> RenderedArtifacts:
        data = BarPayload.model_validate(spec.payload)
        _, np_rng = make_rng(spec.seed + 99)

        with deterministic_style(spec.knobs.font_family):
            fig, ax = plt.subplots(figsize=(7.2, 4.6))
            ax.patch.set_gid("vtf_plot_frame")

            positions = np.arange(len(data.categories))
            if data.orientation == "vertical":
                bars = ax.bar(
                    positions,
                    data.values,
                    width=0.62,
                    color=data.colors,
                    edgecolor="#111111",
                    linewidth=0.8,
                    zorder=3,
                )
                ax.set_xticks(positions)
                ax.set_xticklabels(
                    data.categories,
                    rotation=spec.knobs.rotation_deg,
                    ha="right" if spec.knobs.rotation_deg > 10 else "center",
                )
                if spec.knobs.axis_mode == "log":
                    ax.set_yscale("log")
                ax.set_ylim(data.y_min, data.y_max)
                ax.set_ylabel(data.unit)
            else:
                bars = ax.barh(
                    positions,
                    data.values,
                    height=0.62,
                    color=data.colors,
                    edgecolor="#111111",
                    linewidth=0.8,
                    zorder=3,
                )
                ax.set_yticks(positions)
                ax.set_yticklabels(data.categories)
                ax.invert_yaxis()
                ax.set_xlim(data.y_min, data.y_max)
                ax.set_xlabel(data.unit)

            for idx, patch in enumerate(bars):
                patch.set_gid(f"vtf_bar_{idx}")

            if data.secondary_values is not None and data.orientation == "vertical":
                ax2 = ax.twinx()
                ax2.plot(
                    positions,
                    data.secondary_values,
                    color="#111111",
                    marker="o",
                    linestyle="--",
                    linewidth=1.5,
                    label="Index %",
                    zorder=4,
                )
                ax2.set_ylabel("Index (%)")
                ax2.set_ylim(0, 100)

            add_clutter(ax, spec.knobs.clutter_level, np_rng, allow_grid=True)

            if spec.knobs.legend_pos != "none":
                if spec.knobs.legend_pos == "top":
                    ax.legend(
                        bars[: min(3, len(bars))],
                        data.categories[: min(3, len(data.categories))],
                        loc="lower center",
                        bbox_to_anchor=(0.5, 1.01),
                        ncol=3,
                        framealpha=0.9,
                        fontsize=8,
                    )
                elif spec.knobs.legend_pos == "right":
                    ax.legend(
                        bars[: min(3, len(bars))],
                        data.categories[: min(3, len(data.categories))],
                        loc="center left",
                        bbox_to_anchor=(1.02, 0.5),
                        framealpha=0.9,
                        fontsize=8,
                    )
                elif spec.knobs.legend_pos == "bottom":
                    ax.legend(
                        bars[: min(3, len(bars))],
                        data.categories[: min(3, len(data.categories))],
                        loc="upper center",
                        bbox_to_anchor=(0.5, -0.16),
                        ncol=3,
                        framealpha=0.9,
                        fontsize=8,
                    )
                else:
                    ax.legend(
                        bars[: min(3, len(bars))],
                        data.categories[: min(3, len(data.categories))],
                        loc="upper right",
                        framealpha=0.85,
                        fontsize=8,
                    )

            for idx, note in enumerate(data.distractor_notes):
                fig.text(
                    0.02 + 0.25 * (idx % 3),
                    0.015 + 0.04 * (idx // 3),
                    note,
                    fontsize=7.5,
                    color="#666666",
                    alpha=0.85,
                    bbox={"boxstyle": "round,pad=0.2", "facecolor": "#f7f7f7", "edgecolor": "#dddddd"},
                )

            ax.set_title(spec.title, fontsize=12, fontweight="bold", pad=22 if spec.knobs.legend_pos == "top" else 10)
            fig.tight_layout()
            return render_figure(fig)

    def check_ambiguity(self, spec: BaseSceneSpec) -> list[str]:
        data = BarPayload.model_validate(spec.payload)
        issues: list[str] = []
        issues.extend(check_distinct_labels(data.categories))
        issues.extend(check_min_numeric_gap(data.values, spec.knobs.min_value_gap, "bar values"))
        issues.extend(check_unique_extrema(data.values, spec.knobs.min_value_gap, "bar values"))
        if any(v <= data.y_min for v in data.values):
            issues.append("At least one bar value is at or below axis minimum (clipped/invisible).")
        if any(v > data.y_max for v in data.values):
            issues.append("At least one bar exceeds axis maximum.")
        if spec.knobs.axis_mode == "log" and any(v <= 0 for v in data.values):
            issues.append("Log axis requires strictly positive bar values.")
        return issues

    def _reconstruct_bar_values_from_lengths(
        self,
        lengths: list[float],
        frame_span: float,
        y_min: float,
        y_max: float,
        axis_mode: str,
    ) -> list[float]:
        """Map rendered bar lengths (SVG pt or OpenCV px) back to data values."""
        if frame_span <= 0:
            return []
        vals: list[float] = []
        for ln in lengths:
            frac = max(0.0, min(1.5, ln / frame_span))
            if axis_mode == "log" and y_min > 0 and y_max > y_min:
                val = math.exp(math.log(y_min) + frac * (math.log(y_max) - math.log(y_min)))
            else:
                val = y_min + frac * (y_max - y_min)
            vals.append(val)
        return vals

    def verify_svg(self, spec: BaseSceneSpec, svg_text: str) -> dict[str, Any]:
        data = BarPayload.model_validate(spec.payload)
        frames = find_elements_by_id_prefix(svg_text, "vtf_plot_frame")
        bars = find_elements_by_id_prefix(svg_text, "vtf_bar_")

        if "vtf_plot_frame" not in frames or len(bars) != len(data.categories):
            return {
                "answer": None,
                "bar_count": len(bars),
                "error": "Missing plot frame or mismatched bar count in SVG.",
            }

        frame_box = element_bbox(frames["vtf_plot_frame"])
        if frame_box is None:
            return {"answer": None, "error": "Empty SVG plot frame."}

        lengths: list[float] = []
        for idx in range(len(data.categories)):
            b_nodes = bars.get(f"vtf_bar_{idx}")
            b_box = element_bbox(b_nodes) if b_nodes else None
            if b_box is None:
                return {"answer": None, "error": f"Missing SVG geometry for bar {idx}."}
            # Clamp bar path to plot frame to match SVG clip-path (crucial for truncated axes)
            vis_h = max(0.0, min(b_box.ymax, frame_box.ymax) - max(b_box.ymin, frame_box.ymin))
            vis_w = max(0.0, min(b_box.xmax, frame_box.xmax) - max(b_box.xmin, frame_box.xmin))
            lengths.append(vis_h if data.orientation == "vertical" else vis_w)

        frame_span = frame_box.height if data.orientation == "vertical" else frame_box.width
        measured_vals = self._reconstruct_bar_values_from_lengths(
            lengths, frame_span, data.y_min, data.y_max, spec.knobs.axis_mode
        )
        # Also verify category labels exist in SVG text nodes
        svg_texts = [str(item["text"]) for item in extract_svg_texts(svg_text)]
        q_params = spec.payload.get("_q_params", {})
        re_q = _solve_from_series(
            categories=data.categories,
            values=measured_vals,
            template_id=spec.question.template_id,
            target_idx=int(q_params.get("target_idx", 0)) % len(data.categories),
            pair_indices=tuple(q_params.get("pair_indices", [0, 1])),  # type: ignore[arg-type]
            extrema_kind=str(q_params.get("extrema_kind", "max")),
            knobs=spec.knobs,
        )
        return {
            "answer": re_q.gold_answer,
            "bar_count": len(lengths),
            "measured_values": [round(v, 2) for v in measured_vals],
            "svg_text_count": len(svg_texts),
        }

    def verify_cv_ocr(self, spec: BaseSceneSpec, png_bytes: bytes) -> dict[str, Any]:
        data = BarPayload.model_validate(spec.payload)
        img = decode_png(png_bytes)
        h_img, w_img = img.shape[:2]

        # Locate largest black axes frame rectangle via edge/dark-pixel bounding box
        gray = img.mean(axis=2)
        dark = (gray < 60).astype(np.uint8) * 255
        # Restrict inside figure margins to avoid outer border noise
        # Detect contours of bars by matching each bar's color inside plot area
        # First find plot area bounds from dark spine lines
        ys_dark, xs_dark = np.where(dark > 0)
        # Fallback frame heuristic if spines are faint
        roi = (int(w_img * 0.08), int(h_img * 0.08), int(w_img * 0.96), int(h_img * 0.90))
        if len(xs_dark) > 50:
            # Find horizontal & vertical spine runs
            row_counts = dark.sum(axis=1) / 255
            col_counts = dark.sum(axis=0) / 255
            h_lines = np.where(row_counts > w_img * 0.45)[0]
            v_lines = np.where(col_counts > h_img * 0.35)[0]
            if len(h_lines) >= 2 and len(v_lines) >= 2:
                roi = (int(v_lines[0]), int(h_lines[0]), int(v_lines[-1]), int(h_lines[-1]))

        frame_w = max(1, roi[2] - roi[0])
        frame_h = max(1, roi[3] - roi[1])

        # Collect bar contours touching the axis baseline inside the plot area (ignores legend swatches)
        detected: list[dict[str, Any]] = []
        seen_boxes: list[tuple[int, int, int, int]] = []
        for hex_col in dict.fromkeys(data.colors):
            contours = measure_color_contours(img, hex_col, min_area=120, roi=roi)
            for c in contours:
                if data.orientation == "vertical":
                    # Vertical bar base sits on bottom axis spine roi[3]
                    if abs((c["y"] + c["h"]) - roi[3]) > 10:
                        continue
                else:
                    # Horizontal bar base sits on left axis spine roi[0]
                    if abs(c["x"] - roi[0]) > 10:
                        continue
                box = (c["x"], c["y"], c["w"], c["h"])
                if not any(abs(box[0] - sb[0]) < 5 and abs(box[1] - sb[1]) < 5 for sb in seen_boxes):
                    seen_boxes.append(box)
                    detected.append(c)

        if data.orientation == "vertical":
            detected.sort(key=lambda item: item["cx"])
            px_lengths = [float(item["h"]) for item in detected]
            frame_span = float(frame_h)
        else:
            detected.sort(key=lambda item: item["cy"])
            px_lengths = [float(item["w"]) for item in detected]
            frame_span = float(frame_w)

        ocr_ok, ocr_tokens = ocr_extract_tokens(img)

        if len(px_lengths) != len(data.categories):
            return {
                "answer": None,
                "detected_bars": len(px_lengths),
                "expected_bars": len(data.categories),
                "ocr_available": ocr_ok,
                "ocr_labels": ocr_tokens,
                "error": f"OpenCV detected {len(px_lengths)} bars, expected {len(data.categories)}.",
            }

        measured_vals = self._reconstruct_bar_values_from_lengths(
            px_lengths, frame_span, data.y_min, data.y_max, spec.knobs.axis_mode
        )
        q_params = spec.payload.get("_q_params", {})
        re_q = _solve_from_series(
            categories=data.categories,
            values=measured_vals,
            template_id=spec.question.template_id,
            target_idx=int(q_params.get("target_idx", 0)) % len(data.categories),
            pair_indices=tuple(q_params.get("pair_indices", [0, 1])),  # type: ignore[arg-type]
            extrema_kind=str(q_params.get("extrema_kind", "max")),
            knobs=spec.knobs,
        )
        return {
            "answer": re_q.gold_answer,
            "detected_bars": len(px_lengths),
            "measured_values": [round(v, 2) for v in measured_vals],
            "ocr_available": ocr_ok,
            "ocr_labels": ocr_tokens,
        }

    def mutate_counterfactual(
        self, spec: BaseSceneSpec
    ) -> tuple[BaseSceneSpec, str, str] | None:
        payload = dict(spec.payload)
        base_vals = list(payload["values"])
        categories = list(payload["categories"])
        q_params = dict(payload.get("_q_params", {}))
        gap = max(3.0, float(spec.knobs.min_value_gap))
        depth = spec.knobs.question_depth

        def try_candidate(cand_vals: list[float], desc: str, prop: str) -> tuple[BaseSceneSpec, str, str] | None:
            cand_payload = dict(payload)
            cand_payload["values"] = cand_vals
            cand_spec = self.rebuild_question(spec.model_copy(update={"payload": cand_payload}))
            if cand_spec.question.gold_answer == spec.question.gold_answer:
                return None
            if self.check_ambiguity(cand_spec):
                return None
            return cand_spec, desc, prop

        if depth == "comparison":
            extrema = str(q_params.get("extrema_kind", "max"))
            order = sorted(range(len(base_vals)), key=lambda i: base_vals[i])
            i1, i2 = (order[-1], order[-2]) if extrema == "max" else (order[0], order[1])
            cand = list(base_vals)
            cand[i1], cand[i2] = cand[i2], cand[i1]
            return try_candidate(cand, f"Swap values of '{categories[i1]}' and '{categories[i2]}'", f"values[{i1},{i2}]")

        if depth in ("lookup", "arithmetic"):
            idx = int(q_params.get("target_idx", 0)) % len(base_vals)
            if depth == "arithmetic":
                idx = int(q_params.get("pair_indices", [0, 1])[0]) % len(base_vals)
            other_vals = [v for j, v in enumerate(base_vals) if j != idx]
            for mult in (1.5, 2.0, 2.5, -1.5, -2.0, -2.5):
                cand_v = round(base_vals[idx] + mult * gap, 1)
                if payload["y_min"] + 3.0 <= cand_v <= payload["y_max"] - 2.0:
                    if all(abs(cand_v - ov) >= gap for ov in other_vals):
                        cand = list(base_vals)
                        cand[idx] = cand_v
                        res = try_candidate(cand, f"Change '{categories[idx]}' bar value to {cand_v}", f"values[{idx}]")
                        if res is not None:
                            return res
            # Fallback: swap two bars so gaps are preserved exactly
            other_idx = (idx + 1) % len(base_vals)
            cand = list(base_vals)
            cand[idx], cand[other_idx] = cand[other_idx], cand[idx]
            return try_candidate(cand, f"Swap '{categories[idx]}' and '{categories[other_idx]}'", f"values[{idx},{other_idx}]")

        # multi_hop: swap reference bar with an adjacent-ranked bar to change count > ref
        ref_idx = int(q_params.get("target_idx", 0)) % len(base_vals)
        for other_idx in range(len(base_vals)):
            if other_idx == ref_idx:
                continue
            cand = list(base_vals)
            cand[ref_idx], cand[other_idx] = cand[other_idx], cand[ref_idx]
            res = try_candidate(cand, f"Swap '{categories[ref_idx]}' and '{categories[other_idx]}'", f"values[{ref_idx},{other_idx}]")
            if res is not None:
                return res
        return None


register_family(BarFamily())

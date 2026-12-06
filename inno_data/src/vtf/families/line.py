"""Multi-series line chart task family."""

from __future__ import annotations

import math
from typing import Any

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
from vtf.verify.ambiguity import check_distinct_labels, check_min_numeric_gap
from vtf.verify.cv_ocr import color_mask, decode_png, ocr_extract_tokens
from vtf.verify.svg_inspector import element_bbox, element_points, find_elements_by_id_prefix

LINE_TITLES = [
    "Weekly P95 Latency Trend by Service (ms)",
    "Monthly Grid Energy Output by Region (MWh)",
    "Quarterly Revenue Growth by Segment ($M)",
    "Sprint Deployment Velocity Across Clusters",
    "Model Evaluation Score Trajectory (%)",
]

SERIES_POOLS = [
    ["Gateway", "AuthSvc", "Ingest", "Worker", "Replica"],
    ["NAMER", "EMEA", "APAC", "LATAM", "ANZ"],
    ["Primary", "Canary", "Shadow", "Fallback", "Edge"],
]
SERIES_NAMES = SERIES_POOLS[0]


class LinePayload(BaseModel):
    """Structured scene spec for multi-series line charts."""

    x_labels: list[str]
    series_names: list[str]
    series_values: list[list[float]]
    colors: list[str]
    y_min: float
    y_max: float
    unit: str = "score"
    distractor_notes: list[str] = []


def _fmt(v: float) -> str:
    return str(int(round(v))) if abs(v - round(v)) < 1e-6 else f"{v:.1f}"


def _solve_line(
    x_labels: list[str],
    series_names: list[str],
    series_values: list[list[float]],
    template_id: str,
    s_idx: int,
    x_idx: int,
    x_pair: tuple[int, int],
    knobs: DifficultyKnobs,
) -> QuestionSpec:
    s_name = series_names[s_idx]
    vals = series_values[s_idx]
    if template_id == "line_lookup":
        x_lbl = x_labels[x_idx]
        v = vals[x_idx]
        return QuestionSpec(
            question_id=f"{template_id}_{s_name}_{x_lbl}",
            template_id=template_id,
            depth="lookup",
            prompt=f"What is the value of series '{s_name}' at '{x_lbl}'? Answer with a number.",
            answer_type="number",
            gold_answer=_fmt(v),
            numeric_value=float(v),
            tolerance=max(2.0, knobs.min_value_gap * 0.35),
        )
    if template_id == "line_comparison":
        if len(series_names) >= 2:
            x_lbl = x_labels[x_idx]
            at_x = [series_values[i][x_idx] for i in range(len(series_names))]
            best = int(np.argmax(at_x))
            return QuestionSpec(
                question_id=f"{template_id}_series_{x_lbl}",
                template_id=template_id,
                depth="comparison",
                prompt=f"At '{x_lbl}', which series has the highest value? Answer with the series name.",
                answer_type="string",
                gold_answer=series_names[best],
                choices=list(series_names),
            )
        best_x = int(np.argmax(vals))
        return QuestionSpec(
            question_id=f"{template_id}_point_{s_name}",
            template_id=template_id,
            depth="comparison",
            prompt=f"At which x-label does '{s_name}' reach its highest value?",
            answer_type="string",
            gold_answer=x_labels[best_x],
            choices=list(x_labels),
        )
    if template_id == "line_arithmetic":
        xa, xb = x_pair
        diff = vals[xb] - vals[xa]
        return QuestionSpec(
            question_id=f"{template_id}_{s_name}_{xa}_{xb}",
            template_id=template_id,
            depth="arithmetic",
            prompt=(
                f"What is the change in '{s_name}' from '{x_labels[xa]}' to '{x_labels[xb]}' "
                f"(value at '{x_labels[xb]}' minus value at '{x_labels[xa]}')? Answer with a number."
            ),
            answer_type="number",
            gold_answer=_fmt(diff),
            numeric_value=float(diff),
            tolerance=max(2.5, knobs.min_value_gap * 0.4),
        )
    # multi_hop
    if len(series_names) >= 2:
        other_idx = (s_idx + 1) % len(series_names)
        other_vals = series_values[other_idx]
        count = sum(1 for a, b in zip(vals, other_vals) if a > b + 1e-6)
        return QuestionSpec(
            question_id=f"line_multi_hop_{s_name}_{series_names[other_idx]}",
            template_id="line_multi_hop",
            depth="multi_hop",
            prompt=(
                f"At how many x-points is '{s_name}' strictly higher than '{series_names[other_idx]}'? "
                "Answer with an integer."
            ),
            answer_type="number",
            gold_answer=str(count),
            numeric_value=float(count),
            tolerance=0.0,
        )
    mean_v = float(np.mean(vals))
    count = sum(1 for v in vals if v > mean_v + 1e-6)
    return QuestionSpec(
        question_id=f"line_multi_hop_mean_{s_name}",
        template_id="line_multi_hop",
        depth="multi_hop",
        prompt=f"How many x-points of '{s_name}' are strictly above its average? Answer with an integer.",
        answer_type="number",
        gold_answer=str(count),
        numeric_value=float(count),
        tolerance=0.0,
    )


class LineFamily(TaskFamily):
    """Multi-series line chart generator and dual-path verifier."""

    name = "line"

    def make_title(self, seed: int, knobs: DifficultyKnobs) -> str:
        py_rng, _ = make_rng(seed + 31)
        return py_rng.choice(LINE_TITLES)

    def sample_payload(self, seed: int, knobs: DifficultyKnobs) -> dict[str, Any]:
        py_rng, _ = make_rng(seed)
        n_pts = max(4, min(knobs.n_elements, 10))
        x_labels = [f"T{i + 1}" for i in range(n_pts)]
        n_series = min(3, 1 + (1 if knobs.n_distractors > 0 or knobs.question_depth in ("comparison", "multi_hop") else 0) + (1 if knobs.n_distractors >= 2 else 0))
        s_pool = SERIES_POOLS[seed % len(SERIES_POOLS)]
        s_names = list(s_pool[:n_series])

        gap = max(4.0, float(knobs.min_value_gap))
        series_values: list[list[float]] = []
        for s_i in range(n_series):
            pts: list[float] = []
            for x_i in range(n_pts):
                # Enforce clean vertical separation between series at each x-point
                base = 20.0 + ((x_i * 11 + s_i * 17 + py_rng.randint(0, 20)) % 55)
                pts.append(float(round(base)))
            series_values.append(pts)

        # Ensure series differ by at least `gap` at every x-point when multi-series
        if n_series >= 2:
            for x_i in range(n_pts):
                col_vals = sorted((series_values[s_i][x_i], s_i) for s_i in range(n_series))
                for rank in range(1, n_series):
                    prev_v, _ = col_vals[rank - 1]
                    cur_v, s_i = col_vals[rank]
                    if cur_v - prev_v < gap:
                        new_v = prev_v + gap
                        series_values[s_i][x_i] = float(round(new_v))
                        col_vals[rank] = (new_v, s_i)

        flat = [v for row in series_values for v in row]
        vmin, vmax = min(flat), max(flat)
        if knobs.axis_mode == "truncated":
            y_min = max(0.0, math.floor((vmin - 6.0) / 5.0) * 5.0)
            y_max = math.ceil((vmax + 8.0) / 5.0) * 5.0
        elif knobs.axis_mode == "log":
            y_min = max(1.0, math.floor(vmin * 0.5))
            y_max = math.ceil(vmax * 1.4)
        else:
            y_min = 0.0
            y_max = math.ceil((vmax + 15.0) / 10.0) * 10.0

        colors = get_palette(knobs.palette, n_series)
        # Ensure distinct colors for OpenCV series separation
        if len(set(colors)) < n_series:
            colors = ["#1f77b4", "#d62728", "#2ca02c"][:n_series]

        distractor_notes = [
            f"Ref {i + 1}: cap={py_rng.randint(40, 90)}"
            for i in range(max(0, knobs.n_distractors - 1))
        ]
        s_idx = py_rng.randrange(n_series)
        x_idx = py_rng.randrange(n_pts)
        x_pair = sorted(py_rng.sample(range(n_pts), 2))

        payload = LinePayload(
            x_labels=x_labels,
            series_names=s_names,
            series_values=series_values,
            colors=colors,
            y_min=float(y_min),
            y_max=float(y_max),
            distractor_notes=distractor_notes,
        ).model_dump()
        payload["_q_params"] = {"s_idx": s_idx, "x_idx": x_idx, "x_pair": x_pair}
        return payload

    def _template_for_depth(self, depth: str) -> str:
        return {
            "lookup": "line_lookup",
            "comparison": "line_comparison",
            "arithmetic": "line_arithmetic",
            "multi_hop": "line_multi_hop",
        }[depth]

    def solve(self, payload: dict[str, Any], knobs: DifficultyKnobs, seed: int) -> QuestionSpec:
        data = LinePayload.model_validate(payload)
        q_params = payload.get("_q_params", {})
        return _solve_line(
            x_labels=data.x_labels,
            series_names=data.series_names,
            series_values=data.series_values,
            template_id=self._template_for_depth(knobs.question_depth),
            s_idx=int(q_params.get("s_idx", 0)) % len(data.series_names),
            x_idx=int(q_params.get("x_idx", 0)) % len(data.x_labels),
            x_pair=tuple(q_params.get("x_pair", [0, min(1, len(data.x_labels) - 1)])),  # type: ignore[arg-type]
            knobs=knobs,
        )

    def render(self, spec: BaseSceneSpec) -> RenderedArtifacts:
        data = LinePayload.model_validate(spec.payload)
        _, np_rng = make_rng(spec.seed + 71)

        with deterministic_style(spec.knobs.font_family):
            fig, ax = plt.subplots(figsize=(7.2, 4.6))
            ax.patch.set_gid("vtf_plot_frame")
            xs = np.arange(len(data.x_labels))

            for idx, (s_name, vals, col) in enumerate(
                zip(data.series_names, data.series_values, data.colors)
            ):
                ln = ax.plot(
                    xs,
                    vals,
                    color=col,
                    marker="o",
                    markersize=7,
                    linewidth=2.4,
                    label=s_name,
                    zorder=3 + idx,
                )[0]
                ln.set_gid(f"vtf_series_{idx}")

            ax.set_xticks(xs)
            ax.set_xticklabels(data.x_labels, rotation=spec.knobs.rotation_deg)
            ax.set_xlim(-0.4, len(data.x_labels) - 0.6)
            if spec.knobs.axis_mode == "log":
                ax.set_yscale("log")
            ax.set_ylim(data.y_min, data.y_max)
            ax.set_ylabel(data.unit)
            add_clutter(ax, spec.knobs.clutter_level, np_rng, allow_grid=True)

            if spec.knobs.legend_pos != "none":
                if spec.knobs.legend_pos == "top":
                    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=8)
                elif spec.knobs.legend_pos == "right":
                    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
                elif spec.knobs.legend_pos == "bottom":
                    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8)
                else:
                    ax.legend(loc="upper right", fontsize=8)

            for idx, note in enumerate(data.distractor_notes):
                fig.text(0.02, 0.02 + 0.04 * idx, note, fontsize=7.5, color="#666666")

            ax.set_title(spec.title, fontsize=12, fontweight="bold", pad=22 if spec.knobs.legend_pos == "top" else 10)
            fig.tight_layout()
            return render_figure(fig)

    def check_ambiguity(self, spec: BaseSceneSpec) -> list[str]:
        data = LinePayload.model_validate(spec.payload)
        issues = check_distinct_labels(data.x_labels)
        issues.extend(check_distinct_labels(data.series_names))
        if len(data.series_values) >= 2:
            for x_i in range(len(data.x_labels)):
                col = [data.series_values[s_i][x_i] for s_i in range(len(data.series_names))]
                issues.extend(check_min_numeric_gap(col, min(spec.knobs.min_value_gap, 4.0), f"x={data.x_labels[x_i]}"))
                if issues:
                    break
        for row in data.series_values:
            if any(v < data.y_min or v > data.y_max for v in row):
                issues.append("Line point falls outside axis limits.")
                break
        return issues

    def _y_svg_to_val(self, y: float, top: float, bottom: float, y_min: float, y_max: float, axis_mode: str) -> float:
        span = max(1e-6, bottom - top)
        frac = (bottom - y) / span
        if axis_mode == "log" and y_min > 0 and y_max > y_min:
            return math.exp(math.log(y_min) + frac * (math.log(y_max) - math.log(y_min)))
        return y_min + frac * (y_max - y_min)

    def verify_svg(self, spec: BaseSceneSpec, svg_text: str) -> dict[str, Any]:
        data = LinePayload.model_validate(spec.payload)
        frames = find_elements_by_id_prefix(svg_text, "vtf_plot_frame")
        series_map = find_elements_by_id_prefix(svg_text, "vtf_series_")
        if "vtf_plot_frame" not in frames or len(series_map) < len(data.series_names):
            return {"answer": None, "error": "Missing frame or line series in SVG."}
        fbox = element_bbox(frames["vtf_plot_frame"])
        if fbox is None:
            return {"answer": None, "error": "Empty SVG plot frame."}

        n_pts = len(data.x_labels)
        measured: list[list[float]] = []
        for s_idx in range(len(data.series_names)):
            nodes = series_map.get(f"vtf_series_{s_idx}", [])
            pts = element_points(nodes)
            # Filter/take polyline vertices (Line2D emits 1 Move + N-1 Line vertices; marker path follows in same group)
            if len(pts) < n_pts:
                return {"answer": None, "error": f"Insufficient SVG vertices for series {s_idx}."}
            line_pts = sorted(pts[:n_pts], key=lambda p: p[0])
            vals = [
                self._y_svg_to_val(p[1], fbox.ymin, fbox.ymax, data.y_min, data.y_max, spec.knobs.axis_mode)
                for p in line_pts
            ]
            measured.append(vals)

        q_params = spec.payload.get("_q_params", {})
        re_q = _solve_line(
            x_labels=data.x_labels,
            series_names=data.series_names,
            series_values=measured,
            template_id=spec.question.template_id,
            s_idx=int(q_params.get("s_idx", 0)) % len(data.series_names),
            x_idx=int(q_params.get("x_idx", 0)) % len(data.x_labels),
            x_pair=tuple(q_params.get("x_pair", [0, 1])),  # type: ignore[arg-type]
            knobs=spec.knobs,
        )
        return {"answer": re_q.gold_answer, "measured": [[round(v, 1) for v in row] for row in measured]}

    def verify_cv_ocr(self, spec: BaseSceneSpec, png_bytes: bytes) -> dict[str, Any]:
        data = LinePayload.model_validate(spec.payload)
        img = decode_png(png_bytes)
        h_img, w_img = img.shape[:2]
        ocr_ok, ocr_tokens = ocr_extract_tokens(img)

        gray = img.mean(axis=2)
        dark = (gray < 60).astype(np.uint8)
        row_counts = dark.sum(axis=1)
        col_counts = dark.sum(axis=0)
        h_lines = np.where(row_counts > w_img * 0.45)[0]
        v_lines = np.where(col_counts > h_img * 0.35)[0]
        if len(h_lines) >= 2 and len(v_lines) >= 2:
            x0, y0, x1, y1 = int(v_lines[0]), int(h_lines[0]), int(v_lines[-1]), int(h_lines[-1])
        else:
            x0, y0, x1, y1 = int(w_img * 0.1), int(h_img * 0.1), int(w_img * 0.92), int(h_img * 0.85)

        n_pts = len(data.x_labels)
        plot_w = max(1, x1 - x0)
        # x_lim is (-0.4, n_pts - 0.6) -> span = n_pts - 0.2
        x_span_units = n_pts - 0.2
        measured: list[list[float]] = []

        for col_hex in data.colors:
            mask = color_mask(img, col_hex, tolerance=22)
            row_vals: list[float] = []
            for xi in range(n_pts):
                frac_x = (xi + 0.4) / x_span_units
                cx = int(round(x0 + frac_x * plot_w))
                strip = mask[y0:y1, max(0, cx - 4) : min(w_img, cx + 5)]
                ys, _ = np.where(strip > 0)
                if len(ys) == 0:
                    return {
                        "answer": None,
                        "ocr_available": ocr_ok,
                        "ocr_labels": ocr_tokens,
                        "error": f"No pixels detected for line at x_idx={xi}.",
                    }
                cy = float(np.median(ys)) + y0
                row_vals.append(
                    self._y_svg_to_val(cy, float(y0), float(y1), data.y_min, data.y_max, spec.knobs.axis_mode)
                )
            measured.append(row_vals)

        q_params = spec.payload.get("_q_params", {})
        re_q = _solve_line(
            x_labels=data.x_labels,
            series_names=data.series_names,
            series_values=measured,
            template_id=spec.question.template_id,
            s_idx=int(q_params.get("s_idx", 0)) % len(data.series_names),
            x_idx=int(q_params.get("x_idx", 0)) % len(data.x_labels),
            x_pair=tuple(q_params.get("x_pair", [0, 1])),  # type: ignore[arg-type]
            knobs=spec.knobs,
        )
        return {
            "answer": re_q.gold_answer,
            "measured": [[round(v, 1) for v in row] for row in measured],
            "ocr_available": ocr_ok,
            "ocr_labels": ocr_tokens,
        }

    def mutate_counterfactual(
        self, spec: BaseSceneSpec
    ) -> tuple[BaseSceneSpec, str, str] | None:
        payload = dict(spec.payload)
        s_vals = [list(row) for row in payload["series_values"]]
        s_names = list(payload["series_names"])
        x_labels = list(payload["x_labels"])
        q_params = dict(payload.get("_q_params", {}))
        s_idx = int(q_params.get("s_idx", 0)) % len(s_names)
        x_idx = int(q_params.get("x_idx", 0)) % len(x_labels)
        depth = spec.knobs.question_depth

        def try_cand(cand_vals: list[list[float]], desc: str, prop: str) -> tuple[BaseSceneSpec, str, str] | None:
            cand_payload = dict(payload)
            cand_payload["series_values"] = cand_vals
            cand_spec = self.rebuild_question(spec.model_copy(update={"payload": cand_payload}))
            if cand_spec.question.gold_answer == spec.question.gold_answer:
                return None
            if self.check_ambiguity(cand_spec):
                return None
            return cand_spec, desc, prop

        if depth in ("lookup", "arithmetic"):
            target_x = x_idx if depth == "lookup" else q_params.get("x_pair", [0, 1])[1]
            cur = s_vals[s_idx][target_x]
            for delta in (12.0, -12.0, 18.0, -18.0):
                new_v = cur + delta
                if payload["y_min"] + 2.0 <= new_v <= payload["y_max"] - 2.0:
                    cand = [list(r) for r in s_vals]
                    cand[s_idx][target_x] = new_v
                    res = try_cand(
                        cand,
                        f"Shift '{s_names[s_idx]}' at '{x_labels[target_x]}' to {new_v}",
                        f"series_values[{s_idx}][{target_x}]",
                    )
                    if res is not None:
                        return res
            # Fallback: swap two points along the series
            other_x = (target_x + 1) % len(x_labels)
            cand = [list(r) for r in s_vals]
            cand[s_idx][target_x], cand[s_idx][other_x] = cand[s_idx][other_x], cand[s_idx][target_x]
            return try_cand(
                cand,
                f"Swap '{s_names[s_idx]}' values at '{x_labels[target_x]}' and '{x_labels[other_x]}'",
                f"series_values[{s_idx}]",
            )
        if depth == "comparison":
            if len(s_names) >= 2:
                at_x = [s_vals[i][x_idx] for i in range(len(s_names))]
                best = int(np.argmax(at_x))
                other = (best + 1) % len(s_names)
                cand = [list(r) for r in s_vals]
                cand[best][x_idx], cand[other][x_idx] = cand[other][x_idx], cand[best][x_idx]
                return try_cand(
                    cand,
                    f"Swap '{s_names[best]}' and '{s_names[other]}' values at '{x_labels[x_idx]}'",
                    f"series_values[:,{x_idx}]",
                )
            best_x = int(np.argmax(s_vals[0]))
            other_x = (best_x + 1) % len(x_labels)
            cand = [list(r) for r in s_vals]
            cand[0][best_x], cand[0][other_x] = cand[0][other_x], cand[0][best_x]
            return try_cand(cand, f"Swap peak from '{x_labels[best_x]}' to '{x_labels[other_x]}'", "series_values[0]")

        if len(s_names) >= 2:
            other = (s_idx + 1) % len(s_names)
            for xi in range(len(x_labels)):
                cand = [list(r) for r in s_vals]
                cand[s_idx][xi], cand[other][xi] = cand[other][xi], cand[s_idx][xi]
                res = try_cand(
                    cand,
                    f"Swap '{s_names[s_idx]}' and '{s_names[other]}' at '{x_labels[xi]}'",
                    f"series_values[:,{xi}]",
                )
                if res is not None:
                    return res
            return None
        cand = [list(r) for r in s_vals]
        cand[0][0] = payload["y_max"] - 4.0 if s_vals[0][0] < np.mean(s_vals[0]) else payload["y_min"] + 4.0
        return try_cand(cand, f"Flip '{x_labels[0]}' relative to mean", "series_values[0][0]")


register_family(LineFamily())

"""2D geometry shapes, vertex counting, and area comparison task family."""

from __future__ import annotations

import math
from typing import Any, Literal

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, RegularPolygon
from pydantic import BaseModel

from vtf.core.renderer import RenderedArtifacts, deterministic_style, render_figure
from vtf.core.rng import make_rng
from vtf.core.schema import BaseSceneSpec, DifficultyKnobs, QuestionSpec
from vtf.families.base import TaskFamily, register_family
from vtf.verify.ambiguity import check_distinct_labels, check_min_numeric_gap, check_unique_extrema
from vtf.verify.cv_ocr import color_mask, decode_png, ocr_extract_tokens
from vtf.verify.svg_inspector import element_points, find_elements_by_id_prefix, polygon_area_svg

SHAPE_LABELS = ["A", "B", "C", "D", "E", "F", "G", "H"]
SHAPE_KINDS: list[Literal["triangle", "square", "pentagon", "hexagon", "circle"]] = [
    "triangle",
    "square",
    "pentagon",
    "hexagon",
    "circle",
]
SIDES_MAP = {"triangle": 3, "square": 4, "pentagon": 5, "hexagon": 6, "circle": 0}
DISTINCT_COLORS = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#17becf",
]


class ShapeItem(BaseModel):
    label: str
    kind: Literal["triangle", "square", "pentagon", "hexagon", "circle"]
    cx: float
    cy: float
    radius: float
    rotation_rad: float
    color: str


class GeometryPayload(BaseModel):
    shapes: list[ShapeItem]
    distractor_lines: int = 0


def _shape_area(kind: str, radius: float) -> float:
    sides = SIDES_MAP[kind]
    if sides == 0:
        return math.pi * (radius**2)
    return 0.5 * sides * (radius**2) * math.sin(2.0 * math.pi / sides)


def _solve_geometry(
    labels: list[str],
    sides_list: list[int],
    areas: list[float],
    template_id: str,
    idx_a: int,
    idx_b: int,
) -> QuestionSpec:
    if template_id == "geometry_lookup":
        lbl = labels[idx_a]
        s = sides_list[idx_a]
        return QuestionSpec(
            question_id=f"{template_id}_{lbl}",
            template_id=template_id,
            depth="lookup",
            prompt=f"How many sides does shape '{lbl}' have? Answer with an integer (0 for circle).",
            answer_type="number",
            gold_answer=str(s),
            numeric_value=float(s),
            tolerance=0.0,
        )
    if template_id == "geometry_comparison":
        best = int(np.argmax(areas))
        return QuestionSpec(
            question_id=f"{template_id}_max_area",
            template_id=template_id,
            depth="comparison",
            prompt="Which labeled shape has the largest area? Answer with the shape letter.",
            answer_type="string",
            gold_answer=labels[best],
            choices=list(labels),
        )
    if template_id == "geometry_arithmetic":
        total_sides = sides_list[idx_a] + sides_list[idx_b]
        return QuestionSpec(
            question_id=f"{template_id}_{labels[idx_a]}_{labels[idx_b]}",
            template_id=template_id,
            depth="arithmetic",
            prompt=(
                f"What is the total number of sides of shapes '{labels[idx_a]}' and '{labels[idx_b]}' "
                "(0 for circle)? Answer with an integer."
            ),
            answer_type="number",
            gold_answer=str(total_sides),
            numeric_value=float(total_sides),
            tolerance=0.0,
        )
    ref_s = sides_list[idx_a]
    count = sum(1 for s in sides_list if s > ref_s)
    return QuestionSpec(
        question_id=f"geometry_multi_hop_{labels[idx_a]}",
        template_id="geometry_multi_hop",
        depth="multi_hop",
        prompt=(
            f"How many shapes in the figure have strictly more sides than shape '{labels[idx_a]}'? "
            "Answer with an integer."
        ),
        answer_type="number",
        gold_answer=str(count),
        numeric_value=float(count),
        tolerance=0.0,
    )


class GeometryFamily(TaskFamily):
    """2D geometric figures with SVG vertex/area and OpenCV contour verification."""

    name = "geometry"

    def make_title(self, seed: int, knobs: DifficultyKnobs) -> str:
        return "2D Geometric Figures & Spatial Analysis"

    def sample_payload(self, seed: int, knobs: DifficultyKnobs) -> dict[str, Any]:
        py_rng, _ = make_rng(seed)
        n = max(3, min(knobs.n_elements, 6))
        # Place shapes on non-overlapping 3x2 grid slots inside [0, 100] x [0, 70]
        slots = [(20.0, 50.0), (50.0, 50.0), (80.0, 50.0), (20.0, 20.0), (50.0, 20.0), (80.0, 20.0)]
        py_rng.shuffle(slots)

        radii = [7.0 + i * max(1.3, min(2.2, knobs.min_value_gap / 5.0)) for i in range(n)]
        radii = [min(12.5, r) for r in radii]
        py_rng.shuffle(radii)

        shapes: list[ShapeItem] = []
        for i in range(n):
            kind = SHAPE_KINDS[(seed + i) % len(SHAPE_KINDS)]
            cx, cy = slots[i]
            shapes.append(
                ShapeItem(
                    label=SHAPE_LABELS[i],
                    kind=kind,
                    cx=cx,
                    cy=cy,
                    radius=round(radii[i], 2),
                    rotation_rad=math.radians(knobs.rotation_deg + i * 15.0),
                    color=DISTINCT_COLORS[i % len(DISTINCT_COLORS)],
                )
            )

        idx_a, idx_b = py_rng.sample(range(n), 2)
        payload = GeometryPayload(
            shapes=shapes,
            distractor_lines=knobs.n_distractors,
        ).model_dump()
        payload["_q_params"] = {"idx_a": idx_a, "idx_b": idx_b}
        return payload

    def _template_for_depth(self, depth: str) -> str:
        return {
            "lookup": "geometry_lookup",
            "comparison": "geometry_comparison",
            "arithmetic": "geometry_arithmetic",
            "multi_hop": "geometry_multi_hop",
        }[depth]

    def solve(self, payload: dict[str, Any], knobs: DifficultyKnobs, seed: int) -> QuestionSpec:
        data = GeometryPayload.model_validate(payload)
        qp = payload.get("_q_params", {})
        labels = [s.label for s in data.shapes]
        sides = [SIDES_MAP[s.kind] for s in data.shapes]
        areas = [_shape_area(s.kind, s.radius) for s in data.shapes]
        n = len(data.shapes)
        return _solve_geometry(
            labels=labels,
            sides_list=sides,
            areas=areas,
            template_id=self._template_for_depth(knobs.question_depth),
            idx_a=int(qp.get("idx_a", 0)) % n,
            idx_b=int(qp.get("idx_b", 1)) % n,
        )

    def render(self, spec: BaseSceneSpec) -> RenderedArtifacts:
        data = GeometryPayload.model_validate(spec.payload)
        _, np_rng = make_rng(spec.seed + 53)

        with deterministic_style(spec.knobs.font_family):
            fig, ax = plt.subplots(figsize=(7.2, 5.0))
            ax.set_xlim(0, 100)
            ax.set_ylim(0, 70)
            ax.set_aspect("equal")
            if spec.knobs.clutter_level < 0.35:
                ax.axis("off")
            else:
                ax.grid(True, linestyle=":", alpha=0.4)

            for _ in range(data.distractor_lines):
                x0, x1 = np_rng.uniform(5, 95, size=2)
                y0, y1 = np_rng.uniform(5, 65, size=2)
                ax.plot([x0, x1], [y0, y1], color="#bbbbbb", linestyle="--", linewidth=1.0, zorder=1)

            for i, sh in enumerate(data.shapes):
                if sh.kind == "circle":
                    patch = Circle(
                        (sh.cx, sh.cy),
                        sh.radius,
                        facecolor=sh.color,
                        edgecolor="#111111",
                        linewidth=1.5,
                        zorder=3,
                    )
                else:
                    patch = RegularPolygon(
                        (sh.cx, sh.cy),
                        numVertices=SIDES_MAP[sh.kind],
                        radius=sh.radius,
                        orientation=sh.rotation_rad,
                        facecolor=sh.color,
                        edgecolor="#111111",
                        linewidth=1.5,
                        zorder=3,
                    )
                patch.set_gid(f"vtf_shape_{i}")
                ax.add_patch(patch)
                ax.text(
                    sh.cx,
                    sh.cy,
                    sh.label,
                    ha="center",
                    va="center",
                    fontsize=11,
                    fontweight="bold",
                    color="#ffffff",
                    bbox={"boxstyle": "circle,pad=0.18", "facecolor": "#111111", "alpha": 0.75, "edgecolor": "none"},
                    zorder=5,
                )

            ax.set_title(spec.title, fontsize=12, fontweight="bold", pad=8)
            fig.tight_layout()
            return render_figure(fig)

    def check_ambiguity(self, spec: BaseSceneSpec) -> list[str]:
        data = GeometryPayload.model_validate(spec.payload)
        issues = check_distinct_labels([s.label for s in data.shapes])
        areas = [_shape_area(s.kind, s.radius) for s in data.shapes]
        issues.extend(check_unique_extrema(areas, 15.0, "shape areas"))
        for i in range(len(data.shapes)):
            for j in range(i + 1, len(data.shapes)):
                a, b = data.shapes[i], data.shapes[j]
                dist = math.hypot(a.cx - b.cx, a.cy - b.cy)
                if dist < a.radius + b.radius + 2.0:
                    issues.append(f"Shapes '{a.label}' and '{b.label}' overlap.")
        return issues

    def _classify_svg_polygon(self, pts: list[tuple[float, float]]) -> tuple[int, float]:
        """Return (estimated_sides_0_for_circle, area_svg) from sampled SVG points."""
        area = polygon_area_svg(pts)
        # Deduplicate closing point
        uniq = pts[:-1] if len(pts) > 3 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 0.5 else pts
        if len(uniq) >= 12:
            # Circle sampled from cubic Beziers has >= 24 points; verify circularity
            perim = sum(
                math.hypot(uniq[k][0] - uniq[(k + 1) % len(uniq)][0], uniq[k][1] - uniq[(k + 1) % len(uniq)][1])
                for k in range(len(uniq))
            )
            circ = (4.0 * math.pi * area) / max(1e-6, perim**2)
            if circ > 0.96:
                return 0, area
        return len(uniq), area

    def verify_svg(self, spec: BaseSceneSpec, svg_text: str) -> dict[str, Any]:
        data = GeometryPayload.model_validate(spec.payload)
        shapes_map = find_elements_by_id_prefix(svg_text, "vtf_shape_")
        if len(shapes_map) != len(data.shapes):
            return {"answer": None, "error": "Shape count mismatch in SVG."}
        sides_list: list[int] = []
        areas: list[float] = []
        for i in range(len(data.shapes)):
            pts = element_points(shapes_map.get(f"vtf_shape_{i}", []))
            s_cnt, area = self._classify_svg_polygon(pts)
            sides_list.append(s_cnt)
            areas.append(area)

        qp = spec.payload.get("_q_params", {})
        n = len(data.shapes)
        re_q = _solve_geometry(
            labels=[s.label for s in data.shapes],
            sides_list=sides_list,
            areas=areas,
            template_id=spec.question.template_id,
            idx_a=int(qp.get("idx_a", 0)) % n,
            idx_b=int(qp.get("idx_b", 1)) % n,
        )
        return {"answer": re_q.gold_answer, "svg_sides": sides_list, "svg_areas": [round(a, 1) for a in areas]}

    def verify_cv_ocr(self, spec: BaseSceneSpec, png_bytes: bytes) -> dict[str, Any]:
        data = GeometryPayload.model_validate(spec.payload)
        img = decode_png(png_bytes)
        ocr_ok, ocr_tokens = ocr_extract_tokens(img)

        sides_list: list[int] = []
        areas: list[float] = []
        for sh in data.shapes:
            mask = color_mask(img, sh.color, tolerance=22)
            # Fill interior label circle holes before contour vertex approximation
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return {"answer": None, "ocr_available": ocr_ok, "ocr_labels": ocr_tokens, "error": f"Shape {sh.label} missing."}
            cnt = max(contours, key=cv2.contourArea)
            area = float(cv2.contourArea(cnt))
            perim = float(cv2.arcLength(cnt, True))
            approx = cv2.approxPolyDP(cnt, 0.032 * perim, True)
            verts = len(approx)
            circ = (4.0 * math.pi * area) / max(1e-6, perim**2)
            if verts >= 7 or (verts >= 6 and circ > 0.89):
                sides_list.append(0)
            else:
                sides_list.append(verts)
            areas.append(area)

        qp = spec.payload.get("_q_params", {})
        n = len(data.shapes)
        re_q = _solve_geometry(
            labels=[s.label for s in data.shapes],
            sides_list=sides_list,
            areas=areas,
            template_id=spec.question.template_id,
            idx_a=int(qp.get("idx_a", 0)) % n,
            idx_b=int(qp.get("idx_b", 1)) % n,
        )
        return {
            "answer": re_q.gold_answer,
            "cv_sides": sides_list,
            "cv_areas": [round(a, 1) for a in areas],
            "ocr_available": ocr_ok,
            "ocr_labels": ocr_tokens,
        }

    def mutate_counterfactual(
        self, spec: BaseSceneSpec
    ) -> tuple[BaseSceneSpec, str, str] | None:
        payload = dict(spec.payload)
        shapes = [dict(s) for s in payload["shapes"]]
        qp = dict(payload.get("_q_params", {}))
        idx_a = int(qp.get("idx_a", 0)) % len(shapes)
        depth = spec.knobs.question_depth

        if depth == "comparison":
            areas = [_shape_area(s["kind"], s["radius"]) for s in shapes]
            order = sorted(range(len(shapes)), key=lambda i: areas[i])
            best, runner = order[-1], order[-2]
            shapes[best]["radius"], shapes[runner]["radius"] = shapes[runner]["radius"], shapes[best]["radius"]
            if shapes[best]["kind"] != shapes[runner]["kind"]:
                shapes[best]["kind"], shapes[runner]["kind"] = shapes[runner]["kind"], shapes[best]["kind"]
            desc = f"Swap geometry size between '{shapes[best]['label']}' and '{shapes[runner]['label']}'"
            prop = f"shapes[{best},{runner}]"
        else:
            old_kind = shapes[idx_a]["kind"]
            alts = [k for k in SHAPE_KINDS if k != old_kind]
            new_kind = alts[(SHAPE_KINDS.index(old_kind) + 1) % len(alts)]
            shapes[idx_a]["kind"] = new_kind
            desc = f"Change shape '{shapes[idx_a]['label']}' from {old_kind} to {new_kind}"
            prop = f"shapes[{idx_a}].kind"

        payload["shapes"] = shapes
        mutated = self.rebuild_question(spec.model_copy(update={"payload": payload}))
        if mutated.question.gold_answer == spec.question.gold_answer:
            return None
        return mutated, desc, prop


register_family(GeometryFamily())

"""Object recognition and spatial bounding-box localization task family."""

from __future__ import annotations

import math
from typing import Any, Literal

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle, RegularPolygon
from pydantic import BaseModel

from vtf.core.renderer import RenderedArtifacts, deterministic_style, render_figure
from vtf.core.rng import make_rng
from vtf.core.schema import BaseSceneSpec, DifficultyKnobs, QuestionSpec
from vtf.families.base import TaskFamily, register_family
from vtf.verify.ambiguity import check_distinct_labels, check_unique_extrema
from vtf.verify.cv_ocr import color_mask, decode_png, ocr_extract_tokens
from vtf.verify.svg_inspector import element_bbox, find_elements_by_id_prefix

OBJ_COLORS = [
    ("blue", "#1f77b4"),
    ("orange", "#ff7f0e"),
    ("green", "#2ca02c"),
    ("red", "#d62728"),
    ("purple", "#9467bd"),
    ("cyan", "#17becf"),
]
OBJ_KINDS: list[Literal["circle", "square", "triangle", "pentagon"]] = [
    "circle",
    "square",
    "triangle",
    "pentagon",
]


class DetectedObject(BaseModel):
    label: str  # e.g., "blue circle"
    color_name: str
    color_hex: str
    kind: Literal["circle", "square", "triangle", "pentagon"]
    cx: float  # 0..1000
    cy: float  # 0..1000 (0=bottom, 1000=top in plot coords)
    half_size: float
    bbox_norm: tuple[float, float, float, float]  # (ymin, xmin, ymax, xmax) in 0..1000


class DetectionPayload(BaseModel):
    objects: list[DetectedObject]


def _shape_bbox_norm(kind: str, cx: float, cy: float, r: float) -> tuple[float, float, float, float]:
    """Compute exact rendered (ymin, xmin, ymax, xmax) in [0, 1000] image coords (0=top)."""
    if kind in ("circle", "square"):
        ymin = 1000.0 - (cy + r)
        ymax = 1000.0 - (cy - r)
        xmin = cx - r
        xmax = cx + r
        return (round(ymin, 1), round(xmin, 1), round(ymax, 1), round(xmax, 1))
    nv = 3 if kind == "triangle" else 5
    # matplotlib RegularPolygon default orientation=0 places vertex 0 at (0, +r) i.e. angle pi/2
    xs = [cx + r * math.cos(math.pi / 2.0 + 2.0 * math.pi * k / nv) for k in range(nv)]
    ys = [cy + r * math.sin(math.pi / 2.0 + 2.0 * math.pi * k / nv) for k in range(nv)]
    return (
        round(1000.0 - max(ys), 1),
        round(min(xs), 1),
        round(1000.0 - min(ys), 1),
        round(max(xs), 1),
    )


def _quadrant(cx: float, cy: float) -> str:
    lr = "left" if cx < 500.0 else "right"
    tb = "top" if cy >= 500.0 else "bottom"
    return f"{tb}-{lr}"


def _solve_detection(
    objects: list[DetectedObject],
    template_id: str,
    target_idx: int,
    half_choice: str,
) -> QuestionSpec:
    obj = objects[target_idx]
    if template_id == "detection_lookup":
        q = _quadrant(obj.cx, obj.cy)
        return QuestionSpec(
            question_id=f"{template_id}_{obj.label}",
            template_id=template_id,
            depth="lookup",
            prompt=(
                f"In which quadrant is the '{obj.label}' located? "
                "Answer with one of: top-left, top-right, bottom-left, bottom-right."
            ),
            answer_type="choice",
            gold_answer=q,
            choices=["top-left", "top-right", "bottom-left", "bottom-right"],
        )
    if template_id == "detection_comparison":
        areas = [(o.bbox_norm[2] - o.bbox_norm[0]) * (o.bbox_norm[3] - o.bbox_norm[1]) for o in objects]
        best = int(np.argmax(areas))
        return QuestionSpec(
            question_id=f"{template_id}_largest",
            template_id=template_id,
            depth="comparison",
            prompt="Which object has the largest bounding box area? Answer with '<color> <shape>'.",
            answer_type="string",
            gold_answer=objects[best].label,
            choices=[o.label for o in objects],
        )
    if template_id == "detection_arithmetic":
        if half_choice == "left":
            cnt = sum(1 for o in objects if o.cx < 500.0)
        else:
            cnt = sum(1 for o in objects if o.cx >= 500.0)
        return QuestionSpec(
            question_id=f"{template_id}_{half_choice}",
            template_id=template_id,
            depth="arithmetic",
            prompt=f"How many objects are located in the {half_choice} half of the image? Answer with an integer.",
            answer_type="number",
            gold_answer=str(cnt),
            numeric_value=float(cnt),
            tolerance=0.0,
        )
    # multi_hop: count objects strictly to the right of target object
    cnt_right = sum(1 for o in objects if o.cx > obj.cx + 25.0)
    return QuestionSpec(
        question_id=f"detection_multi_hop_{obj.label}",
        template_id="detection_multi_hop",
        depth="multi_hop",
        prompt=f"How many other objects appear strictly to the right of the '{obj.label}'? Answer with an integer.",
        answer_type="number",
        gold_answer=str(cnt_right),
        numeric_value=float(cnt_right),
        tolerance=0.0,
    )


class DetectionFamily(TaskFamily):
    """Object recognition and spatial bounding-box localization family."""

    name = "detection"

    def make_title(self, seed: int, knobs: DifficultyKnobs) -> str:
        return "Object Detection & Spatial Localization"

    def sample_payload(self, seed: int, knobs: DifficultyKnobs) -> dict[str, Any]:
        py_rng, _ = make_rng(seed)
        n = max(4, min(knobs.n_elements, 6))
        # Well-separated quadrant slots so objects never cross 500x500 boundaries or overlap
        slots = [
            (220.0, 760.0),
            (760.0, 760.0),
            (240.0, 240.0),
            (760.0, 240.0),
            (340.0, 620.0),
            (660.0, 360.0),
        ]
        py_rng.shuffle(slots)

        radii = [48.0 + i * 11.0 for i in range(n)]
        py_rng.shuffle(radii)

        objects: list[DetectedObject] = []
        for i in range(n):
            cname, chex = OBJ_COLORS[i % len(OBJ_COLORS)]
            kind = OBJ_KINDS[(seed + i) % len(OBJ_KINDS)]
            cx, cy = slots[i]
            r = radii[i]
            objects.append(
                DetectedObject(
                    label=f"{cname} {kind}",
                    color_name=cname,
                    color_hex=chex,
                    kind=kind,
                    cx=cx,
                    cy=cy,
                    half_size=r,
                    bbox_norm=_shape_bbox_norm(kind, cx, cy, r),
                )
            )

        payload = DetectionPayload(objects=objects).model_dump()
        payload["_q_params"] = {
            "target_idx": py_rng.randrange(n),
            "half_choice": "left" if seed % 2 == 0 else "right",
        }
        return payload

    def _template_for_depth(self, depth: str) -> str:
        return {
            "lookup": "detection_lookup",
            "comparison": "detection_comparison",
            "arithmetic": "detection_arithmetic",
            "multi_hop": "detection_multi_hop",
        }[depth]

    def solve(self, payload: dict[str, Any], knobs: DifficultyKnobs, seed: int) -> QuestionSpec:
        data = DetectionPayload.model_validate(payload)
        qp = payload.get("_q_params", {})
        return _solve_detection(
            objects=data.objects,
            template_id=self._template_for_depth(knobs.question_depth),
            target_idx=int(qp.get("target_idx", 0)) % len(data.objects),
            half_choice=str(qp.get("half_choice", "left")),
        )

    def render(self, spec: BaseSceneSpec) -> RenderedArtifacts:
        data = DetectionPayload.model_validate(spec.payload)
        _, np_rng = make_rng(spec.seed + 19)

        with deterministic_style(spec.knobs.font_family):
            fig, ax = plt.subplots(figsize=(6.0, 6.0))
            ax.patch.set_gid("vtf_det_frame")
            ax.set_xlim(0, 1000)
            ax.set_ylim(0, 1000)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])

            if spec.knobs.clutter_level >= 0.3:
                ax.axvline(500, color="#dddddd", linestyle=":", linewidth=1.0, zorder=1)
                ax.axhline(500, color="#dddddd", linestyle=":", linewidth=1.0, zorder=1)
                for _ in range(int(spec.knobs.clutter_level * 4)):
                    x0, x1 = np_rng.uniform(50, 950, size=2)
                    y0, y1 = np_rng.uniform(50, 950, size=2)
                    ax.plot([x0, x1], [y0, y1], color="#e0e0e0", linewidth=0.9, zorder=1)

            for i, o in enumerate(data.objects):
                if o.kind == "circle":
                    patch = Circle((o.cx, o.cy), o.half_size, facecolor=o.color_hex, edgecolor="#111111", linewidth=1.5, zorder=3)
                elif o.kind == "square":
                    patch = Rectangle(
                        (o.cx - o.half_size, o.cy - o.half_size),
                        2 * o.half_size,
                        2 * o.half_size,
                        facecolor=o.color_hex,
                        edgecolor="#111111",
                        linewidth=1.5,
                        zorder=3,
                    )
                else:
                    nv = 3 if o.kind == "triangle" else 5
                    patch = RegularPolygon(
                        (o.cx, o.cy),
                        numVertices=nv,
                        radius=o.half_size,
                        facecolor=o.color_hex,
                        edgecolor="#111111",
                        linewidth=1.5,
                        zorder=3,
                    )
                patch.set_gid(f"vtf_obj_{i}")
                ax.add_patch(patch)

            ax.set_title(spec.title, fontsize=12, fontweight="bold", pad=8)
            fig.tight_layout()
            return render_figure(fig)

    def check_ambiguity(self, spec: BaseSceneSpec) -> list[str]:
        data = DetectionPayload.model_validate(spec.payload)
        issues = check_distinct_labels([o.label for o in data.objects])
        areas = [
            (o.bbox_norm[2] - o.bbox_norm[0]) * (o.bbox_norm[3] - o.bbox_norm[1])
            for o in data.objects
        ]
        issues.extend(check_unique_extrema(areas, 400.0, "object bbox areas"))
        for o in data.objects:
            if abs(o.cx - 500.0) < 60.0 or abs(o.cy - 500.0) < 60.0:
                issues.append(f"Object '{o.label}' sits too close to quadrant divider.")
        return issues

    def verify_svg(self, spec: BaseSceneSpec, svg_text: str) -> dict[str, Any]:
        data = DetectionPayload.model_validate(spec.payload)
        frames = find_elements_by_id_prefix(svg_text, "vtf_det_frame")
        objs_map = find_elements_by_id_prefix(svg_text, "vtf_obj_")
        if "vtf_det_frame" not in frames or len(objs_map) != len(data.objects):
            return {"answer": None, "error": "Missing frame or objects in SVG."}
        fbox = element_bbox(frames["vtf_det_frame"])
        if fbox is None or fbox.width <= 0 or fbox.height <= 0:
            return {"answer": None, "error": "Empty SVG frame."}

        measured: list[DetectedObject] = []
        for i, o in enumerate(data.objects):
            obox = element_bbox(objs_map.get(f"vtf_obj_{i}", []))
            if obox is None:
                return {"answer": None, "error": f"Missing SVG object {i}."}
            cx = 1000.0 * (obox.cx - fbox.xmin) / fbox.width
            cy = 1000.0 * (fbox.ymax - obox.cy) / fbox.height
            ymin = 1000.0 * (obox.ymin - fbox.ymin) / fbox.height
            ymax = 1000.0 * (obox.ymax - fbox.ymin) / fbox.height
            xmin = 1000.0 * (obox.xmin - fbox.xmin) / fbox.width
            xmax = 1000.0 * (obox.xmax - fbox.xmin) / fbox.width
            measured.append(
                o.model_copy(update={"cx": cx, "cy": cy, "bbox_norm": (ymin, xmin, ymax, xmax)})
            )

        qp = spec.payload.get("_q_params", {})
        re_q = _solve_detection(
            measured,
            spec.question.template_id,
            int(qp.get("target_idx", 0)) % len(measured),
            str(qp.get("half_choice", "left")),
        )
        return {"answer": re_q.gold_answer, "detected_objects": len(measured)}

    def verify_cv_ocr(self, spec: BaseSceneSpec, png_bytes: bytes) -> dict[str, Any]:
        data = DetectionPayload.model_validate(spec.payload)
        img = decode_png(png_bytes)
        h_img, w_img = img.shape[:2]
        ocr_ok, ocr_tokens = ocr_extract_tokens(img)

        # Find outer plot frame
        gray = img.mean(axis=2)
        dark = (gray < 60).astype(np.uint8)
        h_lines = np.where(dark.sum(axis=1) > w_img * 0.5)[0]
        v_lines = np.where(dark.sum(axis=0) > h_img * 0.5)[0]
        if len(h_lines) >= 2 and len(v_lines) >= 2:
            x0, y0, x1, y1 = int(v_lines[0]), int(h_lines[0]), int(v_lines[-1]), int(h_lines[-1])
        else:
            x0, y0, x1, y1 = int(w_img * 0.08), int(h_img * 0.08), int(w_img * 0.92), int(h_img * 0.92)
        fw, fh = max(1, x1 - x0), max(1, y1 - y0)

        measured: list[DetectedObject] = []
        for o in data.objects:
            mask = color_mask(img, o.color_hex, tolerance=24)
            roi_m = mask[y0:y1, x0:x1]
            cnts, _ = cv2.findContours(roi_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                return {"answer": None, "ocr_available": ocr_ok, "ocr_labels": ocr_tokens, "error": f"Object {o.label} missing."}
            cnt = max(cnts, key=cv2.contourArea)
            bx, by, bw, bh = cv2.boundingRect(cnt)
            cx = 1000.0 * (bx + bw / 2.0) / fw
            cy = 1000.0 * (fh - (by + bh / 2.0)) / fh
            ymin = 1000.0 * by / fh
            ymax = 1000.0 * (by + bh) / fh
            xmin = 1000.0 * bx / fw
            xmax = 1000.0 * (bx + bw) / fw
            measured.append(o.model_copy(update={"cx": cx, "cy": cy, "bbox_norm": (ymin, xmin, ymax, xmax)}))

        qp = spec.payload.get("_q_params", {})
        re_q = _solve_detection(
            measured,
            spec.question.template_id,
            int(qp.get("target_idx", 0)) % len(measured),
            str(qp.get("half_choice", "left")),
        )
        return {
            "answer": re_q.gold_answer,
            "detected_objects": len(measured),
            "ocr_available": ocr_ok,
            "ocr_labels": ocr_tokens,
        }

    def mutate_counterfactual(self, spec: BaseSceneSpec) -> tuple[BaseSceneSpec, str, str] | None:
        payload = dict(spec.payload)
        objs = [dict(o) for o in payload["objects"]]
        qp = dict(payload.get("_q_params", {}))
        t_idx = int(qp.get("target_idx", 0)) % len(objs)
        depth = spec.knobs.question_depth

        if depth == "comparison":
            areas = [(o["bbox_norm"][2] - o["bbox_norm"][0]) * (o["bbox_norm"][3] - o["bbox_norm"][1]) for o in objs]
            order = sorted(range(len(objs)), key=lambda i: areas[i])
            best, runner = order[-1], order[-2]
            objs[best]["half_size"], objs[runner]["half_size"] = objs[runner]["half_size"], objs[best]["half_size"]
            for idx in (best, runner):
                objs[idx]["bbox_norm"] = list(_shape_bbox_norm(objs[idx]["kind"], objs[idx]["cx"], objs[idx]["cy"], objs[idx]["half_size"]))
            desc = f"Swap sizes of '{objs[best]['label']}' and '{objs[runner]['label']}'"
            prop = f"objects[{best},{runner}].half_size"
        elif depth == "multi_hop":
            for other in range(len(objs)):
                if other == t_idx:
                    continue
                cand_objs = [dict(o) for o in objs]
                cand_objs[t_idx]["cx"], cand_objs[other]["cx"] = cand_objs[other]["cx"], cand_objs[t_idx]["cx"]
                cand_objs[t_idx]["cy"], cand_objs[other]["cy"] = cand_objs[other]["cy"], cand_objs[t_idx]["cy"]
                for idx in (t_idx, other):
                    cand_objs[idx]["bbox_norm"] = list(_shape_bbox_norm(cand_objs[idx]["kind"], cand_objs[idx]["cx"], cand_objs[idx]["cy"], cand_objs[idx]["half_size"]))
                cand_payload = dict(payload)
                cand_payload["objects"] = cand_objs
                mut = self.rebuild_question(spec.model_copy(update={"payload": cand_payload}))
                if mut.question.gold_answer != spec.question.gold_answer and not self.check_ambiguity(mut):
                    return mut, f"Swap positions of '{objs[t_idx]['label']}' and '{objs[other]['label']}'", f"objects[{t_idx},{other}]"
            return None
        else:
            # Flip object horizontally across x=500
            old_cx = objs[t_idx]["cx"]
            new_cx = 1000.0 - old_cx
            objs[t_idx]["cx"] = new_cx
            objs[t_idx]["bbox_norm"] = list(_shape_bbox_norm(objs[t_idx]["kind"], new_cx, objs[t_idx]["cy"], objs[t_idx]["half_size"]))
            desc = f"Move '{objs[t_idx]['label']}' horizontally across canvas"
            prop = f"objects[{t_idx}].cx"

        payload["objects"] = objs
        mutated = self.rebuild_question(spec.model_copy(update={"payload": payload}))
        if mutated.question.gold_answer == spec.question.gold_answer or self.check_ambiguity(mutated):
            return None
        return mutated, desc, prop


register_family(DetectionFamily())

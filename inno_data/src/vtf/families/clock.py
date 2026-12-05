"""Analog clock reading & time-arithmetic task family."""

from __future__ import annotations

import math
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from pydantic import BaseModel

from vtf.core.renderer import RenderedArtifacts, deterministic_style, render_figure
from vtf.core.rng import make_rng
from vtf.core.schema import BaseSceneSpec, DifficultyKnobs, QuestionSpec
from vtf.families.base import TaskFamily, register_family
from vtf.verify.cv_ocr import color_mask, decode_png, ocr_extract_tokens
from vtf.verify.svg_inspector import element_points, find_elements_by_id_prefix, vector_angle_deg

ROMAN_NUMERALS = ["XII", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI"]

HOUR_COLOR = "#004488"
MINUTE_COLOR = "#bb5566"
REF12_COLOR = "#117733"


class ClockPayload(BaseModel):
    """Structured scene spec for an analog clock."""

    hour: int  # 1..12
    minute: int  # 0..59
    dial_style: Literal["arabic", "roman", "ticks_only"] = "arabic"
    dial_rotation_deg: float = 0.0
    delta_minutes: int = 30
    show_second_hand: bool = False
    second: int = 0


def _fmt_time(hour: int, minute: int) -> str:
    h = ((hour - 1) % 12) + 1
    return f"{h:02d}:{minute:02d}"


def _add_minutes(hour: int, minute: int, delta: int) -> tuple[int, int]:
    total = ((hour % 12) * 60 + minute + delta) % (12 * 60)
    h = total // 60
    m = total % 60
    return (12 if h == 0 else h), m


def _solve_clock(
    hour: int,
    minute: int,
    delta_minutes: int,
    template_id: str,
) -> QuestionSpec:
    if template_id == "clock_lookup":
        ans = _fmt_time(hour, minute)
        return QuestionSpec(
            question_id=f"{template_id}_{ans}",
            template_id=template_id,
            depth="lookup",
            prompt="What time is shown by the blue hour hand and red minute hand? Answer in HH:MM format.",
            answer_type="string",
            gold_answer=ans,
        )
    if template_id == "clock_comparison":
        h_ang = ((hour % 12) + minute / 60.0) * 30.0
        m_ang = minute * 6.0
        h_dist = min(h_ang, 360.0 - h_ang)
        m_dist = min(m_ang, 360.0 - m_ang)
        ans = "hour" if h_dist < m_dist else "minute"
        return QuestionSpec(
            question_id=f"{template_id}_{ans}",
            template_id=template_id,
            depth="comparison",
            prompt="Which hand is angularly closer to the 12-o'clock mark (green dot): 'hour' or 'minute'?",
            answer_type="choice",
            gold_answer=ans,
            choices=["hour", "minute"],
        )
    if template_id == "clock_arithmetic":
        nh, nm = _add_minutes(hour, minute, delta_minutes)
        ans = _fmt_time(nh, nm)
        return QuestionSpec(
            question_id=f"{template_id}_{delta_minutes}",
            template_id=template_id,
            depth="arithmetic",
            prompt=f"What time will it be {delta_minutes} minutes after the time shown? Answer in HH:MM format.",
            answer_type="string",
            gold_answer=ans,
        )
    # multi_hop: clock is 15 min fast, add delta_minutes
    true_h, true_m = _add_minutes(hour, minute, -15)
    final_h, final_m = _add_minutes(true_h, true_m, delta_minutes)
    ans = _fmt_time(final_h, final_m)
    return QuestionSpec(
        question_id=f"clock_multi_hop_{delta_minutes}",
        template_id="clock_multi_hop",
        depth="multi_hop",
        prompt=(
            f"Suppose this clock is running 15 minutes fast. What will the true time be "
            f"{delta_minutes} minutes after the true current time? Answer in HH:MM format."
        ),
        answer_type="string",
        gold_answer=ans,
    )


def _angles_to_time(hour_ang: float, minute_ang: float) -> tuple[int, int]:
    """Recover (hour, minute) from clockwise degrees [0, 360) relative to 12-o'clock."""
    minute = int(round(minute_ang / 6.0)) % 60
    # Subtract minute contribution from hour angle to avoid boundary rounding flips
    hour_float = (hour_ang - minute * 0.5) / 30.0
    hour = int(round(hour_float)) % 12
    if hour == 0:
        hour = 12
    return hour, minute


class ClockFamily(TaskFamily):
    """Analog clock task family with SVG and OpenCV hand-angle verification."""

    name = "clock"

    def make_title(self, seed: int, knobs: DifficultyKnobs) -> str:
        return "Analog Clock Reading Task"

    def sample_payload(self, seed: int, knobs: DifficultyKnobs) -> dict[str, Any]:
        py_rng, _ = make_rng(seed)
        hour = py_rng.randint(1, 12)
        # Snap minute to 5-min steps when gap is large, or 1-min steps when gap is small
        step = 5 if knobs.min_value_gap >= 5.0 else 1
        minute = py_rng.randrange(0, 60, step)
        # Keep hands angularly distinct so neither ambiguity nor overlap happens
        h_ang = ((hour % 12) + minute / 60.0) * 30.0
        m_ang = minute * 6.0
        if abs((h_ang - m_ang + 180) % 360 - 180) < 18.0:
            minute = (minute + 15) % 60

        styles: list[Literal["arabic", "roman", "ticks_only"]] = ["arabic", "roman", "ticks_only"]
        dial_style = styles[seed % len(styles)]
        if knobs.clutter_level >= 0.7:
            dial_style = "ticks_only"

        delta_minutes = py_rng.choice([20, 25, 35, 45, 50])
        return ClockPayload(
            hour=hour,
            minute=minute,
            dial_style=dial_style,
            dial_rotation_deg=float(knobs.rotation_deg),
            delta_minutes=delta_minutes,
            show_second_hand=knobs.n_distractors > 0,
            second=py_rng.randrange(0, 60, 5),
        ).model_dump()

    def _template_for_depth(self, depth: str) -> str:
        return {
            "lookup": "clock_lookup",
            "comparison": "clock_comparison",
            "arithmetic": "clock_arithmetic",
            "multi_hop": "clock_multi_hop",
        }[depth]

    def solve(self, payload: dict[str, Any], knobs: DifficultyKnobs, seed: int) -> QuestionSpec:
        data = ClockPayload.model_validate(payload)
        return _solve_clock(
            hour=data.hour,
            minute=data.minute,
            delta_minutes=data.delta_minutes,
            template_id=self._template_for_depth(knobs.question_depth),
        )

    def _xy_from_deg(self, deg_cw_from_12: float, radius: float) -> tuple[float, float]:
        rad = math.radians(deg_cw_from_12)
        return radius * math.sin(rad), radius * math.cos(rad)

    def render(self, spec: BaseSceneSpec) -> RenderedArtifacts:
        data = ClockPayload.model_validate(spec.payload)
        rot = data.dial_rotation_deg

        with deterministic_style(spec.knobs.font_family):
            fig, ax = plt.subplots(figsize=(5.2, 5.2))
            ax.set_xlim(-1.25, 1.25)
            ax.set_ylim(-1.25, 1.25)
            ax.set_aspect("equal")
            ax.axis("off")

            face = Circle((0, 0), 1.05, facecolor="#fafafa", edgecolor="#222222", linewidth=2.5, zorder=1)
            ax.add_patch(face)

            # 60 minute ticks
            n_ticks = 60 if spec.knobs.clutter_level >= 0.3 else 12
            for t in range(n_ticks):
                ang = (t * (360.0 / n_ticks)) + rot
                r0 = 0.90 if (t % (n_ticks // 12) == 0) else 0.95
                lw = 2.0 if (t % (n_ticks // 12) == 0) else 0.8
                x0, y0 = self._xy_from_deg(ang, r0)
                x1, y1 = self._xy_from_deg(ang, 1.01)
                ax.plot([x0, x1], [y0, y1], color="#222222", linewidth=lw, zorder=2)

            # 12 o'clock green reference dot (use Circle Patch for direct SVG coordinates)
            rx, ry = self._xy_from_deg(rot, 0.86)
            ref_dot = Circle((rx, ry), 0.045, facecolor=REF12_COLOR, edgecolor="none", zorder=4)
            ref_dot.set_gid("vtf_clock_12")
            ax.add_patch(ref_dot)

            if data.dial_style != "ticks_only":
                for idx in range(12):
                    label = ROMAN_NUMERALS[idx] if data.dial_style == "roman" else str(12 if idx == 0 else idx)
                    ang = idx * 30.0 + rot
                    lx, ly = self._xy_from_deg(ang, 0.74)
                    ax.text(lx, ly, label, ha="center", va="center", fontsize=11, fontweight="bold", zorder=3)

            if data.show_second_hand:
                s_ang = data.second * 6.0 + rot
                sx, sy = self._xy_from_deg(s_ang, 0.82)
                ax.plot([0.0, sx], [0.0, sy], color="#888888", linewidth=1.2, linestyle="--", zorder=4)

            h_ang = ((data.hour % 12) + data.minute / 60.0) * 30.0 + rot
            m_ang = data.minute * 6.0 + rot
            hx, hy = self._xy_from_deg(h_ang, 0.50)
            mx, my = self._xy_from_deg(m_ang, 0.78)

            h_line = ax.plot([0.0, hx], [0.0, hy], color=HOUR_COLOR, linewidth=5.5, solid_capstyle="round", zorder=5)[0]
            h_line.set_gid("vtf_hour_hand")

            m_line = ax.plot([0.0, mx], [0.0, my], color=MINUTE_COLOR, linewidth=3.5, solid_capstyle="round", zorder=6)[0]
            m_line.set_gid("vtf_minute_hand")

            center_dot = Circle((0.0, 0.0), 0.055, facecolor="#111111", edgecolor="none", zorder=7)
            center_dot.set_gid("vtf_clock_center")
            ax.add_patch(center_dot)

            ax.set_title(spec.title, fontsize=12, fontweight="bold", pad=8)
            fig.tight_layout()
            return render_figure(fig)

    def check_ambiguity(self, spec: BaseSceneSpec) -> list[str]:
        data = ClockPayload.model_validate(spec.payload)
        issues: list[str] = []
        h_ang = ((data.hour % 12) + data.minute / 60.0) * 30.0
        m_ang = data.minute * 6.0
        sep = abs((h_ang - m_ang + 180.0) % 360.0 - 180.0)
        if sep < 12.0:
            issues.append(f"Hour and minute hands too close ({sep:.1f} deg < 12 deg).")
        if spec.knobs.question_depth == "comparison":
            h_dist = min(h_ang, 360.0 - h_ang)
            m_dist = min(m_ang, 360.0 - m_ang)
            if abs(h_dist - m_dist) < 12.0:
                issues.append("Hour and minute hands nearly equidistant from 12 o'clock.")
        return issues

    def verify_svg(self, spec: BaseSceneSpec, svg_text: str) -> dict[str, Any]:
        data = ClockPayload.model_validate(spec.payload)
        h_nodes = find_elements_by_id_prefix(svg_text, "vtf_hour_hand").get("vtf_hour_hand")
        m_nodes = find_elements_by_id_prefix(svg_text, "vtf_minute_hand").get("vtf_minute_hand")
        r_nodes = find_elements_by_id_prefix(svg_text, "vtf_clock_12").get("vtf_clock_12")
        c_nodes = find_elements_by_id_prefix(svg_text, "vtf_clock_center").get("vtf_clock_center")

        if not (h_nodes and m_nodes and c_nodes):
            return {"answer": None, "error": "Missing clock SVG elements."}

        h_pts = element_points(h_nodes)
        m_pts = element_points(m_nodes)
        c_pts = element_points(c_nodes)
        if len(h_pts) < 2 or len(m_pts) < 2 or not c_pts:
            return {"answer": None, "error": "Insufficient SVG path vertices for clock hands."}

        center = (sum(p[0] for p in c_pts) / len(c_pts), sum(p[1] for p in c_pts) / len(c_pts))
        h_tip = max(h_pts, key=lambda p: (p[0] - center[0]) ** 2 + (p[1] - center[1]) ** 2)
        m_tip = max(m_pts, key=lambda p: (p[0] - center[0]) ** 2 + (p[1] - center[1]) ** 2)

        ref_ang = 0.0
        if r_nodes:
            r_pts = element_points(r_nodes)
            if r_pts:
                r_pt = (sum(p[0] for p in r_pts) / len(r_pts), sum(p[1] for p in r_pts) / len(r_pts))
                ref_ang = vector_angle_deg(center, r_pt)

        h_ang = (vector_angle_deg(center, h_tip) - ref_ang) % 360.0
        m_ang = (vector_angle_deg(center, m_tip) - ref_ang) % 360.0
        meas_h, meas_m = _angles_to_time(h_ang, m_ang)
        re_q = _solve_clock(meas_h, meas_m, data.delta_minutes, spec.question.template_id)
        return {"answer": re_q.gold_answer, "measured_time": _fmt_time(meas_h, meas_m)}

    def verify_cv_ocr(self, spec: BaseSceneSpec, png_bytes: bytes) -> dict[str, Any]:
        data = ClockPayload.model_validate(spec.payload)
        img = decode_png(png_bytes)
        ocr_ok, ocr_tokens = ocr_extract_tokens(img)

        # Estimate center from image center of dark circle or center dot
        # Center black dot is within middle 50% of image
        h_img, w_img = img.shape[:2]
        gray = img.mean(axis=2)
        # Find black center dot around middle region
        mid_mask = np.zeros_like(gray, dtype=bool)
        mid_mask[int(h_img * 0.35) : int(h_img * 0.70), int(w_img * 0.35) : int(w_img * 0.65)] = True
        cy_pts, cx_pts = np.where((gray < 35) & mid_mask)
        if len(cx_pts) == 0:
            return {"answer": None, "ocr_available": ocr_ok, "ocr_labels": ocr_tokens, "error": "Clock center not found."}
        cx, cy = float(np.median(cx_pts)), float(np.median(cy_pts))

        def farthest_angle(hex_col: str) -> float | None:
            m = color_mask(img, hex_col, tolerance=25)
            ys, xs = np.where(m > 0)
            if len(xs) == 0:
                return None
            dists = (xs - cx) ** 2 + (ys - cy) ** 2
            idx = int(np.argmax(dists))
            return vector_angle_deg((cx, cy), (float(xs[idx]), float(ys[idx])))

        h_raw = farthest_angle(HOUR_COLOR)
        m_raw = farthest_angle(MINUTE_COLOR)
        r_raw = farthest_angle(REF12_COLOR)
        if h_raw is None or m_raw is None or r_raw is None:
            return {"answer": None, "ocr_available": ocr_ok, "ocr_labels": ocr_tokens, "error": "Missing clock hand mask."}

        h_ang = (h_raw - r_raw) % 360.0
        m_ang = (m_raw - r_raw) % 360.0
        meas_h, meas_m = _angles_to_time(h_ang, m_ang)
        re_q = _solve_clock(meas_h, meas_m, data.delta_minutes, spec.question.template_id)
        return {
            "answer": re_q.gold_answer,
            "measured_time": _fmt_time(meas_h, meas_m),
            "ocr_available": ocr_ok,
            "ocr_labels": ocr_tokens,
        }

    def mutate_counterfactual(
        self, spec: BaseSceneSpec
    ) -> tuple[BaseSceneSpec, str, str] | None:
        payload = dict(spec.payload)
        depth = spec.knobs.question_depth
        if depth == "comparison":
            # Flip which hand is closer to 12 o'clock
            h, m = payload["hour"], payload["minute"]
            payload["minute"] = 2 if min(m * 6, 360 - m * 6) > 25 else 25
            if payload["minute"] == m:
                payload["minute"] = 30
            edit_desc = f"Move minute hand from {m:02d} to {payload['minute']:02d}"
            edited_prop = "minute"
        else:
            old_m = payload["minute"]
            payload["minute"] = (old_m + 15) % 60
            if payload["minute"] == old_m:
                return None
            edit_desc = f"Advance minute hand from {old_m:02d} to {payload['minute']:02d}"
            edited_prop = "minute"

        mutated = self.rebuild_question(spec.model_copy(update={"payload": payload}))
        if mutated.question.gold_answer == spec.question.gold_answer:
            return None
        return mutated, edit_desc, edited_prop


register_family(ClockFamily())

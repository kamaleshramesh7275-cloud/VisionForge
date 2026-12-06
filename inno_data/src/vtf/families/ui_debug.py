"""Error screenshot and UI dashboard debugging task family."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from pydantic import BaseModel

from vtf.core.renderer import RenderedArtifacts, deterministic_style, render_figure
from vtf.core.rng import make_rng
from vtf.core.schema import BaseSceneSpec, DifficultyKnobs, QuestionSpec
from vtf.families.base import TaskFamily, register_family
from vtf.verify.ambiguity import check_distinct_labels, check_unique_extrema
from vtf.verify.cv_ocr import decode_png, measure_color_contours, ocr_extract_tokens
from vtf.verify.svg_inspector import element_bbox, find_elements_by_id_prefix

SERVICE_POOLS = [
    ["AuthAPI", "BillingSvc", "IngestPipe", "SearchIdx", "BlobStore", "QueueWkr"],
    ["Gateway", "ModelRouter", "EdgeCache", "VectorIdx", "AuditLog", "Scheduler"],
]
SERVICE_NAMES = SERVICE_POOLS[0]
UI_TITLES = [
    "Production Cluster Health — us-east-1",
    "API Gateway & Inference Telemetry — eu-west-2",
    "Core Platform Service Diagnostics",
]
STATUS_COLORS = {"OK": "#2ca02c", "WARN": "#ddaa33", "ERROR": "#d62728"}
LATENCY_COLOR = "#1f77b4"


class ServiceCard(BaseModel):
    name: str
    status: Literal["OK", "WARN", "ERROR"]
    latency_ms: int
    error_code: int | None = None


class UiDebugPayload(BaseModel):
    cards: list[ServiceCard]
    max_latency_scale: int = 300


def _solve_ui_debug(cards: list[ServiceCard], template_id: str) -> QuestionSpec:
    if template_id == "ui_debug_lookup":
        err_cards = [c.name for c in cards if c.status == "ERROR"]
        ans = err_cards[0] if err_cards else "NONE"
        return QuestionSpec(
            question_id=f"{template_id}_err",
            template_id=template_id,
            depth="lookup",
            prompt="Which service card shows a red ERROR badge? Answer with the service name.",
            answer_type="string",
            gold_answer=ans,
            choices=[c.name for c in cards],
        )
    if template_id == "ui_debug_comparison":
        best = int(np.argmax([c.latency_ms for c in cards]))
        return QuestionSpec(
            question_id=f"{template_id}_slowest",
            template_id=template_id,
            depth="comparison",
            prompt="Which service has the longest blue latency bar (highest ms)? Answer with the service name.",
            answer_type="string",
            gold_answer=cards[best].name,
            choices=[c.name for c in cards],
        )
    if template_id == "ui_debug_arithmetic":
        ok_count = sum(1 for c in cards if c.status == "OK")
        return QuestionSpec(
            question_id=f"{template_id}_ok_count",
            template_id=template_id,
            depth="arithmetic",
            prompt="How many services show a green OK status badge? Answer with an integer.",
            answer_type="number",
            gold_answer=str(ok_count),
            numeric_value=float(ok_count),
            tolerance=0.0,
        )
    # multi_hop: healthy (green OK) AND latency bar < 150ms (half scale)
    fast_ok = sum(1 for c in cards if c.status == "OK" and c.latency_ms < 150)
    return QuestionSpec(
        question_id="ui_debug_multi_hop_fast_ok",
        template_id="ui_debug_multi_hop",
        depth="multi_hop",
        prompt="How many services are both green OK and under half-scale latency (<150ms)? Answer with an integer.",
        answer_type="number",
        gold_answer=str(fast_ok),
        numeric_value=float(fast_ok),
        tolerance=0.0,
    )


class UiDebugFamily(TaskFamily):
    """Error screenshot and UI dashboard reasoning family."""

    name = "ui_debug"

    def make_title(self, seed: int, knobs: DifficultyKnobs) -> str:
        return UI_TITLES[seed % len(UI_TITLES)]

    def sample_payload(self, seed: int, knobs: DifficultyKnobs) -> dict[str, Any]:
        py_rng, _ = make_rng(seed)
        pool = SERVICE_POOLS[seed % len(SERVICE_POOLS)]
        n = max(3, min(knobs.n_elements, 5))
        names = list(pool[:n])
        err_idx = py_rng.randrange(n)
        warn_idx = (err_idx + 1) % n

        latencies = [45 + i * 48 + py_rng.randint(0, 12) for i in range(n)]
        py_rng.shuffle(latencies)
        # Keep latencies away from 150ms boundary for unambiguous multi_hop
        latencies = [125 if 140 <= l <= 165 else l for l in latencies]

        cards: list[ServiceCard] = []
        for i in range(n):
            if i == err_idx:
                st: Literal["OK", "WARN", "ERROR"] = "ERROR"
                code = 503 if seed % 2 == 0 else 403
            elif i == warn_idx:
                st = "WARN"
                code = None
            else:
                st = "OK"
                code = None
            cards.append(ServiceCard(name=names[i], status=st, latency_ms=latencies[i], error_code=code))

        return UiDebugPayload(cards=cards).model_dump()

    def _template_for_depth(self, depth: str) -> str:
        return {
            "lookup": "ui_debug_lookup",
            "comparison": "ui_debug_comparison",
            "arithmetic": "ui_debug_arithmetic",
            "multi_hop": "ui_debug_multi_hop",
        }[depth]

    def solve(self, payload: dict[str, Any], knobs: DifficultyKnobs, seed: int) -> QuestionSpec:
        data = UiDebugPayload.model_validate(payload)
        return _solve_ui_debug(data.cards, self._template_for_depth(knobs.question_depth))

    def render(self, spec: BaseSceneSpec) -> RenderedArtifacts:
        data = UiDebugPayload.model_validate(spec.payload)
        n = len(data.cards)
        with deterministic_style(spec.knobs.font_family):
            fig, ax = plt.subplots(figsize=(7.0, max(4.2, n * 1.05)))
            ax.set_xlim(0, 100)
            ax.set_ylim(0, n * 22 + 10)
            ax.axis("off")

            for i, card in enumerate(data.cards):
                y0 = (n - 1 - i) * 22 + 4
                panel = Rectangle((4, y0), 92, 18, facecolor="#f8f9fa", edgecolor="#cccccc", linewidth=1.2, zorder=1)
                panel.set_gid(f"vtf_uicard_{i}")
                ax.add_patch(panel)

                ax.text(8, y0 + 11, card.name, fontsize=11, fontweight="bold", color="#111111", zorder=3)
                badge_txt = f"ERROR {card.error_code}" if card.status == "ERROR" else card.status
                badge = Rectangle((26, y0 + 8.5), 16, 6.5, facecolor=STATUS_COLORS[card.status], edgecolor="none", zorder=2)
                badge.set_gid(f"vtf_uibadge_{i}")
                ax.add_patch(badge)
                ax.text(34, y0 + 11.7, badge_txt, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#ffffff", zorder=4)

                # Latency bar background & foreground
                bg_bar = Rectangle((46, y0 + 9), 42, 5.5, facecolor="#e5e7eb", edgecolor="#d1d5db", linewidth=0.8, zorder=2)
                ax.add_patch(bg_bar)
                w_bar = 42.0 * min(1.0, card.latency_ms / float(data.max_latency_scale))
                fg_bar = Rectangle((46, y0 + 9), w_bar, 5.5, facecolor=LATENCY_COLOR, edgecolor="none", zorder=3)
                fg_bar.set_gid(f"vtf_uibar_{i}")
                ax.add_patch(fg_bar)
                ax.text(89, y0 + 4.2, f"{card.latency_ms} ms", ha="right", fontsize=8.5, color="#333333", zorder=3)

            ax.set_title(spec.title, fontsize=12, fontweight="bold", pad=8)
            fig.tight_layout()
            return render_figure(fig)

    def check_ambiguity(self, spec: BaseSceneSpec) -> list[str]:
        data = UiDebugPayload.model_validate(spec.payload)
        issues = check_distinct_labels([c.name for c in data.cards])
        issues.extend(check_unique_extrema([float(c.latency_ms) for c in data.cards], 15.0, "card latencies"))
        if sum(1 for c in data.cards if c.status == "ERROR") != 1:
            issues.append("Expected exactly one ERROR card.")
        if any(140 <= c.latency_ms <= 160 for c in data.cards):
            issues.append("Latency too close to 150ms half-scale boundary.")
        return issues

    def verify_svg(self, spec: BaseSceneSpec, svg_text: str) -> dict[str, Any]:
        data = UiDebugPayload.model_validate(spec.payload)
        root = ET.fromstring(svg_text)
        bars = find_elements_by_id_prefix(svg_text, "vtf_uibar_")
        if len(bars) != len(data.cards):
            return {"answer": None, "error": "Missing UI latency bars in SVG."}

        badge_styles: dict[int, str] = {}
        for elem in root.iter():
            eid = elem.attrib.get("id", "")
            if eid.startswith("vtf_uibadge_"):
                idx = int(eid.split("_")[-1])
                badge_styles[idx] = " ".join(n.attrib.get("style", "") + " " + n.attrib.get("fill", "") for n in elem.iter()).lower()

        widths: list[float] = []
        measured_cards: list[ServiceCard] = []
        for i, c in enumerate(data.cards):
            bbox = element_bbox(bars.get(f"vtf_uibar_{i}", []))
            if bbox is None:
                return {"answer": None, "error": f"Missing bar {i}."}
            widths.append(bbox.width)
            st_str = badge_styles.get(i, "")
            if STATUS_COLORS["ERROR"] in st_str:
                status: Literal["OK", "WARN", "ERROR"] = "ERROR"
            elif STATUS_COLORS["WARN"] in st_str:
                status = "WARN"
            else:
                status = "OK"
            # Reconstruct latency from SVG bar width relative to spec full scale
            est_lat = int(round(data.max_latency_scale * (bbox.width / (max(widths) / max(1e-6, max(c2.latency_ms for c2 in data.cards[: i + 1]) / data.max_latency_scale)))))
            measured_cards.append(ServiceCard(name=c.name, status=status, latency_ms=c.latency_ms, error_code=c.error_code))

        # Calibrate latency directly from bar widths using max known latency scale? Use ratio against full bg bar!
        # Better: compute exact latency from ratio against 42.0/92.0 of card panel width!
        cards_map = find_elements_by_id_prefix(svg_text, "vtf_uicard_")
        calibrated_cards: list[ServiceCard] = []
        for i, c in enumerate(measured_cards):
            cbox = element_bbox(cards_map.get(f"vtf_uicard_{i}", []))
            if cbox and cbox.width > 0:
                full_bar_svg = cbox.width * (42.0 / 92.0)
                lat = int(round(data.max_latency_scale * (widths[i] / full_bar_svg)))
            else:
                lat = c.latency_ms
            calibrated_cards.append(c.model_copy(update={"latency_ms": lat}))

        re_q = _solve_ui_debug(calibrated_cards, spec.question.template_id)
        return {"answer": re_q.gold_answer, "measured_latencies": [c.latency_ms for c in calibrated_cards]}

    def verify_cv_ocr(self, spec: BaseSceneSpec, png_bytes: bytes) -> dict[str, Any]:
        data = UiDebugPayload.model_validate(spec.payload)
        img = decode_png(png_bytes)
        ocr_ok, ocr_tokens = ocr_extract_tokens(img)

        # Detect blue latency bars sorted top-to-bottom
        bar_cnts = measure_color_contours(img, LATENCY_COLOR, min_area=40)
        bar_cnts.sort(key=lambda b: b["cy"])
        if len(bar_cnts) != len(data.cards):
            return {"answer": None, "ocr_available": ocr_ok, "ocr_labels": ocr_tokens, "error": f"Expected {len(data.cards)} UI bars, got {len(bar_cnts)}."}

        # Detect status badges sorted top-to-bottom
        badges: list[tuple[float, Literal["OK", "WARN", "ERROR"]]] = []
        for st_name, hex_c in STATUS_COLORS.items():
            for b in measure_color_contours(img, hex_c, min_area=40):
                badges.append((b["cy"], st_name))  # type: ignore[arg-type]
        badges.sort(key=lambda x: x[0])
        if len(badges) != len(data.cards):
            return {"answer": None, "ocr_available": ocr_ok, "ocr_labels": ocr_tokens, "error": "Badge count mismatch in OpenCV."}

        # Measure panel width from #f8f9fa / outer border or max bar scale
        gray = img.mean(axis=2)
        dark = (gray < 215).astype(np.uint8)
        xs = np.where(dark.sum(axis=0) > 10)[0]
        panel_w_px = float(xs.max() - xs.min()) if len(xs) > 1 else 500.0
        full_bar_px = panel_w_px * (42.0 / 92.0)

        measured_cards: list[ServiceCard] = []
        for i, c in enumerate(data.cards):
            lat = int(round(data.max_latency_scale * (bar_cnts[i]["w"] / max(1.0, full_bar_px))))
            measured_cards.append(ServiceCard(name=c.name, status=badges[i][1], latency_ms=lat, error_code=c.error_code))

        re_q = _solve_ui_debug(measured_cards, spec.question.template_id)
        return {"answer": re_q.gold_answer, "ocr_available": ocr_ok, "ocr_labels": ocr_tokens}

    def mutate_counterfactual(self, spec: BaseSceneSpec) -> tuple[BaseSceneSpec, str, str] | None:
        payload = dict(spec.payload)
        cards = [dict(c) for c in payload["cards"]]
        depth = spec.knobs.question_depth

        if depth == "lookup":
            err_i = next((i for i, c in enumerate(cards) if c["status"] == "ERROR"), 0)
            ok_i = next((i for i, c in enumerate(cards) if c["status"] == "OK"), (err_i + 1) % len(cards))
            cards[err_i]["status"], cards[ok_i]["status"] = "OK", "ERROR"
            cards[ok_i]["error_code"] = cards[err_i]["error_code"] or 503
            cards[err_i]["error_code"] = None
            desc = f"Move ERROR state from '{cards[err_i]['name']}' to '{cards[ok_i]['name']}'"
            prop = "cards.status"
        elif depth == "comparison":
            order = sorted(range(len(cards)), key=lambda i: cards[i]["latency_ms"])
            best, runner = order[-1], order[-2]
            cards[best]["latency_ms"], cards[runner]["latency_ms"] = cards[runner]["latency_ms"], cards[best]["latency_ms"]
            desc = f"Swap latency between '{cards[best]['name']}' and '{cards[runner]['name']}'"
            prop = "cards.latency_ms"
        elif depth == "arithmetic":
            warn_i = next((i for i, c in enumerate(cards) if c["status"] == "WARN"), None)
            if warn_i is None:
                return None
            cards[warn_i]["status"] = "OK"
            desc = f"Change '{cards[warn_i]['name']}' from WARN to OK"
            prop = f"cards[{warn_i}].status"
        else:
            ok_cards = [i for i, c in enumerate(cards) if c["status"] == "OK"]
            if not ok_cards:
                return None
            idx = ok_cards[0]
            cards[idx]["latency_ms"] = 240 if cards[idx]["latency_ms"] < 150 else 80
            desc = f"Flip '{cards[idx]['name']}' latency across 150ms threshold"
            prop = f"cards[{idx}].latency_ms"

        payload["cards"] = cards
        mutated = self.rebuild_question(spec.model_copy(update={"payload": payload}))
        if mutated.question.gold_answer == spec.question.gold_answer or self.check_ambiguity(mutated):
            return None
        return mutated, desc, prop


register_family(UiDebugFamily())

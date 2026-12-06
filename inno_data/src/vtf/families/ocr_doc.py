"""Document / receipt text extraction (OCR) stress-test task family."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from pydantic import BaseModel

from vtf.core.renderer import RenderedArtifacts, deterministic_style, render_figure
from vtf.core.rng import make_rng
from vtf.core.schema import BaseSceneSpec, DifficultyKnobs, QuestionSpec
from vtf.families.base import TaskFamily, register_family
from vtf.verify.ambiguity import check_distinct_labels, check_min_numeric_gap
from vtf.verify.cv_ocr import decode_png, ocr_extract_tokens, tesseract_available

FIELD_POOLS = [
    ["Compute", "Storage", "Egress", "Support", "License", "Backup", "Monitoring", "Gateway"],
    ["Platform", "Inference", "VectorDB", "Security", "Audit", "Compliance", "Training", "Hosting"],
    ["Consulting", "Integration", "Analytics", "Onboarding", "SLA", "Telemetry", "Archive", "Failover"],
]
FIELD_NAMES = FIELD_POOLS[0]


class OcrDocPayload(BaseModel):
    doc_id: str
    fields: list[str]
    amounts: list[int]
    rotation_deg: float = 0.0
    text_color: str = "#111111"
    bg_color: str = "#ffffff"


def _solve_ocr_doc(
    fields: list[str],
    amounts: list[int],
    template_id: str,
    idx_a: int,
    idx_b: int,
) -> QuestionSpec:
    if template_id == "ocr_doc_lookup":
        f = fields[idx_a]
        return QuestionSpec(
            question_id=f"{template_id}_{f}",
            template_id=template_id,
            depth="lookup",
            prompt=f"Extract the integer amount for '{f}' from the invoice document.",
            answer_type="number",
            gold_answer=str(amounts[idx_a]),
            numeric_value=float(amounts[idx_a]),
            tolerance=0.0,
        )
    if template_id == "ocr_doc_comparison":
        best = int(np.argmax(amounts))
        return QuestionSpec(
            question_id=f"{template_id}_max",
            template_id=template_id,
            depth="comparison",
            prompt="Which line item on the invoice has the highest amount? Answer with the item name.",
            answer_type="string",
            gold_answer=fields[best],
            choices=list(fields),
        )
    if template_id == "ocr_doc_arithmetic":
        total = amounts[idx_a] + amounts[idx_b]
        return QuestionSpec(
            question_id=f"{template_id}_{fields[idx_a]}_{fields[idx_b]}",
            template_id=template_id,
            depth="arithmetic",
            prompt=f"What is the sum of '{fields[idx_a]}' and '{fields[idx_b]}' on the invoice? Answer with an integer.",
            answer_type="number",
            gold_answer=str(total),
            numeric_value=float(total),
            tolerance=0.0,
        )
    ref = amounts[idx_a]
    cnt = sum(1 for a in amounts if a > ref)
    return QuestionSpec(
        question_id=f"ocr_doc_multi_hop_{fields[idx_a]}",
        template_id="ocr_doc_multi_hop",
        depth="multi_hop",
        prompt=f"How many line items on the invoice cost strictly more than '{fields[idx_a]}'? Answer with an integer.",
        answer_type="number",
        gold_answer=str(cnt),
        numeric_value=float(cnt),
        tolerance=0.0,
    )


class OcrDocFamily(TaskFamily):
    """Document & receipt OCR stress-test family."""

    name = "ocr_doc"

    def make_title(self, seed: int, knobs: DifficultyKnobs) -> str:
        return f"ENTERPRISE INVOICE #2026-{1000 + (seed % 9000)}"

    def sample_payload(self, seed: int, knobs: DifficultyKnobs) -> dict[str, Any]:
        py_rng, _ = make_rng(seed)
        pool = FIELD_POOLS[seed % len(FIELD_POOLS)]
        n = max(3, min(knobs.n_elements, len(pool)))
        fields = list(pool[:n])
        gap = max(5, int(round(knobs.min_value_gap)))
        vals = [100 + i * gap + py_rng.randint(0, 4) for i in range(n)]
        py_rng.shuffle(vals)
        idx_a, idx_b = py_rng.sample(range(n), 2)
        bg = "#f2f2f2" if knobs.palette == "monochrome_shade" else "#ffffff"
        tc = "#333333" if knobs.clutter_level >= 0.6 else "#111111"

        payload = OcrDocPayload(
            doc_id=f"INV-{1000 + (seed % 9000)}",
            fields=fields,
            amounts=vals,
            rotation_deg=min(12.0, float(knobs.rotation_deg) * 0.25),
            text_color=tc,
            bg_color=bg,
        ).model_dump()
        payload["_q_params"] = {"idx_a": idx_a, "idx_b": idx_b}
        return payload

    def _template_for_depth(self, depth: str) -> str:
        return {
            "lookup": "ocr_doc_lookup",
            "comparison": "ocr_doc_comparison",
            "arithmetic": "ocr_doc_arithmetic",
            "multi_hop": "ocr_doc_multi_hop",
        }[depth]

    def solve(self, payload: dict[str, Any], knobs: DifficultyKnobs, seed: int) -> QuestionSpec:
        data = OcrDocPayload.model_validate(payload)
        qp = payload.get("_q_params", {})
        n = len(data.fields)
        return _solve_ocr_doc(
            data.fields,
            data.amounts,
            self._template_for_depth(knobs.question_depth),
            int(qp.get("idx_a", 0)) % n,
            int(qp.get("idx_b", 1)) % n,
        )

    def render(self, spec: BaseSceneSpec) -> RenderedArtifacts:
        data = OcrDocPayload.model_validate(spec.payload)
        _, np_rng = make_rng(spec.seed + 83)

        with deterministic_style(spec.knobs.font_family):
            fig, ax = plt.subplots(figsize=(6.4, 4.6), facecolor=data.bg_color)
            ax.set_facecolor(data.bg_color)
            ax.set_xlim(0, 100)
            ax.set_ylim(0, 100)
            ax.axis("off")

            card = Rectangle((6, 8), 88, 84, facecolor=data.bg_color, edgecolor="#444444", linewidth=1.5, zorder=1)
            ax.add_patch(card)
            ax.text(12, 83, f"INVOICE  {data.doc_id}", fontsize=13, fontweight="bold", color=data.text_color)
            ax.plot([10, 90], [77, 77], color="#666666", linewidth=1.0)

            step_y = 60.0 / max(1, len(data.fields))
            for i, (f, a) in enumerate(zip(data.fields, data.amounts)):
                y = 70.0 - i * step_y
                tk = ax.text(14, y, f, fontsize=11, color=data.text_color, rotation=data.rotation_deg * 0.2)
                tk.set_gid(f"vtf_doc_key_{i}")
                tv = ax.text(78, y, str(a), fontsize=11, fontweight="bold", ha="right", color=data.text_color, rotation=data.rotation_deg * 0.2)
                tv.set_gid(f"vtf_doc_val_{i}")

            if spec.knobs.clutter_level >= 0.35:
                for _ in range(int(spec.knobs.clutter_level * 6)):
                    x0, x1 = np_rng.uniform(10, 90, size=2)
                    y0, y1 = np_rng.uniform(12, 85, size=2)
                    ax.plot([x0, x1], [y0, y1], color="#cccccc", alpha=0.5, linewidth=0.8)

            fig.tight_layout()
            return render_figure(fig)

    def check_ambiguity(self, spec: BaseSceneSpec) -> list[str]:
        data = OcrDocPayload.model_validate(spec.payload)
        issues = check_distinct_labels(data.fields)
        issues.extend(check_min_numeric_gap([float(a) for a in data.amounts], 2.0, "invoice amounts"))
        return issues

    def verify_svg(self, spec: BaseSceneSpec, svg_text: str) -> dict[str, Any]:
        data = OcrDocPayload.model_validate(spec.payload)
        root = ET.fromstring(svg_text)
        keys: dict[int, str] = {}
        vals: dict[int, int] = {}
        for elem in root.iter():
            eid = elem.attrib.get("id", "")
            if eid.startswith("vtf_doc_key_"):
                keys[int(eid.split("_")[-1])] = "".join(elem.itertext()).strip()
            elif eid.startswith("vtf_doc_val_"):
                vals[int(eid.split("_")[-1])] = int("".join(elem.itertext()).strip())

        n = len(data.fields)
        if len(keys) != n or len(vals) != n:
            return {"answer": None, "error": "Missing SVG document fields."}
        f_list = [keys[i] for i in range(n)]
        a_list = [vals[i] for i in range(n)]
        qp = spec.payload.get("_q_params", {})
        re_q = _solve_ocr_doc(
            f_list,
            a_list,
            spec.question.template_id,
            int(qp.get("idx_a", 0)) % n,
            int(qp.get("idx_b", 1)) % n,
        )
        return {"answer": re_q.gold_answer, "fields": n}

    def verify_cv_ocr(self, spec: BaseSceneSpec, png_bytes: bytes) -> dict[str, Any]:
        data = OcrDocPayload.model_validate(spec.payload)
        img = decode_png(png_bytes)
        ocr_ok, ocr_tokens = ocr_extract_tokens(img)
        if not tesseract_available():
            return {"answer": None, "ocr_available": False, "ocr_labels": ocr_tokens, "error": "Tesseract unavailable."}

        # Parse (field -> integer) pairs from OCR tokens
        parsed: dict[str, int] = {}
        for i, tok in enumerate(ocr_tokens):
            for f in data.fields:
                if tok.lower() == f.lower() and i + 1 < len(ocr_tokens):
                    digits = "".join(ch for ch in ocr_tokens[i + 1] if ch.isdigit())
                    if digits:
                        parsed[f] = int(digits)
        if len(parsed) != len(data.fields):
            return {"answer": None, "ocr_available": True, "ocr_labels": ocr_tokens, "error": "Incomplete OCR parse."}

        a_list = [parsed[f] for f in data.fields]
        qp = spec.payload.get("_q_params", {})
        n = len(data.fields)
        re_q = _solve_ocr_doc(
            data.fields,
            a_list,
            spec.question.template_id,
            int(qp.get("idx_a", 0)) % n,
            int(qp.get("idx_b", 1)) % n,
        )
        return {"answer": re_q.gold_answer, "ocr_available": True, "ocr_labels": ocr_tokens}

    def mutate_counterfactual(self, spec: BaseSceneSpec) -> tuple[BaseSceneSpec, str, str] | None:
        payload = dict(spec.payload)
        amounts = list(payload["amounts"])
        fields = list(payload["fields"])
        qp = dict(payload.get("_q_params", {}))
        idx_a = int(qp.get("idx_a", 0)) % len(amounts)
        depth = spec.knobs.question_depth

        if depth == "comparison":
            order = sorted(range(len(amounts)), key=lambda i: amounts[i])
            i1, i2 = order[-1], order[-2]
            amounts[i1], amounts[i2] = amounts[i2], amounts[i1]
            desc = f"Swap amounts of '{fields[i1]}' and '{fields[i2]}'"
            prop = f"amounts[{i1},{i2}]"
        else:
            amounts[idx_a] += 25
            desc = f"Increase '{fields[idx_a]}' amount by 25"
            prop = f"amounts[{idx_a}]"

        payload["amounts"] = amounts
        mutated = self.rebuild_question(spec.model_copy(update={"payload": payload}))
        if mutated.question.gold_answer == spec.question.gold_answer or self.check_ambiguity(mutated):
            return None
        return mutated, desc, prop


register_family(OcrDocFamily())

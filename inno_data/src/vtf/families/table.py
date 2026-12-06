"""Structured data table task family."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from pydantic import BaseModel

from vtf.core.renderer import RenderedArtifacts, deterministic_style, get_palette, render_figure
from vtf.core.rng import make_rng
from vtf.core.schema import BaseSceneSpec, DifficultyKnobs, QuestionSpec
from vtf.families.base import TaskFamily, register_family
from vtf.verify.ambiguity import check_distinct_labels, check_min_numeric_gap
from vtf.verify.cv_ocr import decode_png, ocr_crop_text, ocr_extract_tokens, tesseract_available
from vtf.verify.svg_inspector import element_bbox, extract_svg_texts, find_elements_by_id_prefix

ROW_LABELS = ["Atlas", "Beacon", "Cobalt", "Delta", "Echo", "Falcon", "Granite", "Helios", "Indigo", "Juno"]
COL_HEADERS = ["Unit", "Revenue", "Volume", "Margin", "Cost"]

TABLE_SCHEMAS = [
    ("Quarterly Business Unit Performance", ["Unit", "Revenue", "Volume", "Margin", "Cost"]),
    ("Production Cluster Telemetry", ["Cluster", "QPS", "P95_ms", "CPU_pct", "Errors"]),
    ("Regional Supply Chain Metrics", ["Hub", "Shipped", "Backlog", "OnTime", "Freight"]),
    ("Clinical Assay Summary", ["Cohort", "Enrolled", "Active", "Response", "Score"]),
]


class TablePayload(BaseModel):
    """Structured scene spec for a rendered data table."""

    headers: list[str]
    row_labels: list[str]
    values: list[list[int]]
    header_color: str
    zebra_color: str
    distractor_notes: list[str] = []


def _solve_table(
    headers: list[str],
    row_labels: list[str],
    values: list[list[int]],
    template_id: str,
    r_idx: int,
    c_idx: int,
    c2_idx: int,
) -> QuestionSpec:
    col_name = headers[c_idx + 1]
    row_name = row_labels[r_idx]
    if template_id == "table_lookup":
        v = values[r_idx][c_idx]
        return QuestionSpec(
            question_id=f"{template_id}_{row_name}_{col_name}",
            template_id=template_id,
            depth="lookup",
            prompt=f"In the table, what is the '{col_name}' value for '{row_name}'? Answer with an integer.",
            answer_type="number",
            gold_answer=str(v),
            numeric_value=float(v),
            tolerance=0.0,
        )
    if template_id == "table_comparison":
        col_vals = [row[c_idx] for row in values]
        best_r = int(np.argmax(col_vals))
        return QuestionSpec(
            question_id=f"{template_id}_{col_name}",
            template_id=template_id,
            depth="comparison",
            prompt=f"Which item (row) has the highest '{col_name}' in the table? Answer with the row label.",
            answer_type="string",
            gold_answer=row_labels[best_r],
            choices=list(row_labels),
        )
    if template_id == "table_arithmetic":
        col2_name = headers[c2_idx + 1]
        total = values[r_idx][c_idx] + values[r_idx][c2_idx]
        return QuestionSpec(
            question_id=f"{template_id}_{row_name}_{col_name}_{col2_name}",
            template_id=template_id,
            depth="arithmetic",
            prompt=f"For '{row_name}', what is the sum of '{col_name}' and '{col2_name}'? Answer with an integer.",
            answer_type="number",
            gold_answer=str(total),
            numeric_value=float(total),
            tolerance=0.0,
        )
    ref_val = values[r_idx][c_idx]
    count = sum(1 for row in values if row[c_idx] > ref_val)
    return QuestionSpec(
        question_id=f"table_multi_hop_{row_name}_{col_name}",
        template_id="table_multi_hop",
        depth="multi_hop",
        prompt=(
            f"How many rows have a '{col_name}' value strictly greater than '{row_name}'? "
            "Answer with an integer."
        ),
        answer_type="number",
        gold_answer=str(count),
        numeric_value=float(count),
        tolerance=0.0,
    )


class TableFamily(TaskFamily):
    """Structured data table generator and cell-level SVG/OCR verifier."""

    name = "table"

    def make_title(self, seed: int, knobs: DifficultyKnobs) -> str:
        return TABLE_SCHEMAS[seed % len(TABLE_SCHEMAS)][0]

    def sample_payload(self, seed: int, knobs: DifficultyKnobs) -> dict[str, Any]:
        py_rng, _ = make_rng(seed)
        n_rows = max(3, min(knobs.n_elements, len(ROW_LABELS), 8))
        n_num_cols = min(4, 2 + (1 if knobs.n_distractors > 0 else 0) + (1 if knobs.clutter_level >= 0.5 else 0))
        schema_cols = TABLE_SCHEMAS[seed % len(TABLE_SCHEMAS)][1]
        headers = list(schema_cols[: n_num_cols + 1])
        row_labels = list(ROW_LABELS[:n_rows])

        gap = max(2, int(round(min(knobs.min_value_gap, 12.0))))
        values: list[list[int]] = []
        for r in range(n_rows):
            row: list[int] = []
            for c in range(n_num_cols):
                row.append(12 + ((r * 7 + c * 13 + py_rng.randint(0, 15)) % 75))
            values.append(row)

        # Guarantee strict separation within each column
        for c in range(n_num_cols):
            order = sorted(range(n_rows), key=lambda r: values[r][c])
            for rank in range(1, n_rows):
                prev_r, cur_r = order[rank - 1], order[rank]
                if values[cur_r][c] - values[prev_r][c] < gap:
                    values[cur_r][c] = values[prev_r][c] + gap

        pal = get_palette(knobs.palette, 2)
        distractor_notes = [
            f"Note: target baseline = {py_rng.randint(25, 90)}"
            for _ in range(knobs.n_distractors)
        ]
        r_idx = py_rng.randrange(n_rows)
        c_idx = py_rng.randrange(n_num_cols)
        c2_idx = (c_idx + 1) % n_num_cols

        payload = TablePayload(
            headers=headers,
            row_labels=row_labels,
            values=values,
            header_color=pal[0],
            zebra_color="#eef3f8" if knobs.clutter_level >= 0.25 else "#f8f9fa",
            distractor_notes=distractor_notes,
        ).model_dump()
        payload["_q_params"] = {"r_idx": r_idx, "c_idx": c_idx, "c2_idx": c2_idx}
        return payload

    def _template_for_depth(self, depth: str) -> str:
        return {
            "lookup": "table_lookup",
            "comparison": "table_comparison",
            "arithmetic": "table_arithmetic",
            "multi_hop": "table_multi_hop",
        }[depth]

    def solve(self, payload: dict[str, Any], knobs: DifficultyKnobs, seed: int) -> QuestionSpec:
        data = TablePayload.model_validate(payload)
        qp = payload.get("_q_params", {})
        n_c = len(data.headers) - 1
        return _solve_table(
            headers=data.headers,
            row_labels=data.row_labels,
            values=data.values,
            template_id=self._template_for_depth(knobs.question_depth),
            r_idx=int(qp.get("r_idx", 0)) % len(data.row_labels),
            c_idx=int(qp.get("c_idx", 0)) % n_c,
            c2_idx=int(qp.get("c2_idx", 1)) % n_c,
        )

    def render(self, spec: BaseSceneSpec) -> RenderedArtifacts:
        data = TablePayload.model_validate(spec.payload)
        n_cols = len(data.headers)
        n_rows = len(data.row_labels) + 1  # + header

        with deterministic_style(spec.knobs.font_family):
            fig, ax = plt.subplots(figsize=(max(6.0, n_cols * 1.45), max(3.6, n_rows * 0.58 + 1.0)))
            ax.set_xlim(0, n_cols)
            ax.set_ylim(0, n_rows)
            ax.axis("off")

            all_rows = [data.headers] + [
                [lbl] + [str(v) for v in vals] for lbl, vals in zip(data.row_labels, data.values)
            ]

            for r in range(n_rows):
                y = n_rows - 1 - r
                for c in range(n_cols):
                    if r == 0:
                        fc = data.header_color
                        tc = "#ffffff"
                        fw = "bold"
                    else:
                        fc = data.zebra_color if r % 2 == 0 else "#ffffff"
                        tc = "#111111"
                        fw = "bold" if c == 0 else "normal"
                    rect = Rectangle((c, y), 1.0, 1.0, facecolor=fc, edgecolor="#333333", linewidth=1.2)
                    rect.set_gid(f"vtf_cell_{r}_{c}")
                    ax.add_patch(rect)
                    txt = ax.text(
                        c + 0.5,
                        y + 0.5,
                        all_rows[r][c],
                        ha="center",
                        va="center",
                        fontsize=11,
                        fontweight=fw,
                        color=tc,
                    )
                    txt.set_gid(f"vtf_ctext_{r}_{c}")

            for idx, note in enumerate(data.distractor_notes):
                fig.text(0.03, 0.02 + 0.04 * idx, note, fontsize=8, color="#555555")

            ax.set_title(spec.title, fontsize=12, fontweight="bold", pad=10)
            fig.tight_layout()
            return render_figure(fig)

    def check_ambiguity(self, spec: BaseSceneSpec) -> list[str]:
        data = TablePayload.model_validate(spec.payload)
        issues = check_distinct_labels(data.row_labels)
        issues.extend(check_distinct_labels(data.headers))
        for c in range(len(data.headers) - 1):
            col_vals = [float(row[c]) for row in data.values]
            issues.extend(check_min_numeric_gap(col_vals, 1.0, f"column {data.headers[c+1]}"))
            if issues:
                break
        return issues

    def verify_svg(self, spec: BaseSceneSpec, svg_text: str) -> dict[str, Any]:
        data = TablePayload.model_validate(spec.payload)
        n_rows = len(data.row_labels) + 1
        n_cols = len(data.headers)
        root = ET.fromstring(svg_text)

        # Read rendered cell text directly from SVG text nodes grouped by vtf_ctext_{r}_{c}
        grid_text: dict[tuple[int, int], str] = {}
        for elem in root.iter():
            eid = elem.attrib.get("id", "")
            if eid.startswith("vtf_ctext_"):
                parts = eid.split("_")
                r, c = int(parts[2]), int(parts[3])
                txt = "".join(elem.itertext()).strip()
                grid_text[(r, c)] = txt

        cells = find_elements_by_id_prefix(svg_text, "vtf_cell_")
        if len(cells) < n_rows * n_cols or len(grid_text) < n_rows * n_cols:
            return {"answer": None, "error": "Missing SVG table cells or text nodes."}

        # Reconstruct headers, row_labels, values strictly from SVG text nodes
        headers = [grid_text[(0, c)] for c in range(n_cols)]
        row_labels = [grid_text[(r, 0)] for r in range(1, n_rows)]
        try:
            values = [[int(grid_text[(r, c)]) for c in range(1, n_cols)] for r in range(1, n_rows)]
        except ValueError as exc:
            return {"answer": None, "error": f"Non-integer table cell in SVG: {exc}"}

        qp = spec.payload.get("_q_params", {})
        re_q = _solve_table(
            headers=headers,
            row_labels=row_labels,
            values=values,
            template_id=spec.question.template_id,
            r_idx=int(qp.get("r_idx", 0)) % len(row_labels),
            c_idx=int(qp.get("c_idx", 0)) % (n_cols - 1),
            c2_idx=int(qp.get("c2_idx", 1)) % (n_cols - 1),
        )
        return {"answer": re_q.gold_answer, "cell_count": len(cells)}

    def verify_cv_ocr(self, spec: BaseSceneSpec, png_bytes: bytes) -> dict[str, Any]:
        data = TablePayload.model_validate(spec.payload)
        img = decode_png(png_bytes)
        ocr_ok, ocr_tokens = ocr_extract_tokens(img)

        # Detect table grid rectangle from dark border lines
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        dark = (gray < 90).astype(np.uint8)
        h_img, w_img = gray.shape
        row_sums = dark.sum(axis=1)
        col_sums = dark.sum(axis=0)
        h_lines = np.where(row_sums > w_img * 0.45)[0]
        v_lines = np.where(col_sums > h_img * 0.35)[0]
        if len(h_lines) < 2 or len(v_lines) < 2:
            return {
                "answer": None,
                "ocr_available": ocr_ok,
                "ocr_labels": ocr_tokens,
                "error": "Could not detect table borders via OpenCV.",
            }

        x0, x1 = int(v_lines[0]), int(v_lines[-1])
        y0, y1 = int(h_lines[0]), int(h_lines[-1])
        n_rows = len(data.row_labels) + 1
        n_cols = len(data.headers)
        cell_w = (x1 - x0) / n_cols
        cell_h = (y1 - y0) / n_rows

        if not tesseract_available():
            return {
                "answer": None,
                "ocr_available": False,
                "ocr_labels": ocr_tokens,
                "detected_table_box": [x0, y0, x1, y1],
                "error": "Tesseract OCR unavailable for cell-level table verification.",
            }

        # OCR every numeric cell independently using detected OpenCV grid geometry
        parsed_vals: list[list[int]] = []
        for r in range(1, n_rows):
            row_vals: list[int] = []
            for c in range(1, n_cols):
                bx0 = int(x0 + c * cell_w + 4)
                by0 = int(y0 + r * cell_h + 4)
                bx1 = int(x0 + (c + 1) * cell_w - 4)
                by1 = int(y0 + (r + 1) * cell_h - 4)
                raw = ocr_crop_text(img, (bx0, by0, bx1, by1), psm=7) or ""
                digits = "".join(ch for ch in raw if ch.isdigit())
                if not digits:
                    return {
                        "answer": None,
                        "ocr_available": True,
                        "ocr_labels": ocr_tokens,
                        "error": f"Failed OCR on table cell ({r},{c}): {raw!r}",
                    }
                row_vals.append(int(digits))
            parsed_vals.append(row_vals)

        qp = spec.payload.get("_q_params", {})
        re_q = _solve_table(
            headers=data.headers,
            row_labels=data.row_labels,
            values=parsed_vals,
            template_id=spec.question.template_id,
            r_idx=int(qp.get("r_idx", 0)) % len(data.row_labels),
            c_idx=int(qp.get("c_idx", 0)) % (n_cols - 1),
            c2_idx=int(qp.get("c2_idx", 1)) % (n_cols - 1),
        )
        return {
            "answer": re_q.gold_answer,
            "parsed_values": parsed_vals,
            "ocr_available": True,
            "ocr_labels": ocr_tokens,
        }

    def mutate_counterfactual(
        self, spec: BaseSceneSpec
    ) -> tuple[BaseSceneSpec, str, str] | None:
        payload = dict(spec.payload)
        values = [list(r) for r in payload["values"]]
        qp = dict(payload.get("_q_params", {}))
        n_c = len(payload["headers"]) - 1
        r_idx = int(qp.get("r_idx", 0)) % len(values)
        c_idx = int(qp.get("c_idx", 0)) % n_c
        depth = spec.knobs.question_depth

        if depth in ("lookup", "arithmetic"):
            old_v = values[r_idx][c_idx]
            values[r_idx][c_idx] = old_v + 15
            desc = f"Change '{payload['row_labels'][r_idx]}' {payload['headers'][c_idx + 1]} from {old_v} to {old_v + 15}"
            prop = f"values[{r_idx}][{c_idx}]"
        elif depth == "comparison":
            col = [row[c_idx] for row in values]
            best_r = int(np.argmax(col))
            other_r = (best_r + 1) % len(values)
            values[other_r][c_idx] = values[best_r][c_idx] + 10
            desc = f"Raise '{payload['row_labels'][other_r]}' above '{payload['row_labels'][best_r]}'"
            prop = f"values[{other_r}][{c_idx}]"
        else:
            ref_v = values[r_idx][c_idx]
            others = [i for i in range(len(values)) if i != r_idx]
            if not others:
                return None
            pick = others[0]
            old_v = values[pick][c_idx]
            values[pick][c_idx] = ref_v + 8 if old_v <= ref_v else max(1, ref_v - 8)
            desc = f"Move '{payload['row_labels'][pick]}' across '{payload['row_labels'][r_idx]}'"
            prop = f"values[{pick}][{c_idx}]"

        payload["values"] = values
        mutated = self.rebuild_question(spec.model_copy(update={"payload": payload}))
        if mutated.question.gold_answer == spec.question.gold_answer:
            return None
        return mutated, desc, prop


register_family(TableFamily())

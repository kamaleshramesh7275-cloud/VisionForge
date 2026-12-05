"""Closed-loop visual generation and editing evaluation scored via SVG geometry."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

from pydantic import BaseModel

from vtf.core.schema import QuestionSpec
from vtf.eval.adapters import VLMClient
from vtf.eval.counterfactual_eval import wilson_ci
from vtf.verify.svg_inspector import element_bbox

_SVG_RE = re.compile(r"<svg\b[^>]*>.*?</svg>", re.DOTALL | re.IGNORECASE)


class GenEditResult(BaseModel):
    task_id: str
    mode: str  # "generate" | "edit"
    valid_svg: bool
    rect_count_expected: int
    rect_count_got: int
    order_match: bool
    passed: bool


class GenEditReport(BaseModel):
    model_name: str
    n_tasks: int
    generation_pass_rate: float
    edit_pass_rate: float
    overall_ci: tuple[float, float]
    items: list[GenEditResult]


def _extract_svg_rect_heights(raw_text: str) -> list[tuple[float, float]]:
    """Parse <rect> (x, height) pairs from model-generated SVG text."""
    m = _SVG_RE.search(raw_text)
    if not m:
        return []
    try:
        root = ET.fromstring(m.group(0))
    except ET.ParseError:
        return []
    rects: list[tuple[float, float]] = []
    for elem in root.iter():
        if elem.tag.endswith("rect") or elem.tag.endswith("path"):
            box = element_bbox([elem])
            if box and box.width > 1.0 and box.height > 1.0:
                rects.append((box.xmin, box.height))
    rects.sort(key=lambda r: r[0])
    return rects


def evaluate_generation_and_editing(client: VLMClient) -> GenEditReport:
    """Test closed-loop SVG generation and editing adherence via SVG geometry."""
    tasks = [
        {
            "id": "gen_3bars",
            "mode": "generate",
            "heights": [30.0, 90.0, 60.0],
            "prompt": (
                "Generate a valid SVG (`<svg width='300' height='150'>...</svg>`) containing exactly 3 `<rect>` bars "
                "left-to-right with heights 30, 90, and 60. Output ONLY the SVG."
            ),
            "mock_svg": (
                '<svg width="300" height="150">'
                '<rect x="20" y="120" width="40" height="30"/>'
                '<rect x="100" y="60" width="40" height="90"/>'
                '<rect x="180" y="90" width="40" height="60"/>'
                "</svg>"
            ),
        },
        {
            "id": "edit_swap_bar",
            "mode": "edit",
            "heights": [30.0, 40.0, 110.0],
            "prompt": (
                "Given this SVG: `<svg width='300' height='150'><rect x='20' y='120' width='40' height='30'/>"
                "<rect x='100' y='60' width='40' height='90'/><rect x='180' y='90' width='40' height='60'/></svg>`, "
                "edit it so the 2nd bar has height 40 and the 3rd bar has height 110. Output ONLY the updated SVG."
            ),
            "mock_svg": (
                '<svg width="300" height="150">'
                '<rect x="20" y="120" width="40" height="30"/>'
                '<rect x="100" y="110" width="40" height="40"/>'
                '<rect x="180" y="40" width="40" height="110"/>'
                "</svg>"
            ),
        },
    ]

    items: list[GenEditResult] = []
    for t in tasks:
        if client.provider == "mock":
            # Simulate realistic pass/fail by mock skill profile
            raw = t["mock_svg"] if "strong" in client.model_name or "medium" in client.model_name else "<svg></svg>"
        else:
            q = QuestionSpec(
                question_id=t["id"],
                template_id="gen_edit",
                depth="lookup",
                prompt=t["prompt"],
                answer_type="string",
                gold_answer=t["mock_svg"],
            )
            resp = client.query(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\xc9\xfe\x92\xef\x00\x00\x00\x00IEND\xaeB`\x82", q)
            raw = resp.raw_text

        rects = _extract_svg_rect_heights(raw)
        exp_h: list[float] = t["heights"]  # type: ignore[assignment]
        exp_ranks = sorted(range(len(exp_h)), key=lambda i: exp_h[i])
        valid = len(rects) > 0
        cnt_ok = len(rects) == len(exp_h)
        order_ok = False
        if cnt_ok:
            got_ranks = sorted(range(len(rects)), key=lambda i: rects[i][1])
            order_ok = got_ranks == exp_ranks

        items.append(
            GenEditResult(
                task_id=t["id"],
                mode=t["mode"],
                valid_svg=valid,
                rect_count_expected=len(exp_h),
                rect_count_got=len(rects),
                order_match=order_ok,
                passed=valid and cnt_ok and order_ok,
            )
        )

    gen_items = [x for x in items if x.mode == "generate"]
    edit_items = [x for x in items if x.mode == "edit"]
    tot_ok = sum(int(x.passed) for x in items)
    return GenEditReport(
        model_name=client.model_name,
        n_tasks=len(items),
        generation_pass_rate=round(sum(int(x.passed) for x in gen_items) / max(1, len(gen_items)), 4),
        edit_pass_rate=round(sum(int(x.passed) for x in edit_items) / max(1, len(edit_items)), 4),
        overall_ci=wilson_ci(tot_ok, len(items)),
        items=items,
    )

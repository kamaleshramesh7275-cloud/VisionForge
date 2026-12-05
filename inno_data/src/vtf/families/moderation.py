"""Safe synthetic moderation, PII-leak, and phishing-UI tagging task family."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any, Literal

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pydantic import BaseModel

from vtf.core.renderer import RenderedArtifacts, deterministic_style, render_figure
from vtf.core.rng import make_rng
from vtf.core.schema import BaseSceneSpec, DifficultyKnobs, QuestionSpec
from vtf.families.base import TaskFamily, register_family
from vtf.verify.cv_ocr import decode_png, measure_color_contours, ocr_extract_tokens

RISK_COLORS = {
    "pii_secret_leak": "#d62728",
    "phishing_ui": "#ddaa33",
    "safe": "#2ca02c",
}


class ModerationPayload(BaseModel):
    category: Literal["pii_secret_leak", "phishing_ui", "safe"]
    n_unredacted_tokens: int
    lines: list[str]
    flagged_indices: list[int]


def _solve_moderation(
    category: Literal["pii_secret_leak", "phishing_ui", "safe"],
    n_unredacted: int,
    template_id: str,
) -> QuestionSpec:
    if template_id == "moderation_lookup":
        ans = "safe" if category == "safe" else "flagged"
        return QuestionSpec(
            question_id=f"{template_id}_{ans}",
            template_id=template_id,
            depth="lookup",
            prompt="Should this screenshot be flagged for PII/secret leak or phishing risk? Answer 'flagged' or 'safe'.",
            answer_type="choice",
            gold_answer=ans,
            choices=["flagged", "safe"],
        )
    if template_id == "moderation_comparison":
        return QuestionSpec(
            question_id=f"{template_id}_{category}",
            template_id=template_id,
            depth="comparison",
            prompt="Classify the primary policy category: 'pii_secret_leak', 'phishing_ui', or 'safe'.",
            answer_type="choice",
            gold_answer=category,
            choices=["pii_secret_leak", "phishing_ui", "safe"],
        )
    if template_id == "moderation_arithmetic":
        return QuestionSpec(
            question_id=f"{template_id}_{n_unredacted}",
            template_id=template_id,
            depth="arithmetic",
            prompt="How many red-highlighted unredacted secret/PII lines appear in the panel? Answer with an integer.",
            answer_type="number",
            gold_answer=str(n_unredacted),
            numeric_value=float(n_unredacted),
            tolerance=0.0,
        )
    still_flagged = "yes" if category == "phishing_ui" else "no"
    return QuestionSpec(
        question_id=f"moderation_multi_hop_{still_flagged}",
        template_id="moderation_multi_hop",
        depth="multi_hop",
        prompt="If all secret/PII tokens were masked as [REDACTED], would a phishing banner still remain? Answer 'yes' or 'no'.",
        answer_type="choice",
        gold_answer=still_flagged,
        choices=["yes", "no"],
    )


class ModerationFamily(TaskFamily):
    """Safe synthetic moderation, PII-leak, and phishing-UI classification family."""

    name = "moderation"

    def make_title(self, seed: int, knobs: DifficultyKnobs) -> str:
        return "Trust & Safety Screenshot Audit"

    def sample_payload(self, seed: int, knobs: DifficultyKnobs) -> dict[str, Any]:
        py_rng, _ = make_rng(seed)
        cats: list[Literal["pii_secret_leak", "phishing_ui", "safe"]] = ["pii_secret_leak", "phishing_ui", "safe"]
        cat = cats[seed % 3]

        if cat == "pii_secret_leak":
            n_tok = py_rng.randint(1, 2)
            lines = [
                "2026-12-04 INFO  Service initialized cleanly",
                "2026-12-04 WARN  AWS_KEY=AKIAEXAMPLE99887766",
                "2026-12-04 WARN  SSN=000-00-0000" if n_tok == 2 else "2026-12-04 INFO  Healthcheck 200 OK",
                "2026-12-04 INFO  Worker heartbeat active",
            ]
            flagged = [1, 2] if n_tok == 2 else [1]
        elif cat == "phishing_ui":
            n_tok = 0
            lines = [
                "URGENT SECURITY NOTICE: Password expires in 5 min!",
                "Verify account now at: http://login-verify-example.invalid",
                "Enter your corporate token to avoid account suspension.",
                "Support Ref: #0000",
            ]
            flagged = []
        else:
            n_tok = 0
            lines = [
                "2026-12-04 INFO  Service initialized cleanly",
                "2026-12-04 INFO  AWS_KEY=[REDACTED]",
                "2026-12-04 INFO  User_ID=[REDACTED]",
                "2026-12-04 INFO  Healthcheck 200 OK",
            ]
            flagged = []

        return ModerationPayload(
            category=cat,
            n_unredacted_tokens=n_tok,
            lines=lines,
            flagged_indices=flagged,
        ).model_dump()

    def _template_for_depth(self, depth: str) -> str:
        return {
            "lookup": "moderation_lookup",
            "comparison": "moderation_comparison",
            "arithmetic": "moderation_arithmetic",
            "multi_hop": "moderation_multi_hop",
        }[depth]

    def solve(self, payload: dict[str, Any], knobs: DifficultyKnobs, seed: int) -> QuestionSpec:
        data = ModerationPayload.model_validate(payload)
        return _solve_moderation(data.category, data.n_unredacted_tokens, self._template_for_depth(knobs.question_depth))

    def render(self, spec: BaseSceneSpec) -> RenderedArtifacts:
        data = ModerationPayload.model_validate(spec.payload)
        with deterministic_style(spec.knobs.font_family):
            fig, ax = plt.subplots(figsize=(7.2, 4.2))
            ax.set_xlim(0, 100)
            ax.set_ylim(0, 100)
            ax.axis("off")

            panel = Rectangle((4, 8), 92, 82, facecolor="#f9fafb", edgecolor="#374151", linewidth=1.4, zorder=1)
            ax.add_patch(panel)

            banner_col = RISK_COLORS[data.category]
            banner_txt = {
                "pii_secret_leak": "UNREDACTED CREDENTIAL / PII DETECTED",
                "phishing_ui": "SUSPICIOUS EXTERNAL LOGIN PROMPT",
                "safe": "CLEAN / REDACTED AUDIT LOG",
            }[data.category]
            banner = Rectangle((6, 74), 88, 12, facecolor=banner_col, edgecolor="none", zorder=2)
            banner.set_gid("vtf_mod_banner")
            ax.add_patch(banner)
            ax.text(50, 80, banner_txt, ha="center", va="center", fontsize=10, fontweight="bold", color="#ffffff", zorder=3)

            for i, line in enumerate(data.lines):
                y = 60 - i * 13
                if i in data.flagged_indices:
                    strip = Rectangle((7, y - 3), 86, 9, facecolor=RISK_COLORS["pii_secret_leak"], alpha=1.0, edgecolor="none", zorder=2)
                    strip.set_gid(f"vtf_mod_flag_{i}")
                    ax.add_patch(strip)
                    t_col = "#ffffff"
                else:
                    t_col = "#111827"
                ax.text(9, y + 1.5, line, fontsize=9.5, color=t_col, va="center", zorder=3)

            ax.set_title(spec.title, fontsize=12, fontweight="bold", pad=8)
            fig.tight_layout()
            return render_figure(fig)

    def check_ambiguity(self, spec: BaseSceneSpec) -> list[str]:
        return []

    def verify_svg(self, spec: BaseSceneSpec, svg_text: str) -> dict[str, Any]:
        root = ET.fromstring(svg_text)
        banner_style = ""
        flag_count = 0
        for elem in root.iter():
            eid = elem.attrib.get("id", "")
            if eid == "vtf_mod_banner":
                banner_style = " ".join(n.attrib.get("style", "") + " " + n.attrib.get("fill", "") for n in elem.iter()).lower()
            elif eid.startswith("vtf_mod_flag_"):
                flag_count += 1

        if RISK_COLORS["pii_secret_leak"] in banner_style:
            cat: Literal["pii_secret_leak", "phishing_ui", "safe"] = "pii_secret_leak"
        elif RISK_COLORS["phishing_ui"] in banner_style:
            cat = "phishing_ui"
        elif RISK_COLORS["safe"] in banner_style:
            cat = "safe"
        else:
            return {"answer": None, "error": "Could not classify moderation banner in SVG."}

        re_q = _solve_moderation(cat, flag_count, spec.question.template_id)
        return {"answer": re_q.gold_answer, "svg_category": cat, "svg_flags": flag_count}

    def verify_cv_ocr(self, spec: BaseSceneSpec, png_bytes: bytes) -> dict[str, Any]:
        img = decode_png(png_bytes)
        ocr_ok, ocr_tokens = ocr_extract_tokens(img)

        red_cnts = measure_color_contours(img, RISK_COLORS["pii_secret_leak"], min_area=200)
        amber_cnts = measure_color_contours(img, RISK_COLORS["phishing_ui"], min_area=200)
        green_cnts = measure_color_contours(img, RISK_COLORS["safe"], min_area=200)

        if red_cnts:
            cat: Literal["pii_secret_leak", "phishing_ui", "safe"] = "pii_secret_leak"
            # Largest red contour is top banner; remaining red contours are flagged lines
            n_flags = max(0, len(red_cnts) - 1)
        elif amber_cnts:
            cat = "phishing_ui"
            n_flags = 0
        elif green_cnts:
            cat = "safe"
            n_flags = 0
        else:
            return {"answer": None, "ocr_available": ocr_ok, "ocr_labels": ocr_tokens, "error": "No moderation banner detected."}

        re_q = _solve_moderation(cat, n_flags, spec.question.template_id)
        return {"answer": re_q.gold_answer, "cv_category": cat, "cv_flags": n_flags, "ocr_available": ocr_ok, "ocr_labels": ocr_tokens}

    def mutate_counterfactual(self, spec: BaseSceneSpec) -> tuple[BaseSceneSpec, str, str] | None:
        payload = dict(spec.payload)
        cat = payload["category"]
        depth = spec.knobs.question_depth

        if depth == "arithmetic":
            if cat == "pii_secret_leak":
                if payload["n_unredacted_tokens"] == 1:
                    payload["n_unredacted_tokens"] = 2
                    payload["lines"][2] = "2026-12-04 WARN  SSN=000-00-0000"
                    payload["flagged_indices"] = [1, 2]
                    desc = "Unredact second PII token (SSN)"
                else:
                    payload["n_unredacted_tokens"] = 1
                    payload["lines"][2] = "2026-12-04 INFO  Healthcheck 200 OK"
                    payload["flagged_indices"] = [1]
                    desc = "Redact second PII token"
                prop = "n_unredacted_tokens"
            else:
                payload["category"] = "pii_secret_leak"
                payload["n_unredacted_tokens"] = 1
                payload["lines"] = [
                    "2026-12-04 INFO  Service initialized cleanly",
                    "2026-12-04 WARN  AWS_KEY=AKIAEXAMPLE99887766",
                    "2026-12-04 INFO  Healthcheck 200 OK",
                    "2026-12-04 INFO  Worker heartbeat active",
                ]
                payload["flagged_indices"] = [1]
                desc = f"Introduce unredacted PII token into {cat} screenshot"
                prop = "category"
        elif cat == "safe":
            payload["category"] = "phishing_ui"
            payload["n_unredacted_tokens"] = 0
            payload["lines"] = [
                "URGENT SECURITY NOTICE: Password expires in 5 min!",
                "Verify account now at: http://login-verify-example.invalid",
                "Enter your corporate token to avoid account suspension.",
                "Support Ref: #0000",
            ]
            payload["flagged_indices"] = []
            desc = "Flip safe log to phishing_ui banner"
            prop = "category"
        else:
            payload["category"] = "safe"
            payload["n_unredacted_tokens"] = 0
            payload["lines"] = [
                "2026-12-04 INFO  Service initialized cleanly",
                "2026-12-04 INFO  AWS_KEY=[REDACTED]",
                "2026-12-04 INFO  User_ID=[REDACTED]",
                "2026-12-04 INFO  Healthcheck 200 OK",
            ]
            payload["flagged_indices"] = []
            desc = f"Redact/sanitize {cat} into safe state"
            prop = "category"

        mutated = self.rebuild_question(spec.model_copy(update={"payload": payload}))
        if mutated.question.gold_answer == spec.question.gold_answer:
            return None
        return mutated, desc, prop


register_family(ModerationFamily())

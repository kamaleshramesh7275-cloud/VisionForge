"""Dual-path verification pipeline comparing Path A (spec gold) vs Path B (SVG + CV/OCR)."""

from __future__ import annotations

from vtf.core.renderer import RenderedArtifacts
from vtf.core.rng import sha256_json
from vtf.core.schema import BaseSceneSpec, QuestionSpec, SampleRecord, VerificationResult
from vtf.families.base import get_family


def answers_agree(question: QuestionSpec, observed: str | None) -> bool:
    """Compare a Path B measured answer against the Path A gold answer."""
    if observed is None:
        return False
    gold = question.gold_answer.strip()
    obs = observed.strip()
    if question.answer_type == "number" and question.numeric_value is not None:
        try:
            obs_num = float(obs.replace(",", "").rstrip("%"))
        except ValueError:
            return False
        tol = max(question.tolerance, 1e-4)
        return abs(obs_num - question.numeric_value) <= tol
    return gold.lower() == obs.lower()


def verify_sample(
    spec: BaseSceneSpec,
    rendered: RenderedArtifacts,
    require_cv_ocr: bool = True,
) -> VerificationResult:
    """Run ambiguity checks + independent SVG & OpenCV/OCR verification."""
    family = get_family(spec.family)
    ambiguity_reasons = family.check_ambiguity(spec)
    ambiguity_passed = len(ambiguity_reasons) == 0

    svg_res = family.verify_svg(spec, rendered.svg_text)
    svg_answer = svg_res.get("answer")
    svg_match = answers_agree(spec.question, svg_answer)

    cv_res = family.verify_cv_ocr(spec, rendered.png_bytes)
    cv_answer = cv_res.get("answer")
    cv_match = answers_agree(spec.question, cv_answer)
    ocr_labels = list(cv_res.get("ocr_labels", []))

    measurements = {
        "svg": {k: v for k, v in svg_res.items() if k != "answer"},
        "cv_ocr": {k: v for k, v in cv_res.items() if k not in ("answer", "ocr_labels")},
    }

    passed = ambiguity_passed and bool(svg_match) and (bool(cv_match) if require_cv_ocr else True)
    reasons: list[str] = []
    if not ambiguity_passed:
        reasons.extend(ambiguity_reasons)
    if not svg_match:
        reasons.append(f"SVG verifier mismatch: expected {spec.question.gold_answer!r}, got {svg_answer!r}")
    if require_cv_ocr and not cv_match:
        reasons.append(f"CV/OCR verifier mismatch: expected {spec.question.gold_answer!r}, got {cv_answer!r}")

    return VerificationResult(
        passed=passed,
        ambiguity_passed=ambiguity_passed,
        ambiguity_reasons=ambiguity_reasons,
        svg_answer=svg_answer,
        cv_ocr_answer=cv_answer,
        svg_match=svg_match,
        cv_ocr_match=cv_match,
        ocr_labels_found=ocr_labels,
        measurements=measurements,
        rejection_reason="; ".join(reasons) if reasons else None,
    )


def generate_and_verify(
    spec: BaseSceneSpec,
    require_cv_ocr: bool = True,
) -> tuple[SampleRecord, RenderedArtifacts]:
    """Render a BaseSceneSpec and run full dual-path verification."""
    family = get_family(spec.family)
    rendered = family.render(spec)
    verification = verify_sample(spec, rendered, require_cv_ocr=require_cv_ocr)
    record = SampleRecord(
        sample_id=f"{spec.family}_{spec.seed}_{sha256_json(spec)[:8]}",
        spec=spec,
        png_sha256=rendered.png_sha256,
        svg_sha256=rendered.svg_sha256,
        spec_sha256=sha256_json(spec),
        verification=verification,
    )
    return record, rendered

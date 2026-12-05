"""Cross-family verification, counterfactual flipping, and corruption catch-rate tests."""

from __future__ import annotations

import pytest

import vtf.families  # noqa: F401
from vtf.core.schema import DifficultyKnobs, QuestionDepth, TaskFamilyName
from vtf.families.base import get_family, list_families
from vtf.verify.cv_ocr import tesseract_available
from vtf.verify.pipeline import generate_and_verify, verify_sample

ALL_FAMILIES: list[TaskFamilyName] = [
    "bar",
    "line",
    "pie",
    "table",
    "graph",
    "geometry",
    "clock",
    "grid",
    "detection",
    "ocr_doc",
    "ui_debug",
    "moderation",
]
ALL_DEPTHS: list[QuestionDepth] = ["lookup", "comparison", "arithmetic", "multi_hop"]


def test_all_twelve_families_registered() -> None:
    assert sorted(list_families()) == sorted(ALL_FAMILIES)


@pytest.mark.parametrize("family_name", ALL_FAMILIES)
@pytest.mark.parametrize("depth", ALL_DEPTHS)
def test_family_generate_and_dual_verify(family_name: TaskFamilyName, depth: QuestionDepth) -> None:
    require_ocr = family_name not in ("table", "ocr_doc") or tesseract_available()

    fam = get_family(family_name)
    knobs = DifficultyKnobs(
        n_elements=5,
        min_value_gap=6.0,
        clutter_level=0.2,
        n_distractors=1,
        question_depth=depth,
    )
    spec = fam.build_spec(seed=17, knobs=knobs)
    rec, rendered = generate_and_verify(spec, require_cv_ocr=require_ocr)
    assert rec.verification.passed, (
        f"{family_name}/{depth} failed verification: {rec.verification.rejection_reason}"
    )

    # Verify counterfactual mutation produces a valid sample with flipped gold answer
    cf = fam.mutate_counterfactual(spec)
    assert cf is not None, f"{family_name}/{depth} returned None counterfactual"
    cf_spec, _desc, _prop = cf
    assert cf_spec.question.gold_answer != spec.question.gold_answer
    cf_rec, _ = generate_and_verify(cf_spec, require_cv_ocr=require_ocr)
    assert cf_rec.verification.passed, (
        f"{family_name}/{depth} counterfactual failed verification: {cf_rec.verification.rejection_reason}"
    )

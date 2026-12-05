"""Tests proving the dual-path verifier catches corrupted gold answers and near-tie ambiguity."""

from __future__ import annotations

import vtf.families.bar  # noqa: F401
from vtf.core.schema import DifficultyKnobs
from vtf.families.base import get_family
from vtf.verify.pipeline import generate_and_verify, verify_sample


def test_verifier_catches_corrupted_gold_answers() -> None:
    fam = get_family("bar")
    depths = ["lookup", "comparison", "arithmetic", "multi_hop"]
    caught = 0
    total = 0

    for seed in range(1, 4):
        for depth in depths:
            knobs = DifficultyKnobs(n_elements=5, min_value_gap=10.0, question_depth=depth)  # type: ignore[arg-type]
            spec = fam.build_spec(seed=seed * 10, knobs=knobs)
            rendered = fam.render(spec)

            clean_res = verify_sample(spec, rendered, require_cv_ocr=True)
            assert clean_res.passed, f"Clean sample failed: {clean_res.rejection_reason}"

            # Corrupt gold answer while keeping rendered image untouched
            corrupt_q = spec.question.model_copy()
            if corrupt_q.answer_type == "number" and corrupt_q.numeric_value is not None:
                bad_val = corrupt_q.numeric_value + 25.0
                corrupt_q.numeric_value = bad_val
                corrupt_q.gold_answer = str(int(bad_val))
            else:
                others = [c for c in (corrupt_q.choices or []) if c != corrupt_q.gold_answer]
                corrupt_q.gold_answer = others[0] if others else "INVALID_LABEL"

            corrupt_spec = spec.model_copy(update={"question": corrupt_q})
            corrupt_res = verify_sample(corrupt_spec, rendered, require_cv_ocr=True)
            total += 1
            if not corrupt_res.passed:
                caught += 1

    assert caught == total and total == 12


def test_verifier_rejects_near_tie_ambiguity() -> None:
    fam = get_family("bar")
    knobs = DifficultyKnobs(n_elements=5, min_value_gap=10.0, question_depth="comparison")
    spec = fam.build_spec(seed=7, knobs=knobs)
    payload = dict(spec.payload)
    vals = list(payload["values"])
    # Force an ambiguous near-tie between two bars
    vals[1] = vals[0] + 0.5
    payload["values"] = vals
    ambiguous_spec = fam.rebuild_question(spec.model_copy(update={"payload": payload}))
    rec, _ = generate_and_verify(ambiguous_spec, require_cv_ocr=True)
    assert rec.verification.passed is False
    assert rec.verification.ambiguity_passed is False

"""Tests ensuring identical seeds produce bit-exact specs, Q&A, PNG, and SVG hashes."""

from __future__ import annotations

import vtf.families.bar  # noqa: F401
from vtf.core.rng import sha256_json
from vtf.core.schema import DifficultyKnobs
from vtf.families.base import get_family
from vtf.verify.pipeline import generate_and_verify


def test_bar_seed_determinism_identical_hashes() -> None:
    fam = get_family("bar")
    knobs = DifficultyKnobs(
        n_elements=6,
        min_value_gap=8.0,
        clutter_level=0.4,
        n_distractors=1,
        font_family="DejaVu Serif",
        palette="viridis",
        rotation_deg=30.0,
        legend_pos="top",
        axis_mode="normal",
        question_depth="arithmetic",
    )
    spec_a = fam.build_spec(seed=42, knobs=knobs)
    spec_b = fam.build_spec(seed=42, knobs=knobs)

    assert sha256_json(spec_a) == sha256_json(spec_b)
    assert spec_a.question.gold_answer == spec_b.question.gold_answer

    rec_a, ren_a = generate_and_verify(spec_a, require_cv_ocr=True)
    rec_b, ren_b = generate_and_verify(spec_b, require_cv_ocr=True)

    assert rec_a.verification.passed is True
    assert rec_a.png_sha256 == rec_b.png_sha256
    assert rec_a.svg_sha256 == rec_b.svg_sha256
    assert ren_a.png_bytes == ren_b.png_bytes
    assert ren_a.svg_text == ren_b.svg_text


def test_different_seeds_produce_distinct_outputs() -> None:
    fam = get_family("bar")
    knobs = DifficultyKnobs(n_elements=5, question_depth="lookup")
    rec_1, _ = generate_and_verify(fam.build_spec(seed=101, knobs=knobs), require_cv_ocr=True)
    rec_2, _ = generate_and_verify(fam.build_spec(seed=102, knobs=knobs), require_cv_ocr=True)

    assert rec_1.png_sha256 != rec_2.png_sha256
    assert rec_1.spec_sha256 != rec_2.spec_sha256

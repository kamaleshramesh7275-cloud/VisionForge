"""Core Pydantic schemas for Visual Task Factory."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

TaskFamilyName = Literal[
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

QuestionDepth = Literal["lookup", "comparison", "arithmetic", "multi_hop"]
AxisMode = Literal["normal", "truncated", "log", "dual"]
LegendPos = Literal["none", "top", "right", "bottom", "inside"]
AnswerType = Literal["number", "string", "boolean", "choice"]

FONT_FAMILIES = ["DejaVu Sans", "DejaVu Serif", "DejaVu Sans Mono"]
PALETTE_NAMES = ["tab10", "viridis", "pastel", "high_contrast", "monochrome_shade"]


class DifficultyKnobs(BaseModel):
    """Unified difficulty knobs controlling visual complexity and reasoning depth."""

    n_elements: int = Field(default=5, ge=2, le=20)
    min_value_gap: float = Field(default=10.0, ge=0.5, le=100.0)
    clutter_level: float = Field(default=0.1, ge=0.0, le=1.0)
    n_distractors: int = Field(default=0, ge=0, le=8)
    font_family: str = Field(default="DejaVu Sans")
    palette: str = Field(default="tab10")
    rotation_deg: float = Field(default=0.0, ge=-90.0, le=360.0)
    legend_pos: LegendPos = Field(default="top")
    axis_mode: AxisMode = Field(default="normal")
    question_depth: QuestionDepth = Field(default="lookup")


class QuestionSpec(BaseModel):
    """Question and code-computed gold answer derived strictly from the scene spec."""

    question_id: str
    template_id: str
    depth: QuestionDepth
    prompt: str
    answer_type: AnswerType
    gold_answer: str
    numeric_value: float | None = None
    tolerance: float = 0.0
    choices: list[str] | None = None


class BaseSceneSpec(BaseModel):
    """Canonical spec-first representation of a synthetic visual task."""

    family: TaskFamilyName
    seed: int
    knobs: DifficultyKnobs
    title: str
    payload: dict[str, Any]
    question: QuestionSpec
    metadata: dict[str, Any] = Field(default_factory=dict)


class VerificationResult(BaseModel):
    """Outcome of ambiguity checks + independent dual-path (SVG + CV/OCR) verification."""

    passed: bool
    ambiguity_passed: bool
    ambiguity_reasons: list[str] = Field(default_factory=list)
    svg_answer: str | None = None
    cv_ocr_answer: str | None = None
    svg_match: bool | None = None
    cv_ocr_match: bool | None = None
    ocr_labels_found: list[str] = Field(default_factory=list)
    measurements: dict[str, Any] = Field(default_factory=dict)
    rejection_reason: str | None = None


class SampleRecord(BaseModel):
    """Complete verified (or rejected) generated benchmark sample."""

    sample_id: str
    spec: BaseSceneSpec
    png_path: str | None = None
    svg_path: str | None = None
    png_sha256: str
    svg_sha256: str
    spec_sha256: str
    verification: VerificationResult


class CounterfactualPair(BaseModel):
    """Minimal-pair counterfactual where a single spec edit flips the gold answer."""

    pair_id: str
    edit_description: str
    edited_property: str
    original: SampleRecord
    counterfactual: SampleRecord

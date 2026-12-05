"""Abstract base class and registry for Visual Task Factory task families."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from vtf.core.renderer import RenderedArtifacts
from vtf.core.rng import sha256_json
from vtf.core.schema import (
    BaseSceneSpec,
    DifficultyKnobs,
    QuestionSpec,
    TaskFamilyName,
)


class TaskFamily(ABC):
    """Base interface implemented by each visual benchmark task family."""

    name: TaskFamilyName

    @abstractmethod
    def make_title(self, seed: int, knobs: DifficultyKnobs) -> str:
        """Generate a deterministic, domain-appropriate title for the figure."""

    @abstractmethod
    def sample_payload(self, seed: int, knobs: DifficultyKnobs) -> dict[str, Any]:
        """Generate a structured scene payload from seed and difficulty knobs."""

    @abstractmethod
    def solve(self, payload: dict[str, Any], knobs: DifficultyKnobs, seed: int) -> QuestionSpec:
        """Compute question and code-derived gold answer strictly from the scene payload."""

    @abstractmethod
    def render(self, spec: BaseSceneSpec) -> RenderedArtifacts:
        """Render the scene spec deterministically to PNG and SVG."""

    @abstractmethod
    def check_ambiguity(self, spec: BaseSceneSpec) -> list[str]:
        """Return human-readable ambiguity issues (empty list means unambiguous)."""

    @abstractmethod
    def verify_svg(self, spec: BaseSceneSpec, svg_text: str) -> dict[str, Any]:
        """Independently re-measure SVG geometry and derive an independent answer."""

    @abstractmethod
    def verify_cv_ocr(self, spec: BaseSceneSpec, png_bytes: bytes) -> dict[str, Any]:
        """Independently measure PNG pixels via OpenCV + OCR and derive an independent answer."""

    @abstractmethod
    def mutate_counterfactual(
        self, spec: BaseSceneSpec
    ) -> tuple[BaseSceneSpec, str, str] | None:
        """Return (mutated_spec, edit_description, edited_property) flipping the gold answer."""

    def build_spec(self, seed: int, knobs: DifficultyKnobs | None = None) -> BaseSceneSpec:
        """Build a complete BaseSceneSpec from a seed and difficulty knobs."""
        knobs = knobs or DifficultyKnobs()
        payload = self.sample_payload(seed, knobs)
        question = self.solve(payload, knobs, seed)
        title = self.make_title(seed, knobs)
        return BaseSceneSpec(
            family=self.name,
            seed=seed,
            knobs=knobs,
            title=title,
            payload=payload,
            question=question,
            metadata={"spec_version": "1.0"},
        )

    def rebuild_question(self, spec: BaseSceneSpec) -> BaseSceneSpec:
        """Recompute the question/gold answer for a modified payload while keeping template."""
        new_q = self.solve(spec.payload, spec.knobs, spec.seed)
        return spec.model_copy(update={"question": new_q})


_FAMILY_REGISTRY: dict[TaskFamilyName, TaskFamily] = {}


def register_family(family: TaskFamily) -> TaskFamily:
    """Register a TaskFamily singleton by name."""
    _FAMILY_REGISTRY[family.name] = family
    return family


def get_family(name: TaskFamilyName) -> TaskFamily:
    """Look up a registered TaskFamily by name."""
    if name not in _FAMILY_REGISTRY:
        raise KeyError(f"Unknown task family: {name!r}. Registered: {sorted(_FAMILY_REGISTRY)}")
    return _FAMILY_REGISTRY[name]


def list_families() -> list[TaskFamilyName]:
    """Return sorted registered family names."""
    return sorted(_FAMILY_REGISTRY.keys())


def spec_digest(spec: BaseSceneSpec) -> str:
    """Compute canonical SHA-256 digest of a BaseSceneSpec."""
    return sha256_json(spec)

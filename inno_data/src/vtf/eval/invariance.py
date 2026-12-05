"""Visual Invariance evaluation: identical data & gold answer under cosmetic skin changes."""

from __future__ import annotations

from pydantic import BaseModel

import vtf.families  # noqa: F401
from vtf.core.renderer import get_palette
from vtf.core.schema import BaseSceneSpec, DifficultyKnobs, SampleRecord, TaskFamilyName
from vtf.eval.adapters import VLMClient
from vtf.eval.counterfactual_eval import wilson_ci
from vtf.families.base import get_family
from vtf.verify.pipeline import answers_agree, generate_and_verify


class InvariancePair(BaseModel):
    pair_id: str
    skin_description: str
    base_record: SampleRecord
    reskinned_record: SampleRecord


class InvarianceItemResult(BaseModel):
    pair_id: str
    family: TaskFamilyName
    skin_description: str
    gold_answer: str
    base_pred: str
    reskinned_pred: str
    base_correct: bool
    reskinned_correct: bool
    invariant_correct: bool
    prediction_flipped: bool


class InvarianceReport(BaseModel):
    model_name: str
    n_pairs: int
    base_accuracy: float
    reskinned_accuracy: float
    invariance_score: float
    invariance_ci: tuple[float, float]
    skin_flip_rate: float
    items: list[InvarianceItemResult]


def reskin_spec(spec: BaseSceneSpec, variant_idx: int = 0) -> tuple[BaseSceneSpec, str]:
    """Return a cosmetically re-skinned copy of `spec` preserving identical data & gold answer."""
    alt_palettes = ["pastel", "monochrome_shade", "viridis"]
    alt_fonts = ["DejaVu Serif", "DejaVu Sans Mono"]
    alt_legends = ["bottom", "right", "inside"]

    new_palette = alt_palettes[variant_idx % len(alt_palettes)]
    new_font = alt_fonts[variant_idx % len(alt_fonts)]
    new_legend = alt_legends[variant_idx % len(alt_legends)]
    new_rot = 30.0 if spec.family in ("bar", "line") else spec.knobs.rotation_deg

    new_knobs = spec.knobs.model_copy(
        update={
            "palette": new_palette,
            "font_family": new_font,
            "legend_pos": new_legend,
            "rotation_deg": new_rot,
        }
    )
    new_payload = dict(spec.payload)
    if "colors" in new_payload and isinstance(new_payload["colors"], list) and spec.family in ("bar", "line"):
        new_payload["colors"] = get_palette(new_palette, len(new_payload["colors"]))
        if spec.family == "line" and len(set(new_payload["colors"])) < len(new_payload["colors"]):
            new_payload["colors"] = ["#004488", "#bb5566", "#117733"][: len(new_payload["colors"])]
    elif "header_color" in new_payload:
        new_payload["header_color"] = get_palette(new_palette, 1)[0]

    desc = f"palette={new_palette}, font={new_font}, legend={new_legend}, rot={new_rot:.0f}"
    return spec.model_copy(update={"knobs": new_knobs, "payload": new_payload}), desc


def generate_invariance_pairs(
    families: list[TaskFamilyName],
    n_per_family: int = 2,
    base_seed: int = 400,
) -> list[tuple[InvariancePair, bytes, bytes]]:
    """Generate verified (base skin, cosmetic reskin) pairs with identical gold answers."""
    pairs: list[tuple[InvariancePair, bytes, bytes]] = []
    base_knobs = DifficultyKnobs(
        n_elements=5,
        min_value_gap=6.0,
        clutter_level=0.15,
        font_family="DejaVu Sans",
        palette="tab10",
        rotation_deg=0.0,
        legend_pos="top",
        question_depth="lookup",
    )
    for f_idx, fname in enumerate(families):
        fam = get_family(fname)
        collected = 0
        attempt = 0
        while collected < n_per_family and attempt < n_per_family * 5:
            seed = base_seed + f_idx * 100 + attempt
            attempt += 1
            spec = fam.build_spec(seed=seed, knobs=base_knobs)
            rec_a, ren_a = generate_and_verify(spec, require_cv_ocr=False)
            if not rec_a.verification.passed:
                continue
            spec_b, desc = reskin_spec(spec, variant_idx=collected + f_idx)
            rec_b, ren_b = generate_and_verify(spec_b, require_cv_ocr=False)
            if not rec_b.verification.passed:
                continue
            pairs.append(
                (
                    InvariancePair(
                        pair_id=f"inv_{fname}_{seed}",
                        skin_description=desc,
                        base_record=rec_a,
                        reskinned_record=rec_b,
                    ),
                    ren_a.png_bytes,
                    ren_b.png_bytes,
                )
            )
            collected += 1
    return pairs


def evaluate_invariance(
    client: VLMClient,
    pairs: list[tuple[InvariancePair, bytes, bytes]],
) -> InvarianceReport:
    """Measure Visual Invariance Score and Skin-Flip Rate for a VLM."""
    items: list[InvarianceItemResult] = []
    base_hits = 0
    reskin_hits = 0
    inv_hits = 0
    flips = 0

    for pair, png_a, png_b in pairs:
        r_a = client.query(png_a, pair.base_record.spec.question, sample=pair.base_record)
        r_b = client.query(png_b, pair.reskinned_record.spec.question, sample=pair.reskinned_record)

        ok_a = answers_agree(pair.base_record.spec.question, r_a.parsed_answer)
        ok_b = answers_agree(pair.reskinned_record.spec.question, r_b.parsed_answer)
        flipped = r_a.parsed_answer.strip().lower() != r_b.parsed_answer.strip().lower()
        inv_ok = ok_a and ok_b and not flipped

        base_hits += int(ok_a)
        reskin_hits += int(ok_b)
        inv_hits += int(inv_ok)
        flips += int(flipped)

        items.append(
            InvarianceItemResult(
                pair_id=pair.pair_id,
                family=pair.base_record.spec.family,
                skin_description=pair.skin_description,
                gold_answer=pair.base_record.spec.question.gold_answer,
                base_pred=r_a.parsed_answer,
                reskinned_pred=r_b.parsed_answer,
                base_correct=ok_a,
                reskinned_correct=ok_b,
                invariant_correct=inv_ok,
                prediction_flipped=flipped,
            )
        )

    n = len(items)
    return InvarianceReport(
        model_name=client.model_name,
        n_pairs=n,
        base_accuracy=round(base_hits / n, 4) if n else 0.0,
        reskinned_accuracy=round(reskin_hits / n, 4) if n else 0.0,
        invariance_score=round(inv_hits / n, 4) if n else 0.0,
        invariance_ci=wilson_ci(inv_hits, n),
        skin_flip_rate=round(flips / n, 4) if n else 0.0,
        items=items,
    )

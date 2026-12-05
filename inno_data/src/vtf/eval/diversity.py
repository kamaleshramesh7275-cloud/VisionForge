"""Dataset diversity metrics: pHash distance, template entropy, and knob coverage matrix."""

from __future__ import annotations

import io
import math
from collections import Counter
from typing import Any

import imagehash
from PIL import Image

from vtf.core.schema import SampleRecord


def compute_phash(png_bytes: bytes) -> imagehash.ImageHash:
    """Compute perceptual hash (pHash) of a rendered PNG."""
    with Image.open(io.BytesIO(png_bytes)) as img:
        return imagehash.phash(img)


def pairwise_phash_stats(hashes: list[imagehash.ImageHash]) -> dict[str, float]:
    """Compute pairwise Hamming distances across perceptual hashes."""
    n = len(hashes)
    if n < 2:
        return {"pairs": 0, "mean_distance": 0.0, "min_distance": 0.0, "max_distance": 0.0}
    dists: list[int] = []
    for i in range(n):
        for j in range(i + 1, n):
            dists.append(int(hashes[i] - hashes[j]))
    return {
        "pairs": float(len(dists)),
        "mean_distance": float(sum(dists) / len(dists)),
        "min_distance": float(min(dists)),
        "max_distance": float(max(dists)),
    }


def shannon_entropy(counts: Counter[str]) -> float:
    """Compute Shannon entropy in bits over a frequency Counter."""
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    ent = 0.0
    for c in counts.values():
        if c > 0:
            p = c / total
            ent -= p * math.log2(p)
    return ent


def compute_diversity_report(
    records: list[SampleRecord],
    png_bytes_list: list[bytes],
) -> dict[str, Any]:
    """Compute pHash distances, template/family entropy, and knob coverage matrix."""
    hashes = [compute_phash(b) for b in png_bytes_list]
    phash_stats = pairwise_phash_stats(hashes)

    template_counts = Counter(r.spec.question.template_id for r in records)
    family_counts = Counter(r.spec.family for r in records)
    depth_counts = Counter(r.spec.knobs.question_depth for r in records)
    palette_counts = Counter(r.spec.knobs.palette for r in records)
    font_counts = Counter(r.spec.knobs.font_family for r in records)
    axis_counts = Counter(r.spec.knobs.axis_mode for r in records)
    legend_counts = Counter(r.spec.knobs.legend_pos for r in records)

    # Knob coverage matrix: family x depth counts
    coverage: dict[str, dict[str, int]] = {}
    for r in records:
        fam_row = coverage.setdefault(r.spec.family, {})
        d = r.spec.knobs.question_depth
        fam_row[d] = fam_row.get(d, 0) + 1

    passed_count = sum(1 for r in records if r.verification.passed)
    total = len(records)

    return {
        "total_samples": total,
        "verified_passed": passed_count,
        "rejection_rate": (total - passed_count) / total if total else 0.0,
        "phash_distance": phash_stats,
        "template_entropy_bits": round(shannon_entropy(template_counts), 4),
        "family_entropy_bits": round(shannon_entropy(family_counts), 4),
        "depth_entropy_bits": round(shannon_entropy(depth_counts), 4),
        "unique_templates": len(template_counts),
        "knob_coverage": {
            "family_x_depth": coverage,
            "palettes": dict(palette_counts),
            "fonts": dict(font_counts),
            "axis_modes": dict(axis_counts),
            "legend_positions": dict(legend_counts),
        },
    }

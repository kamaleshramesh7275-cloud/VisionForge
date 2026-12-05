"""Shared ambiguity checks for numeric gaps, visual crowding, and answer validity."""

from __future__ import annotations

from typing import Sequence


def check_min_numeric_gap(values: Sequence[float], min_gap: float, label: str = "values") -> list[str]:
    """Ensure adjacent sorted values are separated by at least `min_gap`."""
    if len(values) < 2:
        return []
    ordered = sorted(float(v) for v in values)
    issues: list[str] = []
    for a, b in zip(ordered, ordered[1:]):
        if abs(b - a) < min_gap - 1e-9:
            issues.append(
                f"Near-tie in {label}: {a:.3f} vs {b:.3f} (gap {abs(b - a):.3f} < {min_gap:.3f})"
            )
            break
    return issues


def check_unique_extrema(values: Sequence[float], min_gap: float, label: str = "values") -> list[str]:
    """Ensure unique maximum and minimum with a clear margin."""
    if len(values) < 2:
        return []
    ordered = sorted(float(v) for v in values)
    issues: list[str] = []
    if abs(ordered[-1] - ordered[-2]) < min_gap - 1e-9:
        issues.append(f"Ambiguous maximum in {label}: top two values too close.")
    if abs(ordered[1] - ordered[0]) < min_gap - 1e-9:
        issues.append(f"Ambiguous minimum in {label}: bottom two values too close.")
    return issues


def check_distinct_labels(labels: Sequence[str]) -> list[str]:
    """Ensure category/node labels are non-empty and case-insensitively unique."""
    seen: set[str] = set()
    for lbl in labels:
        norm = lbl.strip().lower()
        if not norm:
            return ["Empty label detected."]
        if norm in seen:
            return [f"Duplicate label detected: {lbl!r}"]
        seen.add(norm)
    return []

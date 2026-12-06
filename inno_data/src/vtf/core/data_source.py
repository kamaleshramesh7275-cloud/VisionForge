"""Dynamic CSV/JSON data ingestion and composable domain registry for spec-first tasks."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

import vtf.families  # noqa: F401
from vtf.config import DEFAULT_ARTIFACTS_DIR
from vtf.core.renderer import get_palette
from vtf.core.schema import BaseSceneSpec, DifficultyKnobs
from vtf.families.base import get_family


class DomainTemplate(BaseModel):
    """User-defined or dynamic domain configuration for synthetic visual tasks."""

    name: str
    title: str
    unit: str = "units"
    labels: list[str] = Field(min_length=3)
    series_names: list[str] = Field(default_factory=lambda: ["Primary", "Secondary", "Baseline"])


def _domains_path(artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> Path:
    return artifacts_dir / "domains.json"


def load_custom_domains(artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> list[DomainTemplate]:
    p = _domains_path(artifacts_dir)
    if not p.exists():
        return []
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return [DomainTemplate.model_validate(item) for item in raw]
    except Exception:
        return []


def save_custom_domain(domain: DomainTemplate, artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> list[DomainTemplate]:
    items = [d for d in load_custom_domains(artifacts_dir) if d.name != domain.name]
    items.append(domain)
    p = _domains_path(artifacts_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps([d.model_dump() for d in items], indent=2), encoding="utf-8")
    return items


def build_spec_from_dataframe(
    df: pd.DataFrame,
    family: Literal["bar", "line", "pie", "table"],
    title: str,
    label_col: str,
    value_cols: list[str],
    knobs: DifficultyKnobs,
    seed: int = 42,
    unit: str = "units",
) -> BaseSceneSpec:
    """Convert any tabular DataFrame into a verified-ready BaseSceneSpec."""
    if df.empty:
        raise ValueError("Uploaded dataset is empty.")
    if label_col not in df.columns:
        raise ValueError(f"Label column {label_col!r} not found in dataset.")
    valid_vcols = [c for c in value_cols if c in df.columns]
    if not valid_vcols:
        raise ValueError("At least one numeric value column must be selected.")

    sub = df.head(max(3, min(knobs.n_elements, 10))).copy()
    labels = [str(v).strip().replace(" ", "_")[:14] for v in sub[label_col].tolist()]
    # Ensure unique labels
    seen: dict[str, int] = {}
    unique_labels: list[str] = []
    for lbl in labels:
        cnt = seen.get(lbl, 0)
        seen[lbl] = cnt + 1
        unique_labels.append(lbl if cnt == 0 else f"{lbl}_{cnt}")

    fam = get_family(family)
    base_spec = fam.build_spec(seed=seed, knobs=knobs)
    payload = dict(base_spec.payload)

    if family == "bar":
        vals = [round(float(x), 1) for x in pd.to_numeric(sub[valid_vcols[0]], errors="coerce").fillna(0.0).tolist()]
        vmin, vmax = min(vals), max(vals)
        y_min = max(0.0, math.floor((vmin - 5.0) / 5.0) * 5.0) if knobs.axis_mode == "truncated" else 0.0
        y_max = math.ceil((vmax + 12.0) / 10.0) * 10.0
        if y_max <= y_min:
            y_max = y_min + 20.0
        payload["categories"] = unique_labels
        payload["values"] = vals
        payload["colors"] = get_palette(knobs.palette, len(unique_labels))
        payload["y_min"] = float(y_min)
        payload["y_max"] = float(y_max)
        payload["unit"] = unit

    elif family == "line":
        s_cols = valid_vcols[:3]
        series_values = [
            [round(float(x), 1) for x in pd.to_numeric(sub[c], errors="coerce").fillna(0.0).tolist()]
            for c in s_cols
        ]
        flat = [v for row in series_values for v in row]
        vmin, vmax = min(flat), max(flat)
        y_min = max(0.0, math.floor((vmin - 5.0) / 5.0) * 5.0) if knobs.axis_mode == "truncated" else 0.0
        y_max = math.ceil((vmax + 12.0) / 10.0) * 10.0
        if y_max <= y_min:
            y_max = y_min + 20.0
        payload["x_labels"] = unique_labels
        payload["series_names"] = [str(c)[:14] for c in s_cols]
        payload["series_values"] = series_values
        payload["colors"] = get_palette(knobs.palette, len(s_cols))
        payload["y_min"] = float(y_min)
        payload["y_max"] = float(y_max)
        payload["unit"] = unit

    elif family == "pie":
        raw_vals = [max(0.1, float(x)) for x in pd.to_numeric(sub[valid_vcols[0]], errors="coerce").fillna(1.0).tolist()]
        tot = sum(raw_vals)
        pcts = [round(100.0 * v / tot, 1) for v in raw_vals]
        pcts[-1] = round(100.0 - sum(pcts[:-1]), 1)
        payload["categories"] = unique_labels
        payload["percentages"] = pcts
        payload["colors"] = get_palette(knobs.palette, len(unique_labels))

    elif family == "table":
        t_cols = valid_vcols[:4]
        mat = []
        for idx in range(len(unique_labels)):
            mat.append([int(round(float(pd.to_numeric(sub.iloc[idx][c], errors="coerce") or 0))) for c in t_cols])
        payload["headers"] = [label_col[:12], *[str(c)[:12] for c in t_cols]]
        payload["row_labels"] = unique_labels
        payload["values"] = mat

    updated = base_spec.model_copy(update={"title": title, "payload": payload})
    return fam.rebuild_question(updated)


def build_spec_from_domain(
    domain: DomainTemplate,
    family: Literal["bar", "line", "pie", "table"],
    knobs: DifficultyKnobs,
    seed: int = 42,
) -> BaseSceneSpec:
    """Apply a custom DomainTemplate to a generated BaseSceneSpec and rebuild its gold Q&A."""
    fam = get_family(family)
    spec = fam.build_spec(seed=seed, knobs=knobs)
    payload = dict(spec.payload)
    n = len(payload.get("categories") or payload.get("row_labels") or payload.get("x_labels") or [])
    labels = [domain.labels[i % len(domain.labels)] if i < len(domain.labels) else f"{domain.labels[i % len(domain.labels)]}_{i}" for i in range(n)]

    if family in ("bar", "pie"):
        payload["categories"] = labels
        if "unit" in payload:
            payload["unit"] = domain.unit
    elif family == "table":
        payload["row_labels"] = labels
    elif family == "line":
        s_count = len(payload.get("series_names", []))
        payload["series_names"] = [domain.series_names[i % len(domain.series_names)] for i in range(s_count)]
        payload["unit"] = domain.unit

    return fam.rebuild_question(spec.model_copy(update={"title": domain.title, "payload": payload}))

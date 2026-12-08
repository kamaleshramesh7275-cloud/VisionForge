"""Asynchronous streaming benchmark & evaluation runner with incremental progress."""

from __future__ import annotations

import csv
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

import vtf.families  # noqa: F401
from vtf.config import DEFAULT_ARTIFACTS_DIR
from vtf.core.schema import FONT_FAMILIES, PALETTE_NAMES, DifficultyKnobs, SampleRecord, TaskFamilyName
from vtf.eval.adapters import create_adapter
from vtf.eval.axis_trap import evaluate_axis_traps, generate_axis_trap_pairs
from vtf.eval.counterfactual_eval import evaluate_counterfactuals, generate_counterfactual_pairs
from vtf.eval.diagnostics import build_diagnostic_card
from vtf.eval.diversity import compute_diversity_report
from vtf.eval.gen_edit_eval import evaluate_generation_and_editing
from vtf.eval.heatmap import run_failure_heatmap
from vtf.eval.invariance import evaluate_invariance, generate_invariance_pairs
from vtf.eval.staircase import run_adaptive_staircase
from vtf.families.base import get_family, list_families
from vtf.verify.cv_ocr import tesseract_available
from vtf.verify.pipeline import generate_and_verify


class SweepConfig(BaseModel):
    """Dynamic configuration for a background benchmark + evaluation sweep."""

    run_name: str = Field(default_factory=lambda: f"sweep_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}")
    models: list[str] = Field(default_factory=lambda: ["mock:strong", "mock:medium", "mock:weak"])
    families: list[TaskFamilyName] = Field(
        default_factory=lambda: [
            "bar", "line", "pie", "clock", "geometry", "grid", "graph", "detection", "ui_debug", "moderation"
        ]
    )
    staircase_knob: Literal["min_value_gap", "n_elements", "clutter_level"] = "min_value_gap"
    staircase_steps: int = Field(default=12, ge=4, le=30)
    cf_per_family: int = Field(default=2, ge=1, le=10)
    inv_per_family: int = Field(default=1, ge=1, le=10)
    heatmap_samples: int = Field(default=2, ge=1, le=10)
    generate_count: int = Field(default=60, ge=0, le=500)
    seed: int = 200


def _write_progress(
    run_dir: Path,
    status: str,
    percent: float,
    stage: str,
    completed_models: list[str],
    total_models: int,
    error: str | None = None,
) -> None:
    payload = {
        "run_name": run_dir.name,
        "status": status,
        "percent": round(min(100.0, max(0.0, percent)), 1),
        "stage": stage,
        "completed_models": completed_models,
        "total_models": total_models,
        "error": error,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "progress.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def execute_sweep_sync(cfg: SweepConfig, artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> Path:
    """Execute a full sweep synchronously, writing incremental progress & partial results."""
    run_dir = artifacts_dir / "runs" / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    completed: list[str] = []
    n_models = max(1, len(cfg.models))

    try:
        if cfg.generate_count > 0:
            _write_progress(run_dir, "running", 5.0, f"Generating {cfg.generate_count} verified tasks...", completed, n_models)
            img_dir = run_dir / "images"
            svg_dir = run_dir / "svgs"
            img_dir.mkdir(parents=True, exist_ok=True)
            svg_dir.mkdir(parents=True, exist_ok=True)

            all_fams = cfg.families or list_families()
            depths = ["lookup", "comparison", "arithmetic", "multi_hop"]
            legends = ["top", "right", "bottom", "inside", "none"]
            axes = ["normal", "truncated", "log", "dual"]

            all_records: list[SampleRecord] = []
            passed_records: list[SampleRecord] = []
            passed_pngs: list[bytes] = []

            for idx in range(cfg.generate_count):
                if idx % 3 == 0:
                    pct = 5.0 + (17.0 * idx / max(1, cfg.generate_count))
                    _write_progress(
                        run_dir,
                        "running",
                        pct,
                        f"Generating verified tasks ({idx + 1}/{cfg.generate_count})...",
                        completed,
                        n_models,
                    )
                fname = all_fams[idx % len(all_fams)]
                depth = depths[(idx // len(all_fams)) % len(depths)]
                knobs = DifficultyKnobs(
                    n_elements=4 + (idx % 5),
                    min_value_gap=4.0 + (idx % 4) * 3.0,
                    clutter_level=round((idx % 5) * 0.2, 2),
                    n_distractors=idx % 3,
                    font_family=FONT_FAMILIES[idx % len(FONT_FAMILIES)],
                    palette=PALETTE_NAMES[idx % len(PALETTE_NAMES)],
                    rotation_deg=float((idx % 4) * 15),
                    legend_pos=legends[idx % len(legends)],  # type: ignore[arg-type]
                    axis_mode=axes[idx % len(axes)] if fname in ("bar", "line") else "normal",  # type: ignore[arg-type]
                    question_depth=depth,  # type: ignore[arg-type]
                )
                fam = get_family(fname)
                spec = fam.build_spec(seed=cfg.seed + idx * 7, knobs=knobs)
                rec, ren = generate_and_verify(
                    spec,
                    require_cv_ocr=(fname not in ("table", "ocr_doc") or tesseract_available()),
                )
                if rec.verification.passed:
                    png_p = img_dir / f"{rec.sample_id}.png"
                    svg_p = svg_dir / f"{rec.sample_id}.svg"
                    png_p.write_bytes(ren.png_bytes)
                    svg_p.write_text(ren.svg_text, encoding="utf-8")
                    rec = rec.model_copy(update={"png_path": str(png_p), "svg_path": str(svg_p)})
                    passed_records.append(rec)
                    passed_pngs.append(ren.png_bytes)
                all_records.append(rec)

            with (run_dir / "dataset.jsonl").open("w", encoding="utf-8") as fh:
                for rec in passed_records:
                    fh.write(rec.model_dump_json() + "\n")

            diversity = compute_diversity_report(all_records, passed_pngs)
            (run_dir / "diversity_report.json").write_text(json.dumps(diversity, indent=2), encoding="utf-8")

            with (run_dir / "spot_check.csv").open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(
                    [
                        "sample_id", "family", "depth", "png_path", "prompt",
                        "gold_answer", "svg_answer", "cv_ocr_answer", "human_agrees (yes/no)", "notes",
                    ]
                )
                for rec in passed_records[:100]:
                    writer.writerow(
                        [
                            rec.sample_id, rec.spec.family, rec.spec.knobs.question_depth,
                            rec.png_path or "", rec.spec.question.prompt, rec.spec.question.gold_answer,
                            rec.verification.svg_answer or "", rec.verification.cv_ocr_answer or "", "", "",
                        ]
                    )

        _write_progress(run_dir, "running", 22.0, "Generating counterfactual, invariance & axis-trap probes...", completed, n_models)
        gallery_dir = run_dir / "gallery"
        gallery_dir.mkdir(parents=True, exist_ok=True)
        eval_fams = cfg.families or ["bar", "line", "pie", "clock", "geometry", "grid"]
        cf_pairs = generate_counterfactual_pairs(eval_fams, n_per_family=cfg.cf_per_family, base_seed=cfg.seed, require_cv_ocr=False)
        inv_pairs = generate_invariance_pairs(eval_fams, n_per_family=cfg.inv_per_family, base_seed=cfg.seed + 200)
        trap_pairs = generate_axis_trap_pairs(n_per_family=max(2, cfg.cf_per_family + 1), base_seed=cfg.seed + 400)

        pair_images: dict[str, dict[str, str]] = {}
        for pair, img_a, img_b in [*cf_pairs, *inv_pairs, *trap_pairs]:
            pa, pb = gallery_dir / f"{pair.pair_id}_a.png", gallery_dir / f"{pair.pair_id}_b.png"
            pa.write_bytes(img_a)
            pb.write_bytes(img_b)
            pair_images[pair.pair_id] = {"a": str(pa), "b": str(pb)}

        cf_specs = {p.pair_id: p.original.spec for p, _, _ in cf_pairs}
        results: dict[str, Any] = {"pair_images": pair_images, "models": {}}

        for idx, m_spec in enumerate(cfg.models):
            pct_base = 25.0 + (70.0 * idx / n_models)
            pct_span = 70.0 / n_models
            _write_progress(run_dir, "running", pct_base, f"[{m_spec}] Running adaptive staircase...", completed, n_models)
            cl = create_adapter(m_spec)
            sc_rep = run_adaptive_staircase(cl, eval_fams[0], knob_name=cfg.staircase_knob, max_steps=cfg.staircase_steps, base_seed=cfg.seed)
            _write_progress(run_dir, "running", pct_base + pct_span * 0.25, f"[{m_spec}] Evaluating counterfactuals...", completed, n_models)
            cf_rep = evaluate_counterfactuals(cl, cf_pairs)
            _write_progress(run_dir, "running", pct_base + pct_span * 0.50, f"[{m_spec}] Evaluating invariance & axis traps...", completed, n_models)
            inv_rep = evaluate_invariance(cl, inv_pairs)
            trap_rep = evaluate_axis_traps(cl, trap_pairs)
            _write_progress(run_dir, "running", pct_base + pct_span * 0.75, f"[{m_spec}] Running 2D failure heatmap...", completed, n_models)
            hm_rep = run_failure_heatmap(cl, eval_fams, samples_per_cell=cfg.heatmap_samples, base_seed=cfg.seed + 500)
            gen_rep = evaluate_generation_and_editing(cl)
            diag = build_diagnostic_card(cl.model_name, cf_rep, inv_rep, trap_rep, cf_specs=cf_specs)
            results["models"][cl.model_name] = {
                "staircase_min_value_gap": sc_rep.model_dump(),
                "counterfactuals": cf_rep.model_dump(),
                "invariance": inv_rep.model_dump(),
                "axis_traps": trap_rep.model_dump(),
                "heatmap": hm_rep.model_dump(),
                "gen_edit": gen_rep.model_dump(),
                "diagnostic_card": diag.model_dump(),
            }
            completed.append(cl.model_name)
            (run_dir / "eval_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

        _write_progress(run_dir, "completed", 100.0, "Sweep completed", completed, n_models)
        return run_dir
    except Exception as exc:
        _write_progress(run_dir, "failed", 0.0, "Sweep failed", completed, n_models, error=str(exc))
        raise


def start_background_sweep(cfg: SweepConfig, artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> Path:
    """Launch execute_sweep_sync in a daemon thread and return the run directory immediately."""
    run_dir = artifacts_dir / "runs" / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_progress(run_dir, "running", 1.0, "Queued background sweep...", [], max(1, len(cfg.models)))

    def _worker() -> None:
        try:
            execute_sweep_sync(cfg, artifacts_dir=artifacts_dir)
        except Exception:
            pass

    t = threading.Thread(target=_worker, daemon=True, name=f"vtf-sweep-{cfg.run_name}")
    t.start()
    time.sleep(0.05)
    return run_dir


def read_sweep_progress(run_dir: Path) -> dict[str, Any] | None:
    p = run_dir / "progress.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def list_recent_jobs(artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> list[dict[str, Any]]:
    runs_root = artifacts_dir / "runs"
    if not runs_root.exists():
        return []
    jobs = []
    for sub in sorted(runs_root.iterdir(), reverse=True):
        if sub.is_dir():
            prog = read_sweep_progress(sub)
            if prog:
                prog["run_dir"] = str(sub)
                jobs.append(prog)
    return jobs

"""Command-line interface for generating, verifying, and evaluating Visual Task Factory."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import vtf.families  # noqa: F401
from vtf.config import DEFAULT_ARTIFACTS_DIR, ROOT_DIR
from vtf.core.schema import (
    FONT_FAMILIES,
    PALETTE_NAMES,
    AxisMode,
    DifficultyKnobs,
    LegendPos,
    QuestionDepth,
    SampleRecord,
    TaskFamilyName,
)
from vtf.eval.adapters import create_adapter
from vtf.eval.axis_trap import evaluate_axis_traps, generate_axis_trap_pairs
from vtf.eval.counterfactual_eval import (
    evaluate_counterfactuals,
    generate_counterfactual_pairs,
)
from vtf.eval.diagnostics import build_diagnostic_card
from vtf.eval.diversity import compute_diversity_report
from vtf.eval.gen_edit_eval import evaluate_generation_and_editing
from vtf.eval.heatmap import run_failure_heatmap
from vtf.eval.invariance import evaluate_invariance, generate_invariance_pairs
from vtf.eval.staircase import run_adaptive_staircase
from vtf.families.base import get_family, list_families
from vtf.verify.cv_ocr import tesseract_available
from vtf.verify.pipeline import generate_and_verify, verify_sample

ALL_DEPTHS: list[QuestionDepth] = ["lookup", "comparison", "arithmetic", "multi_hop"]
ALL_AXES: list[AxisMode] = ["normal", "truncated", "log", "dual"]
ALL_LEGENDS: list[LegendPos] = ["top", "right", "bottom", "inside", "none"]


def cmd_generate(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    img_dir = out_dir / "images"
    svg_dir = out_dir / "svgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    svg_dir.mkdir(parents=True, exist_ok=True)

    families: list[TaskFamilyName] = (
        list_families() if args.families == "all" else [f.strip() for f in args.families.split(",")]  # type: ignore[assignment]
    )
    require_ocr = bool(args.require_ocr)

    all_records: list[SampleRecord] = []
    passed_records: list[SampleRecord] = []
    passed_pngs: list[bytes] = []

    for idx in range(args.count):
        fname = families[idx % len(families)]
        depth = ALL_DEPTHS[(idx // len(families)) % len(ALL_DEPTHS)]
        knobs = DifficultyKnobs(
            n_elements=4 + (idx % 5),
            min_value_gap=4.0 + (idx % 4) * 3.0,
            clutter_level=round((idx % 5) * 0.2, 2),
            n_distractors=idx % 3,
            font_family=FONT_FAMILIES[idx % len(FONT_FAMILIES)],
            palette=PALETTE_NAMES[idx % len(PALETTE_NAMES)],
            rotation_deg=float((idx % 4) * 15),
            legend_pos=ALL_LEGENDS[idx % len(ALL_LEGENDS)],
            axis_mode=ALL_AXES[idx % len(ALL_AXES)] if fname in ("bar", "line") else "normal",
            question_depth=depth,
        )
        seed = args.seed + idx * 7
        fam = get_family(fname)
        spec = fam.build_spec(seed=seed, knobs=knobs)
        rec, ren = generate_and_verify(
            spec,
            require_cv_ocr=(require_ocr or fname != "table" or tesseract_available()),
        )

        if rec.verification.passed:
            png_path = img_dir / f"{rec.sample_id}.png"
            svg_path = svg_dir / f"{rec.sample_id}.svg"
            png_path.write_bytes(ren.png_bytes)
            svg_path.write_text(ren.svg_text, encoding="utf-8")
            rec = rec.model_copy(update={"png_path": str(png_path), "svg_path": str(svg_path)})
            passed_records.append(rec)
            passed_pngs.append(ren.png_bytes)

        all_records.append(rec)

    jsonl_path = out_dir / "dataset.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in passed_records:
            fh.write(rec.model_dump_json() + "\n")

    diversity = compute_diversity_report(all_records, passed_pngs)
    div_path = out_dir / "diversity_report.json"
    div_path.write_text(json.dumps(diversity, indent=2), encoding="utf-8")

    # Export up to 100 samples for human spot-check auditing
    spot_path = out_dir / "spot_check.csv"
    with spot_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "sample_id",
                "family",
                "depth",
                "png_path",
                "prompt",
                "gold_answer",
                "svg_answer",
                "cv_ocr_answer",
                "human_agrees (yes/no)",
                "notes",
            ]
        )
        for rec in passed_records[:100]:
            writer.writerow(
                [
                    rec.sample_id,
                    rec.spec.family,
                    rec.spec.knobs.question_depth,
                    rec.png_path or "",
                    rec.spec.question.prompt,
                    rec.spec.question.gold_answer,
                    rec.verification.svg_answer or "",
                    rec.verification.cv_ocr_answer or "",
                    "",
                    "",
                ]
            )

    print(
        json.dumps(
            {
                "generated": len(all_records),
                "verified_passed": len(passed_records),
                "rejection_rate": round(diversity["rejection_rate"], 4),
                "phash_mean_distance": round(diversity["phash_distance"]["mean_distance"], 2),
                "template_entropy_bits": diversity["template_entropy_bits"],
                "dataset_jsonl": str(jsonl_path),
                "spot_check_csv": str(spot_path),
            },
            indent=2,
        )
    )


def cmd_eval(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    gallery_dir = out_dir / "gallery"
    out_dir.mkdir(parents=True, exist_ok=True)
    gallery_dir.mkdir(parents=True, exist_ok=True)
    families: list[TaskFamilyName] = (
        list_families()
        if args.families == "all"
        else [f.strip() for f in args.families.split(",")]  # type: ignore[assignment]
    )

    cf_pairs = generate_counterfactual_pairs(
        families=families,
        n_per_family=args.cf_per_family,
        base_seed=args.seed,
        require_cv_ocr=False,
    )
    inv_pairs = generate_invariance_pairs(
        families=families,
        n_per_family=max(1, args.cf_per_family),
        base_seed=args.seed + 200,
    )
    trap_pairs = generate_axis_trap_pairs(
        n_per_family=max(2, args.cf_per_family + 1),
        base_seed=args.seed + 400,
    )

    # Save pair thumbnails for Streamlit failure gallery inspection
    pair_images: dict[str, dict[str, str]] = {}
    for pair, img_a, img_b in cf_pairs:
        pa, pb = gallery_dir / f"{pair.pair_id}_a.png", gallery_dir / f"{pair.pair_id}_b.png"
        pa.write_bytes(img_a)
        pb.write_bytes(img_b)
        pair_images[pair.pair_id] = {"a": str(pa), "b": str(pb)}
    for pair, img_a, img_b in inv_pairs:
        pa, pb = gallery_dir / f"{pair.pair_id}_a.png", gallery_dir / f"{pair.pair_id}_b.png"
        pa.write_bytes(img_a)
        pb.write_bytes(img_b)
        pair_images[pair.pair_id] = {"a": str(pa), "b": str(pb)}
    for pair, img_a, img_b in trap_pairs:
        pa, pb = gallery_dir / f"{pair.pair_id}_a.png", gallery_dir / f"{pair.pair_id}_b.png"
        pa.write_bytes(img_a)
        pb.write_bytes(img_b)
        pair_images[pair.pair_id] = {"a": str(pa), "b": str(pb)}

    cf_specs = {p.pair_id: p.original.spec for p, _, _ in cf_pairs}

    results: dict[str, Any] = {"pair_images": pair_images, "models": {}}
    for model_spec in args.models:
        client = create_adapter(model_spec)
        stair_gap = run_adaptive_staircase(
            client,
            family_name=families[0],
            knob_name="min_value_gap",
            max_steps=args.staircase_steps,
            base_seed=args.seed,
        )
        cf_rep = evaluate_counterfactuals(client, cf_pairs)
        inv_rep = evaluate_invariance(client, inv_pairs)
        trap_rep = evaluate_axis_traps(client, trap_pairs)
        hm_rep = run_failure_heatmap(
            client,
            families=families,
            samples_per_cell=args.heatmap_samples,
            base_seed=args.seed + 500,
        )
        gen_rep = evaluate_generation_and_editing(client)
        diag = build_diagnostic_card(
            client.model_name,
            cf_rep,
            inv_rep,
            trap_rep,
            cf_specs=cf_specs,
        )
        results["models"][client.model_name] = {
            "staircase_min_value_gap": stair_gap.model_dump(),
            "counterfactuals": cf_rep.model_dump(),
            "invariance": inv_rep.model_dump(),
            "axis_traps": trap_rep.model_dump(),
            "heatmap": hm_rep.model_dump(),
            "gen_edit": gen_rep.model_dump(),
            "diagnostic_card": diag.model_dump(),
        }

    rep_path = out_dir / "eval_report.json"
    rep_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    summary = {
        m: {
            "breaking_point_gap": d["staircase_min_value_gap"]["breaking_point"],
            "raw_acc": d["counterfactuals"]["raw_accuracy"],
            "true_perception_score": d["counterfactuals"]["true_perception_score"],
            "true_perception_ci": d["counterfactuals"]["true_perception_ci"],
            "invariance_score": d["invariance"]["invariance_score"],
            "skin_flip_rate": d["invariance"]["skin_flip_rate"],
            "axis_trap_drop": d["axis_traps"]["axis_trap_drop"],
            "heatmap_overall_acc": d["heatmap"]["overall_accuracy"],
            "gen_pass_rate": d["gen_edit"]["generation_pass_rate"],
            "edit_pass_rate": d["gen_edit"]["edit_pass_rate"],
            "dominant_failure_mode": d["diagnostic_card"]["dominant_failure_mode"],
        }
        for m, d in results["models"].items()
    }
    print(json.dumps({"report": str(rep_path), "summary": summary}, indent=2))


def cmd_corruption_check(args: argparse.Namespace) -> None:
    families: list[TaskFamilyName] = [f for f in list_families() if f != "table" or tesseract_available()]
    total = 0
    caught = 0
    for idx in range(args.count):
        fname = families[idx % len(families)]
        depth = ALL_DEPTHS[idx % len(ALL_DEPTHS)]
        fam = get_family(fname)
        spec = fam.build_spec(
            seed=args.seed + idx,
            knobs=DifficultyKnobs(n_elements=5, min_value_gap=6.0, question_depth=depth),
        )
        ren = fam.render(spec)
        clean = verify_sample(spec, ren, require_cv_ocr=True)
        if not clean.passed:
            continue
        q = spec.question.model_copy()
        if q.answer_type == "number" and q.numeric_value is not None:
            q.numeric_value += 19.0
            q.gold_answer = str(int(round(q.numeric_value)))
        elif q.choices:
            others = [c for c in q.choices if c != q.gold_answer]
            q.gold_answer = others[0] if others else "CORRUPT"
        else:
            q.gold_answer = "99:99" if ":" in q.gold_answer else "CORRUPT"
        corrupt_res = verify_sample(spec.model_copy(update={"question": q}), ren, require_cv_ocr=True)
        total += 1
        if not corrupt_res.passed:
            caught += 1

    print(json.dumps({"corrupted_tested": total, "caught": caught, "catch_rate": caught / total if total else 0.0}, indent=2))


def cmd_bundle(args: argparse.Namespace) -> None:
    """Package Track 2 deliverables (code, outputs, validation logs, report, demo script)."""
    out_dir = Path(args.out)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for rel in ("src", "tests"):
        src_p = ROOT_DIR / rel
        if src_p.exists():
            shutil.copytree(
                src_p,
                out_dir / rel,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
            )

    for fname in ("pyproject.toml", "README.md", "TECHNICAL_REPORT.md", "PROJECT_REPORT.md", "DEMO_SCRIPT.md"):
        fp = ROOT_DIR / fname
        if fp.exists():
            shutil.copy2(fp, out_dir / fname)

    art_dir = ROOT_DIR / "artifacts_out"
    if art_dir.exists():
        shutil.copytree(art_dir, out_dir / "sample_outputs")

    logs_dir = out_dir / "validation_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_pytest:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-v"],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
        )
        (logs_dir / "pytest.txt").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")

    manifest = {
        "bundle_dir": str(out_dir),
        "included_docs": [f for f in ("README.md", "TECHNICAL_REPORT.md", "DEMO_SCRIPT.md") if (out_dir / f).exists()],
        "has_sample_outputs": (out_dir / "sample_outputs").exists(),
        "has_pytest_log": (logs_dir / "pytest.txt").exists(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(prog="vtf", description="Visual Task Factory CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Generate and verify synthetic visual benchmark samples")
    p_gen.add_argument("--count", type=int, default=120)
    p_gen.add_argument("--seed", type=int, default=100)
    p_gen.add_argument("--families", type=str, default="all")
    p_gen.add_argument("--out", type=str, default=str(DEFAULT_ARTIFACTS_DIR / "benchmark"))
    p_gen.add_argument("--require-ocr", action="store_true")
    p_gen.set_defaults(func=cmd_generate)

    p_eval = sub.add_parser("eval", help="Run staircase, counterfactual, invariance, axis-trap, and heatmap evaluations")
    p_eval.add_argument("--models", nargs="+", default=["mock:strong", "mock:medium", "mock:weak"])
    p_eval.add_argument("--families", type=str, default="bar,line,pie,clock,geometry,grid,graph,detection,ui_debug,moderation")
    p_eval.add_argument("--staircase-steps", type=int, default=14)
    p_eval.add_argument("--cf-per-family", type=int, default=3)
    p_eval.add_argument("--heatmap-samples", type=int, default=3)
    p_eval.add_argument("--seed", type=int, default=200)
    p_eval.add_argument("--out", type=str, default=str(DEFAULT_ARTIFACTS_DIR / "eval"))
    p_eval.set_defaults(func=cmd_eval)

    p_cor = sub.add_parser("corruption-check", help="Test dual-path verifier against injected gold errors")
    p_cor.add_argument("--count", type=int, default=28)
    p_cor.add_argument("--seed", type=int, default=50)
    p_cor.set_defaults(func=cmd_corruption_check)

    p_bun = sub.add_parser("bundle", help="Package Track 2 submission deliverables into one folder")
    p_bun.add_argument("--out", type=str, default=str(ROOT_DIR / "submission_bundle"))
    p_bun.add_argument("--skip-pytest", action="store_true")
    p_bun.set_defaults(func=cmd_bundle)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

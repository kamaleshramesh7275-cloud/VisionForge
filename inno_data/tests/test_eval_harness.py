"""Unit tests for diversity metrics, staircase, counterfactuals, invariance, axis traps, diagnostics, and Ollama."""

from __future__ import annotations

import json

import httpx

import vtf.families  # noqa: F401
from vtf.core.schema import DifficultyKnobs, QuestionSpec, TaskFamilyName
from vtf.eval.adapters import OllamaAdapter, create_adapter
from vtf.eval.axis_trap import evaluate_axis_traps, generate_axis_trap_pairs
from vtf.eval.counterfactual_eval import (
    evaluate_counterfactuals,
    generate_counterfactual_pairs,
    wilson_ci,
)
from vtf.eval.diagnostics import build_diagnostic_card
from vtf.eval.diversity import compute_diversity_report
from vtf.eval.gen_edit_eval import evaluate_generation_and_editing
from vtf.eval.heatmap import run_failure_heatmap
from vtf.eval.invariance import evaluate_invariance, generate_invariance_pairs
from vtf.eval.staircase import run_adaptive_staircase
from vtf.families.base import get_family
from vtf.verify.pipeline import generate_and_verify


def test_diversity_metrics_and_entropy() -> None:
    families: list[TaskFamilyName] = ["bar", "line", "pie", "clock", "geometry", "grid"]
    records = []
    pngs = []
    for idx, fname in enumerate(families):
        fam = get_family(fname)
        for d_idx, depth in enumerate(["lookup", "comparison", "arithmetic", "multi_hop"]):
            knobs = DifficultyKnobs(
                n_elements=5,
                min_value_gap=6.0,
                palette=["tab10", "viridis", "pastel"][(idx + d_idx) % 3],
                question_depth=depth,  # type: ignore[arg-type]
            )
            spec = fam.build_spec(seed=300 + idx * 10 + d_idx, knobs=knobs)
            rec, ren = generate_and_verify(spec, require_cv_ocr=False)
            records.append(rec)
            pngs.append(ren.png_bytes)

    report = compute_diversity_report(records, pngs)
    assert report["total_samples"] == 24
    assert report["phash_distance"]["mean_distance"] > 5.0
    assert report["template_entropy_bits"] > 3.0
    assert report["family_entropy_bits"] > 2.0


def test_adaptive_staircase_orders_strong_better_than_weak() -> None:
    strong = create_adapter("mock:strong")
    weak = create_adapter("mock:weak")
    res_strong = run_adaptive_staircase(strong, "bar", knob_name="min_value_gap", max_steps=12, base_seed=42)
    res_weak = run_adaptive_staircase(weak, "bar", knob_name="min_value_gap", max_steps=12, base_seed=42)

    assert len(res_strong.trials) >= 8
    assert len(res_weak.trials) >= 8
    assert res_strong.breaking_point <= res_weak.breaking_point + 1.5


def test_counterfactual_invariance_axistrap_diagnostics_and_heatmap() -> None:
    fams: list[TaskFamilyName] = ["bar", "pie", "clock", "grid"]
    cf_pairs = generate_counterfactual_pairs(fams, n_per_family=2, base_seed=77)
    inv_pairs = generate_invariance_pairs(fams, n_per_family=1, base_seed=177)
    trap_pairs = generate_axis_trap_pairs(n_per_family=2, base_seed=277)

    assert len(cf_pairs) == 8
    assert len(inv_pairs) == 4
    assert len(trap_pairs) == 4

    strong = create_adapter("mock:strong")
    weak = create_adapter("mock:weak")
    cf_s = evaluate_counterfactuals(strong, cf_pairs)
    cf_w = evaluate_counterfactuals(weak, cf_pairs)
    inv_s = evaluate_invariance(strong, inv_pairs)
    inv_w = evaluate_invariance(weak, inv_pairs)
    trap_s = evaluate_axis_traps(strong, trap_pairs)
    trap_w = evaluate_axis_traps(weak, trap_pairs)

    assert 0.0 <= cf_s.true_perception_score <= 1.0
    assert cf_s.true_perception_score >= cf_w.true_perception_score
    assert inv_s.invariance_score >= inv_w.invariance_score
    assert 0.0 <= trap_s.normal_accuracy <= 1.0
    assert 0.0 <= trap_w.truncated_accuracy <= 1.0

    diag_w = build_diagnostic_card(
        weak.model_name,
        cf_w,
        inv_w,
        trap_w,
        cf_specs={p.pair_id: p.original.spec for p, _, _ in cf_pairs},
    )
    assert diag_w.total_failures > 0
    assert sum(diag_w.counts.values()) == diag_w.total_failures

    hm = run_failure_heatmap(strong, ["bar", "clock", "grid"], samples_per_cell=2)
    assert len(hm.cells) == 12
    lo, hi = wilson_ci(8, 10)
    assert 0.4 < lo < 0.8 < hi < 1.0


def test_ollama_adapter_mock_transport() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "jcyhsiao/qwen3.5cloud:latest"
        assert len(body["messages"][0]["images"]) == 1
        return httpx.Response(
            200,
            json={
                "message": {"content": "42"},
                "prompt_eval_count": 120,
                "eval_count": 4,
            },
        )

    adapter = OllamaAdapter(
        model_name="jcyhsiao/qwen3.5cloud:latest",
        transport=httpx.MockTransport(handler),
    )
    q = QuestionSpec(
        question_id="q1",
        template_id="bar_lookup",
        depth="lookup",
        prompt="What is Alpha?",
        answer_type="number",
        gold_answer="42",
        numeric_value=42.0,
    )
    resp = adapter.query(b"fake-png-bytes", q)
    assert resp.provider == "ollama"
    assert resp.parsed_answer == "42"
    assert resp.input_tokens == 120


def test_closed_loop_generation_and_editing() -> None:
    strong = create_adapter("mock:strong")
    weak = create_adapter("mock:weak")
    rep_s = evaluate_generation_and_editing(strong)
    rep_w = evaluate_generation_and_editing(weak)
    assert rep_s.generation_pass_rate == 1.0
    assert rep_s.edit_pass_rate == 1.0
    assert rep_w.generation_pass_rate == 0.0

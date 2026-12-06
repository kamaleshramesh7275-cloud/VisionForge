"""Tests for dynamic model/run registry, CSV/JSON data ingestion, and background sweep runner."""

from __future__ import annotations

import pandas as pd

from vtf.core.data_source import (
    DomainTemplate,
    build_spec_from_dataframe,
    build_spec_from_domain,
    load_custom_domains,
    save_custom_domain,
)
from vtf.core.schema import DifficultyKnobs
from vtf.eval.registry import (
    ModelEntry,
    discover_models,
    discover_runs,
    ping_model_endpoint,
    remove_custom_model,
    save_custom_model,
)
from vtf.eval.runner import SweepConfig, execute_sweep_sync, read_sweep_progress
from vtf.verify.pipeline import generate_and_verify


def test_dynamic_csv_dataframe_to_verified_bar_and_pie(tmp_path) -> None:
    df = pd.DataFrame(
        {
            "Region": ["NAMER", "EMEA", "APAC", "LATAM"],
            "Throughput": [82.0, 64.0, 48.0, 26.0],
        }
    )
    knobs = DifficultyKnobs(n_elements=4, min_value_gap=10.0, question_depth="comparison")
    bar_spec = build_spec_from_dataframe(df, "bar", "Regional Throughput", "Region", ["Throughput"], knobs)
    rec_bar, _ = generate_and_verify(bar_spec, require_cv_ocr=True)
    assert rec_bar.verification.passed is True
    assert bar_spec.question.gold_answer == "NAMER"

    pie_spec = build_spec_from_dataframe(df, "pie", "Regional Share (%)", "Region", ["Throughput"], knobs)
    rec_pie, _ = generate_and_verify(pie_spec, require_cv_ocr=True)
    assert rec_pie.verification.passed is True
    assert pie_spec.question.gold_answer == "NAMER"


def test_custom_domain_persistence_and_spec_build(tmp_path) -> None:
    dom = DomainTemplate(
        name="finops_test",
        title="Cloud FinOps Spend ($k)",
        unit="$k",
        labels=["Compute", "Storage", "Egress", "GPU", "Support"],
    )
    save_custom_domain(dom, artifacts_dir=tmp_path)
    loaded = load_custom_domains(artifacts_dir=tmp_path)
    assert len(loaded) == 1 and loaded[0].name == "finops_test"

    spec = build_spec_from_domain(loaded[0], "bar", DifficultyKnobs(n_elements=4, min_value_gap=10.0))
    rec, _ = generate_and_verify(spec, require_cv_ocr=True)
    assert rec.verification.passed is True
    assert spec.title == "Cloud FinOps Spend ($k)"


def test_dynamic_model_registry_and_ping(tmp_path) -> None:
    custom = ModelEntry(spec="openai:gpt-4o", provider="openai", display_name="openai:gpt-4o", status="custom")
    save_custom_model(custom, artifacts_dir=tmp_path)
    models = discover_models(artifacts_dir=tmp_path)
    assert any(m.spec == "openai:gpt-4o" for m in models)

    mock_entry = next(m for m in models if m.spec == "mock:strong")
    ok, _msg, _ms = ping_model_endpoint(mock_entry)
    assert ok is True

    remove_custom_model("openai:gpt-4o", artifacts_dir=tmp_path)
    assert not any(m.spec == "openai:gpt-4o" and m.status == "custom" for m in discover_models(artifacts_dir=tmp_path))


def test_sweep_runner_and_run_discovery(tmp_path) -> None:
    cfg = SweepConfig(
        run_name="unit_sweep",
        models=["mock:strong"],
        families=["bar", "pie"],
        staircase_steps=5,
        cf_per_family=1,
        inv_per_family=1,
        heatmap_samples=1,
        generate_count=4,
    )
    run_dir = execute_sweep_sync(cfg, artifacts_dir=tmp_path)
    prog = read_sweep_progress(run_dir)
    assert prog is not None and prog["status"] == "completed" and prog["percent"] == 100.0

    runs = discover_runs(artifacts_dir=tmp_path)
    assert len(runs) == 1
    assert runs[0].run_id == "runs/unit_sweep"
    assert runs[0].models == ["mock-strong"]
    assert runs[0].sample_count >= 1

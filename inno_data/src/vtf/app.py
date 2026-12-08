"""Visual Task Factory — Dynamic Multimodal Evaluation & Observability Workbench."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

import vtf.families  # noqa: F401
from vtf.config import DEFAULT_ARTIFACTS_DIR
from vtf.core.data_source import (
    DomainTemplate,
    build_spec_from_dataframe,
    build_spec_from_domain,
    load_custom_domains,
    save_custom_domain,
)
from vtf.core.schema import FONT_FAMILIES, PALETTE_NAMES, DifficultyKnobs, TaskFamilyName
from vtf.eval.adapters import create_adapter
from vtf.eval.counterfactual_eval import wilson_ci
from vtf.eval.registry import (
    ModelEntry,
    RunInfo,
    discover_models,
    discover_runs,
    ping_model_endpoint,
    remove_custom_model,
    save_custom_model,
)
from vtf.eval.runner import (
    SweepConfig,
    list_recent_jobs,
    start_background_sweep,
)
from vtf.families.base import get_family, list_families
from vtf.ui_components import (
    ACCENT_AMBER,
    ACCENT_BLUE,
    ACCENT_EMERALD,
    ACCENT_RED,
    CUSTOM_CSS,
    kpi_card_html,
    plot_capability_radar,
    plot_coverage_treemap,
    plot_disagreement_matrix,
    plot_failure_heatmap,
    plot_failure_taxonomy,
    plot_staircase_trajectory,
)
from vtf.verify.cv_ocr import tesseract_available
from vtf.verify.pipeline import answers_agree, generate_and_verify, verify_sample

st.set_page_config(
    page_title="Visual Task Factory · Dynamic Eval Workbench",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

SCENARIO_PRESETS: dict[str, dict[str, Any]] = {
    "Custom Parameters": {},
    "Cloud Throughput (Truncated Axis Trap)": {
        "family": "bar", "seed": 107, "depth": "comparison", "n_elements": 6,
        "min_value_gap": 6.0, "clutter": 0.3, "distractors": 1, "axis_mode": "truncated",
    },
    "Multi-Series Latency Telemetry": {
        "family": "line", "seed": 214, "depth": "multi_hop", "n_elements": 7,
        "min_value_gap": 8.0, "clutter": 0.4, "distractors": 2, "axis_mode": "normal",
    },
    "Enterprise Invoice OCR": {
        "family": "ocr_doc", "seed": 308, "depth": "arithmetic", "n_elements": 6,
        "min_value_gap": 10.0, "clutter": 0.2, "distractors": 0, "axis_mode": "normal",
    },
    "Production Cluster Incident": {
        "family": "ui_debug", "seed": 412, "depth": "multi_hop", "n_elements": 5,
        "min_value_gap": 8.0, "clutter": 0.2, "distractors": 0, "axis_mode": "normal",
    },
    "Microservice Dependency DAG": {
        "family": "graph", "seed": 521, "depth": "arithmetic", "n_elements": 7,
        "min_value_gap": 8.0, "clutter": 0.4, "distractors": 2, "axis_mode": "normal",
    },
}


def _format_leaderboard_df(
    models_dict: dict[str, Any],
    min_tp_sla: float = 60.0,
    max_trap_sla: float = 20.0,
) -> pd.DataFrame:
    rows = []
    for m_name, m_data in models_dict.items():
        cf = m_data.get("counterfactuals", {})
        inv = m_data.get("invariance", {})
        trap = m_data.get("axis_traps", {})
        gen_ed = m_data.get("gen_edit", {})
        diag = m_data.get("diagnostic_card", {})
        hm = m_data.get("heatmap", {})

        tp_pct = round(100.0 * float(cf.get("true_perception_score", 0.0)), 1)
        trap_pct = round(100.0 * float(trap.get("axis_trap_drop", 0.0)), 1)
        sla_ok = tp_pct >= min_tp_sla and trap_pct <= max_trap_sla

        rows.append(
            {
                "Model": m_name,
                "SLA": "PASS" if sla_ok else "FAIL",
                "Breaking Gap": m_data.get("staircase_min_value_gap", {}).get("breaking_point"),
                "Raw Acc (%)": round(100.0 * float(cf.get("raw_accuracy", 0.0)), 1),
                "True-Perception (%)": tp_pct,
                "Invariance (%)": round(100.0 * float(inv.get("invariance_score", 0.0)), 1),
                "Axis-Trap Drop (%)": trap_pct,
                "Heatmap Acc (%)": round(100.0 * float(hm.get("overall_accuracy", 0.0)), 1),
                "Gen Pass (%)": round(100.0 * float(gen_ed.get("generation_pass_rate", 0.0)), 1),
                "Edit Pass (%)": round(100.0 * float(gen_ed.get("edit_pass_rate", 0.0)), 1),
                "Dominant Failure": diag.get("dominant_failure_mode") or "none",
            }
        )
    return pd.DataFrame(rows)


def _extract_probe_rows(models_dict: dict[str, Any], model_a: str, model_b: str) -> pd.DataFrame:
    ma = models_dict.get(model_a, {})
    mb = models_dict.get(model_b, {})
    rows: list[dict[str, Any]] = []

    def _index(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        return {it["pair_id"]: it for it in items}

    cf_a, cf_b = _index(ma.get("counterfactuals", {}).get("items", [])), _index(mb.get("counterfactuals", {}).get("items", []))
    for pid, ia in cf_a.items():
        ib = cf_b.get(pid)
        if not ib:
            continue
        rows.append(
            {
                "pair_id": pid, "probe": "Counterfactual", "family": ia["family"],
                "detail": ia.get("edit_description", ""),
                "gold": f"{ia['orig_gold']} -> {ia['cf_gold']}",
                "pred_a": f"{ia['orig_pred']} -> {ia['cf_pred']}",
                "pred_b": f"{ib['orig_pred']} -> {ib['cf_pred']}",
                "pass_a": bool(ia["both_correct"]), "pass_b": bool(ib["both_correct"]),
            }
        )

    inv_a, inv_b = _index(ma.get("invariance", {}).get("items", [])), _index(mb.get("invariance", {}).get("items", []))
    for pid, ia in inv_a.items():
        ib = inv_b.get(pid)
        if not ib:
            continue
        rows.append(
            {
                "pair_id": pid, "probe": "Invariance", "family": ia["family"],
                "detail": ia.get("skin_description", ""), "gold": ia["gold_answer"],
                "pred_a": f"{ia['base_pred']} / {ia['reskinned_pred']}",
                "pred_b": f"{ib['base_pred']} / {ib['reskinned_pred']}",
                "pass_a": bool(ia["invariant_correct"]), "pass_b": bool(ib["invariant_correct"]),
            }
        )

    tr_a, tr_b = _index(ma.get("axis_traps", {}).get("items", [])), _index(mb.get("axis_traps", {}).get("items", []))
    for pid, ia in tr_a.items():
        ib = tr_b.get(pid)
        if not ib:
            continue
        rows.append(
            {
                "pair_id": pid, "probe": "Axis-Trap", "family": ia["family"],
                "detail": "Zero-based vs truncated axis", "gold": ia["gold_answer"],
                "pred_a": f"{ia['normal_pred']} / {ia['truncated_pred']}",
                "pred_b": f"{ib['normal_pred']} / {ib['truncated_pred']}",
                "pass_a": bool(ia["both_correct"]), "pass_b": bool(ib["both_correct"]),
            }
        )
    return pd.DataFrame(rows)


def _filter_diversity(div_data: dict[str, Any], sel_fams: list[str], sel_depths: list[str]) -> dict[str, Any]:
    if not div_data:
        return {}
    fam_cov = div_data.get("knob_coverage", {}).get("family_x_depth", {})
    filtered_cov: dict[str, dict[str, int]] = {}
    for fam, dmap in fam_cov.items():
        if sel_fams and fam not in sel_fams:
            continue
        filtered_cov[fam] = {d: c for d, c in dmap.items() if not sel_depths or d in sel_depths}
    out = dict(div_data)
    out["knob_coverage"] = dict(div_data.get("knob_coverage", {}))
    out["knob_coverage"]["family_x_depth"] = filtered_cov
    return out


# --- Dynamic Discovery ---
discovered_runs: list[RunInfo] = discover_runs(DEFAULT_ARTIFACTS_DIR)
eval_runs = [r for r in discovered_runs if r.eval_report_path]
bench_runs = [r for r in discovered_runs if r.dataset_path]
model_entries: list[ModelEntry] = discover_models(DEFAULT_ARTIFACTS_DIR)
available_model_options = [m.spec for m in model_entries]


@st.fragment(run_every=2.0)
def _render_live_jobs_banner() -> None:
    jobs = list_recent_jobs(DEFAULT_ARTIFACTS_DIR)
    running = [j for j in jobs if j.get("status") == "running"]
    if running:
        j = running[0]
        st.info(f"Background Sweep `{j['run_name']}` running ({j['percent']}%) — {j['stage']}")
        st.progress(min(1.0, float(j.get("percent", 0.0)) / 100.0))


# --- Sidebar ---
with st.sidebar:
    st.markdown("#### DYNAMIC RUN MANAGER")
    if eval_runs:
        run_labels = [f"{r.run_id} ({len(r.models)} models)" for r in eval_runs]
        sel_run_idx = st.selectbox("Active Eval Run", range(len(eval_runs)), format_func=lambda i: run_labels[i])
        active_run: RunInfo | None = eval_runs[sel_run_idx]
    else:
        active_run = None
        st.caption("No eval runs discovered yet.")

    if bench_runs:
        b_labels = [f"{r.run_id} ({r.sample_count} samples)" for r in bench_runs]
        sel_b_idx = st.selectbox("Active Dataset", range(len(bench_runs)), format_func=lambda i: b_labels[i])
        active_bench: RunInfo | None = bench_runs[sel_b_idx]
    else:
        active_bench = None

    st.divider()
    st.markdown("#### DYNAMIC SLA THRESHOLDS")
    min_tp_sla = st.slider("Min True-Perception (%)", 0, 100, 60, 5)
    max_trap_sla = st.slider("Max Axis-Trap Drop (%)", 0, 100, 20, 5)

    st.divider()
    st.markdown("#### ENVIRONMENT")
    ready_cnt = sum(1 for m in model_entries if m.status in ("ready", "local", "custom"))
    st.caption(f"Ready Models: **{ready_cnt} / {len(model_entries)}**")
    st.caption(f"OCR Engine: **{'Tesseract Active' if tesseract_available() else 'SVG-Primary'}**")
    if st.button("Quick Sweep (60 Samples, 3 Models)", use_container_width=True):
        cfg = SweepConfig(generate_count=60)
        start_background_sweep(cfg, DEFAULT_ARTIFACTS_DIR)
        st.toast(f"Launched background sweep: {cfg.run_name}")
        st.rerun()

# --- Header ---
dot_cls = "vtf-dot-ok" if active_run else "vtf-dot-warn"
pill_text = (
    f"Run: {active_run.run_id} · {active_bench.sample_count if active_bench else 0} Samples"
    if active_run
    else "No Active Run"
)
st.markdown(
    f"""
<div class="vtf-header">
  <div>
    <div class="vtf-header-title">Visual Task Factory</div>
    <div class="vtf-header-sub">Dynamic Multimodal Evaluation, Data Synthesis &amp; Ground-Truth Workbench</div>
  </div>
  <div class="vtf-pill"><span class="{dot_cls}"></span> {pill_text}</div>
</div>
""",
    unsafe_allow_html=True,
)

_render_live_jobs_banner()

# --- Top Segmented Navigation ---
NAV_PAGES = [
    "Executive Overview",
    "Live Sweep & Model Hub",
    "Head-to-Head Diff",
    "Factory & Data Studio",
    "Model Diagnostics",
    "Ground-Truth & Audit",
]
page = st.segmented_control("Workspace", NAV_PAGES, default=NAV_PAGES[0], label_visibility="collapsed")
if not page:
    page = NAV_PAGES[0]


# ==============================================================================
# 1. EXECUTIVE OVERVIEW (WITH CROSS-FILTERS & RUN COMPARISON)
# ==============================================================================
if page == "Executive Overview":
    rep_data = json.loads(Path(active_run.eval_report_path).read_text(encoding="utf-8")) if (active_run and active_run.eval_report_path) else {}
    div_data = json.loads(Path(active_bench.diversity_path).read_text(encoding="utf-8")) if (active_bench and active_bench.diversity_path) else {}
    models_map = rep_data.get("models", {})

    if not models_map and not div_data:
        st.info("No evaluation runs found in `artifacts_out/`. Click below to initialize a 60-sample verified benchmark and 3-model evaluation.")
        if st.button("Initialize Demo Data (60 Samples & 3-Model Eval)", type="primary"):
            cfg = SweepConfig(generate_count=60)
            start_background_sweep(cfg, DEFAULT_ARTIFACTS_DIR)
            st.toast(f"Launched background sweep: {cfg.run_name}")
            st.rerun()
        st.stop()

    # Global Cross-Filter Bar
    cf1, cf2, cf3 = st.columns([1.2, 1.2, 1.0])
    sel_fams = cf1.multiselect("Cross-Filter Families", list_families(), default=[])
    sel_depths = cf2.multiselect("Cross-Filter Reasoning Depths", ["lookup", "comparison", "arithmetic", "multi_hop"], default=[])
    primary_name = cf3.selectbox("Focus Model", list(models_map.keys()), index=0) if models_map else None
    primary = models_map.get(primary_name, {}) if primary_name else {}

    # Top KPI Strip
    k1, k2, k3, k4 = st.columns(4)
    if div_data:
        pass_pct = 100.0 * (1.0 - float(div_data.get("rejection_rate", 0.0)))
        ver_str = f"{pass_pct:.1f}%"
        ver_sub = f"{div_data.get('verified_passed', 0)} / {div_data.get('total_generated', 0)} passed · pHash {div_data.get('phash_distance', {}).get('mean_distance', 0.0):.1f}"
    else:
        ver_str, ver_sub = "—", "No dataset"

    if "counterfactuals" in primary:
        cf = primary["counterfactuals"]
        items = [it for it in cf.get("items", []) if not sel_fams or it["family"] in sel_fams]
        if items:
            tp_score = sum(1 for it in items if it["both_correct"]) / len(items)
            ci = wilson_ci(sum(1 for it in items if it["both_correct"]), len(items))
        else:
            tp_score = float(cf["true_perception_score"])
            ci = tuple(cf.get("true_perception_ci", [0.0, 0.0]))  # type: ignore[assignment]
        tp_str = f"{100.0 * tp_score:.1f}%"
        tp_sub = f"95% CI [{ci[0]:.3f}, {ci[1]:.3f}] · n={len(items) or cf.get('n_pairs', 0)} pairs"
    else:
        tp_str, tp_sub = "—", "No counterfactuals"

    if "invariance" in primary:
        inv = primary["invariance"]
        inv_items = [it for it in inv.get("items", []) if not sel_fams or it["family"] in sel_fams]
        inv_score = (sum(1 for it in inv_items if it["invariant_correct"]) / len(inv_items)) if inv_items else float(inv["invariance_score"])
        inv_str = f"{100.0 * inv_score:.1f}%"
        inv_sub = f"Skin-flip rate: {100.0 * float(inv.get('skin_flip_rate', 0.0)):.1f}%"
    else:
        inv_str, inv_sub = "—", "No invariance"

    if "staircase_min_value_gap" in primary:
        sc = primary["staircase_min_value_gap"]
        bp_str = f"{sc['breaking_point']}"
        bp_sub = f"95% CI [{sc['ci_low']}, {sc['ci_high']}] · {len(sc.get('trials', []))} trials"
    else:
        bp_str, bp_sub = "—", "No staircase"

    k1.markdown(kpi_card_html("Dual-Path Verification Rate", ver_str, ver_sub, ACCENT_EMERALD), unsafe_allow_html=True)
    k2.markdown(kpi_card_html("True-Perception Score", tp_str, tp_sub, ACCENT_BLUE), unsafe_allow_html=True)
    k3.markdown(kpi_card_html("Visual Invariance", inv_str, inv_sub, ACCENT_EMERALD), unsafe_allow_html=True)
    k4.markdown(kpi_card_html("Breaking-Point Gap", bp_str, bp_sub, ACCENT_AMBER), unsafe_allow_html=True)

    c_radar, c_stair = st.columns([1.05, 1.15])
    with c_radar:
        if models_map:
            st.plotly_chart(plot_capability_radar(models_map), use_container_width=True)
    with c_stair:
        if primary_name:
            st.plotly_chart(plot_staircase_trajectory(primary.get("staircase_min_value_gap", {}), primary_name), use_container_width=True)

    c_tree, c_tbl = st.columns([1.0, 1.2])
    with c_tree:
        if div_data:
            st.plotly_chart(plot_coverage_treemap(_filter_diversity(div_data, sel_fams, sel_depths)), use_container_width=True)
    with c_tbl:
        if models_map:
            st.markdown('<div class="vtf-panel"><div class="vtf-panel-hdr">Dynamic SLA Leaderboard</div>', unsafe_allow_html=True)
            df_lb = _format_leaderboard_df(models_map, min_tp_sla=float(min_tp_sla), max_trap_sla=float(max_trap_sla))
            st.dataframe(
                df_lb,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Raw Acc (%)": st.column_config.ProgressColumn("Raw Acc (%)", min_value=0, max_value=100, format="%.1f%%"),
                    "True-Perception (%)": st.column_config.ProgressColumn("True-Perception (%)", min_value=0, max_value=100, format="%.1f%%"),
                },
            )
            st.markdown("</div>", unsafe_allow_html=True)

    if len(eval_runs) >= 2:
        with st.expander("Run-vs-Run Regression Comparison"):
            cmp_labels = [r.run_id for r in eval_runs]
            rc1, rc2 = st.columns(2)
            r_a = eval_runs[rc1.selectbox("Baseline Run", range(len(eval_runs)), format_func=lambda i: cmp_labels[i], index=1)]
            r_b = eval_runs[rc2.selectbox("Target Run", range(len(eval_runs)), format_func=lambda i: cmp_labels[i], index=0)]
            if r_a.eval_report_path and r_b.eval_report_path:
                da = json.loads(Path(r_a.eval_report_path).read_text(encoding="utf-8")).get("models", {})
                db = json.loads(Path(r_b.eval_report_path).read_text(encoding="utf-8")).get("models", {})
                shared = sorted(set(da.keys()) & set(db.keys()))
                if shared:
                    cmp_rows = [
                        {
                            "Model": m,
                            f"{r_a.run_id} True-Perc (%)": round(100.0 * da[m]["counterfactuals"]["true_perception_score"], 1),
                            f"{r_b.run_id} True-Perc (%)": round(100.0 * db[m]["counterfactuals"]["true_perception_score"], 1),
                            "Delta (%)": round(100.0 * (db[m]["counterfactuals"]["true_perception_score"] - da[m]["counterfactuals"]["true_perception_score"]), 1),
                        }
                        for m in shared
                    ]
                    st.dataframe(pd.DataFrame(cmp_rows), use_container_width=True, hide_index=True)


# ==============================================================================
# 2. LIVE SWEEP & MODEL HUB
# ==============================================================================
elif page == "Live Sweep & Model Hub":
    sw_col, mod_col = st.columns([1.15, 1.0])

    with sw_col:
        st.markdown('<div class="vtf-panel"><div class="vtf-panel-hdr">Streaming Background Sweep Composer</div>', unsafe_allow_html=True)
        default_rname = f"sweep_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        run_name = st.text_input("Run Name", value=default_rname)
        sw_models = st.multiselect("Models to Evaluate", available_model_options, default=["mock:strong", "mock:medium", "mock:weak"])
        sw_fams = st.multiselect("Task Families", list_families(), default=["bar", "line", "pie", "clock", "geometry", "grid", "graph", "detection", "ui_debug", "moderation"])
        c_s1, c_s2, c_s3 = st.columns(3)
        sc_knob = c_s1.selectbox("Staircase Knob", ["min_value_gap", "n_elements", "clutter_level"])
        sc_steps = c_s2.number_input("Staircase Steps", min_value=4, max_value=24, value=12)
        gen_cnt = c_s3.number_input("Dataset Samples", min_value=0, max_value=300, value=60, step=12)

        c_s4, c_s5, c_s6 = st.columns(3)
        cf_n = c_s4.number_input("CF Pairs / Family", min_value=1, max_value=6, value=2)
        inv_n = c_s5.number_input("Invariance / Family", min_value=1, max_value=5, value=1)
        hm_n = c_s6.number_input("Heatmap / Cell", min_value=1, max_value=5, value=2)

        if st.button("Launch Streaming Background Sweep", type="primary", use_container_width=True) and sw_models and sw_fams:
            cfg = SweepConfig(
                run_name=run_name.strip() or default_rname,
                models=sw_models,
                families=sw_fams,  # type: ignore[arg-type]
                staircase_knob=sc_knob,  # type: ignore[arg-type]
                staircase_steps=int(sc_steps),
                cf_per_family=int(cf_n),
                inv_per_family=int(inv_n),
                heatmap_samples=int(hm_n),
                generate_count=int(gen_cnt),
            )
            start_background_sweep(cfg, DEFAULT_ARTIFACTS_DIR)
            st.success(f"Background sweep `{cfg.run_name}` started. Results will auto-appear in Dynamic Run Manager.")
            st.rerun()

        jobs = list_recent_jobs(DEFAULT_ARTIFACTS_DIR)
        if jobs:
            st.markdown("#### Recent Sweep Jobs")
            st.dataframe(
                pd.DataFrame([
                    {"Run": j["run_name"], "Status": j["status"], "Progress (%)": j["percent"], "Stage": j["stage"]}
                    for j in jobs[:8]
                ]),
                use_container_width=True,
                hide_index=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with mod_col:
        st.markdown('<div class="vtf-panel"><div class="vtf-panel-hdr">Dynamic Model Registry &amp; Endpoint Ping</div>', unsafe_allow_html=True)
        if st.button("Ping All Registered Endpoints", use_container_width=True):
            ping_rows = []
            for entry in model_entries:
                ok, msg, ms = ping_model_endpoint(entry)
                ping_rows.append({"Spec": entry.spec, "Provider": entry.provider, "Status": "ONLINE" if ok else "OFFLINE", "Detail": msg, "Ping (ms)": ms})
            st.dataframe(pd.DataFrame(ping_rows), use_container_width=True, hide_index=True)
        else:
            st.dataframe(
                pd.DataFrame([{"Spec": m.spec, "Provider": m.provider, "Status": m.status} for m in model_entries]),
                use_container_width=True,
                hide_index=True,
            )

        with st.expander("Register Custom Model Endpoint"):
            new_prov = st.selectbox("Provider", ["ollama", "gemini", "openai", "anthropic", "groq"])
            new_model = st.text_input("Model Name / Tag", placeholder="e.g. qwen2.5vl:7b or gpt-4o")
            new_url = st.text_input("Base URL (optional)", placeholder="http://127.0.0.1:11434")
            if st.button("Save Model to Registry") and new_model.strip():
                spec_str = f"{new_prov}:{new_model.strip()}"
                save_custom_model(
                    ModelEntry(spec=spec_str, provider=new_prov, display_name=spec_str, status="custom", base_url=new_url.strip() or None),
                    DEFAULT_ARTIFACTS_DIR,
                )
                st.success(f"Registered `{spec_str}`")
                st.rerun()
            custom_specs = [m.spec for m in model_entries if m.status == "custom"]
            if custom_specs:
                del_spec = st.selectbox("Remove Custom Model", custom_specs)
                if st.button("Remove Selected"):
                    remove_custom_model(del_spec, DEFAULT_ARTIFACTS_DIR)
                    st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)


# ==============================================================================
# 3. HEAD-TO-HEAD MODEL DIFF
# ==============================================================================
elif page == "Head-to-Head Diff":
    rep_data = json.loads(Path(active_run.eval_report_path).read_text(encoding="utf-8")) if (active_run and active_run.eval_report_path) else {}
    models_map = rep_data.get("models", {})
    if len(models_map) < 2:
        st.info("Head-to-Head Diff requires an evaluation run with at least 2 models.")
        st.stop()

    m_names = list(models_map.keys())
    c1, c2, c3 = st.columns(3)
    model_a = c1.selectbox("Model A (Baseline)", m_names, index=0)
    model_b = c2.selectbox("Model B (Challenger)", m_names, index=min(1, len(m_names) - 1))
    outcome_filter = c3.selectbox("Filter Probe Outcome", ["All Probes", "Disagreements Only", "Only Model A Passed", "Only Model B Passed", "Both Failed"])

    df_diff = _extract_probe_rows(models_map, model_a, model_b)
    if df_diff.empty:
        st.warning("No overlapping probe items found.")
        st.stop()

    both_ok = int((df_diff["pass_a"] & df_diff["pass_b"]).sum())
    only_a = int((df_diff["pass_a"] & ~df_diff["pass_b"]).sum())
    only_b = int((~df_diff["pass_a"] & df_diff["pass_b"]).sum())
    both_fail = int((~df_diff["pass_a"] & ~df_diff["pass_b"]).sum())

    m_left, m_right = st.columns([1.0, 1.3])
    with m_left:
        st.plotly_chart(plot_disagreement_matrix(both_ok, only_a, only_b, both_fail, model_a, model_b), use_container_width=True)
    with m_right:
        if outcome_filter == "Disagreements Only":
            view_df = df_diff[df_diff["pass_a"] != df_diff["pass_b"]]
        elif outcome_filter == "Only Model A Passed":
            view_df = df_diff[df_diff["pass_a"] & ~df_diff["pass_b"]]
        elif outcome_filter == "Only Model B Passed":
            view_df = df_diff[~df_diff["pass_a"] & df_diff["pass_b"]]
        elif outcome_filter == "Both Failed":
            view_df = df_diff[~df_diff["pass_a"] & ~df_diff["pass_b"]]
        else:
            view_df = df_diff
        st.dataframe(view_df, use_container_width=True, hide_index=True, height=260)

    if not view_df.empty:
        st.markdown("#### Pairwise Visual Forensics")
        pair_imgs = rep_data.get("pair_images", {})
        sel_pid = st.selectbox("Inspect Probe Pair", view_df["pair_id"].tolist())
        row_sel = view_df[view_df["pair_id"] == sel_pid].iloc[0]
        st.markdown(
            f"**Probe:** `{row_sel['probe']}` · **Family:** `{row_sel['family']}` · **Edit:** {row_sel['detail']}  \n"
            f"**Gold:** `{row_sel['gold']}` · **{model_a}:** `{row_sel['pred_a']}` ({'PASS' if row_sel['pass_a'] else 'FAIL'}) · "
            f"**{model_b}:** `{row_sel['pred_b']}` ({'PASS' if row_sel['pass_b'] else 'FAIL'})"
        )
        imgs = pair_imgs.get(sel_pid)
        if imgs and Path(imgs["a"]).exists() and Path(imgs["b"]).exists():
            i1, i2 = st.columns(2)
            i1.image(imgs["a"], caption="Variant A")
            i2.image(imgs["b"], caption="Variant B")


# ==============================================================================
# 4. FACTORY & DATA STUDIO (DYNAMIC CSV/JSON + DOMAINS + LIVE INFERENCE)
# ==============================================================================
elif page == "Factory & Data Studio":
    c_ctrl, c_view = st.columns([1.0, 2.0])
    with c_ctrl:
        st.markdown('<div class="vtf-panel"><div class="vtf-panel-hdr">Dynamic Data &amp; Spec Controls</div>', unsafe_allow_html=True)
        data_mode = st.radio("Data Source", ["Procedural (12 Families)", "Upload CSV / JSON", "Custom Domain"], horizontal=False)

        seed = st.number_input("Seed", min_value=0, max_value=100000, value=42, step=1)
        depths = ["lookup", "comparison", "arithmetic", "multi_hop"]
        depth = st.selectbox("Reasoning Depth", depths, index=0)
        n_elements = st.slider("Elements", min_value=3, max_value=10, value=5)
        min_gap = st.slider("Min Value Gap", min_value=2.0, max_value=20.0, value=8.0, step=0.5)
        clutter = st.slider("Clutter Level", min_value=0.0, max_value=1.0, value=0.2, step=0.1)
        distractors = st.slider("Distractors", min_value=0, max_value=4, value=1)
        font_family = st.selectbox("Font Family", FONT_FAMILIES, index=0)
        palette = st.selectbox("Color Palette", PALETTE_NAMES, index=0)
        rotation = st.slider("Rotation (deg)", min_value=0.0, max_value=45.0, value=0.0, step=5.0)
        legend_pos = st.selectbox("Legend Position", ["top", "right", "bottom", "inside", "none"], index=0)
        axis_mode = st.selectbox("Axis Mode", ["normal", "truncated", "log", "dual"], index=0)

        knobs = DifficultyKnobs(
            n_elements=int(n_elements), min_value_gap=float(min_gap), clutter_level=float(clutter),
            n_distractors=int(distractors), font_family=str(font_family), palette=str(palette),
            rotation_deg=float(rotation), legend_pos=legend_pos,  # type: ignore[arg-type]
            axis_mode=axis_mode, question_depth=depth,  # type: ignore[arg-type]
        )

        spec = None
        if data_mode == "Procedural (12 Families)":
            preset_name = st.selectbox("Scenario Preset", list(SCENARIO_PRESETS.keys()), index=0)
            p_cfg = SCENARIO_PRESETS[preset_name]
            fams_all = list_families()
            fam_default = fams_all.index(p_cfg["family"]) if "family" in p_cfg and p_cfg["family"] in fams_all else 0
            family_name: TaskFamilyName = st.selectbox("Task Family", fams_all, index=fam_default)  # type: ignore[assignment]
            spec = get_family(family_name).build_spec(seed=int(seed), knobs=knobs)

        elif data_mode == "Upload CSV / JSON":
            up = st.file_uploader("Upload CSV or JSON", type=["csv", "json"])
            target_fam = st.selectbox("Target Visual Family", ["bar", "line", "pie", "table"])
            if up is not None:
                df_up = pd.read_csv(up) if up.name.endswith(".csv") else pd.read_json(up)
                lbl_col = st.selectbox("Label Column", df_up.columns.tolist(), index=0)
                num_cols = [c for c in df_up.columns if c != lbl_col]
                val_cols = st.multiselect("Value Columns", num_cols, default=num_cols[:1])
                chart_title = st.text_input("Chart Title", value=Path(up.name).stem.replace("_", " ").title())
                if val_cols:
                    spec = build_spec_from_dataframe(df_up, target_fam, chart_title, lbl_col, val_cols, knobs, seed=int(seed))  # type: ignore[arg-type]
            if spec is None:
                st.info("Upload a CSV/JSON file above to synthesize a verified task from your own data.")
                family_name = target_fam  # type: ignore[assignment]
                spec = get_family(family_name).build_spec(seed=int(seed), knobs=knobs)

        else:  # Custom Domain
            domains = load_custom_domains(DEFAULT_ARTIFACTS_DIR)
            with st.expander("Create / Save New Domain"):
                d_name = st.text_input("Domain ID", value="fin_ops")
                d_title = st.text_input("Chart Title", value="Q4 FinOps Cost Breakdown ($k)")
                d_unit = st.text_input("Unit", value="$k")
                d_labels = st.text_input("Comma-separated Labels", value="Compute,Storage,Egress,GPU,Support,Database")
                if st.button("Save Domain Template"):
                    lbls = [x.strip() for x in d_labels.split(",") if x.strip()]
                    if len(lbls) >= 3:
                        save_custom_domain(DomainTemplate(name=d_name, title=d_title, unit=d_unit, labels=lbls), DEFAULT_ARTIFACTS_DIR)
                        st.success(f"Saved domain `{d_name}`")
                        st.rerun()
            target_fam = st.selectbox("Visual Family", ["bar", "line", "pie", "table"])
            family_name = target_fam  # type: ignore[assignment]
            if domains:
                sel_dom = st.selectbox("Select Saved Domain", domains, format_func=lambda d: f"{d.name} — {d.title}")
                spec = build_spec_from_domain(sel_dom, target_fam, knobs, seed=int(seed))  # type: ignore[arg-type]
            else:
                spec = get_family(family_name).build_spec(seed=int(seed), knobs=knobs)
        st.markdown("</div>", unsafe_allow_html=True)

    require_ocr = spec.family not in ("table", "ocr_doc") or tesseract_available()
    rec, ren = generate_and_verify(spec, require_cv_ocr=require_ocr)

    with c_view:
        st.image(ren.png_bytes, caption=f"{spec.family.upper()} · {spec.title} · SHA-256 {rec.png_sha256[:16]}")
        st.markdown(f"**Prompt ({spec.question.depth}):** {spec.question.prompt}")

        v1, v2, v3 = st.columns(3)
        v1.metric("Path A · Gold", spec.question.gold_answer)
        v2.metric("Path B1 · SVG DOM", rec.verification.svg_answer or "N/A")
        v3.metric("Path B2 · OpenCV/OCR", rec.verification.cv_ocr_answer or "N/A")

        if rec.verification.passed:
            st.success("Dual-Path Verification Passed")
        else:
            st.error(f"Verification Rejected: {rec.verification.rejection_reason}")

        st.markdown('<div class="vtf-panel"><div class="vtf-panel-hdr">Live Single-Sample Model Probe</div>', unsafe_allow_html=True)
        probe_models = st.multiselect("Select Adapters to Query Live", available_model_options, default=["mock:strong", "mock:weak"])
        if st.button("Run Live Inference on This Image", type="primary") and probe_models:
            inf_rows = []
            for m_opt in probe_models:
                client = create_adapter(m_opt)
                t0 = time.perf_counter()
                resp = client.query(ren.png_bytes, spec.question)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                ok = answers_agree(resp.parsed_answer, spec.question.gold_answer, spec.question.answer_type, spec.question.tolerance)
                inf_rows.append(
                    {
                        "Model": client.model_name, "Predicted": resp.parsed_answer,
                        "Gold": spec.question.gold_answer, "Verdict": "PASS" if ok else "FAIL",
                        "Latency (ms)": round(dt_ms, 1), "Raw Output": resp.raw_text[:140],
                    }
                )
            st.dataframe(pd.DataFrame(inf_rows), use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

        dl1, dl2, dl3 = st.columns(3)
        dl1.download_button("Download PNG", data=ren.png_bytes, file_name=f"{rec.sample_id}.png", mime="image/png", use_container_width=True)
        dl2.download_button("Download SVG", data=ren.svg_text, file_name=f"{rec.sample_id}.svg", mime="image/svg+xml", use_container_width=True)
        dl3.download_button("Download Spec JSON", data=spec.model_dump_json(indent=2), file_name=f"{rec.sample_id}.json", mime="application/json", use_container_width=True)

        with st.expander("3-Way Ground-Truth Measurements & Scene Spec JSON"):
            st.json({"spec": spec.model_dump(mode="json"), "verification": rec.verification.model_dump(mode="json")})


# ==============================================================================
# 5. MODEL DIAGNOSTICS
# ==============================================================================
elif page == "Model Diagnostics":
    if not active_run or not active_run.eval_report_path:
        st.info("No active evaluation run selected. Launch a sweep in **Live Sweep & Model Hub**.")
        st.stop()

    loaded_report = json.loads(Path(active_run.eval_report_path).read_text(encoding="utf-8"))
    models_dict = loaded_report.get("models", {})
    if models_dict:
        hm_cols = st.columns(max(1, len(models_dict)))
        for idx, (m_name, m_data) in enumerate(models_dict.items()):
            with hm_cols[idx]:
                st.plotly_chart(plot_failure_heatmap(m_data["heatmap"], m_name), use_container_width=True)

        st.dataframe(_format_leaderboard_df(models_dict, min_tp_sla=float(min_tp_sla), max_trap_sla=float(max_trap_sla)), use_container_width=True, hide_index=True)
        st.download_button("Export Evaluation Report (JSON)", data=json.dumps(loaded_report, indent=2), file_name="eval_report.json", mime="application/json")

        sel_diag_model = st.selectbox("Inspect Model Diagnostic Card", list(models_dict.keys()))
        diag_data = models_dict[sel_diag_model].get("diagnostic_card", {})
        if diag_data:
            d_col1, d_col2 = st.columns([1.0, 1.6])
            with d_col1:
                st.markdown(
                    kpi_card_html(
                        "Categorized Failures", str(diag_data.get("total_failures", 0)),
                        f"Dominant: {diag_data.get('dominant_failure_mode', 'N/A')} · Top Family: {diag_data.get('top_failing_family', 'N/A')}",
                        ACCENT_RED,
                    ),
                    unsafe_allow_html=True,
                )
                st.json(diag_data.get("counts", {}))
            with d_col2:
                counts_map = diag_data.get("counts", {})
                if counts_map:
                    st.plotly_chart(plot_failure_taxonomy(counts_map, sel_diag_model), use_container_width=True)

            examples = diag_data.get("examples", [])
            pair_imgs = loaded_report.get("pair_images", {})
            if examples:
                st.markdown("#### Failure Case Gallery")
                cats_avail = sorted({ex["category"] for ex in examples})
                sel_cat = st.multiselect("Filter Category", cats_avail, default=cats_avail)
                for ex in [e for e in examples if e["category"] in sel_cat][:10]:
                    with st.expander(f"[{ex['category']}] {ex['id']} ({ex['family']}) — Gold: {ex['gold_answer']} | Pred: {ex['predicted_answer']}"):
                        st.write(f"**Source:** `{ex['source']}` · **Detail:** {ex['detail']}")
                        imgs = pair_imgs.get(ex["id"])
                        if imgs and Path(imgs["a"]).exists() and Path(imgs["b"]).exists():
                            g1, g2 = st.columns(2)
                            g1.image(imgs["a"], caption="Variant A")
                            g2.image(imgs["b"], caption="Variant B")


# ==============================================================================
# 6. GROUND-TRUTH & AUDIT
# ==============================================================================
elif page == "Ground-Truth & Audit":
    t1, t2 = st.tabs(["Corruption Catch Suite", "Human Spot-Check Queue"])

    with t1:
        c_left, c_right = st.columns([1.0, 1.3])
        with c_left:
            family_name = st.selectbox("Inspect Family Measurements", list_families(), index=0)
            fam = get_family(family_name)  # type: ignore[arg-type]
            spec = fam.build_spec(seed=42, knobs=DifficultyKnobs(n_elements=5, min_value_gap=6.0))
            rec, _ = generate_and_verify(spec, require_cv_ocr=(family_name not in ("table", "ocr_doc") or tesseract_available()))
            st.json(rec.verification.measurements)
        with c_right:
            n_corrupt = st.slider("Synthetic Corruption Samples", 12, 48, 24, 12)
            if st.button(f"Run Corruption Catch Suite ({n_corrupt} samples)", type="primary"):
                test_fams = [f for f in list_families() if f not in ("table", "ocr_doc") or tesseract_available()]
                caught, total, audit_rows = 0, 0, []
                for idx in range(n_corrupt):
                    fn = test_fams[idx % len(test_fams)]
                    f_obj = get_family(fn)
                    sp = f_obj.build_spec(seed=50 + idx, knobs=DifficultyKnobs(n_elements=5, min_value_gap=6.0))
                    rnd = f_obj.render(sp)
                    if not verify_sample(sp, rnd, require_cv_ocr=True).passed:
                        continue
                    q = sp.question.model_copy()
                    orig_gold = q.gold_answer
                    if q.answer_type == "number" and q.numeric_value is not None:
                        q.numeric_value += 17.0
                        q.gold_answer = str(int(round(q.numeric_value)))
                    else:
                        q.gold_answer = "CORRUPT_LABEL"
                    res = verify_sample(sp.model_copy(update={"question": q}), rnd, require_cv_ocr=True)
                    total += 1
                    if not res.passed:
                        caught += 1
                    audit_rows.append({"Family": fn, "Original Gold": orig_gold, "Injected Gold": q.gold_answer, "Caught": "Yes" if not res.passed else "No", "Reason": res.rejection_reason or ""})
                st.metric("Corruption Catch Rate", f"{caught} / {total}", delta=f"{100.0 * caught / max(1, total):.1f}%")
                if audit_rows:
                    st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)

    with t2:
        default_spot = active_bench.spot_check_path if (active_bench and active_bench.spot_check_path) else str(DEFAULT_ARTIFACTS_DIR / "benchmark" / "spot_check.csv")
        spot_path = Path(st.text_input("Spot-Check CSV Path", value=default_spot))
        if not spot_path.exists():
            st.info(f"No spot-check file at `{spot_path}`.")
        else:
            df_spot = pd.read_csv(spot_path, dtype=str).fillna("")
            reviewed = df_spot[df_spot["human_agrees (yes/no)"].isin(["yes", "no"])]
            agrees = int((reviewed["human_agrees (yes/no)"] == "yes").sum())
            n_rev = len(reviewed)
            ci_lo, ci_hi = wilson_ci(agrees, n_rev)

            s1, s2, s3 = st.columns(3)
            s1.markdown(kpi_card_html("Reviewed Queue", f"{n_rev} / {len(df_spot)}", "Samples audited", ACCENT_BLUE), unsafe_allow_html=True)
            s2.markdown(kpi_card_html("Human Agreement", f"{(100.0 * agrees / n_rev):.1f}%" if n_rev else "—", "Gold label accuracy", ACCENT_EMERALD), unsafe_allow_html=True)
            s3.markdown(kpi_card_html("95% Wilson CI", f"[{ci_lo:.3f}, {ci_hi:.3f}]" if n_rev else "—", "Statistical confidence", ACCENT_AMBER), unsafe_allow_html=True)
            st.progress(n_rev / max(1, len(df_spot)))

            f1, f2 = st.columns(2)
            status_filter = f1.selectbox("Filter Queue", ["All", "Unreviewed", "Agreed (yes)", "Disagreed (no)"])
            fam_filter = f2.multiselect("Filter Family", sorted(df_spot["family"].unique()), default=[])
            filtered = df_spot.copy()
            if status_filter == "Unreviewed":
                filtered = filtered[~filtered["human_agrees (yes/no)"].isin(["yes", "no"])]
            elif status_filter == "Agreed (yes)":
                filtered = filtered[filtered["human_agrees (yes/no)"] == "yes"]
            elif status_filter == "Disagreed (no)":
                filtered = filtered[filtered["human_agrees (yes/no)"] == "no"]
            if fam_filter:
                filtered = filtered[filtered["family"].isin(fam_filter)]

            if not filtered.empty:
                sel_sid = st.selectbox("Select Sample", filtered["sample_id"].tolist())
                orig_idx = int(df_spot.index[df_spot["sample_id"] == sel_sid][0])
                row = df_spot.iloc[orig_idx]
                r_left, r_right = st.columns([1.2, 1])
                with r_left:
                    img_p = Path(row["png_path"])
                    if img_p.exists():
                        st.image(str(img_p), caption=f"{row['sample_id']} ({row['family']} / {row['depth']})")
                    else:
                        st.warning(f"Image not found: {img_p}")
                with r_right:
                    st.markdown(f"**Prompt:** {row['prompt']}")
                    st.write(f"**Path A Gold:** `{row['gold_answer']}` | **SVG:** `{row['svg_answer']}` | **CV/OCR:** `{row['cv_ocr_answer']}`")
                    st.write(f"**Current Verdict:** `{row['human_agrees (yes/no)'] or 'unreviewed'}`")
                    note_val = st.text_input("Reviewer Notes", value=row["notes"], key=f"note_{orig_idx}")
                    b1, b2 = st.columns(2)
                    if b1.button("Agree (Gold Correct)", key=f"ok_{orig_idx}", use_container_width=True, type="primary"):
                        df_spot.at[orig_idx, "human_agrees (yes/no)"] = "yes"
                        df_spot.at[orig_idx, "notes"] = note_val
                        df_spot.to_csv(spot_path, index=False)
                        st.rerun()
                    if b2.button("Disagree (Issue Found)", key=f"bad_{orig_idx}", use_container_width=True):
                        df_spot.at[orig_idx, "human_agrees (yes/no)"] = "no"
                        df_spot.at[orig_idx, "notes"] = note_val
                        df_spot.to_csv(spot_path, index=False)
                        st.rerun()

            with st.expander("Audit Table & CSV Export"):
                st.dataframe(df_spot[["sample_id", "family", "depth", "gold_answer", "svg_answer", "cv_ocr_answer", "human_agrees (yes/no)", "notes"]], use_container_width=True, hide_index=True)
                st.download_button("Download Spot-Check CSV", data=df_spot.to_csv(index=False), file_name="spot_check.csv", mime="text/csv")

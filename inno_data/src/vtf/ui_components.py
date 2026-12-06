"""Enterprise UI design system and interactive Plotly visualizations for Visual Task Factory."""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go

# Restrained Linear / Weights & Biases Obsidian-Slate Palette
BG_CANVAS = "#090d16"
BG_SURFACE = "#101622"
BG_ELEVATED = "#151d2e"
BORDER_SUBTLE = "#1e293b"
TEXT_PRIMARY = "#f8fafc"
TEXT_SECONDARY = "#94a3b8"
TEXT_MUTED = "#64748b"

ACCENT_BLUE = "#3b82f6"
ACCENT_EMERALD = "#10b981"
ACCENT_AMBER = "#f59e0b"
ACCENT_RED = "#ef4444"
ACCENT_VIOLET = "#8b5cf6"
ACCENT_CYAN = "#06b6d4"

MODEL_COLORS = [ACCENT_BLUE, ACCENT_EMERALD, ACCENT_AMBER, ACCENT_VIOLET, ACCENT_CYAN, ACCENT_RED]

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    code, pre, .vtf-mono {
        font-family: 'JetBrains Mono', monospace;
    }
    .stApp {
        background-color: #090d16;
        color: #f8fafc;
    }
    section[data-testid="stSidebar"] {
        background-color: #0c121e;
        border-right: 1px solid #1e293b;
    }
    .vtf-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: #101622;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 16px 22px;
        margin-bottom: 18px;
    }
    .vtf-header-title {
        font-size: 1.15rem;
        font-weight: 600;
        letter-spacing: -0.01em;
        color: #f8fafc;
        margin: 0;
    }
    .vtf-header-sub {
        font-size: 0.80rem;
        color: #94a3b8;
        margin-top: 3px;
    }
    .vtf-pill {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 5px 12px;
        border-radius: 999px;
        border: 1px solid #1e293b;
        background: #151d2e;
        color: #cbd5e1;
        font-variant-numeric: tabular-nums;
    }
    .vtf-dot-ok {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #10b981;
        display: inline-block;
    }
    .vtf-dot-warn {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #f59e0b;
        display: inline-block;
    }
    .vtf-kpi {
        background: #101622;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    .vtf-kpi-label {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-bottom: 6px;
    }
    .vtf-kpi-val {
        font-size: 1.65rem;
        font-weight: 700;
        color: #f8fafc;
        font-variant-numeric: tabular-nums;
        line-height: 1.15;
    }
    .vtf-kpi-sub {
        font-size: 0.75rem;
        color: #64748b;
        margin-top: 5px;
        font-variant-numeric: tabular-nums;
    }
    .vtf-panel {
        background: #101622;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 14px;
    }
    .vtf-panel-hdr {
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        border-bottom: 1px solid #1e293b;
        padding-bottom: 8px;
        margin-bottom: 12px;
    }
    .vtf-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 8px 10px;
        border-bottom: 1px solid #172030;
        font-size: 0.83rem;
    }
    .vtf-row:last-child {
        border-bottom: none;
    }
    .vtf-tag {
        font-size: 0.71rem;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 4px;
        font-family: 'JetBrains Mono', monospace;
    }
    .vtf-tag-ok { background: rgba(16, 185, 129, 0.12); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.35); }
    .vtf-tag-warn { background: rgba(245, 158, 11, 0.12); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.35); }
    .vtf-tag-err { background: rgba(239, 68, 68, 0.12); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.35); }
    .vtf-tag-info { background: rgba(59, 130, 246, 0.12); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.35); }
    div[data-testid="stMetric"] {
        background-color: #101622;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 12px 16px;
    }
</style>
"""


def kpi_card_html(label: str, value: str, subtitle: str, accent: str = ACCENT_BLUE) -> str:
    """Render a clean, tabular-numeral KPI card with subtle left accent bar."""
    return f"""
    <div class="vtf-kpi" style="border-left: 3px solid {accent};">
      <div class="vtf-kpi-label">{label}</div>
      <div class="vtf-kpi-val">{value}</div>
      <div class="vtf-kpi-sub">{subtitle}</div>
    </div>
    """


def _apply_plotly_theme(fig: go.Figure, height: int = 320, title: str | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 34, 0.55)",
        font=dict(family="Inter, sans-serif", color=TEXT_PRIMARY, size=12),
        height=height,
        margin=dict(l=36, r=20, t=42 if title else 20, b=36),
        title=dict(text=title, font=dict(size=13, color=TEXT_PRIMARY), x=0.01) if title else None,
        legend=dict(bgcolor="rgba(16,22,34,0.7)", bordercolor=BORDER_SUBTLE, borderwidth=1, font=dict(size=11)),
        hoverlabel=dict(bgcolor="#151d2e", bordercolor="#334155", font=dict(family="Inter, sans-serif", size=12)),
    )
    fig.update_xaxes(gridcolor="#1a2436", zerolinecolor=BORDER_SUBTLE)
    fig.update_yaxes(gridcolor="#1a2436", zerolinecolor=BORDER_SUBTLE)
    return fig


def plot_staircase_trajectory(staircase_data: dict[str, Any], model_name: str, knob_label: str = "min_value_gap") -> go.Figure:
    """Interactive 1-up/2-down adaptive staircase trajectory with CI band."""
    trials = staircase_data.get("trials", [])
    bp = staircase_data.get("breaking_point")
    ci_lo = staircase_data.get("ci_low")
    ci_hi = staircase_data.get("ci_high")

    fig = go.Figure()
    if not trials:
        fig.add_annotation(text="No staircase trials recorded", showarrow=False, font=dict(color=TEXT_MUTED))
        return _apply_plotly_theme(fig, height=300, title=f"Adaptive Staircase · {model_name}")

    steps = [t["step"] for t in trials]
    vals = [t["knob_value"] for t in trials]
    correct = [t["correct"] for t in trials]
    hover = [
        f"Step {t['step']}<br>{knob_label}: {t['knob_value']}<br>"
        f"Verdict: {'PASS' if t['correct'] else 'FAIL'}<br>"
        f"Gold: {t.get('gold_answer', '')} | Pred: {t.get('predicted_answer', '')}"
        for t in trials
    ]

    if ci_lo is not None and ci_hi is not None:
        fig.add_hrect(
            y0=ci_lo,
            y1=ci_hi,
            fillcolor="rgba(245, 158, 11, 0.10)",
            line_width=0,
            annotation_text=f"95% CI [{ci_lo}, {ci_hi}]",
            annotation_position="top right",
            annotation_font=dict(size=10, color=ACCENT_AMBER),
        )

    fig.add_trace(
        go.Scatter(
            x=steps,
            y=vals,
            mode="lines",
            line=dict(color=ACCENT_BLUE, width=2.2),
            name=knob_label,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[s for s, c in zip(steps, correct) if c],
            y=[v for v, c in zip(vals, correct) if c],
            mode="markers",
            marker=dict(color=ACCENT_EMERALD, size=9, line=dict(width=1, color="#090d16")),
            name="Pass",
            text=[h for h, c in zip(hover, correct) if c],
            hovertemplate="%{text}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[s for s, c in zip(steps, correct) if not c],
            y=[v for v, c in zip(vals, correct) if not c],
            mode="markers",
            marker=dict(color=ACCENT_RED, symbol="x", size=10, line=dict(width=1.5)),
            name="Fail",
            text=[h for h, c in zip(hover, correct) if not c],
            hovertemplate="%{text}<extra></extra>",
        )
    )
    if bp is not None:
        fig.add_hline(
            y=bp,
            line_dash="dash",
            line_color=ACCENT_AMBER,
            annotation_text=f"Breaking Point: {bp}",
            annotation_position="bottom right",
            annotation_font=dict(size=11, color=ACCENT_AMBER),
        )

    fig.update_xaxes(title_text="Trial Step", dtick=1)
    fig.update_yaxes(title_text=knob_label)
    return _apply_plotly_theme(fig, height=300, title=f"Adaptive Staircase · {model_name}")


def plot_capability_radar(models_dict: dict[str, Any]) -> go.Figure:
    """Multi-model capability radar comparing 6 core diagnostic dimensions."""
    axes_labels = [
        "Raw Accuracy",
        "True-Perception",
        "Visual Invariance",
        "Axis-Trap Resilience",
        "Heatmap Accuracy",
        "Gen/Edit Pass",
    ]
    fig = go.Figure()
    for idx, (m_name, m_data) in enumerate(models_dict.items()):
        cf = m_data.get("counterfactuals", {})
        inv = m_data.get("invariance", {})
        trap = m_data.get("axis_traps", {})
        hm = m_data.get("heatmap", {})
        ge = m_data.get("gen_edit", {})
        gen_edit_avg = 0.5 * (float(ge.get("generation_pass_rate", 0.0)) + float(ge.get("edit_pass_rate", 0.0)))
        vals = [
            100.0 * float(cf.get("raw_accuracy", 0.0)),
            100.0 * float(cf.get("true_perception_score", 0.0)),
            100.0 * float(inv.get("invariance_score", 0.0)),
            100.0 * max(0.0, 1.0 - float(trap.get("axis_trap_drop", 0.0))),
            100.0 * float(hm.get("overall_accuracy", 0.0)),
            100.0 * gen_edit_avg,
        ]
        col = MODEL_COLORS[idx % len(MODEL_COLORS)]
        fig.add_trace(
            go.Scatterpolar(
                r=[*vals, vals[0]],
                theta=[*axes_labels, axes_labels[0]],
                fill="toself",
                name=m_name,
                line=dict(color=col, width=2),
                opacity=0.75,
                hovertemplate="%{theta}: %{r:.1f}%<extra>" + m_name + "</extra>",
            )
        )
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(15, 23, 34, 0.55)",
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="#1e293b", tickfont=dict(size=9, color=TEXT_MUTED)),
            angularaxis=dict(gridcolor="#1e293b", tickfont=dict(size=10, color=TEXT_SECONDARY)),
        )
    )
    return _apply_plotly_theme(fig, height=340, title="Multimodal Capability Profile (%)")


def plot_failure_heatmap(hm_rep: dict[str, Any], model_name: str) -> go.Figure:
    """Interactive 2D failure heatmap (question_depth × clutter_level)."""
    rows = hm_rep.get("rows", [])
    cols = hm_rep.get("cols", [])
    mat = np.zeros((len(rows), len(cols)))
    hover_text = [["" for _ in cols] for _ in rows]
    for cell in hm_rep.get("cells", []):
        r_i = rows.index(cell["row_label"])
        c_i = cols.index(cell["col_label"])
        mat[r_i, c_i] = 100.0 * float(cell["accuracy"])
        hover_text[r_i][c_i] = (
            f"Depth: {cell['row_label']}<br>Clutter: {cell['col_label']}<br>"
            f"Accuracy: {mat[r_i, c_i]:.1f}% ({cell.get('correct', 0)}/{cell.get('total', 0)})"
        )

    fig = go.Figure(
        data=go.Heatmap(
            z=mat,
            x=cols,
            y=rows,
            zmin=0,
            zmax=100,
            colorscale=[[0.0, "#7f1d1d"], [0.5, "#b45309"], [1.0, "#059669"]],
            text=[[f"{v:.0f}%" for v in row] for row in mat],
            texttemplate="%{text}",
            textfont=dict(size=11, color="#f8fafc"),
            customdata=hover_text,
            hovertemplate="%{customdata}<extra></extra>",
            showscale=False,
        )
    )
    fig.update_xaxes(title_text="Clutter Level")
    fig.update_yaxes(title_text="Reasoning Depth", autorange="reversed")
    return _apply_plotly_theme(fig, height=280, title=f"Failure Heatmap · {model_name}")


def plot_coverage_treemap(div_data: dict[str, Any]) -> go.Figure:
    """Interactive treemap of verified samples across Task Families × Question Depths."""
    fam_cov = div_data.get("knob_coverage", {}).get("family_x_depth", {})
    labels: list[str] = ["All Verified Tasks"]
    parents: list[str] = [""]
    values: list[int] = [0]

    total = 0
    for fam, depths in fam_cov.items():
        fam_sum = sum(depths.values())
        total += fam_sum
        labels.append(fam)
        parents.append("All Verified Tasks")
        values.append(fam_sum)
        for d_name, cnt in depths.items():
            if cnt > 0:
                labels.append(f"{fam} · {d_name}")
                parents.append(fam)
                values.append(cnt)
    values[0] = total

    fig = go.Figure(
        go.Treemap(
            labels=labels,
            parents=parents,
            values=values,
            branchvalues="total",
            marker=dict(colorscale="Blues", line=dict(width=1, color=BG_CANVAS)),
            hovertemplate="<b>%{label}</b><br>Samples: %{value}<extra></extra>",
        )
    )
    return _apply_plotly_theme(fig, height=320, title="Benchmark Coverage (Family × Reasoning Depth)")


def plot_failure_taxonomy(counts_map: dict[str, int], model_name: str) -> go.Figure:
    """Horizontal bar breakdown of categorized failure modes."""
    cats = list(counts_map.keys())
    vals = [counts_map[c] for c in cats]
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=cats,
            orientation="h",
            marker=dict(color=ACCENT_RED, opacity=0.85),
            hovertemplate="%{y}: %{x} failures<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Failure Count", dtick=1)
    return _apply_plotly_theme(fig, height=260, title=f"Failure Taxonomy · {model_name}")


def plot_disagreement_matrix(both_ok: int, only_a: int, only_b: int, both_fail: int, name_a: str, name_b: str) -> go.Figure:
    """2x2 Head-to-Head disagreement heatmap between Model A and Model B."""
    z = [[both_ok, only_a], [only_b, both_fail]]
    text = [
        [f"Both Pass<br><b>{both_ok}</b>", f"Only {name_a}<br><b>{only_a}</b>"],
        [f"Only {name_b}<br><b>{only_b}</b>", f"Both Fail<br><b>{both_fail}</b>"],
    ]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=[f"{name_b} Pass", f"{name_b} Fail"],
            y=[f"{name_a} Pass", f"{name_a} Fail"],
            colorscale=[[0.0, "#151d2e"], [1.0, "#1d4ed8"]],
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=12, color=TEXT_PRIMARY),
            showscale=False,
            hoverinfo="skip",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _apply_plotly_theme(fig, height=260, title=f"Head-to-Head Probe Matrix ({name_a} vs {name_b})")

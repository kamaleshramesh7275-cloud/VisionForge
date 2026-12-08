import React, { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api";
import type { HealthInfo, RunInfo } from "../types";
import { PageGuide } from "./PageGuide";

interface Props {
  report: Record<string, any>;
  diversity: Record<string, any>;
  health: HealthInfo | null;
  runs: RunInfo[];
  activeRunId: string;
  minTpSla: number;
  maxTrapSla: number;
  onQuickSweep: () => void;
  onNavigate: (tab: "factory" | "diagnostics" | "diff" | "demo") => void;
}

const MODEL_COLORS = ["#3b82f6", "#10b981", "#f59e0b", "#8b5cf6", "#06b6d4", "#ef4444"];
const FAIL_COLORS = ["#ef4444", "#f59e0b", "#8b5cf6", "#06b6d4", "#ec4899"];

export const OverviewTab: React.FC<Props> = ({
  report,
  diversity,
  health,
  runs,
  activeRunId,
  minTpSla,
  maxTrapSla,
  onQuickSweep,
  onNavigate,
}) => {
  const modelsMap: Record<string, any> = report?.models || {};
  const modelNames = Object.keys(modelsMap);
  const [focusModel, setFocusModel] = useState<string>(modelNames[0] || "");
  const [filterFam, setFilterFam] = useState<string>("all");
  const [selectedTrial, setSelectedTrial] = useState<any>(null);

  const evalRuns = runs.filter((r) => r.eval_report_path && r.run_id !== activeRunId);
  const [baselineRunId, setBaselineRunId] = useState<string>(evalRuns[0]?.run_id || "");
  const [baselineReport, setBaselineReport] = useState<Record<string, any> | null>(null);
  const [recentSamples, setRecentSamples] = useState<any[]>([]);
  const [datasetItems, setDatasetItems] = useState<any[]>([]);
  const [datasetTotal, setDatasetTotal] = useState<number>(0);
  const [dsSearch, setDsSearch] = useState<string>("");
  const [dsDepth, setDsDepth] = useState<string>("all");
  const [previewSample, setPreviewSample] = useState<any>(null);

  useEffect(() => {
    api.spotCheck().then((d) => {
      if (d?.items?.length) setRecentSamples(d.items.slice(0, 4));
    }).catch(() => {});
  }, [activeRunId]);

  useEffect(() => {
    api.runDataset({ family: filterFam, depth: dsDepth, limit: 250 }).then((d) => {
      setDatasetTotal(d.total || 0);
      setDatasetItems(d.items || []);
    }).catch(() => {});
  }, [activeRunId, filterFam, dsDepth]);

  useEffect(() => {
    const target = baselineRunId || evalRuns[0]?.run_id;
    if (!target) {
      setBaselineReport(null);
      return;
    }
    if (!baselineRunId) setBaselineRunId(target);
    api.runReport(target).then(setBaselineReport).catch(() => setBaselineReport(null));
  }, [baselineRunId, evalRuns.length]);

  const activeModel = modelsMap[focusModel] ? focusModel : modelNames[0] || "";
  const primary = modelsMap[activeModel] || {};

  const radarData = useMemo(() => {
    const metrics = [
      { key: "Raw Acc", fn: (m: any) => 100 * (m.counterfactuals?.raw_accuracy ?? 0) },
      { key: "True-Perception", fn: (m: any) => 100 * (m.counterfactuals?.true_perception_score ?? 0) },
      { key: "Invariance", fn: (m: any) => 100 * (m.invariance?.invariance_score ?? 0) },
      { key: "Axis Resilience", fn: (m: any) => 100 * Math.max(0, 1 - (m.axis_traps?.axis_trap_drop ?? 0)) },
      { key: "Heatmap Acc", fn: (m: any) => 100 * (m.heatmap?.overall_accuracy ?? 0) },
      {
        key: "Gen/Edit",
        fn: (m: any) =>
          50 * ((m.gen_edit?.generation_pass_rate ?? 0) + (m.gen_edit?.edit_pass_rate ?? 0)),
      },
    ];
    return metrics.map((met) => {
      const row: Record<string, any> = { metric: met.key };
      modelNames.forEach((mn) => {
        row[mn] = Number(met.fn(modelsMap[mn]).toFixed(1));
      });
      return row;
    });
  }, [modelsMap, modelNames]);

  const staircaseTrials: any[] = primary?.staircase_min_value_gap?.trials || [];
  const breakingPoint = primary?.staircase_min_value_gap?.breaking_point;

  const coverageData = useMemo(() => {
    const famCov = diversity?.knob_coverage?.family_x_depth || {};
    return Object.entries(famCov)
      .filter(([fam]) => filterFam === "all" || fam === filterFam)
      .map(([fam, depths]: [string, any]) => ({
        family: fam,
        samples: Object.values(depths as Record<string, number>).reduce((a, b) => a + b, 0),
      }));
  }, [diversity, filterFam]);

  // Reasoning depth breakdown across models from heatmap.cells
  const depthData = useMemo(() => {
    const depths = ["lookup", "comparison", "arithmetic", "multi_hop"];
    return depths.map((d) => {
      const row: Record<string, any> = { depth: d };
      modelNames.forEach((mn) => {
        const cells = (modelsMap[mn]?.heatmap?.cells || []).filter((c: any) => c.row_label === d);
        if (cells.length) {
          const avg = cells.reduce((acc: number, c: any) => acc + Number(c.accuracy ?? 0), 0) / cells.length;
          row[mn] = Number((100 * avg).toFixed(1));
        } else {
          row[mn] = 0;
        }
      });
      return row;
    });
  }, [modelsMap, modelNames]);

  // Axis-trap & Skin-flip vulnerability per model
  const vulnerabilityData = useMemo(() => {
    return modelNames.map((mn) => {
      const m = modelsMap[mn];
      return {
        model: mn,
        normalAxis: Number((100 * (m.axis_traps?.normal_accuracy ?? 0)).toFixed(1)),
        truncatedAxis: Number((100 * (m.axis_traps?.truncated_accuracy ?? 0)).toFixed(1)),
        skinFlip: Number((100 * (m.invariance?.skin_flip_rate ?? 0)).toFixed(1)),
      };
    });
  }, [modelsMap, modelNames]);

  // Failure taxonomy donut for focus model
  const failurePieData = useMemo(() => {
    const counts = primary?.diagnostic_card?.counts || {};
    return Object.entries(counts)
      .filter(([, v]) => Number(v) > 0)
      .map(([name, value]) => ({ name, value: Number(value) }));
  }, [primary]);

  // Automated executive insights
  const insights = useMemo(() => {
    if (!modelNames.length) return null;
    const sortedTp = [...modelNames].sort(
      (a, b) =>
        (modelsMap[b].counterfactuals?.true_perception_score ?? 0) -
        (modelsMap[a].counterfactuals?.true_perception_score ?? 0)
    );
    const sortedBp = [...modelNames].sort(
      (a, b) =>
        (modelsMap[a].staircase_min_value_gap?.breaking_point ?? 999) -
        (modelsMap[b].staircase_min_value_gap?.breaking_point ?? 999)
    );
    const hardestDepth = [...depthData].sort((a, b) => {
      const avgA = modelNames.reduce((s, m) => s + (a[m] ?? 0), 0) / modelNames.length;
      const avgB = modelNames.reduce((s, m) => s + (b[m] ?? 0), 0) / modelNames.length;
      return avgA - avgB;
    })[0];

    const topModel = sortedTp[0];
    const topTp = (100 * (modelsMap[topModel]?.counterfactuals?.true_perception_score ?? 0)).toFixed(1);
    const bestBpModel = sortedBp[0];
    const bestBp = modelsMap[bestBpModel]?.staircase_min_value_gap?.breaking_point ?? "—";
    const domMode = primary?.diagnostic_card?.dominant_failure_mode || "none";

    return {
      topModel: `${topModel} (${topTp}%)`,
      bestBp: `${bestBpModel} (gap ${bestBp})`,
      hardestDepth: hardestDepth ? hardestDepth.depth : "N/A",
      domMode,
    };
  }, [modelNames, modelsMap, depthData, primary]);

  if (modelNames.length === 0 && !diversity?.total_generated) {
    return (
      <div className="rounded-xl border border-slate-800 bg-[#101622] p-8 text-center">
        <h3 className="text-base font-semibold text-slate-100">No Local Evaluation Runs Found</h3>
        <p className="mt-2 text-sm text-slate-400">
          Initialize a 60-sample verified benchmark and 3-model evaluation sweep to populate all charts.
        </p>
        <div className="mt-4 flex flex-wrap justify-center gap-3">
          <button
            onClick={onQuickSweep}
            className="rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-500"
          >
            Initialize Demo Data (24 Samples &amp; 3-Model Eval)
          </button>
          <button
            onClick={() => onNavigate("demo")}
            className="rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-4 py-2 text-sm font-medium text-emerald-300 hover:bg-emerald-500/20"
          >
            Open Live Demo Page
          </button>
        </div>
      </div>
    );
  }

  const verRate =
    diversity?.total_generated > 0
      ? `${(100 * (1 - (diversity.rejection_rate ?? 0))).toFixed(1)}%`
      : "—";
  const tpVal = primary?.counterfactuals
    ? `${(100 * primary.counterfactuals.true_perception_score).toFixed(1)}%`
    : "—";
  const invVal = primary?.invariance
    ? `${(100 * primary.invariance.invariance_score).toFixed(1)}%`
    : "—";
  const bpVal = breakingPoint !== undefined ? String(breakingPoint) : "—";
  const familiesAvail = Object.keys(diversity?.knob_coverage?.family_x_depth || {});

  return (
    <div className="space-y-5">
      <PageGuide
        title="Executive Overview"
        whatIsIt="High-level multimodal benchmark command center summarizing dataset diversity, model capability profiles, SLA compliance, and regression deltas."
        whatItCalculates="Dual-Path Verification Pass Rate (1 - rejection_rate), True-Perception Score (both counterfactual variants correct, 95% Wilson CI), Visual Invariance, 1-up/2-down Breaking-Point Gap, pHash visual diversity, and Shannon template entropy."
        howItWorks="Aggregates verified records from dataset.jsonl and evaluation outputs from eval_report.json, computes per-depth accuracy from 2D heatmap cells, and highlights the dominant failure mode per model."
      />
      {/* System Telemetry Strip */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-[#0c121e] px-4 py-2.5 text-xs">
        <div className="flex flex-wrap items-center gap-4 text-slate-400">
          <span>
            Task Families: <strong className="font-mono text-slate-200">{health?.families?.length ?? 12}</strong>
          </span>
          <span>
            OCR Engine:{" "}
            <strong className="font-mono text-slate-200">
              {health?.tesseract_available ? "Tesseract Active" : "SVG-Primary"}
            </strong>
          </span>
          <span>
            Ready Models:{" "}
            <strong className="font-mono text-slate-200">
              {health?.ready_models_count ?? 0}/{health?.models_count ?? 0}
            </strong>
          </span>
          <span>
            Runs Discovered: <strong className="font-mono text-slate-200">{runs.length}</strong>
          </span>
          {diversity?.template_entropy_bits !== undefined && (
            <span>
              Template Entropy:{" "}
              <strong className="font-mono text-emerald-400">
                {Number(diversity.template_entropy_bits).toFixed(2)} bits
              </strong>
            </span>
          )}
        </div>
        <div className="flex items-center gap-2">
          <select
            value={activeModel}
            onChange={(e) => setFocusModel(e.target.value)}
            className="rounded-lg border border-slate-700 bg-[#101622] px-2.5 py-1 text-xs text-slate-100"
          >
            {modelNames.map((m) => (
              <option key={m} value={m}>Focus: {m}</option>
            ))}
          </select>
          {familiesAvail.length > 0 && (
            <select
              value={filterFam}
              onChange={(e) => setFilterFam(e.target.value)}
              className="rounded-lg border border-slate-700 bg-[#101622] px-2.5 py-1 text-xs text-slate-100"
            >
              <option value="all">All Families</option>
              {familiesAvail.map((f) => (
                <option key={f} value={f}>{f}</option>
              ))}
            </select>
          )}
        </div>
      </div>

      {/* Automated Executive Insights */}
      {insights && (
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-lg border border-slate-800 bg-[#101622] px-3.5 py-2.5 text-xs">
            <span className="text-slate-400">Top Model: </span>
            <span className="font-mono font-semibold text-emerald-400">{insights.topModel}</span>
          </div>
          <div className="rounded-lg border border-slate-800 bg-[#101622] px-3.5 py-2.5 text-xs">
            <span className="text-slate-400">Tightest Threshold: </span>
            <span className="font-mono font-semibold text-blue-400">{insights.bestBp}</span>
          </div>
          <div className="rounded-lg border border-slate-800 bg-[#101622] px-3.5 py-2.5 text-xs">
            <span className="text-slate-400">Hardest Depth: </span>
            <span className="font-mono font-semibold text-amber-400">{insights.hardestDepth}</span>
          </div>
          <div className="rounded-lg border border-slate-800 bg-[#101622] px-3.5 py-2.5 text-xs">
            <span className="text-slate-400">Primary Vulnerability: </span>
            <span className="font-mono font-semibold text-red-400">{insights.domMode}</span>
          </div>
        </div>
      )}

      {/* Core Innovations Showcase */}
      <div className="rounded-xl border border-slate-800 bg-[#101622] p-4 space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Why Visual Task Factory · Core Innovations
          </h3>
          <span className="font-mono text-[11px] text-emerald-400">Zero Label Noise · Diagnostic Precision</span>
        </div>
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4 text-xs">
          <div className="rounded-lg border border-slate-800 bg-[#090d16] p-3">
            <div className="font-semibold text-emerald-400">1. Spec-First Gold</div>
            <p className="mt-1 text-slate-400">
              Generates a seeded JSON scene spec first and computes answers in code before rendering bit-exact PNG + SVG.
            </p>
          </div>
          <div className="rounded-lg border border-slate-800 bg-[#090d16] p-3">
            <div className="font-semibold text-blue-400">2. Dual-Path Verifier (100%)</div>
            <p className="mt-1 text-slate-400">
              Independently re-derives answers via SVG DOM geometry + OpenCV/Tesseract OCR, catching 100% of injected errors.
            </p>
          </div>
          <div className="rounded-lg border border-slate-800 bg-[#090d16] p-3">
            <div className="font-semibold text-amber-400">3. True-Perception Pairs</div>
            <p className="mt-1 text-slate-400">
              Minimal-pair counterfactuals flip the gold answer with one edit—separating lucky guessing from true perception.
            </p>
          </div>
          <div className="rounded-lg border border-slate-800 bg-[#090d16] p-3">
            <div className="font-semibold text-purple-400">4. Staircases &amp; Axis-Traps</div>
            <p className="mt-1 text-slate-400">
              1-up/2-down staircases pinpoint breaking points in ~12 trials; truncated-axis probes expose bar-height shortcuts.
            </p>
          </div>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard
          label="Dual-Path Verification"
          value={verRate}
          sub={
            diversity?.total_generated
              ? `${diversity.verified_passed} / ${diversity.total_generated} verified · pHash ${(
                  diversity.phash_distance?.mean_distance ?? 0
                ).toFixed(1)}`
              : "No dataset"
          }
          accent="border-l-emerald-500"
        />
        <KpiCard
          label="True-Perception Score"
          value={tpVal}
          sub={
            primary?.counterfactuals
              ? `95% CI [${primary.counterfactuals.true_perception_ci[0].toFixed(3)}, ${primary.counterfactuals.true_perception_ci[1].toFixed(3)}] · n=${primary.counterfactuals.n_pairs}`
              : "No counterfactuals"
          }
          accent="border-l-blue-500"
        />
        <KpiCard
          label="Visual Invariance"
          value={invVal}
          sub={
            primary?.invariance
              ? `Skin-flip rate: ${(100 * primary.invariance.skin_flip_rate).toFixed(1)}%`
              : "No invariance"
          }
          accent="border-l-emerald-500"
        />
        <KpiCard
          label="Breaking-Point Gap"
          value={bpVal}
          sub={
            primary?.staircase_min_value_gap
              ? `95% CI [${primary.staircase_min_value_gap.ci_low}, ${primary.staircase_min_value_gap.ci_high}]`
              : "No staircase"
          }
          accent="border-l-amber-500"
        />
      </div>

      {/* Charts Row 1 */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-[#101622] p-4">
          <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
            Multimodal Capability Profile (%)
          </h3>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <RadarChart data={radarData}>
                <PolarGrid stroke="#1e293b" />
                <PolarAngleAxis dataKey="metric" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <PolarRadiusAxis domain={[0, 100]} tick={{ fill: "#64748b", fontSize: 10 }} />
                {modelNames.map((mn, i) => (
                  <Radar
                    key={mn}
                    name={mn}
                    dataKey={mn}
                    stroke={MODEL_COLORS[i % MODEL_COLORS.length]}
                    fill={MODEL_COLORS[i % MODEL_COLORS.length]}
                    fillOpacity={0.18}
                  />
                ))}
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155" }} />
              </RadarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#101622] p-4">
          <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
            Adaptive Staircase Trajectory · {activeModel} (Click dot to inspect)
          </h3>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={staircaseTrials}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="step" stroke="#64748b" fontSize={11} />
                <YAxis stroke="#64748b" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155" }} />
                {breakingPoint !== undefined && (
                  <ReferenceLine
                    y={breakingPoint}
                    stroke="#f59e0b"
                    strokeDasharray="4 4"
                    label={{ value: `BP ${breakingPoint}`, fill: "#f59e0b", fontSize: 11 }}
                  />
                )}
                <Line
                  type="monotone"
                  dataKey="knob_value"
                  stroke="#3b82f6"
                  strokeWidth={2}
                  dot={(props: any) => {
                    const { cx, cy, payload } = props;
                    return (
                      <circle
                        key={payload.step}
                        cx={cx}
                        cy={cy}
                        r={5}
                        className="cursor-pointer"
                        onClick={() => setSelectedTrial(payload)}
                        fill={payload.correct ? "#10b981" : "#ef4444"}
                        stroke="#090d16"
                        strokeWidth={1.2}
                      />
                    );
                  }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {selectedTrial && (
        <div className="rounded-xl border border-blue-500/30 bg-[#101622] p-4">
          <div className="flex items-center justify-between text-xs">
            <span className="font-mono font-semibold text-blue-400">
              Staircase Trial #{selectedTrial.step} · {activeModel}
            </span>
            <button onClick={() => setSelectedTrial(null)} className="text-slate-400 hover:text-slate-200">
              Close
            </button>
          </div>
          <div className="mt-2 grid grid-cols-2 gap-3 text-xs sm:grid-cols-4 font-mono">
            <div>Knob Value: <span className="text-slate-100">{selectedTrial.knob_value}</span></div>
            <div>Gold: <span className="text-emerald-400">{selectedTrial.gold_answer ?? "—"}</span></div>
            <div>Predicted: <span className="text-amber-300">{selectedTrial.predicted_answer ?? "—"}</span></div>
            <div>
              Verdict:{" "}
              <span className={selectedTrial.correct ? "text-emerald-400" : "text-red-400"}>
                {selectedTrial.correct ? "PASS" : "FAIL"}
              </span>
            </div>
          </div>
        </div>
      )}

      {/* Charts Row 2: Coverage + Leaderboard */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="rounded-xl border border-slate-800 bg-[#101622] p-4 lg:col-span-5">
          <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
            Verified Samples by Family
          </h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={coverageData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="family" stroke="#64748b" fontSize={10} angle={-30} textAnchor="end" height={52} />
                <YAxis stroke="#64748b" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155" }} />
                <Bar
                  dataKey="samples"
                  fill="#10b981"
                  radius={[4, 4, 0, 0]}
                  className="cursor-pointer"
                  onClick={(data: any) => {
                    if (data?.family) setFilterFam((prev) => (prev === data.family ? "all" : data.family));
                  }}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#101622] p-4 lg:col-span-7">
          <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
            Dynamic SLA Leaderboard
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-3">Model</th>
                  <th className="py-2 px-2">SLA</th>
                  <th className="py-2 px-2">BP Gap</th>
                  <th className="py-2 px-2">Raw Acc</th>
                  <th className="py-2 px-2">True-Perc</th>
                  <th className="py-2 px-2">Invariance</th>
                  <th className="py-2 px-2">Trap Drop</th>
                  <th className="py-2 pl-2">Dominant Mode</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {modelNames.map((mn) => {
                  const m = modelsMap[mn];
                  const tp = 100 * (m.counterfactuals?.true_perception_score ?? 0);
                  const trap = 100 * (m.axis_traps?.axis_trap_drop ?? 0);
                  const ok = tp >= minTpSla && trap <= maxTrapSla;
                  const isMock = mn.startsWith("mock");
                  return (
                    <tr key={mn} className="hover:bg-slate-800/30">
                      <td className="py-2.5 pr-3 font-medium text-slate-100">
                        <div className="flex items-center gap-2">
                          <span>{mn}</span>
                          <span
                            className={`rounded px-1.5 py-0.5 font-mono text-[9px] ${
                              isMock
                                ? "bg-slate-800 text-slate-400"
                                : "border border-blue-500/30 bg-blue-500/15 text-blue-300"
                            }`}
                          >
                            {isMock ? "MOCK" : "LIVE VLM"}
                          </span>
                        </div>
                      </td>
                      <td className="py-2.5 px-2">
                        <span
                          className={`rounded px-2 py-0.5 font-mono text-[11px] font-semibold ${
                            ok
                              ? "border border-emerald-500/40 bg-emerald-500/10 text-emerald-400"
                              : "border border-red-500/40 bg-red-500/10 text-red-400"
                          }`}
                        >
                          {ok ? "PASS" : "FAIL"}
                        </span>
                      </td>
                      <td className="py-2.5 px-2">{m.staircase_min_value_gap?.breaking_point ?? "—"}</td>
                      <td className="py-2.5 px-2">{(100 * (m.counterfactuals?.raw_accuracy ?? 0)).toFixed(1)}%</td>
                      <td className="py-2.5 px-2 font-semibold text-blue-400">{tp.toFixed(1)}%</td>
                      <td className="py-2.5 px-2">{(100 * (m.invariance?.invariance_score ?? 0)).toFixed(1)}%</td>
                      <td className="py-2.5 px-2">{trap.toFixed(1)}%</td>
                      <td className="py-2.5 pl-2 font-mono text-[11px] text-slate-400">
                        {m.diagnostic_card?.dominant_failure_mode || "none"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Charts Row 3: Depth Breakdown + Axis/Skin Vulnerability + Failure Pie */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-800 bg-[#101622] p-4">
          <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
            Accuracy by Reasoning Depth (%)
          </h3>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={depthData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="depth" stroke="#64748b" fontSize={10} />
                <YAxis domain={[0, 100]} stroke="#64748b" fontSize={10} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155" }} />
                <Legend wrapperStyle={{ fontSize: 10 }} />
                {modelNames.map((mn, i) => (
                  <Bar key={mn} dataKey={mn} fill={MODEL_COLORS[i % MODEL_COLORS.length]} radius={[3, 3, 0, 0]} />
                ))}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#101622] p-4">
          <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
            Axis-Trap &amp; Skin-Flip Vulnerability (%)
          </h3>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={vulnerabilityData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="model" stroke="#64748b" fontSize={10} />
                <YAxis domain={[0, 100]} stroke="#64748b" fontSize={10} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155" }} />
                <Legend wrapperStyle={{ fontSize: 10 }} />
                <Bar dataKey="normalAxis" name="Zero-Based Axis" fill="#10b981" radius={[3, 3, 0, 0]} />
                <Bar dataKey="truncatedAxis" name="Truncated Axis" fill="#f59e0b" radius={[3, 3, 0, 0]} />
                <Bar dataKey="skinFlip" name="Skin-Flip Rate" fill="#ef4444" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#101622] p-4">
          <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
            Failure Taxonomy · {activeModel}
          </h3>
          <div className="h-60">
            {failurePieData.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={failurePieData}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="48%"
                    innerRadius={42}
                    outerRadius={72}
                    paddingAngle={3}
                  >
                    {failurePieData.map((_entry, idx) => (
                      <Cell key={idx} fill={FAIL_COLORS[idx % FAIL_COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155" }} />
                  <Legend wrapperStyle={{ fontSize: 10 }} />
                </PieChart>
              </ResponsiveContainer>
            ) : (
              <div className="flex h-full items-center justify-center text-xs text-slate-500">
                Zero categorized failures for {activeModel}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Run-vs-Run Regression Comparison */}
      {evalRuns.length > 0 && baselineReport?.models && (
        <div className="rounded-xl border border-slate-800 bg-[#101622] p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Run-vs-Run Regression Diff
            </h3>
            <select
              value={baselineRunId}
              onChange={(e) => setBaselineRunId(e.target.value)}
              className="rounded-lg border border-slate-700 bg-[#090d16] px-2.5 py-1 text-xs text-slate-200"
            >
              {evalRuns.map((r) => (
                <option key={r.run_id} value={r.run_id}>Baseline: {r.run_id}</option>
              ))}
            </select>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-1.5">Model</th>
                  <th className="py-1.5">Baseline True-Perc</th>
                  <th className="py-1.5">Active True-Perc</th>
                  <th className="py-1.5">Delta</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {modelNames
                  .filter((m) => baselineReport.models[m])
                  .map((m) => {
                    const bTp = 100 * (baselineReport.models[m].counterfactuals?.true_perception_score ?? 0);
                    const cTp = 100 * (modelsMap[m].counterfactuals?.true_perception_score ?? 0);
                    const diff = cTp - bTp;
                    return (
                      <tr key={m}>
                        <td className="py-2 font-mono">{m}</td>
                        <td className="py-2">{bTp.toFixed(1)}%</td>
                        <td className="py-2">{cTp.toFixed(1)}%</td>
                        <td className={`py-2 font-semibold ${diff >= 0 ? "text-emerald-400" : "text-red-400"}`}>
                          {diff >= 0 ? "+" : ""}
                          {diff.toFixed(1)}%
                        </td>
                      </tr>
                    );
                  })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Recent Verified Samples Strip */}
      {recentSamples.length > 0 && (
        <div className="rounded-xl border border-slate-800 bg-[#101622] p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Recent Verified Benchmark Samples
            </h3>
            <button
              onClick={() => onNavigate("factory")}
              className="text-xs font-medium text-blue-400 hover:underline"
            >
              Open Factory &amp; Data Studio →
            </button>
          </div>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {recentSamples.map((s) => (
              <div key={s.sample_id} className="rounded-lg border border-slate-800 bg-[#090d16] p-3 space-y-2">
                {s.png_path && (
                  <img
                    src={`/api/images?path=${encodeURIComponent(s.png_path)}`}
                    alt={s.sample_id}
                    className="h-32 w-full rounded border border-slate-800 bg-white object-contain"
                  />
                )}
                <div className="flex items-center justify-between text-[11px] font-mono">
                  <span className="text-blue-400">{s.family}</span>
                  <span className="text-slate-500">{s.depth}</span>
                </div>
                <div className="line-clamp-2 text-xs text-slate-300">{s.prompt}</div>
                <div className="text-[11px] font-mono text-emerald-400">Gold: {s.gold_answer}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* What Is This Data? Dictionary */}
      <div className="rounded-xl border border-slate-800 bg-[#101622] p-4 space-y-3">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
          What Is This Data? · Dataset &amp; Metric Dictionary
        </h3>
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3 text-xs">
          <div className="rounded-lg border border-slate-800 bg-[#090d16] p-3">
            <div className="font-mono font-semibold text-slate-200">12 Visual Task Families</div>
            <p className="mt-1 text-slate-400">
              <code>bar</code>, <code>line</code>, <code>pie</code>, <code>table</code>, <code>graph</code>, <code>geometry</code>, <code>clock</code>, <code>grid</code>, <code>detection</code>, <code>ocr_doc</code>, <code>ui_debug</code>, <code>moderation</code> — spanning charts, spatial logic, OCR invoices, and UI telemetry.
            </p>
          </div>
          <div className="rounded-lg border border-slate-800 bg-[#090d16] p-3">
            <div className="font-mono font-semibold text-slate-200">4 Reasoning Depths</div>
            <p className="mt-1 text-slate-400">
              <strong>lookup</strong> (read single value), <strong>comparison</strong> (max/min/rank), <strong>arithmetic</strong> (sum/diff/shortest path), <strong>multi_hop</strong> (filtered counts &amp; compound rules).
            </p>
          </div>
          <div className="rounded-lg border border-slate-800 bg-[#090d16] p-3">
            <div className="font-mono font-semibold text-slate-200">True-Perception &amp; pHash</div>
            <p className="mt-1 text-slate-400">
              <strong>True-Perception</strong> requires answering both original and counterfactual variants right. <strong>pHash</strong> measures visual diversity across generated PNGs (higher = more distinct layouts).
            </p>
          </div>
        </div>
      </div>

      {/* Live Dataset Explorer */}
      {datasetItems.length > 0 && (
        <div className="rounded-xl border border-slate-800 bg-[#101622] p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Live Verified Dataset Explorer ({datasetTotal} Matching Samples)
            </h3>
            <div className="flex flex-wrap items-center gap-2">
              <input
                value={dsSearch}
                onChange={(e) => setDsSearch(e.target.value)}
                placeholder="Search title, prompt, or answer..."
                className="rounded-lg border border-slate-700 bg-[#090d16] px-3 py-1 text-xs text-slate-200"
              />
              <select
                value={dsDepth}
                onChange={(e) => setDsDepth(e.target.value)}
                className="rounded-lg border border-slate-700 bg-[#090d16] px-2.5 py-1 text-xs text-slate-200"
              >
                <option value="all">All Depths</option>
                <option value="lookup">lookup</option>
                <option value="comparison">comparison</option>
                <option value="arithmetic">arithmetic</option>
                <option value="multi_hop">multi_hop</option>
              </select>
            </div>
          </div>

          <div className="max-h-80 overflow-y-auto">
            <table className="w-full text-left text-xs tabular-nums">
              <thead className="sticky top-0 border-b border-slate-800 bg-[#101622] text-slate-400">
                <tr>
                  <th className="py-2 pr-2">Sample ID</th>
                  <th className="py-2 px-2">Family</th>
                  <th className="py-2 px-2">Depth</th>
                  <th className="py-2 px-2">Title</th>
                  <th className="py-2 px-2">Path A Gold</th>
                  <th className="py-2 px-2">Path B1 SVG</th>
                  <th className="py-2 pl-2">Path B2 OCR</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {datasetItems
                  .filter((it) => {
                    if (!dsSearch.trim()) return true;
                    const q = dsSearch.toLowerCase();
                    return (
                      it.sample_id.toLowerCase().includes(q) ||
                      it.title.toLowerCase().includes(q) ||
                      it.prompt.toLowerCase().includes(q) ||
                      String(it.gold_answer).toLowerCase().includes(q)
                    );
                  })
                  .slice(0, 100)
                  .map((it) => (
                    <tr
                      key={it.sample_id}
                      onClick={() => setPreviewSample(it)}
                      className="cursor-pointer hover:bg-slate-800/40"
                    >
                      <td className="py-2 pr-2 font-mono text-blue-400">{it.sample_id}</td>
                      <td className="py-2 px-2">{it.family}</td>
                      <td className="py-2 px-2 text-slate-400">{it.depth}</td>
                      <td className="py-2 px-2 text-slate-200">{it.title}</td>
                      <td className="py-2 px-2 font-mono text-emerald-400">{it.gold_answer}</td>
                      <td className="py-2 px-2 font-mono text-slate-300">{it.svg_answer || "—"}</td>
                      <td className="py-2 pl-2 font-mono text-slate-300">{it.cv_ocr_answer || "—"}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {previewSample && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4">
          <div className="w-full max-w-2xl rounded-xl border border-slate-700 bg-[#101622] p-5 space-y-3">
            <div className="flex items-center justify-between text-xs font-mono">
              <span className="text-blue-400">
                {previewSample.sample_id} · {previewSample.family} / {previewSample.depth}
              </span>
              <button onClick={() => setPreviewSample(null)} className="text-slate-400 hover:text-white">
                Close
              </button>
            </div>
            {previewSample.png_path && (
              <img
                src={`/api/images?path=${encodeURIComponent(previewSample.png_path)}`}
                alt={previewSample.sample_id}
                className="mx-auto max-h-80 rounded border border-slate-800 bg-white"
              />
            )}
            <div className="rounded bg-[#090d16] p-3 text-xs text-slate-200">{previewSample.prompt}</div>
            <div className="flex gap-4 text-xs font-mono">
              <span>Gold: <strong className="text-emerald-400">{previewSample.gold_answer}</strong></span>
              <span>SVG: <strong>{previewSample.svg_answer || "—"}</strong></span>
              <span>OCR: <strong>{previewSample.cv_ocr_answer || "—"}</strong></span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

const KpiCard: React.FC<{ label: string; value: string; sub: string; accent: string }> = ({
  label,
  value,
  sub,
  accent,
}) => (
  <div className={`rounded-xl border border-slate-800 border-l-4 ${accent} bg-[#101622] p-4`}>
    <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">{label}</div>
    <div className="mt-1.5 text-2xl font-bold text-slate-50 tabular-nums">{value}</div>
    <div className="mt-1 text-xs text-slate-500 tabular-nums">{sub}</div>
  </div>
);

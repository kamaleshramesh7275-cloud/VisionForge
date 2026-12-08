import React, { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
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

interface Props {
  report: Record<string, any>;
  diversity: Record<string, any>;
  minTpSla: number;
  maxTrapSla: number;
  onQuickSweep: () => void;
}

const MODEL_COLORS = ["#3b82f6", "#10b981", "#f59e0b", "#8b5cf6", "#06b6d4", "#ef4444"];

export const OverviewTab: React.FC<Props> = ({
  report,
  diversity,
  minTpSla,
  maxTrapSla,
  onQuickSweep,
}) => {
  const modelsMap: Record<string, any> = report?.models || {};
  const modelNames = Object.keys(modelsMap);
  const [focusModel, setFocusModel] = useState<string>(modelNames[0] || "");
  const [filterFam, setFilterFam] = useState<string>("all");
  const [selectedTrial, setSelectedTrial] = useState<any>(null);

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

  if (modelNames.length === 0 && !diversity?.total_generated) {
    return (
      <div className="rounded-xl border border-slate-800 bg-[#101622] p-8 text-center">
        <h3 className="text-base font-semibold text-slate-100">No Local Evaluation Runs Found</h3>
        <p className="mt-2 text-sm text-slate-400">
          Initialize a 60-sample verified benchmark and 3-model evaluation sweep to populate all charts.
        </p>
        <button
          onClick={onQuickSweep}
          className="mt-4 rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-500"
        >
          Initialize Demo Data (60 Samples &amp; 3-Model Eval)
        </button>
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
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <label className="text-xs font-medium uppercase tracking-wider text-slate-400">
            Focus Model
          </label>
          <select
            value={activeModel}
            onChange={(e) => setFocusModel(e.target.value)}
            className="rounded-lg border border-slate-700 bg-[#101622] px-3 py-1.5 text-sm text-slate-100"
          >
            {modelNames.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>
        </div>
        {familiesAvail.length > 0 && (
          <div className="flex items-center gap-3">
            <label className="text-xs font-medium uppercase tracking-wider text-slate-400">
              Filter Family
            </label>
            <select
              value={filterFam}
              onChange={(e) => setFilterFam(e.target.value)}
              className="rounded-lg border border-slate-700 bg-[#101622] px-3 py-1.5 text-sm text-slate-100"
            >
              <option value="all">All Families</option>
              {familiesAvail.map((f) => (
                <option key={f} value={f}>
                  {f}
                </option>
              ))}
            </select>
          </div>
        )}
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
            Adaptive Staircase Trajectory · {activeModel}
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

      {/* Charts Row 2 */}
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
                                : "bg-blue-500/15 text-blue-300 border border-blue-500/30"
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

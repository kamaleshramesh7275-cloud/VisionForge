import React, { useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { PageGuide } from "./PageGuide";

interface Props {
  report: Record<string, any>;
}

export const DiagnosticsTab: React.FC<Props> = ({ report }) => {
  const modelsMap: Record<string, any> = report?.models || {};
  const modelNames = Object.keys(modelsMap);
  const [selModel, setSelModel] = useState(modelNames[0] || "");
  const [filterCat, setFilterCat] = useState<string>("all");
  const active = modelsMap[selModel] ? selModel : modelNames[0] || "";

  if (!modelNames.length) {
    return (
      <div className="rounded-xl border border-slate-800 bg-[#101622] p-6 text-sm text-slate-400">
        No evaluation report loaded. Run a sweep in Live Sweep &amp; Model Hub.
      </div>
    );
  }

  const diag = modelsMap[active]?.diagnostic_card || {};
  const counts = Object.entries(diag.counts || {}).map(([name, count]) => ({ name, count }));
  const examples: any[] = diag.examples || [];

  return (
    <div className="space-y-6">
      <PageGuide
        title="Model Diagnostics"
        whatIsIt="Deep-dive error forensics view showing 2D accuracy heatmaps and categorized failure taxonomies per model."
        whatItCalculates="Per-cell accuracy across Reasoning Depth × Clutter Level, overall heatmap accuracy, and failure counts grouped into label_binding_error, axis_illusion_error, skin_flip_error, and resolution_or_reasoning_error."
        howItWorks="Evaluates each model across a 4×3 depth-by-clutter grid and classifies every failed counterfactual, invariance, and axis-trap probe into a diagnostic card with inspectable examples."
      />
      {/* 2D Failure Heatmaps */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        {modelNames.map((mn) => {
          const hm = modelsMap[mn]?.heatmap;
          if (!hm) return null;
          return (
            <div key={mn} className="rounded-xl border border-slate-800 bg-[#101622] p-4">
              <div className="mb-3 flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-200">{mn}</span>
                <span className="font-mono text-xs text-slate-400">
                  Overall {(100 * (hm.overall_accuracy ?? 0)).toFixed(1)}%
                </span>
              </div>
              <table className="w-full text-center text-[11px] tabular-nums">
                <thead>
                  <tr className="text-slate-400">
                    <th className="py-1 text-left">Depth</th>
                    {hm.cols.map((c: string) => (
                      <th key={c} className="py-1">{c}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {hm.rows.map((r: string) => (
                    <tr key={r}>
                      <td className="py-1 text-left font-mono text-slate-300">{r}</td>
                      {hm.cols.map((c: string) => {
                        const cell = hm.cells.find((x: any) => x.row_label === r && x.col_label === c);
                        const acc = cell ? cell.accuracy : 0;
                        const bg =
                          acc >= 0.8
                            ? "bg-emerald-500/25 text-emerald-300"
                            : acc >= 0.5
                            ? "bg-amber-500/25 text-amber-300"
                            : "bg-red-500/25 text-red-300";
                        return (
                          <td key={c} className="p-0.5">
                            <div className={`rounded py-1 font-mono font-semibold ${bg}`}>
                              {(100 * acc).toFixed(0)}%
                            </div>
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
        })}
      </div>

      {/* Diagnostic Card & Taxonomy */}
      <div className="rounded-xl border border-slate-800 bg-[#101622] p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Diagnostic Card &amp; Failure Taxonomy
          </h3>
          <select
            value={active}
            onChange={(e) => setSelModel(e.target.value)}
            className="rounded-lg border border-slate-700 bg-[#090d16] px-3 py-1.5 text-sm"
          >
            {modelNames.map((m) => (
              <option key={m} value={m}>{m}</option>
            ))}
          </select>
        </div>

        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          <div className="space-y-3 lg:col-span-4">
            <div className="rounded-lg border border-slate-800 border-l-4 border-l-red-500 bg-[#090d16] p-4">
              <div className="text-xs uppercase text-slate-400">Total Categorized Failures</div>
              <div className="mt-1 text-2xl font-bold text-slate-100">{diag.total_failures ?? 0}</div>
              <div className="mt-1 text-xs text-slate-400">
                Dominant: <span className="font-mono text-red-400">{diag.dominant_failure_mode || "none"}</span>
              </div>
              <div className="text-xs text-slate-400">
                Top Family: <span className="font-mono text-slate-200">{diag.top_failing_family || "N/A"}</span>
              </div>
            </div>
          </div>

          <div className="h-56 lg:col-span-8">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={counts} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis type="number" stroke="#64748b" fontSize={11} />
                <YAxis type="category" dataKey="name" stroke="#94a3b8" fontSize={11} width={170} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155" }} />
                <Bar
                  dataKey="count"
                  fill="#ef4444"
                  radius={[0, 4, 4, 0]}
                  className="cursor-pointer"
                  onClick={(data: any) => {
                    if (data?.name) setFilterCat((prev) => (prev === data.name ? "all" : data.name));
                  }}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {examples.length > 0 && (
          <div className="pt-2">
            <div className="mb-2 flex items-center justify-between">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Failure Case Gallery ({filterCat === "all" ? "All Categories" : filterCat})
              </h4>
              {filterCat !== "all" && (
                <button
                  onClick={() => setFilterCat("all")}
                  className="text-xs text-blue-400 hover:underline"
                >
                  Clear Filter
                </button>
              )}
            </div>
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
              {examples
                .filter((ex) => filterCat === "all" || ex.category === filterCat)
                .slice(0, 8)
                .map((ex, i) => (
                <div key={i} className="rounded-lg border border-slate-800 bg-[#090d16] p-3 text-xs">
                  <div className="flex justify-between font-mono">
                    <span className="text-red-400">[{ex.category}]</span>
                    <span className="text-slate-400">{ex.family}</span>
                  </div>
                  <div className="mt-1 text-slate-200">
                    Gold: <span className="font-mono text-emerald-400">{ex.gold_answer}</span> · Pred:{" "}
                    <span className="font-mono text-red-400">{ex.predicted_answer}</span>
                  </div>
                  <div className="mt-1 text-slate-400">{ex.detail}</div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

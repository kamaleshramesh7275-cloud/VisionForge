import React, { useCallback, useEffect, useState } from "react";
import { Activity, Cpu, Database, GitCompare, Layers, ShieldCheck } from "lucide-react";
import { api } from "./api";
import { AuditTab } from "./components/AuditTab";
import { DiagnosticsTab } from "./components/DiagnosticsTab";
import { DiffTab } from "./components/DiffTab";
import { FactoryTab } from "./components/FactoryTab";
import { OverviewTab } from "./components/OverviewTab";
import { SweepHubTab } from "./components/SweepHubTab";
import type { HealthInfo, ModelEntry, RunInfo, SweepJob } from "./types";

const TABS = [
  { id: "overview", label: "Executive Overview", icon: Activity },
  { id: "sweeps", label: "Live Sweep & Model Hub", icon: Cpu },
  { id: "diff", label: "Head-to-Head Diff", icon: GitCompare },
  { id: "factory", label: "Factory & Data Studio", icon: Layers },
  { id: "diagnostics", label: "Model Diagnostics", icon: Database },
  { id: "audit", label: "Ground-Truth & Audit", icon: ShieldCheck },
] as const;

type TabId = (typeof TABS)[number]["id"];

export function App() {
  const [tab, setTab] = useState<TabId>("overview");
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [runs, setRuns] = useState<RunInfo[]>([]);
  const [activeRunId, setActiveRunId] = useState<string>("");
  const [report, setReport] = useState<Record<string, any>>({});
  const [diversity, setDiversity] = useState<Record<string, any>>({});
  const [models, setModels] = useState<ModelEntry[]>([]);
  const [sweeps, setSweeps] = useState<SweepJob[]>([]);

  const [minTpSla, setMinTpSla] = useState(60);
  const [maxTrapSla, setMaxTrapSla] = useState(20);

  const loadAll = useCallback(async (runIdOverride?: string) => {
    const [h, rList, mList, sList] = await Promise.all([
      api.health(),
      api.runs(),
      api.models(),
      api.sweeps(),
    ]);
    setHealth(h);
    setRuns(rList);
    setModels(mList);
    setSweeps(sList);

    const evalRuns = rList.filter((r) => r.eval_report_path);
    const chosen = runIdOverride || activeRunId || evalRuns[0]?.run_id || "";
    if (chosen && chosen !== activeRunId) setActiveRunId(chosen);

    const [rep, div] = await Promise.all([
      api.runReport(chosen || undefined),
      api.runDiversity(),
    ]);
    setReport(rep);
    setDiversity(div);
  }, [activeRunId]);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  // Auto-poll while any sweep is running
  useEffect(() => {
    const running = sweeps.some((s) => s.status === "running");
    if (!running) return;
    const timer = setInterval(() => {
      loadAll();
    }, 2500);
    return () => clearInterval(timer);
  }, [sweeps, loadAll]);

  const handleQuickSweep = async () => {
    await api.startSweep({
      run_name: `sweep_${Date.now()}`,
      models: ["mock:strong", "mock:medium", "mock:weak"],
      families: ["bar", "line", "pie", "clock", "geometry", "grid", "graph", "detection", "ui_debug", "moderation"],
      generate_count: 60,
      staircase_steps: 12,
    });
    await loadAll();
  };

  const runningSweep = sweeps.find((s) => s.status === "running");
  const evalRuns = runs.filter((r) => r.eval_report_path);

  return (
    <div className="min-h-screen bg-[#090d16] text-slate-100">
      {/* Top Bar */}
      <header className="border-b border-slate-800 bg-[#0c121e] px-6 py-3.5">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4">
          <div>
            <div className="flex items-center gap-2.5">
              <span className="h-2.5 w-2.5 rounded-full bg-emerald-400" />
              <h1 className="text-base font-semibold tracking-tight text-slate-50">
                Visual Task Factory
              </h1>
              <span className="rounded border border-slate-700 bg-slate-800/70 px-2 py-0.5 font-mono text-[11px] text-slate-300">
                FastAPI + React
              </span>
            </div>
            <p className="mt-0.5 text-xs text-slate-400">
              Spec-First Multimodal Evaluation, Dual-Path Verification &amp; Diagnostic Workbench
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            {evalRuns.length > 0 && (
              <select
                value={activeRunId}
                onChange={(e) => {
                  setActiveRunId(e.target.value);
                  loadAll(e.target.value);
                }}
                className="rounded-lg border border-slate-700 bg-[#101622] px-3 py-1.5 text-xs text-slate-200"
              >
                {evalRuns.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    Run: {r.run_id} ({r.models.length} models)
                  </option>
                ))}
              </select>
            )}

            <div className="flex items-center gap-2 rounded-lg border border-slate-800 bg-[#101622] px-3 py-1.5 text-xs text-slate-300">
              <span>Min TP:</span>
              <input
                type="number"
                value={minTpSla}
                onChange={(e) => setMinTpSla(Number(e.target.value))}
                className="w-12 bg-transparent font-mono text-blue-400 outline-none"
              />
              <span>% · Max Trap:</span>
              <input
                type="number"
                value={maxTrapSla}
                onChange={(e) => setMaxTrapSla(Number(e.target.value))}
                className="w-12 bg-transparent font-mono text-amber-400 outline-none"
              />
              <span>%</span>
            </div>

            <button
              onClick={handleQuickSweep}
              className="rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-blue-500"
            >
              Quick Sweep (60)
            </button>
          </div>
        </div>
      </header>

      {/* Running Sweep Banner */}
      {runningSweep && (
        <div className="border-b border-blue-500/30 bg-blue-500/10 px-6 py-2">
          <div className="mx-auto flex max-w-7xl items-center justify-between text-xs text-blue-200">
            <span>
              Sweep <span className="font-mono font-semibold">{runningSweep.run_name}</span> running (
              {runningSweep.percent}%) — {runningSweep.stage}
            </span>
            <div className="h-1.5 w-48 overflow-hidden rounded-full bg-slate-800">
              <div
                className="h-full bg-blue-500 transition-all"
                style={{ width: `${runningSweep.percent}%` }}
              />
            </div>
          </div>
        </div>
      )}

      {/* Navigation */}
      <nav className="border-b border-slate-800 bg-[#090d16] px-6">
        <div className="mx-auto flex max-w-7xl gap-1 overflow-x-auto py-2">
          {TABS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => setTab(id)}
              className={`flex items-center gap-2 whitespace-nowrap rounded-lg px-3.5 py-2 text-xs font-medium transition ${
                tab === id
                  ? "bg-slate-800 text-slate-50 shadow-sm"
                  : "text-slate-400 hover:bg-slate-800/40 hover:text-slate-200"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {label}
            </button>
          ))}
        </div>
      </nav>

      {/* Content */}
      <main className="mx-auto max-w-7xl px-6 py-6">
        {tab === "overview" && (
          <OverviewTab
            report={report}
            diversity={diversity}
            minTpSla={minTpSla}
            maxTrapSla={maxTrapSla}
            onQuickSweep={handleQuickSweep}
          />
        )}
        {tab === "sweeps" && (
          <SweepHubTab
            models={models}
            families={health?.families || []}
            sweeps={sweeps}
            onRefresh={() => loadAll()}
          />
        )}
        {tab === "diff" && <DiffTab report={report} />}
        {tab === "factory" && (
          <FactoryTab
            families={health?.families || ["bar", "line", "pie", "table"]}
            palettes={health?.palettes || ["tab10", "viridis"]}
            models={models}
          />
        )}
        {tab === "diagnostics" && <DiagnosticsTab report={report} />}
        {tab === "audit" && <AuditTab />}
      </main>
    </div>
  );
}

export default App;

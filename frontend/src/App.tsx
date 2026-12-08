import React, { useCallback, useEffect, useState } from "react";
import { Activity, Compass, Cpu, Database, GitCompare, Key, Layers, PlayCircle, ShieldCheck, X } from "lucide-react";
import { api } from "./api";
import { AuditTab } from "./components/AuditTab";
import { DemoTab } from "./components/DemoTab";
import { DiagnosticsTab } from "./components/DiagnosticsTab";
import { DiffTab } from "./components/DiffTab";
import { FactoryTab } from "./components/FactoryTab";
import { OverviewTab } from "./components/OverviewTab";
import { SweepHubTab } from "./components/SweepHubTab";
import { TourBanner, WALKTHROUGH_STEPS, WelcomeModal } from "./components/WalkthroughModal";
import type { HealthInfo, KeyStatusMap, ModelEntry, RunInfo, SweepJob } from "./types";

const TABS = [
  { id: "overview", label: "Executive Overview", icon: Activity },
  { id: "demo", label: "Live Demo", icon: PlayCircle },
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

  const [showKeysModal, setShowKeysModal] = useState(false);
  const [keyStatus, setKeyStatus] = useState<KeyStatusMap>({});
  const [keyInputs, setKeyInputs] = useState<Record<string, string>>({});
  const [savingKeys, setSavingKeys] = useState(false);

  const [showWelcome, setShowWelcome] = useState<boolean>(() => {
    try {
      return localStorage.getItem("vtf_walkthrough_seen") !== "1";
    } catch {
      return true;
    }
  });
  const [tourActive, setTourActive] = useState(false);
  const [tourStep, setTourStep] = useState(0);

  const startTour = () => {
    try {
      localStorage.setItem("vtf_walkthrough_seen", "1");
    } catch {
      // ignore storage errors
    }
    setShowWelcome(false);
    setTourStep(0);
    setTourActive(true);
    setTab(WALKTHROUGH_STEPS[0].tab);
  };

  const skipWelcome = () => {
    try {
      localStorage.setItem("vtf_walkthrough_seen", "1");
    } catch {
      // ignore storage errors
    }
    setShowWelcome(false);
  };

  const goToTourStep = (nextIdx: number) => {
    if (nextIdx >= WALKTHROUGH_STEPS.length || nextIdx < 0) {
      setTourActive(false);
      return;
    }
    setTourStep(nextIdx);
    setTab(WALKTHROUGH_STEPS[nextIdx].tab);
  };

  const loadAll = useCallback(async (runIdOverride?: string) => {
    const [h, rList, mList, sList, kMap] = await Promise.all([
      api.health(),
      api.runs(),
      api.models(),
      api.sweeps(),
      api.keys(),
    ]);
    setHealth(h);
    setRuns(rList);
    setModels(mList);
    setSweeps(sList);
    setKeyStatus(kMap);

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

  const runningSweep = sweeps.find((s) => s.status === "running");

  // Real-time SSE stream while a sweep is running
  useEffect(() => {
    if (!runningSweep) return;
    const es = new EventSource(`/api/sweeps/${encodeURIComponent(runningSweep.run_name)}/stream`);
    es.onmessage = (ev) => {
      try {
        const prog: SweepJob = JSON.parse(ev.data);
        setSweeps((prev) => prev.map((s) => (s.run_name === prog.run_name ? prog : s)));
        if (prog.status === "completed" || prog.status === "failed") {
          es.close();
          loadAll(`runs/${prog.run_name}`);
        }
      } catch {
        // ignore parse errors
      }
    };
    es.onerror = () => es.close();
    return () => es.close();
  }, [runningSweep?.run_name, loadAll]);

  const handleInitDemo = async () => {
    await api.startSweep({
      run_name: `demo_${Date.now()}`,
      models: ["mock:strong", "mock:medium", "mock:weak"],
      families: ["bar", "line", "pie", "clock", "geometry", "grid"],
      generate_count: 24,
      staircase_steps: 8,
      cf_per_family: 2,
      inv_per_family: 1,
      heatmap_samples: 1,
    });
    await loadAll();
  };

  const handleQuickSweep = async () => {
    const realReady = models
      .filter((m) => m.is_real && (m.status === "ready" || m.status === "local" || m.status === "custom"))
      .map((m) => m.spec);
    const chosenModels =
      realReady.length > 0 ? realReady.slice(0, 2) : ["mock:strong", "mock:medium", "mock:weak"];

    await api.startSweep({
      run_name: `sweep_${Date.now()}`,
      models: chosenModels,
      families: ["bar", "line", "pie", "clock", "geometry", "grid"],
      generate_count: 24,
      staircase_steps: 8,
      cf_per_family: 1,
      inv_per_family: 1,
      heatmap_samples: 1,
    });
    await loadAll();
  };

  const handleSaveKeys = async () => {
    setSavingKeys(true);
    try {
      const updated = await api.saveKeys(keyInputs);
      setKeyStatus(updated);
      setKeyInputs({});
      await loadAll();
      setShowKeysModal(false);
    } finally {
      setSavingKeys(false);
    }
  };

  const evalRuns = runs.filter((r) => r.eval_report_path);
  const realReadyCount = models.filter((m) => m.is_real && m.status !== "missing_key").length;

  return (
    <div className="min-h-screen bg-[#090d16] text-slate-100">
      {/* Top Bar */}
      <header className="border-b border-slate-800 bg-[#0c121e] px-6 py-3.5">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4">
          <div>
            <div className="flex items-center gap-2.5">
              <span className={`h-2.5 w-2.5 rounded-full ${realReadyCount > 0 ? "bg-emerald-400" : "bg-amber-400"}`} />
              <h1 className="text-base font-semibold tracking-tight text-slate-50">
                Visual Task Factory
              </h1>
              <span className="rounded border border-slate-700 bg-slate-800/70 px-2 py-0.5 font-mono text-[11px] text-slate-300">
                {realReadyCount > 0 ? `${realReadyCount} Live VLM Ready` : "Offline / Mock Mode"}
              </span>
            </div>
            <p className="mt-0.5 text-xs text-slate-400">
              Spec-First Multimodal Evaluation, Dual-Path Verification &amp; Live VLM Workbench
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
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
                className="w-11 bg-transparent font-mono text-blue-400 outline-none"
              />
              <span>% · Trap:</span>
              <input
                type="number"
                value={maxTrapSla}
                onChange={(e) => setMaxTrapSla(Number(e.target.value))}
                className="w-11 bg-transparent font-mono text-amber-400 outline-none"
              />
              <span>%</span>
            </div>

            <button
              onClick={startTour}
              className="flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-3 py-1.5 text-xs font-medium text-emerald-300 hover:bg-emerald-500/20"
            >
              <Compass className="h-3.5 w-3.5" />
              Guided Tour
            </button>

            <button
              onClick={() => setShowKeysModal(true)}
              className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-[#101622] px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
            >
              <Key className="h-3.5 w-3.5 text-amber-400" />
              API Keys
            </button>

            <button
              onClick={handleQuickSweep}
              className="rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-blue-500"
            >
              {realReadyCount > 0 ? "Run Live VLM Sweep" : "Quick Sweep (60)"}
            </button>
          </div>
        </div>
      </header>

      {/* Live SSE Sweep Banner */}
      {runningSweep && (
        <div className="border-b border-blue-500/30 bg-blue-500/10 px-6 py-2">
          <div className="mx-auto flex max-w-7xl items-center justify-between text-xs text-blue-200">
            <span>
              LIVE SSE · Sweep <span className="font-mono font-semibold">{runningSweep.run_name}</span> ({runningSweep.percent}%) — {runningSweep.stage}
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

      {/* Guided Walkthrough Banner */}
      {tourActive && (
        <TourBanner
          stepIndex={tourStep}
          onPrev={() => goToTourStep(tourStep - 1)}
          onNext={() => goToTourStep(tourStep + 1)}
          onClose={() => setTourActive(false)}
        />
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
            health={health}
            runs={runs}
            activeRunId={activeRunId}
            minTpSla={minTpSla}
            maxTrapSla={maxTrapSla}
            onQuickSweep={handleInitDemo}
            onNavigate={(nextTab) => setTab(nextTab)}
          />
        )}
        {tab === "demo" && (
          <DemoTab
            onInitDemoData={handleInitDemo}
            onStartTour={startTour}
            onOpenFactory={() => setTab("factory")}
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

      {/* Runtime Provider Keys Modal */}
      {showKeysModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
          <div className="w-full max-w-lg rounded-xl border border-slate-700 bg-[#101622] p-6 shadow-2xl">
            <div className="mb-4 flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-100">
                Live VLM Provider Keys &amp; Endpoints
              </h2>
              <button onClick={() => setShowKeysModal(false)} className="text-slate-400 hover:text-slate-200">
                <X className="h-4 w-4" />
              </button>
            </div>
            <p className="mb-4 text-xs text-slate-400">
              Keys are stored in server runtime memory only (never written to git). Leave blank to keep existing values.
            </p>
            <div className="space-y-3">
              {Object.entries(keyStatus).map(([k, info]) => (
                <div key={k}>
                  <div className="mb-1 flex justify-between text-xs">
                    <span className="font-mono text-slate-300">{k}</span>
                    <span className={info.configured ? "text-emerald-400" : "text-slate-500"}>
                      {info.configured ? `Set (${info.masked})` : "Not set"}
                    </span>
                  </div>
                  <input
                    type={info.is_url ? "text" : "password"}
                    placeholder={info.is_url ? "http://127.0.0.1:11434" : `Enter ${k}...`}
                    value={keyInputs[k] || ""}
                    onChange={(e) => setKeyInputs((p) => ({ ...p, [k]: e.target.value }))}
                    className="w-full rounded-lg border border-slate-700 bg-[#090d16] px-3 py-1.5 text-xs text-slate-100"
                  />
                </div>
              ))}
            </div>
            <div className="mt-5 flex justify-end gap-2">
              <button
                onClick={() => setShowKeysModal(false)}
                className="rounded-lg border border-slate-700 px-3 py-1.5 text-xs text-slate-300"
              >
                Cancel
              </button>
              <button
                onClick={handleSaveKeys}
                disabled={savingKeys}
                className="rounded-lg bg-blue-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-blue-500"
              >
                {savingKeys ? "Saving..." : "Save & Refresh Models"}
              </button>
            </div>
          </div>
        </div>
      )}
      <WelcomeModal
        open={showWelcome}
        onAccept={startTour}
        onOpenDemo={() => {
          skipWelcome();
          setTab("demo");
        }}
        onSkip={skipWelcome}
      />
    </div>
  );
}

export default App;

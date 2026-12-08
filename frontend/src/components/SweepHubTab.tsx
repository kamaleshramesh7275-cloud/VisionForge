import React, { useState } from "react";
import { api } from "../api";
import type { ModelEntry, PingResult, SweepJob } from "../types";
import { PageGuide } from "./PageGuide";

interface Props {
  models: ModelEntry[];
  families: string[];
  sweeps: SweepJob[];
  onRefresh: () => void;
}

export const SweepHubTab: React.FC<Props> = ({ models, families, sweeps, onRefresh }) => {
  const [runName, setRunName] = useState(`sweep_${new Date().toISOString().slice(11, 19).replace(/:/g, "")}`);
  const [selModels, setSelModels] = useState<string[]>(["mock:strong", "mock:medium", "mock:weak"]);
  const [selFams, setSelFams] = useState<string[]>(families.slice(0, 8));
  const [genCount, setGenCount] = useState(60);
  const [scSteps, setScSteps] = useState(12);
  const [pings, setPings] = useState<PingResult[]>([]);
  const [pinging, setPinging] = useState(false);

  const [newProv, setNewProv] = useState("ollama");
  const [newTag, setNewTag] = useState("");
  const [newUrl, setNewUrl] = useState("");

  const toggleItem = (list: string[], val: string, setter: (v: string[]) => void) => {
    setter(list.includes(val) ? list.filter((x) => x !== val) : [...list, val]);
  };

  const handleLaunch = async () => {
    if (!selModels.length || !selFams.length) return;
    await api.startSweep({
      run_name: runName.trim() || `sweep_${Date.now()}`,
      models: selModels,
      families: selFams,
      generate_count: genCount,
      staircase_steps: scSteps,
    });
    onRefresh();
  };

  const handlePing = async () => {
    setPinging(true);
    try {
      setPings(await api.pingModels());
    } finally {
      setPinging(false);
    }
  };

  const handleAddModel = async () => {
    if (!newTag.trim()) return;
    await api.registerModel({ provider: newProv, model_name: newTag.trim(), base_url: newUrl.trim() || undefined });
    setNewTag("");
    setNewUrl("");
    onRefresh();
  };

  return (
    <div className="space-y-5">
      <PageGuide
        title="Live Sweep & Model Hub"
        whatIsIt="Async evaluation job launcher and dynamic model endpoint registry supporting Ollama, Gemini, OpenAI, Anthropic, Groq, and OpenAI-compatible URLs."
        whatItCalculates="Endpoint reachability and HTTP ping latency (ms), per-sample generation progress (%), and incremental per-model benchmark suites."
        howItWorks="Executes sweeps in a background thread writing progress.json and partial eval_report.json, streamed live to the UI over Server-Sent Events (/api/sweeps/{run}/stream)."
      />
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
      <div className="rounded-xl border border-slate-800 bg-[#101622] p-5 space-y-4">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
          Streaming Background Sweep Composer
        </h3>
        <div>
          <label className="block text-xs text-slate-400 mb-1">Run Name</label>
          <input
            value={runName}
            onChange={(e) => setRunName(e.target.value)}
            className="w-full rounded-lg border border-slate-700 bg-[#090d16] px-3 py-2 text-sm text-slate-100"
          />
        </div>
        <div>
          <label className="block text-xs text-slate-400 mb-1.5">Target Models</label>
          <div className="flex flex-wrap gap-2">
            {models.map((m) => (
              <button
                key={m.spec}
                type="button"
                onClick={() => toggleItem(selModels, m.spec, setSelModels)}
                className={`rounded-md border px-2.5 py-1 text-xs font-mono ${
                  selModels.includes(m.spec)
                    ? "border-blue-500 bg-blue-500/20 text-blue-300"
                    : "border-slate-700 bg-[#090d16] text-slate-400"
                }`}
              >
                {m.spec}
              </button>
            ))}
          </div>
        </div>
        <div>
          <label className="block text-xs text-slate-400 mb-1.5">Task Families</label>
          <div className="flex flex-wrap gap-1.5">
            {families.map((f) => (
              <button
                key={f}
                type="button"
                onClick={() => toggleItem(selFams, f, setSelFams)}
                className={`rounded border px-2 py-1 text-xs ${
                  selFams.includes(f)
                    ? "border-emerald-500 bg-emerald-500/20 text-emerald-300"
                    : "border-slate-700 bg-[#090d16] text-slate-400"
                }`}
              >
                {f}
              </button>
            ))}
          </div>
        </div>
        <div className="grid grid-cols-2 gap-3">
          <div>
            <label className="block text-xs text-slate-400 mb-1">Dataset Samples</label>
            <input
              type="number"
              value={genCount}
              onChange={(e) => setGenCount(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-700 bg-[#090d16] px-3 py-1.5 text-sm"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Staircase Steps</label>
            <input
              type="number"
              value={scSteps}
              onChange={(e) => setScSteps(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-700 bg-[#090d16] px-3 py-1.5 text-sm"
            />
          </div>
        </div>
        <button
          onClick={handleLaunch}
          className="w-full rounded-lg bg-blue-600 py-2 text-sm font-semibold text-white hover:bg-blue-500"
        >
          Launch Streaming Background Sweep
        </button>

        {sweeps.length > 0 && (
          <div className="pt-2">
            <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">Recent Jobs</h4>
            <div className="space-y-2">
              {sweeps.slice(0, 5).map((j) => (
                <div key={j.run_name} className="rounded-lg border border-slate-800 bg-[#090d16] p-2.5 text-xs">
                  <div className="flex justify-between font-medium">
                    <span className="font-mono text-slate-200">{j.run_name}</span>
                    <span className={j.status === "completed" ? "text-emerald-400" : "text-amber-400"}>
                      {j.status.toUpperCase()} ({j.percent}%)
                    </span>
                  </div>
                  <div className="mt-1 text-slate-400">{j.stage}</div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      <div className="rounded-xl border border-slate-800 bg-[#101622] p-5 space-y-4">
        <div className="flex items-center justify-between">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Dynamic Model Registry &amp; Endpoint Ping
          </h3>
          <button
            onClick={handlePing}
            disabled={pinging}
            className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
          >
            {pinging ? "Pinging..." : "Ping All Endpoints"}
          </button>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr>
                <th className="py-2">Spec</th>
                <th className="py-2">Provider</th>
                <th className="py-2">Status</th>
                {pings.length > 0 && <th className="py-2">Ping</th>}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {models.map((m) => {
                const p = pings.find((x) => x.spec === m.spec);
                return (
                  <tr key={m.spec}>
                    <td className="py-2 font-mono text-slate-200">{m.spec}</td>
                    <td className="py-2 text-slate-400">{m.provider}</td>
                    <td className="py-2">
                      <span
                        className={`rounded px-2 py-0.5 font-mono text-[11px] ${
                          m.status === "missing_key"
                            ? "bg-amber-500/10 text-amber-400"
                            : "bg-emerald-500/10 text-emerald-400"
                        }`}
                      >
                        {m.status}
                      </span>
                    </td>
                    {pings.length > 0 && (
                      <td className="py-2 font-mono text-[11px] text-slate-300">
                        {p ? `${p.online ? "ONLINE" : "OFFLINE"} (${p.latency_ms}ms)` : "—"}
                      </td>
                    )}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="border-t border-slate-800 pt-4 space-y-2">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400">Register Custom Model</h4>
          <div className="grid grid-cols-3 gap-2">
            <select
              value={newProv}
              onChange={(e) => setNewProv(e.target.value)}
              className="rounded-lg border border-slate-700 bg-[#090d16] px-2 py-1.5 text-xs"
            >
              <option value="ollama">ollama</option>
              <option value="compat">compat (OpenAI-Compatible)</option>
              <option value="gemini">gemini</option>
              <option value="openai">openai</option>
              <option value="anthropic">anthropic</option>
              <option value="groq">groq</option>
            </select>
            <input
              placeholder="Model tag (e.g. gpt-4o)"
              value={newTag}
              onChange={(e) => setNewTag(e.target.value)}
              className="rounded-lg border border-slate-700 bg-[#090d16] px-2 py-1.5 text-xs"
            />
            <input
              placeholder="Base URL (optional)"
              value={newUrl}
              onChange={(e) => setNewUrl(e.target.value)}
              className="rounded-lg border border-slate-700 bg-[#090d16] px-2 py-1.5 text-xs"
            />
          </div>
          <button
            onClick={handleAddModel}
            className="rounded-lg border border-blue-500/40 bg-blue-500/10 px-3 py-1.5 text-xs font-medium text-blue-300 hover:bg-blue-500/20"
          >
            Save Custom Endpoint
          </button>
        </div>
      </div>
    </div>
    </div>
  );
};

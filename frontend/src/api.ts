import type {
  GeneratedTask,
  HealthInfo,
  KeyStatusMap,
  ModelEntry,
  PingResult,
  ProbeResult,
  RunInfo,
  SweepJob,
} from "./types";

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => req<HealthInfo>("/api/health"),
  runs: () => req<RunInfo[]>("/api/runs"),
  runReport: (runId?: string) =>
    req<Record<string, any>>(`/api/runs/report${runId ? `?run_id=${encodeURIComponent(runId)}` : ""}`),
  runDiversity: (runId?: string) =>
    req<Record<string, any>>(`/api/runs/diversity${runId ? `?run_id=${encodeURIComponent(runId)}` : ""}`),
  runDataset: (params?: { family?: string; depth?: string; limit?: number }) => {
    const q = new URLSearchParams();
    if (params?.family && params.family !== "all") q.set("family", params.family);
    if (params?.depth && params.depth !== "all") q.set("depth", params.depth);
    if (params?.limit) q.set("limit", String(params.limit));
    const qs = q.toString();
    return req<{ total: number; items: any[] }>(`/api/runs/dataset${qs ? `?${qs}` : ""}`);
  },
  sweeps: () => req<SweepJob[]>("/api/sweeps"),
  startSweep: (payload: Record<string, any>) =>
    req<{ run_name: string; status: string }>("/api/sweeps", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  models: () => req<ModelEntry[]>("/api/models"),
  registerModel: (payload: { provider: string; model_name: string; base_url?: string }) =>
    req<ModelEntry[]>("/api/models", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  deleteModel: (spec: string) =>
    req<ModelEntry[]>(`/api/models?spec=${encodeURIComponent(spec)}`, { method: "DELETE" }),
  pingModels: () => req<PingResult[]>("/api/models/ping", { method: "POST" }),
  generateTask: (payload: Record<string, any>) =>
    req<GeneratedTask>("/api/tasks/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  generateTaskCsv: (formData: FormData) =>
    req<GeneratedTask>("/api/tasks/generate-csv", {
      method: "POST",
      body: formData,
    }),
  generateTaskUrl: (payload: Record<string, any>) =>
    req<GeneratedTask>("/api/tasks/generate-url", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  verifySpec: (spec: Record<string, any>, rebuild_question = true) =>
    req<GeneratedTask>("/api/tasks/verify-spec", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ spec, rebuild_question }),
    }),
  keys: () => req<KeyStatusMap>("/api/settings/keys"),
  saveKeys: (keys: Record<string, string>) =>
    req<KeyStatusMap>("/api/settings/keys", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ keys }),
    }),
  probeTask: (spec: Record<string, any>, models: string[]) =>
    req<ProbeResult[]>("/api/tasks/probe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ spec, models }),
    }),
  corruptionCheck: (count: number) =>
    req<{ tested: number; caught: number; catch_rate: number; rows: any[] }>(
      "/api/verify/corruption-check",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ count }),
      }
    ),
  spotCheck: () => req<Record<string, any>>("/api/spot-check"),
  saveSpotVerdict: (sample_id: string, verdict: "yes" | "no", notes: string, spot_path?: string) =>
    req<{ saved: boolean }>("/api/spot-check/verdict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sample_id, verdict, notes, spot_path }),
    }),
};

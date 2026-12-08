import React, { useEffect, useState } from "react";
import { api } from "../api";
import type { GeneratedTask, ModelEntry, ProbeResult } from "../types";
import { PageGuide } from "./PageGuide";

interface Props {
  families: string[];
  palettes: string[];
  models: ModelEntry[];
}

export const FactoryTab: React.FC<Props> = ({ families, palettes, models }) => {
  const [mode, setMode] = useState<"procedural" | "csv" | "url">("procedural");
  const [family, setFamily] = useState(families[0] || "bar");
  const [seed, setSeed] = useState(42);
  const [depth, setDepth] = useState("comparison");
  const [nElements, setNElements] = useState(5);
  const [minGap, setMinGap] = useState(8);
  const [clutter, setClutter] = useState(0.2);
  const [palette, setPalette] = useState(palettes[0] || "tab10");
  const [axisMode, setAxisMode] = useState("normal");

  const [task, setTask] = useState<GeneratedTask | null>(null);
  const [loading, setLoading] = useState(false);
  const [viewMode, setViewMode] = useState<"png" | "svg" | "json">("png");
  const [specJsonText, setSpecJsonText] = useState("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const realReady = models.filter((m) => m.is_real && m.status !== "missing_key").map((m) => m.spec);
  const [probeModels, setProbeModels] = useState<string[]>(
    realReady.length > 0 ? realReady.slice(0, 2) : ["mock:strong", "mock:weak"]
  );
  const [probeResults, setProbeResults] = useState<ProbeResult[]>([]);
  const [probing, setProbing] = useState(false);

  const [csvFile, setCsvFile] = useState<File | null>(null);
  const [csvTitle, setCsvTitle] = useState("Uploaded Dataset");
  const [dataUrl, setDataUrl] = useState("");

  const applyTask = (t: GeneratedTask) => {
    setTask(t);
    setSpecJsonText(JSON.stringify(t.spec, null, 2));
    setErrorMsg(null);
  };

  const generate = async () => {
    setLoading(true);
    setProbeResults([]);
    setErrorMsg(null);
    try {
      if (mode === "csv" && csvFile) {
        const fd = new FormData();
        fd.append("file", csvFile);
        fd.append("family", ["bar", "line", "pie", "table"].includes(family) ? family : "bar");
        fd.append("title", csvTitle);
        fd.append("question_depth", depth);
        fd.append("n_elements", String(nElements));
        fd.append("seed", String(seed));
        applyTask(await api.generateTaskCsv(fd));
      } else if (mode === "url" && dataUrl.trim()) {
        applyTask(
          await api.generateTaskUrl({
            url: dataUrl.trim(),
            family: ["bar", "line", "pie", "table"].includes(family) ? family : "bar",
            title: csvTitle,
            question_depth: depth,
            n_elements: nElements,
            seed,
          })
        );
      } else {
        applyTask(
          await api.generateTask({
            family,
            seed,
            knobs: {
              n_elements: nElements,
              min_value_gap: minGap,
              clutter_level: clutter,
              palette,
              axis_mode: axisMode,
              question_depth: depth,
            },
          })
        );
      }
    } catch (err: any) {
      setErrorMsg(err?.message || "Generation failed");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    generate();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleVerifyEditedSpec = async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const parsed = JSON.parse(specJsonText);
      applyTask(await api.verifySpec(parsed, true));
      setViewMode("png");
    } catch (err: any) {
      setErrorMsg(err?.message || "Invalid JSON or verification error");
    } finally {
      setLoading(false);
    }
  };

  const runProbe = async () => {
    if (!task || !probeModels.length) return;
    setProbing(true);
    try {
      setProbeResults(await api.probeTask(task.spec, probeModels));
    } finally {
      setProbing(false);
    }
  };

  const toggleProbeModel = (spec: string) => {
    setProbeModels((prev) => (prev.includes(spec) ? prev.filter((x) => x !== spec) : [...prev, spec]));
  };

  return (
    <div className="space-y-5">
      <PageGuide
        title="Factory & Data Studio"
        whatIsIt="Interactive task synthesizer and live VLM probe supporting 12 procedural families, CSV/JSON file uploads, remote URL datasets, and inline JSON spec editing."
        whatItCalculates="Code-computed Path A gold answers, Path B1 SVG DOM geometry measurements, Path B2 OpenCV/OCR measurements, and live model latency (ms) + pass/fail verdicts."
        howItWorks="Converts knobs or tabular data into a BaseSceneSpec, runs ambiguity checks (rejecting near-ties or clipping), renders PNG + SVG, and lets you query live VLM adapters on the rendered image."
      />
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <div className="rounded-xl border border-slate-800 bg-[#101622] p-5 space-y-3 lg:col-span-4">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
          Dynamic Spec &amp; Data Controls
        </h3>

        <div className="grid grid-cols-3 gap-1.5">
          {(
            [
              ["procedural", "12 Families"],
              ["csv", "CSV / JSON"],
              ["url", "Live URL"],
            ] as const
          ).map(([id, lbl]) => (
            <button
              key={id}
              onClick={() => setMode(id)}
              className={`rounded-lg py-1.5 text-xs font-medium border ${
                mode === id
                  ? "border-blue-500 bg-blue-500/15 text-blue-300"
                  : "border-slate-700 bg-[#090d16] text-slate-400"
              }`}
            >
              {lbl}
            </button>
          ))}
        </div>

        {mode === "csv" && (
          <div className="space-y-2 rounded-lg border border-slate-800 bg-[#090d16] p-3">
            <input
              type="file"
              accept=".csv,.json"
              onChange={(e) => setCsvFile(e.target.files?.[0] || null)}
              className="w-full text-xs text-slate-300"
            />
            <input
              value={csvTitle}
              onChange={(e) => setCsvTitle(e.target.value)}
              placeholder="Chart Title"
              className="w-full rounded border border-slate-700 bg-[#101622] px-2.5 py-1.5 text-xs"
            />
          </div>
        )}

        {mode === "url" && (
          <div className="space-y-2 rounded-lg border border-slate-800 bg-[#090d16] p-3">
            <input
              value={dataUrl}
              onChange={(e) => setDataUrl(e.target.value)}
              placeholder="https://.../dataset.csv or .json"
              className="w-full rounded border border-slate-700 bg-[#101622] px-2.5 py-1.5 text-xs"
            />
            <input
              value={csvTitle}
              onChange={(e) => setCsvTitle(e.target.value)}
              placeholder="Chart Title"
              className="w-full rounded border border-slate-700 bg-[#101622] px-2.5 py-1.5 text-xs"
            />
          </div>
        )}

        <div>
          <label className="block text-xs text-slate-400 mb-1">Task Family</label>
          <select
            value={family}
            onChange={(e) => setFamily(e.target.value)}
            className="w-full rounded-lg border border-slate-700 bg-[#090d16] px-3 py-1.5 text-sm"
          >
            {(mode !== "procedural" ? ["bar", "line", "pie", "table"] : families).map((f) => (
              <option key={f} value={f}>{f}</option>
            ))}
          </select>
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="block text-xs text-slate-400 mb-1">Seed</label>
            <input
              type="number"
              value={seed}
              onChange={(e) => setSeed(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-700 bg-[#090d16] px-2.5 py-1.5 text-sm"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Depth</label>
            <select
              value={depth}
              onChange={(e) => setDepth(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-[#090d16] px-2.5 py-1.5 text-sm"
            >
              {["lookup", "comparison", "arithmetic", "multi_hop"].map((d) => (
                <option key={d} value={d}>{d}</option>
              ))}
            </select>
          </div>
        </div>

        <div>
          <label className="flex justify-between text-xs text-slate-400">
            <span>Elements</span>
            <span className="font-mono">{nElements}</span>
          </label>
          <input type="range" min={3} max={10} value={nElements} onChange={(e) => setNElements(Number(e.target.value))} className="w-full" />
        </div>

        <div>
          <label className="flex justify-between text-xs text-slate-400">
            <span>Min Value Gap</span>
            <span className="font-mono">{minGap}</span>
          </label>
          <input type="range" min={2} max={20} step={0.5} value={minGap} onChange={(e) => setMinGap(Number(e.target.value))} className="w-full" />
        </div>

        <div>
          <label className="flex justify-between text-xs text-slate-400">
            <span>Clutter Level</span>
            <span className="font-mono">{clutter}</span>
          </label>
          <input type="range" min={0} max={1} step={0.1} value={clutter} onChange={(e) => setClutter(Number(e.target.value))} className="w-full" />
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="block text-xs text-slate-400 mb-1">Palette</label>
            <select
              value={palette}
              onChange={(e) => setPalette(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-[#090d16] px-2 py-1.5 text-xs"
            >
              {palettes.map((p) => (
                <option key={p} value={p}>{p}</option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Axis Mode</label>
            <select
              value={axisMode}
              onChange={(e) => setAxisMode(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-[#090d16] px-2 py-1.5 text-xs"
            >
              {["normal", "truncated", "log", "dual"].map((a) => (
                <option key={a} value={a}>{a}</option>
              ))}
            </select>
          </div>
        </div>

        <button
          onClick={generate}
          disabled={loading}
          className="w-full rounded-lg bg-blue-600 py-2 text-sm font-semibold text-white hover:bg-blue-500"
        >
          {loading ? "Generating & Verifying..." : "Generate & Dual-Verify"}
        </button>

        {errorMsg && (
          <div className="rounded-lg border border-red-500/40 bg-red-500/10 p-2.5 text-xs text-red-300">
            {errorMsg}
          </div>
        )}
      </div>

      <div className="space-y-4 lg:col-span-8">
        {task && (
          <>
            <div className="rounded-xl border border-slate-800 bg-[#101622] p-5">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <div className="text-xs font-mono text-slate-400">
                  {task.spec.family.toUpperCase()} · {task.spec.title}
                </div>
                <div className="flex items-center gap-2">
                  {(["png", "svg", "json"] as const).map((vm) => (
                    <button
                      key={vm}
                      onClick={() => setViewMode(vm)}
                      className={`rounded px-2.5 py-1 text-[11px] font-mono uppercase ${
                        viewMode === vm ? "bg-slate-700 text-white" : "bg-[#090d16] text-slate-400"
                      }`}
                    >
                      {vm}
                    </button>
                  ))}
                  <span
                    className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                      task.verification.passed
                        ? "bg-emerald-500/15 text-emerald-400 border border-emerald-500/40"
                        : "bg-red-500/15 text-red-400 border border-red-500/40"
                    }`}
                  >
                    {task.verification.passed ? "DUAL-PATH PASSED" : "REJECTED"}
                  </span>
                </div>
              </div>

              {viewMode === "png" && (
                <img
                  src={`data:image/png;base64,${task.png_base64}`}
                  alt={task.spec.title}
                  className="mx-auto max-h-96 rounded-lg border border-slate-800 bg-white"
                />
              )}

              {viewMode === "svg" && (
                <div
                  className="mx-auto max-h-96 overflow-auto rounded-lg border border-slate-800 bg-white p-2 flex justify-center"
                  dangerouslySetInnerHTML={{ __html: task.svg_text }}
                />
              )}

              {viewMode === "json" && (
                <div className="space-y-2">
                  <textarea
                    value={specJsonText}
                    onChange={(e) => setSpecJsonText(e.target.value)}
                    rows={14}
                    className="w-full rounded-lg border border-slate-700 bg-[#090d16] p-3 font-mono text-xs text-slate-200"
                  />
                  <button
                    onClick={handleVerifyEditedSpec}
                    className="rounded-lg bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
                  >
                    Re-Render &amp; Verify Edited Spec
                  </button>
                </div>
              )}

              <div className="mt-4 rounded-lg border border-slate-800 bg-[#090d16] p-3 text-sm text-slate-200">
                <span className="font-mono text-xs text-blue-400">[{task.spec.question.depth}]</span>{" "}
                {task.spec.question.prompt}
              </div>

              <div className="mt-3 grid grid-cols-3 gap-3 text-center">
                <div className="rounded-lg border border-slate-800 bg-[#090d16] p-2.5">
                  <div className="text-[11px] uppercase text-slate-400">Path A · Gold</div>
                  <div className="mt-0.5 font-mono text-base font-bold text-slate-100">
                    {task.spec.question.gold_answer}
                  </div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-[#090d16] p-2.5">
                  <div className="text-[11px] uppercase text-slate-400">Path B1 · SVG DOM</div>
                  <div className="mt-0.5 font-mono text-base font-bold text-emerald-400">
                    {task.verification.svg_answer || "N/A"}
                  </div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-[#090d16] p-2.5">
                  <div className="text-[11px] uppercase text-slate-400">Path B2 · OpenCV/OCR</div>
                  <div className="mt-0.5 font-mono text-base font-bold text-blue-400">
                    {task.verification.cv_ocr_answer || "N/A"}
                  </div>
                </div>
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-[#101622] p-5 space-y-3">
              <div className="flex items-center justify-between">
                <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Live Single-Sample Model Probe
                </h4>
                <button
                  onClick={runProbe}
                  disabled={probing}
                  className="rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
                >
                  {probing ? "Querying..." : "Run Live Inference"}
                </button>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {models.map((m) => (
                  <button
                    key={m.spec}
                    onClick={() => toggleProbeModel(m.spec)}
                    className={`rounded border px-2 py-1 text-xs font-mono ${
                      probeModels.includes(m.spec)
                        ? "border-blue-500 bg-blue-500/20 text-blue-300"
                        : "border-slate-700 bg-[#090d16] text-slate-400"
                    }`}
                  >
                    {m.spec}
                  </button>
                ))}
              </div>
              {probeResults.length > 0 && (
                <table className="w-full text-left text-xs tabular-nums">
                  <thead className="border-b border-slate-800 text-slate-400">
                    <tr>
                      <th className="py-1.5">Model</th>
                      <th className="py-1.5">Type</th>
                      <th className="py-1.5">Predicted</th>
                      <th className="py-1.5">Gold</th>
                      <th className="py-1.5">Verdict</th>
                      <th className="py-1.5">Latency</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {probeResults.map((r) => (
                      <tr key={r.model}>
                        <td className="py-2 font-mono">{r.model}</td>
                        <td className="py-2">
                          <span className={`rounded px-1.5 py-0.5 text-[10px] font-mono ${r.is_real ? "bg-blue-500/15 text-blue-300" : "bg-slate-800 text-slate-400"}`}>
                            {r.is_real ? "LIVE VLM" : "MOCK"}
                          </span>
                        </td>
                        <td className="py-2 font-mono">{r.error ? r.error : r.predicted}</td>
                        <td className="py-2 font-mono">{r.gold}</td>
                        <td className={`py-2 font-semibold ${r.passed ? "text-emerald-400" : "text-red-400"}`}>
                          {r.passed ? "PASS" : "FAIL"}
                        </td>
                        <td className="py-2">{r.latency_ms} ms</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </>
        )}
      </div>
    </div>
    </div>
  );
};

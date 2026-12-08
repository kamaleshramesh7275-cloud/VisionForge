import React, { useEffect, useState } from "react";
import { Play, Sparkles } from "lucide-react";
import { api } from "../api";
import type { GeneratedTask, ProbeResult } from "../types";
import { PageGuide } from "./PageGuide";

interface Props {
  onInitDemoData: () => void;
  onStartTour: () => void;
  onOpenFactory: () => void;
}

const DEMO_SCENARIOS = [
  {
    id: "bar_trap",
    label: "Truncated Axis Trap",
    family: "bar",
    seed: 107,
    depth: "comparison",
    axis_mode: "truncated",
    desc: "Tests whether a VLM reads the y-axis scale instead of guessing from bar heights.",
  },
  {
    id: "ocr_invoice",
    label: "Enterprise Invoice OCR",
    family: "ocr_doc",
    seed: 308,
    depth: "arithmetic",
    axis_mode: "normal",
    desc: "Multi-item invoice arithmetic verified independently via SVG DOM & OCR.",
  },
  {
    id: "ui_incident",
    label: "Cluster Health Incident",
    family: "ui_debug",
    seed: 412,
    depth: "multi_hop",
    axis_mode: "normal",
    desc: "Multi-hop reasoning over service status badges and latency bars.",
  },
  {
    id: "graph_dag",
    label: "Microservice DAG",
    family: "graph",
    seed: 521,
    depth: "arithmetic",
    axis_mode: "normal",
    desc: "Shortest-path graph reasoning verified via contour + SVG edge geometry.",
  },
];

export const DemoTab: React.FC<Props> = ({ onInitDemoData, onStartTour, onOpenFactory }) => {
  const [activeId, setActiveId] = useState(DEMO_SCENARIOS[0].id);
  const [task, setTask] = useState<GeneratedTask | null>(null);
  const [loading, setLoading] = useState(false);
  const [probes, setProbes] = useState<ProbeResult[]>([]);
  const [probing, setProbing] = useState(false);

  const loadScenario = async (sc: (typeof DEMO_SCENARIOS)[number]) => {
    setActiveId(sc.id);
    setLoading(true);
    setProbes([]);
    try {
      const res = await api.generateTask({
        family: sc.family,
        seed: sc.seed,
        knobs: {
          n_elements: 6,
          min_value_gap: 6.0,
          clutter_level: 0.25,
          axis_mode: sc.axis_mode,
          question_depth: sc.depth,
        },
      });
      setTask(res);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadScenario(DEMO_SCENARIOS[0]);
  }, []);

  const runDemoProbe = async () => {
    if (!task) return;
    setProbing(true);
    try {
      setProbes(await api.probeTask(task.spec, ["mock:strong", "mock:medium", "mock:weak"]));
    } finally {
      setProbing(false);
    }
  };

  const activeScenario = DEMO_SCENARIOS.find((s) => s.id === activeId) || DEMO_SCENARIOS[0];

  return (
    <div className="space-y-6">
      <PageGuide
        title="Interactive Live Demo"
        whatIsIt="Instant-load showcase of Visual Task Factory's core capabilities using curated scenarios (Axis Traps, Invoice OCR, Cluster UI, Microservice DAG)."
        whatItCalculates="Live 3-way answer agreement across Path A (code-computed gold), Path B1 (SVG DOM geometry), and Path B2 (OpenCV/Tesseract OCR), plus 3-model pass/fail verdicts."
        howItWorks="Generates a seeded BaseSceneSpec on demand, renders bit-exact PNG + SVG assets, runs dual-path verification, and queries calibrated adapters in real time."
      />
      {/* Hero Banner */}
      <div className="rounded-xl border border-blue-500/30 bg-gradient-to-r from-[#101c2e] via-[#101622] to-[#0f1f2a] p-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="max-w-2xl space-y-1.5">
            <div className="inline-flex items-center gap-1.5 rounded-full border border-blue-500/30 bg-blue-500/10 px-2.5 py-0.5 text-[11px] font-semibold text-blue-300">
              <Sparkles className="h-3 w-3" /> INTERACTIVE LIVE DEMO
            </div>
            <h2 className="text-lg font-semibold text-slate-50">
              Visual Task Factory — Spec-First Multimodal Demo
            </h2>
            <p className="text-xs leading-relaxed text-slate-300">
              Click any scenario below to generate a deterministic visual task, inspect its 3-way
              ground-truth verification (Path A Code Gold vs. Path B1 SVG DOM vs. Path B2 OpenCV/OCR),
              and compare model predictions live.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              onClick={onStartTour}
              className="rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-3.5 py-2 text-xs font-semibold text-emerald-300 hover:bg-emerald-500/20"
            >
              Start 6-Step Tour
            </button>
            <button
              onClick={onInitDemoData}
              className="rounded-lg bg-blue-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-blue-500"
            >
              Populate Full Charts
            </button>
            <button
              onClick={onOpenFactory}
              className="rounded-lg border border-slate-700 bg-[#090d16] px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800"
            >
              Open Full Studio →
            </button>
          </div>
        </div>
      </div>

      {/* Scenario Selector */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {DEMO_SCENARIOS.map((sc) => (
          <button
            key={sc.id}
            onClick={() => loadScenario(sc)}
            className={`rounded-xl border p-4 text-left transition ${
              activeId === sc.id
                ? "border-blue-500 bg-blue-500/10"
                : "border-slate-800 bg-[#101622] hover:border-slate-700"
            }`}
          >
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-100">{sc.label}</span>
              <span className="font-mono text-[10px] text-blue-400">{sc.family}</span>
            </div>
            <p className="mt-1.5 text-[11px] text-slate-400">{sc.desc}</p>
          </button>
        ))}
      </div>

      {/* Live Demo Stage */}
      {task && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="rounded-xl border border-slate-800 bg-[#101622] p-5 lg:col-span-7">
            <div className="mb-3 flex items-center justify-between text-xs">
              <span className="font-mono text-slate-300">
                {activeScenario.label} · {task.spec.title}
              </span>
              <span className="rounded-full border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-0.5 font-mono text-[11px] text-emerald-300">
                {task.verification.passed ? "VERIFIED ✓" : "REJECTED"}
              </span>
            </div>
            {loading ? (
              <div className="flex h-72 items-center justify-center text-xs text-slate-400">
                Rendering &amp; verifying...
              </div>
            ) : (
              <img
                src={`data:image/png;base64,${task.png_base64}`}
                alt={task.spec.title}
                className="mx-auto max-h-80 rounded-lg border border-slate-800 bg-white"
              />
            )}
            <div className="mt-4 rounded-lg border border-slate-800 bg-[#090d16] p-3 text-xs text-slate-200">
              <strong className="text-blue-400">[{task.spec.question.depth}]</strong>{" "}
              {task.spec.question.prompt}
            </div>
          </div>

          <div className="space-y-4 lg:col-span-5">
            <div className="rounded-xl border border-slate-800 bg-[#101622] p-5 space-y-3">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                3-Way Ground-Truth Verification
              </h3>
              <div className="space-y-2 text-xs font-mono">
                <div className="flex justify-between rounded bg-[#090d16] px-3 py-2">
                  <span className="text-slate-400">Path A (Code Gold)</span>
                  <span className="font-bold text-slate-100">{task.spec.question.gold_answer}</span>
                </div>
                <div className="flex justify-between rounded bg-[#090d16] px-3 py-2">
                  <span className="text-slate-400">Path B1 (SVG DOM)</span>
                  <span className="font-bold text-emerald-400">{task.verification.svg_answer || "N/A"}</span>
                </div>
                <div className="flex justify-between rounded bg-[#090d16] px-3 py-2">
                  <span className="text-slate-400">Path B2 (OpenCV/OCR)</span>
                  <span className="font-bold text-blue-400">{task.verification.cv_ocr_answer || "N/A"}</span>
                </div>
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-[#101622] p-5 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Live Model Comparison
                </h3>
                <button
                  onClick={runDemoProbe}
                  disabled={probing}
                  className="flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
                >
                  <Play className="h-3.5 w-3.5" />
                  {probing ? "Running..." : "Test 3 Models"}
                </button>
              </div>
              {probes.length === 0 ? (
                <p className="text-xs text-slate-400">
                  Click <strong>Test 3 Models</strong> to compare calibrated strong/medium/weak predictions on this image.
                </p>
              ) : (
                <div className="space-y-2 text-xs font-mono">
                  {probes.map((p) => (
                    <div
                      key={p.model}
                      className="flex items-center justify-between rounded border border-slate-800 bg-[#090d16] px-3 py-2"
                    >
                      <span>{p.model}</span>
                      <span>Pred: {p.predicted}</span>
                      <span className={p.passed ? "text-emerald-400" : "text-red-400"}>
                        {p.passed ? "PASS" : "FAIL"}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

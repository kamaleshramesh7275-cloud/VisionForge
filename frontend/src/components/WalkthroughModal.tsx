import React from "react";
import { ArrowLeft, ArrowRight, Compass, Sparkles, X } from "lucide-react";

export type TourTab = "overview" | "factory" | "diff" | "diagnostics" | "sweeps" | "audit";

export interface WalkthroughStep {
  tab: TourTab;
  title: string;
  dataDesc: string;
  innovation: string;
  tryAction: string;
}

export const WALKTHROUGH_STEPS: WalkthroughStep[] = [
  {
    tab: "overview",
    title: "1. Executive Overview & Innovation Hub",
    dataDesc:
      "Displays verified dataset counts (240+ generated tasks across 12 families × 4 reasoning depths), True-Perception scores, and model breaking points.",
    innovation:
      "Replaces noisy single-number accuracy with multi-dimensional perception, invariance, and threshold diagnostics.",
    tryAction:
      "Click any dot on the Adaptive Staircase chart or browse the Live Dataset Explorer table at the bottom.",
  },
  {
    tab: "factory",
    title: "2. Factory & Data Studio (Spec-First + Live VLM)",
    dataDesc:
      "Generates seeded Pydantic scene specs, bit-exact PNG/SVG pairs, and supports uploading your own CSV/JSON or public URLs.",
    innovation:
      "Spec-First Dual Verification: Path A (code gold) is independently cross-checked by Path B1 (SVG DOM) and Path B2 (OpenCV/Tesseract OCR).",
    tryAction:
      "Switch between PNG / SVG / JSON tabs, edit the JSON spec live, or click 'Run Live Inference' to query real VLMs.",
  },
  {
    tab: "diff",
    title: "3. Head-to-Head Model Diff",
    dataDesc:
      "Aligns Counterfactual, Visual Invariance, and Axis-Trap probe pairs across any two evaluated models.",
    innovation:
      "2×2 Disagreement Matrix pinpoints exact visual pairs where Model A passed and Model B failed.",
    tryAction:
      "Filter by 'Disagreements Only' and click any row to inspect Variant A vs. Variant B side-by-side.",
  },
  {
    tab: "diagnostics",
    title: "4. Model Diagnostics & Failure Gallery",
    dataDesc:
      "2D accuracy heatmaps (Reasoning Depth × Clutter Level) and categorized failure counts per model.",
    innovation:
      "Automated Failure Taxonomy classifies errors into label_binding, axis_illusion, skin_flip, or resolution/reasoning errors.",
    tryAction:
      "Click any bar in the Failure Taxonomy chart to filter the Failure Case Gallery below.",
  },
  {
    tab: "sweeps",
    title: "5. Live Sweep & Dynamic Model Hub",
    dataDesc:
      "Lists all auto-discovered local Ollama tags, cloud API providers, and custom OpenAI-compatible endpoints.",
    innovation:
      "Real-time SSE streaming background sweeps update charts point-by-point as models respond.",
    tryAction:
      "Click 'Ping All Endpoints' or configure live API keys via the 'API Keys' button in the top bar.",
  },
  {
    tab: "audit",
    title: "6. Ground-Truth & Human Audit Queue",
    dataDesc:
      "Runs synthetic gold-answer corruption tests and serves the spot_check.csv human verification queue with 95% Wilson CIs.",
    innovation:
      "Proves 100% corruption catch rate—deliberately broken labels are automatically rejected before reaching evaluation.",
    tryAction:
      "Click 'Run Corruption Test' to watch the verifier catch 100% of injected errors live.",
  },
];

interface WelcomeModalProps {
  open: boolean;
  onAccept: () => void;
  onOpenDemo: () => void;
  onSkip: () => void;
}

export const WelcomeModal: React.FC<WelcomeModalProps> = ({ open, onAccept, onOpenDemo, onSkip }) => {
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-xs">
      <div className="w-full max-w-lg rounded-2xl border border-slate-700 bg-[#101622] p-6 shadow-2xl">
        <div className="flex items-start justify-between">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-blue-600/20 text-blue-400">
              <Sparkles className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-base font-semibold text-slate-50">
                Welcome to Visual Task Factory
              </h2>
              <p className="text-xs text-slate-400">
                Spec-First Multimodal Benchmark &amp; VLM Observability Workbench
              </p>
            </div>
          </div>
          <button onClick={onSkip} className="text-slate-400 hover:text-slate-200">
            <X className="h-4 w-4" />
          </button>
        </div>

        <p className="mt-4 text-sm leading-relaxed text-slate-300">
          Would you like a quick <strong>6-step interactive walkthrough</strong>? We will guide you
          through the verified dataset, core innovations (Dual-Path Verification, True-Perception
          Counterfactuals, Adaptive Staircases, Axis-Traps), and live model probing.
        </p>

        <div className="mt-4 grid grid-cols-2 gap-2.5 rounded-lg border border-slate-800 bg-[#090d16] p-3 text-xs text-slate-300">
          <div>• <strong className="text-emerald-400">12 Task Families</strong> × 4 Depths</div>
          <div>• <strong className="text-blue-400">100% Catch Rate</strong> SVG + OCR</div>
          <div>• <strong className="text-amber-400">Live VLM</strong> &amp; CSV/URL Data</div>
          <div>• <strong className="text-purple-400">Head-to-Head</strong> Error Diffs</div>
        </div>

        <div className="mt-6 flex flex-wrap justify-end gap-2.5">
          <button
            onClick={onSkip}
            className="rounded-lg border border-slate-700 px-3.5 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800"
          >
            Skip
          </button>
          <button
            onClick={onOpenDemo}
            className="rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-3.5 py-2 text-xs font-semibold text-emerald-300 hover:bg-emerald-500/20"
          >
            Go to Demo Page
          </button>
          <button
            onClick={onAccept}
            className="flex items-center gap-1.5 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-500"
          >
            <Compass className="h-4 w-4" />
            Accept &amp; Start Walkthrough
          </button>
        </div>
      </div>
    </div>
  );
};

interface TourOverlayProps {
  stepIndex: number;
  onPrev: () => void;
  onNext: () => void;
  onClose: () => void;
}

export const TourBanner: React.FC<TourOverlayProps> = ({ stepIndex, onPrev, onNext, onClose }) => {
  const step = WALKTHROUGH_STEPS[stepIndex];
  if (!step) return null;
  const isLast = stepIndex === WALKTHROUGH_STEPS.length - 1;

  return (
    <div className="border-b border-emerald-500/30 bg-gradient-to-r from-[#0f1f2e] via-[#101c2d] to-[#0f1f2e] px-6 py-3">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4">
        <div className="space-y-1 max-w-3xl">
          <div className="flex items-center gap-2">
            <span className="rounded bg-emerald-500/20 px-2 py-0.5 font-mono text-[11px] font-semibold text-emerald-300">
              WALKTHROUGH · STEP {stepIndex + 1} / {WALKTHROUGH_STEPS.length}
            </span>
            <span className="text-sm font-semibold text-slate-100">{step.title}</span>
          </div>
          <p className="text-xs text-slate-300">
            <strong className="text-blue-300">Data:</strong> {step.dataDesc}{" "}
            <strong className="text-emerald-300">Innovation:</strong> {step.innovation}{" "}
            <strong className="text-amber-300">Try it:</strong> {step.tryAction}
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={onPrev}
            disabled={stepIndex === 0}
            className="flex items-center gap-1 rounded-lg border border-slate-700 bg-[#090d16] px-3 py-1.5 text-xs text-slate-300 disabled:opacity-40"
          >
            <ArrowLeft className="h-3.5 w-3.5" /> Back
          </button>
          <button
            onClick={onNext}
            className="flex items-center gap-1 rounded-lg bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
          >
            {isLast ? "Finish Tour" : "Next Step"}
            {!isLast && <ArrowRight className="h-3.5 w-3.5" />}
          </button>
          <button
            onClick={onClose}
            className="rounded-lg border border-slate-700 px-2.5 py-1.5 text-xs text-slate-400 hover:text-slate-200"
          >
            Exit
          </button>
        </div>
      </div>
    </div>
  );
};

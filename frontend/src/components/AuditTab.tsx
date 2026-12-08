import React, { useEffect, useState } from "react";
import { api } from "../api";
import { PageGuide } from "./PageGuide";

export const AuditTab: React.FC = () => {
  const [corruptCount, setCorruptCount] = useState(24);
  const [corruptRes, setCorruptRes] = useState<any>(null);
  const [runningCorrupt, setRunningCorrupt] = useState(false);

  const [spotData, setSpotData] = useState<any>(null);
  const [selIdx, setSelIdx] = useState(0);
  const [note, setNote] = useState("");

  const loadSpot = async () => {
    const d = await api.spotCheck();
    setSpotData(d);
    if (d?.items?.[selIdx]) setNote(d.items[selIdx].notes || "");
  };

  useEffect(() => {
    loadSpot();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const runCorrupt = async () => {
    setRunningCorrupt(true);
    try {
      setCorruptRes(await api.corruptionCheck(corruptCount));
    } finally {
      setRunningCorrupt(false);
    }
  };

  const submitVerdict = async (verdict: "yes" | "no") => {
    const item = spotData?.items?.[selIdx];
    if (!item) return;
    await api.saveSpotVerdict(item.sample_id, verdict, note, spotData.path);
    await loadSpot();
    if (selIdx + 1 < (spotData?.items?.length || 0)) {
      setSelIdx(selIdx + 1);
      setNote(spotData.items[selIdx + 1]?.notes || "");
    }
  };

  const items: any[] = spotData?.items || [];
  const current = items[selIdx];

  return (
    <div className="space-y-6">
      <PageGuide
        title="Ground-Truth & Human Audit"
        whatIsIt="Verification integrity suite combining automated synthetic gold-answer corruption testing with the human spot-check review queue."
        whatItCalculates="Corruption Catch Rate (caught / tested injected errors) and Human Agreement Rate (%) with 95% Wilson score confidence intervals."
        howItWorks="Deliberately perturbs gold answers while keeping rendered images unchanged to prove the SVG + OpenCV verifier rejects corrupted labels, and persists human verdicts directly to spot_check.csv."
      />
      {/* Corruption Catch Suite */}
      <div className="rounded-xl border border-slate-800 bg-[#101622] p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Dual-Path Corruption Catch Suite
          </h3>
          <div className="flex items-center gap-3">
            <input
              type="number"
              min={8}
              max={60}
              step={4}
              value={corruptCount}
              onChange={(e) => setCorruptCount(Number(e.target.value))}
              className="w-20 rounded-lg border border-slate-700 bg-[#090d16] px-2.5 py-1.5 text-sm"
            />
            <button
              onClick={runCorrupt}
              disabled={runningCorrupt}
              className="rounded-lg bg-blue-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-blue-500"
            >
              {runningCorrupt ? "Testing..." : `Run Corruption Test (${corruptCount})`}
            </button>
          </div>
        </div>

        {corruptRes && (
          <div className="space-y-3">
            <div className="text-sm font-semibold text-emerald-400">
              Caught {corruptRes.caught} / {corruptRes.tested} injected errors (
              {(100 * corruptRes.catch_rate).toFixed(1)}%)
            </div>
            <div className="max-h-48 overflow-y-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="py-1.5">Family</th>
                    <th className="py-1.5">Original Gold</th>
                    <th className="py-1.5">Injected Gold</th>
                    <th className="py-1.5">Caught</th>
                    <th className="py-1.5">Reason</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {corruptRes.rows.map((r: any, idx: number) => (
                    <tr key={idx}>
                      <td className="py-1.5">{r.family}</td>
                      <td className="py-1.5 font-mono">{r.original_gold}</td>
                      <td className="py-1.5 font-mono text-amber-300">{r.injected_gold}</td>
                      <td className={`py-1.5 font-semibold ${r.caught ? "text-emerald-400" : "text-red-400"}`}>
                        {r.caught ? "YES" : "NO"}
                      </td>
                      <td className="py-1.5 text-slate-400">{r.reason}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>

      {/* Human Spot-Check Queue */}
      <div className="rounded-xl border border-slate-800 bg-[#101622] p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Human Spot-Check Audit Queue
          </h3>
          {spotData?.stats && (
            <div className="flex gap-4 text-xs font-mono text-slate-300">
              <span>Reviewed: {spotData.stats.reviewed} / {spotData.stats.total}</span>
              <span>
                Agreement: {spotData.stats.agreement_pct !== null ? `${spotData.stats.agreement_pct}%` : "—"}
              </span>
              <span>
                95% CI: [{spotData.stats.ci[0].toFixed(3)}, {spotData.stats.ci[1].toFixed(3)}]
              </span>
            </div>
          )}
        </div>

        {!current ? (
          <p className="text-sm text-slate-400">No spot_check.csv found yet. Run a sweep to generate samples.</p>
        ) : (
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
            <div className="lg:col-span-6">
              <img
                src={`/api/images?path=${encodeURIComponent(current.png_path)}`}
                alt={current.sample_id}
                className="w-full rounded-lg border border-slate-800 bg-white"
              />
            </div>
            <div className="space-y-3 lg:col-span-6">
              <div className="flex items-center justify-between text-xs font-mono text-slate-400">
                <span>{current.sample_id} ({current.family} / {current.depth})</span>
                <span>Sample {selIdx + 1} of {items.length}</span>
              </div>
              <div className="rounded-lg border border-slate-800 bg-[#090d16] p-3 text-sm text-slate-200">
                {current.prompt}
              </div>
              <div className="text-xs font-mono text-slate-300">
                Gold: <span className="text-emerald-400">{current.gold_answer}</span> · SVG:{" "}
                <span>{current.svg_answer || "N/A"}</span> · OCR: <span>{current.cv_ocr_answer || "N/A"}</span>
              </div>
              <input
                value={note}
                onChange={(e) => setNote(e.target.value)}
                placeholder="Reviewer notes..."
                className="w-full rounded-lg border border-slate-700 bg-[#090d16] px-3 py-2 text-sm"
              />
              <div className="grid grid-cols-2 gap-3">
                <button
                  onClick={() => submitVerdict("yes")}
                  className="rounded-lg bg-emerald-600 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
                >
                  Agree (Gold Correct)
                </button>
                <button
                  onClick={() => submitVerdict("no")}
                  className="rounded-lg bg-red-600 py-2 text-xs font-semibold text-white hover:bg-red-500"
                >
                  Disagree (Issue Found)
                </button>
              </div>
              <div className="flex justify-between pt-2">
                <button
                  onClick={() => setSelIdx(Math.max(0, selIdx - 1))}
                  className="rounded border border-slate-700 px-3 py-1 text-xs text-slate-300"
                >
                  Previous
                </button>
                <button
                  onClick={() => setSelIdx(Math.min(items.length - 1, selIdx + 1))}
                  className="rounded border border-slate-700 px-3 py-1 text-xs text-slate-300"
                >
                  Next
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

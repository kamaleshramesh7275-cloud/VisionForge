import React, { useMemo, useState } from "react";
import { PageGuide } from "./PageGuide";

interface Props {
  report: Record<string, any>;
}

export const DiffTab: React.FC<Props> = ({ report }) => {
  const modelsMap: Record<string, any> = report?.models || {};
  const modelNames = Object.keys(modelsMap);
  const [modelA, setModelA] = useState(modelNames[0] || "");
  const [modelB, setModelB] = useState(modelNames[1] || modelNames[0] || "");
  const [filter, setFilter] = useState("all");
  const [selectedPairId, setSelectedPairId] = useState<string>("");

  const rows = useMemo(() => {
    const ma = modelsMap[modelA] || {};
    const mb = modelsMap[modelB] || {};
    const out: any[] = [];
    const idx = (arr: any[]) => Object.fromEntries((arr || []).map((x) => [x.pair_id, x]));

    const cfa = idx(ma.counterfactuals?.items);
    const cfb = idx(mb.counterfactuals?.items);
    Object.entries(cfa).forEach(([pid, ia]: [string, any]) => {
      const ib = cfb[pid];
      if (ib) {
        out.push({
          pair_id: pid,
          probe: "Counterfactual",
          family: ia.family,
          detail: ia.edit_description,
          gold: `${ia.orig_gold} -> ${ia.cf_gold}`,
          pred_a: `${ia.orig_pred} -> ${ia.cf_pred}`,
          pred_b: `${ib.orig_pred} -> ${ib.cf_pred}`,
          pass_a: Boolean(ia.both_correct),
          pass_b: Boolean(ib.both_correct),
        });
      }
    });

    const inva = idx(ma.invariance?.items);
    const invb = idx(mb.invariance?.items);
    Object.entries(inva).forEach(([pid, ia]: [string, any]) => {
      const ib = invb[pid];
      if (ib) {
        out.push({
          pair_id: pid,
          probe: "Invariance",
          family: ia.family,
          detail: ia.skin_description,
          gold: ia.gold_answer,
          pred_a: `${ia.base_pred} / ${ia.reskinned_pred}`,
          pred_b: `${ib.base_pred} / ${ib.reskinned_pred}`,
          pass_a: Boolean(ia.invariant_correct),
          pass_b: Boolean(ib.invariant_correct),
        });
      }
    });

    const tra = idx(ma.axis_traps?.items);
    const trb = idx(mb.axis_traps?.items);
    Object.entries(tra).forEach(([pid, ia]: [string, any]) => {
      const ib = trb[pid];
      if (ib) {
        out.push({
          pair_id: pid,
          probe: "Axis-Trap",
          family: ia.family,
          detail: "Zero-based vs truncated axis",
          gold: ia.gold_answer,
          pred_a: `${ia.normal_pred} / ${ia.truncated_pred}`,
          pred_b: `${ib.normal_pred} / ${ib.truncated_pred}`,
          pass_a: Boolean(ia.both_correct),
          pass_b: Boolean(ib.both_correct),
        });
      }
    });
    return out;
  }, [modelsMap, modelA, modelB]);

  if (modelNames.length < 2) {
    return (
      <div className="rounded-xl border border-slate-800 bg-[#101622] p-6 text-sm text-slate-400">
        Head-to-Head Diff requires an evaluation run with at least 2 models.
      </div>
    );
  }

  const bothOk = rows.filter((r) => r.pass_a && r.pass_b).length;
  const onlyA = rows.filter((r) => r.pass_a && !r.pass_b).length;
  const onlyB = rows.filter((r) => !r.pass_a && r.pass_b).length;
  const bothFail = rows.filter((r) => !r.pass_a && !r.pass_b).length;

  const filtered = rows.filter((r) => {
    if (filter === "diff") return r.pass_a !== r.pass_b;
    if (filter === "only_a") return r.pass_a && !r.pass_b;
    if (filter === "only_b") return !r.pass_a && r.pass_b;
    if (filter === "both_fail") return !r.pass_a && !r.pass_b;
    return true;
  });

  const activePair = filtered.find((r) => r.pair_id === selectedPairId) || filtered[0];
  const pairImgs = activePair ? report?.pair_images?.[activePair.pair_id] : null;

  return (
    <div className="space-y-5">
      <PageGuide
        title="Head-to-Head Model Diff"
        whatIsIt="Side-by-side model comparison workbench aligning exact Counterfactual, Visual Invariance, and Axis-Trap probe pairs across two models."
        whatItCalculates="2×2 Disagreement Matrix counts: Both Pass, Only Baseline (Model A) Passed, Only Challenger (Model B) Passed, and Both Failed."
        howItWorks="Matches probe items by pair_id between Model A and Model B, filters to disagreements, and displays Variant A vs. Variant B images with both models' predictions."
      />
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <select
          value={modelA}
          onChange={(e) => setModelA(e.target.value)}
          className="rounded-lg border border-slate-700 bg-[#101622] px-3 py-2 text-sm"
        >
          {modelNames.map((m) => (
            <option key={m} value={m}>Baseline: {m}</option>
          ))}
        </select>
        <select
          value={modelB}
          onChange={(e) => setModelB(e.target.value)}
          className="rounded-lg border border-slate-700 bg-[#101622] px-3 py-2 text-sm"
        >
          {modelNames.map((m) => (
            <option key={m} value={m}>Challenger: {m}</option>
          ))}
        </select>
        <select
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          className="rounded-lg border border-slate-700 bg-[#101622] px-3 py-2 text-sm"
        >
          <option value="all">All Probes ({rows.length})</option>
          <option value="diff">Disagreements Only ({onlyA + onlyB})</option>
          <option value="only_a">Only {modelA} Passed ({onlyA})</option>
          <option value="only_b">Only {modelB} Passed ({onlyB})</option>
          <option value="both_fail">Both Failed ({bothFail})</option>
        </select>
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="rounded-xl border border-slate-800 bg-[#101622] p-4 lg:col-span-4">
          <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
            2×2 Disagreement Matrix
          </h3>
          <div className="grid grid-cols-2 gap-3 text-center tabular-nums">
            <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-4">
              <div className="text-xs text-slate-400">Both Pass</div>
              <div className="mt-1 text-2xl font-bold text-emerald-400">{bothOk}</div>
            </div>
            <div className="rounded-lg border border-blue-500/30 bg-blue-500/10 p-4">
              <div className="text-xs text-slate-400">Only {modelA}</div>
              <div className="mt-1 text-2xl font-bold text-blue-400">{onlyA}</div>
            </div>
            <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-4">
              <div className="text-xs text-slate-400">Only {modelB}</div>
              <div className="mt-1 text-2xl font-bold text-amber-400">{onlyB}</div>
            </div>
            <div className="rounded-lg border border-red-500/30 bg-red-500/10 p-4">
              <div className="text-xs text-slate-400">Both Fail</div>
              <div className="mt-1 text-2xl font-bold text-red-400">{bothFail}</div>
            </div>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#101622] p-4 lg:col-span-8 max-h-72 overflow-y-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr>
                <th className="py-2">Pair ID</th>
                <th className="py-2">Probe</th>
                <th className="py-2">Family</th>
                <th className="py-2">Gold</th>
                <th className="py-2">{modelA}</th>
                <th className="py-2">{modelB}</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {filtered.map((r) => (
                <tr
                  key={r.pair_id}
                  onClick={() => setSelectedPairId(r.pair_id)}
                  className={`cursor-pointer hover:bg-slate-800/40 ${
                    activePair?.pair_id === r.pair_id ? "bg-slate-800/60" : ""
                  }`}
                >
                  <td className="py-2 font-mono text-slate-200">{r.pair_id}</td>
                  <td className="py-2 text-slate-400">{r.probe}</td>
                  <td className="py-2 text-slate-400">{r.family}</td>
                  <td className="py-2 font-mono">{r.gold}</td>
                  <td className={`py-2 font-mono ${r.pass_a ? "text-emerald-400" : "text-red-400"}`}>
                    {r.pred_a}
                  </td>
                  <td className={`py-2 font-mono ${r.pass_b ? "text-emerald-400" : "text-red-400"}`}>
                    {r.pred_b}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {activePair && pairImgs && (
        <div className="rounded-xl border border-slate-800 bg-[#101622] p-5">
          <div className="mb-3 text-xs text-slate-300">
            <span className="font-mono font-semibold text-blue-400">{activePair.pair_id}</span> ·{" "}
            {activePair.probe} ({activePair.family}) · {activePair.detail}
          </div>
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div>
              <div className="mb-1 text-xs text-slate-400">Variant A (Original / Base)</div>
              <img
                src={`/api/images?path=${encodeURIComponent(pairImgs.a)}`}
                alt="Variant A"
                className="w-full rounded-lg border border-slate-800 bg-white"
              />
            </div>
            <div>
              <div className="mb-1 text-xs text-slate-400">Variant B (Counterfactual / Re-Skin / Trap)</div>
              <img
                src={`/api/images?path=${encodeURIComponent(pairImgs.b)}`}
                alt="Variant B"
                className="w-full rounded-lg border border-slate-800 bg-white"
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

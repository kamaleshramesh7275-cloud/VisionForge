import React, { useState } from "react";
import { ChevronDown, ChevronUp, Info } from "lucide-react";

interface PageGuideProps {
  title: string;
  whatIsIt: string;
  whatItCalculates: string;
  howItWorks: string;
}

export const PageGuide: React.FC<PageGuideProps> = ({
  title,
  whatIsIt,
  whatItCalculates,
  howItWorks,
}) => {
  const [open, setOpen] = useState(true);

  return (
    <div className="rounded-xl border border-slate-800 bg-[#0d1421]">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between px-4 py-2.5 text-left text-xs"
      >
        <span className="flex items-center gap-2 font-semibold text-slate-200">
          <Info className="h-3.5 w-3.5 text-blue-400" />
          {title} — Guide &amp; Calculation Methodology
        </span>
        <span className="flex items-center gap-1 text-[11px] text-slate-400">
          {open ? "Hide" : "Show"}
          {open ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
        </span>
      </button>

      {open && (
        <div className="grid grid-cols-1 gap-3 border-t border-slate-800/80 px-4 py-3 text-xs md:grid-cols-3">
          <div className="rounded-lg bg-[#090d16] p-3">
            <div className="font-mono text-[10px] font-semibold uppercase tracking-wider text-blue-400">
              What This Page Is
            </div>
            <p className="mt-1 leading-relaxed text-slate-300">{whatIsIt}</p>
          </div>
          <div className="rounded-lg bg-[#090d16] p-3">
            <div className="font-mono text-[10px] font-semibold uppercase tracking-wider text-emerald-400">
              What It Calculates
            </div>
            <p className="mt-1 leading-relaxed text-slate-300">{whatItCalculates}</p>
          </div>
          <div className="rounded-lg bg-[#090d16] p-3">
            <div className="font-mono text-[10px] font-semibold uppercase tracking-wider text-amber-400">
              How It Works
            </div>
            <p className="mt-1 leading-relaxed text-slate-300">{howItWorks}</p>
          </div>
        </div>
      )}
    </div>
  );
};

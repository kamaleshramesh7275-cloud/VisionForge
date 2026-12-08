"""FastAPI REST backend for Visual Task Factory + static SPA serving."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from pathlib import Path
from typing import Any, Literal

import httpx
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import vtf.families  # noqa: F401
from vtf.config import DEFAULT_ARTIFACTS_DIR, ROOT_DIR
from vtf.core.data_source import (
    DomainTemplate,
    build_spec_from_dataframe,
    build_spec_from_domain,
    load_custom_domains,
    save_custom_domain,
)
from vtf.core.schema import FONT_FAMILIES, PALETTE_NAMES, BaseSceneSpec, DifficultyKnobs, TaskFamilyName
from vtf.eval.adapters import create_adapter
from vtf.eval.counterfactual_eval import wilson_ci
from vtf.eval.registry import (
    ModelEntry,
    discover_models,
    discover_runs,
    get_runtime_key_status,
    ping_model_endpoint,
    remove_custom_model,
    save_custom_model,
    set_runtime_keys,
)
from vtf.eval.runner import SweepConfig, list_recent_jobs, read_sweep_progress, start_background_sweep
from vtf.families.base import get_family, list_families
from vtf.verify.cv_ocr import tesseract_available
from vtf.verify.pipeline import answers_agree, generate_and_verify, verify_sample

FRONTEND_DIST_DIR = ROOT_DIR.parent / "frontend" / "dist"

app = FastAPI(
    title="Visual Task Factory API",
    version="0.2.0",
    description="Spec-first multimodal benchmark, dual-path verifier, and diagnostic evaluation API.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class GenerateTaskRequest(BaseModel):
    family: TaskFamilyName = "bar"
    seed: int = 42
    knobs: DifficultyKnobs = Field(default_factory=DifficultyKnobs)
    domain_name: str | None = None


class ProbeRequest(BaseModel):
    spec: BaseSceneSpec
    models: list[str] = Field(default_factory=lambda: ["mock:strong", "mock:weak"])


class CorruptionCheckRequest(BaseModel):
    count: int = Field(default=24, ge=4, le=60)
    seed: int = 50


class SpotVerdictRequest(BaseModel):
    spot_path: str | None = None
    sample_id: str
    verdict: Literal["yes", "no"]
    notes: str = ""


class RegisterModelRequest(BaseModel):
    provider: Literal["ollama", "gemini", "openai", "anthropic", "groq", "compat"]
    model_name: str
    base_url: str | None = None


class RuntimeKeysRequest(BaseModel):
    keys: dict[str, str]


class VerifySpecRequest(BaseModel):
    spec: BaseSceneSpec
    rebuild_question: bool = True


class GenerateFromUrlRequest(BaseModel):
    url: str
    family: Literal["bar", "line", "pie", "table"] = "bar"
    title: str = "Live URL Dataset"
    label_col: str = ""
    value_cols: list[str] = Field(default_factory=list)
    question_depth: Literal["lookup", "comparison", "arithmetic", "multi_hop"] = "comparison"
    n_elements: int = 6
    seed: int = 42


@app.get("/api/health")
def health() -> dict[str, Any]:
    models = discover_models(DEFAULT_ARTIFACTS_DIR)
    runs = discover_runs(DEFAULT_ARTIFACTS_DIR)
    return {
        "status": "ok",
        "tesseract_available": tesseract_available(),
        "families": list_families(),
        "font_families": FONT_FAMILIES,
        "palettes": PALETTE_NAMES,
        "models_count": len(models),
        "ready_models_count": sum(1 for m in models if m.status in ("ready", "local", "custom")),
        "runs_count": len(runs),
    }


@app.get("/api/runs")
def get_runs() -> list[dict[str, Any]]:
    return [r.model_dump() for r in discover_runs(DEFAULT_ARTIFACTS_DIR)]


@app.get("/api/runs/report")
def get_run_report(run_id: str | None = None) -> dict[str, Any]:
    runs = [r for r in discover_runs(DEFAULT_ARTIFACTS_DIR) if r.eval_report_path]
    if not runs:
        return {"pair_images": {}, "models": {}}
    target = next((r for r in runs if r.run_id == run_id), runs[0])
    return json.loads(Path(target.eval_report_path).read_text(encoding="utf-8"))  # type: ignore[arg-type]


@app.get("/api/runs/diversity")
def get_run_diversity(run_id: str | None = None) -> dict[str, Any]:
    runs = [r for r in discover_runs(DEFAULT_ARTIFACTS_DIR) if r.diversity_path]
    if not runs:
        return {}
    target = next((r for r in runs if r.run_id == run_id), runs[0])
    return json.loads(Path(target.diversity_path).read_text(encoding="utf-8"))  # type: ignore[arg-type]


@app.get("/api/runs/dataset")
def get_run_dataset(
    run_id: str | None = None,
    family: str | None = None,
    depth: str | None = None,
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    runs = [r for r in discover_runs(DEFAULT_ARTIFACTS_DIR) if r.dataset_path]
    if not runs:
        return {"total": 0, "items": []}
    target = next((r for r in runs if r.run_id == run_id), runs[0])
    ds_path = Path(target.dataset_path)  # type: ignore[arg-type]
    items: list[dict[str, Any]] = []
    total = 0
    for line in ds_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        fam = rec["spec"]["family"]
        dep = rec["spec"]["knobs"]["question_depth"]
        if family and family != "all" and fam != family:
            continue
        if depth and depth != "all" and dep != depth:
            continue
        total += 1
        if len(items) < limit:
            items.append(
                {
                    "sample_id": rec["sample_id"],
                    "family": fam,
                    "depth": dep,
                    "title": rec["spec"]["title"],
                    "prompt": rec["spec"]["question"]["prompt"],
                    "gold_answer": rec["spec"]["question"]["gold_answer"],
                    "svg_answer": rec["verification"].get("svg_answer"),
                    "cv_ocr_answer": rec["verification"].get("cv_ocr_answer"),
                    "passed": rec["verification"].get("passed"),
                    "png_path": rec.get("png_path"),
                    "png_sha256": rec.get("png_sha256"),
                }
            )
    return {"run_id": target.run_id, "total": total, "items": items}


@app.get("/api/settings/keys")
def get_keys() -> dict[str, Any]:
    return get_runtime_key_status()


@app.post("/api/settings/keys")
def update_keys(req: RuntimeKeysRequest) -> dict[str, Any]:
    return set_runtime_keys(req.keys)


@app.get("/api/sweeps")
def get_sweeps() -> list[dict[str, Any]]:
    return list_recent_jobs(DEFAULT_ARTIFACTS_DIR)


@app.post("/api/sweeps")
def launch_sweep(cfg: SweepConfig) -> dict[str, Any]:
    run_dir = start_background_sweep(cfg, DEFAULT_ARTIFACTS_DIR)
    return {"run_name": cfg.run_name, "run_dir": str(run_dir), "status": "running"}


@app.get("/api/sweeps/{run_name}/stream")
async def stream_sweep(run_name: str) -> StreamingResponse:
    run_dir = DEFAULT_ARTIFACTS_DIR / "runs" / run_name

    async def _gen():
        for _ in range(180):
            prog = read_sweep_progress(run_dir)
            if prog:
                yield f"data: {json.dumps(prog)}\n\n"
                if prog.get("status") in ("completed", "failed"):
                    break
            await asyncio.sleep(1.0)

    return StreamingResponse(_gen(), media_type="text/event-stream")


@app.get("/api/models")
def get_models() -> list[dict[str, Any]]:
    return [m.model_dump() for m in discover_models(DEFAULT_ARTIFACTS_DIR)]


@app.post("/api/models")
def register_model(req: RegisterModelRequest) -> list[dict[str, Any]]:
    spec_str = f"{req.provider}:{req.model_name.strip()}"
    entry = ModelEntry(
        spec=spec_str,
        provider=req.provider,
        display_name=spec_str,
        status="custom",
        base_url=req.base_url.strip() if req.base_url else None,
    )
    save_custom_model(entry, DEFAULT_ARTIFACTS_DIR)
    return [m.model_dump() for m in discover_models(DEFAULT_ARTIFACTS_DIR)]


@app.delete("/api/models")
def delete_model(spec: str = Query(...)) -> list[dict[str, Any]]:
    remove_custom_model(spec, DEFAULT_ARTIFACTS_DIR)
    return [m.model_dump() for m in discover_models(DEFAULT_ARTIFACTS_DIR)]


@app.post("/api/models/ping")
def ping_all_models() -> list[dict[str, Any]]:
    results = []
    for entry in discover_models(DEFAULT_ARTIFACTS_DIR):
        ok, msg, ms = ping_model_endpoint(entry)
        results.append(
            {
                "spec": entry.spec,
                "provider": entry.provider,
                "online": ok,
                "detail": msg,
                "latency_ms": ms,
            }
        )
    return results


@app.get("/api/domains")
def get_domains() -> list[dict[str, Any]]:
    return [d.model_dump() for d in load_custom_domains(DEFAULT_ARTIFACTS_DIR)]


@app.post("/api/domains")
def create_domain(dom: DomainTemplate) -> list[dict[str, Any]]:
    save_custom_domain(dom, DEFAULT_ARTIFACTS_DIR)
    return [d.model_dump() for d in load_custom_domains(DEFAULT_ARTIFACTS_DIR)]


def _render_and_pack(spec: BaseSceneSpec) -> dict[str, Any]:
    require_ocr = spec.family not in ("table", "ocr_doc") or tesseract_available()
    rec, ren = generate_and_verify(spec, require_cv_ocr=require_ocr)
    return {
        "sample_id": rec.sample_id,
        "spec": spec.model_dump(mode="json"),
        "verification": rec.verification.model_dump(mode="json"),
        "png_sha256": rec.png_sha256,
        "svg_sha256": rec.svg_sha256,
        "png_base64": base64.b64encode(ren.png_bytes).decode("ascii"),
        "svg_text": ren.svg_text,
    }


@app.post("/api/tasks/generate")
def generate_task(req: GenerateTaskRequest) -> dict[str, Any]:
    if req.domain_name and req.family in ("bar", "line", "pie", "table"):
        domains = {d.name: d for d in load_custom_domains(DEFAULT_ARTIFACTS_DIR)}
        if req.domain_name in domains:
            spec = build_spec_from_domain(domains[req.domain_name], req.family, req.knobs, seed=req.seed)  # type: ignore[arg-type]
            return _render_and_pack(spec)
    fam = get_family(req.family)
    spec = fam.build_spec(seed=req.seed, knobs=req.knobs)
    return _render_and_pack(spec)


@app.post("/api/tasks/generate-csv")
async def generate_task_csv(
    file: UploadFile = File(...),
    family: Literal["bar", "line", "pie", "table"] = Form("bar"),
    title: str = Form("Uploaded Dataset"),
    label_col: str = Form(""),
    value_cols: str = Form(""),
    question_depth: Literal["lookup", "comparison", "arithmetic", "multi_hop"] = Form("comparison"),
    n_elements: int = Form(6),
    seed: int = Form(42),
) -> dict[str, Any]:
    raw = await file.read()
    fname = (file.filename or "data.csv").lower()
    df = pd.read_csv(io.BytesIO(raw)) if fname.endswith(".csv") else pd.read_json(io.BytesIO(raw))
    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded dataset is empty.")
    l_col = label_col.strip() or str(df.columns[0])
    v_cols = [c.strip() for c in value_cols.split(",") if c.strip()] or [
        str(c) for c in df.columns if str(c) != l_col
    ][:2]
    knobs = DifficultyKnobs(n_elements=max(3, min(10, n_elements)), question_depth=question_depth)
    spec = build_spec_from_dataframe(df, family, title, l_col, v_cols, knobs, seed=seed)
    return _render_and_pack(spec)


@app.post("/api/tasks/verify-spec")
def verify_edited_spec(req: VerifySpecRequest) -> dict[str, Any]:
    fam = get_family(req.spec.family)
    spec = fam.rebuild_question(req.spec) if req.rebuild_question else req.spec
    return _render_and_pack(spec)


@app.post("/api/tasks/generate-url")
def generate_task_from_url(req: GenerateFromUrlRequest) -> dict[str, Any]:
    try:
        with httpx.Client(timeout=10.0, follow_redirects=True) as client:
            r = client.get(req.url)
            r.raise_for_status()
            raw = r.content
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to fetch URL: {exc}") from exc

    is_json = req.url.lower().split("?")[0].endswith(".json") or raw.lstrip()[:1] in (b"[", b"{")
    df = pd.read_json(io.BytesIO(raw)) if is_json else pd.read_csv(io.BytesIO(raw))
    if df.empty:
        raise HTTPException(status_code=400, detail="Remote dataset is empty.")
    l_col = req.label_col.strip() or str(df.columns[0])
    v_cols = req.value_cols or [str(c) for c in df.columns if str(c) != l_col][:2]
    knobs = DifficultyKnobs(n_elements=max(3, min(10, req.n_elements)), question_depth=req.question_depth)
    spec = build_spec_from_dataframe(df, req.family, req.title, l_col, v_cols, knobs, seed=req.seed)
    return _render_and_pack(spec)


@app.post("/api/tasks/probe")
def probe_task(req: ProbeRequest) -> list[dict[str, Any]]:
    fam = get_family(req.spec.family)
    ren = fam.render(req.spec)
    out = []
    for m_spec in req.models:
        t0 = time.perf_counter()
        try:
            client = create_adapter(m_spec)
            resp = client.query(ren.png_bytes, req.spec.question)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            ok = answers_agree(req.spec.question, resp.parsed_answer)
            out.append(
                {
                    "model": client.model_name,
                    "is_real": not m_spec.startswith("mock:"),
                    "predicted": resp.parsed_answer,
                    "gold": req.spec.question.gold_answer,
                    "passed": ok,
                    "latency_ms": dt_ms,
                    "raw_output": resp.raw_text[:240],
                    "error": None,
                }
            )
        except Exception as exc:
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            out.append(
                {
                    "model": m_spec,
                    "is_real": not m_spec.startswith("mock:"),
                    "predicted": "ERROR",
                    "gold": req.spec.question.gold_answer,
                    "passed": False,
                    "latency_ms": dt_ms,
                    "raw_output": "",
                    "error": str(exc),
                }
            )
    return out


@app.post("/api/verify/corruption-check")
def run_corruption_check(req: CorruptionCheckRequest) -> dict[str, Any]:
    test_fams = [f for f in list_families() if f not in ("table", "ocr_doc") or tesseract_available()]
    caught = 0
    total = 0
    rows = []
    for idx in range(req.count):
        fn = test_fams[idx % len(test_fams)]
        f_obj = get_family(fn)
        sp = f_obj.build_spec(seed=req.seed + idx, knobs=DifficultyKnobs(n_elements=5, min_value_gap=6.0))
        rnd = f_obj.render(sp)
        if not verify_sample(sp, rnd, require_cv_ocr=True).passed:
            continue
        q = sp.question.model_copy()
        orig_gold = q.gold_answer
        if q.answer_type == "number" and q.numeric_value is not None:
            q.numeric_value += 17.0
            q.gold_answer = str(int(round(q.numeric_value)))
        else:
            q.gold_answer = "CORRUPT_LABEL"
        res = verify_sample(sp.model_copy(update={"question": q}), rnd, require_cv_ocr=True)
        total += 1
        if not res.passed:
            caught += 1
        rows.append(
            {
                "family": fn,
                "original_gold": orig_gold,
                "injected_gold": q.gold_answer,
                "caught": not res.passed,
                "reason": res.rejection_reason or "",
            }
        )
    return {
        "tested": total,
        "caught": caught,
        "catch_rate": round(caught / max(1, total), 4),
        "rows": rows,
    }


def _resolve_spot_path(spot_path: str | None) -> Path:
    if spot_path:
        return Path(spot_path)
    runs = [r for r in discover_runs(DEFAULT_ARTIFACTS_DIR) if r.spot_check_path]
    if runs and runs[0].spot_check_path:
        return Path(runs[0].spot_check_path)
    return DEFAULT_ARTIFACTS_DIR / "benchmark" / "spot_check.csv"


@app.get("/api/spot-check")
def get_spot_check(spot_path: str | None = None) -> dict[str, Any]:
    p = _resolve_spot_path(spot_path)
    if not p.exists():
        return {"exists": False, "path": str(p), "stats": {"total": 0, "reviewed": 0, "agrees": 0, "ci": [0.0, 0.0]}, "items": []}
    df = pd.read_csv(p, dtype=str).fillna("")
    rev = df[df["human_agrees (yes/no)"].isin(["yes", "no"])]
    agrees = int((rev["human_agrees (yes/no)"] == "yes").sum())
    n_rev = len(rev)
    ci_lo, ci_hi = wilson_ci(agrees, n_rev)
    items = []
    for _, r in df.iterrows():
        items.append(
            {
                "sample_id": r["sample_id"],
                "family": r["family"],
                "depth": r["depth"],
                "png_path": r["png_path"],
                "prompt": r["prompt"],
                "gold_answer": r["gold_answer"],
                "svg_answer": r["svg_answer"],
                "cv_ocr_answer": r["cv_ocr_answer"],
                "verdict": r["human_agrees (yes/no)"],
                "notes": r["notes"],
            }
        )
    return {
        "exists": True,
        "path": str(p),
        "stats": {
            "total": len(df),
            "reviewed": n_rev,
            "agrees": agrees,
            "agreement_pct": round(100.0 * agrees / n_rev, 1) if n_rev else None,
            "ci": [ci_lo, ci_hi],
        },
        "items": items,
    }


@app.post("/api/spot-check/verdict")
def post_spot_verdict(req: SpotVerdictRequest) -> dict[str, Any]:
    p = _resolve_spot_path(req.spot_path)
    if not p.exists():
        raise HTTPException(status_code=404, detail="spot_check.csv not found")
    df = pd.read_csv(p, dtype=str).fillna("")
    matches = df.index[df["sample_id"] == req.sample_id]
    if len(matches) == 0:
        raise HTTPException(status_code=404, detail=f"Sample {req.sample_id} not found")
    idx = int(matches[0])
    df.at[idx, "human_agrees (yes/no)"] = req.verdict
    df.at[idx, "notes"] = req.notes
    df.to_csv(p, index=False)
    return {"saved": True, "sample_id": req.sample_id, "verdict": req.verdict}


@app.get("/api/images")
def get_image(path: str = Query(...)) -> FileResponse:
    target = Path(path).resolve()
    art_root = DEFAULT_ARTIFACTS_DIR.resolve()
    if not str(target).startswith(str(art_root)) or not target.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(target, media_type="image/png")


if FRONTEND_DIST_DIR.exists() and (FRONTEND_DIST_DIR / "index.html").exists():
    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}", response_class=HTMLResponse)
    def serve_spa(full_path: str) -> Any:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = FRONTEND_DIST_DIR / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST_DIR / "index.html")

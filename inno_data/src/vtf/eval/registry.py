"""Dynamic model endpoint discovery and evaluation run registry."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from vtf.config import DEFAULT_ARTIFACTS_DIR
from vtf.eval.adapters import list_ollama_models


class ModelEntry(BaseModel):
    """Registered VLM endpoint or mock profile with live availability metadata."""

    spec: str
    provider: str
    display_name: str
    status: str  # "ready", "missing_key", "local", "custom"
    is_real: bool = True
    base_url: str | None = None
    api_key_env: str | None = None


class RunInfo(BaseModel):
    """Discovered evaluation or benchmark run under artifacts_out."""

    run_id: str
    run_dir: str
    eval_report_path: str | None = None
    dataset_path: str | None = None
    diversity_path: str | None = None
    spot_check_path: str | None = None
    models: list[str] = Field(default_factory=list)
    sample_count: int = 0
    updated_at: str = ""


def _models_store_path(artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> Path:
    return artifacts_dir / "models.json"


def load_custom_models(artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> list[ModelEntry]:
    p = _models_store_path(artifacts_dir)
    if not p.exists():
        return []
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return [ModelEntry.model_validate(item) for item in raw]
    except Exception:
        return []


def save_custom_model(entry: ModelEntry, artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> list[ModelEntry]:
    existing = [m for m in load_custom_models(artifacts_dir) if m.spec != entry.spec]
    existing.append(entry)
    p = _models_store_path(artifacts_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps([m.model_dump() for m in existing], indent=2), encoding="utf-8")
    return existing


def remove_custom_model(spec: str, artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> list[ModelEntry]:
    existing = [m for m in load_custom_models(artifacts_dir) if m.spec != spec]
    p = _models_store_path(artifacts_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps([m.model_dump() for m in existing], indent=2), encoding="utf-8")
    return existing


def discover_models(artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> list[ModelEntry]:
    """Dynamically discover mock, local Ollama, cloud API, and custom-registered models."""
    entries: list[ModelEntry] = [
        ModelEntry(spec="mock:strong", provider="mock", display_name="mock:strong (Calibrated High)", status="ready", is_real=False),
        ModelEntry(spec="mock:medium", provider="mock", display_name="mock:medium (Calibrated Mid)", status="ready", is_real=False),
        ModelEntry(spec="mock:weak", provider="mock", display_name="mock:weak (Calibrated Low)", status="ready", is_real=False),
    ]

    for tag in list_ollama_models():
        entries.append(
            ModelEntry(
                spec=f"ollama:{tag}",
                provider="ollama",
                display_name=f"ollama:{tag}",
                status="local",
                base_url=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
            )
        )

    cloud_defaults = [
        ("gemini:gemini-flash-lite-latest", "gemini", "GEMINI_API_KEY"),
        ("gemini:gemini-flash-latest", "gemini", "GEMINI_API_KEY"),
        ("openai:gpt-4o-mini", "openai", "OPENAI_API_KEY"),
        ("anthropic:claude-3-5-sonnet-latest", "anthropic", "ANTHROPIC_API_KEY"),
        ("groq:meta-llama/llama-4-scout-17b-16e-instruct", "groq", "GROQ_API_KEY"),
    ]
    for spec, prov, env_var in cloud_defaults:
        has_key = bool(os.environ.get(env_var, "").strip())
        entries.append(
            ModelEntry(
                spec=spec,
                provider=prov,
                display_name=spec,
                status="ready" if has_key else "missing_key",
                api_key_env=env_var,
            )
        )

    seen = {e.spec for e in entries}
    for custom in load_custom_models(artifacts_dir):
        if custom.spec not in seen:
            entries.append(custom)
            seen.add(custom.spec)
    return entries


def ping_model_endpoint(entry: ModelEntry) -> tuple[bool, str, float]:
    """Check readiness / reachability of a registered model entry."""
    t0 = time.perf_counter()
    if entry.provider == "mock":
        return True, "Ready (Deterministic Local)", round((time.perf_counter() - t0) * 1000.0, 1)
    if entry.provider == "ollama":
        host = (entry.base_url or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        try:
            with httpx.Client(timeout=2.5) as client:
                r = client.get(f"{host}/api/tags")
                r.raise_for_status()
            return True, f"Online ({host})", round((time.perf_counter() - t0) * 1000.0, 1)
        except Exception as exc:
            return False, f"Unreachable ({exc.__class__.__name__})", round((time.perf_counter() - t0) * 1000.0, 1)
    if entry.api_key_env:
        has_key = bool(os.environ.get(entry.api_key_env, "").strip())
        dt = round((time.perf_counter() - t0) * 1000.0, 1)
        return (has_key, f"{entry.api_key_env} Configured" if has_key else f"{entry.api_key_env} Missing", dt)
    return True, "Configured", round((time.perf_counter() - t0) * 1000.0, 1)


def discover_runs(artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> list[RunInfo]:
    """Scan artifacts_out/ and artifacts_out/runs/ dynamically for eval reports & datasets."""
    if not artifacts_dir.exists():
        return []

    candidate_dirs: list[Path] = []
    for child in sorted(artifacts_dir.iterdir()):
        if not child.is_dir():
            continue
        if child.name == "runs":
            for sub in sorted(child.iterdir()):
                if sub.is_dir():
                    candidate_dirs.append(sub)
        else:
            candidate_dirs.append(child)

    runs: list[RunInfo] = []
    for d in candidate_dirs:
        eval_p = d / "eval_report.json"
        ds_p = d / "dataset.jsonl"
        div_p = d / "diversity_report.json"
        spot_p = d / "spot_check.csv"
        if not eval_p.exists() and not ds_p.exists():
            continue

        models: list[str] = []
        mtime = 0.0
        if eval_p.exists():
            mtime = max(mtime, eval_p.stat().st_mtime)
            try:
                data = json.loads(eval_p.read_text(encoding="utf-8"))
                models = list(data.get("models", {}).keys())
            except Exception:
                models = []
        sample_count = 0
        if ds_p.exists():
            mtime = max(mtime, ds_p.stat().st_mtime)
            try:
                with ds_p.open(encoding="utf-8") as fh:
                    sample_count = sum(1 for line in fh if line.strip())
            except Exception:
                sample_count = 0

        ts = datetime.fromtimestamp(mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if mtime else ""
        runs.append(
            RunInfo(
                run_id=d.name if d.parent.name != "runs" else f"runs/{d.name}",
                run_dir=str(d),
                eval_report_path=str(eval_p) if eval_p.exists() else None,
                dataset_path=str(ds_p) if ds_p.exists() else None,
                diversity_path=str(div_p) if div_p.exists() else None,
                spot_check_path=str(spot_p) if spot_p.exists() else None,
                models=models,
                sample_count=sample_count,
                updated_at=ts,
            )
        )

    runs.sort(key=lambda r: r.updated_at, reverse=True)
    return runs


MANAGED_ENV_KEYS = [
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GROQ_API_KEY",
    "OLLAMA_HOST",
    "OPENAI_COMPAT_BASE_URL",
    "OPENAI_COMPAT_API_KEY",
]


def get_runtime_key_status() -> dict[str, dict[str, Any]]:
    """Return masked status of supported VLM provider environment variables."""
    out: dict[str, dict[str, Any]] = {}
    for k in MANAGED_ENV_KEYS:
        val = os.environ.get(k, "").strip()
        masked = (val[:4] + "..." + val[-4:]) if len(val) > 10 else ("***" if val else "")
        out[k] = {"configured": bool(val), "masked": masked, "is_url": k.endswith("HOST") or k.endswith("URL")}
    return out


def set_runtime_keys(updates: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Set provider API keys / endpoints in the current process environment."""
    for k, v in updates.items():
        if k in MANAGED_ENV_KEYS:
            cleaned = v.strip()
            if cleaned:
                os.environ[k] = cleaned
    return get_runtime_key_status()

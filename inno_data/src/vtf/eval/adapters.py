"""Unified multimodal VLM adapters (OpenAI, Anthropic, Gemini, and Deterministic Mock)."""

from __future__ import annotations

import base64
import hashlib
import os
import re
import time
from abc import ABC, abstractmethod
from typing import Any

import httpx
from pydantic import BaseModel

from vtf.core.schema import QuestionSpec, SampleRecord


class VLMResponse(BaseModel):
    """Structured response from a multimodal model adapter."""

    model_name: str
    provider: str
    raw_text: str
    parsed_answer: str
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    error: str | None = None


_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")


def normalize_prediction(
    raw_text: str,
    answer_type: str,
    choices: list[str] | None = None,
) -> str:
    """Extract a canonical answer string from a VLM's free-form response."""
    txt = raw_text.strip()
    if not txt:
        return ""
    # Prefer the final non-empty line if the model included brief reasoning
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    last = lines[-1] if lines else txt
    last = re.sub(r"^(?:answer|final answer)\s*:\s*", "", last, flags=re.IGNORECASE).strip()
    last = last.strip("`\"'*. ")

    if choices:
        low_txt = last.lower()
        for ch in choices:
            if ch.lower() == low_txt:
                return ch
        for ch in choices:
            if re.search(rf"\b{re.escape(ch.lower())}\b", low_txt):
                return ch
        full_low = txt.lower()
        for ch in choices:
            if re.search(rf"\b{re.escape(ch.lower())}\b", full_low):
                return ch

    if answer_type == "number":
        matches = _NUM_RE.findall(last.replace(",", ""))
        if not matches:
            matches = _NUM_RE.findall(txt.replace(",", ""))
        if matches:
            return matches[-1]

    tm = _TIME_RE.search(last) or _TIME_RE.search(txt)
    if tm and ":" in last:
        h, m = int(tm.group(1)), int(tm.group(2))
        return f"{h:02d}:{m:02d}"

    return last


def build_eval_prompt(question: QuestionSpec) -> str:
    """Format a concise benchmark prompt requesting a crisp final answer."""
    extra = ""
    if question.choices:
        extra = f" Choose exactly one of: {', '.join(question.choices)}."
    return (
        f"{question.prompt}{extra}\n"
        "Respond with ONLY the final answer on the last line (no extra explanation)."
    )


def _post_with_retry(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any],
    timeout: float = 90.0,
    max_retries: int = 4,
) -> dict[str, Any]:
    """POST JSON with backoff on HTTP 429/503 rate limits or transient timeouts."""
    delay = 2.0
    for attempt in range(max_retries + 1):
        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(url, headers=headers, json=json_body)
                if resp.status_code in (429, 503) and attempt < max_retries:
                    retry_after = resp.headers.get("retry-after")
                    wait_s = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else delay
                    time.sleep(min(wait_s, 20.0))
                    delay *= 2.0
                    continue
                resp.raise_for_status()
                return resp.json()
        except (httpx.TimeoutException, httpx.TransportError):
            if attempt >= max_retries:
                raise
            time.sleep(min(delay, 15.0))
            delay *= 2.0
    raise RuntimeError("Exceeded max retries")


class VLMClient(ABC):
    """Base interface for all multimodal model adapters."""

    provider: str
    model_name: str

    @abstractmethod
    def query(
        self,
        png_bytes: bytes,
        question: QuestionSpec,
        sample: SampleRecord | None = None,
    ) -> VLMResponse:
        """Send an image + question to the model and return a normalized VLMResponse."""


class MockVLMAdapter(VLMClient):
    """Deterministic difficulty-sensitive simulator for offline testing & CI."""

    provider = "mock"

    PROFILES: dict[str, dict[str, float]] = {
        "strong": {"base": 0.96, "gap_break": 3.5, "clutter_pen": 0.15, "elem_break": 11.0},
        "medium": {"base": 0.88, "gap_break": 6.5, "clutter_pen": 0.28, "elem_break": 8.0},
        "weak": {"base": 0.76, "gap_break": 10.0, "clutter_pen": 0.42, "elem_break": 6.0},
    }

    def __init__(self, profile: str = "medium") -> None:
        if profile not in self.PROFILES:
            raise ValueError(f"Unknown mock profile {profile!r}. Choose from {list(self.PROFILES)}")
        self.profile = profile
        self.model_name = f"mock-{profile}"

    def _success_prob(self, sample: SampleRecord | None) -> float:
        cfg = self.PROFILES[self.profile]
        if sample is None:
            return cfg["base"]
        knobs = sample.spec.knobs
        p = cfg["base"]
        if knobs.min_value_gap < cfg["gap_break"]:
            p -= 0.45 * (cfg["gap_break"] - knobs.min_value_gap) / cfg["gap_break"]
        if knobs.n_elements > cfg["elem_break"]:
            p -= 0.12 * (knobs.n_elements - cfg["elem_break"])
        p -= cfg["clutter_pen"] * knobs.clutter_level
        p -= 0.04 * knobs.n_distractors
        if knobs.axis_mode == "truncated":
            p -= {"strong": 0.06, "medium": 0.18, "weak": 0.30}[self.profile]
        elif knobs.axis_mode in ("log", "dual"):
            p -= 0.10
        if knobs.palette == "monochrome_shade" or knobs.font_family != "DejaVu Sans":
            p -= {"strong": 0.02, "medium": 0.07, "weak": 0.14}[self.profile]
        depth_pen = {"lookup": 0.0, "comparison": 0.04, "arithmetic": 0.09, "multi_hop": 0.16}
        p -= depth_pen.get(knobs.question_depth, 0.0)
        if abs(knobs.rotation_deg) > 15.0:
            p -= {"strong": 0.03, "medium": 0.08, "weak": 0.14}[self.profile]
        return max(0.05, min(0.99, p))

    def query(
        self,
        png_bytes: bytes,
        question: QuestionSpec,
        sample: SampleRecord | None = None,
    ) -> VLMResponse:
        prob = self._success_prob(sample)
        key = f"{self.model_name}:{question.question_id}:{hashlib.sha256(png_bytes).hexdigest()[:12]}"
        u = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF

        if u <= prob:
            ans = question.gold_answer
        else:
            if question.choices:
                wrong = [c for c in question.choices if c != question.gold_answer]
                ans = wrong[0] if wrong else "UNKNOWN"
            elif question.answer_type == "number" and question.numeric_value is not None:
                ans = str(int(round(question.numeric_value + 7)))
            else:
                ans = "00:00" if ":" in question.gold_answer else "WRONG"

        return VLMResponse(
            model_name=self.model_name,
            provider=self.provider,
            raw_text=ans,
            parsed_answer=normalize_prediction(ans, question.answer_type, question.choices),
            latency_ms=1.0,
        )


class OpenAIAdapter(VLMClient):
    """OpenAI (and OpenAI-compatible) Vision adapter via Chat Completions REST API."""

    provider = "openai"

    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "") or os.environ.get("OPENAI_COMPAT_API_KEY", "")
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        if not self.api_key and "127.0.0.1" not in self.base_url and "localhost" not in self.base_url:
            raise RuntimeError("OPENAI_API_KEY is not set.")

    def query(
        self,
        png_bytes: bytes,
        question: QuestionSpec,
        sample: SampleRecord | None = None,
    ) -> VLMResponse:
        b64 = base64.b64encode(png_bytes).decode("ascii")
        prompt = build_eval_prompt(question)
        payload: dict[str, Any] = {
            "model": self.model_name,
            "temperature": 0.0,
            "max_tokens": 128,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }
            ],
        }
        t0 = time.perf_counter()
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        data = _post_with_retry(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json_body=payload,
        )
        latency = (time.perf_counter() - t0) * 1000.0
        raw = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return VLMResponse(
            model_name=self.model_name,
            provider=self.provider,
            raw_text=raw,
            parsed_answer=normalize_prediction(raw, question.answer_type, question.choices),
            latency_ms=latency,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
        )


class AnthropicAdapter(VLMClient):
    """Anthropic Vision adapter via Messages REST API."""

    provider = "anthropic"

    def __init__(self, model_name: str = "claude-3-5-sonnet-latest", api_key: str | None = None) -> None:
        self.model_name = model_name
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set.")

    def query(
        self,
        png_bytes: bytes,
        question: QuestionSpec,
        sample: SampleRecord | None = None,
    ) -> VLMResponse:
        b64 = base64.b64encode(png_bytes).decode("ascii")
        prompt = build_eval_prompt(question)
        payload = {
            "model": self.model_name,
            "max_tokens": 128,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/png", "data": b64},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
        t0 = time.perf_counter()
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                },
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        latency = (time.perf_counter() - t0) * 1000.0
        raw = "".join(blk.get("text", "") for blk in data.get("content", []) if blk.get("type") == "text")
        usage = data.get("usage", {})
        return VLMResponse(
            model_name=self.model_name,
            provider=self.provider,
            raw_text=raw,
            parsed_answer=normalize_prediction(raw, question.answer_type, question.choices),
            latency_ms=latency,
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
        )


class GeminiAdapter(VLMClient):
    """Google Gemini Vision adapter via generateContent REST API."""

    provider = "gemini"

    def __init__(self, model_name: str = "gemini-flash-lite-latest", api_key: str | None = None) -> None:
        self.model_name = model_name
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set.")

    def query(
        self,
        png_bytes: bytes,
        question: QuestionSpec,
        sample: SampleRecord | None = None,
    ) -> VLMResponse:
        b64 = base64.b64encode(png_bytes).decode("ascii")
        prompt = build_eval_prompt(question)
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent"
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/png", "data": b64}},
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 512},
        }
        t0 = time.perf_counter()
        data = _post_with_retry(
            url,
            headers={"x-goog-api-key": self.api_key},
            json_body=payload,
        )
        latency = (time.perf_counter() - t0) * 1000.0
        cands = data.get("candidates", [])
        parts = cands[0].get("content", {}).get("parts", []) if cands else []
        raw = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        usage = data.get("usageMetadata", {})
        return VLMResponse(
            model_name=self.model_name,
            provider=self.provider,
            raw_text=raw,
            parsed_answer=normalize_prediction(raw, question.answer_type, question.choices),
            latency_ms=latency,
            input_tokens=usage.get("promptTokenCount"),
            output_tokens=usage.get("candidatesTokenCount"),
        )


class OllamaAdapter(VLMClient):
    """Local Ollama Vision adapter via /api/chat REST endpoint."""

    provider = "ollama"

    def __init__(
        self,
        model_name: str = "jcyhsiao/qwen3.5cloud:latest",
        host: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model_name = model_name
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        self._transport = transport

    def query(
        self,
        png_bytes: bytes,
        question: QuestionSpec,
        sample: SampleRecord | None = None,
    ) -> VLMResponse:
        b64 = base64.b64encode(png_bytes).decode("ascii")
        prompt = build_eval_prompt(question)
        payload = {
            "model": self.model_name,
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 256},
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [b64],
                }
            ],
        }
        t0 = time.perf_counter()
        client_kwargs: dict[str, Any] = {"timeout": 120.0}
        if self._transport is not None:
            client_kwargs["transport"] = self._transport
        with httpx.Client(**client_kwargs) as client:
            resp = client.post(f"{self.host}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        latency = (time.perf_counter() - t0) * 1000.0
        raw = data.get("message", {}).get("content", "")
        return VLMResponse(
            model_name=self.model_name,
            provider=self.provider,
            raw_text=raw,
            parsed_answer=normalize_prediction(raw, question.answer_type, question.choices),
            latency_ms=latency,
            input_tokens=data.get("prompt_eval_count"),
            output_tokens=data.get("eval_count"),
        )


class GroqAdapter(VLMClient):
    """Groq Vision adapter via OpenAI-compatible Chat Completions endpoint."""

    provider = "groq"

    def __init__(
        self,
        model_name: str = "meta-llama/llama-4-scout-17b-16e-instruct",
        api_key: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.api_key = api_key or os.environ.get("GROQ_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is not set.")

    def query(
        self,
        png_bytes: bytes,
        question: QuestionSpec,
        sample: SampleRecord | None = None,
    ) -> VLMResponse:
        b64 = base64.b64encode(png_bytes).decode("ascii")
        prompt = build_eval_prompt(question)
        payload: dict[str, Any] = {
            "model": self.model_name,
            "temperature": 0.0,
            "max_tokens": 128,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }
            ],
        }
        t0 = time.perf_counter()
        data = _post_with_retry(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json_body=payload,
        )
        latency = (time.perf_counter() - t0) * 1000.0
        raw = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return VLMResponse(
            model_name=self.model_name,
            provider=self.provider,
            raw_text=raw,
            parsed_answer=normalize_prediction(raw, question.answer_type, question.choices),
            latency_ms=latency,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
        )


def list_ollama_models(host: str | None = None) -> list[str]:
    """Return locally available Ollama model names, or empty list if unreachable."""
    base = (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
    try:
        with httpx.Client(timeout=2.0) as client:
            resp = client.get(f"{base}/api/tags")
            resp.raise_for_status()
            return [m["name"] for m in resp.json().get("models", []) if "name" in m]
    except Exception:
        return []


def create_adapter(model_spec: str) -> VLMClient:
    """Instantiate a VLMClient from '<provider>:<model_or_profile>'."""
    if ":" not in model_spec:
        if model_spec in MockVLMAdapter.PROFILES:
            return MockVLMAdapter(model_spec)
        raise ValueError(f"Expected '<provider>:<model>' specification, got {model_spec!r}")
    provider, name = model_spec.split(":", 1)
    p = provider.lower().strip()
    if p == "mock":
        return MockVLMAdapter(name)
    if p == "openai":
        return OpenAIAdapter(name)
    if p == "anthropic":
        return AnthropicAdapter(name)
    if p == "gemini":
        return GeminiAdapter(name)
    if p == "groq":
        return GroqAdapter(name)
    if p == "ollama":
        return OllamaAdapter(name)
    if p == "compat":
        # Format: compat:<model>@<base_url> or compat:<model>
        if "@" in name:
            m_name, b_url = name.split("@", 1)
            return OpenAIAdapter(model_name=m_name.strip(), base_url=b_url.strip())
        return OpenAIAdapter(
            model_name=name.strip(),
            base_url=os.environ.get("OPENAI_COMPAT_BASE_URL", "http://127.0.0.1:1234/v1"),
        )
    raise ValueError(f"Unsupported VLM provider: {provider!r}")

# VisionForge — Visual Task Factory (Innodata AI Hackathon · Track 2)

A **spec-first, dynamic multimodal benchmark and VLM evaluation workbench** that generates deterministic visual tasks, independently verifies rendered ground truth via dual-path inspection (SVG DOM geometry + OpenCV/Tesseract OCR), and pinpoints model failure boundaries using adaptive staircases, minimal-pair counterfactuals, visual invariance probes, and optical-illusion axis-traps.

> **Project Root:** [`inno_data/`](inno_data/) · **Technical Report:** [`inno_data/TECHNICAL_REPORT.md`](inno_data/TECHNICAL_REPORT.md) · **Project Report:** [`inno_data/PROJECT_REPORT.md`](inno_data/PROJECT_REPORT.md) · **Demo Script:** [`inno_data/DEMO_SCRIPT.md`](inno_data/DEMO_SCRIPT.md)

---

## 1. The Solution

Instead of hand-labeling static images and reporting a single opaque accuracy number, **Visual Task Factory** (`vtf`) reverses the pipeline:

1. **Spec-First Deterministic Generation (`src/vtf/core/`, `src/vtf/families/`):**
   - Generates a seeded Pydantic scene spec (`BaseSceneSpec`) first and computes gold answers (`QuestionSpec`) directly from structured data across **4 reasoning depths** (`lookup`, `comparison`, `arithmetic`, `multi_hop`).
   - Renders bit-exact **PNG + SVG** outputs via `matplotlib` across **12 task families**: `bar`, `line`, `pie`, `table`, `graph`, `geometry`, `clock`, `grid`, `detection`, `ocr_doc`, `ui_debug`, and `moderation`.
   - Supports **dynamic CSV/JSON data ingestion** and custom domain templates (`src/vtf/core/data_source.py`) while preserving full dual-path verification.

2. **Independent Dual-Path Verification & Ambiguity Gate (`src/vtf/verify/`):**
   - **Ambiguity Gate:** Rejects near-ties (`gap < min_value_gap`), tied extrema, duplicate labels, and clipped/overlapping shapes before evaluation.
   - **Path B1 (SVG DOM Inspector):** Independently parses rendered SVG geometry, bar heights, slice angles, graph edges, and text elements.
   - **Path B2 (OpenCV + Tesseract OCR):** Independently measures rendered PNG pixels via contours, color masks, and OCR.

3. **Diagnostic Evaluation & Observability Workbench (`src/vtf/eval/`, `src/vtf/app.py`):**
   - **Adaptive 1-up / 2-down Staircase:** Shrinks `min_value_gap` or scales `n_elements` / `clutter_level` to pinpoint per-model **breaking-point thresholds** with 95% confidence intervals.
   - **Minimal-Pair Counterfactuals:** Single-edit spec mutations that flip the gold answer to separate **Raw Accuracy** from **True-Perception Score** (both variants answered correctly, 95% Wilson CI).
   - **Visual Invariance & Axis-Trap Probes:** Measures sensitivity to cosmetic re-skinning and truncated-axis optical illusions.
   - **Interactive Plotly + Streamlit Workbench:** 6-view observability UI with Executive Overview, Live Sweep & Model Hub (background streaming runner + dynamic model/endpoint registry), Head-to-Head Model Diff, Factory & Data Studio (CSV/JSON upload + Live Single-Sample Probe), Model Diagnostics, and Human Spot-Check Queue.

---

## 2. Why It Is Better Than Existing Benchmarks

| Dimension | Traditional Benchmarks (Static VQA / ChartQA) | Visual Task Factory (`VisionForge`) |
| :--- | :--- | :--- |
| **Ground-Truth Integrity** | Manual annotation prone to label noise & ambiguity | **Zero-noise spec-first gold** verified independently by **SVG DOM + OpenCV/OCR** |
| **Evaluation Granularity** | Single aggregate accuracy number | **True-Perception Score**, **Breaking-Point Thresholds**, **Axis-Trap Drop**, **Skin-Flip Rate**, & **2D Failure Heatmaps** |
| **Data Freshness & Contamination** | Static fixed images vulnerable to training leakage | **Deterministic seeded synthesis** + **Bring-Your-Own CSV/JSON** & custom domains |
| **Failure Explainability** | Uncategorized wrong answers | Automated **Failure Taxonomy** (`label_binding_error`, `axis_illusion_error`, `skin_flip_error`, `resolution_or_reasoning_error`) + side-by-side pair gallery |

---

## 3. Observed Accuracy, Validation & Efficiency

- **Automated Test Suite:** **62 / 62** `pytest` tests passing (`tests/test_determinism.py`, `test_families.py`, `test_verifier_corruption.py`, `test_eval_harness.py`, `test_dynamic_pipeline.py`).
- **Corruption Catch Rate (`vtf corruption-check --count 32`):** **29 / 29 (`100.0%`)** injected gold-answer errors caught by the dual-path verifier.
- **Dataset Generation & Diversity (`vtf generate --count 120`):**
  - **120** generated → **99** dual-path verified (`17.5%` ambiguity/verifier rejection rate)
  - Perceptual hash (`pHash`) mean distance: **`28.75`** · Template entropy: **`5.5559` bits**
- **Calibrated Suite (`vtf eval` across 10 families):**
  - `mock-strong`: `90.0%` raw accuracy · `80.0%` True-Perception · `5.25` breaking-point gap · `93.3%` invariance
  - `mock-medium`: `81.7%` raw accuracy · `66.7%` True-Perception · `9.25` breaking-point gap · `60.0%` invariance
  - `mock-weak`: `38.3%` raw accuracy · `13.3%` True-Perception · `20.75` breaking-point gap · `16.7%` invariance
- **Documented Live VLM Findings (see [`inno_data/TECHNICAL_REPORT.md`](inno_data/TECHNICAL_REPORT.md)):**
  - `gemini-flash-lite-latest`: `83.33%` True-Perception on core 6-family suite (`10.25` breaking-point gap, `100.0%` invariance); `100.0%` on extended 6-capability suite (`detection`, `ocr_doc`, `ui_debug`, `moderation`, `gen_edit`).
  - `ollama:qwen2.5vl:3b` (local open-weights): `50.0%` True-Perception (`13.167` breaking-point gap), with dominant **`axis_illusion_error`** (`0.75` accuracy drop under truncated axes).
- **Efficiency:**
  - **1-up / 2-down adaptive staircases** converge on a model's breaking point in ~12–14 trials instead of exhaustive grid sweeps.
  - **Streaming background runner** (`src/vtf/eval/runner.py`) writes incremental results per model and built-in REST adapters handle HTTP 429/503 exponential backoff.
  - Works **100% offline** with local Ollama models or calibrated mock profiles, and supports Gemini, OpenAI, Anthropic, and Groq APIs.

---

## 4. Quickstart

```powershell
cd inno_data
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 1. Run full test suite (62 tests)
pytest -v

# 2. Generate 120 verified tasks + spot_check.csv + diversity_report.json
vtf generate --count 120 --out artifacts_out/benchmark

# 3. Verify gold-answer corruption catch rate
vtf corruption-check --count 32

# 4. Run diagnostic evaluation sweep
vtf eval --models mock:strong mock:medium mock:weak --out artifacts_out/eval

# 5. Launch interactive Plotly + Streamlit workbench
streamlit run src/vtf/app.py
```

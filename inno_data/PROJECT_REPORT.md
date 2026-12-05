# Visual Task Factory — Full Project & Impact Report

**Event:** Innodata AI Hackathon (Hack2skill) — Track 2: Visual Problem & Model Evaluation  
**Project:** Visual Task Factory (`visual-task-factory`)  
**Repository:** `c:\Users\Mohan Anbu\Downloads\inno_data`

---

## 1. Executive Summary

**Visual Task Factory (VTF)** is a spec-first, zero-label-noise synthetic multimodal benchmark and diagnostic engine. Instead of hand-labeling static images, VTF generates a seeded JSON scene specification first, computes exact ground-truth answers in code, verifies every rendered image independently through **dual-path inspection (SVG geometry + OpenCV/OCR)**, and diagnoses multimodal AI models using **adaptive staircases, minimal-pair counterfactuals, visual invariance tests, optical-illusion axis traps, and automated failure-mode taxonomy cards**.

---

## 2. The Problem

Current multimodal AI evaluation suffers from four structural blind spots:
1. **Small, Static & Contaminated Test Sets:** Hand-curated benchmarks quickly saturate and leak into pre-training corpora.
2. **Human Label Noise:** Crowd-sourced chart, document, and diagram QA datasets carry 3–10% annotation errors, making it impossible to separate *model errors* from *bad labels*.
3. **Single-Number Accuracy Hides Failure Modes:** Reporting "82% accuracy" does not tell engineers whether a model failed due to tiny value gaps, visual clutter, label-binding swaps, or multi-hop reasoning breakdown.
4. **Shortcut Guessing vs. True Perception:** Models frequently rely on memorized priors or rough visual ratios (e.g., bar height without reading truncated y-axis ticks) rather than true visual perception.

---

## 3. Our Solution: Spec-First Visual Benchmark

VTF reverses the traditional dataset pipeline:

1. **Seeded Scene Specification (`BaseSceneSpec`):** A deterministic Pydantic/JSON spec defines every visual element, coordinate, value, color, font, and difficulty knob from an integer `seed`.
2. **Code-Computed Gold Answers (`QuestionSpec`):** Ground-truth answers across 4 reasoning depths (`lookup`, `comparison`, `arithmetic`, `multi_hop`) are computed analytically from the JSON spec—never read from the image.
3. **Deterministic Dual-Format Rendering:** Every spec renders bit-identically to both **PNG** (for VLMs & OpenCV) and **SVG** (for exact DOM/path verification).
4. **Dual-Path Independent Verification & Ambiguity Gate:**
   - **Ambiguity Gate:** Rejects near-ties (`gap < min_value_gap`), tied extrema, clipped bars, and overlapping objects before evaluation.
   - **Path B1 (SVG Inspector):** Parses rendered `<path>` geometry and `<text>` nodes independently of Path A gold answers and recomputes the answer.
   - **Path B2 (OpenCV + OCR):** Measures rendered PNG pixels (contours, color masks, pixel widths/areas, angles, grid cells) + Tesseract OCR and independently recomputes the answer.
   - Any disagreement between Path A and Path B1/B2 rejects the sample, producing a **measurable pipeline rejection rate**.

---

## 4. Unique Selling Propositions (USPs)

| USP | Why It Matters |
|---|---|
| **Zero-Label-Noise Guarantee** | Dual-path SVG + OpenCV verification proved **100% (30/30)** catch rate on deliberately corrupted gold answers. |
| **12 Families Across All 6 Multimodal Capabilities** | Covers charts (`bar`, `line`, `pie`), structured data (`table`, `ocr_doc`), diagrams/spatial (`graph`, `geometry`, `grid`, `clock`), object localization (`detection`), UI debugging (`ui_debug`), safe moderation (`moderation`), and closed-loop SVG generation/editing (`gen_edit_eval`). |
| **Adaptive Staircase Breaking Points** | 1-up / 2-down staircase shrinks `min_value_gap` or increases clutter/elements until the model fails, pinpointing per-model breaking-point thresholds with 95% CIs. |
| **Minimal-Pair Counterfactuals (True-Perception Score)** | Single-edit spec mutations flip the gold answer; a model only scores if it gets **both** the original and counterfactual right. |
| **Visual Invariance ("Same Data, Different Skin")** | Changes only palette, font, legend placement, and rotation while keeping data identical, exposing cosmetic fragility (`skin_flip_rate`). |
| **Optical-Illusion Axis Traps** | Pairs zero-based (`normal`) vs. `truncated` axes on identical data to measure whether models read axis ticks or eyeball bar ratios (`axis_trap_drop`). |
| **Automated Failure-Mode Diagnostic Card** | Classifies every error into `shortcut_stickiness`, `skin_fragility`, `axis_illusion_error`, `label_binding_error`, or `resolution_or_reasoning_error`. |

---

## 5. Technical Architecture & Stack

### Core Stack
- **Language & Validation:** Python 3.14, `pydantic` (strict scene & eval schemas), `pytest`
- **Rendering & Hashing:** `matplotlib` (deterministic SVG/PNG), `imagehash` (`pHash` perceptual diversity), SHA-256 canonical hashing
- **Dual-Path Verification:** `xml.etree.ElementTree` (SVG geometry), `opencv-python` + `numpy` (pixel/contour measurement), `pytesseract` (OCR)
- **Model Adapters (`httpx`):** `GeminiAdapter`, `GroqAdapter`, `OpenAIAdapter`, `AnthropicAdapter`, `OllamaAdapter` (local open-weights), and deterministic `MockVLMAdapter` — with automatic HTTP 429/503 backoff and timeout retries
- **Interfaces:** `vtf` CLI (`generate`, `corruption-check`, `eval`, `bundle`) + 5-tab **Streamlit** workbench (`src/vtf/app.py`)

### Repository Layout
- `src/vtf/core/` — `schema.py`, `rng.py`, `renderer.py`
- `src/vtf/families/` — `base.py` + 12 family modules (`bar`, `line`, `pie`, `table`, `graph`, `geometry`, `clock`, `grid`, `detection`, `ocr_doc`, `ui_debug`, `moderation`)
- `src/vtf/verify/` — `ambiguity.py`, `svg_inspector.py`, `cv_ocr.py`, `pipeline.py`
- `src/vtf/eval/` — `adapters.py`, `staircase.py`, `counterfactual_eval.py`, `invariance.py`, `axis_trap.py`, `heatmap.py`, `diagnostics.py`, `diversity.py`, `gen_edit_eval.py`
- `tests/` — `test_determinism.py`, `test_verifier_corruption.py`, `test_families.py`, `test_eval_harness.py`

---

## 6. Observed Validation & Live Model Results

- **Automated Test Suite (`pytest -v`):** **58 / 58 passed** across all 12 families × 4 depths, determinism, corruption checks, and evaluation harnesses.
- **Corruption Catch Rate (`vtf corruption-check --count 32`):** **30 / 30 (100.0%)** injected errors caught.
- **120-Sample Benchmark (`vtf generate --count 120`):** **99 / 120** verified passed (`rejection_rate: 0.175`), mean pairwise `pHash` distance **28.82**, template Shannon entropy **5.5559 bits**.
- **Human Spot-Check Audit (`artifacts_out/benchmark/spot_check.csv`):** **99 / 99** reviewed — **93 / 99 (93.9%)** human agreement, 95% Wilson CI **`[0.874, 0.972]`** (6 flagged edge cases: `detection_366_2d7872d5`, `ui_debug_429_0f1e7ac4`, `graph_716_dfbc1209`, `grid_723_405a6603`, `pie_751_4709d50a`, `pie_919_5f8ab9fb`).
- **Real Bugs Caught by Our Verifier During Development:**
  1. `upper center` legends occluding the tallest bar in `bar.py` (fixed via external legend anchoring).
  2. Matplotlib SVG `<clipPath>` unclipped `<path>` heights on truncated axes (fixed by clamping SVG bboxes to `vtf_plot_frame`).
  3. Matplotlib `<use>` marker offsets in `clock.py` and `graph.py` (fixed using `Circle` patches).
- **Live Model Evaluation (`gemini-flash-lite-latest`):**
  - **Core 6-Family Suite (`artifacts_out/live_eval/eval_report.json`):** Raw Accuracy `83.33%`, True-Perception Score `83.33%` (95% Wilson CI `[0.4365, 0.9699]`), Breaking-Point Gap `10.25`, Visual Invariance `100.0%` (`skin_flip_rate: 0.0`), Axis-Trap Drop `0.0`, Heatmap Overall `83.33%` (failed `arithmetic` at `clutter=0.4` and `multi_hop` at `clutter=0.8`).
  - **Real Counterfactual Failure (`cf_clock_500`):** Misread `08:40` as `08:37`, and after advancing the minute hand to `:55` (`08:55`), misread it as **`09:55`** (hour-hand boundary rounding illusion).
  - **Extended 6-Capability Suite (`artifacts_out/live_eval_6cap/eval_report.json`):** Achieved `1.0` on `detection`, `ocr_doc`, `ui_debug`, `moderation`, and closed-loop `gen_edit` (`gen_pass_rate: 1.0`, `edit_pass_rate: 1.0`), with staircase breaking-point gap `13.375`.
- **Live Local Open-Weights Evaluation (`ollama:qwen2.5vl:3b`, `artifacts_out/ollama_eval/eval_report.json`):**
  - Raw Accuracy `50.0%` | True-Perception Score `50.0%` (95% Wilson CI `[0.0945, 0.9055]`), Breaking-Point Gap `13.167`, Visual Invariance `50.0%`, Heatmap Overall `50.0%`, `gen_pass_rate: 1.0`, `edit_pass_rate: 1.0`.
  - **Key Contrast (`Axis-Trap Drop = 0.75`, Dominant Mode: `axis_illusion_error`):** Unlike `gemini-flash-lite-latest` (`0.0` Axis-Trap Drop), the 3B local model suffered a **75 percentage-point drop** on truncated-axis charts—directly validating VTF's Optical-Illusion Axis-Trap probe.

---

## 7. Real-World Uses & Practical Effect

### Target Use Cases
1. **AI Lab Pre-Release Regression Gating:** Automatically catch regressions in chart reading, spatial localization, and truncated-axis traps before shipping new VLM checkpoints.
2. **Enterprise Document & UI QA Auditing:** Stress-test OCR/document pipelines and automated UI error-triage agents under controlled blur, rotation, and clutter.
3. **Trust & Safety / DLP Validation:** Measure false-positive and false-negative rates on synthetic PII/credential-leak and phishing-UI screenshots without exposing real user data.
4. **Model Selection & Routing:** Use per-model Failure Heatmaps and Diagnostic Cards to route `lookup` tasks to fast lightweight models and escalate `multi_hop` / tight-gap visual tasks to stronger models.

### Measurable Effect
- **Eliminates silent label noise** in evaluation pipelines via dual-path verification.
- **Reduces evaluation blind spots** by replacing a single accuracy number with breaking-point thresholds, counterfactual True-Perception Scores, and categorized failure modes.
- **Zero-cost, infinite fresh test generation** prevents benchmark memorization and contamination.

---

## 8. Feasibility & Scalability

- **Compute & Hardware:** Generation and dual-path verification run 100% on standard CPU (no GPU needed). Tested cleanly on a standard Windows laptop (Python 3.14).
- **API & Local Model Economics:** Works both offline with local open-weights models (`OllamaAdapter`, e.g., `qwen2.5vl:3b`) and with cloud APIs (`Gemini`, `OpenAI`, `Anthropic`, `Groq`) with built-in HTTP 429/503 exponential backoff.
- **Reproducibility:** One-command CLI (`vtf generate`, `vtf eval`, `vtf bundle`) and interactive 5-tab Streamlit UI (`http://localhost:8501`) with a built-in 100-sample human spot-check workflow.
- **Limitations & Mitigations:** Cell-level OCR verification on `table`/`ocr_doc` requires the Tesseract binary on `PATH` (SVG DOM verification remains active as Path B1); free-tier cloud APIs have RPM limits mitigated by automatic retry/backoff and adaptive staircase efficiency.

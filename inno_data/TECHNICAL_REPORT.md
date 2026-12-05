# Technical Report — Visual Task Factory (Track 2)

**Event:** Innodata AI Hackathon (Hack2skill) — Track 2: Visual Problem & Model Evaluation  
**Repository:** `visual-task-factory` (`src/vtf/`)

---

## 1. Problem & Motivation

Evaluating multimodal large language models (VLMs) on visual reasoning suffers from three systemic flaws:
1. **Static, small benchmarks** saturate quickly and risk training-data contamination.
2. **Human-annotated labels** introduce silent label noise (estimated 3–10% in crowd-sourced chart/diagram QA).
3. **Aggregate accuracy numbers** hide *where* and *why* models fail (e.g., visual crowding, optical axis illusions, label-binding swaps, or memorized priors).

**Visual Task Factory (VTF)** solves this with a **spec-first synthetic benchmark**: every task originates as a seeded JSON/Pydantic scene specification (`BaseSceneSpec`), from which both the image and the exact code-computed gold answer are derived.

---

## 2. System Architecture

### 2.1 Spec-First Deterministic Generation (`src/vtf/core/`)
- **Schema (`schema.py`):** Unified `DifficultyKnobs`, `QuestionSpec`, `BaseSceneSpec`, `VerificationResult`, `SampleRecord`, and `CounterfactualPair` models.
- **Deterministic RNG & Hashing (`rng.py`, `renderer.py`):** Seeded Python `random.Random` + `numpy.random.default_rng` paired with fixed `matplotlib` `svg.hashsalt`, stripped PNG/SVG metadata, and fixed DPI. Identical seeds guarantee bit-identical PNG SHA-256, SVG SHA-256, and Q&A JSON.

### 2.2 Meaningful Task Variation (`src/vtf/families/`)
VTF implements **12 distinct visual task families** spanning all **6 core multimodal capabilities**, each supporting **4 reasoning depths** (`lookup`, `comparison`, `arithmetic`, `multi_hop`) and **10 difficulty knobs**:

| Family | Visual Domain | Dual-Path Measurement Strategy |
|---|---|---|
| `bar` | Vertical/horizontal bar charts (`normal`, `truncated`, `log`, `dual`) | SVG bar bbox clamped to plot frame; OpenCV baseline-anchored color contours |
| `line` | Multi-series line plots with markers & crossing trends | SVG polyline vertices; OpenCV per-x column color-mask centroids |
| `pie` | Pie & donut charts with percentage shares | SVG wedge Shoelace area ratios; OpenCV slice color-mask pixel areas |
| `table` | Structured numeric tables with zebra striping & notes | SVG cell `<text>` DOM extraction; OpenCV grid border detection + cell OCR |
| `graph` | Directed flowcharts with colored target tips | SVG node bboxes + edge endpoint matching; OpenCV blob + line + red-tip tracing |
| `geometry` | Regular polygons & circles (sides, areas) | SVG vertex/circularity + Shoelace area; OpenCV `approxPolyDP` + contour area |
| `clock` | Analog clocks (Arabic, Roman, ticks-only, rotated dials) | SVG hand & 12-o'clock reference angles; OpenCV color-mask farthest-tip angles |
| `grid` | 2D floor-plan navigation with walls, Start `S`, Goal `G` | SVG cell fill classification + BFS; OpenCV grid cell median-color + BFS |
| `detection` | Object recognition & `[0, 1000]` bounding-box localization | SVG object bboxes; OpenCV color-mask contour bboxes & quadrants |
| `ocr_doc` | Invoice/document OCR stress-test (rotation, clutter, contrast) | SVG DOM key-value text extraction; OpenCV + Tesseract OCR parsing |
| `ui_debug` | Error screenshot & service health dashboard debugging | SVG badge fills & latency bar widths; OpenCV status-badge & bar-width checks |
| `moderation` | Safe synthetic PII/secret-leak & phishing-UI audit logs | SVG banner & highlight strip inspection; OpenCV risk-color contour counting |

**Closed-Loop Generation & Editing (`src/vtf/eval/gen_edit_eval.py`):** Evaluates a VLM's ability to generate and edit valid SVG charts matching target specs, scored automatically by `svg_inspector`.

**Difficulty Knobs (`DifficultyKnobs`):** `n_elements`, `min_value_gap`, `clutter_level`, `n_distractors`, `font_family` (`DejaVu Sans`, `DejaVu Serif`, `DejaVu Sans Mono`), `palette` (`tab10`, `viridis`, `pastel`, `high_contrast`, `monochrome_shade`), `rotation_deg`, `legend_pos`, `axis_mode`, `question_depth`.

### 2.3 Dual-Path Verification & Ambiguity Gate (`src/vtf/verify/`)
- **Ambiguity Gate (`ambiguity.py`):** Rejects near-ties (`gap < min_value_gap`), tied extrema, duplicate labels, clipped/out-of-bounds bars, and overlapping polygons before evaluation.
- **Path B1 (`svg_inspector.py`):** Parses rendered SVG `<path>` geometry and `<text>` nodes independently of `QuestionSpec.gold_answer`, recomputing the answer from measured geometry.
- **Path B2 (`cv_ocr.py`):** Decodes rendered PNGs with OpenCV, measures pixel heights/areas/angles/contours/grid cells, runs Tesseract OCR when available, and independently recomputes the answer.
- Any sample where Path A disagrees with Path B1/B2 or fails ambiguity checks is rejected, yielding a measurable pipeline rejection rate.

---

## 3. Originality & Diagnostic Evaluation (`src/vtf/eval/`)

1. **Adaptive Staircase (`staircase.py`):** 1-up / 2-down staircase shrinking `min_value_gap` (or scaling `n_elements` / `clutter_level`) until failure, estimating per-model **breaking-point thresholds** with 95% confidence intervals.
2. **Minimal-Pair Counterfactuals (`counterfactual_eval.py`):** Mutates a single scene property to flip the gold answer, measuring **Raw Accuracy** vs. **True-Perception Score** (both original and flipped images answered correctly) with 95% Wilson score CIs.
3. **Visual Invariance (`invariance.py`):** Holds data & gold answer constant while varying cosmetic knobs (`palette`, `font_family`, `legend_pos`, `rotation_deg`) to measure **Invariance Score** and **Skin-Flip Rate**.
4. **Optical-Illusion Axis Traps (`axis_trap.py`):** Pairs zero-based (`normal`) vs. `truncated` axes on identical `bar`/`line` data to measure **Axis-Trap Drop**.
5. **Failure-Mode Taxonomy (`diagnostics.py`):** Classifies every error into `shortcut_stickiness`, `skin_fragility`, `axis_illusion_error`, `label_binding_error`, or `resolution_or_reasoning_error`, visualized in Streamlit **Tab 4** alongside **2D Failure Heatmaps** (`heatmap.py`).

---

## 4. Documented Bugs Caught & Fixed During Development

Our dual-path verifier directly surfaced three subtle rendering/verification defects during testing:
1. **Legend-over-Bar Occlusion (`bar.py`):** `upper center` legends overlapped the tallest bar on `seed=10`, causing OpenCV to measure `43.68` instead of `59.0`. Fixed by anchoring `top`/`right`/`bottom` legends outside the plot frame and raising `y_max` headroom.
2. **SVG `<clipPath>` Unclipped Bars on Truncated Axes (`bar.py`):** Matplotlib emits unclipped `<path>` coordinates clipped by `<clipPath>` when `y_min > 0`, causing raw SVG bbox heights to add `y_min` twice (`38 + 25 = 63`). Fixed by clamping SVG bar bboxes to the rendered `vtf_plot_frame` bounds.
3. **SVG `<use>` Marker Offset (`clock.py`, `graph.py`):** `ax.plot(..., marker="o")` emits marker symbols in `<defs>` rather than figure coordinates. Replaced with `matplotlib.patches.Circle` patches so SVG geometry reflects exact rendered coordinates.

---

## 5. Observed Validation & Benchmark Metrics

- **Unit & Integration Suite (`pytest -v`):** **58 / 58 passed** (`test_determinism.py`, `test_families.py`, `test_verifier_corruption.py`, `test_eval_harness.py`).
- **Corruption / Mutation Check (`vtf corruption-check --count 32`):** **30 / 30 (100.0%)** injected gold-answer errors caught by the dual-path verifier.
- **120-Sample 12-Family Benchmark (`vtf generate --count 120`):**
  - Verified passed: **99 / 120** (`rejection_rate: 0.175`).
  - Diversity: mean pairwise `pHash` distance **28.82**, template Shannon entropy **5.5559 bits**.
- **Human Spot-Check Audit (`artifacts_out/benchmark/spot_check.csv`):**
  - Reviewed: **99 / 99** samples — **93 / 99 (93.9%)** human agreement, 95% Wilson CI **`[0.874, 0.972]`**.
  - Flagged edge cases (6): `detection_366_2d7872d5`, `ui_debug_429_0f1e7ac4`, `graph_716_dfbc1209`, `grid_723_405a6603`, `pie_751_4709d50a`, `pie_919_5f8ab9fb`.
- **Offline Mock Simulator Calibration (`vtf eval`):**
  - `mock-strong`: breaking-point gap `2.75`, True-Perception `0.9167` (`[0.6461, 0.9851]`), Invariance `0.75`.
  - `mock-medium`: breaking-point gap `16.25`, True-Perception `0.6667` (`[0.3906, 0.8619]`), Invariance `0.75`.
  - `mock-weak`: breaking-point gap `16.25`, True-Perception `0.2500` (`[0.0889, 0.5323]`), Invariance `0.0833`, Skin-Flip `0.6667`.
- **Live Multimodal Model Evaluation (`artifacts_out/live_eval/eval_report.json`):**
  - **`gemini-flash-lite-latest`:**
    - Breaking-Point Gap: `10.25`
    - Raw Accuracy: `83.33%` | True-Perception Score: `83.33%` (95% Wilson CI `[0.4365, 0.9699]`)
    - Visual Invariance: `100.0%` (`skin_flip_rate: 0.0`) | Axis-Trap Drop: `0.0`
    - Heatmap Overall Accuracy: `83.33%` (failed on `arithmetic` at `clutter=0.4` and `multi_hop` at `clutter=0.8`)
    - **Key Failure Case (`cf_clock_500`):** On an analog clock (`08:40` → `08:55`), the model misread `08:40` as `08:37` and, when the minute hand moved to `:55`, misread `08:55` as `09:55` (classic hour-hand boundary rounding error).
  - **`gemini-flash-lite-latest` (6-Capability Suite, `artifacts_out/live_eval_6cap/eval_report.json`):**
    - On `detection`, `ocr_doc`, `ui_debug`, `moderation`, and closed-loop `gen_edit`: `raw_acc = 1.0`, `true_perception_score = 1.0` (`[0.5101, 1.0]`), `invariance_score = 1.0`, `gen_pass_rate = 1.0`, `edit_pass_rate = 1.0` (staircase `breaking_point_gap = 13.375`).
  - **`ollama:qwen2.5vl:3b` (Local Open-Weights Model, `artifacts_out/ollama_eval/eval_report.json`):**
    - Raw Accuracy & True-Perception Score: `50.0%` (95% Wilson CI `[0.0945, 0.9055]`), Breaking-Point Gap: `13.167`, Invariance: `50.0%`, `gen_pass_rate: 1.0`, `edit_pass_rate: 1.0`.
    - **Dominant Failure Mode (`axis_illusion_error`, Axis-Trap Drop `0.75`):** Suffered a 75% accuracy drop when normal zero-based charts were re-rendered with truncated axes.
  - *Note on Groq & Ollama:* Groq's current free-tier `/models` catalog (`qwen/qwen3.8-27b`, `openai/gpt-oss-120b`, etc.) is text/audio-only (HTTP 400 on `image_url`), and local Ollama had text-only models (`llama3.1:8b`, `qwen3-coder:30b`) plus a deprecated cloud proxy tag (`410 Gone`). `GroqAdapter` and `OllamaAdapter` are ready for any vision-enabled model tag.

---

## 6. Reused Components & Model Choices

- **Libraries:** `pydantic` (typed scene specs), `matplotlib` (deterministic PNG/SVG rendering), `opencv-python` + `pytesseract` (independent image & OCR verification), `imagehash` (`pHash` diversity), `httpx` (lightweight REST adapters), `streamlit` (5-tab interactive workbench), `pytest`.
- **Model Adapters (`src/vtf/eval/adapters.py`):** Unified `VLMClient` supporting OpenAI (`gpt-4o-mini`), Anthropic (`claude-3-5-sonnet-latest`), Google Gemini (`gemini-2.5-flash`), local Ollama (`ollama:<tag>`), and `MockVLMAdapter`.

---

## 7. Submission Status

1. **Human Spot-Check:** Completed (**99 / 99**, **93.9%** agreement, 95% Wilson CI `[0.874, 0.972]`).
2. **Live Models:** Evaluated `gemini-flash-lite-latest` and local `ollama:qwen2.5vl:3b`.
3. *(Optional)* Install Tesseract-OCR (`winget install --id UB-Mannheim.TesseractOCR` in an elevated shell) for live `table`/`ocr_doc` cell-OCR.

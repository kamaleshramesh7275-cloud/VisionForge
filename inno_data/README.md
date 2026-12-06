# Visual Task Factory

**Innodata AI Hackathon (Hack2skill) — Challenge 02**

A **spec-first synthetic multimodal benchmark** that generates deterministic visual tasks, independently verifies rendered answers via dual-path inspection (SVG geometry + OpenCV/Tesseract OCR), and diagnoses VLM failure boundaries using adaptive staircases, minimal-pair counterfactuals, and 2D failure heatmaps.

---

## Architecture

1. **Spec-First Generation (`src/vtf/core/`, `src/vtf/families/`)**
   - Generates a seeded Pydantic/JSON scene spec (`BaseSceneSpec`) first.
   - Computes gold answers (`QuestionSpec`) directly from structured payload across 4 reasoning depths (`lookup`, `comparison`, `arithmetic`, `multi_hop`).
   - Renders deterministically to both PNG and SVG (`matplotlib` with fixed `svg.hashsalt` and metadata).
   - **12 Task Families:** `bar`, `line`, `pie`, `table`, `graph`, `geometry`, `clock`, `grid`, `detection`, `ocr_doc`, `ui_debug`, `moderation`.
   - **Difficulty Knobs (`DifficultyKnobs`):** `n_elements`, `min_value_gap`, `clutter_level`, `n_distractors`, `font_family`, `palette`, `rotation_deg`, `legend_pos`, `axis_mode` (`normal`, `truncated`, `log`, `dual`), `question_depth`.

2. **Dual-Path Verification (`src/vtf/verify/`)**
   - **Ambiguity Gate:** Rejects near-ties, tied extrema, clipped/invisible bars, or overlapping shapes.
   - **Path B1 (`svg_inspector.py`):** Parses rendered SVG paths, areas, angles, cell text, and graph/grid connectivity independently of Path A gold answers.
   - **Path B2 (`cv_ocr.py`):** Measures rendered PNG pixels via OpenCV contours, color masks, and Hough/centroid geometry + Tesseract OCR.

3. **Originality & Evaluation (`src/vtf/eval/`)**
   - **Adaptive Staircase (`staircase.py`):** 1-up / 2-down staircase shrinking `min_value_gap` or increasing `n_elements` / `clutter_level` to pinpoint per-model breaking-point thresholds with 95% CIs.
   - **Minimal-Pair Counterfactuals (`counterfactual_eval.py`):** Single-edit spec mutations that flip the gold answer to measure **Raw Accuracy** vs **True-Perception Score** (both images answered correctly) with 95% Wilson CIs.
   - **Failure Heatmaps (`heatmap.py`):** 2D accuracy grids (`question_depth × clutter_level`) with 95% Wilson CIs.
   - **Diversity Metrics (`diversity.py`):** Pairwise perceptual hash (`pHash`) distance, Shannon template/family entropy, and knob coverage matrix.
   - **Model Adapters (`adapters.py`):** OpenAI, Anthropic, Gemini, and deterministic difficulty-sensitive Mock adapters (`mock:strong`, `mock:medium`, `mock:weak`).

---

## Quickstart

```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Run test suite (determinism, 8 families, corruption catch rate, eval harness)
pytest -v

# 3. Generate a verified dataset + 100-sample human spot-check CSV + diversity metrics
vtf generate --count 120 --out artifacts_out/benchmark

# 4. Run gold-answer corruption catch test
vtf corruption-check --count 32

# 5. Run adaptive staircase + counterfactuals + failure heatmaps (offline mock or live APIs)
vtf eval --models mock:strong mock:medium mock:weak --out artifacts_out/eval

# 6. Launch interactive Streamlit dashboard
streamlit run src/vtf/app.py

# 7. Package Track 2 submission deliverables (code, outputs, pytest log, report, demo script)
vtf bundle --out submission_bundle
```

See [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) for architecture, validation metrics, and documented fixes, and [DEMO_SCRIPT.md](DEMO_SCRIPT.md) for the walkthrough demo guide.

For live model evaluations, set `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY` and pass e.g. `--models gemini:gemini-2.5-flash openai:gpt-4o-mini anthropic:claude-3-5-sonnet-latest`.

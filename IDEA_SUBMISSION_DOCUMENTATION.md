# Visual Task Factory (`VisionForge`) — Complete Idea & Project Documentation

> Structured directly around the **10-slide Innodata AI Hackathon (`Innodata _ IDEA SUBMISSION.pptx`)** template for **Track 2: Visual Task Factory (Visual Problem & Model Evaluation)**.

---

## Slide 1 — Title & Team Details

- **Project Name:** Visual Task Factory (`VisionForge`)
- **Challenge / Track:** Track 2 — Visual Problem & Model Evaluation (`Visual Task Factory`)
- **Problem Statement:** Build a deterministic, zero-label-noise synthetic visual task factory and diagnostic evaluation workbench that generates diverse multimodal tasks, independently verifies rendered ground truth, and pinpoints VLM failure boundaries beyond single-number accuracy.
- **Team Name:** *(Fill in your Team Name)*
- **Team Leader Name:** *(Fill in Team Leader Name)*
- **Repository:** `https://github.com/kamaleshramesh7275-cloud/VisionForge`

---

## Slide 2 — Brief About the Idea (Problem & Solution)

### The Problem
1. **Noisy & Static Benchmarks:** Existing VQA/ChartQA benchmarks rely on manual annotation (introducing label errors and near-tie ambiguity) and static public images (vulnerable to training-data leakage).
2. **Opaque Single-Number Accuracy:** Reporting "82% accuracy" hides *why* a model failed—whether from tiny value gaps, visual clutter, label-binding swaps, cosmetic skin sensitivity, or truncated-axis optical illusions.
3. **Expensive Brute-Force Testing:** Grid-sweeping every difficulty combination across models wastes API tokens and time.

### Our Solution
**Visual Task Factory (`vtf`)** reverses the traditional pipeline with a **spec-first, dual-path verified** architecture:
- **Seeded Spec First:** Generates a deterministic Pydantic/JSON scene spec (`BaseSceneSpec`) and computes exact gold answers (`QuestionSpec`) in code across **4 reasoning depths** (`lookup`, `comparison`, `arithmetic`, `multi_hop`).
- **Bit-Exact Dual Rendering:** Renders reproducible **PNG + SVG** outputs via `matplotlib` across **12 task families** (`bar`, `line`, `pie`, `table`, `graph`, `geometry`, `clock`, `grid`, `detection`, `ocr_doc`, `ui_debug`, `moderation`) plus **dynamic CSV/JSON uploads** and custom domain templates.
- **Independent Dual-Path Verification:** Every sample passes an **Ambiguity Gate** and is independently re-derived from **Path B1 (SVG DOM geometry)** and **Path B2 (OpenCV pixel contours + Tesseract OCR)**.
- **Diagnostic Probes:** Evaluates VLMs using **1-up / 2-down Adaptive Staircases**, **Minimal-Pair Counterfactuals (True-Perception Score)**, **Visual Invariance re-skinning**, **Truncated-Axis Traps**, and **2D Failure Heatmaps**.

---

## Slide 3 — Opportunity, Differentiation & USP

### How Is It Different From Existing Ideas?
| Dimension | Existing Static Benchmarks | Visual Task Factory (`VisionForge`) |
| :--- | :--- | :--- |
| **Ground-Truth Generation** | Human-labeled after image creation | **Spec-first code computation** + **independent SVG & OpenCV/OCR verification** |
| **Evaluation Metric** | Single aggregate accuracy % | **True-Perception Score**, **Breaking-Point Threshold**, **Skin-Flip Rate**, **Axis-Trap Drop**, **2D Failure Heatmap** |
| **Data Contamination** | Static public datasets prone to leakage | **Seeded deterministic synthesis** + **Bring-Your-Own CSV/JSON** & custom domains |
| **Failure Diagnosis** | Raw wrong/right counts | Automated **Failure Taxonomy** (`label_binding_error`, `axis_illusion_error`, `skin_flip_error`, `resolution_or_reasoning_error`) |

### How Does It Solve the Problem?
- **Eliminates Label Noise:** Any sample with near-ties (`gap < min_value_gap`), tied extrema, clipped shapes, or Path A ≠ Path B1/B2 disagreement is automatically rejected before evaluation.
- **Separates Lucky Guessing from True Perception:** Minimal-pair counterfactuals mutate a single spec property to flip the gold answer; **True-Perception Score** credits a model only when *both* original and counterfactual variants are answered correctly.
- **Pinpoints Exact Breaking Points Efficiently:** 1-up / 2-down adaptive staircases converge on a model's breaking-point threshold in ~12–14 trials instead of exhaustive grid sweeps.

### Unique Selling Proposition (USP)
1. **100% Corruption Catch Rate:** Verified `29 / 29` (`100.0%`) catch rate on injected gold-answer errors (`vtf corruption-check --count 32`).
2. **Optical-Illusion Axis-Trap Probe:** Exposes models that rely on bar-height heuristics instead of reading y-axis scales (e.g., `ollama:qwen2.5vl:3b` suffered a `0.75` accuracy drop under truncated axes).
3. **Full-Stack Dynamic Workbench:** Supports live CSV/JSON data ingestion, custom domain synthesis, streaming background sweeps, and head-to-head model disagreement forensics.

---

## Slide 4 — Key Features Offered by the Solution

1. **12 Verified Task Families × 4 Reasoning Depths:**
   - Quantitative & structural: `bar`, `line`, `pie`, `table`, `graph`, `geometry`, `clock`, `grid`.
   - Multimodal capability stress-tests: `detection` (bounding boxes), `ocr_doc` (enterprise invoices), `ui_debug` (service health & latency dashboards), `moderation` (synthetic PII/phishing panels).
2. **Dynamic Data & Domain Studio (`src/vtf/core/data_source.py`):**
   - Upload any **CSV or JSON** file, map label/value columns, and synthesize dual-verified `bar`, `line`, `pie`, or `table` tasks on the fly.
   - Create and persist reusable **Custom Domain Templates** (`artifacts_out/domains.json`).
3. **Dual-Path Verification & Ambiguity Gate (`src/vtf/verify/`):**
   - Path A (Spec Gold) vs. Path B1 (SVG DOM `xml.etree.ElementTree`) vs. Path B2 (OpenCV + `pytesseract`).
4. **Diagnostic Evaluation Suite (`src/vtf/eval/`):**
   - Adaptive Staircase (`staircase.py`), Minimal-Pair Counterfactuals (`counterfactual_eval.py`), Visual Invariance (`invariance.py`), Axis-Trap (`axis_trap.py`), 2D Failure Heatmaps (`heatmap.py`), Closed-Loop Gen/Edit (`gen_edit_eval.py`), and Diversity (`diversity.py`: `pHash` + Shannon entropy).
5. **Dynamic Model Registry & Streaming Runner (`registry.py`, `runner.py`):**
   - Auto-discovers local Ollama tags, cloud API keys (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GROQ_API_KEY`), and custom endpoints with live ping/latency checks and asynchronous background sweeps.
6. **6-View Interactive Plotly + Streamlit Workbench (`src/vtf/app.py`):**
   - *Executive Overview* (Capability Radar, Staircase Trajectory, Coverage Treemap, Dynamic SLA Leaderboard, Run-vs-Run Comparison)
   - *Live Sweep & Model Hub*
   - *Head-to-Head Model Diff* (2×2 Disagreement Matrix + Variant A/B Forensics)
   - *Factory & Data Studio* (Presets, CSV/JSON upload, Live Single-Sample Model Probe)
   - *Model Diagnostics* (2D Heatmaps, Failure Taxonomy, Failure Gallery)
   - *Ground-Truth & Audit* (Corruption Catch Suite + Human Spot-Check Queue with 95% Wilson CI)

---

## Slide 5 — Process Flow / Use-Case Diagram

```mermaid
flowchart LR
    A["Seed / CSV / Domain Input"] --> B["Spec Generator (BaseSceneSpec + Gold Q&A)"]
    B --> C["Deterministic Renderer (Bit-Exact PNG + SVG)"]
    C --> D{"Ambiguity Gate & Dual Verifier"}
    D -- "SVG + OpenCV/OCR Match" --> E["Verified Benchmark & Diagnostic Probes"]
    D -- "Near-Tie / Mismatch" --> X["Rejected Sample"]
    E --> F["Target VLM Adapters (Cloud / Ollama / Mock)"]
    F --> G["Diagnostic Card, Staircase, Heatmap & Head-to-Head UI"]
```

---

## Slide 6 — Web Dashboard & CLI Interfaces

### CLI (`vtf`)
- `vtf generate --count 120 --out artifacts_out/benchmark` — Generates verified PNG/SVG dataset, `dataset.jsonl`, `diversity_report.json`, and `spot_check.csv`.
- `vtf corruption-check --count 32` — Injects synthetic gold-answer errors to audit verifier catch rate.
- `vtf eval --models ... --out artifacts_out/eval` — Runs adaptive staircase, counterfactual, invariance, axis-trap, and heatmap evaluations.
- `vtf bundle --out submission_bundle` — Packages source, outputs, `pytest` log, docs, and `manifest.json`.

### Interactive Workbench (`streamlit run src/vtf/app.py` → `http://localhost:8501`)
- **Obsidian-Slate Enterprise UI** powered by interactive **Plotly** charts, cross-filtered KPIs, dynamic SLA threshold sliders, live background sweep progress, and one-click PNG/SVG/JSON/CSV exports.

---

## Slide 7 — System Architecture Diagram

```mermaid
flowchart TD
    subgraph Core["1. Spec-First Core & Data Ingestion (src/vtf/core/)"]
        S1["schema.py (DifficultyKnobs, BaseSceneSpec, QuestionSpec)"]
        S2["rng.py (Seeded RNG + SHA-256)"]
        S3["renderer.py (Deterministic Matplotlib PNG/SVG)"]
        S4["data_source.py (CSV/JSON & Domain Templates)"]
    end

    subgraph Families["2. 12 Task Families (src/vtf/families/)"]
        F1["Charts & Data: bar, line, pie, table"]
        F2["Spatial & Logic: graph, geometry, clock, grid"]
        F3["Multimodal: detection, ocr_doc, ui_debug, moderation"]
    end

    subgraph Verify["3. Dual-Path Verifier (src/vtf/verify/)"]
        V1["ambiguity.py (Near-Tie & Clipping Gate)"]
        V2["svg_inspector.py (Path B1: SVG DOM)"]
        V3["cv_ocr.py (Path B2: OpenCV + Tesseract)"]
    end

    subgraph Eval["4. Evaluation & Streaming Engine (src/vtf/eval/)"]
        E1["Probes: staircase, counterfactual, invariance, axis_trap, heatmap"]
        E2["adapters.py (Gemini, OpenAI, Anthropic, Groq, Ollama, Mock)"]
        E3["registry.py & runner.py (Dynamic Discovery + Async Sweeps)"]
    end

    subgraph UI["5. Observability Workbench (src/vtf/app.py, ui_components.py)"]
        U1["Plotly Interactive Charts, Head-to-Head Diff & Spot-Check"]
    end

    Core --> Families --> Verify --> Eval --> UI
```

---

## Slide 8 — Technologies Used

- **Core Language & Data Modeling:** Python 3.11+, Pydantic v2, NumPy, Pandas
- **Deterministic Rendering & Image Hashing:** Matplotlib (`svg.hashsalt`, PNG/SVG), Pillow, ImageHash (`pHash` diversity)
- **Independent Verification:** OpenCV (`opencv-python`), Tesseract OCR (`pytesseract`), `xml.etree.ElementTree` (SVG DOM)
- **Interactive UI & Visualization:** Streamlit (`@st.fragment`, `st.column_config`), Plotly (`plotly>=5.22`)
- **Model Integration & Resilience:** `httpx` REST adapters for Google Gemini, OpenAI, Anthropic, Groq, and local Ollama (with automatic HTTP 429/503 exponential backoff), plus deterministic `MockVLMAdapter`
- **Testing & Packaging:** `pytest` (62 automated tests), `setuptools` (`pyproject.toml` CLI entry point `vtf`)

---

## Slide 9 — Estimated Implementation Cost & Efficiency

- **Zero Mandatory Cloud Cost:** Runs **100% offline** using local open-weights models via Ollama (e.g., `ollama:qwen2.5vl:3b`) or calibrated mock profiles (`mock:strong`, `mock:medium`, `mock:weak`).
- **API-Efficient Adaptive Probing:** 1-up / 2-down staircases locate a model's breaking-point threshold in ~12–14 queries instead of full combinatorial sweeps.
- **Minimal-Pair Reuse & Streaming:** Background runner (`runner.py`) saves incremental per-model JSON results so long runs never lose progress on rate limits.
- **Zero-Cost Open-Source Stack:** Built entirely on open-source Python libraries (`matplotlib`, `opencv-python`, `plotly`, `streamlit`, `pydantic`, `pytest`).

---

## Slide 10 — Validation Evidence, Observed Accuracy & Deliverables

### Automated Validation Results
- **Test Suite (`pytest -q`):** **62 / 62 passed** (determinism, all 12 families × 4 depths, corruption & near-tie rejection, evaluation harness, and dynamic CSV/domain/registry/runner tests).
- **Corruption Catch Test (`vtf corruption-check --count 32`):** **29 / 29 (`100.0%`)** injected gold-answer errors caught.
- **Dataset Diversity (`vtf generate --count 120`):** **99 / 120** verified (`17.5%` ambiguity/verifier rejection rate), **`28.75`** mean `pHash` distance, **`5.5559` bits** template entropy.

### Model Evaluation Findings
- **Calibrated Suite (`vtf eval` across 10 families):**
  - `mock-strong`: `90.0%` raw accuracy · `80.0%` True-Perception · `5.25` breaking-point gap · `93.3%` invariance
  - `mock-medium`: `81.7%` raw accuracy · `66.7%` True-Perception · `9.25` breaking-point gap · `60.0%` invariance
  - `mock-weak`: `38.3%` raw accuracy · `13.3%` True-Perception · `20.75` breaking-point gap · `16.7%` invariance
- **Documented Live VLM Benchmarks (see `inno_data/TECHNICAL_REPORT.md`):**
  - `gemini-flash-lite-latest`: `83.33%` True-Perception on core 6-family suite (`10.25` breaking-point gap, `100.0%` invariance); `100.0%` on extended 6-capability suite (`detection`, `ocr_doc`, `ui_debug`, `moderation`, `gen_edit`).
  - `ollama:qwen2.5vl:3b`: `50.0%` True-Perception (`13.167` breaking-point gap), with dominant **`axis_illusion_error`** (`0.75` accuracy drop on truncated axes).
- **Human Spot-Check (`inno_data/TECHNICAL_REPORT.md`):** **99 / 99** audited with **93.9%** human agreement (95% Wilson CI `[0.874, 0.972]`).

### Submission Deliverables
1. **Runnable Source Code:** `inno_data/src/`, `inno_data/tests/`, `inno_data/pyproject.toml`
2. **Sample Outputs:** `vtf generate` & `vtf eval` artifacts (or `vtf bundle --out submission_bundle`)
3. **Validation Evidence:** `62 / 62` `pytest` results + `29 / 29` corruption catch log + human spot-check CSV
4. **Technical Documentation:** `README.md`, `inno_data/TECHNICAL_REPORT.md`, `inno_data/PROJECT_REPORT.md`, `IDEA_SUBMISSION_DOCUMENTATION.md`
5. **Walkthrough Demo:** 2.5-minute end-to-end guide in `inno_data/DEMO_SCRIPT.md`

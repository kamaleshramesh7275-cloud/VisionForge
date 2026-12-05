# Walkthrough Demo Script — Visual Task Factory (2.5 Minutes)

**Setup before recording:**
- Terminal open in `c:\Users\Mohan Anbu\Downloads\inno_data` with `.venv` activated.
- Streamlit running at `http://localhost:8501` (`.\.venv\Scripts\streamlit.exe run src\vtf\app.py`).

---

### 0:00 – 0:25 | Problem & Spec-First Idea
- **Show:** `README.md` / Title screen of Streamlit (`http://localhost:8501`).
- **Say:** "Multimodal models are usually tested on small, static benchmarks with noisy human labels and a single accuracy number. Visual Task Factory is a spec-first benchmark: we generate a seeded JSON scene spec first, compute the gold answer in code, and independently verify the rendered PNG and SVG."

### 0:25 – 0:55 | Determinism, Diversity & Corruption Testing (Terminal)
- **Run / Show:**
  1. `.\.venv\Scripts\pytest.exe -v` (41/41 passing).
  2. `.\.venv\Scripts\vtf.exe corruption-check --count 32` (30/30 = 100% caught).
  3. `.\.venv\Scripts\vtf.exe generate --count 120 --out artifacts_out\benchmark` (show `106/120` verified, `pHash` distance `28.86`, template entropy `4.99 bits`).
- **Say:** "Every seed is bit-exact. When we deliberately corrupt gold answers, our dual-path SVG and OpenCV verifier catches 100% of injected errors."

### 0:55 – 1:35 | Factory Explorer & Dual-Path Verifier (Streamlit Tabs 1 & 2)
- **Show Tab 1 (`1. Factory Explorer`):** Switch between `bar`, `pie`, `clock`, `graph`, `geometry`, and `grid`; toggle `Question Depth` (`lookup` → `multi_hop`) and `Axis Mode` (`normal` → `truncated`). Point out Path A Gold vs. Path B1 SVG vs. Path B2 OpenCV.
- **Show Tab 2 (`2. Dual-Path Verifier`):** Click **Run Corruption Catch Test** live.

### 1:35 – 2:15 | Originality Lab & Model Diagnostics (Streamlit Tabs 3 & 4)
- **Show Tab 3 (`3. Originality Lab`):**
  - Click **Run Adaptive Staircase** to show the 1-up/2-down breaking-point threshold curve.
  - Scroll down to show side-by-side **Counterfactual** (single edit flips answer), **Visual Invariance** (cosmetic re-skin keeps answer), and **Axis-Trap** (zero-based vs. truncated axis).
- **Show Tab 4 (`4. Model Diagnostics & Gallery`):**
  - Load `eval_report.json`, highlight the 2D failure heatmaps, True-Perception vs. Raw Accuracy table, Diagnostic Card taxonomy breakdown, and the **Failure Case Gallery**.

### 2:15 – 2:30 | Human Spot-Check & Wrap-Up (Streamlit Tab 5)
- **Show Tab 5 (`5. Human Spot-Check`):** Click **Agree** on a sample row to show live `spot_check.csv` persistence and 95% Wilson CI calculation.
- **Say:** "This gives judges a reproducible, zero-label-noise benchmark with actionable per-model failure diagnostics."

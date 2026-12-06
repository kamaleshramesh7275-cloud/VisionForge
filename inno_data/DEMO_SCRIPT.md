# Walkthrough Demo Script — Visual Task Factory (2.5 Minutes)

**Setup before recording:**
- Terminal open in `inno_data` with `.venv` activated.
- Streamlit running at `http://localhost:8501` (`.\.venv\Scripts\streamlit.exe run src\vtf\app.py`).

---

### 0:00 – 0:25 | Problem & Spec-First Idea
- **Show:** Root `README.md` and the **Executive Overview** at `http://localhost:8501`.
- **Say:** "Multimodal models are usually tested on static, noisy benchmarks with a single accuracy number. Visual Task Factory is a spec-first dynamic benchmark: we generate a seeded Pydantic scene spec first, compute the gold answer in code, and independently verify both the SVG DOM and rendered PNG pixels."

### 0:25 – 0:55 | Determinism, Diversity & Corruption Testing (Terminal)
- **Run / Show:**
  1. `.\.venv\Scripts\pytest.exe -q` (**62 / 62 passing**).
  2. `.\.venv\Scripts\vtf.exe corruption-check --count 32` (100% of injected gold errors caught).
  3. `.\.venv\Scripts\vtf.exe generate --count 120 --out artifacts_out\benchmark` (**99 / 120** verified, `pHash` mean distance `28.75`, template entropy `5.5559 bits`).
- **Say:** "Every seed is bit-exact. When we deliberately corrupt gold answers, our dual-path SVG and OpenCV verifier catches 100% of injected errors."

### 0:55 – 1:35 | Executive Overview, Head-to-Head Diff & Data Studio (Streamlit)
- **Show `Executive Overview`:** Highlight the **Capability Radar**, interactive **Adaptive Staircase** (with 95% CI band), **Coverage Treemap**, and **Dynamic SLA Leaderboard**.
- **Show `Head-to-Head Diff`:** Compare two models side-by-side on the 2×2 Disagreement Matrix and inspect a Counterfactual or Axis-Trap pair.
- **Show `Factory & Data Studio`:** Switch between procedural families, upload a CSV/JSON file, and click **Run Live Inference on This Image** to show Path A Gold vs. Path B1 SVG vs. Path B2 OpenCV/OCR alongside live model predictions and latency.

### 1:35 – 2:10 | Model Diagnostics & Live Sweep Hub
- **Show `Model Diagnostics`:** Highlight the interactive 2D failure heatmaps (`depth × clutter`), Failure Taxonomy breakdown, and Failure Case Gallery.
- **Show `Live Sweep & Model Hub`:** Point out the background streaming sweep composer and live endpoint ping tester.

### 2:10 – 2:30 | Ground-Truth & Human Spot-Check Audit
- **Show `Ground-Truth & Audit`:** Run the Corruption Catch Suite and show the filtered **Human Spot-Check Queue** with live 95% Wilson CI calculation and CSV export.
- **Say:** "This gives teams a reproducible, zero-label-noise benchmark with actionable per-model failure boundaries."

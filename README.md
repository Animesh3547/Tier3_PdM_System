# Bearing Condition Monitoring & Fault Attribution Pipeline (Tier3_PdM_System)

A deterministic five-stage vibration condition monitoring and kinematic fault-attribution framework built for rolling-element bearings without small-sample deep-learning overfitting or carrier-band look-ahead leakage. Evaluated across all **15 XJTU-SY run-to-failure bearings (`9,216` `1.28 s` snapshots, Conditions 1–3)**, it executes real-time single-core CPU inference in **`20.26 ms/frame`** (`Causal Auto-Band` mode).

[Full Technical Report (PDF)](others/REPORT.pdf) · [Markdown Report](REPORT.md) · [Architecture](#system-architecture) · [Quickstart](#quickstart--reproducibility)

---

## Scope Boundary & At-a-Glance Verified Results

> **Scope Boundary:** Deterministic multivariate anomaly detection (PCA $T^2/Q$ + temporal persistence), analytical Hilbert-envelope kinematic attribution, and uncalibrated empirical Health Indicator (HI) trending. This system does **not** estimate Remaining Useful Life (RUL) or calibrated failure probabilities.

| Metric | Verified Result (15 Bearings / 9,216 Snapshots) | Engineering Context / Caveat |
| :--- | :--- | :--- |
| **Detection Lead Gain vs. RMS ($\mu + 3\sigma$)** | **`+32.0 min`** overall median (`-3` to `+1,877 min`); **`+18.5 min`** drift-adjusted median (`-3` to `+236 min`) | Excludes 3 early `1X/2X` operating-drift runs (`Bearing3_1`, `3_4`, `2_1`); matches or lags RMS (`-3` to `+2 min`) on rapid fractures. |
| **Causal Auto-Band Fault Attribution (`#N-1`)** | **`12 / 15` exact dominant matches** (`0 / 15` complete misses) | Matches offline condition presets (`12 / 15`) with **`0.00 min` median lead delta** and zero carrier-band look-ahead. |
| **False Alarm Profile (3-of-5 Persistence)** | **`0.0%` in-sample calibration FAR** on `14 / 15` runs (`1.84%` Causal Auto-Band on `Bearing3_1`) | **`88.1%–99.2%` cross-bearing out-of-sample FAR** confirms per-asset baseline calibration is mandatory. |
| **Determinism vs. Isolation Forest (Cond. 1)** | **`0 min` onset jitter** across runs (`100%` deterministic) | Same-7D `IF (c=0.05) + Persistence` showed `5–18 min` 5-seed jitter; `IF (c=0.01)` never fired on `Bearing1_1` & `1_4` due to small-$n$ tree saturation. |
| **Empirical Health Indicator (Stage 5)** | Median Spearman $\rho = -0.934$; **`0 / 9,216`** floor-clipped frames | Strictly positive power law (`90 S^-0.35`) is **uncalibrated** (`Bearing3_5` ends at `43.6%` at EOL; frame-to-frame monotonicity `0.00–0.06` on long runs). |
| **Compute & Regression Verification** | **`20.26 ms/frame`** mean CPU (`causal_auto`) · **`12 / 12` `pytest`** passed | Verified `< 5e-13` exact Complete Decomposition Contribution (CDC) / $Q$-residual reconstruction error. |

---

## System Architecture

![Five-Stage Condition Monitoring Architecture](images/architecture_section3.png)

- **Stage 1 — Signal Integrity Gate (`edge_pipeline/sensor_health.py`):** Drops corrupt, non-finite, flatline (`std < 1e-6 g`), dead (`RMS < 0.01 g`), or rail-clipped (`> 5%` at `>= 50.0 g`) blocks and resets persistence buffers.
- **Stage 2 — 7D DSP & PCA Anomaly Detector (`edge_pipeline/anomaly_funnel.py`):** Standardizes `[RMS, Kurtosis, Crest Factor, Skewness, 1X, 2X, HF Band RMS]` and scores Hotelling's $T^2$ and Jackson–Mudholkar $Q$ with exact per-feature CDC/$e_j^2$ attribution.
- **Stage 3 — Temporal Persistence Filter (`edge_pipeline/temporal_persistence_gate.py`):** Confirms alarms on `M = 3` breaches within `W = 5` frames (with `C_t <= 1` hysteresis clear and optional Dual-Axis OR gating in `edge_pipeline/pipeline_runner.py`).
- **Stage 4 — Hilbert Envelope Spectral Attribution (`edge_pipeline/kinematic_dsp.py`):** Runs DC-removed Hilbert demodulation inside the active resonance band only on confirmed alarms to match `FTF`, `BPFO`, `BPFI`, and `BSF` growth.
- **Stage 5 — Empirical Health Tracker (`edge_pipeline/health_tracker.py`):** Applies EWMA smoothing (`alpha = 0.35`) to the composite normalized statistic and maps through a strictly positive piecewise power law to track continuous uncalibrated trend (`0–100%`).

---

## Visual Evidence

### 1. Lifecycle Detection Across Failure Regimes

![Representative Bearing Lifecycles](benchmarks/phase3_results/lifecycle_representative.png)

Contrasts gradual cage instability (`Bearing1_4`, `+56 min` over plain RMS), rapid outer-race step degradation (`Bearing2_5`), and early multivariate `1X/2X` operating drift (`Bearing3_1`: PCA trip `#465` ahead of plain RMS `#2342` and localized `BPFO` `#2393`).

### 2. Physical Spectral Attribution (`Bearing1_4` Cage Defect)

![Bearing1_4 STFT and Hilbert Envelope Spectral Proof](benchmarks/v2_results/case_study_bearing1_4.png)

Inside `[8000, 12400] Hz`, Hilbert envelope demodulation resolves **`FTF = 13.49 Hz`** and its harmonic comb through **`5×FTF` (`~67.5 Hz`)** at confirmed detection while broadband RMS remained flat below the healthy baseline mean.

*For the complete 15-bearing tables, Condition 1 ablation, onset-vs-severe PCA feature contributions, and full mathematical derivations, see [`others/REPORT.pdf`](others/REPORT.pdf) / [`REPORT.md`](REPORT.md).*

---

## Key Engineering Choices & Documented Limitations

### Why This Architecture
- **Small-$n$ PCA stability (`n = 8–24`):** Caps retained components at `k = max(1, min(k_90%, p - 1, floor(n/3)))` with eigenvalue floors and finite-sample $F$-limits, avoiding tree-depth saturation and split variance in small-baseline ensembles.
- **Causal Auto-Band (`No Carrier-Band Look-Ahead`):** Monitors `[2000, 12400] Hz` in Stage 2 and selects `[2–6]`, `[4–8]`, or `[8–12.4] kHz` in Stage 4 strictly from initial healthy baseline medians.
- **Disjoint kinematic slip windows:** Bounds fault search half-widths (`min(max(2.5, 0.02*f0), 3.5, 0.45*gap)` Hz), preventing `2×BPFO` to `BPFI+1X` spectral bleed under speed slip.
- **Exact non-negative attribution:** Computes $T^2$ CDC and squared residual $Q$ contributions per snapshot, verified across `123` `Bearing1_1` frames to `< 5e-13` maximum normalized sum error.

### Documented Limitations & Deployment Bottlenecks
- **Per-asset calibration is mandatory:** Within-condition cross-bearing out-of-sample FAR reached **`88.1%–99.2%`**, ruling out plug-and-play deployment across uncalibrated assets.
- **Early statistical drift is not localized spalling:** Thousand-minute alarms on `Bearing3_1`, `3_4`, and `2_1` tracked gradual `1X/2X` rotor-dynamic drift up to **`1,928 min`** before bearing fault tones appeared.
- **Offline baseline split & abrupt fractures:** Benchmarks calibrate on the first `15%` of each run (live deployment requires a fixed commissioning window), and `M = 3` persistence trails RMS by `3 min` on abrupt `42 min` fractures (`Bearing2_4`).
- **Axis asymmetry & weak-contrast ties:** Vertical led Horizontal by `+12` to `+42 min` on 4 bearings (recovered via Dual-Axis OR at a `1.99%` nominal raw family-wise FAR bound); weak sub-band contrast on `Bearing1_4` (`1.488×` vs. `1.472×`) motivates Fast Kurtogram weighting next in Stage 4.

---

## Interactive Streamlit Workbench

[`dashboard/app.py`](dashboard/app.py) provides a two-page decision-support interface (**Asset Health & Trend** and **Physical Diagnosis**):
- **Workflow B — 1-Click XJTU-SY Benchmark:** Evaluates Conditions 1–3 with automatic per-condition RPM and carrier-band presets, `Horizontal` / `Vertical` / `Dual-Axis OR` mode selection, Page 1 PCA $T^2/Q$ feature contribution breakdowns, and Page 2 Hilbert envelope, raw FFT, and STFT inspection.
- **Workflow A — Guided 3-Step Custom Workflow:** Configure bearing geometry and thresholds (`edge_pipeline/config.json`) -> train PCA baselines from healthy `.csv`/`.mat` vibration files -> diagnose single or multi-file monitoring runs.

---

## Quickstart & Reproducibility

Benchmark scripts expect the XJTU-SY rolling-element bearing dataset locally at `Dataset/XJTU-SY/` (subfolders `35Hz12kN`, `37.5Hz11kN`, `40Hz10kN`).

```powershell
# 1. Create virtual environment and install pinned dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Launch the interactive Streamlit dashboard
.\.venv\Scripts\streamlit.exe run dashboard/app.py

# 3. Run the verified regression & mathematical check suite (12/12 pytest)
.\.venv\Scripts\python.exe -m pytest -v

# 4. Reproduce Condition 1 ablation, 15-bearing presets, and Causal Auto-Band benchmarks
.\.venv\Scripts\python.exe -B benchmarks/run_v2_ablation.py
.\.venv\Scripts\python.exe -u -B benchmarks/run_15bearing_benchmark.py
.\.venv\Scripts\python.exe -u -B benchmarks/run_zero_leakage_comparison.py
```

---

## Repository Structure, Dataset Citation & Author

```text
Tier3_PdM_System/
├── edge_pipeline/               # Core 5-stage DSP, PCA, persistence, kinematic & HI modules + config.json
├── dashboard/                   # 2-page Streamlit workbench (app.py, data_provider.py, views/)
├── benchmarks/                  # Ablation, 15-bearing, and Causal Auto-Band scripts & verified JSON/PNG outputs
├── tests/                       # Pytest sanity/integration suite & CDC exactness verification
├── others/
│   ├── REPORT.pdf               # Compiled 11-page technical evaluation PDF
│   └── architecture_section3.drawio
├── REPORT.md                    # Complete technical evaluation (tables, proofs & appendix)
└── requirements.txt             # Pinned Python dependencies
```

**Dataset Reference:** B. Wang, Y. Lei, N. Li, and N. Li, *"A Hybrid Prognostics Approach for Estimating Remaining Useful Life of Rolling Element Bearings,"* IEEE Transactions on Reliability, vol. 69, no. 1, pp. 401–412, 2020. DOI: `10.1109/TR.2018.2882682`.

**Author:** **Animesh** · B.Tech. Mechanical Engineering, IIITDM Kurnool · [asofficial3547@gmail.com](mailto:asofficial3547@gmail.com) · [github.com/Animesh3547/Tier3_PdM_System](https://github.com/Animesh3547/Tier3_PdM_System)

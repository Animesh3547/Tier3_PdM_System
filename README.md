# BEAM: Bearing Condition Monitoring & Fault Attribution Pipeline

A deterministic five-stage vibration monitoring, PCA anomaly detection, and Hilbert-envelope fault attribution pipeline evaluated across all **15 XJTU-SY run-to-failure bearings** (9,216 snapshots at 1.28 s each, Conditions 1–3). Executes real-time single-core CPU inference in **20.26 ms/frame** under Causal Auto-Band mode (`causal_auto`).

![Dataset](https://img.shields.io/badge/Dataset-XJTU--SY%20(15%20Bearings%20%C2%B7%209%2C216%20Frames)-334E68?style=flat-square)
![CPU Latency](https://img.shields.io/badge/CPU%20Latency-20.26%20ms%2Fframe-334E68?style=flat-square)
![Tests](https://img.shields.io/badge/Tests-12%2F12%20pytest-334E68?style=flat-square)
[![Report](https://img.shields.io/badge/Report-Technical%20PDF-334E68?style=flat-square)](REPORT.pdf)

[Technical Report (PDF)](REPORT.pdf) · [Markdown Report](REPORT.md) · [Results](#verified-results) · [Dashboard](#interactive-streamlit-workbench) · [Quickstart](#quickstart--reproducibility)

> **Scope Boundary:** Deterministic anomaly detection (PCA $T^2/Q$ + temporal persistence), analytical Hilbert-envelope attribution, and uncalibrated empirical Health Indicator (HI) trending — **not** Remaining Useful Life (RUL) or calibrated failure probability estimation.

![Five-Stage Condition Monitoring Architecture](images/architecture_section3.png)

| Stage | Role | Module |
| :--- | :--- | :--- |
| **Stage 1** | Drop NaN, flatline, dead, or clipped frames; reset persistence | `edge_pipeline/sensor_health.py` |
| **Stage 2** | Score 7D features via PCA $T^2/Q$ with Complete Decomposition Contribution (CDC) / $e_j^2$ attribution | `edge_pipeline/anomaly_funnel.py` |
| **Stage 3** | Latch 3-of-5 breaches ($C_t \le 1$ hysteresis; optional Dual-Axis OR) | `edge_pipeline/temporal_persistence_gate.py` |
| **Stage 4** | Demodulate resonance band on confirmed alarms for kinematic tones | `edge_pipeline/kinematic_dsp.py` |
| **Stage 5** | Smooth composite score via EWMA into uncalibrated 0–100% HI | `edge_pipeline/health_tracker.py` |

---

## Verified Results

| Metric | Verified Result (15 Bearings · 9,216 Frames) | Engineering Context / Caveat |
| :--- | :--- | :--- |
| **Lead Gain vs. RMS ($\mu+3\sigma$)** | **+18.5 min** drift-adjusted median (**+32.0 min** overall) | Excludes 3 early `1X/2X` drift runs (`3_1`, `3_4`, `2_1`); -3 to +2 min on rapid fractures |
| **Fault Attribution (`causal_auto`, #N-1)** | **12 / 15** exact dominant matches (**0 / 15** misses) | Matches offline presets (0.00 min median lead Δ) with no carrier-band look-ahead |
| **False Alarm Profile (3-of-5 Gate)** | **0.0%** in-sample calibration FAR (14 / 15 runs) | 1.84% on `Bearing3_1`; **88.1%–99.2%** cross-bearing OOS FAR mandates per-asset calibration |
| **Determinism vs. Isolation Forest** | **0 min** onset jitter across runs (Cond. 1) | `IF (c=0.05)` + Persistence: 5–18 min seed jitter; `IF (c=0.01)` never fired on `1_1` & `1_4` |
| **Empirical Health Indicator (Stage 5)** | Median Spearman $\rho = -0.934$ (0 / 9,216 floor-clipped) | Uncalibrated power law $90\tilde{S}^{-0.35}$ (`Bearing3_5` ends at 43.6% EOL; 0.00–0.06 step monotonicity) |
| **Runtime & Verification** | **20.26 ms/frame** CPU · **12 / 12** `pytest` | Exact CDC / $Q$ contribution reconstruction verified to `< 5e-13` |

---

## Visual Evidence

### Lifecycle Detection Across Failure Regimes

![Representative Bearing Lifecycles](images/lifecycle_representative.png)

*Contrasts gradual cage instability (`Bearing1_4`, +56 min over plain RMS), rapid outer-race step wear (`Bearing2_5`), and early `1X/2X` operating drift (`Bearing3_1`: PCA trip `#465` ahead of plain RMS `#2342` and localized `BPFO` `#2393`).*

### Physical Spectral Attribution (`Bearing1_4` Cage Defect)

![Bearing1_4 STFT and Hilbert Envelope Spectral Proof](images/case_study_bearing1_4.png)

*Inside `[8000, 12400] Hz`, Hilbert envelope demodulation resolves `FTF` = 13.49 Hz and its harmonic comb through `5×FTF` (~67.5 Hz) while broadband RMS remained flat below the healthy baseline mean.*

**Full 15-bearing tables, ablation plots, and derivations → [REPORT.pdf](REPORT.pdf) | [REPORT.md](REPORT.md)**

---

## Engineering Choices & Limitations

### Key Design Choices
- **Small-sample PCA stability:** Component count is capped at `max(1, min(k_90%, p - 1, floor(n/3)))` with eigenvalue floors and finite-sample $F$-limits, preventing shallow-tree saturation on 8–24 frame baselines.
- **Causal band selection:** Stage 2 monitors `[2000, 12400] Hz` while Stage 4 picks `[2–6]`, `[4–8]`, or `[8–12.4] kHz` strictly from initial baseline medians to eliminate look-ahead.
- **Disjoint kinematic windows:** Slip search half-widths (`min(max(2.5, 0.02*f0), 3.5, 0.45*gap)` Hz) isolate `2×BPFO` from `BPFI+1X` under shaft slip.
- **Exact additive attribution:** Non-negative $T^2$ CDC and squared residual $Q$ contributions decompose every anomaly snapshot to `< 5e-13` normalized sum error.

### Documented Deployment Bottlenecks
- **Asset-specific calibration required:** Cross-bearing out-of-sample FAR reaches **88.1%–99.2%** within the same speed/load regime, ruling out uncalibrated cross-machine transfer.
- **Multivariate drift precedes spalling:** Thousand-minute alarms on `Bearing3_1`, `3_4`, and `2_1` reflect gradual `1X/2X` rotor drift up to 1,928 min before localized bearing tones appear.
- **Retrospective split & abrupt fractures:** Offline evaluation calibrates on the initial 15% of each lifecycle (field use needs a fixed commissioning window), and 3-of-5 persistence lags RMS by 3 min on 42 min brittle fractures (`Bearing2_4`).
- **Axis asymmetry & weak-contrast ties:** Orthogonal axes vary across faults (+12 to +42 min earlier on Vertical for 4 bearings; handled by Dual-Axis OR at a 1.99% nominal raw FAR bound), while tied sub-band growth (`1.488×` vs. `1.472×` on `Bearing1_4`) motivates Fast Kurtogram weighting in Stage 4.

---

## Interactive Streamlit Workbench

[`dashboard/app.py`](dashboard/app.py) launches a two-page decision-support interface (**Asset Health & Trend** and **Physical Diagnosis**):

1. **1-Click XJTU-SY Benchmark Mode** — Runs Conditions 1–3 with automatic RPM/band presets, `Horizontal` / `Vertical` / `Dual-Axis OR` gating, Stage 2 $T^2/Q$ contribution breakdowns, and Stage 4 Hilbert envelope, FFT, and STFT views.
2. **Guided 3-Step Custom Workflow** — Updates geometry and limits in `edge_pipeline/config.json` → trains PCA baselines from healthy `.csv`/`.mat` files → runs single-file or batch inference.

---

## Quickstart & Reproducibility

Benchmark scripts expect the XJTU-SY dataset under `Dataset/XJTU-SY/` (`35Hz12kN`, `37.5Hz11kN`, `40Hz10kN`).

```powershell
# 1. Clone repository and enter workspace
git clone https://github.com/Animesh3547/Tier3_PdM_System.git
cd Tier3_PdM_System

# 2. Create virtual environment and install pinned dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Launch the interactive Streamlit dashboard
.\.venv\Scripts\streamlit.exe run dashboard/app.py

# 4. Run the verified regression & mathematical check suite (12/12 pytest)
.\.venv\Scripts\python.exe -m pytest -v

# 5. Reproduce Condition 1 ablation, 15-bearing presets, and Causal Auto-Band benchmarks
.\.venv\Scripts\python.exe -B benchmarks/run_v2_ablation.py
.\.venv\Scripts\python.exe -u -B benchmarks/run_15bearing_benchmark.py
.\.venv\Scripts\python.exe -u -B benchmarks/run_zero_leakage_comparison.py
```

<details>
<summary>Repository Structure</summary>

```text
Tier3_PdM_System/
├── edge_pipeline/      # Core 5-stage DSP, PCA, persistence, kinematic & HI modules + config.json
├── dashboard/          # 2-page Streamlit workbench (app.py, data_provider.py, views/)
├── benchmarks/         # Ablation, 15-bearing, and Causal Auto-Band benchmark scripts & verified JSON outputs (local reproduction scripts; excluded from exp/PCA Git tree)
├── images/             # Verified architecture & benchmark visuals rendered in README & REPORT
├── tests/              # Pytest sanity/integration suite & CDC exactness verification
├── REPORT.md           # Full technical evaluation (tables, proofs & appendix)
├── REPORT.pdf          # Compiled 11-page technical evaluation PDF
└── requirements.txt    # Pinned Python dependencies
```

</details>

**Dataset Reference:** B. Wang, Y. Lei, N. Li, and N. Li, *"A Hybrid Prognostics Approach for Estimating Remaining Useful Life of Rolling Element Bearings,"* IEEE Transactions on Reliability, vol. 69, no. 1, pp. 401–412, 2020. DOI: `10.1109/TR.2018.2882682`.

**Author:** **Animesh** · B.Tech. Mechanical Engineering, IIITDM Kurnool · [asofficial3547@gmail.com](mailto:asofficial3547@gmail.com) · [github.com/Animesh3547/Tier3_PdM_System](https://github.com/Animesh3547/Tier3_PdM_System)

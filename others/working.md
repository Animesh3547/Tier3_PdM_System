# Working Log — How & Why Things Changed (`Tier3_PdM_System`)

> Shared engineering log explaining **why** each decision was made, **how** changes were implemented, what empirical checks showed, and what comes next.

---

## Session 1 — Baseline Setup, XJTU-SY Condition 1 & Initial Ingestion (`2026-11-29` – `2026-11-30`)

### Why We Did This
- Original repository used purely synthetic sine/Gaussian-noise loops (`orchestrator.py`, `train_baseline.py`, `fault_injector.py`, `dashboard/data_provider.py`) and hardcoded KPIs in the Streamlit pages.
- To validate against real industrial run-to-failure vibration signals at fixed speed and load, we downloaded **XJTU-SY Condition 1 (`35Hz12kN` — `2100 RPM`, `12 kN`, 5 bearings: `Bearing1_1`–`Bearing1_5`)** into `Dataset/XJTU-SY/` (616 CSVs + official PDF, documented in `data.md`).
- We initially built general `.csv`/`.mat` ingestion (`edge_pipeline/data_ingestion.py`), `edge_pipeline/pipeline_runner.py`, and a 3-page Streamlit layout (`dashboard/app.py` + `dashboard/views/`) to remove hardcoded/simulated values from the UI and CLI scripts.

### Why We Shifted to Roadmap 2.0 (`2026-12-03`)
- While the UI and ingestion worked, running real `Bearing1_1` data through the untouched `edge_pipeline/` math revealed that **fixing the DSP, statistical baseline, and physical validation must come before final UI polish**—so the numbers shown to a professor or maintenance engineer are scientifically defensible.

---

## Module 1 — Architecture Audit (`2026-12-03`)

### Why We Audited Before Editing Core Math
- Before replacing `IsolationForest` or changing DSP filters, we needed exact visibility into how data passes between Layers 1–5 (`SensorHealthGate` → `ScadaAnomalyFunnel` → `AlarmPersistenceGate` → `KinematicPhysicsEngine` / `PrognosticHealthTracker`) and where real `Bearing1_1` signals actually fail.

### Current Data Flow Map
```text
CSV Files (data_ingestion.py)
   │  natural-sorted 1D float64 blocks (N = 32,768 for XJTU-SY @ 25.6 kHz)
   ▼
[Layer 1] SensorHealthGate (sensor_health.py)
   │  checks: RMS >= 0.01, clip_fraction <= 0.05 (|x| >= max_clip_limit), exact flatline
   ▼
[Layer 2] ScadaAnomalyFunnel (anomaly_funnel.py)
   │  7D vector: [RMS, Kurtosis, Crest Factor, Skewness, 1X Amp, 2X Amp, HF Energy (>1kHz)]
   │  IsolationForest(contamination=0.05) -> is_anomalous
   ├─────────────────────────────────────────┐
   ▼                                         ▼
[Layer 3] AlarmPersistenceGate        [Layer 5] PrognosticHealthTracker
   │  sliding window (5 frames, >=3)     │  raw L2 norm deviation -> 0..100% health
   ▼ (only when is_confirmed == True)
[Layer 4] KinematicPhysicsEngine (kinematic_dsp.py)
   │  raw FFT peaks (1X, 2X) + Hilbert envelope peaks (BPFO, BPFI, FTF, BSF) > mean + 2*std
```

### What We Observed on Real Data (`Bearing1_1`, 123 files, baseline = `1–18.csv`)
| Layer | Observation on `Bearing1_1` | Why It Happens (Root Cause) | Decision for Next Modules |
| :--- | :--- | :--- | :--- |
| **L1: Sensor Gate** | Default `clip=4.95` rejected `41/123` files (`83–123.csv`). | `4.95` assumes `±5 V` DAQ voltage; XJTU-SY is scaled in `g` (peaks reach `~30 g`). Also lacks `NaN`/empty checks and unreachable flatline logic. | Make clipping limit unit-aware (`config.json`), add `isfinite`/empty guards, and use `std`/peak-to-peak flatline check. |
| **L2: Anomaly Funnel** | `1.csv` (inside training set!) flagged `anom=True`; `75/123` flagged with heavy early chatter (`23..65`). | `IsolationForest(contamination=0.05)` forces 5% outliers on small `N=18` baseline; unnormalized `rfft` features vary with `N`/`fs`. | **Module 3:** Replace `IsolationForest` with standardized **Mahalanobis Distance** or **PCA ($T^2$ & $Q$-residual)** trained strictly on healthy baseline with 3-sigma / 99% threshold. |
| **L3: Persistence Gate** | Suppressed single spikes (`1.csv`, `60.csv`), confirming the design works. | Still waits 5 frames on cold start, lacks hysteresis, and leaves stale bits in `state_queue` if L1 aborts. | **Module 3:** Add clean hysteresis / cold-start handling and document false-alarm count *without* vs *with* Layer 3. |
| **L4: Kinematic DSP** | Falsely flagged `BPFI`+`1X` on healthy `1.csv` and flagged **all 5 faults** on `110/120.csv` (true fault = Outer Race `BPFO = 107.91 Hz` only, which surged `36.1 → 2999.7`). | 1) Envelope `|hilbert|` is not mean-centered (`DC = 4069.6 → 24,368.4`). 2) Hardcoded `[2000, 4000] Hz` band isn't verified via STFT. 3) Binary `mean+2*std` ignores baseline levels, harmonics (`2x–3x`), and narrow-band energy ratios. | **Module 2:** Inspect STFT spectrograms across XJTU-SY Condition 1 to justify resonance band, fix envelope DC removal & window normalization, and compute narrow-band kinematic energy ratios vs. healthy baseline. |
| **L5: Health Tracker** | `HF Energy` (`802,489.6`) = **`99.999984%`** of `L2 norm²`; Health saturated at **`0.0%`** from `90.csv` through `123.csv`. | Raw Euclidean norm lets unnormalized `HF Energy` crush `RMS` (`0.65`) and `Kurtosis` (`3.99`), and `100 - dev_ratio*100` clips at 0 once `HF` doubles. | **Module 3:** Replace with standardized statistical Health Index (smoothed Mahalanobis / PCA $T^2$) + per-feature `% change over baseline`. |

### Module 1 Status
- **Verified & Complete.** Ready to execute **Module 2 — Real Data & Physics Foundation**.


# my recomendation  14:23 3/12/26


i am thinking of adding these comparison so keep it in mind . In academic research, presenting your project as an **engineering evolution** is called an **ablation and baseline study**, and professors value it far more than a polished final result presented in isolation.

### Why Professors Respect the "Evolution" Narrative

1. **It replaces opinion with evidence:** Instead of verbally arguing that Isolation Forest is noisy on small healthy baselines, you put its actual failure plot right next to your upgraded model on the same bearing run.
2. **It proves scientific maturity:** Most students hide failed experiments to look smart. Showing *"I tried v1 $\rightarrow$ observed a specific failure mode $\rightarrow$ diagnosed the mathematical cause $\rightarrow$ engineered v2"* signals that you think like a researcher.
3. **Zero extra data work:** You are not building a second project. You run all methods on the **exact same XJTU-SY Condition 1 feature matrix**, keeping the experiment tightly contained.

---

### Your 3-Stage Evolution Benchmark (One Clean Experiment)

Instead of three disconnected tests, stack them as a single progression on the same healthy-to-failure bearing runs:

| Evolution Stage | Method Compared | What This Step Proves |
| --- | --- | --- |
| **Baseline A (Industry Standard)** | Naive Broadband RMS Threshold | Shows how late conventional alarms trigger—missing early micro-spalling until damage is severe. |
| **Version 1 (Your Initial ML)** | Isolation Forest (on extracted features) | Exposes high false-alarm noise, arbitrary `contamination` tuning, and non-monotonic health scores. |
| **Version 2 (Upgraded Grey-Box)** | Mahalanobis Distance or PCA ($T^2$ / $Q$) *without* Layer 3 | Proves deterministic statistical boundaries, earlier inception detection, and smoother degradation trending. |
| **Version 3 (Full Pipeline)** | Version 2 *with* Layer 3 Persistence Gate | Isolates the exact drop in transient false alarms caused by your temporal gate. |

Running these four rows side-by-side gives you **all three validations in one table**: lead time over RMS, superiority over Isolation Forest, and false-alarm suppression from Layer 3.

---

### Two Rules to Keep the Comparison Professor-Proof

A sharp PHM professor will immediately check whether you intentionally handicapped Isolation Forest to make your upgrade look good. Protect your credibility with two rules:

1. **Apples-to-apples inputs:** Feed Isolation Forest and PCA/Mahalanobis the **exact same feature vector** and the **exact same healthy baseline window** (e.g., first 10–15% of snapshots). Do not compare raw-feature Isolation Forest against envelope-feature PCA—otherwise the professor will say the DSP did all the work, not the statistical upgrade.
2. **Measure structural weaknesses, not just accuracy:** Compare them on three objective metrics where the difference is undeniable:
* **False Alarm Rate (FAR)** during the known healthy operating window.
* **Detection Lead Time** (minutes before end-of-life compared to broadband RMS).
* **Determinism & Monotonicity:** Run Isolation Forest across 5 different random seeds to show how its alarm point jitters, versus PCA/Mahalanobis producing the exact same boundary every single time.


TO KEEP EVERYTHING CLEAN LETS MAKE BRANCHES IN GIT HUB RIGHT NOW MAIN BRANCH IS ISOLATION FOREST WITH SIMULATED DATA LET IT BE MAIN , WE ALREADY CREATED A BRANCH IN WHICH WE ARE DOING CAHNGES NOW , THIS WILL BE V1 WITH EVERYTHING CORRECTED AND XTJU DATASET ( ISOLATION FOREST + TEH ECULOAIDAN + TEH PERSISTANCE GATE ) WE WILL FIX THE LOOP HOLES LATER.
V2 THE ROADMAP 2.0 , IS IT GOOD

---

## V1 Completion & Full XJTU-SY Condition 1 Benchmark (`2026-12-03`)

### Why We Benchmarked V1 Before Modifying Any Math
- Following the ablation strategy above, we locked **V1** on branch `exp/upgrade` with `edge_pipeline/config.json` configured for XJTU-SY Condition 1 (`25,600 Hz`, `2100 RPM`, `LDK UER204`, `sensor_clip_limit=50.0`) and ran `benchmarks/run_v1_benchmark.py` across all 5 bearings (`Bearing1_1`–`Bearing1_5`, 616 CSVs) using the **first 15% of each run** as the healthy baseline.
- This gives us an exact, apples-to-apples V1 baseline (data + plots) before creating `exp/v2` for Modules 2–4.

### Observed V1 Benchmark Results (`benchmarks/v1_results/V1_REPORT.md`)

| Bearing | Ground Truth | Files (Base) | RMS `mean+3std` 1st Alarm (Lead) | V1 IF Healthy FAR (Raw / Pers) | V1 1st Conf Alarm (Lead) | Health=0% Saturation | 5-Seed 1st Conf Jitter |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Bearing1_1` | Outer race | 123 (18) | 30 (93m) | 5.6% / 0.0% | 27 (96m) | Snap 79 (45 frames) | `[25, 48, 25, 27, 30]` |
| `Bearing1_2` | Outer race | 161 (24) | 36 (125m) | 8.3% / 0.0% | 40 (121m) | Snap 61 (101 frames) | `[39, 46, 40, 40, 39]` |
| `Bearing1_3` | Outer race | 158 (23) | 59 (99m) | 8.7% / 0.0% | 35 (123m) | Snap 128 (31 frames) | `[61, 29, 35, 35, 26]` |
| `Bearing1_4` | Cage | 122 (18) | 84 (38m) | 5.6% / 0.0% | 52 (70m) | Snap 122 (1 frame) | `[53, 47, 53, 52, 47]` |
| `Bearing1_5` | Inner + outer race | 52 (8) | 30 (22m) | 12.5% / 0.0% | 23 (29m) | Snap 42 (11 frames) | `[27, 24, 37, 23, 24]` |

### Key Evidence Captured in V1 Plots
1. **Persistence Gate Effectiveness (`v1_isolation_forest_ablation.png`):** `IsolationForest(contamination=0.05)` produced `5.6%–12.5%` raw false alarms inside the healthy training window itself across all 5 bearings; Layer 3 (`AlarmPersistenceGate`) reduced healthy-window FAR to **`0.0%`** on all 5 bearings.
2. **Non-Determinism of Isolation Forest (`v1_isolation_forest_ablation.png`):** Changing only `random_state` across 5 seeds (`[0, 7, 21, 42, 99]`) shifted the first confirmed alarm by **23 min** on `Bearing1_1`, **35 min** on `Bearing1_3`, and **14 min** on `Bearing1_5`.
3. **Euclidean Health Saturation (`v1_health_curves.png`):** Unnormalized `HF Energy` forced V1 Health Score to saturate at **`0.0%`** for **45 frames (`Bearing1_1`)**, **101 frames (`Bearing1_2`)**, **31 frames (`Bearing1_3`)**, and **11 frames (`Bearing1_5`)** while real RMS continued rising sharply.
4. **Layer 4 Kinematic Noise (`v1_kinematic_flags.png`):** Un-centered envelope + absolute `mean + 2*std` peak thresholds fired across healthy baseline snapshots and lit up unrelated fault classes during failure.

### Branch Plan
- `main`: Original simulated repository (untouched).
- `exp/upgrade`: **V1 Complete** (real XJTU-SY ingestion + dashboard + unmodified IsolationForest/Euclidean/Persistence + V1 benchmark artifacts).
- `exp/v2`: Branched from `exp/upgrade` to execute **Roadmap 2.0 Modules 2 → 4** and produce the V1 vs. V2 ablation comparison.

---

## Module 2 — Real Data & Physics Foundation (`2026-12-03`, `exp/v2`)

### Why We Changed Layer 1, Config, and Layer 4
1. **Hardcoded `[2000, 4000] Hz` Band Was Wrong for `LDK UER204` @ `25.6 kHz`:**
   - Running an STFT band-energy probe (`0–2k`, `2–4k`, `4–6k`, `6–8k`, `8–10k`, `10–12.8k Hz`) across all 5 Condition 1 bearings showed that `Bearing1_4` (Cage fault) barely moved in `2–4 kHz` (`1.2×`), while high-frequency structural resonance (`6–12.8 kHz`) jumped across all 5 bearings (`1_1`: `29.2×`, `1_2`: `94.7×`, `1_3`: `45.1×`, `1_4`: `4.9×`, `1_5`: `25.6×`).
   - Testing candidate envelope bands proved that **`[8000, 12400] Hz`** cleanly isolates every ground-truth fault (fixing `Bearing1_4` from misattributed `BSF (2.6×)` in `2–4 kHz` to **`FTF (13.4×)`**, and boosting `BPFO` growth to `240.6×` on `1_1`, `2043.6×` on `1_2`, `368.4×` on `1_3`).
2. **Envelope DC Offset & Unnormalized FFT:**
   - Mean-centering `amplitude_envelope` before Hann windowing + coherent-gain normalization (`2 / sum(window)`) removed the `4k–24k` DC leakage spike.
3. **Relative Narrow-Band Attribution vs. Absolute Binary Peaks:**
   - Replaced single-frame `mean + 2*std` thresholding with baseline-calibrated narrow-band energy ratios (`1x–3x` harmonics + `BPFI ± 1X` sidebands) plus a `20%` dominant-ratio noise-floor guard so broadband severe-stage noise does not mask the primary component.
4. **Sensor Gate Hardening (`sensor_health.py`):**
   - Added `NaN`/`Inf`/empty checks (`SENSOR_INVALID_OR_NAN`) and `std`-based flatline detection before RMS/clipping checks.

### Module 2 Verification (`Bearing1_1`–`Bearing1_5`)
- `SensorHealthGate` unit edge-case checks: **ALL PASSED**.
- `KinematicPhysicsEngine` (`[8000, 12400] Hz`, first 15% baseline):
  - `Bearing1_1` (Outer race): `base_false=1/18`, `late_dom=Outer_Race_BPFO` (`229.4×`)
  - `Bearing1_2` (Outer race): `base_false=0/24`, `late_dom=Outer_Race_BPFO` (`2091.6×`)
  - `Bearing1_3` (Outer race): `base_false=1/23`, `late_dom=Outer_Race_BPFO` (`550.4×`)
  - `Bearing1_4` (Cage): `base_false=0/18`, `late_dom=Cage_Defect_FTF` (`12.8×`)
  - `Bearing1_5` (Inner + Outer race): `base_false=0/8`, `late_dom=Outer_Race_BPFO` (`39.6×`) with `Inner_Race_BPFI` (`9.1×`) active
- **5/5 bearings matched ground truth** on dominant fault attribution.

---

## Module 3 — Statistical Health Index, Gate Tuning & 4-Stage Ablation (`2026-12-03`, `exp/v2`)

### Why We Replaced `IsolationForest` and Raw Euclidean Norm
1. **PCA ($T^2$ + $Q$-residual) Replaces `IsolationForest` (`edge_pipeline/anomaly_funnel.py`):**
   - `IsolationForest(contamination=0.05)` produced `5.6%–12.5%` false alarms inside healthy baseline windows and shifted first-alarm times by up to `35 min` across random seeds.
   - Standardizing the 7D normalized feature vector (`HF Band RMS` in `[8000, 12400] Hz` via Parseval instead of raw 11,500-bin sum) and fitting **PCA (`StandardScaler` + Hotelling's $T^2$ + Jackson–Mudholkar $Q$-residual at 99% / $\alpha=0.01$)** yields a **100% deterministic** boundary even on small healthy baselines (`n = 8..24`, capped `k <= n // 3` with regularized eigenvalue floor `1e-4`).
2. **Hysteresis & Cold-Start Persistence (`edge_pipeline/temporal_persistence_gate.py`):**
   - Removed the 5-frame cold-start blind spot, added latch hysteresis (`trigger_threshold=3` to latch, `clear_threshold=1` to clear), and added `reset()` on `SensorHealthGate` aborts.
3. **Smoothed Non-Saturating Statistical Health Index (`edge_pipeline/health_tracker.py`):**
   - Maps EWMA-smoothed composite statistic $\sqrt{0.5((T^2/T^2_{\lim})^2 + (Q/Q_{\lim})^2)}$ into `90–100%` inside the healthy 99% envelope and smooth power-law decay `90 * exp(-0.35 * log1p(stat - 1))` beyond threshold—eliminating `0.0%` saturation.

### 4-Stage Apples-to-Apples Ablation Results (`benchmarks/v2_results/V2_COMPARISON_REPORT.md`)
All 4 stages ran on **identical upgraded 7D features** and **identical first-15% healthy baselines**:

| Bearing | Ground Truth | Baseline A: RMS 1st (Lead) | V1: IF Healthy FAR (5-Seed Jitter) | V2: PCA (no L3) FAR / 1st | V3: PCA+L3 FAR / 1st (Lead) | Gain vs RMS | V1 → V3 0%-Sat Frames | V3 Dominant Fault |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Bearing1_1` | Outer race | 30 (93m) | 5.6% (`[23,28,24,24,28]`) | 0.0% / 20 | 0.0% / 22 (101m) | **+8m** | 45 → **0** | `Outer_Race_BPFO` |
| `Bearing1_2` | Outer race | 36 (125m) | 8.3% (`[41,39,46,41,40]`) | 0.0% / 32 | 0.0% / 34 (127m) | **+2m** | 101 → **0** | `Outer_Race_BPFO` |
| `Bearing1_3` | Outer race | 59 (99m) | 8.7% (`[60,42,60,60,42]`) | 0.0% / 27 | 0.0% / 31 (127m) | **+28m** | 31 → **0** | `Outer_Race_BPFO` |
| `Bearing1_4` | Cage | 88 (34m) | 5.6% (`[83,82,82,82,76]`) | 0.0% / 29 | 0.0% / 32 (90m) | **+56m** | 1 → **0** | `Cage_Defect_FTF` |
| `Bearing1_5` | Inner + outer | 30 (22m) | 12.5% (`[37,38,37,25,37]`) | 0.0% / 20 | 0.0% / 23 (29m) | **+7m** | 11 → **0** | `Outer_Race_BPFO` |

### Key Conclusions Verified by Plots (`benchmarks/v2_results/*.png`)
- **Early Detection:** V3 beats both Naive RMS (`+2m` to **`+56m`**) and IsolationForest on every bearing.
- **False-Alarm Control & Hysteresis:** Layer 3 turns intermittent early-spall V2 triggers (`Bearing1_4` frames 29–46, `Bearing1_5` frames 20–28) into clean, un-chattered latched alarms with `0.0%` healthy FAR and zero random-seed jitter.
- **Continuous Health Resolution:** Zero `0.0%`-saturation frames across all 616 snapshots (`v1_vs_v2_health_comparison.png`).

---

## Module 4 — Lean Decision-Support Dashboard (`2026-12-03`, `exp/v2`)

### Why We Streamlined to a 2-Page Layout
- Per Roadmap 2.0, professors and maintenance engineers need a focused decision-support tool without navigation bloat:
  1. **Sidebar (`dashboard/app.py`):** 1-click XJTU-SY bearing run selector (with axis & baseline % window) alongside custom `.csv`/`.mat` upload and live `config.json` bearing geometry editing.
  2. **Page 1 — Asset Health & Trend (`dashboard/views/overview.py`):** 5-layer gate KPIs, smoothed Statistical Health Index curve, normalized PCA $T^2$ & $Q$ ratios vs. `99%` limit, baseline-vs-snapshot `% Change` feature matrix, and collapsible diagnostic audit log + CSV export (removing the redundant separate audit page).
  3. **Page 2 — Physical Diagnosis (`dashboard/views/diagnostics.py`):** Snapshot scrubber, **STFT spectrogram** with `[8000, 12400] Hz` resonance band overlay, **Hilbert Envelope spectrum** with `FTF`/`BSF`/`BPFO`/`BPFI` markers, **Raw FFT** with `1X`–`3X` markers, and baseline-relative narrow-band growth table.

### Module 4 Verification
- AST syntax check across all 14 source files: **PASSED**.
- `AlarmPersistenceGate` cold-start, hysteresis, and `reset()` unit checks: **PASSED**.
- End-to-end `train_baseline` + `run_inference` integration check on `Bearing1_1` (`123` files, `Outer_Race_BPFO`): **PASSED**.
- Streamlit `AppTest` smoke check across `app.py` (all 3 sidebar modes), `views/overview.py` (`5` KPI metrics), and `views/diagnostics.py` (`4` KPI metrics, STFT + Envelope + FFT): **PASSED (0 errors, 0 warnings)**.

---

## PCA $T^2$ & $Q$-Residual Feature Contribution Upgrade (`2026-12-12`, `exp/v2`)

### Why We Added Contribution Decomposition Before Updating the UI
- Knowing only `t2_norm` and `q_norm` tells an engineer *that* a bearing drifted outside its 99% healthy envelope, not *which* of the 7 indicators drove the breach.
- We implemented **Complete Decomposition Contribution (CDC)** for Hotelling's $T^2$ ($c_j^{T^2} = (P \Lambda^{-1/2} P^T z)_j^2$) and exact squared-residual decomposition for $Q$ ($c_j^Q = ((I - P P^T) z)_j^2$) inside `edge_pipeline/anomaly_funnel.py` (`compute_pca_feature_contributions`) and wired all 8 contribution fields (`t2_contrib`, `q_contrib`, `t2_norm_contrib`, `q_norm_contrib`, `t2_contrib_pct`, `q_contrib_pct`, `top_t2_feature`, `top_q_feature`) into `edge_pipeline/pipeline_runner.py` (`run_inference()`), without touching any dashboard files.
- We also removed `round(..., 3)` truncation on `t2`, `t2_norm`, `q`, `q_norm`, and `composite_stat` in `pipeline_runner.py` so the exact sum identity $\sum_j \tilde{c}_j = \text{norm}$ holds to machine precision, and persisted `scaler_mean`, `scaler_scale`, `pca_mean`, `pca_components`, and `pca_eigenvalues` in `baseline_meta.json`.
- Created `pca.md` documenting the full statistical PCA + CDC math, verified milestone numbers, and scope boundaries (adhering strictly to `user.md`).

### Verification Results (`tests/verify_pca_contributions.py` on XJTU-SY `Bearing1_1`)
- **Test 1 (Exact Sum Identity across 123 snapshots):** PASSED — max error `2.842e-14` ($T^2/\text{lim}$) and `4.547e-13` ($Q/\text{lim}$).
- **Test 2 (Synthetic $+5\sigma$ Single-Feature Injection):** `Kurtosis`, `RMS`, and `HF Band RMS` each ranked #1 (`TotalNorm = 5.737`, `7.643`, `7.566`; `Q` shares `68.96%`, `80.01%`, `79.61%`).
- **Test 3 (Real `Bearing1_1` Milestones):**
  - Healthy (`5.csv`, in-sample): `t2_norm=0.163`, `q_norm=0.052`, `HI=98.1%`.
  - Fault Onset (`22.csv`): `t2_norm=0.353`, `q_norm=2.761`, `HI=87.3%` — driven by impulsive `Crest Factor` (`39.56%` of $Q$) and `HF Band RMS` (`36.95%` of $Q$, `+44.11%`).
  - Severe Wear (`122.csv`): `t2_norm=40.252`, `q_norm=2011.257`, `HI=7.6%` (`Outer_Race_BPFO`) — driven by bulk `RMS` (`71.08%` of $Q$, `+567.10%`).
- **Test 4 (Edge Cases & Regression):** Zero-deviation ($x=\mu$), full-rank $k=7$ ($Q=0$), Layer 1 `NaN` rejection, and `dashboard/dashboard_single_file.py` `AppTest` all PASSED.

---

## Phase 1 Fortification & Catch Resolutions (`2026-12-12`, `exp/v2`)

### Why We Made These Targeted Fixes
1. **1.1 Software Hygiene (`train_baseline.py`, `sensor_health.py`, `requirements.txt`, `tests/test_pipeline_sanity.py`):**
   - Replaced stale `"IsolationForest"` CLI `--help` text in `edge_pipeline/train_baseline.py` with `"PCA (T^2/Q)"`.
   - Aligned `SensorHealthGate` default `max_clip_limit=50.0` with `edge_pipeline/config.json` and added `SensorHealthGate.from_config(config)` so direct instantiation cannot silently diverge.
   - Pinned exact `.venv` package versions in `requirements.txt` (adding `pytest==9.2.0`) and added `tests/test_pipeline_sanity.py` covering Layers 1–5 (`6 passed`).
2. **1.2 Dual-Axis Evaluation (`pipeline_runner.py`, `benchmarks/phase1_checks.py`):**
   - Added `run_dual_axis_inference()` evaluating `Horizontal` and `Vertical` axes with separate `15%` baselines and fusing via OR gating across Layer 3 confirmed alarms and `min(HI_H, HI_V)`.
   - On Condition 1, Dual-Axis matched Horizontal's `#22` (`101m` lead) on `Bearing1_1` and captured Vertical's `#11` (`41m` lead, `+12 min` earlier than Horizontal `#23`) on `Bearing1_5` with `0.0%` in-sample calibration FAR.
   - **Theoretical Caveat Logged:** OR-fusing two independent $\alpha = 0.01$ monitors raises the nominal unseen-data family-wise raw FAR bound toward $1 - (1 - 0.01)^2 = 1.99\%$ (vs. $1.00\%$ single-axis).
3. **Catch 2A — `Bearing1_5` Vertical Onset (`#11`) Audit:**
   - Traced `#8–#52`: Layer 3 latched at `#11` with **0 dropouts** across all `42` subsequent frames (`#11`–`#52`), with raw $Q/\lim$ dipping below `1.0` only at `#18` and `#23` (`0.663`, held by hysteresis).
   - Standardized $z$-scores show monotonic growth in `1X Amp` (`+0.31σ` at `#8` → `+1.60σ` at `#11` → `+4.50σ` at `#30`) and `2X Amp` (`+1.40σ` → `+2.23σ` → `+3.13σ`), paired with negative `Kurtosis` shifts (`-3.17σ` at `#10`, `-3.94σ` at `#11`, `topQ = Kurtosis 73.4%`) amplified against the tiny `n = 8` baseline before `HF Band RMS` climbed (`+2.07σ` at `#30`).
4. **1.4 + Catch 1 — Non-Overlapping Slip-Aware Kinematic Windows (`kinematic_dsp.py`):**
   - Replacing fixed `±2.5 Hz` with unconstrained `±4% / ±8.0 Hz` initially overlapped `BPFI+1X` with `2×BPFO` (`8.72 Hz` gap at `2100 RPM`) and `BPFI-1X` with `2×BSF` (`7.57 Hz` gap at `2100 RPM`), diluting `Bearing1_5 #51` `BPFO` from `39.60×` to `25.69×`.
   - Added `get_fault_frequency_windows(tolerance_hz=2.5, slip_tol_pct=0.02, max_tol_hz=3.5)` enforcing `half_width <= 0.45 * nearest_distinct_class_gap`, plus explicit `secondary_active_faults` logging and `get_condition_config()`.
   - Verified **`0` overlapping intervals** across `2100`, `2250`, and `2400 RPM`, eliminated `BPFO` dilution (`39.58×` vs `39.60×` fixed, retaining `BPFI = 9.08×` active), and kept Condition 1 healthy kinematic flag rate at `2/91 (2.2%)` (when checking all 6 classes including `1X`/`2X`; `1/91` across bearing classes alone).
5. **1.5 + Catch 3A — Cross-Bearing Out-of-Sample FAR & Small-`n` Limit Framing:**
   - Across `5 × 4 = 20` unseen bearing pairs in Condition 1, single-bearing PCA models produced **`100.0%` raw / `88.1%–90.4%` L3 cross-bearing FAR** due to asset-to-asset baseline amplitude/mounting differences—demonstrating empirically why per-asset baseline calibration is required.
   - Documented both sides of the small-`n` gap (`Bearing1_5`, `n=8, k=2`: `T2_lim=28.678` vs. `p99=5.460`): empirical `p99` collapses to the sample max with no OOS safety margin, while Hotelling's finite-sample $F$-multiplier provides an OOS prediction bound that widens at small `n`.

---

## Update: Phases 1.3, 2, and 3 Execution & Honest Benchmark Audit (2026-12-12, `exp/v2`)

### 1.3 DSP Carrier Band Verification Across All 3 XJTU-SY Conditions (`benchmarks/verify_carrier_bands.py`, `edge_pipeline/config.json`)
- Downloaded XJTU-SY Conditions 2 (`37.5Hz11kN`, 1,566 CSVs) and 3 (`40Hz10kN`, 7,034 CSVs) into `Dataset/XJTU-SY/` (total across Cond 1–3: `9,216` CSV snapshots).
- Measured Parseval sub-band RMS growth across `0–12.8 kHz` for all 15 bearings (`benchmarks/phase1_results/carrier_band_3conditions.json`) and configured per-condition structural resonance windows inside `edge_pipeline/config.json` (`condition_presets`) + `get_condition_config(..., condition_key=...)` in `edge_pipeline/pipeline_runner.py`:
  - **Cond 1 (`35Hz12kN`, 2100 RPM):** `[8000, 12400] Hz` (required for `Bearing1_4` Cage `FTF` growth in `8–12.8 kHz`).
  - **Cond 2 (`37.5Hz11kN`, 2250 RPM):** `[4000, 8000] Hz` (captures `Bearing2_3` `6–8 kHz = 13.03× -> FTF 131.4×`, `Bearing2_5` `4–6 kHz = 15.60× -> BPFO 336.5×`, `Bearing2_2` `BPFO 187.5×`, `Bearing2_1` `BPFI 258.1×`).
  - **Cond 3 (`40Hz10kN`, 2400 RPM):** `[2000, 6000] Hz` (captures `Bearing3_2` `4–6 kHz = 7.21×` vs. `8–12.4 kHz = 2.05×`, attributing `Bearing3_1 BPFO 9016.2×`, `Bearing3_2 BPFI 75.8×`, `Bearing3_4 BPFI 358.5×`, `Bearing3_5 BPFO 63.7×`).

### Phase 2: Apples-to-Apples Ablation Fairness (`benchmarks/run_v2_ablation.py`, `benchmarks/v2_results/`)
- Separated legacy V1 HI comparison (`v1_vs_v2_health_comparison.png`, where unscaled V1 saturated to `0.0%` on `[45, 101, 31, 1, 11]` frames vs. V3 `0` frames) from same-7D-feature ML comparison (`ablation_4stage_timelines.png`, `ablation_summary_bars.png`).
- Added matched-threshold `IF (c=0.01)` across 5 seeds alongside `IF (c=0.05)` and explicitly plotted **`IF (c=0.05) + Layer 3`**:
  - Both `IF (c=0.05) + L3` and `PCA + L3` achieved `0.0%` **in-sample calibration FAR** across Condition 1, isolating Layer 3 gating as the calibration FAR suppressor rather than PCA alone.
  - At matched `α = 0.01`, `IF (c=0.01)` failed to fire before EOL (`[None]*5`) on `Bearing1_1` and `Bearing1_4` across all 5 seeds, whereas `PCA + L3` detected deterministically at `#22` (`101m` lead) and `#32` (`90m` lead).

### Phase 3: Full 15-Bearing Benchmark, Contributions & PHM Metrics (`benchmarks/run_15bearing_benchmark.py`, `benchmarks/phase3_results/`)
- Evaluated all 15 XJTU-SY bearings (`9,216` CSV snapshots in `1326.5s`, saved in `phase3_15bearing_summary.json` and `PHASE3_15BEARING_REPORT.md` with 3 visuals):
  - **Lead times (V3-H vs. Plain RMS `μ+3σ`):** Detected early gradual wear far ahead of RMS on `Bearing3_1 (+1877m)`, `Bearing3_4 (+1144m)`, `Bearing2_1 (+335m)`, `Bearing3_3 (+236m)`, `Bearing3_2 (+186m)`, `Bearing1_4 (+56m)`, `Bearing3_5 (+38m)`, `Bearing2_3 (+32m)`, `Bearing1_3 (+28m)`. On rapid/abrupt runs, V3-H matched RMS closely (`Bearing1_2 +2m`, `Bearing2_5 -1m` H / `+20m` Dual-Axis, `Bearing2_4 -3m` over a 42m total run).
  - **Dual-Axis Gains:** Vertical axis extended confirmed lead on `Bearing1_5 (+12m)`, `Bearing2_5 (+21m)`, `Bearing3_3 (+42m)`, `Bearing3_5 (+14m)`.
  - **FAR & Generalization:** `14/15` bearings achieved `0.0%` in-sample calibration FAR; `Bearing3_1` recorded `3.16%` (`12/380` baseline frames). Within-condition cross-bearing OOS healthy FAR reached `88.06%–99.23%` across all 15 models, confirming per-bearing calibration is mandatory.
  - **PHM Health Indicator:** `0` frames saturated at `0.0%` across all `9,216` snapshots. Spearman rank correlation stayed strongly negative (`-0.755` to `-0.993`, median `-0.934`), while step monotonicity (`mean = 0.203` post-baseline) dropped to `0.00–0.06` on long 1,500–2,538 frame runs (`Bearing3_1–3_4`, `Bearing2_3`) due to EWMA frame-to-frame jitter and mid-run kurtosis dips.
  - **Post-Hoc Feature Contributions (15-Bearing Mean):** `Q`-residual shifted from mixed onset (`1X Amp 21.9%`, `RMS 20.1%`, `HF Band RMS 18.7%`, `2X Amp 17.9%`, `Kurtosis 10.2%`) to `RMS` dominance at severe wear (`41.5%`, `+21.4 pp`, top `Q` driver on `11/15` bearings). `T²` shifted from `2X Amp` (`23.5%`), `Skewness` (`15.6%`), `Kurtosis` (`15.5%`), `Crest Factor` (`13.6%`) at onset to `HF Band RMS` (`31.4%`, `+22.3 pp`) and `RMS` (`31.0%`, `+18.9 pp`) at severe wear.
  - **5D vs. 7D Sensitivity (dropping `1X/2X`):** Reduced lead time on `9/15` bearings (notably `-605m` on `Bearing3_2`, `-107m` on `Bearing2_1`, `-76m` on `Bearing3_3`), tied on `2/15`, and improved `4/15` (`Bearing2_5 +67m`, `Bearing3_1 +65m`, `Bearing1_3 +1m`, `Bearing3_5 +1m`), showing shaft harmonics aid early coupling detection in several runs despite added unbalance sensitivity.
- **Regression Check:** Re-ran `pytest tests/test_pipeline_sanity.py -v` (`6 passed in 10.13s`) and `tests/verify_pca_contributions.py` (Tests 1–4 `PASSED`, max CDC/Q reconstruction error `2.842e-14` / `4.547e-13`).




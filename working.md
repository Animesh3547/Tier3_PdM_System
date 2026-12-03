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



# Project Understanding & Engineering Review (`Tier3_PdM_System`)

---

## 1. What This Project Is About

**Tier3_PdM_System** is a **Physics-Guided Predictive Maintenance (PdM) and Machine Condition Monitoring** prototype for rotating machinery (configured in `edge_pipeline/config.json` for an example centrifugal pump, `PUMP_04`, running at `1800 RPM` and sampled at `10,000 Hz`).

The core idea is to avoid relying solely on either fixed threshold alarms (which miss early degradation and generate false positives under changing conditions) or black-box ML (which lacks physical explainability). Instead, it implements a **layered edge-diagnostic waterfall** paired with a **Streamlit monitoring dashboard**:

1. **Human-in-the-Loop (HITL) Baseline Calibration (`edge_pipeline/train_baseline.py`)**
   - Requires explicit operator confirmation (`YES`) before capturing healthy reference vibration blocks and fitting an `IsolationForest` model (`models/iforest_baseline.pkl`).
2. **Layer 1 — Deterministic Sensor Health Gate (`edge_pipeline/sensor_health.py`)**
   - Validates raw signal integrity before any ML or DSP runs, checking for dead/unglued sensors (low RMS), clipping/overload, and frozen/flatline signals.
3. **Layer 2 — Feature Extraction & ML Anomaly Funnel (`edge_pipeline/anomaly_funnel.py`)**
   - Extracts a 7-dimensional prognostic vector from each signal block (`RMS`, `Kurtosis`, `Crest Factor`, `Skewness`, `1X RPM` FFT amplitude, `2X RPM` FFT amplitude, and high-frequency FFT sum `> 1000 Hz`) using a Hann-windowed `rfft`, then scores it with `IsolationForest`.
4. **Layer 3 — Temporal Persistence Gate (`edge_pipeline/temporal_persistence_gate.py`)**
   - Uses a sliding window (`deque`) requiring repeated anomalous frames (`trigger_threshold` out of `window_size`) before confirming an anomaly, suppressing transient shock false alarms.
5. **Layer 4 — Physics-Guided Kinematic Diagnostics (`edge_pipeline/kinematic_dsp.py`)**
   - Once an anomaly is confirmed as persistent, computes theoretical bearing fault frequencies (`BPFO`, `BPFI`, `FTF`, `BSF`) from bearing geometry and shaft RPM, applies bandpass filtering (`resonance_band`) + Hilbert envelope demodulation for bearing defects, and compares spectral peaks against theoretical fault frequencies and shaft harmonics (`1X`, `2X` RPM).
6. **Layer 5 — Health Score & Trend Tracking (`edge_pipeline/health_tracker.py`)**
   - Tracks rolling feature-vector norm deviation from a healthy baseline to output a `0–100%` health score and a `DEGRADING` / `IMPROVING` / `STABLE` status.
7. **Orchestration & Simulation (`edge_pipeline/orchestrator.py`, `edge_pipeline/fault_injector.py`)**
   - Ties all layers together in a simulated 1-second streaming loop and injects synthetic `BPFO` impulses to demonstrate end-to-end fault detection.
8. **Visualization (`dashboard/`)**
   - A multi-page Streamlit application (`app.py`, `pages/1_Overview.py`, `2_FFT.py`, `3_Envelope.py`, `4_Trend.py`) intended to display machine overview KPIs, raw FFT spectrum, envelope spectrum, and time-domain degradation trends.

**Current Maturity:** Proof-of-concept / architectural skeleton. All data sources are simulated, real DAQ/cloud integration is unimplemented, and the dashboard is largely disconnected from the edge pipeline.

---

## 2. Major Flaws & Corresponding Solutions

### A. Critical Mathematical & ML Flaws

#### 1. Unnormalized L2 Norm Completely Breaks `PrognosticHealthTracker`
- **Flaw:** In `edge_pipeline/anomaly_funnel.py` (`calculate_dsp_features`), the 7D feature vector combines features of vastly different magnitudes:
  - `rms` (~1.0), `kurt` (~3.0), `crest_factor` (~3.5), `signal_skew` (~0.0)
  - `amp_1x` and `amp_2x` (~tens of units)
  - `hf_energy` = `np.sum(yf[xf > 1000])`, which sums ~4,000 FFT bins (~200,000+ for `fs=10000`, `N=10000`, `N(0,1)` noise).
  - `edge_pipeline/health_tracker.py` (`calibrate_baseline`, `update`) computes `np.linalg.norm(features)` directly on this unscaled vector. Consequently, `hf_energy` contributes **>99.99%** of the Euclidean norm, rendering `RMS`, `Kurtosis`, `Crest Factor`, `Skewness`, `1X`, and `2X` virtually invisible to the health score.
- **Solution:**
  - Fit a `RobustScaler` or `StandardScaler` (computing per-feature `median`/`IQR` or `mean`/`std`) during `train_baseline.py` on all healthy baseline blocks and persist the scaler alongside the model.
  - Compute standardized z-score / Mahalanobis distance (or weighted root-mean-square deviation across normalized features) in `PrognosticHealthTracker` so every feature contributes proportionally.

#### 2. Baseline Calibration Mismatch Between `train_baseline.py` and `orchestrator.py`
- **Flaw:**
  - `train_baseline.py` does not compute or save baseline feature statistics for `PrognosticHealthTracker`.
  - Instead, `edge_pipeline/orchestrator.py` (lines 39–40) calibrates `health_tracker` using **a single newly generated random Gaussian noise block** (`np.random.normal(0, 1.0, ...)`). On real machinery, this compares actual vibration features against synthetic unit white noise, making `health_score` meaningless.
  - Furthermore, `IsolationForest(contamination=0.05)` forces ~5% of healthy training samples to be treated as outliers, leading to a ~5% baseline false-positive rate on healthy signals (and `50` samples is too small to stabilize an Isolation Forest over 7 dimensions).
- **Solution:**
  - Save a complete baseline bundle (e.g., `joblib` dictionary or `.pkl` + `.json` metadata containing: trained `IsolationForest`, feature scaler, healthy feature mean/std/cov, `sample_rate`, `rpm`, and feature names/schema version).
  - Validate config compatibility (`sample_rate`, `rpm`) at `load_baseline()` time so a model trained at one speed/sample rate cannot silently run on another.
  - Lower `contamination` (e.g., `0.005–0.01`) or calibrate the anomaly decision threshold using held-out validation percentiles of `decision_function()` rather than hardcoded `contamination=0.05`, and increase baseline capture size (e.g., 200+ blocks).

#### 3. Signed Deviation Bug in Health Score & Trend Logic
- **Flaw:** In `edge_pipeline/health_tracker.py` (lines 32–35), `deviation_ratio = (current_norm - self.baseline_norm) / self.baseline_norm`. If vibration energy drops slightly below the single-sample baseline (negative `deviation_ratio`), `100 - (deviation_ratio * 100)` exceeds `100` and clamps to `100.0%`—masking potential sensor attenuation or operating-state drop. Additionally, `IMPROVING` is reported whenever the rolling mean decreases by 5%, even if the signal simply fell due to machine coast-down or sensor detachment.
- **Solution:**
  - Use unsigned distance `np.linalg.norm(z_current)` (always `>= 0`) on standardized baseline features and map it via an exponential decay or calibrated sigmoid (e.g., `100 * exp(-k * max(0, d - d_tol))`) so health degrades smoothly toward `0%` without abrupt clamping artifacts.
  - Separate "operating state / RMS drop" from "mechanical improvement" and gate health updates on machine-running state (`RMS > running_min_rms`).

---

### B. Signal Processing & Physics Engine Flaws

#### 4. DC Component Leakage Masks Bearing Fault Peaks in Envelope Spectrum
- **Flaw:** In `edge_pipeline/kinematic_dsp.py` (`_envelope_spectrum`, lines 47–56), `amplitude_envelope = np.abs(analytic_signal)` is strictly non-negative, giving it a large positive DC mean. It is immediately Hann-windowed and passed to `rfft` **without DC removal**.
  - This creates a massive `0 Hz` peak (plus sidelobe leakage into low frequencies) in `env_yf`.
  - In `analyze_faults` (line 67), `find_peaks(env_yf, height=np.mean(env_yf) + 2*np.std(env_yf))` computes `mean` and `std` across `env_yf` *including* the huge DC peak, artificially inflating the peak detection threshold and hiding real bearing fault peaks—especially low-frequency `FTF` (~11.25 Hz).
- **Solution:**
  - Subtract the mean before windowing: `amplitude_envelope = amplitude_envelope - np.mean(amplitude_envelope)`.
  - Zero out or exclude bins below a minimum frequency (e.g., `< 2 Hz`) before computing adaptive peak thresholds, and prefer median/MAD (`median + k * MAD`) or local noise-floor estimation (median filter over surrounding frequency bins) rather than global `mean + 2*std`, which is skewed by single large peaks.

#### 5. Unnormalized FFT Magnitudes and Incorrect "HF Energy" Definition
- **Flaw:**
  - In both `anomaly_funnel.py` and `kinematic_dsp.py`, `np.abs(rfft(signal * np.hanning(n)))` is not normalized by `sum(window)` (coherent gain) or `sqrt(N * sum(window^2))`, and single-sided bins (except DC and Nyquist) are not scaled by `2`. Feature values therefore change arbitrarily if `sample_rate` or window duration `N` changes.
  - `hf_energy = np.sum(yf[hf_mask])` sums linear magnitudes rather than squared spectral power/RMS energy (`sum(|X|^2)` / Parseval's theorem).
- **Solution:**
  - Create a shared DSP helper module so `anomaly_funnel.py`, `kinematic_dsp.py`, and `dashboard/data_provider.py` compute identically normalized single-sided amplitude spectra (`2 * |rfft(w * x)| / sum(w)`) and true bandlimited RMS/power (`sqrt(sum(PSD[mask] * df))` or mean squared band power).

#### 6. Narrow Kinematic Matching & Config Geometry Collision
- **Flaw:**
  - `analyze_faults` in `kinematic_dsp.py` only checks the fundamental (`1x`) of `BPFO`, `BPFI`, `FTF`, `BSF`, ignoring harmonics (`2x BPFO`, `3x BPFO`) and `BPFI ± 1X RPM` modulation sidebands (a classic signature of inner-race faults passing through the load zone). Also, rolling element defects typically strike both races, producing strong `2 * BSF` energy.
  - There is no validation that `0 < resonance_band[0] < resonance_band[1] < 0.5 * sample_rate` before calling `scipy.signal.butter`, which will crash at runtime on invalid configs.
  - In `config.json`, `n_rollers=8, d=10, D=40, contact_angle=0, rpm=1800` produces `BPFO = 90.0 Hz` (`= 3X RPM`) and `BPFI = 150.0 Hz` (`= 5X RPM`), meaning integer shaft harmonics coincide numerically with bearing defect frequencies.
- **Solution:**
  - Validate filter bounds in `KinematicPhysicsEngine.__init__`.
  - Score faults using multi-harmonic confirmation (e.g., `1x` + `2x` harmonics and `±1X` sidebands for `BPFI`, plus `1x`/`2x` for `BSF`) and return confidence/amplitude ratios rather than plain booleans.
  - Include realistic bearing catalog parameters (e.g., SKF/NSK standard bearing geometry) in `config.json` and document expected fault frequencies dynamically.

#### 7. Unrealistic Fault Injection & Inconsistent Signal Simulation
- **Flaw:**
  - `edge_pipeline/fault_injector.py` injects single-sample Kronecker spikes (`faulty_signal[impact_indices] += 5.0`), whereas real spall impacts excite damped high-frequency structural resonances. Additionally, `astype(int)` truncation resets at the start of every 1-second batch, breaking phase continuity across batches.
  - `orchestrator.py` simulates pure white noise (`np.random.normal(0, 1.0, sample_rate)`) with no `1X`/`2X` rotational harmonics, whereas `dashboard/data_provider.py` simulates `30 Hz` + `60 Hz` sinusoids + `0.3 * randn` with no bearing faults.
  - `orchestrator.py` comment on line 68 says `# SIMULATION: Inject fault after Batch 25`, while line 69 executes `if batch_id >= 10:`.
- **Solution:**
  - Build a unified physics-based synthetic signal generator supporting continuous phase accumulation across frames, configurable shaft harmonics (`1X`, `2X`, `3X`), background noise, and damped-sinusoid resonance bursts (`A * exp(-decay * dt) * sin(2*pi*f_res*dt)`) for `BPFO`, `BPFI`, `BSF`, and `FTF`.
  - Fix the comment/threshold mismatch in `orchestrator.py`.

#### 8. Constant-Speed Assumption Without Order Tracking
- **Flaw:** `ScadaAnomalyFunnel` and `KinematicPhysicsEngine` assume fixed `rpm` from `config.json`. Even a small speed drift (e.g., ±3% under load) shifts higher harmonics and bearing fault frequencies outside `tolerance_hz=2.0` and causes `1X`/`2X` bin amplitudes in `IsolationForest` to drop sharply, triggering false anomalies and missed kinematic diagnoses.
- **Solution:**
  - Add instantaneous RPM estimation (from tachometer/keyphasor input or tracking the `1X` spectral peak within an expected operating band) and compute order-normalized spectra (orders relative to `1X`) or dynamically update `shaft_hz` and theoretical fault frequencies per frame.

---

### C. Dashboard & Architecture Integration Flaws

#### 9. Dashboard Is Disconnected from the Edge Pipeline & Displays Hardcoded/Fake Data
- **Flaw:**
  - `dashboard/pages/1_Overview.py` hardcodes static constants (`health_score = 92.4`, `trend_status = "STABLE"`, `anomaly_status = "NO"`, `verified_fault = "NONE"`) and ignores `config.json` and pipeline outputs.
  - `dashboard/pages/4_Trend.py` generates fake linear ramps (`np.linspace(...) + randn`) on every page render instead of showing real historical trend data.
  - `dashboard/data_provider.py` generates a brand-new random signal on every function call (`get_fft_data`, `get_envelope_data`, `get_features`, `get_feature_vector`), so the FFT page and Envelope page do not even inspect the same signal, and neither reflects `orchestrator.py` output.
  - `dashboard/data_provider.py` duplicates `get_features()` and `get_feature_vector()` (lines 69–80 and 99–110), neither of which is called by any page.
  - `dashboard/pages/2_FFT.py` hardcodes `1X RPM = 30 Hz`, `2X RPM = 60 Hz`, `3X RPM = 90 Hz` in Markdown instead of deriving them from `config.json`.
- **Solution:**
  - Have `orchestrator.py` persist telemetry snapshots (timestamps, sensor health state, 7D features, anomaly flag, persistence count, health score, trend status, verified fault flags, and latest/anomalous raw waveform or spectrum) to a lightweight store (e.g., SQLite DB or rotating JSONL/Parquet log).
  - Refactor `dashboard/data_provider.py` to read live/latest telemetry from that store (with an explicit "Demo / Simulation Mode" toggle if no live telemetry exists), remove duplicate dead functions, and render dynamic machine parameters and reference frequencies from `config.json` across all pages.

#### 10. Fragile Relative Paths & `sys.path` Hacks
- **Flaw:**
  - `orchestrator.py` and `train_baseline.py` open `'config.json'` and `'models/iforest_baseline.pkl'` using relative paths, failing if executed from the repository root (`python edge_pipeline/orchestrator.py`).
  - `dashboard/data_provider.py` modifies `sys.path.append(EDGE_PIPELINE)` at import time.
  - `README.MD` references lowercase `README.md` in its structure tree and contains unreplaced placeholders (`[Insert FFT Screenshot]`, etc.) at lines 210–216.
- **Solution:**
  - Resolve `config.json` and `models/` relative to `Path(__file__).resolve().parent` (or via CLI args / environment variables).
  - Package the project properly with `pyproject.toml` (or `__init__.py` modules + editable install `pip install -e .`) so `edge_pipeline` and `dashboard` use clean package imports.
  - Clean up `README.MD` placeholders and unused dependencies (`matplotlib` in `requirements.txt`, or pin exact dependency versions).

---

### D. Edge Reliability, Control Flow & Engineering Hygiene Flaws

#### 11. `SensorHealthGate` Missing `NaN`/`Inf`/Empty Checks & Unreachable Flatline Branch
- **Flaw:** In `edge_pipeline/sensor_health.py`:
  - Empty arrays (`len == 0`) raise `ZeroDivisionError` on line 25 (`clip_count / len(raw_signal)`).
  - `NaN` or `Inf` values bypass all three checks (`rms < min_rms` is `False` for `NaN`; `raw_signal == raw_signal[0]` is `False` for `NaN`), crashing downstream `rfft` / `IsolationForest`.
  - Check 3 (`np.all(raw_signal == raw_signal[0])`) is unreachable if the flatline value is `0.0` (caught as `SENSOR_DEAD_OR_UNGLUED`) or `>= 4.95` (caught as `SENSOR_CLIPPING`), and fails if a frozen ADC exhibits 1–2 bits of thermal/quantization noise.
  - Thresholds (`min_rms=0.01`, `max_clip_limit=4.95`) are hardcoded rather than configurable per sensor/unit in `config.json`.
- **Solution:**
  - Add early validation for empty arrays and non-finite values (`if len(raw_signal) == 0 or not np.all(np.isfinite(raw_signal)): return False, "SENSOR_INVALID_OR_NAN"`).
  - Replace exact equality flatline detection with a low-variance check (`np.std(raw_signal) < self.min_std` or `np.ptp(raw_signal) < self.min_ptp`) run before/independently of RMS, and move thresholds into `config.json`.

#### 12. Persistence Gate Hysteresis, Cold Start & Sensor-Failure State Contamination
- **Flaw:**
  - `orchestrator.py` hardcodes `window_size=5` while reading `persistence_threshold` (`3`) from `config.json`.
  - When `SensorHealthGate` aborts a batch (`orchestrator.py` lines 64–66), `persistence.state_queue` is neither reset nor decayed—so stale pre-dropout anomalies stay in the buffer when the sensor comes back online.
  - In `temporal_persistence_gate.py`, `len(self.state_queue) == self.window_size` prevents triggering during startup even if the first `trigger_threshold` consecutive blocks are all anomalous.
  - In `orchestrator.py` lines 82–90, the `if not is_anomalous: continue` waterfall stops kinematic verification immediately on any single normal frame—even when `sum(persistence.state_queue) >= trigger_threshold`—causing alarm chattering instead of clean hysteresis.
- **Solution:**
  - Put both `persistence_window_size` and `persistence_threshold` in `config.json` (and validate `1 <= trigger_threshold <= window_size`).
  - Use `sum(state_queue) >= trigger_threshold` (no need to wait for full `window_size` on cold start) and implement hysteresis (e.g., set an active alarm latch at `>= trigger_threshold`, clear only when anomalies drop to `<= clear_threshold`).
  - Reset or record a fault-clear event on repeated sensor failures, and run `physics_engine.analyze_faults` whenever the alarm latch is active rather than dropping on a single borderline frame.

#### 13. Zero Automated Tests, No Structured Logging, and Unpinned Dependencies
- **Flaw:** There are no unit tests, integration tests, or benchmark validations (e.g., CWRU/IMS datasets as noted in `README.MD`), no `logging` module usage (only `print`), and `requirements.txt` contains unpinned packages plus unused `matplotlib`.
- **Solution:**
  - Add a `tests/` suite using `pytest` covering:
    - `SensorHealthGate` (NaN, empty, flatline, low-noise flatline, clipping, dead sensor, healthy).
    - `KinematicPhysicsEngine` (known synthetic frequencies for `BPFO`, `BPFI`, `BSF`, `FTF`, `1X`, `2X`, and DC removal verification).
    - `AlarmPersistenceGate` (transient vs. persistent anomalies, hysteresis, reset).
    - `PrognosticHealthTracker` (feature scaling invariance and monotonic health degradation under increasing fault severity).
    - End-to-end pipeline test from `train_baseline` -> `orchestrator` -> telemetry output.
  - Replace `print` statements with Python's `logging` module, pin dependency versions in `requirements.txt` (removing unused `matplotlib` or adding `plotly` if upgrading dashboard charts), and add a validation script for CWRU/IMS bearing datasets.

# BEAM: Deterministic Five-Stage Bearing Condition Monitoring and Causal Fault Attribution

<p align="center">
  <strong>Animesh</strong><br>
  Department of Mechanical Engineering<br>
  Indian Institute of Information Technology Design and Manufacturing (IIITDM) Kurnool<br>
  Kurnool, Andhra Pradesh, India<br>
  <a href="mailto:asofficial3547@gmail.com">asofficial3547@gmail.com</a> · <a href="https://github.com/Animesh3547/Tier3_PdM_System">github.com/Animesh3547/Tier3_PdM_System</a>
</p>

---

*Abstract*—Small-sample deep-learning classifiers fail under cross-dataset domain shift on rolling-element bearings, while fixed broadband root-mean-square ($\mu + 3\sigma$) thresholds miss early spectral modulation and offline carrier-band presets introduce look-ahead leakage. This report evaluates **BEAM**, a deterministic five-stage monitoring and fault-attribution pipeline combining hardware integrity screening, regularized 7D Principal Component Analysis (PCA) Hotelling's $T^2$ and Jackson–Mudholkar $Q$-residual control charts calibrated on initial healthy baselines, a 3-of-5 persistence gate, causal Hilbert-envelope kinematic attribution, and an uncalibrated exponentially weighted moving-average (EWMA) Health Indicator (HI). Evaluated across all **15 XJTU-SY run-to-failure bearings (`9,216` `1.28 s` snapshots, Conditions 1–3)**, BEAM triggered confirmed alarms **29 to 2,073 min** before end-of-life (EOL), yielding an overall median lead gain of **+32.0 min** over broadband RMS (**+18.5 min** excluding three early `1X/2X` drift runs; **-3 to +2 min** on rapid fractures). Switching from offline presets to **Causal Auto-Band** mode (`band_mode="causal_auto"`) preserved **12 / 15** exact late dominant-fault matches (`0 / 15` complete misses, **0.00 min** median lead delta) at **20.26 ms/frame** single-core CPU inference and `0 / 9,216` zero-clipped HI frames (`Bearing3_5` ending at **43.6% HI at EOL** confirms uncalibrated RUL boundaries). In-sample calibration false alarm rate (FAR) was **0.0%** on **14 / 15** runs (`3.16%` retrospective and `1.84%` Causal Auto-Band on `Bearing3_1`), whereas within-condition cross-bearing out-of-sample FAR reached **88.1%–99.2%**, mandating per-asset commissioning calibration.

*Index Terms*—Condition monitoring, rolling-element bearings, multivariate control charts, PCA, Hilbert envelope demodulation, fault attribution, XJTU-SY.

> **Scope Boundary — Anomaly Detection & Attribution, Not Prognostic RUL:** This pipeline implements deterministic statistical control charts ($T^2/Q$), analytical Hilbert-envelope kinematic attribution, and an uncalibrated empirical Health Indicator (HI). It does **not** solve physical crack-propagation equations or estimate Remaining Useful Life (RUL) or calibrated failure probabilities.

## I. Introduction

An earlier prototype trained a CNN on 70 spectrogram images and achieved high apparent accuracy, yet suffered severe small-sample overfitting and failed under cross-dataset shift onto NASA IMS bearings. Meanwhile, broadband RMS ($\mu + 3\sigma$) thresholds remained blind to early high-frequency cage and modulation instabilities, and offline resonance presets tailored per condition relied on full-run spectral growth statistics. **BEAM** replaces stochastic black-box classifiers and retrospective tuning with per-asset deterministic statistical process control and analytical kinematic signal processing:

- **Small-$n$ Regularized PCA Control Charts:** Caps retained components at $k = \max(1, \min(k_{90\%}, p - 1, \lfloor n/3 \rfloor))$ with eigenvalue floors and Hotelling finite-sample $F$-limits, eliminating the `5–18 min` 5-seed onset jitter and shallow-tree saturation observed in `IsolationForest` on `8–24` frame baselines.
- **Causal Auto-Band Selection Without Carrier Look-Ahead:** Monitors a universal `[2000, 12400] Hz` Stage 2 band and dynamically picks Stage 4 carrier windows (`[2–6]`, `[4–8]`, or `[8–12.4] kHz`) strictly against initial healthy baseline medians.
- **Disjoint Kinematic Attribution & Exact Feature Decomposition:** Applies Complete Decomposition Contribution (CDC) for $T^2$ and squared residuals $e_j^2$ for $Q$ (`< 5e-13` sum error) alongside slip-guarded narrow-band Hilbert demodulation across `FTF`, `BPFO`, `BPFI±1X`, and `BSF`.
- **15-Bearing Empirical Audit & Failure-Mode Characterization:** Benchmarks all `15` XJTU-SY runs (`9,216` frames), explicitly separating early `1X/2X` rotor-dynamic drift (`Bearing3_1`, `3_4`, `2_1`) from localized bearing-tone emergence and documenting cross-asset calibration limits (`88.1%–99.2%` OOS FAR).

![Representative Bearing Lifecycles](images/lifecycle_representative.png)
*Figure 1: Representative lifecycle trajectories (`Bearing1_4` Cage, `Bearing2_5` Outer Race, `Bearing3_1` Outer Race) contrasting raw broadband RMS (right axis) against log-scaled normalized $T^2$ and $Q$-residual curves, 99% control limits, and first `PCA + Persistence` alarm markers. Top panel (`Bearing1_4`) caps the log axis at $3\times 10^3$ to keep the `#32` threshold crossing legible while annotating the off-scale `#122` EOL peak ($Q/Q_{\lim} = 7{,}079{,}750$); bottom panel (`Bearing3_1`) highlights PCA operating drift onset at `#465` prior to localized `BPFO` emergence at `#2393`.*

---

## II. Motivation & Baseline Failure Modes

Condition 1 (`35Hz12kN`) benchmarks exposed two concrete failure modes of simpler baselines:
1. **Broadband RMS ($\mu + 3\sigma$) Blindness:** Early high-frequency modulation and cage instability (`Bearing1_4`, `Bearing3_1`, `Bearing3_4`) carry negligible total variance initially, leaving raw RMS flat long after spectral shape shifts begin.
2. **Isolation Forest & Legacy L2 Clipping:** On identical 7D features across 5 random seeds, `IsolationForest(contamination=0.05)` exhibited **5–18 min seed jitter** in confirmed alarm onset and triggered **5.6%–12.5%** raw in-sample calibration alarms. The legacy baseline's unscaled Euclidean distance (`Legacy L2 Baseline`) also clipped **189 / 616** Condition 1 frames (`[45, 101, 31, 1, 11]`) to `0.0%` long before failure.

![Legacy L2 Baseline Clipping vs PCA Statistical HI](images/v1_vs_v2_health_comparison.png)
*Figure 2: Legacy L2 Baseline unscaled Euclidean score (`V1` dashed grey) clips early to `0.0%` on all five Condition 1 bearings (`189/616` frames), whereas the normalized statistical Health Indicator (`health_tracker.py`, solid blue) preserves a continuous downward slope to end-of-life (`0/616` zero-clipped frames by construction).*

---

## III. Five-Layer Methodology & Model Trade-Offs

![Five-Layer Condition Monitoring Architecture](images/architecture_section3.png)
*Figure 3: Three-band condition monitoring architecture separating static per-asset commissioning calibration (top), the conditional alarm and fault-attribution path (middle), and the continuous empirical Health Indicator branch (bottom). Arrow encoding: solid charcoal arrows = per-frame signal flow; dashed grey arrows = static per-asset commissioning parameters; dashed red arrow = integrity failure frame drop and persistence-buffer reset.*

As shown in Figure 3, each `1.28 s` vibration block (`32,768` samples at `25,600 Hz`) passes Stage 1 signal-integrity screening—dropping corrupt blocks and resetting persistence memory—before Stage 2 standardizes 7D descriptors $[\text{RMS}, \text{Kurtosis}, \text{Crest Factor}, \text{Skewness}, \text{1X}, \text{2X}, \text{HF Band RMS}]^T$ against the per-asset commissioning baseline $(\boldsymbol{\mu}, \boldsymbol{\sigma})$. From Stage 2, the pipeline splits into a continuous EWMA Health Tracker ($\alpha = 0.35$, Stage 5) on every valid frame and a conditional Stage 3 persistence gate ($M = 3$ of $W = 5$, hysteresis clear $C_t \le 1$, optional Dual-Axis OR) that triggers Stage 4 Hilbert envelope attribution only on confirmed alarms. In Causal Auto-Band mode (`causal_auto`), Stage 2 monitors `[2000, 12400] Hz` while Stage 4 selects the candidate band (`[2–6]`, `[4–8]`, or `[8–12.4] kHz`) maximizing Hann-windowed band RMS growth relative to band-matched healthy medians:

$$T^2 = \sum_{i=1}^{k} \frac{t_i^2}{\lambda_i} \le T^2_{\lim}, \qquad Q = \lVert \mathbf{z} - \mathbf{P}\mathbf{P}^T\mathbf{z} \rVert_2^2 \le Q_{\lim}, \qquad S = \sqrt{\frac{1}{2}\left[\left(\frac{T^2}{T^2_{\lim}}\right)^2 + \left(\frac{Q}{Q_{\lim}}\right)^2\right]}$$

$$\Delta_{\text{win}}(f_0) = \min\!\left(\max(2.5\text{ Hz},\, 0.02 f_0),\; 3.5\text{ Hz},\; 0.45\,\Delta_{\text{nearest}}\right), \qquad \text{HI}(\tilde{S}) = \begin{cases} 100 - 10\tilde{S}, & \tilde{S} \le 1 \\ 90\tilde{S}^{-0.35}, & \tilde{S} > 1 \end{cases}$$

Exact non-negative decomposition ($\sum_j c_j^{T^2} = T^2$ via CDC, $\sum_j c_j^Q = Q$ via $e_j^2$) isolates anomalous drivers [5], while the strictly positive $\text{HI}(\tilde{S}) = 90\tilde{S}^{-0.35}$ tail prevents hard `0.0%` clipping without physical RUL calibration; verified Stage 1 thresholds and module-to-stage mappings are cataloged in Appendix A.3.

### III-A Small-$n$ Covariance Stability & Model Selection Trade-Off

Fitting 7D PCA on short runs ($n = 8\text{–}24$) risks rank deficiency. Component count is capped at $k = \max(1, \min(k_{90\%}, p - 1, \lfloor n/3 \rfloor))$ to preserve $Q$-residual variance, with eigenvalue floors ($\lambda_i \ge 10^{-4}$, $\lambda_j^{\text{res}} \ge 10^{-6}$) and Hotelling's finite-sample $F$-multiplier. Because Jackson–Mudholkar's $Q_{\lim}$ relies on residual covariance eigenvalues ($\lambda_j^{\text{res}}$), it also carries high sampling variance at $n = 8, p = 7$. Still, **$n = 8$ (`Bearing1_5`, `Bearing2_4`) is PCA's lower statistical floor**: on `Bearing1_5` ($n=8, k=2$), $T^2_{\lim}$ widens **5.25x** above empirical `p99` (`28.678` vs. `5.460`), trading $T^2$ sensitivity for unseen false-alarm protection while empirical `p99` collapses to the sample max. Linear PCA was chosen **strictly for small-$n$ stability**, not universal superiority:

| Model Alternative | Exact Blind Spot Addressed | Minimum Data / Regime Requirement |
| :--- | :--- | :--- |
| **Ledoit–Wolf Shrinkage Mahalanobis** | Ill-conditioned covariance inversion at tiny $n$ without rank truncation | Small stationary baseline ($n \ge 8\text{–}15$); unimodal Gaussian |
| **Kernel PCA / One-Class SVM (RBF)** | Nonlinear healthy feature manifolds (e.g., curved load-amplitude couplings) | Moderate stationary healthy set ($n \ge 50\text{–}200$) for kernel bandwidth tuning |
| **GMM / Regime-Conditioned PCA** | Shifting speed and load operating regimes where single global $\boldsymbol{\mu}, \boldsymbol{\Sigma}$ fails | Multi-regime healthy samples covering each speed/load state |
| **Isolation Forest / Autoencoders** | Arbitrary non-Gaussian multimodality without parametric tail limits | Large diverse healthy datasets ($n \ge 200\text{–}1000+$) to control split variance |

---

## IV. 15-Bearing Quantitative Evaluation & Causal Auto-Band Comparison

### IV-A Fair Condition 1 Model Ablation

To isolate algorithmic performance from legacy scaling bugs, all Condition 1 detectors were evaluated on the exact same 7D feature matrix and 15% healthy calibration window (`[8000, 12400] Hz`, `n_base = 8–24`). Adding the 3-of-5 persistence filter to `IsolationForest(contamination=0.05)` reduced its in-sample calibration FAR from `5.6%–12.5%` down to **0.0%** on all 5 bearings—matching the PCA + Persistence pipeline and confirming that the **temporal persistence filter**, not PCA alone, eliminates calibration-window false trips—while retaining **5–18 min 5-seed onset jitter** versus **0 min** deterministic PCA onset. When contamination was matched to PCA's $\alpha = 0.01$ false-alarm rate, `IsolationForest(contamination=0.01)` failed to trigger before EOL across all 5 random seeds on `Bearing1_1` (`[None]*5`) and `Bearing1_4` (`[None]*5`), whereas PCA + Persistence detected deterministically at `#22` (`101m` lead) and `#32` (`90m` lead). This failure reflects small-$n$ tree-depth and quantile saturation rather than a script error: at $n_{\text{base}} = 18$, scikit-learn sets `max_samples = 18`, bounding tree height at $\lceil \log_2(18) \rceil = 5$, so the 1st-percentile empirical offset (`offset_ = -0.62` to `-0.67`) sits near the shallow-tree score floor, leaving EOL frames strictly positive (`decision_function` $= +0.022$ to $+0.053$ on `Bearing1_1`; $+0.007$ to $+0.051$ on `Bearing1_4`) with at most sparse non-persistent singletons (`0–6` raw on `Bearing1_1`, `0` on `Bearing1_4`) and `0` confirmed 3-of-5 triggers.

![Condition 1 Apples-to-Apples Ablation Summary](images/ablation_summary_bars.png)
*Figure 4: Condition 1 apples-to-apples ablation across identical 7D features showing confirmed detection lead times (left; `NF` denotes Never Fired before EOL across all 5 seeds at `c=0.01`) and 5-seed confirmed-onset jitter ranges alongside in-sample calibration FAR suppression (right; `IF Raw: 5.6%–12.5%` vs. `0.0%` once persistence is active).*

### IV-B Master 15-Bearing Summary (Retrospective Condition Presets)

| Bearing (Cond, $N$) | Ground Truth | RMS Lead | PCA+Persist Lead (Gain) | Late Fault (`#N-1`) & Match | Primary Limitation / Note |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `Bearing1_1` (C1, 123) | Outer race | 93m | 101m (**+8m**) | `Outer_Race_BPFO` (**Yes**) | Vertical lagged Horizontal by `47m` (`#69`) |
| `Bearing1_2` (C1, 161) | Outer race | 125m | 127m (**+2m**) | `Outer_Race_BPFO` (**Yes**) | Abrupt transition; RMS rises nearly together |
| `Bearing1_3` (C1, 158) | Outer race | 99m | 127m (**+28m**) | `Outer_Race_BPFO` (**Yes**) | Broadband masking triggers secondary tones |
| `Bearing1_4` (C1, 122) | Cage | 34m | 90m (**+56m**) | `Cage_Defect_FTF` (**Yes**) | Post-base HI monotonicity `0.04` (kurtosis dip) |
| `Bearing1_5` (C1, 52) | Inner + outer | 22m | 29m (**+7m**) | `Outer_Race_BPFO` (**Yes**) | Vertical `+12m` earlier (`#11`); `N_base=8` |
| `Bearing2_1` (C2, 491) | Inner race | 38m | 373m (**+335m**) | `Cage_Defect_FTF` (**No\***) | `1X/2X` onset drift; `BPFI 258.1x` sec. |
| `Bearing2_2` (C2, 161) | Outer race | 114m | 123m (**+9m**) | `Outer_Race_BPFO` (**Yes**) | `96.2%` OOS FAR requires per-asset calibration |
| `Bearing2_3` (C2, 533) | Cage | 405m | 437m (**+32m**) | `Cage_Defect_FTF` (**Yes**) | Post-base HI monotonicity `0.06` |
| `Bearing2_4` (C2, 42) | Outer race | 32m | 29m (**-3m**) | `Inner_Race_BPFI` (**No\***) | Abrupt 42m fracture; `M=3` lags; `BPFO 17.8x` sec. |
| `Bearing2_5` (C2, 339) | Outer race | 217m | 216m (**-1m**) | `Outer_Race_BPFO` (**Yes**) | Steep RMS step; Vertical `+21m` earlier (`#102`) |
| `Bearing3_1` (C3, 2538) | Outer race | 196m | 2073m (**+1877m**) | `Outer_Race_BPFO` (**Yes**) | `3.2%` cal. FAR; `125` dropouts; `Mon=0.00` |
| `Bearing3_2` (C3, 2496) | Multi (I,B,C,O) | 1882m | 2068m (**+186m**) | `Inner_Race_BPFI` (**Yes**) | `Mon=0.03`; all 4 faults `>8x`, `BPFO` sec. |
| `Bearing3_3` (C3, 371) | Inner race | 29m | 265m (**+236m**) | `Cage_Defect_FTF` (**No\***) | Broadband noise ties `BPFI 45.8x`; Vertical `+42m` |
| `Bearing3_4` (C3, 1515) | Inner race | 97m | 1241m (**+1144m**) | `Inner_Race_BPFI` (**Yes**) | `BPFI` flags `#1267` (`993m` post-PCA); `Mon=0.03` |
| `Bearing3_5` (C3, 114) | Outer race | 42m | 80m (**+38m**) | `Outer_Race_BPFO` (**Yes**) | Vertical `+14m` earlier (`#20`); EOL HI `43.6%` |

*\*Dominant label mismatched; ground-truth fault flagged as secondary active (`0 / 15` complete misses).*

<details>
<summary>Extended 15-Bearing Metrics (Dual-Axis OR, In-Sample vs. Cross-Bearing OOS FAR, HI Monotonicity, 5D vs. 7D Check)</summary>

| Bearing | Dual-Axis OR Lead (Axis) | In-Sample Persistence FAR | Cross-Bearing OOS Persistence FAR | HI Monotonicity (Post) | Spearman $\rho$ | 5D Lead ($\Delta$ vs. 7D) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Bearing1_1` | 101m (Horiz.) | 0.0% | 89.0% | 0.34 | -0.978 | 99m (-2m) |
| `Bearing1_2` | 127m (Both) | 0.0% | 88.1% | 0.30 | -0.873 | 127m (+0m) |
| `Bearing1_3` | 127m (Horiz.) | 0.0% | 88.2% | 0.53 | -0.993 | 128m (+1m) |
| `Bearing1_4` | 90m (Horiz.) | 0.0% | 89.0% | 0.04 | -0.932 | 82m (-8m) |
| `Bearing1_5` | 41m (Vert. +12m) | 0.0% | 90.4% | 0.50 | -0.991 | 21m (-8m) |
| `Bearing2_1` | 373m (Horiz.) | 0.0% | 95.0% | 0.10 | -0.837 | 266m (-107m) |
| `Bearing2_2` | 123m (Horiz.) | 0.0% | 96.2% | 0.20 | -0.888 | 121m (-2m) |
| `Bearing2_3` | 437m (Horiz.) | 0.0% | 94.8% | 0.06 | -0.940 | 408m (-29m) |
| `Bearing2_4` | 29m (Both) | 0.0% | 96.5% | 0.65 | -0.985 | 29m (+0m) |
| `Bearing2_5` | 237m (Vert. +21m) | 0.0% | 95.7% | 0.23 | -0.971 | 283m (+67m) |
| `Bearing3_1` | 2073m (Horiz.) | 3.2% | 98.8% | 0.00 | -0.975 | 2138m (+65m) |
| `Bearing3_2` | 2068m (Horiz.) | 0.0% | 98.8% | 0.03 | -0.934 | 1463m (-605m) |
| `Bearing3_3` | 307m (Vert. +42m) | 0.0% | 99.2% | 0.00 | -0.900 | 189m (-76m) |
| `Bearing3_4` | 1241m (Horiz.) | 0.0% | 99.0% | 0.03 | -0.755 | 1183m (-58m) |
| `Bearing3_5` | 94m (Vert. +14m) | 0.0% | 99.2% | 0.03 | -0.929 | 81m (+1m) |

![Full 15-Bearing Lead Time Summary](images/summary_15bearings_leads.png)

</details>

### IV-C Retrospective Offline Bands vs. Causal Auto-Band (No Carrier-Band Look-Ahead)

Two distinct leakage boundaries separate offline benchmarking from live deployment:
1. **Eliminated Carrier-Band Look-Ahead:** Condition presets (`[8000, 12400]`, `[4000, 8000]`, `[2000, 6000] Hz`) were derived offline from late-versus-healthy Hann-windowed sub-band RMS growth across Conditions 1–3 (`carrier_band_3conditions.json`) and therefore represent an **offline rig-characterization upper bound**. Causal Auto-Band mode (`band_mode="causal_auto"`) uses a fixed Nyquist-safe universal band (`[2000, 12400] Hz`) in Stage 2 and selects the Stage 4 carrier band causally per frame using strictly initial-baseline medians.
2. **Remaining Offline Split Convention:** Both modes split the calibration window as the first 15% of each run (`max(8, int(0.15 * N_total))`), which uses total run length retrospectively; field deployment replaces `0.15 * N_total` with a fixed commissioning duration (e.g., the first 20–30 minutes of verified healthy operation).

| Bearing | Retro $\to$ Causal Band (`#N-1`) | Retro Lead | Causal Auto Lead ($\Delta$) | Retro Match | Causal Auto Match |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `Bearing1_1` | `[8000, 12400]` $\to$ `[8000, 12400]` | 101m | 100m (-1m) | `BPFO` (Yes) | `BPFO` (Yes) |
| `Bearing1_2` | `[8000, 12400]` $\to$ `[8000, 12400]` | 127m | 127m (+0m) | `BPFO` (Yes) | `BPFO` (Yes) |
| `Bearing1_3` | `[8000, 12400]` $\to$ `[8000, 12400]` | 127m | 125m (-2m) | `BPFO` (Yes) | `BPFO` (Yes) |
| `Bearing1_4` | `[8000, 12400]` $\to$ `[4000, 8000]` | 90m | 80m (-10m) | `FTF` (Yes) | `BSF` (No\*) |
| `Bearing1_5` | `[8000, 12400]` $\to$ `[2000, 6000]` | 29m | 34m (+5m) | `BPFO` (Yes) | `BPFO` (Yes) |
| `Bearing2_1` | `[4000, 8000]` $\to$ `[2000, 6000]` | 373m | 372m (-1m) | `FTF` (No\*) | `FTF` (No\*) |
| `Bearing2_2` | `[4000, 8000]` $\to$ `[2000, 6000]` | 123m | 116m (-7m) | `BPFO` (Yes) | `BPFO` (Yes) |
| `Bearing2_3` | `[4000, 8000]` $\to$ `[4000, 8000]` | 437m | 437m (+0m) | `FTF` (Yes) | `FTF` (Yes) |
| `Bearing2_4` | `[4000, 8000]` $\to$ `[2000, 6000]` | 29m | 30m (+1m) | `BPFI` (No\*) | `BPFO` (Yes) |
| `Bearing2_5` | `[4000, 8000]` $\to$ `[4000, 8000]` | 216m | 216m (+0m) | `BPFO` (Yes) | `BPFO` (Yes) |
| `Bearing3_1` | `[2000, 6000]` $\to$ `[2000, 6000]` | 2073m | 2020m (-53m) | `BPFO` (Yes) | `BPFO` (Yes) |
| `Bearing3_2` | `[2000, 6000]` $\to$ `[2000, 6000]` | 2068m | 2060m (-8m) | `BPFI` (Yes) | `BPFI` (Yes) |
| `Bearing3_3` | `[2000, 6000]` $\to$ `[4000, 8000]` | 265m | 265m (+0m) | `FTF` (No\*) | `FTF` (No\*) |
| `Bearing3_4` | `[2000, 6000]` $\to$ `[2000, 6000]` | 1241m | 1241m (+0m) | `BPFI` (Yes) | `BPFI` (Yes) |
| `Bearing3_5` | `[2000, 6000]` $\to$ `[2000, 6000]` | 80m | 88m (+8m) | `BPFO` (Yes) | `BPFO` (Yes) |

*\*Dominant label mismatched; ground-truth fault flagged as secondary active (`0 / 15` complete misses).*

Overall agreement held at **12 / 15** exact dominant-fault matches in both modes (median lead delta **0.00 min**, mean **-4.53 min**, range **[-53, +8] min**). Causal Auto-Band mode reduced `Bearing3_1` baseline trips from `3.16%` to `1.84%` and resolved `Bearing2_4` from an inner-race mismatch (`BPFI`) to an outer-race match (`BPFO`) via `[2000, 6000] Hz`. Conversely, on `Bearing1_4`, near-identical weak Hann-windowed band RMS growth in `[4000, 8000] Hz` (`1.488x`) versus `[8000, 12400] Hz` (`1.472x`) shifted causal band selection into `[4000, 8000] Hz`, swapping dominant attribution from `Cage_Defect_FTF` to `Rolling_Element_BSF` (`FTF` remained active as secondary) while widening the universal anomaly band from `[8000, 12400]` to `[2000, 12400] Hz` diluted cage-modulation SNR by `10 min` (`90m -> 80m`).

<details>
<summary>Full 3-Condition Hann-Windowed Sub-Band RMS Growth Matrix (carrier_band_3conditions.json)</summary>

| Bearing | Cond | `0–2k` | `2–4k` | `4–6k` | `6–8k` | `8–10k` | `10–12.8k` | `8–12.4k` | Top `>2k` 2 kHz Sub-Band |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Bearing1_1` | C1 | 9.93x | 3.46x | 2.64x | 3.10x | 3.39x | **5.68x** | 4.93x | `10–12.8k` |
| `Bearing1_2` | C1 | 11.41x | 2.77x | 3.69x | 6.46x | 6.84x | **9.59x** | 8.75x | `10–12.8k` |
| `Bearing1_3` | C1 | 12.22x | **7.72x** | 3.21x | 4.92x | 4.86x | 6.50x | 6.12x | `2–4k` |
| `Bearing1_4` | C1 | 1.09x | 1.15x | 1.10x | 1.55x | 1.35x | **1.80x** | 1.47x | `10–12.8k` |
| `Bearing1_5` | C1 | 14.03x | **5.16x** | 2.07x | 4.60x | 2.80x | 4.54x | 2.98x | `2–4k` |
| `Bearing2_1` | C2 | 13.29x | **14.92x** | 10.58x | 12.33x | 11.92x | 9.07x | 11.46x | `2–4k` |
| `Bearing2_2` | C2 | 22.60x | **5.69x** | 4.82x | 4.07x | 3.55x | 4.58x | 3.99x | `2–4k` |
| `Bearing2_3` | C2 | 12.21x | 11.77x | 9.63x | **13.03x** | 8.91x | 7.15x | 8.42x | `6–8k` |
| `Bearing2_4` | C2 | 13.29x | **7.87x** | 7.04x | 6.14x | 5.54x | 5.81x | 5.73x | `2–4k` |
| `Bearing2_5` | C2 | 7.11x | 8.98x | **15.60x** | 8.89x | 6.26x | 6.65x | 6.26x | `4–6k` |
| `Bearing3_1` | C3 | 25.19x | **12.45x** | 3.88x | 6.20x | 5.93x | 8.12x | 7.77x | `2–4k` |
| `Bearing3_2` | C3 | 5.38x | 6.00x | **7.21x** | 4.24x | 2.06x | 1.86x | 2.05x | `4–6k` |
| `Bearing3_3` | C3 | 9.29x | 6.03x | 5.09x | **8.27x** | 5.71x | 4.66x | 5.56x | `6–8k` |
| `Bearing3_4` | C3 | 14.99x | **9.35x** | 8.19x | 6.20x | 4.89x | 5.84x | 5.01x | `2–4k` |
| `Bearing3_5` | C3 | 6.81x | 4.68x | **5.66x** | 4.02x | 3.58x | 4.10x | 3.78x | `4–6k` |

</details>

### IV-D Feature Contributions (Onset vs. Severe Wear) & 5D vs. 7D Sensitivity

Across all 15 runs, post-hoc PCA contribution decomposition exposes a distinct physical transition from fault onset to severe wear: mean $Q$-residual share shifts from mixed harmonic/impulsive sensitivity at onset (`1X Amp 21.9%`, `RMS 20.1%`, `HF Band RMS 18.7%`, `2X Amp 17.9%`, `Kurtosis 10.2%`) to **`RMS` dominance (`41.5%`, top $Q$ driver on `11/15` bearings)** near failure, while $T^2$ CDC shifts from `2X Amp` (`23.5%`), `Skewness` (`15.6%`), `Kurtosis` (`15.5%`), and `Crest Factor` (`13.6%`) at onset to **`HF Band RMS` (`31.4%`, +22.3 pp)** and **`RMS` (`31.0%`, +18.9 pp)** at severe wear.

Dropping `1X` and `2X` shaft harmonics (5D vs. 7D ablation) reduced confirmed lead time on **9 / 15 bearings** (`-605m` on `Bearing3_2`, `-107m` on `Bearing2_1`, `-76m` on `Bearing3_3`), tied on **2 / 15**, and improved **4 / 15** (`Bearing2_5 +67m`, `Bearing3_1 +65m`, `Bearing1_3 +1m`, `Bearing3_5 +1m`). Connecting this directly to the Section V-B drift audit—where `Bearing2_1` onset was driven by `2X = 76.2%` in $T^2$ and `1X = 68.0%` in $Q$—shows that removing `1X/2X` suppresses early rotor-dynamic drift on runs such as `Bearing2_1` while sacrificing lead time when bearing faults couple early into synchronous shaft harmonics (such as `Bearing3_2`).

![Onset vs Severe Wear PCA Feature Contributions](images/onset_vs_severe_contributions.png)
*Figure 5: Mean 15-bearing PCA feature contribution breakdown comparing first confirmed alarm (onset) against penultimate snapshot (severe wear) for $Q$-residual (left) and Hotelling's $T^2$ CDC (right).*

---

## V. Diagnostic Case Studies & Extreme-Lead Credibility Audit

### V-A Physical Spectral Proof (`Bearing1_4` Cage & `Bearing1_5` Compound Fault)

On `Bearing1_4` (Cage), broadband RMS dipped below the `0.408 g` healthy mean (`0.376 g` at `#18`, `0.385 g` at `#32`), crossing `μ + 3σ` 56 min later at `#88` (`0.492 g`), while `[8000, 12400] Hz` envelope demodulation resolved `FTF` (`13.49 Hz`) and a clean harmonic comb extending to `5×FTF` (`~67.5 Hz`, Figure 6a). On `Bearing1_5`, Vertical latched at `#11` with `0` dropouts (`1X`: `+0.31σ -> +4.50σ`, `2X`: `+1.40σ -> +3.13σ`, `Kurtosis`: `-3.94σ`), and the `±2% / 3.5 Hz` overlap guard prevented `BPFI+1X` (`207.09 Hz`) from bleeding into `2×BPFO` (`215.81 Hz`), recovering `BPFO = 39.58×` (`BPFI = 9.08×` active).

![Bearing1_4 Cage Defect Case Study](images/case_study_bearing1_4.png)
*Figure 6a: `Bearing1_4` STFT carrier energy (top) and Hilbert envelope spectrum (bottom), verifying resolved `FTF` (`13.49 Hz`) and its harmonic comb through `5×FTF` (`~67.5 Hz`) inside `[8000, 12400] Hz`.*

![Bearing1_5 Compound Race Defect Case Study](images/case_study_bearing1_5.png)
*Figure 6b: `Bearing1_5` STFT and zoomed Hilbert envelope (`95–225 Hz`), verifying disjoint windows preserving `BPFO` (`107.91 Hz`, `39.58×`) alongside co-active `BPFI±1X` without `2×BPFO` spillover.*

### V-B Extreme-Lead Audit (`Bearing3_1`, `Bearing3_4`, `Bearing2_1`) — Drift vs. Spalling

| Bearing | PCA Onset vs. RMS | Onset Top Drivers & Persistence Dropouts | First Bearing-Tone Attribution |
| :--- | :--- | :--- | :--- |
| `Bearing3_1` | `#465` vs. `#2342` (`+1877m`) | $T^2$: `Crest Factor` (43.6%), `1X` (27.8%); $Q$: `2X` (40.5%), `1X` (27.5%); **125 dropouts** (`#469+`) | `BPFO` at **`#2393`** (`1,928m` post-PCA; `51m` post-RMS) |
| `Bearing3_4` | `#274` vs. `#1418` (`+1144m`) | $T^2$: `2X` (54.5%), `1X` (25.8%); $Q$: `Kurtosis` (40.1%), `HF RMS` (24.8%); **18 dropouts** | `BPFI` at **`#1267`** (`993m` post-PCA; `151m` pre-RMS) |
| `Bearing2_1` | `#118` vs. `#453` (`+335m`) | $T^2$: `2X` (76.2%), `RMS` (10.7%); $Q$: `1X` (68.0%), `RMS` (18.7%); **12 dropouts** (`#141–#152`) | `BPFI` flag at **`#453`**; dominant `#479` (`335m` post-PCA) |

Transparently, these thousand-minute statistical leads do **not** reflect early localized spall harmonics in the Hilbert envelope. All three initial confirmed trips reacted to **gradual `1X/2X` rotor-dynamic and kurtosis distribution shifts** away from the initial 15% calibration cluster—further evidenced on `Bearing3_1` by `12 / 380` (`3.16%`) run-in baseline trips (`#4–#6` kurtosis/skewness and `#24–#32` early `RMS`/`HF Band RMS` plateaus) and `125` post-onset persistence dropouts before localized bearing-frequency modulation finally emerged at `#2393` (`Bearing3_1`), `#1267` (`Bearing3_4`), and `#453` (`Bearing2_1`).

---

## VI. Non-ML Bottlenecks, Failure Modes & Focused Next Steps

Five practical engineering bottlenecks governed performance just as strongly as the statistical detector:

1. **Cross-Asset Non-Transferability:** Single-bearing PCA models triggered **88.1%–99.2% out-of-sample FAR** across unseen bearings under identical speed and load (`phase1_summary.json`, `phase3_15bearing_summary.json`), proving that mounting and baseline amplitude offsets require per-asset calibration.
2. **Axis Orientation Asymmetry:** On `Bearing1_1`, Vertical trailed Horizontal by `47 min`; conversely, Vertical led Horizontal by **+12m to +42m** on `Bearing1_5`, `2_5`, `3_3`, and `3_5`. Dual-Axis OR gating captures the earlier axis while raising the nominal unseen family-wise single-frame false-alarm bound toward $1 - (1 - 0.01)^2 = 1.99\%$.
3. **Abrupt Fractures vs. Gradual Wear:** On short, abrupt failures (`Bearing2_4`, 42 min), the $M = 3$ persistence filter delayed alarms by `3 min` past plain RMS; steep step transitions (`Bearing1_2`, `Bearing2_5`) leave little actionable pre-RMS warning.
4. **Late Broadband Masking & Empirical HI Calibration Limits:** All 3 retrospective dominant-fault mismatches (`Bearing2_1`, `2_4`, `3_3`) still flagged the ground-truth tone in secondary active faults (`0 / 15` complete misses), but were outranked by broadband energy or cage-band elevation. Post-baseline step monotonicity fell to **0.00–0.06** on 1,500–2,538 frame runs (mean `0.203`, despite median Spearman $\rho = -0.934$) from EWMA noise and mid-run kurtosis dips, and `Bearing3_5` ended at **43.6% HI at catastrophic EOL**, demonstrating directly that the `-0.35` power-law exponent is uncalibrated against physical severity.
5. **Fixed Calibration Split & Constant-RPM Assumptions:** Using `0.15 * N_total` remains an offline convention, and fixed theoretical fault frequencies lose precision under shaft speed slip (`~6 Hz` inner-race shift observed in `Bearing1_5`). Real-time single-core CPU inference (`causal_auto` training + scoring across 3 sub-bands) averaged **20.26 ms/frame** (`186.73 s` across `9,216` snapshots; `10.14–42.66 ms/frame`), confirming comfortable sub-second edge execution overhead.

### Two-Tier Engineering Roadmap

1. **Immediate Stage 4 Fix (Spectral Kurtosis Weighting):** Augment causal baseline Hann-windowed sub-band RMS growth with Fast Kurtogram / spectral kurtosis weighting [6] whenever sub-band energy contrast is weak, directly addressing `Bearing1_4`'s `1.488×` vs. `1.472×` tie between `[4000, 8000]` and `[8000, 12400] Hz`.
2. **Next Focused Research Direction (Cross-Asset & Multi-Regime Normalization):** Address the `88.1%–99.2%` cross-bearing out-of-sample FAR and shifting speed/load regimes via simulated-plus-experimental baseline normalization and regime-conditioned modeling; calibrated fatigue-law RUL estimation remains out of scope until cross-asset generalization is solved.

---

## Appendix A. Technical Appendix

<details>
<summary>A.1 Dataset, Test Rig & Bearing Geometry (`LDK UER204`)</summary>

- **Test Rig & DAQ (`XJTU-SY`):** Heavy-duty rolling-bearing test bench (`LDK UER204`, 2 orthogonal `PCB 352C33` accelerometers, `DT9837` dynamic signal analyzer), sampled at $f_s = 25{,}600\text{ Hz}$ for $1.28\text{ s}$ ($32{,}768$ samples) every $1.0\text{ min}$.
- **Geometry:** $n = 8$ rollers, $d = 7.92\text{ mm}$, $D = 34.55\text{ mm}$, contact angle $\phi = 0^\circ$ ($\frac{d}{D}\cos\phi \approx 0.22923$).
- **Theoretical Kinematic Fault Frequencies (`Hz`) Across Tested Conditions:**

| Condition | Shaft Speed (`1X`) | `2X` | `FTF` | `BPFO` | `BPFI` | `BSF` | Total CSVs (`5` Bearings) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cond 1 (`35Hz12kN`, 2100 RPM)** | 35.00 | 70.00 | 13.49 | 107.91 | 172.09 | 72.33 | 616 |
| **Cond 2 (`37.5Hz11kN`, 2250 RPM)** | 37.50 | 75.00 | 14.45 | 115.62 | 184.38 | 77.50 | 1,566 |
| **Cond 3 (`40Hz10kN`, 2400 RPM)** | 40.00 | 80.00 | 15.42 | 123.32 | 196.68 | 82.66 | 7,034 |

</details>

<details>
<summary>A.2 Full Mathematical Formulations & Decomposition Proofs</summary>

1. **Coherent-Gain Single-Sided FFT & Parseval HF RMS:** Given zero-mean block $\tilde{x}$ of length $N$ and Hann window $w$:
   $$Y_k = \frac{2}{\sum_{m=0}^{N-1} w_m} \left\lvert \operatorname{rfft}(\tilde{x} \odot w)_k \right\rvert, \quad \mathrm{RMS}_{\mathrm{HF}} = \sqrt{\frac{1}{2} \sum_{f_k \in [f_{\mathrm{lo}},\, f_{\mathrm{hi}}]} Y_k^2}$$
   Because coherent-gain normalization ($\sum w_m$) preserves single-tone peak amplitudes rather than total window energy ($\sum w_m^2$), summing $\frac{1}{2} Y_k^2$ scales broadband RMS by $\sqrt{\text{ENBW}_{\text{Hann}}} = \sqrt{1.5} \approx 1.225\times$ relative to true window-energy-normalized Parseval RMS; PCA $z$-scoring and baseline-relative band growth ratios cancel this constant factor identically, leaving all experimental results unaffected.
2. **Control Limits ($\alpha = 0.01$):** With $c_\alpha = \Phi^{-1}(0.99) \approx 2.3263$, residual eigenvalue sums $\theta_r = \sum_{j=k+1}^p \lambda_j^r$, and $h_0 = \operatorname{clip}\!\left(1 - \frac{2\theta_1\theta_3}{3\theta_2^2}, 0.05, 1.0\right)$:
   $$T^2_{\text{theo}} = \frac{k(n-1)(n+1)}{n(n-k)} F_{0.99; k, n-k}, \quad Q_{\text{theo}} = \theta_1 \left[1 + \frac{c_\alpha \sqrt{2\theta_2 h_0^2}}{\theta_1} + \frac{\theta_2 h_0(h_0 - 1)}{\theta_1^2}\right]^{1/h_0}$$
   Active bounds take $\max(\text{theoretical}, \mu_{\text{train}} + 3\sigma_{\text{train}}, 10^{-3})$.
3. **Exact Non-Negative Per-Feature Contributions:** With standardized vector $\mathbf{z}$ (centered by baseline PCA mean) and loading matrix $\mathbf{P} \in \mathbb{R}^{7 \times k}$:
   $$\mathbf{e} = (\mathbf{I} - \mathbf{P}\mathbf{P}^T)\mathbf{z} \implies c_j^Q = e_j^2, \qquad \mathbf{u} = \mathbf{P}\boldsymbol{\Lambda}^{-1/2}\mathbf{P}^T\mathbf{z} \implies c_j^{T^2} = u_j^2$$
   Exactness verified across all `123` `Bearing1_1` snapshots: $\max\lvert \sum_j \tilde{c}_j^{T^2} - T^2/T^2_{\lim} \rvert = 2.842 \times 10^{-14}$ and $\max\lvert \sum_j \tilde{c}_j^Q - Q/Q_{\lim} \rvert = 4.547 \times 10^{-13}$.
4. **HI Monotonicity:** Step monotonicity $\frac{1}{N-1}\lvert \#(\Delta\text{HI} < -10^{-9}) - \#(\Delta\text{HI} > 10^{-9}) \rvert \in [0, 1]$ and Spearman rank correlation $\rho(\text{snapshot}, \text{HI})$.

</details>

<details>
<summary>A.3 Verified Hyperparameters, Regression Checks & Reproduction Commands</summary>

- **Module-to-Stage Mapping (`edge_pipeline/`):** Stage 1 $\to$ `sensor_health.py`; Stage 2 $\to$ `anomaly_funnel.py`; Stage 3 $\to$ `temporal_persistence_gate.py` (with Dual-Axis OR in `pipeline_runner.py`); Stage 4 $\to$ `kinematic_dsp.py`; Stage 5 $\to$ `health_tracker.py`.
- **Stage 1 Signal Integrity Thresholds (`sensor_health.py`):** Empty / non-finite (`NaN`/`Inf` $\to$ `SENSOR_INVALID_OR_NAN`); flatline (`std < 10⁻⁶ g` $\to$ `SENSOR_DEAD_OR_UNGLUED` if `RMS < 0.01 g`, else `SENSOR_FLATLINE`); dead/unglued (`RMS < 0.01 g` $\to$ `SENSOR_DEAD_OR_UNGLUED`); clipping (`> 5%` of samples with `|x| >= 50.0 g` $\to$ `SENSOR_CLIPPING`); invalid blocks drop without scoring and trigger `persistence.reset()`.
- **Key Parameters (`edge_pipeline/config.json`):** `sample_rate = 25600`, `alpha = 0.01`, `variance_threshold = 0.90`, `persistence_threshold = 3` (over `window_size = 5`), `sensor_min_std = 1e-6`, `sensor_min_rms = 0.01`, `sensor_clip_limit = 50.0`, `ewma_alpha = 0.35`, `decay_rate = 0.35`, `growth_threshold = 3.0`, `slip_tol_pct = 0.02`, `max_tol_hz = 3.5`.
- **Verification Status:**
  - `.\.venv\Scripts\python.exe -m pytest -v` $\to$ **`12 passed in 598.43s`** (`tests/test_pipeline_sanity.py` including `causal_auto` + Nyquist clamping unit checks, and `tests/test_dashboard_workflow.py` including end-to-end multi-bearing XJTU-SY and `AppTest` integration checks).
  - `.\.venv\Scripts\python.exe -B tests/verify_pca_contributions.py` $\to$ Tests 1–4 `PASSED` (`123` snapshots exact sum check, synthetic $+5\sigma$ injections, zero-deviation & full-rank guards, dashboard import regression).
- **Reproduction Commands:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v
  .\.venv\Scripts\python.exe -B benchmarks/run_v2_ablation.py
  .\.venv\Scripts\python.exe -u -B benchmarks/run_15bearing_benchmark.py
  .\.venv\Scripts\python.exe -u -B benchmarks/run_zero_leakage_comparison.py
  .\.venv\Scripts\streamlit.exe run dashboard/app.py
  ```

</details>

### References
1. B. Wang, Y. Lei, N. Li, and N. Li, *"A Hybrid Prognostics Approach for Estimating Remaining Useful Life of Rolling Element Bearings,"* IEEE Transactions on Reliability, vol. 69, no. 1, pp. 401–412, 2020. DOI: `10.1109/TR.2018.2882682`.
2. H. Hotelling, *"Multivariate Quality Control,"* Techniques of Statistical Analysis, McGraw-Hill, 1947.
3. J. E. Jackson and G. S. Mudholkar, *"Control Procedures for Residuals Associated with Principal Component Analysis,"* Technometrics, vol. 21, no. 3, pp. 341–349, 1979.
4. R. B. Randall and J. Antoni, *"Rolling element bearing diagnostics—A tutorial,"* Mechanical Systems and Signal Processing, vol. 25, no. 2, pp. 485–520, 2011.
5. C. F. Alcala and S. J. Qin, *"Reconstruction-based contribution for process monitoring,"* Automatica, vol. 45, no. 7, pp. 1593–1600, 2009.
6. J. Antoni, *"Fast computation of the kurtogram for the detection of transient faults,"* Mechanical Systems and Signal Processing, vol. 21, no. 1, pp. 108–124, 2007.

# XJTU-SY Bearing Dataset Documentation (Condition 1)

## 1. Overview & Provenance

- **Dataset Name:** XJTU-SY Rolling Element Bearing Accelerated Life Test Datasets
- **Providers:** Institute of Design Science and Basic Component at **Xi’an Jiaotong University (XJTU)** and **Changxing Sumyoung Technology Co., Ltd. (SY)**
- **Primary Reference:** B. Wang, Y. Lei, N. Li, and N. Li, *"A Hybrid Prognostics Approach for Estimating Remaining Useful Life of Rolling Element Bearings,"* IEEE Transactions on Reliability, vol. 69, no. 1, pp. 401–412, 2020 (available online 2018), DOI: `10.1109/TR.2018.2882682`.
- **Local Location:** `Dataset/XJTU-SY/35Hz12kN/` (with the official guide at `Dataset/XJTU-SY/Introduction_to_XJTU-SY_Bearing_Dataset.pdf`).
- **Scope Downloaded Locally:** **Operating Condition 1 (`35Hz12kN`)** — 5 run-to-failure bearings (`Bearing1_1` through `Bearing1_5`), totaling **616 CSV files** (~812.21 MB uncompressed).

---

## 2. Testbed & Mechanical Setup

The accelerated degradation testbed consists of:
1. **AC Induction Motor** + **Motor Speed Controller** (sets and maintains constant rotational speed).
2. **Support Shaft** supported by **two heavy-duty roller support bearings**.
3. **Tested Bearing** mounted on the shaft inside a test housing.
4. **Hydraulic Loading System** (applies controlled radial load directly to the tested bearing housing, monitored via a digital force display).

---

## 3. Tested Bearing Model & Geometry

- **Bearing Model:** **LDK UER204** (deep-groove / insert ball bearing)

| Parameter | Symbol | Value |
| :--- | :---: | :--- |
| Outer race diameter | — | `39.80 mm` |
| Inner race diameter | — | `29.30 mm` |
| Bearing mean (pitch) diameter | $D$ | `34.55 mm` |
| Ball (rolling element) diameter | $d$ | `7.92 mm` |
| Number of balls | $n$ | `8` |
| Contact angle | $\phi$ | `0°` |
| Basic static load rating | $C_0$ | `6.65 kN` |
| Basic dynamic load rating | $C$ | `12.82 kN` |

> **Note:** Ratio $d / D = 7.92 / 34.55 \approx 0.229233$, and $\cos(0^\circ) = 1$.

---

## 4. Operating Conditions & Run-to-Failure Protocol

The full XJTU-SY dataset covers 3 operating conditions (5 bearings per condition, 15 bearings total):
1. **Condition 1 (Downloaded here):** `2100 RPM` (`35 Hz` shaft speed) and `12 kN` radial load (`35Hz12kN`)
2. Condition 2 *(not downloaded)*: `2250 RPM` (`37.5 Hz`) and `11 kN` (`37.5Hz11kN`)
3. Condition 3 *(not downloaded)*: `2400 RPM` (`40 Hz`) and `10 kN` (`40Hz10kN`)

### End-of-Life / Failure Stop Criterion
Each accelerated degradation test starts from a healthy bearing and runs continuously under the constant speed and radial load until severe failure occurs—defined as the moment the maximum vibration amplitude (horizontal or vertical) exceeds **$10 \times A_h$**, where $A_h$ is the maximum vibration amplitude observed during the normal healthy operating stage.

### Condition 1 Bearings (`35Hz12kN`)

| Bearing Folder | CSV Files | Total Lifetime | Observed Fault Element(s) |
| :--- | :---: | :--- | :--- |
| `Bearing1_1` | `1.csv` – `123.csv` (123) | `2 h 3 min` | **Outer race** |
| `Bearing1_2` | `1.csv` – `161.csv` (161) | `2 h 41 min` | **Outer race** |
| `Bearing1_3` | `1.csv` – `158.csv` (158) | `2 h 38 min` | **Outer race** |
| `Bearing1_4` | `1.csv` – `122.csv` (122) | `2 h 2 min` | **Cage** |
| `Bearing1_5` | `1.csv` – `52.csv` (52) | `52 min` | **Inner race and outer race** |

*(Note how the 12 kN radial load is ~93.6% of the bearing's 12.82 kN dynamic load rating $C$, intentionally driving rapid accelerated fatigue within ~1–3 hours.)*

---

## 5. Sensors, DAQ Hardware & Sampling Configuration

- **Accelerometers:** Two **PCB 352C33** high-sensitivity ceramic shear ICP/IEPE single-axis accelerometers mounted orthogonally (`90°` apart) on the tested bearing housing:
  - **Horizontal axis** (aligned with the radial loading / horizontal plane)
  - **Vertical axis** (perpendicular to the horizontal sensor)
- **DAQ Module:** **DT9837** (Data Translation USB dynamic signal acquisition module for IEPE sensors).
- **Sampling Rate ($F_s$):** **`25,600 Hz` (`25.6 kHz`)** → Nyquist frequency = `12,800 Hz`.
- **Samples per Snapshot ($N$):** **`32,768` samples** ($2^{15}$).
- **Snapshot Duration:** $32,768 / 25,600 = \mathbf{1.28\text{ s}}$ per file.
- **Sampling Interval (Period):** **`1 minute`** between consecutive recordings (`1.csv` = minute 1, `2.csv` = minute 2, ..., `k.csv` = minute $k$).
- **Spectral Resolution ($\Delta f$):** $F_s / N = 25,600 / 32,768 = \mathbf{0.78125\text{ Hz}}$ per FFT bin.

### CSV File Format
Each file (`1.csv`, `2.csv`, ...) contains **32,769 lines**:
- **Line 1 (Header):** `Horizontal_vibration_signals,Vertical_vibration_signals`
- **Lines 2–32,769:** Floating-point acceleration values in units of **`g`** (for example, ranging up to `±30 g` near end-of-life for `Bearing1_1`).

---

## 6. Theoretical Bearing Fault Frequencies (Condition 1: `2100 RPM` / $f_r = 35\text{ Hz}$)

With shaft rotational frequency $f_r = \frac{2100}{60} = \mathbf{35.0\text{ Hz}}$, $n = 8$, $d = 7.92\text{ mm}$, $D = 34.55\text{ mm}$, and $\phi = 0^\circ$:

| Frequency Component | Formula | Multiplier ($\times f_r$) | Value at `2100 RPM` | Diagnostic Meaning |
| :--- | :--- | :---: | :---: | :--- |
| **1X Shaft Speed** | $f_r = \text{RPM} / 60$ | `1.0000×` | **`35.00 Hz`** | Rotor unbalance / shaft bow |
| **2X Harmonic** | $2 f_r$ | `2.0000×` | **`70.00 Hz`** | Shaft misalignment / looseness |
| **3X Harmonic** | $3 f_r$ | `3.0000×` | **`105.00 Hz`** | Severe misalignment / looseness |
| **FTF** (Fundamental Train / Cage) | $\frac{1}{2} f_r \left(1 - \frac{d}{D}\cos\phi\right)$ | `0.3854×` | **`13.49 Hz`** | Cage wear or fracture (e.g., `Bearing1_4`) |
| **BPFO** (Ball Pass Freq. Outer) | $\frac{n}{2} f_r \left(1 - \frac{d}{D}\cos\phi\right)$ | `3.0831×` | **`107.91 Hz`** | Outer race spall/fracture (`Bearing1_1`, `1_2`, `1_3`, `1_5`) |
| **BPFI** (Ball Pass Freq. Inner) | $\frac{n}{2} f_r \left(1 + \frac{d}{D}\cos\phi\right)$ | `4.9169×` | **`172.09 Hz`** | Inner race defect (`Bearing1_5`), often with $\pm 1X$ (`35 Hz`) sidebands (`137.09 Hz`, `207.09 Hz`) |
| **BSF** (Ball Spin Frequency) | $\frac{D}{2d} f_r \left(1 - \left(\frac{d}{D}\cos\phi\right)^2\right)$ | `2.0666×` | **`72.33 Hz`** | Rolling element defect (`2×BSF` = **`144.66 Hz`** often stronger as ball hits both races per spin) |

---

## 7. Mapping XJTU-SY Condition 1 to `Tier3_PdM_System` (`edge_pipeline/config.json`)

To validate `edge_pipeline/` against XJTU-SY Condition 1 instead of the synthetic defaults currently in `edge_pipeline/config.json`, the machine configuration needs to be updated to match the LDK UER204 bearing and DAQ parameters:

```json
{
  "machine_id": "XJTU_SY_BEARING_1_1",
  "sample_rate": 25600,
  "rpm": 2100,
  "bearing_geom": {
    "n_rollers": 8,
    "roller_diameter": 7.92,
    "pitch_diameter": 34.55,
    "contact_angle": 0
  }
}
```

### Practical Notes for Pipeline Integration
1. **Channel Selection:** Each CSV provides two channels (`Horizontal_vibration_signals`, `Vertical_vibration_signals`). Because the radial hydraulic load acts primarily in the horizontal axis, horizontal vibration generally shows stronger early fault signatures, while vertical vibration serves as a complementary axis.
2. **Baseline Calibration:** Early snapshots (e.g., the initial minutes such as files `1.csv`–`20.csv` after verifying low RMS/kurtosis stationary behavior) represent the healthy baseline for `ScadaAnomalyFunnel` and `PrognosticHealthTracker`.
3. **Sensor Clipping Threshold:** `SensorHealthGate` currently defaults to `max_clip_limit=4.95`, which assumes `±5 V` raw voltage. Because XJTU-SY amplitudes are already scaled in acceleration **`g`** (reaching `20–30+ g` during late-stage failure), leaving `max_clip_limit=4.95` will falsely flag severe bearing faults as `SENSOR_CLIPPING` unless adjusted to the accelerometer full-scale range (or disabled/re-tuned for `g` units).
4. **Resonance Band:** With $F_s = 25,600\text{ Hz}$ (Nyquist `12,800 Hz`), the structural resonance band for envelope demodulation should be verified empirically from high-frequency spectral energy growth between early-healthy and early-fault snapshots (commonly in the `4000–10000 Hz` range rather than the current `2000–4000 Hz` placeholder).

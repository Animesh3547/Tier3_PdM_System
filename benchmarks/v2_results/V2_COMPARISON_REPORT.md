# Phase 2 Fair Ablation Report — XJTU-SY Condition 1 (`35Hz12kN`)

**Scope & Threshold Note:** All model-comparison stages below operate on the **exact same upgraded 7D feature matrix** and **initial 15% in-sample calibration window** (`2100 RPM`, `12 kN`, `[8000, 12400] Hz` carrier band). Both `IsolationForest(contamination=0.05)` and matched-alpha `IsolationForest(contamination=0.01)` are reported alongside PCA (`α = 0.01`). All calibration FAR metrics are **in-sample** (see Phase 1 cross-bearing checks for out-of-sample FAR).

## 1. Apples-to-Apples Model & Gating Comparison (Identical 7D Features)

| Bearing | Ground Truth | Baseline A RMS 1st (Lead) | IF (c=0.05) In-Sample FAR Raw / +L3 | IF (c=0.05) 5-Seed L3 Jitter | IF (c=0.01) In-Sample FAR Raw / +L3 | IF (c=0.01) 5-Seed L3 Jitter | V2 PCA (no L3) In-Sample FAR / 1st | **V3 PCA+L3 In-Sample FAR / 1st (Lead)** | **V3 Gain vs. RMS** |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- | :---: | :---: | :---: |
| `Bearing1_1` | Outer race | 30 (93m) | 5.6% / 0.0% | `[23, 28, 24, 24, 28]` | 5.6% / 0.0% | `[None, None, None, None, None]` | 0.0% / 20 | **0.0% / 22 (101m)** | **+8m** |
| `Bearing1_2` | Outer race | 36 (125m) | 8.3% / 0.0% | `[41, 39, 46, 41, 40]` | 4.2% / 0.0% | `[46, 46, 46, 46, 46]` | 0.0% / 32 | **0.0% / 34 (127m)** | **+2m** |
| `Bearing1_3` | Outer race | 59 (99m) | 8.7% / 0.0% | `[60, 42, 60, 60, 42]` | 4.3% / 0.0% | `[61, 60, 61, 61, 53]` | 0.0% / 27 | **0.0% / 31 (127m)** | **+28m** |
| `Bearing1_4` | Cage | 88 (34m) | 5.6% / 0.0% | `[83, 82, 82, 82, 76]` | 5.6% / 0.0% | `[None, None, None, None, None]` | 0.0% / 29 | **0.0% / 32 (90m)** | **+56m** |
| `Bearing1_5` | Inner race and outer race | 30 (22m) | 12.5% / 0.0% | `[37, 38, 37, 25, 37]` | 12.5% / 0.0% | `[37, 38, 37, 38, 37]` | 0.0% / 20 | **0.0% / 23 (29m)** | **+7m** |

## 2. Pipeline Bug-Fix Comparison (Legacy Unnormalized V1 HI vs. V3 Statistical HI)

| Bearing | Ground Truth | Legacy V1 `0.0%`-Clipped Frames | **V3 `0.0%`-Clipped Frames** | V3 Final HI (%) | V3 Dominant Late Fault |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `Bearing1_1` | Outer race | 45 / 123 | **0 / 123** | 5.9% | `Outer_Race_BPFO` |
| `Bearing1_2` | Outer race | 101 / 161 | **0 / 161** | 3.8% | `Outer_Race_BPFO` |
| `Bearing1_3` | Outer race | 31 / 158 | **0 / 158** | 2.9% | `Outer_Race_BPFO` |
| `Bearing1_4` | Cage | 1 / 122 | **0 / 122** | 0.6% | `Cage_Defect_FTF` |
| `Bearing1_5` | Inner race and outer race | 11 / 52 | **0 / 52** | 3.0% | `Outer_Race_BPFO` |

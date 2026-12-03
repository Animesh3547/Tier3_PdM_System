# V1 vs. V2 (Roadmap 2.0) — 4-Stage Evolution Ablation Report

**Dataset:** XJTU-SY Condition 1 (`35Hz12kN` — `2100 RPM`, `12 kN`, `25,600 Hz`, first `15%` baseline)
**Resonance Band:** `[8000, 12400] Hz` (justified via STFT band growth across all 5 bearings)

## 1. Apples-to-Apples 4-Stage Evolution Table (Identical Upgraded 7D Features)

| Bearing | Ground Truth | Baseline A: RMS 1st (Lead) | V1: IF Healthy FAR (Raw) | V1: IF 5-Seed 1st Conf Jitter | V2: PCA (no L3) FAR / 1st | V3: PCA+L3 FAR / 1st (Lead) | V3 Gain vs RMS |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| `Bearing1_1` | Outer race | 30 (93m) | 5.6% | `[23, 28, 24, 24, 28]` | 0.0% / 20 | 0.0% / 22 (101m) | **+8m** |
| `Bearing1_2` | Outer race | 36 (125m) | 8.3% | `[41, 39, 46, 41, 40]` | 0.0% / 32 | 0.0% / 34 (127m) | **+2m** |
| `Bearing1_3` | Outer race | 59 (99m) | 8.7% | `[60, 42, 60, 60, 42]` | 0.0% / 27 | 0.0% / 31 (127m) | **+28m** |
| `Bearing1_4` | Cage | 88 (34m) | 5.6% | `[83, 82, 82, 82, 76]` | 0.0% / 29 | 0.0% / 32 (90m) | **+56m** |
| `Bearing1_5` | Inner race and outer race | 30 (22m) | 12.5% | `[37, 38, 37, 25, 37]` | 0.0% / 20 | 0.0% / 23 (29m) | **+7m** |

## 2. Original V1 vs. Upgraded V2/V3 Health Index & Kinematic Attribution

| Bearing | Ground Truth | V1 0%-Saturation Frames | V3 0%-Saturation Frames | V3 Final HI (%) | V3 Dominant Attributed Fault |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `Bearing1_1` | Outer race | 45 / 123 | **0 / 123** | 5.9% | `Outer_Race_BPFO` |
| `Bearing1_2` | Outer race | 101 / 161 | **0 / 161** | 3.8% | `Outer_Race_BPFO` |
| `Bearing1_3` | Outer race | 31 / 158 | **0 / 158** | 2.9% | `Outer_Race_BPFO` |
| `Bearing1_4` | Cage | 1 / 122 | **0 / 122** | 0.6% | `Cage_Defect_FTF` |
| `Bearing1_5` | Inner race and outer race | 11 / 52 | **0 / 52** | 3.0% | `Outer_Race_BPFO` |

## 3. Comparison Plots

- `benchmarks/v2_results/v1_vs_v2_health_comparison.png`
- `benchmarks/v2_results/ablation_4stage_timelines.png`
- `benchmarks/v2_results/ablation_summary_bars.png`

# Zero-Leakage Deployable Mode vs. Retrospective Per-Condition Upper Bound (15 Bearings)

**Retrospective Mode:** Fixed per-condition carrier bands (`Cond 1: [8000, 12400] Hz`, `Cond 2: [4000, 8000] Hz`, `Cond 3: [2000, 6000] Hz`) from `benchmarks/phase3_results/phase3_15bearing_summary.json`.
**Zero-Leakage Mode (`band_mode="causal_auto"`):** Universal Layer 2 HF band `[2000, 12400] Hz` + Causal Layer 4 Option A selector across `[2000, 6000]`, `[4000, 8000]`, `[8000, 12400] Hz` using band-matched healthy medians from the initial `15%` baseline window only (`Horizontal_vibration_signals`).

| Bearing (Cond) | Ground Truth | Retro Band vs. Causal Band (`#N-1`) | Retro V3-H Lead | Zero-Leak V3-H Lead | Lead Delta | In-Sample L3 FAR (Retro vs. ZL) | Retro Late Fault (`#N-1`) & Match | Zero-Leak Late Fault (`#N-1`) & Match |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `Bearing1_1` (Cond 1) | Outer race | `[8000, 12400]` vs. `[8000, 12400]` | 101m | 100m | **-1m** | 0.0% vs. 0.0% | `Outer_Race_BPFO` (Yes) | `Outer_Race_BPFO` (Yes) |
| `Bearing1_2` (Cond 1) | Outer race | `[8000, 12400]` vs. `[8000, 12400]` | 127m | 127m | **+0m** | 0.0% vs. 0.0% | `Outer_Race_BPFO` (Yes) | `Outer_Race_BPFO` (Yes) |
| `Bearing1_3` (Cond 1) | Outer race | `[8000, 12400]` vs. `[8000, 12400]` | 127m | 125m | **-2m** | 0.0% vs. 0.0% | `Outer_Race_BPFO` (Yes) | `Outer_Race_BPFO` (Yes) |
| `Bearing1_4` (Cond 1) | Cage | `[8000, 12400]` vs. `[4000, 8000]` | 90m | 80m | **-10m** | 0.0% vs. 0.0% | `Cage_Defect_FTF` (Yes) | `Rolling_Element_BSF` (No) |
| `Bearing1_5` (Cond 1) | Inner + outer | `[8000, 12400]` vs. `[2000, 6000]` | 29m | 34m | **+5m** | 0.0% vs. 0.0% | `Outer_Race_BPFO` (Yes) | `Outer_Race_BPFO` (Yes) |
| `Bearing2_1` (Cond 2) | Inner race | `[4000, 8000]` vs. `[2000, 6000]` | 373m | 372m | **-1m** | 0.0% vs. 0.0% | `Cage_Defect_FTF` (No) | `Cage_Defect_FTF` (No) |
| `Bearing2_2` (Cond 2) | Outer race | `[4000, 8000]` vs. `[2000, 6000]` | 123m | 116m | **-7m** | 0.0% vs. 0.0% | `Outer_Race_BPFO` (Yes) | `Outer_Race_BPFO` (Yes) |
| `Bearing2_3` (Cond 2) | Cage | `[4000, 8000]` vs. `[4000, 8000]` | 437m | 437m | **+0m** | 0.0% vs. 0.0% | `Cage_Defect_FTF` (Yes) | `Cage_Defect_FTF` (Yes) |
| `Bearing2_4` (Cond 2) | Outer race | `[4000, 8000]` vs. `[2000, 6000]` | 29m | 30m | **+1m** | 0.0% vs. 0.0% | `Inner_Race_BPFI` (No) | `Outer_Race_BPFO` (Yes) |
| `Bearing2_5` (Cond 2) | Outer race | `[4000, 8000]` vs. `[4000, 8000]` | 216m | 216m | **+0m** | 0.0% vs. 0.0% | `Outer_Race_BPFO` (Yes) | `Outer_Race_BPFO` (Yes) |
| `Bearing3_1` (Cond 3) | Outer race | `[2000, 6000]` vs. `[2000, 6000]` | 2073m | 2020m | **-53m** | 3.2% vs. 1.8% | `Outer_Race_BPFO` (Yes) | `Outer_Race_BPFO` (Yes) |
| `Bearing3_2` (Cond 3) | Inner, ball, cage, outer | `[2000, 6000]` vs. `[2000, 6000]` | 2068m | 2060m | **-8m** | 0.0% vs. 0.0% | `Inner_Race_BPFI` (Yes) | `Inner_Race_BPFI` (Yes) |
| `Bearing3_3` (Cond 3) | Inner race | `[2000, 6000]` vs. `[4000, 8000]` | 265m | 265m | **+0m** | 0.0% vs. 0.0% | `Cage_Defect_FTF` (No) | `Cage_Defect_FTF` (No) |
| `Bearing3_4` (Cond 3) | Inner race | `[2000, 6000]` vs. `[2000, 6000]` | 1241m | 1241m | **+0m** | 0.0% vs. 0.0% | `Inner_Race_BPFI` (Yes) | `Inner_Race_BPFI` (Yes) |
| `Bearing3_5` (Cond 3) | Outer race | `[2000, 6000]` vs. `[2000, 6000]` | 80m | 88m | **+8m** | 0.0% vs. 0.0% | `Outer_Race_BPFO` (Yes) | `Outer_Race_BPFO` (Yes) |

## Aggregate Summary

- **Layer 4 Dominant-Fault Agreement (`#N-1`):** Retrospective: **12/15** vs. Zero-Leakage (`causal_auto`): **12/15**.
  - *Retrospective partial mismatches (3):* `Bearing2_1` (truth `Inner race` -> dominant `Cage_Defect_FTF`, secondary `['Outer_Race_BPFO', 'Inner_Race_BPFI', 'Rolling_Element_BSF']`), `Bearing2_4` (truth `Outer race` -> dominant `Inner_Race_BPFI`, secondary `['Outer_Race_BPFO', 'Cage_Defect_FTF', 'Rolling_Element_BSF']`), `Bearing3_3` (truth `Inner race` -> dominant `Cage_Defect_FTF`, secondary `['Outer_Race_BPFO', 'Inner_Race_BPFI', 'Rolling_Element_BSF', 'Misalignment_2X_RPM']`).
  - *Zero-Leakage mismatches (3):* `Bearing1_4` (truth `Cage` -> dominant `Rolling_Element_BSF`, secondary `['Inner_Race_BPFI', 'Cage_Defect_FTF']`, band `[4000, 8000]`), `Bearing2_1` (truth `Inner race` -> dominant `Cage_Defect_FTF`, secondary `['Outer_Race_BPFO', 'Inner_Race_BPFI', 'Rolling_Element_BSF']`, band `[2000, 6000]`), `Bearing3_3` (truth `Inner race` -> dominant `Cage_Defect_FTF`, secondary `['Outer_Race_BPFO', 'Inner_Race_BPFI', 'Rolling_Element_BSF', 'Misalignment_2X_RPM']`, band `[4000, 8000]`).
- **Lead-Time Delta (`Zero-Leakage − Retrospective`):** Mean = **-4.53 min**, Median = **+0.00 min**, Range = **[-53, +8] min**.
- **HI Floor Clipping (`0.0%` frames):** **0 / 9216** across all 15 runs.
- **Measured CPU Compute (`causal_auto`, train + inference excluding CSV disk read):** **186.73s** total across `9216` snapshots (**20.26 ms/frame**).

# Phase 3 Complete 15-Bearing Benchmark Report (`35Hz12kN`, `37.5Hz11kN`, `40Hz10kN`)

**Runtime:** `1326.5s` across all 15 XJTU-SY runs (`9,216` CSV snapshots).
**Per-Condition Configs:** Cond 1 (`2100 RPM`, `[8000, 12400] Hz`), Cond 2 (`2250 RPM`, `[4000, 8000] Hz`), Cond 3 (`2400 RPM`, `[2000, 6000] Hz`).

## 1. Unified 15-Bearing Summary Table

| Bearing | Cond | Ground Truth | RMS Lead | V3-H Lead (Gain) | Dual-Axis Lead | In-Sample / OOS FAR | HI Mon (Post) | 5D Lead (Δ vs 7D) | Late Dominant Fault | Limitation / Behavior Note |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `Bearing1_1` | Cond 1 | Outer race | 93m | 101m (**+8m**) | 101m | 0.0% / 89.0% | 0.34 | 99m (-2m) | `Outer_Race_BPFO` | Gradual wear progression; full tracking without 0% saturation |
| `Bearing1_2` | Cond 1 | Outer race | 125m | 127m (**+2m**) | 127m | 0.0% / 88.1% | 0.30 | 127m (+0m) | `Outer_Race_BPFO` | Rapid/abrupt degradation where RMS rises almost simultaneously |
| `Bearing1_3` | Cond 1 | Outer race | 99m | 127m (**+28m**) | 127m | 0.0% / 88.2% | 0.53 | 128m (+1m) | `Outer_Race_BPFO` | Gradual early modulation caught +28m ahead of RMS |
| `Bearing1_4` | Cond 1 | Cage | 34m | 90m (**+56m**) | 90m | 0.0% / 89.0% | 0.04 | 82m (-8m) | `Cage_Defect_FTF` | Gradual early modulation caught +56m ahead of RMS |
| `Bearing1_5` | Cond 1 | Inner + outer | 22m | 29m (**+7m**) | 41m | 0.0% / 90.4% | 0.50 | 21m (-8m) | `Outer_Race_BPFO` | Vertical axis detected +12m earlier (#11) |
| `Bearing2_1` | Cond 2 | Inner race | 38m | 373m (**+335m**) | 373m | 0.0% / 95.0% | 0.10 | 266m (-107m) | `Cage_Defect_FTF` | Gradual early modulation caught +335m ahead of RMS |
| `Bearing2_2` | Cond 2 | Outer race | 114m | 123m (**+9m**) | 123m | 0.0% / 96.2% | 0.20 | 121m (-2m) | `Outer_Race_BPFO` | Gradual wear progression; full tracking without 0% saturation |
| `Bearing2_3` | Cond 2 | Cage | 405m | 437m (**+32m**) | 437m | 0.0% / 94.8% | 0.06 | 408m (-29m) | `Cage_Defect_FTF` | Gradual early modulation caught +32m ahead of RMS |
| `Bearing2_4` | Cond 2 | Outer race | 32m | 29m (**-3m**) | 29m | 0.0% / 96.5% | 0.65 | 29m (+0m) | `Inner_Race_BPFI` | Rapid/abrupt degradation where RMS rises almost simultaneously |
| `Bearing2_5` | Cond 2 | Outer race | 217m | 216m (**-1m**) | 237m | 0.0% / 95.7% | 0.23 | 283m (+67m) | `Outer_Race_BPFO` | Rapid/abrupt degradation where RMS rises almost simultaneously; Vertical axis detected +21m earlier (#102) |
| `Bearing3_1` | Cond 3 | Outer race | 196m | 2073m (**+1877m**) | 2073m | 3.2% / 98.8% | 0.00 | 2138m (+65m) | `Outer_Race_BPFO` | Gradual early modulation caught +1877m ahead of RMS |
| `Bearing3_2` | Cond 3 | Inner, ball, cage, outer | 1882m | 2068m (**+186m**) | 2068m | 0.0% / 98.8% | 0.03 | 1463m (-605m) | `Inner_Race_BPFI` | Gradual early modulation caught +186m ahead of RMS |
| `Bearing3_3` | Cond 3 | Inner race | 29m | 265m (**+236m**) | 307m | 0.0% / 99.2% | 0.00 | 189m (-76m) | `Cage_Defect_FTF` | Gradual early modulation caught +236m ahead of RMS; Vertical axis detected +42m earlier (#64) |
| `Bearing3_4` | Cond 3 | Inner race | 97m | 1241m (**+1144m**) | 1241m | 0.0% / 99.0% | 0.03 | 1183m (-58m) | `Inner_Race_BPFI` | Gradual early modulation caught +1144m ahead of RMS |
| `Bearing3_5` | Cond 3 | Outer race | 42m | 80m (**+38m**) | 94m | 0.0% / 99.2% | 0.03 | 81m (+1m) | `Outer_Race_BPFO` | Gradual early modulation caught +38m ahead of RMS; Vertical axis detected +14m earlier (#20) |

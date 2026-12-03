# V1 Benchmark Report — XJTU-SY Condition 1 (`35Hz12kN`)

**Pipeline:** Unmodified V1 (`SensorHealthGate` clip=50.0 -> `ScadaAnomalyFunnel` IsolationForest(contamination=0.05) -> `AlarmPersistenceGate`(5, 3) -> `PrognosticHealthTracker`(raw L2 norm) -> `KinematicPhysicsEngine`)
**Healthy Baseline Window:** First `15%` of each bearing run (`min 8` snapshots).

## 1. Summary Comparison Table (Baseline A RMS vs. V1 IsolationForest)

| Bearing | Ground Truth | Files (Base) | RMS 1st Alarm (Lead min) | V1 IF Healthy FAR Raw / Pers | V1 1st Conf Alarm (Lead min) | Health=0% Start (Count) | 5-Seed 1st Conf Jitter |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Bearing1_1` | Outer race | 123 (18) | 30 (93m) | 5.6% / 0.0% | 27 (96m) | Snap 79 (45) | `[25, 48, 25, 27, 30]` |
| `Bearing1_2` | Outer race | 161 (24) | 36 (125m) | 8.3% / 0.0% | 40 (121m) | Snap 61 (101) | `[39, 46, 40, 40, 39]` |
| `Bearing1_3` | Outer race | 158 (23) | 59 (99m) | 8.7% / 0.0% | 35 (123m) | Snap 128 (31) | `[61, 29, 35, 35, 26]` |
| `Bearing1_4` | Cage | 122 (18) | 84 (38m) | 5.6% / 0.0% | 52 (70m) | Snap 122 (1) | `[53, 47, 53, 52, 47]` |
| `Bearing1_5` | Inner race and outer race | 52 (8) | 30 (22m) | 12.5% / 0.0% | 23 (29m) | Snap 42 (11) | `[27, 24, 37, 23, 24]` |

## 2. Generated Plots

- `benchmarks/v1_results/v1_health_curves.png`
- `benchmarks/v1_results/v1_isolation_forest_ablation.png`
- `benchmarks/v1_results/v1_kinematic_flags.png`

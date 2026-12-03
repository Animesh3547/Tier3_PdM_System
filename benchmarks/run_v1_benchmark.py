"""Reproducible V1 benchmark across XJTU-SY Condition 1 (IsolationForest + Euclidean HI + Persistence)."""

import json
from pathlib import Path
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import IsolationForest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EDGE_DIR = PROJECT_ROOT / "edge_pipeline"
DATASET_DIR = PROJECT_ROOT / "Dataset" / "XJTU-SY" / "35Hz12kN"
OUT_DIR = PROJECT_ROOT / "benchmarks" / "v1_results"

if str(EDGE_DIR) not in sys.path:
    sys.path.insert(0, str(EDGE_DIR))

from data_ingestion import load_files_from_directory, load_signals_from_files  # noqa: E402
from kinematic_dsp import KinematicPhysicsEngine  # noqa: E402
import pipeline_runner  # noqa: E402
from temporal_persistence_gate import AlarmPersistenceGate  # noqa: E402

GROUND_TRUTH = {
    "Bearing1_1": "Outer race",
    "Bearing1_2": "Outer race",
    "Bearing1_3": "Outer race",
    "Bearing1_4": "Cage",
    "Bearing1_5": "Inner race and outer race",
}

SEEDS = [0, 7, 21, 42, 99]
FAULT_KEYS = [
    "Outer_Race_BPFO",
    "Inner_Race_BPFI",
    "Cage_Defect_FTF",
    "Rolling_Element_BSF",
    "Unbalance_1X_RPM",
    "Misalignment_2X_RPM",
]


def evaluate_bearing(bearing_name: str, config: dict) -> dict:
    """Run V1 pipeline (seed=42) plus 5-seed IsolationForest determinism & RMS baseline check."""
    b_dir = DATASET_DIR / bearing_name
    file_entries = load_files_from_directory(b_dir)
    named_signals = load_signals_from_files(file_entries, channel="Horizontal_vibration_signals")
    n_total = len(named_signals)
    n_base = max(8, int(0.15 * n_total))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        pipeline_runner.MODELS_DIR = tmp_p
        pipeline_runner.MODEL_PATH = tmp_p / "iforest_baseline.pkl"
        pipeline_runner.BASELINE_META_PATH = tmp_p / "baseline_meta.json"

        pipeline_runner.train_baseline(named_signals[:n_base], config)
        res = pipeline_runner.run_inference(named_signals, config)

    recs = res["records"]
    snapshots = [r["snapshot"] for r in recs]
    rms_vals = [r["features"]["RMS"] for r in recs]
    kurt_vals = [r["features"]["Kurtosis"] for r in recs]
    hf_vals = [r["features"]["HF Energy"] for r in recs]
    health_vals = [r["health_score"] for r in recs]
    raw_anom = [1 if r["is_anomalous"] else 0 for r in recs]
    pers_conf = [1 if r["is_confirmed"] else 0 for r in recs]

    # Baseline A: Naive Broadband RMS threshold (mean + 3*std on baseline window)
    base_rms = np.array(rms_vals[:n_base])
    rms_thresh = float(np.mean(base_rms) + 3.0 * np.std(base_rms))
    rms_flags = [1 if v > rms_thresh else 0 for v in rms_vals]
    first_rms_alarm = next((s for s, f in zip(snapshots, rms_flags) if s > n_base and f == 1), None)

    # Also compute kinematic flags across ALL snapshots (not only confirmed) to audit Layer 4 directly
    eng = KinematicPhysicsEngine(
        sample_rate=int(config["sample_rate"]),
        rpm=float(config["rpm"]),
        bearing_geometry=config["bearing_geom"],
        resonance_band=config["resonance_band"],
    )
    all_fault_flags = [eng.analyze_faults(sig) for _, sig in named_signals]

    # 5-seed IsolationForest determinism test on identical extracted feature matrix
    feat_matrix = np.array([[r["features"][k] for k in pipeline_runner.FEATURE_NAMES] for r in recs])
    x_train = feat_matrix[:n_base]
    thresh = int(config["persistence_threshold"])
    seed_stats = []

    for seed in SEEDS:
        clf = IsolationForest(contamination=0.05, random_state=seed)
        clf.fit(x_train)
        preds = (clf.predict(feat_matrix) == -1).astype(int)
        gate = AlarmPersistenceGate(window_size=max(5, thresh), trigger_threshold=thresh)
        confs = [1 if gate.update_state(bool(p)) else 0 for p in preds]

        healthy_far_raw = float(np.mean(preds[:n_base]) * 100.0)
        healthy_far_pers = float(np.mean(confs[:n_base]) * 100.0)
        first_raw_post = next((s for s, p in zip(snapshots, preds) if s > n_base and p == 1), None)
        first_pers_post = next((s for s, c in zip(snapshots, confs) if s > n_base and c == 1), None)
        seed_stats.append(
            {
                "seed": seed,
                "healthy_far_raw_pct": round(healthy_far_raw, 2),
                "healthy_far_pers_pct": round(healthy_far_pers, 2),
                "total_raw_anoms": int(np.sum(preds)),
                "total_pers_alarms": int(np.sum(confs)),
                "first_raw_after_base": first_raw_post,
                "first_pers_after_base": first_pers_post,
            }
        )

    # Seed=42 primary V1 summary
    first_v1_raw = next((s for s, p in zip(snapshots, raw_anom) if s > n_base and p == 1), None)
    first_v1_conf = next((s for s, c in zip(snapshots, pers_conf) if s > n_base and c == 1), None)
    saturated_zero_snaps = [s for s, h in zip(snapshots, health_vals) if h == 0.0]

    return {
        "bearing": bearing_name,
        "ground_truth": GROUND_TRUTH[bearing_name],
        "n_total": n_total,
        "n_baseline": n_base,
        "rms_threshold": round(rms_thresh, 4),
        "first_rms_alarm": first_rms_alarm,
        "rms_lead_time_min": (n_total - first_rms_alarm) if first_rms_alarm else 0,
        "v1_healthy_far_raw_pct": round(float(np.mean(raw_anom[:n_base]) * 100.0), 2),
        "v1_healthy_far_conf_pct": round(float(np.mean(pers_conf[:n_base]) * 100.0), 2),
        "v1_total_raw_anoms": int(sum(raw_anom)),
        "v1_total_conf_alarms": int(sum(pers_conf)),
        "v1_first_raw_after_base": first_v1_raw,
        "v1_first_conf_after_base": first_v1_conf,
        "v1_lead_time_min": (n_total - first_v1_conf) if first_v1_conf else 0,
        "health_zero_start": saturated_zero_snaps[0] if saturated_zero_snaps else None,
        "health_zero_count": len(saturated_zero_snaps),
        "final_health_pct": health_vals[-1],
        "final_rms": round(rms_vals[-1], 3),
        "seed_stats": seed_stats,
        "series": {
            "snapshots": snapshots,
            "rms": rms_vals,
            "kurtosis": kurt_vals,
            "hf_energy": hf_vals,
            "health_score": health_vals,
            "raw_anom": raw_anom,
            "pers_conf": pers_conf,
            "rms_flags": rms_flags,
            "fault_flags_matrix": [[1 if fl[k] else 0 for k in FAULT_KEYS] for fl in all_fault_flags],
        },
    }


def generate_plots(results: list[dict]) -> None:
    """Create V1 benchmark plots for Health Curves, IsolationForest vs Persistence, and Layer 4 flags."""
    # 1. Health Score curves across all 5 bearings
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    axes_flat = axes.ravel()
    for idx, b in enumerate(results):
        ax = axes_flat[idx]
        s = b["series"]
        ax.plot(s["snapshots"], s["health_score"], color="#2563eb", linewidth=2, label="V1 Euclidean Health (%)")
        ax.axvspan(1, b["n_baseline"], color="#10b981", alpha=0.14, label="Baseline (15%)")
        if b["health_zero_start"] is not None:
            ax.axvline(b["health_zero_start"], color="#dc2626", linestyle="--", linewidth=1.2,
                       label=f"0% Saturation (min {b['health_zero_start']})")
        ax2 = ax.twinx()
        ax2.plot(s["snapshots"], s["rms"], color="#f97316", alpha=0.55, linewidth=1.3, label="RMS (g)")
        ax2.set_ylabel("RMS (g)", color="#c2410c", fontsize=9)
        ax.set_title(f"{b['bearing']} ({b['ground_truth']})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Time / Snapshot (min)")
        ax.set_ylabel("Health Score (%)")
        ax.set_ylim(-5, 108)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower left", fontsize=8)
    axes_flat[-1].axis("off")
    fig.suptitle("V1 Prognostic Health Tracker (Unnormalized L2 Norm) vs. Real RMS Growth", fontsize=14, fontweight="bold")
    fig.savefig(OUT_DIR / "v1_health_curves.png", dpi=160)
    plt.close(fig)

    # 2. IsolationForest raw vs Persistence Gate + 5-seed first-alarm jitter
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    axes_flat = axes.ravel()
    for idx, b in enumerate(results):
        ax = axes_flat[idx]
        s = b["series"]
        snaps = np.array(s["snapshots"])
        ax.fill_between(snaps, 0, s["raw_anom"], step="mid", alpha=0.35, color="#f59e0b", label="IF Raw Anomaly (seed=42)")
        ax.step(snaps, np.array(s["pers_conf"]) * 0.85, where="mid", color="#dc2626", linewidth=1.8, label="Layer 3 Confirmed")
        ax.step(snaps, np.array(s["rms_flags"]) * 0.65, where="mid", color="#0284c7", linestyle="--", linewidth=1.5, label="RMS > mean+3std")
        ax.axvspan(1, b["n_baseline"], color="#10b981", alpha=0.14, label="Baseline Window")
        seed_firsts = [st["first_pers_after_base"] for st in b["seed_stats"] if st["first_pers_after_base"] is not None]
        seed_txt = f"5-seed 1st conf: {seed_firsts}" if seed_firsts else "5-seed 1st conf: None"
        ax.set_title(f"{b['bearing']} — {seed_txt}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Time / Snapshot (min)")
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Normal", "Alarm"])
        ax.set_ylim(-0.1, 1.2)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=7.5)
    axes_flat[-1].axis("off")
    fig.suptitle("V1 IsolationForest (contamination=0.05) vs. Persistence Gate & RMS Baseline", fontsize=14, fontweight="bold")
    fig.savefig(OUT_DIR / "v1_isolation_forest_ablation.png", dpi=160)
    plt.close(fig)

    # 3. Layer 4 Kinematic Flags heatmap on Bearing1_1..1_5 (shows multi-fault false positives)
    fig, axes = plt.subplots(5, 1, figsize=(14, 11), constrained_layout=True)
    short_labels = ["BPFO", "BPFI", "FTF", "BSF", "1X", "2X"]
    for idx, b in enumerate(results):
        ax = axes[idx]
        mat = np.array(b["series"]["fault_flags_matrix"]).T  # (6, N)
        ax.imshow(mat, aspect="auto", cmap="Reds", interpolation="nearest", vmin=0, vmax=1)
        ax.axvline(b["n_baseline"] - 0.5, color="#10b981", linewidth=2, linestyle="--")
        ax.set_yticks(range(len(short_labels)))
        ax.set_yticklabels(short_labels, fontsize=9)
        ax.set_title(f"{b['bearing']} | Ground Truth: {b['ground_truth']} (Green dashed = end of 15% baseline)", fontsize=10, fontweight="bold")
        if idx == len(results) - 1:
            ax.set_xlabel("Snapshot Index (min)")
    fig.suptitle("V1 Layer 4 KinematicPhysicsEngine Binary Flags (Un-centered Envelope + Absolute Threshold)", fontsize=13, fontweight="bold")
    fig.savefig(OUT_DIR / "v1_kinematic_flags.png", dpi=160)
    plt.close(fig)


def write_report(results: list[dict]) -> None:
    """Write structured V1 report markdown and JSON summary."""
    lines = [
        "# V1 Benchmark Report — XJTU-SY Condition 1 (`35Hz12kN`)",
        "",
        "**Pipeline:** Unmodified V1 (`SensorHealthGate` clip=50.0 -> `ScadaAnomalyFunnel` IsolationForest(contamination=0.05) -> `AlarmPersistenceGate`(5, 3) -> `PrognosticHealthTracker`(raw L2 norm) -> `KinematicPhysicsEngine`)",
        "**Healthy Baseline Window:** First `15%` of each bearing run (`min 8` snapshots).",
        "",
        "## 1. Summary Comparison Table (Baseline A RMS vs. V1 IsolationForest)",
        "",
        "| Bearing | Ground Truth | Files (Base) | RMS 1st Alarm (Lead min) | V1 IF Healthy FAR Raw / Pers | V1 1st Conf Alarm (Lead min) | Health=0% Start (Count) | 5-Seed 1st Conf Jitter |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    for b in results:
        rms_str = f"{b['first_rms_alarm']} ({b['rms_lead_time_min']}m)" if b["first_rms_alarm"] else "None"
        v1_str = f"{b['v1_first_conf_after_base']} ({b['v1_lead_time_min']}m)" if b["v1_first_conf_after_base"] else "None"
        hz_str = f"Snap {b['health_zero_start']} ({b['health_zero_count']})" if b["health_zero_start"] else "Never (0)"
        jitter = [st["first_pers_after_base"] for st in b["seed_stats"]]
        lines.append(
            f"| `{b['bearing']}` | {b['ground_truth']} | {b['n_total']} ({b['n_baseline']}) | "
            f"{rms_str} | {b['v1_healthy_far_raw_pct']:.1f}% / {b['v1_healthy_far_conf_pct']:.1f}% | "
            f"{v1_str} | {hz_str} | `{jitter}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Generated Plots",
            "",
            "- `benchmarks/v1_results/v1_health_curves.png`",
            "- `benchmarks/v1_results/v1_isolation_forest_ablation.png`",
            "- `benchmarks/v1_results/v1_kinematic_flags.png`",
        ]
    )
    (OUT_DIR / "V1_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = pipeline_runner.load_config()
    bearings = ["Bearing1_1", "Bearing1_2", "Bearing1_3", "Bearing1_4", "Bearing1_5"]
    results = []
    for name in bearings:
        print(f"Running V1 benchmark on {name}...")
        results.append(evaluate_bearing(name, config))

    (OUT_DIR / "v1_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    generate_plots(results)
    write_report(results)
    print(f"Saved V1 benchmark report and plots to {OUT_DIR}")


if __name__ == "__main__":
    main()

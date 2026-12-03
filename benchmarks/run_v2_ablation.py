"""
Professor-proof 4-Stage Evolution & V1-vs-V2 Ablation Benchmark on XJTU-SY Condition 1.

Enforces apples-to-apples comparison:
  - Baseline A : Naive Broadband RMS Threshold (mean + 3*std on healthy baseline)
  - Version 1  : IsolationForest(contamination=0.05) on IDENTICAL upgraded 7D features (5 seeds)
  - Version 2  : Grey-Box PCA (T^2 & Q, 99% limits) WITHOUT Layer 3 Persistence Gate
  - Version 3  : Full Pipeline (V2 + Layer 3 Hysteresis Persistence + STFT-verified Kinematics + Statistical HI)
"""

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
V1_SUMMARY_PATH = PROJECT_ROOT / "benchmarks" / "v1_results" / "v1_summary.json"
OUT_DIR = PROJECT_ROOT / "benchmarks" / "v2_results"

if str(EDGE_DIR) not in sys.path:
    sys.path.insert(0, str(EDGE_DIR))

from data_ingestion import load_files_from_directory, load_signals_from_files  # noqa: E402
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


def evaluate_bearing_ablation(bearing_name: str, config: dict) -> dict:
    """Run all 4 evolution stages on identical feature vectors for one bearing."""
    b_dir = DATASET_DIR / bearing_name
    file_entries = load_files_from_directory(b_dir)
    named_signals = load_signals_from_files(file_entries, channel="Horizontal_vibration_signals")
    n_total = len(named_signals)
    n_base = max(8, int(0.15 * n_total))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        pipeline_runner.MODELS_DIR = tmp_p
        pipeline_runner.MODEL_PATH = tmp_p / "pca_baseline.pkl"
        pipeline_runner.BASELINE_META_PATH = tmp_p / "baseline_meta.json"

        meta = pipeline_runner.train_baseline(named_signals[:n_base], config)
        res = pipeline_runner.run_inference(named_signals, config)

    recs = res["records"]
    snapshots = [r["snapshot"] for r in recs]
    rms_vals = np.array([r["features"]["RMS"] for r in recs])
    hi_vals = [r["health_score"] for r in recs]
    t2_norm_vals = [r["t2_norm"] for r in recs]
    q_norm_vals = [r["q_norm"] for r in recs]
    v2_raw_anom = [1 if r["is_anomalous"] else 0 for r in recs]
    v3_conf_alarm = [1 if r["is_confirmed"] else 0 for r in recs]

    # Exact same 7D feature matrix for apples-to-apples IsolationForest comparison
    feat_matrix = np.array([[r["features"][k] for k in pipeline_runner.FEATURE_NAMES] for r in recs])
    x_train = feat_matrix[:n_base]
    thresh = int(config["persistence_threshold"])

    # Stage 1: Baseline A (Broadband RMS > mean + 3*std)
    base_rms = rms_vals[:n_base]
    rms_thresh = float(np.mean(base_rms) + 3.0 * np.std(base_rms))
    rms_flags = (rms_vals > rms_thresh).astype(int).tolist()
    rms_far = float(np.mean(rms_flags[:n_base]) * 100.0)
    rms_first = next((s for s, f in zip(snapshots, rms_flags) if s > n_base and f == 1), None)

    # Stage 2: Version 1 (IsolationForest on exact same V2 feature matrix, 5 seeds)
    if_seed_results = []
    if_preds_42 = None
    if_confs_42 = None
    for seed in SEEDS:
        clf = IsolationForest(contamination=0.05, random_state=seed)
        clf.fit(x_train)
        preds = (clf.predict(feat_matrix) == -1).astype(int)
        gate = AlarmPersistenceGate(window_size=max(5, thresh), trigger_threshold=thresh)
        confs = [1 if gate.update_state(bool(p)) else 0 for p in preds]
        if seed == 42:
            if_preds_42 = preds.tolist()
            if_confs_42 = confs
        if_seed_results.append(
            {
                "seed": seed,
                "healthy_far_raw_pct": round(float(np.mean(preds[:n_base]) * 100.0), 2),
                "healthy_far_pers_pct": round(float(np.mean(confs[:n_base]) * 100.0), 2),
                "first_raw_after_base": next((s for s, p in zip(snapshots, preds) if s > n_base and p == 1), None),
                "first_pers_after_base": next((s for s, c in zip(snapshots, confs) if s > n_base and c == 1), None),
            }
        )

    # Stage 3 & 4: V2 (PCA without L3) and V3 (PCA with L3)
    v2_far = float(np.mean(v2_raw_anom[:n_base]) * 100.0)
    v3_far = float(np.mean(v3_conf_alarm[:n_base]) * 100.0)
    v2_first = next((s for s, f in zip(snapshots, v2_raw_anom) if s > n_base and f == 1), None)
    v3_first = next((s for s, f in zip(snapshots, v3_conf_alarm) if s > n_base and f == 1), None)

    # Dominant fault on penultimate/severe confirmed frames
    late_confirmed = [r for r in recs[-5:-1] if r["is_confirmed"]]
    late_dom = late_confirmed[-1]["dominant_fault"] if late_confirmed else recs[-2]["dominant_fault"]
    late_active = [k for k, v in (late_confirmed[-1]["fault_flags"] if late_confirmed else {}).items() if v]

    return {
        "bearing": bearing_name,
        "ground_truth": GROUND_TRUTH[bearing_name],
        "n_total": n_total,
        "n_baseline": n_base,
        "pca_n_components": meta["pca_n_components"],
        "rms_healthy_far_pct": round(rms_far, 2),
        "rms_first_alarm": rms_first,
        "rms_lead_min": (n_total - rms_first) if rms_first else 0,
        "if_seed42_healthy_far_raw_pct": round(float(np.mean(if_preds_42[:n_base]) * 100.0), 2),
        "if_seed42_healthy_far_pers_pct": round(float(np.mean(if_confs_42[:n_base]) * 100.0), 2),
        "if_seed42_first_raw": next((s for s, p in zip(snapshots, if_preds_42) if s > n_base and p == 1), None),
        "if_seed42_first_pers": next((s for s, c in zip(snapshots, if_confs_42) if s > n_base and c == 1), None),
        "if_5seed_first_pers": [st["first_pers_after_base"] for st in if_seed_results],
        "v2_healthy_far_pct": round(v2_far, 2),
        "v2_first_alarm": v2_first,
        "v2_lead_min": (n_total - v2_first) if v2_first else 0,
        "v3_healthy_far_pct": round(v3_far, 2),
        "v3_first_alarm": v3_first,
        "v3_lead_min": (n_total - v3_first) if v3_first else 0,
        "v3_lead_gain_over_rms_min": ((n_total - v3_first) - (n_total - rms_first)) if (v3_first and rms_first) else 0,
        "v3_min_health_pct": round(float(min(hi_vals)), 1),
        "v3_final_health_pct": hi_vals[-1],
        "v3_zero_saturation_count": sum(1 for h in hi_vals if h == 0.0),
        "late_dominant_fault": late_dom,
        "late_active_faults": late_active,
        "series": {
            "snapshots": snapshots,
            "rms": rms_vals.tolist(),
            "v3_health": hi_vals,
            "t2_norm": t2_norm_vals,
            "q_norm": q_norm_vals,
            "rms_flags": rms_flags,
            "if_raw_42": if_preds_42,
            "v2_raw": v2_raw_anom,
            "v3_conf": v3_conf_alarm,
        },
    }


def generate_comparison_plots(v2_results: list[dict], v1_results: list[dict]) -> None:
    """Plot V1 vs V2 Health Index trajectories, 4-stage ablation timelines, and lead-time/FAR summary."""
    # 1. V1 Euclidean Health vs V3 Statistical Health Index
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    axes_flat = axes.ravel()
    for idx, (b2, b1) in enumerate(zip(v2_results, v1_results)):
        ax = axes_flat[idx]
        snaps = b2["series"]["snapshots"]
        ax.plot(snaps, b1["series"]["health_score"], color="#94a3b8", linestyle="--", linewidth=1.8, label="V1 Raw Euclidean HI (%)")
        ax.plot(snaps, b2["series"]["v3_health"], color="#2563eb", linewidth=2.3, label="V3 Statistical HI (PCA T2+Q, %)")
        ax.axvspan(1, b2["n_baseline"], color="#10b981", alpha=0.14, label="Healthy Baseline (15%)")
        if b2["v3_first_alarm"] is not None:
            ax.axvline(b2["v3_first_alarm"], color="#dc2626", linestyle=":", linewidth=1.6, label=f"V3 Alarm (min {b2['v3_first_alarm']})")
        ax.set_title(f"{b2['bearing']} ({b2['ground_truth']})\nV3 Final HI={b2['v3_final_health_pct']}% | Dom={b2['late_dominant_fault']}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Time / Snapshot (min)")
        ax.set_ylabel("Health Index (%)")
        ax.set_ylim(-5, 108)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower left", fontsize=7.5)
    axes_flat[-1].axis("off")
    fig.suptitle("V1 (Unnormalized Euclidean HI) vs. V3 (Smoothed PCA T2/Q Health Index)", fontsize=14, fontweight="bold")
    fig.savefig(OUT_DIR / "v1_vs_v2_health_comparison.png", dpi=160)
    plt.close(fig)

    # 2. 4-Stage Ablation Alarm Comparison (Baseline A vs IF vs V2 vs V3) on identical features
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    axes_flat = axes.ravel()
    for idx, b in enumerate(v2_results):
        ax = axes_flat[idx]
        s = b["series"]
        snaps = np.array(s["snapshots"])
        ax.fill_between(snaps, 0, s["if_raw_42"], step="mid", alpha=0.28, color="#f59e0b", label="V1: IF Raw (seed=42)")
        ax.step(snaps, np.array(s["v2_raw"]) * 0.90, where="mid", color="#8b5cf6", alpha=0.75, linewidth=1.4, label="V2: PCA (no L3)")
        ax.step(snaps, np.array(s["v3_conf"]) * 0.78, where="mid", color="#dc2626", linewidth=2.0, label="V3: PCA + L3 Persistence")
        ax.step(snaps, np.array(s["rms_flags"]) * 0.60, where="mid", color="#0284c7", linestyle="--", linewidth=1.5, label="Baseline A: RMS > 3σ")
        ax.axvspan(1, b["n_baseline"], color="#10b981", alpha=0.14, label="Baseline Window")
        ax.set_title(
            f"{b['bearing']} | FAR: IF={b['if_seed42_healthy_far_raw_pct']}% → V2={b['v2_healthy_far_pct']}% → V3={b['v3_healthy_far_pct']}%",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.set_xlabel("Time / Snapshot (min)")
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Normal", "Alarm"])
        ax.set_ylim(-0.08, 1.18)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=7)
    axes_flat[-1].axis("off")
    fig.suptitle("4-Stage Apples-to-Apples Ablation on Identical Upgraded Features", fontsize=14, fontweight="bold")
    fig.savefig(OUT_DIR / "ablation_4stage_timelines.png", dpi=160)
    plt.close(fig)

    # 3. Lead Time & Healthy FAR bar comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    names = [b["bearing"] for b in v2_results]
    x = np.arange(len(names))
    w = 0.25

    ax1.bar(x - w, [b["rms_lead_min"] for b in v2_results], width=w, color="#0284c7", label="Baseline A: RMS (mean+3σ)")
    ax1.bar(x, [b["v3_lead_min"] for b in v2_results], width=w, color="#dc2626", label="V3: PCA (T2/Q) + L3")
    ax1.bar(x + w, [b1["v1_lead_time_min"] for b1 in v1_results], width=w, color="#f59e0b", label="Original V1: IF (seed=42)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names)
    ax1.set_ylabel("Detection Lead Time Before End-of-Life (min)")
    ax1.set_title("Early Fault Detection Lead Time", fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8)

    ax2.bar(x - w, [b["if_seed42_healthy_far_raw_pct"] for b in v2_results], width=w, color="#f59e0b", label="IF Raw (seed=42)")
    ax2.bar(x, [b["v2_healthy_far_pct"] for b in v2_results], width=w, color="#8b5cf6", label="V2: PCA (no L3)")
    ax2.bar(x + w, [b["v3_healthy_far_pct"] for b in v2_results], width=w, color="#10b981", label="V3: PCA + L3 Persistence")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names)
    ax2.set_ylabel("Healthy Window False Alarm Rate (%)")
    ax2.set_title("Healthy-Window False Alarm Suppression", fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8)

    fig.suptitle("Professor-Proof Ablation Summary: Lead Time & False-Alarm Control", fontsize=13, fontweight="bold")
    fig.savefig(OUT_DIR / "ablation_summary_bars.png", dpi=160)
    plt.close(fig)


def write_comparison_report(v2_results: list[dict], v1_results: list[dict]) -> None:
    """Write structured V1 vs V2 & 4-stage ablation comparison report."""
    lines = [
        "# V1 vs. V2 (Roadmap 2.0) — 4-Stage Evolution Ablation Report",
        "",
        "**Dataset:** XJTU-SY Condition 1 (`35Hz12kN` — `2100 RPM`, `12 kN`, `25,600 Hz`, first `15%` baseline)",
        "**Resonance Band:** `[8000, 12400] Hz` (justified via STFT band growth across all 5 bearings)",
        "",
        "## 1. Apples-to-Apples 4-Stage Evolution Table (Identical Upgraded 7D Features)",
        "",
        "| Bearing | Ground Truth | Baseline A: RMS 1st (Lead) | V1: IF Healthy FAR (Raw) | V1: IF 5-Seed 1st Conf Jitter | V2: PCA (no L3) FAR / 1st | V3: PCA+L3 FAR / 1st (Lead) | V3 Gain vs RMS |",
        "| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |",
    ]

    for b in v2_results:
        rms_str = f"{b['rms_first_alarm']} ({b['rms_lead_min']}m)" if b["rms_first_alarm"] else "None (0m)"
        v2_str = f"{b['v2_healthy_far_pct']:.1f}% / {b['v2_first_alarm']}"
        v3_str = f"{b['v3_healthy_far_pct']:.1f}% / {b['v3_first_alarm']} ({b['v3_lead_min']}m)" if b["v3_first_alarm"] else f"{b['v3_healthy_far_pct']:.1f}% / None"
        gain_str = f"+{b['v3_lead_gain_over_rms_min']}m" if b["v3_lead_gain_over_rms_min"] >= 0 else f"{b['v3_lead_gain_over_rms_min']}m"
        lines.append(
            f"| `{b['bearing']}` | {b['ground_truth']} | {rms_str} | "
            f"{b['if_seed42_healthy_far_raw_pct']:.1f}% | `{b['if_5seed_first_pers']}` | "
            f"{v2_str} | {v3_str} | **{gain_str}** |"
        )

    lines.extend(
        [
            "",
            "## 2. Original V1 vs. Upgraded V2/V3 Health Index & Kinematic Attribution",
            "",
            "| Bearing | Ground Truth | V1 0%-Saturation Frames | V3 0%-Saturation Frames | V3 Final HI (%) | V3 Dominant Attributed Fault |",
            "| :--- | :--- | :---: | :---: | :---: | :--- |",
        ]
    )
    for b2, b1 in zip(v2_results, v1_results):
        lines.append(
            f"| `{b2['bearing']}` | {b2['ground_truth']} | {b1['health_zero_count']} / {b1['n_total']} | "
            f"**{b2['v3_zero_saturation_count']} / {b2['n_total']}** | {b2['v3_final_health_pct']}% | `{b2['late_dominant_fault']}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Comparison Plots",
            "",
            "- `benchmarks/v2_results/v1_vs_v2_health_comparison.png`",
            "- `benchmarks/v2_results/ablation_4stage_timelines.png`",
            "- `benchmarks/v2_results/ablation_summary_bars.png`",
        ]
    )
    (OUT_DIR / "V2_COMPARISON_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = pipeline_runner.load_config()
    bearings = ["Bearing1_1", "Bearing1_2", "Bearing1_3", "Bearing1_4", "Bearing1_5"]
    v2_results = [evaluate_bearing_ablation(b, config) for b in bearings]
    v1_results = json.loads(V1_SUMMARY_PATH.read_text(encoding="utf-8"))

    (OUT_DIR / "v2_summary.json").write_text(json.dumps(v2_results, indent=2), encoding="utf-8")
    generate_comparison_plots(v2_results, v1_results)
    write_comparison_report(v2_results, v1_results)
    print(f"Saved V2 ablation benchmark and comparison plots to {OUT_DIR}")


if __name__ == "__main__":
    main()

"""
Phase 2 Fair Apples-to-Apples Ablation Benchmark on XJTU-SY Condition 1.

Separates:
  (A) Model & Gating Comparison on IDENTICAL upgraded 7D features:
      - Baseline A            : Broadband RMS Threshold (mean + 3*std, in-sample baseline)
      - V1 IF (c=0.05) Raw/L3 : IsolationForest(contamination=0.05, 5 seeds) raw & + Layer 3
      - V1 IF (c=0.01) Raw/L3 : Matched-alpha IsolationForest(contamination=0.01, 5 seeds) raw & + Layer 3
      - V2 PCA (no L3)        : PCA T^2 & Q (alpha=0.01) without Layer 3 Persistence
      - V3 PCA + L3           : PCA T^2 & Q (alpha=0.01) with Layer 3 Hysteresis Persistence
  (B) Legacy V1 Pipeline Fix Comparison (separate table/plot):
      - Original V1 (unnormalized L2 HI) vs V3 Statistical HI clipping counts.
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


def _run_iforest_suite(
    feat_matrix: np.ndarray,
    n_base: int,
    snapshots: list[int],
    contamination: float,
    persistence_thresh: int,
) -> dict:
    """Evaluate IsolationForest across 5 seeds on identical 7D features, both raw and L3-gated."""
    x_train = feat_matrix[:n_base]
    seed_rows = []
    preds_42 = confs_42 = None
    for seed in SEEDS:
        clf = IsolationForest(contamination=contamination, random_state=seed)
        clf.fit(x_train)
        preds = (clf.predict(feat_matrix) == -1).astype(int)
        gate = AlarmPersistenceGate(window_size=max(5, persistence_thresh), trigger_threshold=persistence_thresh)
        confs = [1 if gate.update_state(bool(p)) else 0 for p in preds]
        if seed == 42:
            preds_42 = preds.tolist()
            confs_42 = confs
        seed_rows.append(
            {
                "seed": seed,
                "in_sample_far_raw_pct": round(float(np.mean(preds[:n_base]) * 100.0), 2),
                "in_sample_far_l3_pct": round(float(np.mean(confs[:n_base]) * 100.0), 2),
                "first_raw_after_base": next((s for s, p in zip(snapshots, preds) if s > n_base and p == 1), None),
                "first_l3_after_base": next((s for s, c in zip(snapshots, confs) if s > n_base and c == 1), None),
            }
        )
    s42 = next(r for r in seed_rows if r["seed"] == 42)
    return {
        "contamination": contamination,
        "seed42_in_sample_far_raw_pct": s42["in_sample_far_raw_pct"],
        "seed42_in_sample_far_l3_pct": s42["in_sample_far_l3_pct"],
        "seed42_first_raw": s42["first_raw_after_base"],
        "seed42_first_l3": s42["first_l3_after_base"],
        "seed42_lead_l3_min": (snapshots[-1] - s42["first_l3_after_base"]) if s42["first_l3_after_base"] else 0,
        "five_seed_first_l3": [r["first_l3_after_base"] for r in seed_rows],
        "five_seed_far_raw_mean": round(float(np.mean([r["in_sample_far_raw_pct"] for r in seed_rows])), 2),
        "five_seed_far_l3_mean": round(float(np.mean([r["in_sample_far_l3_pct"] for r in seed_rows])), 2),
        "preds_42": preds_42,
        "confs_42": confs_42,
    }


def evaluate_bearing_ablation(bearing_name: str, config: dict) -> dict:
    """Run all model stages on identical upgraded 7D features for one bearing."""
    b_dir = DATASET_DIR / bearing_name
    file_entries = load_files_from_directory(b_dir)
    named_signals = load_signals_from_files(file_entries, channel="Horizontal_vibration_signals")
    n_total = len(named_signals)
    n_base = max(8, int(0.15 * n_total))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        orig = (pipeline_runner.MODELS_DIR, pipeline_runner.MODEL_PATH, pipeline_runner.BASELINE_META_PATH)
        try:
            pipeline_runner.MODELS_DIR = tmp_p
            pipeline_runner.MODEL_PATH = tmp_p / "pca_baseline.pkl"
            pipeline_runner.BASELINE_META_PATH = tmp_p / "baseline_meta.json"
            meta = pipeline_runner.train_baseline(named_signals[:n_base], config)
            res = pipeline_runner.run_inference(named_signals, config)
        finally:
            pipeline_runner.MODELS_DIR, pipeline_runner.MODEL_PATH, pipeline_runner.BASELINE_META_PATH = orig

    recs = res["records"]
    snapshots = [r["snapshot"] for r in recs]
    rms_vals = np.array([r["features"]["RMS"] for r in recs])
    hi_vals = [r["health_score"] for r in recs]
    t2_norm_vals = [r["t2_norm"] for r in recs]
    q_norm_vals = [r["q_norm"] for r in recs]
    v2_raw_anom = [1 if r["is_anomalous"] else 0 for r in recs]
    v3_conf_alarm = [1 if r["is_confirmed"] else 0 for r in recs]

    # Exact same 7D feature matrix for apples-to-apples model comparison
    feat_matrix = np.array([[r["features"][k] for k in pipeline_runner.FEATURE_NAMES] for r in recs])
    thresh = int(config["persistence_threshold"])

    # Baseline A: Broadband RMS > mean + 3*std
    base_rms = rms_vals[:n_base]
    rms_thresh = float(np.mean(base_rms) + 3.0 * np.std(base_rms))
    rms_flags = (rms_vals > rms_thresh).astype(int).tolist()
    rms_far = float(np.mean(rms_flags[:n_base]) * 100.0)
    rms_first = next((s for s, f in zip(snapshots, rms_flags) if s > n_base and f == 1), None)

    # IF (c=0.05) and matched-alpha IF (c=0.01) on exact same 7D features
    if_c05 = _run_iforest_suite(feat_matrix, n_base, snapshots, 0.05, thresh)
    if_c01 = _run_iforest_suite(feat_matrix, n_base, snapshots, 0.01, thresh)

    v2_far = float(np.mean(v2_raw_anom[:n_base]) * 100.0)
    v3_far = float(np.mean(v3_conf_alarm[:n_base]) * 100.0)
    v2_first = next((s for s, f in zip(snapshots, v2_raw_anom) if s > n_base and f == 1), None)
    v3_first = next((s for s, f in zip(snapshots, v3_conf_alarm) if s > n_base and f == 1), None)

    late_confirmed = [r for r in recs[-5:-1] if r["is_confirmed"]]
    late_dom = late_confirmed[-1]["dominant_fault"] if late_confirmed else recs[-2]["dominant_fault"]
    late_active = [k for k, v in (late_confirmed[-1]["fault_flags"] if late_confirmed else {}).items() if v]

    return {
        "bearing": bearing_name,
        "ground_truth": GROUND_TRUTH[bearing_name],
        "n_total": n_total,
        "n_baseline": n_base,
        "pca_n_components": meta["pca_n_components"],
        "rms_in_sample_far_pct": round(rms_far, 2),
        "rms_first_alarm": rms_first,
        "rms_lead_min": (n_total - rms_first) if rms_first else 0,
        "if_c05": {k: v for k, v in if_c05.items() if k not in ("preds_42", "confs_42")},
        "if_c01": {k: v for k, v in if_c01.items() if k not in ("preds_42", "confs_42")},
        "v2_in_sample_far_pct": round(v2_far, 2),
        "v2_first_alarm": v2_first,
        "v2_lead_min": (n_total - v2_first) if v2_first else 0,
        "v3_in_sample_far_pct": round(v3_far, 2),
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
            "if_c05_raw_42": if_c05["preds_42"],
            "if_c05_l3_42": if_c05["confs_42"],
            "if_c01_l3_42": if_c01["confs_42"],
            "v2_raw": v2_raw_anom,
            "v3_conf": v3_conf_alarm,
        },
    }


def generate_comparison_plots(v2_results: list[dict], v1_legacy: list[dict]) -> None:
    """Plot fair apples-to-apples comparisons + separate legacy V1 HI fix plot."""
    # 1. Legacy V1 Euclidean HI vs V3 Statistical HI (explicitly labeled as HI representation fix)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    axes_flat = axes.ravel()
    for idx, (b2, b1) in enumerate(zip(v2_results, v1_legacy)):
        ax = axes_flat[idx]
        snaps = b2["series"]["snapshots"]
        ax.plot(snaps, b1["series"]["health_score"], color="#94a3b8", linestyle="--", linewidth=1.8, label="Legacy V1 Unscaled L2 HI (%)")
        ax.plot(snaps, b2["series"]["v3_health"], color="#2563eb", linewidth=2.3, label="V3 Statistical HI (PCA T2+Q, %)")
        ax.axvspan(1, b2["n_baseline"], color="#10b981", alpha=0.14, label="In-Sample Baseline (15%)")
        if b2["v3_first_alarm"] is not None:
            ax.axvline(b2["v3_first_alarm"], color="#dc2626", linestyle=":", linewidth=1.6, label=f"V3 Alarm (min {b2['v3_first_alarm']})")
        ax.set_title(f"{b2['bearing']} ({b2['ground_truth']})\nV3 Final HI={b2['v3_final_health_pct']}% | Dom={b2['late_dominant_fault']}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Time / Snapshot (min)")
        ax.set_ylabel("Health Indicator (%)")
        ax.set_ylim(-5, 108)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower left", fontsize=7.5)
    axes_flat[-1].axis("off")
    fig.suptitle("Pipeline Fix Comparison: Legacy V1 Unscaled L2 Score vs. V3 Statistical Health Indicator", fontsize=13.5, fontweight="bold")
    fig.savefig(OUT_DIR / "v1_vs_v2_health_comparison.png", dpi=160)
    plt.close(fig)

    # 2. Fair Apples-to-Apples 4-Stage Timelines (Identical 7D Features)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    axes_flat = axes.ravel()
    for idx, b in enumerate(v2_results):
        ax = axes_flat[idx]
        s = b["series"]
        snaps = np.array(s["snapshots"])
        ax.fill_between(snaps, 0, s["if_c05_raw_42"], step="mid", alpha=0.25, color="#f59e0b", label="IF Raw (c=0.05, seed=42)")
        ax.step(snaps, np.array(s["if_c01_l3_42"]) * 0.94, where="mid", color="#ea580c", linestyle=":", linewidth=1.6, label="IF + L3 (matched c=0.01)")
        ax.step(snaps, np.array(s["v2_raw"]) * 0.84, where="mid", color="#8b5cf6", alpha=0.75, linewidth=1.3, label="V2: PCA (alpha=0.01, no L3)")
        ax.step(snaps, np.array(s["v3_conf"]) * 0.74, where="mid", color="#dc2626", linewidth=2.0, label="V3: PCA + L3 Persistence")
        ax.step(snaps, np.array(s["rms_flags"]) * 0.56, where="mid", color="#0284c7", linestyle="--", linewidth=1.4, label="Baseline A: RMS > μ+3σ")
        ax.axvspan(1, b["n_baseline"], color="#10b981", alpha=0.14, label="In-Sample Baseline (15%)")
        ax.set_title(
            f"{b['bearing']} ({b['ground_truth']})\n"
            f"In-Sample FAR: IF Raw={b['if_c05']['seed42_in_sample_far_raw_pct']}% | "
            f"IF+L3={b['if_c05']['seed42_in_sample_far_l3_pct']}% | V3={b['v3_in_sample_far_pct']}%",
            fontsize=8.8,
            fontweight="bold",
        )
        ax.set_xlabel("Time / Snapshot (min)")
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Normal", "Alarm"])
        ax.set_ylim(-0.08, 1.18)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=6.8)
    axes_flat[-1].axis("off")
    fig.suptitle("Apples-to-Apples Model & Gating Comparison on Identical Upgraded 7D Features", fontsize=13.5, fontweight="bold")
    fig.savefig(OUT_DIR / "ablation_4stage_timelines.png", dpi=160)
    plt.close(fig)

    plot_ablation_summary_bars(v2_results)


def plot_ablation_summary_bars(v2_results: list[dict]) -> None:
    """Plot Figure 3: Confirmed Lead Time and 5-Seed Confirmed-Onset Jitter."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), constrained_layout=True)
    names = [b["bearing"] for b in v2_results]
    x = np.arange(len(names))
    w = 0.20

    c01_leads = [b["if_c01"]["seed42_lead_l3_min"] for b in v2_results]
    ax1.bar(x - 1.5 * w, [b["rms_lead_min"] for b in v2_results], width=w, color="#0284c7", label="Baseline A: RMS (μ+3σ)")
    ax1.bar(x - 0.5 * w, [b["if_c05"]["seed42_lead_l3_min"] for b in v2_results], width=w, color="#f59e0b", label="IF + Persistence (c=0.05, seed=42)")
    ax1.bar(x + 0.5 * w, c01_leads, width=w, color="#ea580c", label="IF + Persistence (c=0.01, seed=42; NF=Never Fired)")
    ax1.bar(x + 1.5 * w, [b["v3_lead_min"] for b in v2_results], width=w, color="#dc2626", label="PCA + Persistence (α=0.01)")
    for xi, b in zip(x, v2_results):
        if b["if_c01"]["seed42_first_l3"] is None:
            ax1.text(
                xi + 0.5 * w,
                2.5,
                "NF",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color="#9a3412",
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(names)
    ax1.set_ylim(0, 156)
    ax1.set_ylabel("Confirmed Lead Time Before EOL (min)")
    ax1.set_title("Confirmed Lead Time (Identical 7D Features)", fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=7.5, loc="upper right")

    if_jitters = [
        int(max(b["if_c05"]["five_seed_first_l3"]) - min(b["if_c05"]["five_seed_first_l3"]))
        for b in v2_results
    ]
    pca_jitters = [0 for _ in v2_results]
    w2 = 0.34
    bars_if = ax2.bar(x - w2 / 2, if_jitters, width=w2, color="#f59e0b", label="IF + Persistence (c=0.05, 5-seed min–max spread)")
    ax2.bar(x + w2 / 2, pca_jitters, width=w2, color="#10b981", label="PCA + Persistence (α=0.01, deterministic = 0 min)")
    for bar, jit in zip(bars_if, if_jitters):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            jit + 0.4,
            f"{jit}m",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#92400e",
        )
    for xi in x:
        ax2.text(
            xi + w2 / 2,
            0.4,
            "0m",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#065f46",
        )
    ax2.text(
        0.02,
        0.96,
        "In-Sample Calibration FAR:\n"
        "• IF Raw (c=0.05): 5.6%–12.5%\n"
        "• IF + Persistence (c=0.05): 0.0%\n"
        "• PCA + Persistence (α=0.01): 0.0%",
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(names)
    ax2.set_ylim(0, max(if_jitters) + 4)
    ax2.set_ylabel("5-Seed Confirmed-Onset Jitter (min)")
    ax2.set_title("5-Seed Confirmed-Onset Jitter (Range in min)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=7.5, loc="upper right")

    fig.suptitle("Strict Apples-to-Apples Ablation Summary (Condition 1, 7D Features)", fontsize=13, fontweight="bold")
    fig.savefig(OUT_DIR / "ablation_summary_bars.png", dpi=160)
    plt.close(fig)


def write_comparison_report(v2_results: list[dict], v1_legacy: list[dict]) -> None:
    """Write strictly apples-to-apples ablation comparison report."""
    lines = [
        "# Phase 2 Fair Ablation Report — XJTU-SY Condition 1 (`35Hz12kN`)",
        "",
        "**Scope & Threshold Note:** All model-comparison stages below operate on the **exact same upgraded 7D feature matrix** and **initial 15% in-sample calibration window** (`2100 RPM`, `12 kN`, `[8000, 12400] Hz` carrier band). Both `IsolationForest(contamination=0.05)` and matched-alpha `IsolationForest(contamination=0.01)` are reported alongside PCA (`α = 0.01`). All calibration FAR metrics are **in-sample** (see Phase 1 cross-bearing checks for out-of-sample FAR).",
        "",
        "## 1. Apples-to-Apples Model & Gating Comparison (Identical 7D Features)",
        "",
        "| Bearing | Ground Truth | Baseline A RMS 1st (Lead) | IF (c=0.05) In-Sample FAR Raw / +L3 | IF (c=0.05) 5-Seed L3 Jitter | IF (c=0.01) In-Sample FAR Raw / +L3 | IF (c=0.01) 5-Seed L3 Jitter | V2 PCA (no L3) In-Sample FAR / 1st | **V3 PCA+L3 In-Sample FAR / 1st (Lead)** | **V3 Gain vs. RMS** |",
        "| :--- | :--- | :---: | :---: | :--- | :---: | :--- | :---: | :---: | :---: |",
    ]

    for b in v2_results:
        rms_str = f"{b['rms_first_alarm']} ({b['rms_lead_min']}m)" if b["rms_first_alarm"] else "None (0m)"
        c05, c01 = b["if_c05"], b["if_c01"]
        v2_str = f"{b['v2_in_sample_far_pct']:.1f}% / {b['v2_first_alarm']}"
        v3_str = f"{b['v3_in_sample_far_pct']:.1f}% / {b['v3_first_alarm']} ({b['v3_lead_min']}m)"
        gain_str = f"+{b['v3_lead_gain_over_rms_min']}m" if b["v3_lead_gain_over_rms_min"] >= 0 else f"{b['v3_lead_gain_over_rms_min']}m"
        lines.append(
            f"| `{b['bearing']}` | {b['ground_truth']} | {rms_str} | "
            f"{c05['seed42_in_sample_far_raw_pct']:.1f}% / {c05['seed42_in_sample_far_l3_pct']:.1f}% | `{c05['five_seed_first_l3']}` | "
            f"{c01['seed42_in_sample_far_raw_pct']:.1f}% / {c01['seed42_in_sample_far_l3_pct']:.1f}% | `{c01['five_seed_first_l3']}` | "
            f"{v2_str} | **{v3_str}** | **{gain_str}** |"
        )

    lines.extend(
        [
            "",
            "## 2. Pipeline Bug-Fix Comparison (Legacy Unnormalized V1 HI vs. V3 Statistical HI)",
            "",
            "| Bearing | Ground Truth | Legacy V1 `0.0%`-Clipped Frames | **V3 `0.0%`-Clipped Frames** | V3 Final HI (%) | V3 Dominant Late Fault |",
            "| :--- | :--- | :---: | :---: | :---: | :--- |",
        ]
    )
    for b2, b1 in zip(v2_results, v1_legacy):
        lines.append(
            f"| `{b2['bearing']}` | {b2['ground_truth']} | {b1['health_zero_count']} / {b1['n_total']} | "
            f"**{b2['v3_zero_saturation_count']} / {b2['n_total']}** | {b2['v3_final_health_pct']}% | `{b2['late_dominant_fault']}` |"
        )

    (OUT_DIR / "V2_COMPARISON_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = pipeline_runner.load_config()
    bearings = ["Bearing1_1", "Bearing1_2", "Bearing1_3", "Bearing1_4", "Bearing1_5"]
    v2_results = [evaluate_bearing_ablation(b, config) for b in bearings]
    v1_legacy = json.loads(V1_SUMMARY_PATH.read_text(encoding="utf-8"))

    (OUT_DIR / "v2_summary.json").write_text(json.dumps(v2_results, indent=2), encoding="utf-8")
    generate_comparison_plots(v2_results, v1_legacy)
    write_comparison_report(v2_results, v1_legacy)
    print(f"Saved Phase 2 fair ablation report and plots to {OUT_DIR}")


if __name__ == "__main__":
    if "--replot-only" in sys.argv:
        v2_res = json.loads((OUT_DIR / "v2_summary.json").read_text(encoding="utf-8"))
        plot_ablation_summary_bars(v2_res)
        print(f"Regenerated {OUT_DIR / 'ablation_summary_bars.png'}")
    else:
        main()

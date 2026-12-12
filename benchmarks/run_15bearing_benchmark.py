"""
Phase 3: Complete 15-Bearing Benchmark across XJTU-SY Conditions 1, 2, and 3.

Evaluates:
  - 3.1 All 15 bearings (35Hz12kN, 37.5Hz11kN, 40Hz10kN) using per-condition RPM & STFT carrier bands
        (Horizontal, Dual-Axis OR, Plain RMS μ+3σ, In-Sample & Cross-Bearing OOS FAR, HI Monotonicity)
  - 3.2 Post-hoc PCA T^2 and Q feature contribution breakdown at Onset vs. Severe Wear across all 15 runs
  - 3.3 5D (dropping 1X & 2X shaft harmonics) vs. 7D sensitivity check across all 15 runs
Generates JSON metrics, Markdown summary table, and 3 required visuals in benchmarks/phase3_results/.
"""

import gc
import json
from pathlib import Path
import sys
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EDGE_DIR = PROJECT_ROOT / "edge_pipeline"
DATASET_DIR = PROJECT_ROOT / "Dataset" / "XJTU-SY"
OUT_DIR = PROJECT_ROOT / "benchmarks" / "phase3_results"

if str(EDGE_DIR) not in sys.path:
    sys.path.insert(0, str(EDGE_DIR))

from anomaly_funnel import ScadaAnomalyFunnel  # noqa: E402
from data_ingestion import natural_sort_key  # noqa: E402
from health_tracker import PrognosticHealthTracker  # noqa: E402
import pipeline_runner  # noqa: E402
from sensor_health import SensorHealthGate  # noqa: E402
from temporal_persistence_gate import AlarmPersistenceGate  # noqa: E402

CONDITIONS = [
    ("Cond 1 (2100 RPM, 12 kN)", "35Hz12kN", ["Bearing1_1", "Bearing1_2", "Bearing1_3", "Bearing1_4", "Bearing1_5"]),
    ("Cond 2 (2250 RPM, 11 kN)", "37.5Hz11kN", ["Bearing2_1", "Bearing2_2", "Bearing2_3", "Bearing2_4", "Bearing2_5"]),
    ("Cond 3 (2400 RPM, 10 kN)", "40Hz10kN", ["Bearing3_1", "Bearing3_2", "Bearing3_3", "Bearing3_4", "Bearing3_5"]),
]

GROUND_TRUTH = {
    "Bearing1_1": "Outer race",
    "Bearing1_2": "Outer race",
    "Bearing1_3": "Outer race",
    "Bearing1_4": "Cage",
    "Bearing1_5": "Inner + outer",
    "Bearing2_1": "Inner race",
    "Bearing2_2": "Outer race",
    "Bearing2_3": "Cage",
    "Bearing2_4": "Outer race",
    "Bearing2_5": "Outer race",
    "Bearing3_1": "Outer race",
    "Bearing3_2": "Inner, ball, cage, outer",
    "Bearing3_3": "Inner race",
    "Bearing3_4": "Inner race",
    "Bearing3_5": "Outer race",
}


class Funnel5D(ScadaAnomalyFunnel):
    """5D ablation variant dropping 1X and 2X shaft harmonics (keeps RMS, Kurtosis, CF, Skew, HF Band RMS)."""

    def calculate_dsp_features(self, raw_signal: np.ndarray) -> np.ndarray:
        f7 = super().calculate_dsp_features(raw_signal)
        return np.array([f7[0], f7[1], f7[2], f7[3], f7[6]], dtype=np.float64)


def compute_monotonicity(values: list[float]) -> float:
    """Standard PHM monotonicity: |#(diff < 0) - #(diff > 0)| / (N - 1) in [0, 1]."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2:
        return 0.0
    diffs = np.diff(arr)
    neg = int(np.sum(diffs < -1e-9))
    pos = int(np.sum(diffs > 1e-9))
    return float(abs(neg - pos) / (arr.size - 1))


def load_bearing_axis(bearing_dir: Path, col_idx: int) -> list[tuple[str, np.ndarray]]:
    """Fast C-engine CSV loader for one axis (0=Horizontal, 1=Vertical) in natural order."""
    files = sorted([p for p in bearing_dir.iterdir() if p.suffix.lower() == ".csv"], key=lambda p: natural_sort_key(p.name))
    sigs = []
    for p in files:
        arr = pd.read_csv(p, usecols=[col_idx], dtype=np.float64).to_numpy(dtype=np.float64)
        sigs.append((p.name, arr[:, 0].copy()))
    return sigs


def run_5d_ablation(h_sigs: list[tuple[str, np.ndarray]], n_base: int, cfg: dict) -> dict:
    """Evaluate 5D (no 1X/2X) PCA+L3 on identical baseline split."""
    with tempfile.TemporaryDirectory() as tmp:
        funnel5 = Funnel5D(
            sample_rate=cfg["sample_rate"],
            rpm=cfg["rpm"],
            resonance_band=cfg["resonance_band"],
            model_path=str(Path(tmp) / "pca5.pkl"),
        )
        funnel5.authorize_manual_training([s for _, s in h_sigs[:n_base]])
        thresh = int(cfg["persistence_threshold"])
        gate = AlarmPersistenceGate(window_size=max(5, thresh), trigger_threshold=thresh)
        confs = []
        for _, sig in h_sigs:
            sc = funnel5.score_frame(sig)
            confs.append(gate.update_state(sc["is_anomalous"]))

    n_tot = len(h_sigs)
    far = sum(1 for c in confs[:n_base] if c) / n_base * 100.0
    first = next((i + 1 for i, c in enumerate(confs) if (i + 1) > n_base and c), None)
    return {
        "far_5d_pct": round(far, 2),
        "first_5d": first,
        "lead_5d_min": (n_tot - first) if first else 0,
    }


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_cfg = pipeline_runner.load_config()
    fnames = pipeline_runner.FEATURE_NAMES

    ckpt_path = OUT_DIR / "phase3_checkpoint.json"
    if ckpt_path.exists():
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        all_rows = ckpt.get("all_rows", [])
        lifecycle_examples = ckpt.get("lifecycle_examples", {})
        done_bearings = {r["bearing"] for r in all_rows}
        print(f"Resuming from checkpoint with {len(done_bearings)} completed bearing(s).", flush=True)
    else:
        all_rows = []
        lifecycle_examples = {}
        done_bearings = set()

    for cond_label, folder, bearings in CONDITIONS:
        if all(b in done_bearings for b in bearings):
            print(f"\n=== Skipping {cond_label} (already in checkpoint) ===", flush=True)
            continue
        cfg = pipeline_runner.get_condition_config(base_cfg, condition_key=folder, machine_id=f"XJTU_{folder}")
        print(f"\n=== Running {cond_label} | RPM={cfg['rpm']} | Band={cfg['resonance_band']} ===", flush=True)

        # Load only Horizontal signals for the current condition (needed for within-condition OOS FAR)
        loaded_h = {}
        for b in bearings:
            t_load = time.perf_counter()
            h_sigs = load_bearing_axis(DATASET_DIR / folder / b, 0)
            n_tot = len(h_sigs)
            n_base = max(8, int(0.15 * n_tot))
            loaded_h[b] = {"h": h_sigs, "n_total": n_tot, "n_base": n_base}
            print(f"  Loaded H {b} ({n_tot} frames) in {time.perf_counter() - t_load:.1f}s", flush=True)

        for b in bearings:
            if b in done_bearings:
                print(f"  Skipping {b} (cached in checkpoint)", flush=True)
                continue
            t_b = time.perf_counter()
            d = loaded_h[b]
            n_tot, n_base = d["n_total"], d["n_base"]
            v_sigs = load_bearing_axis(DATASET_DIR / folder / b, 1)

            # 1. Dual-axis (includes Horizontal & Vertical single-axis full outputs)
            dual = pipeline_runner.run_dual_axis_inference(d["h"], v_sigs, cfg, n_baseline=n_base)
            del v_sigs
            h_res = dual["h_results"]
            h_recs = h_res["records"]
            fused = dual["fused_records"]

            valid_h = [r for r in h_recs if r["sensor_valid"]]
            snapshots = [r["snapshot"] for r in valid_h]
            rms_vals = np.array([r["features"]["RMS"] for r in valid_h])
            hi_vals = [r["health_score"] for r in valid_h]
            sensor_aborts_h = len(h_recs) - len(valid_h)

            # Plain RMS (mean + 3*std)
            rms_thresh = float(np.mean(rms_vals[:n_base]) + 3.0 * np.std(rms_vals[:n_base]))
            first_rms = next((s for s, v in zip(snapshots, rms_vals) if s > n_base and v > rms_thresh), None)
            rms_lead = (n_tot - first_rms) if first_rms else 0

            # V3 Horizontal & Dual-Axis
            in_far_h = sum(1 for r in h_recs[:n_base] if r["is_confirmed"]) / n_base * 100.0
            first_h = next((r["snapshot"] for r in h_recs if r["snapshot"] > n_base and r["is_confirmed"]), None)
            lead_h = (n_tot - first_h) if first_h else 0

            in_far_dual = sum(1 for r in fused[:n_base] if r["dual_is_confirmed"]) / n_base * 100.0
            first_dual = next((r["snapshot"] for r in fused if r["snapshot"] > n_base and r["dual_is_confirmed"]), None)
            lead_dual = (n_tot - first_dual) if first_dual else 0

            # Cross-bearing unseen healthy FAR within the same operating condition
            with tempfile.TemporaryDirectory() as tmp:
                funnel = ScadaAnomalyFunnel(
                    sample_rate=cfg["sample_rate"],
                    rpm=cfg["rpm"],
                    resonance_band=cfg["resonance_band"],
                    model_path=str(Path(tmp) / "pca.pkl"),
                )
                funnel.authorize_manual_training([s for _, s in d["h"][:n_base]])
                thresh = int(cfg["persistence_threshold"])
                oos_frames = oos_pers = 0
                for other_b in bearings:
                    if other_b == b:
                        continue
                    gate_oos = AlarmPersistenceGate(window_size=max(5, thresh), trigger_threshold=thresh)
                    for _, s in loaded_h[other_b]["h"][: loaded_h[other_b]["n_base"]]:
                        oos_frames += 1
                        oos_pers += int(gate_oos.update_state(funnel.score_frame(s)["is_anomalous"]))
                oos_far = (oos_pers / oos_frames * 100.0) if oos_frames else 0.0

            # Monotonicity & Spearman trend
            hi_mon_all = compute_monotonicity(hi_vals)
            hi_mon_post = compute_monotonicity(hi_vals[n_base - 1 :])
            sp_rho, _ = spearmanr(snapshots, hi_vals)

            # 5D vs 7D sensitivity
            ab5 = run_5d_ablation(d["h"], n_base, cfg)

            # 3.2 Onset & Severe-Wear Post-Hoc Feature Contributions
            onset_rec = next((r for r in valid_h if r["snapshot"] > n_base and r["is_confirmed"]), None)
            severe_rec = valid_h[-2] if len(valid_h) >= 2 else valid_h[-1]

            def _pack_contrib(rec):
                if rec is None:
                    return None
                return {
                    "snapshot": rec["snapshot"],
                    "t2_norm": round(rec["t2_norm"], 3),
                    "q_norm": round(rec["q_norm"], 3),
                    "health_score": rec["health_score"],
                    "dominant_fault": rec["dominant_fault"],
                    "top_t2_feature": rec["top_t2_feature"],
                    "top_q_feature": rec["top_q_feature"],
                    "t2_contrib_pct": {k: round(v, 2) for k, v in rec["t2_contrib_pct"].items()},
                    "q_contrib_pct": {k: round(v, 2) for k, v in rec["q_contrib_pct"].items()},
                    "t2_norm_contrib": {k: round(v, 4) for k, v in rec["t2_norm_contrib"].items()},
                    "q_norm_contrib": {k: round(v, 4) for k, v in rec["q_norm_contrib"].items()},
                }

            # Honest limitation / behavior note per bearing
            notes = []
            if onset_rec is None:
                notes.append("No confirmed alarm post-baseline")
            elif first_rms is not None and (lead_h - rms_lead) <= 2:
                notes.append("Rapid/abrupt degradation where RMS rises almost simultaneously")
            elif (lead_h - rms_lead) >= 20:
                notes.append(f"Gradual early modulation caught +{lead_h - rms_lead}m ahead of RMS")
            if lead_dual > lead_h:
                notes.append(f"Vertical axis detected +{lead_dual - lead_h}m earlier (#{first_dual})")
            if any(hi_vals[i] - hi_vals[i - 1] > 10.0 for i in range(1, len(hi_vals)) if snapshots[i] > n_base):
                notes.append("Mid-run HI rebound from kurtosis/crest dip")
            if sensor_aborts_h > 0:
                notes.append(f"{sensor_aborts_h} frame(s) aborted by SensorHealthGate (>50g/flatline)")
            if not notes:
                notes.append("Gradual wear progression; full tracking without 0% saturation")

            row = {
                "condition": cond_label,
                "folder": folder,
                "rpm": cfg["rpm"],
                "resonance_band": cfg["resonance_band"],
                "bearing": b,
                "ground_truth": GROUND_TRUTH[b],
                "n_total": n_tot,
                "n_baseline": n_base,
                "rms_first": first_rms,
                "rms_lead_min": rms_lead,
                "v3_h_first": first_h,
                "v3_h_lead_min": lead_h,
                "lead_gain_h_vs_rms_min": (lead_h - rms_lead) if (first_h and first_rms) else lead_h,
                "v3_dual_first": first_dual,
                "v3_dual_lead_min": lead_dual,
                "in_sample_far_h_pct": round(in_far_h, 2),
                "in_sample_far_dual_pct": round(in_far_dual, 2),
                "oos_cross_bearing_far_pct": round(oos_far, 2),
                "hi_monotonicity_all": round(hi_mon_all, 3),
                "hi_monotonicity_post": round(hi_mon_post, 3),
                "hi_spearman_rho": round(float(sp_rho), 3),
                "hi_zero_sat_frames": sum(1 for h in hi_vals if h == 0.0),
                "final_hi_pct": hi_vals[-1],
                "late_dominant_fault": severe_rec["dominant_fault"],
                "late_secondary_faults": severe_rec["secondary_active_faults"],
                "ablation_5d": ab5,
                "lead_diff_5d_minus_7d": ab5["lead_5d_min"] - lead_h,
                "onset_contributions": _pack_contrib(onset_rec),
                "severe_contributions": _pack_contrib(severe_rec),
                "limitation_note": "; ".join(notes),
            }
            all_rows.append(row)
            print(
                f"  {b} ({time.perf_counter() - t_b:.1f}s): RMS={rms_lead:4d}m | V3-H={lead_h:4d}m ({row['lead_gain_h_vs_rms_min']:+3d}m) | "
                f"Dual={lead_dual:4d}m | 5D={ab5['lead_5d_min']:4d}m | OOS-FAR={oos_far:5.1f}% | "
                f"Mon={hi_mon_post:.2f} | Dom={severe_rec['dominant_fault']}",
                flush=True,
            )

            # Save representative lifecycle series (Bearing1_4 subtle cage, Bearing2_5 outer, Bearing3_1 long run)
            if b in ("Bearing1_4", "Bearing2_5", "Bearing3_1"):
                lifecycle_examples[b] = {
                    "row": row,
                    "snapshots": snapshots,
                    "rms": rms_vals.tolist(),
                    "t2_norm": [r["t2_norm"] for r in valid_h],
                    "q_norm": [r["q_norm"] for r in valid_h],
                    "hi": hi_vals,
                }

            del dual, h_res
            ckpt_path.write_text(
                json.dumps({"all_rows": all_rows, "lifecycle_examples": lifecycle_examples}),
                encoding="utf-8",
            )

        del loaded_h
        gc.collect()

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted 15-bearing evaluation in {elapsed:.1f}s.")

    # Save JSON
    payload = {
        "elapsed_sec": round(elapsed, 2),
        "bearings": all_rows,
    }
    (OUT_DIR / "phase3_15bearing_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if ckpt_path.exists():
        ckpt_path.unlink()

    plot_lifecycle_representative(lifecycle_examples)

    # Visual 2: Onset vs. Severe-Wear Feature Contribution Bar Chart (Mean across all 15 bearings)
    onset_q = {f: [] for f in fnames}
    severe_q = {f: [] for f in fnames}
    onset_t2 = {f: [] for f in fnames}
    severe_t2 = {f: [] for f in fnames}
    for r in all_rows:
        if r["onset_contributions"]:
            for f in fnames:
                onset_q[f].append(r["onset_contributions"]["q_contrib_pct"][f])
                onset_t2[f].append(r["onset_contributions"]["t2_contrib_pct"][f])
        if r["severe_contributions"]:
            for f in fnames:
                severe_q[f].append(r["severe_contributions"]["q_contrib_pct"][f])
                severe_t2[f].append(r["severe_contributions"]["t2_contrib_pct"][f])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)
    y = np.arange(len(fnames))
    h = 0.36
    ax1.barh(y - h / 2, [np.mean(onset_q[f]) for f in fnames], height=h, color="#f59e0b", label="Fault Onset (1st Confirmed)")
    ax1.barh(y + h / 2, [np.mean(severe_q[f]) for f in fnames], height=h, color="#dc2626", label="Severe Wear (Penultimate)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(fnames)
    ax1.invert_yaxis()
    ax1.set_xlabel("Mean Q-Residual Contribution Share (%)")
    ax1.set_title("Q-Residual Feature Drivers (15-Bearing Average)", fontweight="bold")
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend()

    ax2.barh(y - h / 2, [np.mean(onset_t2[f]) for f in fnames], height=h, color="#38bdf8", label="Fault Onset (1st Confirmed)")
    ax2.barh(y + h / 2, [np.mean(severe_t2[f]) for f in fnames], height=h, color="#1d4ed8", label="Severe Wear (Penultimate)")
    ax2.set_yticks(y)
    ax2.set_yticklabels(fnames)
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean Hotelling T² (CDC) Share (%)")
    ax2.set_title("Hotelling T² Feature Drivers (15-Bearing Average)", fontweight="bold")
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend()

    fig.suptitle("Post-Hoc Feature Contributions: Fault Onset vs. Severe Wear across 15 XJTU-SY Bearings", fontsize=13, fontweight="bold")
    fig.savefig(OUT_DIR / "onset_vs_severe_contributions.png", dpi=160)
    plt.close(fig)

    # Visual 3: Complete 15-Bearing Summary Visual + Markdown Report
    plot_summary_15bearings_leads(all_rows)

    # Markdown Report
    md = [
        "# Phase 3 Complete 15-Bearing Benchmark Report (`35Hz12kN`, `37.5Hz11kN`, `40Hz10kN`)",
        "",
        f"**Runtime:** `{elapsed:.1f}s` across all 15 XJTU-SY runs (`9,216` CSV snapshots).",
        "**Per-Condition Configs:** Cond 1 (`2100 RPM`, `[8000, 12400] Hz`), Cond 2 (`2250 RPM`, `[4000, 8000] Hz`), Cond 3 (`2400 RPM`, `[2000, 6000] Hz`).",
        "",
        "## 1. Unified 15-Bearing Summary Table",
        "",
        "| Bearing | Cond | Ground Truth | RMS Lead | V3-H Lead (Gain) | Dual-Axis Lead | In-Sample / OOS FAR | HI Mon (Post) | 5D Lead (Δ vs 7D) | Late Dominant Fault | Limitation / Behavior Note |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |",
    ]
    for r in all_rows:
        cond_short = r["condition"].split("(")[0].strip()
        md.append(
            f"| `{r['bearing']}` | {cond_short} | {r['ground_truth']} | {r['rms_lead_min']}m | "
            f"{r['v3_h_lead_min']}m (**{r['lead_gain_h_vs_rms_min']:+d}m**) | {r['v3_dual_lead_min']}m | "
            f"{r['in_sample_far_h_pct']:.1f}% / {r['oos_cross_bearing_far_pct']:.1f}% | {r['hi_monotonicity_post']:.2f} | "
            f"{r['ablation_5d']['lead_5d_min']}m ({r['lead_diff_5d_minus_7d']:+d}m) | `{r['late_dominant_fault']}` | {r['limitation_note']} |"
        )
    (OUT_DIR / "PHASE3_15BEARING_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved Phase 3 report and 3 visuals to {OUT_DIR}")


def plot_lifecycle_representative(lifecycle_examples: dict) -> None:
    """Visual 1: Representative Lifecycle Plots (Raw RMS vs T2/Q & First Alarm Marker)."""
    fig, axes = plt.subplots(3, 1, figsize=(13, 10.5), constrained_layout=True)
    for ax, b_name in zip(axes, ("Bearing1_4", "Bearing2_5", "Bearing3_1")):
        ex = lifecycle_examples[b_name]
        r = ex["row"]
        snaps = np.array(ex["snapshots"])
        ax.plot(snaps, np.maximum(ex["t2_norm"], 1e-3), color="#2563eb", linewidth=1.6, label="PCA T² / T²_lim")
        ax.plot(snaps, np.maximum(ex["q_norm"], 1e-3), color="#7c3aed", linewidth=1.6, label="PCA Q / Q_lim")
        ax.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.2, label="99% Control Limit (1.0)")
        ax.axvspan(1, r["n_baseline"], color="#10b981", alpha=0.14, label="15% Calibration Window")
        if r["v3_h_first"]:
            ax.axvline(
                r["v3_h_first"],
                color="#dc2626",
                linestyle=":",
                linewidth=1.8,
                label=f"PCA + Persistence Alarm (#{r['v3_h_first']})",
            )
        if r["rms_first"]:
            ax.axvline(
                r["rms_first"],
                color="#0284c7",
                linestyle="-.",
                linewidth=1.5,
                label=f"RMS Alarm (#{r['rms_first']})",
            )
        ax.set_yscale("log")
        ax.set_ylabel("Normalized PCA Stat (log)")
        cond_short = r["condition"].split("(")[0].strip()
        if b_name == "Bearing1_4":
            ax.set_ylim(1e-2, 3e3)
            max_q = float(np.max(ex["q_norm"]))
            max_snap = int(snaps[int(np.argmax(ex["q_norm"]))])
            ax.annotate(
                f"Off-scale EOL #{max_snap} peak:\nQ/Q_lim = {max_q:,.0f}",
                xy=(max_snap, 2600),
                xytext=(max(1, max_snap - 34), 220),
                fontsize=8.5,
                fontweight="bold",
                color="#5b21b6",
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f5f3ff", "edgecolor": "#7c3aed", "alpha": 0.92},
                arrowprops={"arrowstyle": "->", "color": "#7c3aed", "lw": 1.3},
            )
            ax.set_title(
                f"{b_name} ({cond_short} | {r['ground_truth']}) — PCA + Persistence Lead={r['v3_h_lead_min']}m vs. RMS={r['rms_lead_min']}m",
                fontweight="bold",
            )
        elif b_name == "Bearing3_1":
            ax.set_title(
                f"{b_name} ({cond_short} | {r['ground_truth']}) — PCA Drift Onset #{r['v3_h_first']} | RMS #{r['rms_first']} (BPFO #2393)",
                fontweight="bold",
            )
        else:
            ax.set_title(
                f"{b_name} ({cond_short} | {r['ground_truth']}) — PCA + Persistence Lead={r['v3_h_lead_min']}m vs. RMS={r['rms_lead_min']}m",
                fontweight="bold",
            )
        ax.grid(alpha=0.25)

        ax_r = ax.twinx()
        ax_r.plot(snaps, ex["rms"], color="#f97316", alpha=0.55, linewidth=1.3, label="Raw RMS (g)")
        ax_r.set_ylabel("RMS (g)", color="#c2410c")
        if ax is axes[0]:
            ax.legend(loc="upper left", fontsize=8, ncol=3)
            ax_r.legend(loc="upper right", fontsize=8)
        else:
            ax.legend(loc="upper left", fontsize=7.5, ncol=3)
            ax_r.legend(loc="upper right", fontsize=7.5)
    axes[-1].set_xlabel("Time / Snapshot Index (min)")
    fig.suptitle(
        "Representative Bearing Lifecycles: Raw RMS vs. PCA T² & Q-Residual Control Limits (PCA + Persistence)",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.savefig(OUT_DIR / "lifecycle_representative.png", dpi=160)
    plt.close(fig)


def replot_lifecycle_only() -> None:
    """Regenerate lifecycle_representative.png quickly using saved summary rows."""
    summary_path = OUT_DIR / "phase3_15bearing_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows_by_name = {r["bearing"]: r for r in summary["bearings"]}
    base_cfg = pipeline_runner.load_config()
    targets = [("35Hz12kN", "Bearing1_4"), ("37.5Hz11kN", "Bearing2_5"), ("40Hz10kN", "Bearing3_1")]
    lifecycle_examples = {}
    for folder, b_name in targets:
        r = rows_by_name[b_name]
        cfg = pipeline_runner.get_condition_config(base_cfg, condition_key=folder, machine_id=f"XJTU_{folder}")
        h_sigs = load_bearing_axis(DATASET_DIR / folder / b_name, 0)
        n_base = int(r["n_baseline"])
        gate_l1 = SensorHealthGate.from_config(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            funnel = ScadaAnomalyFunnel(
                sample_rate=cfg["sample_rate"],
                rpm=cfg["rpm"],
                resonance_band=cfg["resonance_band"],
                model_path=str(Path(tmp) / "pca.pkl"),
            )
            funnel.authorize_manual_training([s for _, s in h_sigs[:n_base]])
            snaps, rms_vals, t2_vals, q_vals = [], [], [], []
            for idx, (_, sig) in enumerate(h_sigs, start=1):
                ok, _ = gate_l1.validate_signal(sig)
                if not ok:
                    continue
                sc = funnel.score_frame(sig)
                snaps.append(idx)
                rms_vals.append(float(sc["features"][0]))
                t2_vals.append(float(sc["t2_norm"]))
                q_vals.append(float(sc["q_norm"]))
        lifecycle_examples[b_name] = {
            "row": r,
            "snapshots": snaps,
            "rms": rms_vals,
            "t2_norm": t2_vals,
            "q_norm": q_vals,
        }
    plot_lifecycle_representative(lifecycle_examples)
    print(f"Regenerated {OUT_DIR / 'lifecycle_representative.png'}")


def plot_summary_15bearings_leads(all_rows: list[dict]) -> None:
    """Visual 3 (Figure 8): Complete 15-bearing lead-time summary across Conditions 1-3."""
    fig, ax = plt.subplots(figsize=(14, 6.2), constrained_layout=True)
    b_names = [r["bearing"] for r in all_rows]
    x = np.arange(len(b_names))
    w = 0.27
    ax.bar(x - w, [r["rms_lead_min"] for r in all_rows], width=w, color="#0284c7", label="Plain RMS (μ+3σ)")
    ax.bar(x, [r["v3_h_lead_min"] for r in all_rows], width=w, color="#dc2626", label="PCA + Persistence (Horizontal)")
    ax.bar(x + w, [r["v3_dual_lead_min"] for r in all_rows], width=w, color="#10b981", label="PCA + Persistence (Dual-Axis OR)")
    ax.set_xticks(x)
    ax.set_xticklabels(b_names, rotation=35, ha="right")
    ax.set_ylabel("Confirmed Lead Time Before EOL (min)")
    ax.set_title("Full 15-Bearing Detection Lead Time Across XJTU-SY Conditions 1, 2, and 3", fontweight="bold")
    ax.axvline(4.5, color="#94a3b8", linestyle="--", linewidth=1)
    ax.axvline(9.5, color="#94a3b8", linestyle="--", linewidth=1)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.savefig(OUT_DIR / "summary_15bearings_leads.png", dpi=160)
    plt.close(fig)


def replot_summary_leads_only() -> None:
    """Regenerate summary_15bearings_leads.png quickly from saved summary JSON."""
    summary_path = OUT_DIR / "phase3_15bearing_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    plot_summary_15bearings_leads(summary["bearings"])
    print(f"Regenerated {OUT_DIR / 'summary_15bearings_leads.png'}")


if __name__ == "__main__":
    if "--replot-lifecycle" in sys.argv:
        replot_lifecycle_only()
    elif "--replot-leads" in sys.argv:
        replot_summary_leads_only()
    else:
        main()

"""
Apples-to-Apples Benchmark: Retrospective Per-Condition Presets vs. Zero-Leakage Deployable Mode.

Evaluates all 15 XJTU-SY bearings (Conditions 1, 2, and 3) on Horizontal_vibration_signals
using band_mode="causal_auto":
  - Layer 2: Universal Nyquist-safe HF band [2000, 12400] Hz
  - Layer 4: Causal Option A selector across [2000, 6000], [4000, 8000], [8000, 12400] Hz
             using band-matched healthy baseline medians from the initial 15% window only.

Compares directly against saved retrospective V3-H metrics in:
  benchmarks/phase3_results/phase3_15bearing_summary.json
"""

import gc
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EDGE_DIR = PROJECT_ROOT / "edge_pipeline"
DATASET_DIR = PROJECT_ROOT / "Dataset" / "XJTU-SY"
PHASE3_DIR = PROJECT_ROOT / "benchmarks" / "phase3_results"
RETRO_SUMMARY_PATH = PHASE3_DIR / "phase3_15bearing_summary.json"

if str(EDGE_DIR) not in sys.path:
    sys.path.insert(0, str(EDGE_DIR))

from data_ingestion import natural_sort_key  # noqa: E402
import pipeline_runner  # noqa: E402

EXPECTED_FAULTS = {
    "Outer race": {"Outer_Race_BPFO"},
    "Inner race": {"Inner_Race_BPFI"},
    "Cage": {"Cage_Defect_FTF"},
    "Inner + outer": {"Outer_Race_BPFO", "Inner_Race_BPFI"},
    "Inner, ball, cage, outer": {
        "Outer_Race_BPFO",
        "Inner_Race_BPFI",
        "Cage_Defect_FTF",
        "Rolling_Element_BSF",
    },
}


def load_horizontal_signals(bearing_dir: Path) -> list[tuple[str, np.ndarray]]:
    """Load Horizontal_vibration_signals (column 0) in natural filename order."""
    files = sorted(
        [p for p in bearing_dir.iterdir() if p.suffix.lower() == ".csv"],
        key=lambda p: natural_sort_key(p.name),
    )
    sigs: list[tuple[str, np.ndarray]] = []
    for p in files:
        arr = pd.read_csv(p, usecols=[0], dtype=np.float64).to_numpy(dtype=np.float64)
        sigs.append((p.name, arr[:, 0].copy()))
    return sigs


def is_dominant_match(ground_truth: str, dominant_fault: str) -> bool:
    """Return True if dominant_fault belongs to the bearing's ground-truth fault class(es)."""
    return dominant_fault in EXPECTED_FAULTS.get(ground_truth, set())


def format_band(band: list[int] | None) -> str:
    if not band or len(band) != 2:
        return "None"
    return f"[{band[0]}, {band[1]}] Hz"


def main() -> None:
    if not RETRO_SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Missing retrospective summary: {RETRO_SUMMARY_PATH}")

    retro_data = json.loads(RETRO_SUMMARY_PATH.read_text(encoding="utf-8"))
    retro_rows = retro_data["bearings"]
    base_cfg = pipeline_runner.load_config()

    rows: list[dict] = []
    total_cpu_infer_s = 0.0
    total_frames = 0

    for retro in retro_rows:
        folder = retro["folder"]
        b_name = retro["bearing"]
        rpm = float(retro["rpm"])
        n_total = int(retro["n_total"])
        n_base = int(retro["n_baseline"])
        gt = retro["ground_truth"]

        # Zero-leakage config: per-condition RPM only, NO retrospective resonance band lookup
        zl_cfg = pipeline_runner.get_condition_config(
            base_cfg,
            rpm=rpm,
            machine_id=f"ZL_{folder}_{b_name}",
            band_mode="causal_auto",
        )

        h_sigs = load_horizontal_signals(DATASET_DIR / folder / b_name)
        assert len(h_sigs) == n_total, f"Expected {n_total} files for {b_name}, got {len(h_sigs)}"

        orig_paths = (
            pipeline_runner.MODELS_DIR,
            pipeline_runner.MODEL_PATH,
            pipeline_runner.BASELINE_META_PATH,
        )
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_p = Path(tmp)
                pipeline_runner.MODELS_DIR = tmp_p
                pipeline_runner.MODEL_PATH = tmp_p / "pca_baseline.pkl"
                pipeline_runner.BASELINE_META_PATH = tmp_p / "baseline_meta.json"

                t0 = time.perf_counter()
                meta = pipeline_runner.train_baseline(h_sigs[:n_base], zl_cfg)
                res = pipeline_runner.run_inference(h_sigs, zl_cfg)
                cpu_s = time.perf_counter() - t0
        finally:
            (
                pipeline_runner.MODELS_DIR,
                pipeline_runner.MODEL_PATH,
                pipeline_runner.BASELINE_META_PATH,
            ) = orig_paths

        total_cpu_infer_s += cpu_s
        total_frames += n_total

        recs = res["records"]
        valid_h = [r for r in recs if r["sensor_valid"]]
        zl_far = sum(1 for r in recs[:n_base] if r["is_confirmed"]) / n_base * 100.0
        zl_first = next((r["snapshot"] for r in recs if r["snapshot"] > n_base and r["is_confirmed"]), None)
        zl_lead = (n_total - zl_first) if zl_first else 0

        penult = valid_h[-2] if len(valid_h) >= 2 else valid_h[-1]
        zl_dom = penult["dominant_fault"]
        zl_sec = penult["secondary_active_faults"]
        zl_band = penult.get("selected_resonance_band")
        zl_band_growths = penult.get("candidate_band_growths", {})
        zl_zero_sat = sum(1 for r in valid_h if r["health_score"] == 0.0)

        retro_lead = int(retro["v3_h_lead_min"])
        lead_delta = zl_lead - retro_lead
        retro_dom = retro["late_dominant_fault"]
        retro_sec = retro["late_secondary_faults"]
        retro_match = is_dominant_match(gt, retro_dom)
        zl_match = is_dominant_match(gt, zl_dom)

        cond_short = retro["condition"].split("(")[0].strip()
        row = {
            "bearing": b_name,
            "folder": folder,
            "condition_short": cond_short,
            "rpm": rpm,
            "ground_truth": gt,
            "n_total": n_total,
            "n_baseline": n_base,
            "l2_universal_band": meta["resonance_band"],
            "retro_band": retro["resonance_band"],
            "zl_selected_band_penult": zl_band,
            "zl_candidate_band_growths_penult": {k: round(v, 3) for k, v in zl_band_growths.items()},
            "retro_lead_min": retro_lead,
            "zl_first_alarm": zl_first,
            "zl_lead_min": zl_lead,
            "lead_delta_min": lead_delta,
            "retro_in_sample_far_pct": float(retro["in_sample_far_h_pct"]),
            "zl_in_sample_far_pct": round(zl_far, 2),
            "retro_late_fault": retro_dom,
            "retro_secondary_faults": retro_sec,
            "retro_match": retro_match,
            "zl_late_fault": zl_dom,
            "zl_secondary_faults": zl_sec,
            "zl_match": zl_match,
            "zl_hi_zero_sat_frames": zl_zero_sat,
            "zl_final_hi_pct": valid_h[-1]["health_score"],
            "cpu_sec": round(cpu_s, 3),
            "ms_per_frame": round((cpu_s / n_total) * 1000.0, 2),
        }
        rows.append(row)
        print(
            f"{b_name:10s} ({cond_short}) | Retro={retro_lead:4d}m | ZL={zl_lead:4d}m ({lead_delta:+5d}m) | "
            f"FAR={zl_far:4.1f}% | Band={format_band(zl_band)} | Dom={zl_dom} (match={zl_match})",
            flush=True,
        )

        del h_sigs, res, recs, valid_h
        gc.collect()

    retro_matches = sum(1 for r in rows if r["retro_match"])
    zl_matches = sum(1 for r in rows if r["zl_match"])
    deltas = [r["lead_delta_min"] for r in rows]
    total_zero_sat = sum(r["zl_hi_zero_sat_frames"] for r in rows)
    mean_ms = (total_cpu_infer_s / total_frames) * 1000.0

    retro_mismatches = [r for r in rows if not r["retro_match"]]
    zl_mismatches = [r for r in rows if not r["zl_match"]]

    summary = {
        "total_snapshots": total_frames,
        "total_cpu_sec": round(total_cpu_infer_s, 3),
        "mean_ms_per_frame": round(mean_ms, 2),
        "retro_dominant_matches": retro_matches,
        "zl_dominant_matches": zl_matches,
        "lead_delta_mean_min": round(float(np.mean(deltas)), 2),
        "lead_delta_median_min": round(float(np.median(deltas)), 2),
        "lead_delta_min_min": int(min(deltas)),
        "lead_delta_max_min": int(max(deltas)),
        "zl_total_zero_sat_frames": total_zero_sat,
        "retro_mismatches": [
            {
                "bearing": r["bearing"],
                "ground_truth": r["ground_truth"],
                "dominant": r["retro_late_fault"],
                "secondary": r["retro_secondary_faults"],
            }
            for r in retro_mismatches
        ],
        "zl_mismatches": [
            {
                "bearing": r["bearing"],
                "ground_truth": r["ground_truth"],
                "dominant": r["zl_late_fault"],
                "secondary": r["zl_secondary_faults"],
                "selected_band": r["zl_selected_band_penult"],
            }
            for r in zl_mismatches
        ],
    }

    payload = {"summary": summary, "bearings": rows}
    (PHASE3_DIR / "zero_leakage_comparison.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# Zero-Leakage Deployable Mode vs. Retrospective Per-Condition Upper Bound (15 Bearings)",
        "",
        "**Retrospective Mode:** Fixed per-condition carrier bands (`Cond 1: [8000, 12400] Hz`, `Cond 2: [4000, 8000] Hz`, `Cond 3: [2000, 6000] Hz`) from `benchmarks/phase3_results/phase3_15bearing_summary.json`.",
        "**Zero-Leakage Mode (`band_mode=\"causal_auto\"`):** Universal Layer 2 HF band `[2000, 12400] Hz` + Causal Layer 4 Option A selector across `[2000, 6000]`, `[4000, 8000]`, `[8000, 12400] Hz` using band-matched healthy medians from the initial `15%` baseline window only (`Horizontal_vibration_signals`).",
        "",
        "| Bearing (Cond) | Ground Truth | Retro Band vs. Causal Band (`#N-1`) | Retro V3-H Lead | Zero-Leak V3-H Lead | Lead Delta | In-Sample L3 FAR (Retro vs. ZL) | Retro Late Fault (`#N-1`) & Match | Zero-Leak Late Fault (`#N-1`) & Match |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |",
    ]
    for r in rows:
        retro_m_str = "Yes" if r["retro_match"] else "No"
        zl_m_str = "Yes" if r["zl_match"] else "No"
        md_lines.append(
            f"| `{r['bearing']}` ({r['condition_short']}) | {r['ground_truth']} | "
            f"`{r['retro_band']}` vs. `{r['zl_selected_band_penult']}` | "
            f"{r['retro_lead_min']}m | {r['zl_lead_min']}m | **{r['lead_delta_min']:+d}m** | "
            f"{r['retro_in_sample_far_pct']:.1f}% vs. {r['zl_in_sample_far_pct']:.1f}% | "
            f"`{r['retro_late_fault']}` ({retro_m_str}) | `{r['zl_late_fault']}` ({zl_m_str}) |"
        )

    md_lines.extend(
        [
            "",
            "## Aggregate Summary",
            "",
            f"- **Layer 4 Dominant-Fault Agreement (`#N-1`):** Retrospective: **{retro_matches}/15** vs. Zero-Leakage (`causal_auto`): **{zl_matches}/15**.",
            "  - *Retrospective partial mismatches (3):* "
            + ", ".join(
                f"`{m['bearing']}` (truth `{m['ground_truth']}` -> dominant `{m['dominant']}`, secondary `{m['secondary']}`)"
                for m in summary["retro_mismatches"]
            )
            + ".",
            "  - *Zero-Leakage mismatches ("
            + str(len(zl_mismatches))
            + "):* "
            + (
                ", ".join(
                    f"`{m['bearing']}` (truth `{m['ground_truth']}` -> dominant `{m['dominant']}`, secondary `{m['secondary']}`, band `{m['selected_band']}`)"
                    for m in summary["zl_mismatches"]
                )
                if zl_mismatches
                else "None"
            )
            + ".",
            f"- **Lead-Time Delta (`Zero-Leakage − Retrospective`):** Mean = **{summary['lead_delta_mean_min']:+.2f} min**, Median = **{summary['lead_delta_median_min']:+.2f} min**, Range = **[{summary['lead_delta_min_min']:+d}, {summary['lead_delta_max_min']:+d}] min**.",
            f"- **HI Floor Clipping (`0.0%` frames):** **{total_zero_sat} / {total_frames}** across all 15 runs.",
            f"- **Measured CPU Compute (`causal_auto`, train + inference excluding CSV disk read):** **{total_cpu_infer_s:.2f}s** total across `{total_frames}` snapshots (**{mean_ms:.2f} ms/frame**).",
        ]
    )

    (PHASE3_DIR / "zero_leakage_comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved {PHASE3_DIR / 'zero_leakage_comparison.json'} and .md")
    print(
        f"Summary: Retro={retro_matches}/15 | ZL={zl_matches}/15 | "
        f"Delta mean={summary['lead_delta_mean_min']:+.2f}m median={summary['lead_delta_median_min']:+.2f}m | "
        f"ZeroSat={total_zero_sat}/{total_frames} | CPU={mean_ms:.2f} ms/frame"
    )


if __name__ == "__main__":
    main()

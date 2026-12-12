"""Phase 1.3: Parseval sub-band RMS growth across XJTU-SY Conditions 1, 2, and 3 (all 15 bearings)."""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EDGE_DIR = PROJECT_ROOT / "edge_pipeline"
DATASET_DIR = PROJECT_ROOT / "Dataset" / "XJTU-SY"
OUT_DIR = PROJECT_ROOT / "benchmarks" / "phase1_results"

if str(EDGE_DIR) not in sys.path:
    sys.path.insert(0, str(EDGE_DIR))

from data_ingestion import natural_sort_key  # noqa: E402
from kinematic_dsp import KinematicPhysicsEngine  # noqa: E402

FS = 25600
SUB_BANDS = [
    ("0-2k", 0, 2000),
    ("2-4k", 2000, 4000),
    ("4-6k", 4000, 6000),
    ("6-8k", 6000, 8000),
    ("8-10k", 8000, 10000),
    ("10-12.8k", 10000, 12800),
    ("8-12.4k", 8000, 12400),
    ("6-12.4k", 6000, 12400),
]

CONDITIONS = [
    ("Condition 1 (2100 RPM / 12 kN)", "35Hz12kN", 2100, ["Bearing1_1", "Bearing1_2", "Bearing1_3", "Bearing1_4", "Bearing1_5"]),
    ("Condition 2 (2250 RPM / 11 kN)", "37.5Hz11kN", 2250, ["Bearing2_1", "Bearing2_2", "Bearing2_3", "Bearing2_4", "Bearing2_5"]),
    ("Condition 3 (2400 RPM / 10 kN)", "40Hz10kN", 2400, ["Bearing3_1", "Bearing3_2", "Bearing3_3", "Bearing3_4", "Bearing3_5"]),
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


def compute_subband_rms(sig: np.ndarray) -> dict[str, float]:
    xf, yf = KinematicPhysicsEngine._normalized_rfft(sig, FS)
    out = {}
    for name, lo, hi in SUB_BANDS:
        mask = (xf >= lo) & (xf <= hi)
        out[name] = float(np.sqrt(0.5 * np.sum(yf[mask] ** 2))) if np.any(mask) else 0.0
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for cond_label, folder, rpm, bearings in CONDITIONS:
        print(f"\n=== {cond_label} ({folder}) ===")
        for b in bearings:
            b_dir = DATASET_DIR / folder / b
            files = sorted([p for p in b_dir.iterdir() if p.suffix.lower() == ".csv"], key=lambda p: natural_sort_key(p.name))
            n = len(files)
            n_base = max(8, int(0.15 * n))
            # Read only baseline (0..n_base) and last 5 snapshots (-5..n) for fast Table 2 sub-band growth!
            base_files = files[:n_base]
            late_files = files[-5:]

            base_vals = {name: [] for name, _, _ in SUB_BANDS}
            for p in base_files:
                sig = pd.read_csv(p, usecols=[0]).to_numpy(dtype=np.float64).ravel()
                res = compute_subband_rms(sig)
                for k, v in res.items():
                    base_vals[k].append(v)

            late_vals = {name: [] for name, _, _ in SUB_BANDS}
            for p in late_files:
                sig = pd.read_csv(p, usecols=[0]).to_numpy(dtype=np.float64).ravel()
                res = compute_subband_rms(sig)
                for k, v in res.items():
                    late_vals[k].append(v)

            growth = {}
            for name, _, _ in SUB_BANDS:
                bm = max(float(np.median(base_vals[name])), 1e-12)
                lm = float(np.median(late_vals[name]))
                growth[name] = round(lm / bm, 2)

            # Identify top disjoint 2kHz sub-band (>= 2kHz carrier)
            hf_subbands = ["2-4k", "4-6k", "6-8k", "8-10k", "10-12.8k"]
            top_hf = max(hf_subbands, key=lambda k: growth[k])
            row = {
                "condition": cond_label,
                "folder": folder,
                "rpm": rpm,
                "bearing": b,
                "ground_truth": GROUND_TRUTH[b],
                "n_files": n,
                "n_base": n_base,
                "growth": growth,
                "top_hf_2k_subband": top_hf,
            }
            all_rows.append(row)
            print(f"  {b} ({GROUND_TRUTH[b]:24s}) n={n:4d}: {growth} | top_hf={top_hf}")

    (OUT_DIR / "carrier_band_3conditions.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    print(f"\nSaved 3-condition carrier band report to {OUT_DIR / 'carrier_band_3conditions.json'}")


if __name__ == "__main__":
    main()

"""CLI script for Human-in-the-Loop baseline calibration from real CSV/MAT data."""

import argparse
import sys

from data_ingestion import load_files_from_directory, load_signals_from_files
from pipeline_runner import load_config, train_baseline


def main():
    parser = argparse.ArgumentParser(
        description="Calibrate healthy baseline PCA (T^2/Q) model from real .csv/.mat vibration data."
    )
    parser.add_argument(
        "data_dir",
        help="Directory containing healthy baseline .csv or .mat signal files.",
    )
    parser.add_argument(
        "--channel",
        default=None,
        help="Optional CSV column name or MAT variable key to extract.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip interactive HITL confirmation prompt.",
    )
    args = parser.parse_args()

    print("=== TIER 3 HITL BASELINE CALIBRATION ===")
    try:
        config = load_config()
    except FileNotFoundError:
        print("[ERROR] config.json missing. Cannot establish machine parameters.")
        sys.exit(1)

    if not args.yes:
        confirmation = input(
            "Verify the uploaded baseline data represents healthy machine operation (Type YES to proceed): "
        )
        if confirmation.strip() != "YES":
            print("[ABORT] Calibration cancelled.")
            sys.exit(0)

    file_entries = load_files_from_directory(args.data_dir)
    if not file_entries:
        print(f"[ERROR] No .csv or .mat files found in {args.data_dir}")
        sys.exit(1)

    named_signals = load_signals_from_files(
        file_entries,
        channel=args.channel,
        chunk_size=int(config["sample_rate"]),
    )
    meta = train_baseline(named_signals, config)
    print(
        f"[SUCCESS] Baseline locked from {meta['n_blocks']} valid blocks "
        f"({len(meta['rejected_blocks'])} rejected)."
    )


if __name__ == "__main__":
    main()

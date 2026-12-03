"""CLI orchestrator running the Tier 3 edge pipeline on real CSV/MAT datasets."""

import argparse
import sys

from data_ingestion import load_files_from_directory, load_signals_from_files
from pipeline_runner import load_config, run_inference


def main():
    parser = argparse.ArgumentParser(
        description="Run Tier 3 condition monitoring inference on real .csv/.mat vibration files."
    )
    parser.add_argument(
        "data_dir",
        help="Directory containing vibration .csv or .mat files to evaluate.",
    )
    parser.add_argument(
        "--channel",
        default=None,
        help="Optional CSV column name or MAT variable key to extract.",
    )
    args = parser.parse_args()

    print("=== TIER 3 EDGE PIPELINE INITIALIZED ===")
    try:
        config = load_config()
    except FileNotFoundError:
        print("[CRITICAL] config.json not found. Halting.")
        sys.exit(1)

    file_entries = load_files_from_directory(args.data_dir)
    if not file_entries:
        print(f"[CRITICAL] No .csv or .mat files found in {args.data_dir}")
        sys.exit(1)

    named_signals = load_signals_from_files(
        file_entries,
        channel=args.channel,
        chunk_size=int(config["sample_rate"]),
    )

    try:
        results = run_inference(named_signals, config)
    except RuntimeError as exc:
        print(f"\n[BOOT SEQUENCE FAILED] {exc}")
        sys.exit(1)

    print(f"[SYSTEM] Evaluated {len(results['records'])} blocks for {config['machine_id']} at {config['rpm']} RPM")
    for rec in results["records"]:
        print(f"\n--- Snapshot {rec['snapshot']}: {rec['label']} ---")
        if not rec["sensor_valid"]:
            print(f"[CRITICAL ABORT] Hardware failure: {rec['sensor_status']}")
            continue

        print(f"[HEALTH SCORE: {rec['health_score']}% | TREND: {rec['trend_status']}]")
        if not rec["is_anomalous"]:
            print("[STATUS] Machine State: NOMINAL")
        elif not rec["is_confirmed"]:
            print(
                f"[WARNING] Transient anomaly ({rec['persistence_count']}/{results['trigger_threshold']}). "
                "Awaiting persistence..."
            )
        else:
            print("[CRITICAL] Persistent Anomaly Confirmed! Physics Engine Diagnostic:")
            if any(rec["fault_flags"].values()):
                print(f"[ALARM] Kinematic Match: {rec['fault_flags']}")
            else:
                print("[STATUS] Persistent Anomaly lacks kinematic match.")


if __name__ == "__main__":
    main()

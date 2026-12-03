"""Bridge module connecting the lean Decision-Support Dashboard to edge_pipeline."""

from pathlib import Path
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EDGE_PIPELINE_DIR = PROJECT_ROOT / "edge_pipeline"
DEFAULT_DATASET_DIR = PROJECT_ROOT / "Dataset" / "XJTU-SY"

if str(EDGE_PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(EDGE_PIPELINE_DIR))

from data_ingestion import (  # noqa: E402
    inspect_file_sources,
    list_xjtu_sy_bearings,
    load_files_from_directory,
    load_signals_from_files,
)
from kinematic_dsp import KinematicPhysicsEngine  # noqa: E402
from pipeline_runner import (  # noqa: E402
    FEATURE_NAMES,
    compute_kinematic_frequencies,
    load_baseline_meta,
    load_config,
    run_inference,
    save_config,
    train_baseline,
)


def compute_snapshot_spectra(
    signal: np.ndarray,
    config: dict[str, Any],
    baseline_band_medians: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute raw FFT, Hilbert envelope spectrum, STFT spectrogram, and kinematic attribution."""
    engine = KinematicPhysicsEngine(
        sample_rate=int(config["sample_rate"]),
        rpm=float(config["rpm"]),
        bearing_geometry=config["bearing_geom"],
        resonance_band=config["resonance_band"],
    )
    if baseline_band_medians is not None:
        engine.baseline_band_medians = baseline_band_medians

    raw_xf, raw_yf = engine._raw_spectrum(signal)
    env_xf, env_yf = engine._envelope_spectrum(signal)
    stft_f, stft_t, stft_db = engine.compute_stft(signal)
    detailed = engine.analyze_faults_detailed(signal)

    return {
        "raw_xf": raw_xf,
        "raw_yf": raw_yf,
        "env_xf": env_xf,
        "env_yf": env_yf,
        "stft_f": stft_f,
        "stft_t": stft_t,
        "stft_db": stft_db,
        "fault_flags": detailed["fault_flags"],
        "growth_ratios": detailed["growth_ratios"],
        "dominant_fault": detailed["dominant_fault"],
        "kinematics": {
            "1X": float(engine.harmonic_1x),
            "2X": float(engine.harmonic_2x),
            "3X": float(engine.harmonic_3x),
            "FTF": float(engine.ftf),
            "BPFO": float(engine.bpfo),
            "BPFI": float(engine.bpfi),
            "BSF": float(engine.bsf),
        },
    }


def run_xjtu_sy_bearing(
    bearing_dir: Path,
    config: dict[str, Any],
    channel: str = "Horizontal_vibration_signals",
    baseline_pct: int = 15,
) -> dict[str, Any]:
    """Load an XJTU-SY run-to-failure bearing, calibrate on first baseline_pct%, and infer all frames."""
    file_entries = load_files_from_directory(bearing_dir)
    named_signals = load_signals_from_files(file_entries, channel=channel)
    n_base = max(8, int((baseline_pct / 100.0) * len(named_signals)))
    train_baseline(named_signals[:n_base], config)
    results = run_inference(named_signals, config)
    results["run_source"] = f"{bearing_dir.parent.name}/{bearing_dir.name} ({channel}, {baseline_pct}% baseline)"
    return results


__all__ = [
    "DEFAULT_DATASET_DIR",
    "FEATURE_NAMES",
    "compute_kinematic_frequencies",
    "compute_snapshot_spectra",
    "inspect_file_sources",
    "list_xjtu_sy_bearings",
    "load_baseline_meta",
    "load_config",
    "load_signals_from_files",
    "run_inference",
    "run_xjtu_sy_bearing",
    "save_config",
    "train_baseline",
]

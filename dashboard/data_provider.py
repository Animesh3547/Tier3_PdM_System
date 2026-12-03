"""Bridge module connecting the Streamlit dashboard to the edge_pipeline."""

from pathlib import Path
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EDGE_PIPELINE_DIR = PROJECT_ROOT / "edge_pipeline"

if str(EDGE_PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(EDGE_PIPELINE_DIR))

from data_ingestion import inspect_file_sources, load_signals_from_files  # noqa: E402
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
) -> dict[str, Any]:
    """Compute raw FFT, Hilbert envelope spectrum, and kinematic flags for one signal."""
    engine = KinematicPhysicsEngine(
        sample_rate=int(config["sample_rate"]),
        rpm=float(config["rpm"]),
        bearing_geometry=config["bearing_geom"],
        resonance_band=config["resonance_band"],
    )
    raw_xf, raw_yf = engine._raw_spectrum(signal)
    env_xf, env_yf = engine._envelope_spectrum(signal)
    fault_flags = engine.analyze_faults(signal)

    return {
        "raw_xf": raw_xf,
        "raw_yf": raw_yf,
        "env_xf": env_xf,
        "env_yf": env_yf,
        "fault_flags": fault_flags,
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


__all__ = [
    "FEATURE_NAMES",
    "compute_kinematic_frequencies",
    "compute_snapshot_spectra",
    "inspect_file_sources",
    "load_baseline_meta",
    "load_config",
    "load_signals_from_files",
    "run_inference",
    "save_config",
    "train_baseline",
]

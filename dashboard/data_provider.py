"""Bridge module connecting the modular Decision-Support Dashboard to edge_pipeline."""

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
    get_condition_config,
    load_baseline_meta,
    load_config,
    run_dual_axis_inference,
    run_inference,
    save_config,
    train_baseline,
)

# Nominal family-wise Type I error across two independent 99% (alpha=0.01) axes: 1 - 0.99^2
DUAL_AXIS_NOMINAL_FWE_PCT = 1.99


def classify_statistical_regime(t2_norm: float, q_norm: float) -> tuple[str, str]:
    """Classify a frame's multivariate PCA regime using strictly observational wording."""
    if t2_norm <= 1.0 and q_norm <= 1.0:
        return (
            "Within 99% Envelope",
            "Both T² and Q-residual remain within calibrated 99% control limits.",
        )
    if q_norm > 1.0 and t2_norm <= 1.0:
        return (
            "Q-Dominated Correlation/Shape Shift",
            "Q-residual exceeds its 99% limit while T² remains in-bounds, indicating a broken feature correlation or waveform shape shift.",
        )
    if t2_norm > 1.0 and q_norm <= 1.0:
        return (
            "T²-Dominated Energy Surge",
            "Hotelling's T² exceeds its 99% limit while Q remains in-bounds, indicating magnitude growth along healthy feature correlations.",
        )
    stronger = "Q-residual" if q_norm >= t2_norm else "Hotelling's T²"
    return (
        "Combined T² + Q Exceedance",
        f"Both T² ({t2_norm:.2f}x) and Q ({q_norm:.2f}x) exceed 99% control limits (strongest excursion in {stronger}).",
    )


def compute_in_sample_far(records: list[dict[str, Any]], n_baseline: int) -> float:
    """Compute in-sample calibration False Alarm Rate (%) over the healthy baseline window."""
    if n_baseline <= 0 or not records:
        return 0.0
    base_slice = [r for r in records[:n_baseline] if r.get("sensor_valid", True)]
    if not base_slice:
        return 0.0
    return float(sum(1 for r in base_slice if r.get("is_confirmed")) / len(base_slice) * 100.0)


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
        "secondary_active_faults": detailed.get("secondary_active_faults", []),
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


def _select_worst_axis(hr: dict[str, Any], vr: dict[str, Any], triggered_axis: str) -> str:
    """Choose the representative axis for Dual-Axis OR frame inspection."""
    if triggered_axis == "Vertical":
        return "Vertical"
    if triggered_axis == "Horizontal":
        return "Horizontal"
    h_valid, v_valid = hr.get("sensor_valid", False), vr.get("sensor_valid", False)
    if h_valid and not v_valid:
        return "Horizontal"
    if v_valid and not h_valid:
        return "Vertical"
    if not h_valid and not v_valid:
        return "Horizontal"
    h_stat = hr.get("composite_stat") or 0.0
    v_stat = vr.get("composite_stat") or 0.0
    return "Vertical" if v_stat > h_stat else "Horizontal"


def run_xjtu_sy_bearing(
    bearing_dir: Path,
    config: dict[str, Any],
    channel: str = "Horizontal_vibration_signals",
    baseline_pct: int = 15,
) -> dict[str, Any]:
    """
    Load an XJTU-SY run-to-failure bearing, apply its condition preset via
    get_condition_config(), calibrate on the initial baseline_pct%, and run inference.
    Supports Horizontal, Vertical, and Dual-Axis OR fusion.
    """
    cond_key = bearing_dir.parent.name
    cond_config = get_condition_config(
        config,
        condition_key=cond_key,
        machine_id=f"XJTU_SY_{cond_key}_{bearing_dir.name}",
    )
    file_entries = load_files_from_directory(bearing_dir)

    if channel == "Dual-Axis OR":
        h_signals = load_signals_from_files(file_entries, channel="Horizontal_vibration_signals")
        v_signals = load_signals_from_files(file_entries, channel="Vertical_vibration_signals")
        n_base = max(8, int((baseline_pct / 100.0) * len(h_signals)))
        dual = run_dual_axis_inference(h_signals, v_signals, cond_config, n_baseline=n_base)

        h_res = dual["h_results"]
        v_res = dual["v_results"]
        unified_records: list[dict[str, Any]] = []
        unified_signals: dict[int, np.ndarray] = {}

        for hr, vr, fr in zip(h_res["records"], v_res["records"], dual["fused_records"]):
            detail_axis = _select_worst_axis(hr, vr, fr["triggered_axis"])
            chosen = hr if detail_axis == "Horizontal" else vr
            chosen_sigs = h_res["signals"] if detail_axis == "Horizontal" else v_res["signals"]

            merged = dict(chosen)
            merged["sensor_valid"] = fr["sensor_valid"]
            merged["is_anomalous"] = fr["dual_is_anomalous"]
            merged["is_confirmed"] = fr["dual_is_confirmed"]
            merged["health_score"] = (
                fr["dual_health_score"] if fr["dual_health_score"] is not None else chosen["health_score"]
            )
            merged["triggered_axis"] = fr["triggered_axis"]
            merged["active_detail_axis"] = detail_axis
            merged["h_is_confirmed"] = fr["h_is_confirmed"]
            merged["v_is_confirmed"] = fr["v_is_confirmed"]
            merged["h_health_score"] = hr["health_score"]
            merged["v_health_score"] = vr["health_score"]
            merged["h_dominant_fault"] = fr["h_dominant_fault"]
            merged["v_dominant_fault"] = fr["v_dominant_fault"]
            merged["persistence_count"] = max(hr["persistence_count"], vr["persistence_count"])
            unified_records.append(merged)
            unified_signals[hr["snapshot"]] = chosen_sigs[hr["snapshot"]]

        return {
            "config": cond_config,
            "baseline_meta": dual["h_meta"],
            "h_baseline_meta": dual["h_meta"],
            "v_baseline_meta": dual["v_meta"],
            "records": unified_records,
            "signals": unified_signals,
            "h_results": h_res,
            "v_results": v_res,
            "fused_records": dual["fused_records"],
            "kinematics": h_res["kinematics"],
            "window_size": h_res["window_size"],
            "trigger_threshold": h_res["trigger_threshold"],
            "ran_at": h_res["ran_at"],
            "axis_mode": "Dual-Axis OR",
            "condition_key": cond_key,
            "n_baseline": n_base,
            "run_source": f"{cond_key}/{bearing_dir.name} (Dual-Axis OR, {baseline_pct}% baseline)",
        }

    named_signals = load_signals_from_files(file_entries, channel=channel)
    n_base = max(8, int((baseline_pct / 100.0) * len(named_signals)))
    train_baseline(named_signals[:n_base], cond_config)
    results = run_inference(named_signals, cond_config)
    results["axis_mode"] = channel
    results["condition_key"] = cond_key
    results["n_baseline"] = n_base
    results["run_source"] = f"{cond_key}/{bearing_dir.name} ({channel}, {baseline_pct}% baseline)"
    return results


__all__ = [
    "DEFAULT_DATASET_DIR",
    "DUAL_AXIS_NOMINAL_FWE_PCT",
    "FEATURE_NAMES",
    "classify_statistical_regime",
    "compute_in_sample_far",
    "compute_kinematic_frequencies",
    "compute_snapshot_spectra",
    "get_condition_config",
    "inspect_file_sources",
    "list_xjtu_sy_bearings",
    "load_baseline_meta",
    "load_config",
    "load_signals_from_files",
    "run_dual_axis_inference",
    "run_inference",
    "run_xjtu_sy_bearing",
    "save_config",
    "train_baseline",
]

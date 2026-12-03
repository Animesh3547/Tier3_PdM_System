"""Real-data pipeline runner bridging ingestion and existing edge_pipeline layers."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np

from anomaly_funnel import ScadaAnomalyFunnel
from health_tracker import PrognosticHealthTracker
from kinematic_dsp import KinematicPhysicsEngine
from sensor_health import SensorHealthGate
from temporal_persistence_gate import AlarmPersistenceGate

EDGE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = EDGE_DIR / "config.json"
MODELS_DIR = EDGE_DIR / "models"
MODEL_PATH = MODELS_DIR / "iforest_baseline.pkl"
BASELINE_META_PATH = MODELS_DIR / "baseline_meta.json"

FEATURE_NAMES = [
    "RMS",
    "Kurtosis",
    "Crest Factor",
    "Skewness",
    "1X Amp",
    "2X Amp",
    "HF Energy",
]


def load_config(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load machine and bearing configuration from config.json."""
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_config(config: dict[str, Any], config_path: Path = CONFIG_PATH) -> None:
    """Persist machine and bearing configuration to config.json."""
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
        f.write("\n")


def compute_kinematic_frequencies(config: dict[str, Any]) -> dict[str, float]:
    """Compute theoretical shaft harmonics and bearing fault frequencies."""
    engine = KinematicPhysicsEngine(
        sample_rate=int(config["sample_rate"]),
        rpm=float(config["rpm"]),
        bearing_geometry=config["bearing_geom"],
        resonance_band=config["resonance_band"],
    )
    return {
        "1X": float(engine.harmonic_1x),
        "2X": float(engine.harmonic_2x),
        "3X": float(engine.harmonic_3x),
        "FTF": float(engine.ftf),
        "BPFO": float(engine.bpfo),
        "BPFI": float(engine.bpfi),
        "BSF": float(engine.bsf),
    }


def _build_sensor_gate(config: dict[str, Any]) -> SensorHealthGate:
    """Construct SensorHealthGate using configured or default limits."""
    min_rms = float(config.get("sensor_min_rms", 0.01))
    clip_limit = float(config.get("sensor_clip_limit", 4.95))
    return SensorHealthGate(min_rms=min_rms, max_clip_limit=clip_limit)


def train_baseline(
    named_signals: list[tuple[str, np.ndarray]],
    config: dict[str, Any],
) -> dict[str, Any]:
    """
    Validate healthy baseline signals, train IsolationForest, and persist baseline metadata.
    """
    if not named_signals:
        raise ValueError("No signals provided for baseline training.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    health_gate = _build_sensor_gate(config)
    funnel = ScadaAnomalyFunnel(
        sample_rate=int(config["sample_rate"]),
        rpm=float(config["rpm"]),
        model_path=str(MODEL_PATH),
    )

    valid_signals: list[np.ndarray] = []
    rejected: list[tuple[str, str]] = []

    for label, sig in named_signals:
        is_valid, reason = health_gate.validate_signal(sig)
        if is_valid:
            valid_signals.append(sig)
        else:
            rejected.append((label, reason))

    if not valid_signals:
        reasons = ", ".join(f"{lbl}: {rsn}" for lbl, rsn in rejected[:5])
        raise ValueError(f"All training blocks failed SensorHealthGate ({reasons}).")

    funnel.authorize_manual_training(valid_signals)

    feature_matrix = np.vstack([funnel.calculate_dsp_features(sig) for sig in valid_signals])
    baseline_mean = np.mean(feature_matrix, axis=0)
    baseline_std = np.std(feature_matrix, axis=0)

    meta = {
        "machine_id": config["machine_id"],
        "sample_rate": int(config["sample_rate"]),
        "rpm": float(config["rpm"]),
        "n_blocks": len(valid_signals),
        "rejected_blocks": [{"label": lbl, "reason": rsn} for lbl, rsn in rejected],
        "feature_names": FEATURE_NAMES,
        "baseline_mean": baseline_mean.tolist(),
        "baseline_std": baseline_std.tolist(),
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(BASELINE_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return meta


def load_baseline_meta() -> dict[str, Any] | None:
    """Return persisted baseline metadata if available and model exists."""
    if not (MODEL_PATH.exists() and BASELINE_META_PATH.exists()):
        return None
    with open(BASELINE_META_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def run_inference(
    named_signals: list[tuple[str, np.ndarray]],
    config: dict[str, Any],
) -> dict[str, Any]:
    """
    Execute the full edge pipeline over an ordered sequence of real signal blocks.
    """
    if not named_signals:
        raise ValueError("No signals provided for inference.")

    funnel = ScadaAnomalyFunnel(
        sample_rate=int(config["sample_rate"]),
        rpm=float(config["rpm"]),
        model_path=str(MODEL_PATH),
    )
    funnel.load_baseline()

    baseline_meta = load_baseline_meta()
    if baseline_meta is None:
        raise RuntimeError(
            "Baseline feature statistics (baseline_meta.json) not found. "
            "Please train the healthy baseline first."
        )

    baseline_mean = np.asarray(baseline_meta["baseline_mean"], dtype=np.float64)

    health_gate = _build_sensor_gate(config)
    threshold = int(config["persistence_threshold"])
    window_size = max(5, threshold)
    persistence = AlarmPersistenceGate(window_size=window_size, trigger_threshold=threshold)
    health_tracker = PrognosticHealthTracker(history_capacity=max(50, len(named_signals)))
    health_tracker.calibrate_baseline(baseline_mean)

    physics_engine = KinematicPhysicsEngine(
        sample_rate=int(config["sample_rate"]),
        rpm=float(config["rpm"]),
        bearing_geometry=config["bearing_geom"],
        resonance_band=config["resonance_band"],
    )

    records: list[dict[str, Any]] = []
    valid_signals: dict[int, np.ndarray] = {}

    for idx, (label, raw_signal) in enumerate(named_signals, start=1):
        is_valid, sensor_status = health_gate.validate_signal(raw_signal)
        valid_signals[idx] = raw_signal

        if not is_valid:
            records.append(
                {
                    "snapshot": idx,
                    "label": label,
                    "sensor_valid": False,
                    "sensor_status": sensor_status,
                    "is_anomalous": False,
                    "persistence_count": sum(persistence.state_queue),
                    "is_confirmed": False,
                    "health_score": None,
                    "trend_status": "SENSOR_ABORT",
                    "fault_flags": {},
                    "features": {name: np.nan for name in FEATURE_NAMES},
                    "pct_change": {name: np.nan for name in FEATURE_NAMES},
                }
            )
            continue

        is_anomalous, feat_vec = funnel.monitor_stream(raw_signal)
        health_score, trend_status = health_tracker.update(feat_vec)
        is_confirmed = persistence.update_state(is_anomalous)
        fault_flags = physics_engine.analyze_faults(raw_signal) if is_confirmed else {}

        features_dict = {name: float(val) for name, val in zip(FEATURE_NAMES, feat_vec)}
        pct_change = {}
        for name, val, base in zip(FEATURE_NAMES, feat_vec, baseline_mean):
            denom = abs(float(base))
            pct_change[name] = float(((val - base) / denom) * 100.0) if denom > 1e-12 else 0.0

        records.append(
            {
                "snapshot": idx,
                "label": label,
                "sensor_valid": True,
                "sensor_status": sensor_status,
                "is_anomalous": bool(is_anomalous),
                "persistence_count": int(sum(persistence.state_queue)),
                "is_confirmed": bool(is_confirmed),
                "health_score": float(health_score),
                "trend_status": trend_status,
                "fault_flags": fault_flags,
                "features": features_dict,
                "pct_change": pct_change,
            }
        )

    return {
        "config": config,
        "baseline_meta": baseline_meta,
        "records": records,
        "signals": valid_signals,
        "kinematics": compute_kinematic_frequencies(config),
        "window_size": window_size,
        "trigger_threshold": threshold,
        "ran_at": datetime.now(timezone.utc).isoformat(),
    }

"""Real-data pipeline runner bridging ingestion and the upgraded grey-box edge_pipeline."""

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from anomaly_funnel import ScadaAnomalyFunnel, compute_pca_feature_contributions
from health_tracker import PrognosticHealthTracker
from kinematic_dsp import KinematicPhysicsEngine
from sensor_health import SensorHealthGate
from temporal_persistence_gate import AlarmPersistenceGate

EDGE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = EDGE_DIR / "config.json"
MODELS_DIR = EDGE_DIR / "models"
MODEL_PATH = MODELS_DIR / "pca_baseline.pkl"
BASELINE_META_PATH = MODELS_DIR / "baseline_meta.json"

FEATURE_NAMES = [
    "RMS",
    "Kurtosis",
    "Crest Factor",
    "Skewness",
    "1X Amp",
    "2X Amp",
    "HF Band RMS",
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
        band_mode=str(config.get("band_mode", "fixed")),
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
    """Construct SensorHealthGate aligned with config.json thresholds."""
    return SensorHealthGate.from_config(config)


def get_condition_config(
    base_config: dict[str, Any],
    rpm: float | None = None,
    resonance_band: list[int] | None = None,
    machine_id: str | None = None,
    condition_key: str | None = None,
    band_mode: str | None = None,
) -> dict[str, Any]:
    """Return a copy of base_config updated for a specific operating condition or band mode."""
    cfg = json.loads(json.dumps(base_config))
    if condition_key and condition_key in cfg.get("condition_presets", {}):
        preset = cfg["condition_presets"][condition_key]
        cfg["rpm"] = preset["rpm"]
        cfg["resonance_band"] = list(preset["resonance_band"])
    if rpm is not None:
        cfg["rpm"] = float(rpm) if rpm % 1 else int(rpm)
    if resonance_band is not None:
        cfg["resonance_band"] = [int(resonance_band[0]), int(resonance_band[1])]
    if machine_id is not None:
        cfg["machine_id"] = machine_id
    if band_mode is not None:
        cfg["band_mode"] = str(band_mode)
    return cfg


def train_baseline(
    named_signals: list[tuple[str, np.ndarray]],
    config: dict[str, Any],
) -> dict[str, Any]:
    """
    Validate healthy baseline signals, fit PCA (T^2 & Q) model and kinematic
    baseline band medians, and persist metadata.
    """
    if not named_signals:
        raise ValueError("No signals provided for baseline training.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    band_mode = str(config.get("band_mode", "fixed"))
    health_gate = _build_sensor_gate(config)
    funnel = ScadaAnomalyFunnel(
        sample_rate=int(config["sample_rate"]),
        rpm=float(config["rpm"]),
        resonance_band=config["resonance_band"],
        model_path=str(MODEL_PATH),
        band_mode=band_mode,
    )
    physics_engine = KinematicPhysicsEngine(
        sample_rate=int(config["sample_rate"]),
        rpm=float(config["rpm"]),
        bearing_geometry=config["bearing_geom"],
        resonance_band=config["resonance_band"],
        band_mode=band_mode,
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

    pca_summary = funnel.authorize_manual_training(valid_signals)
    kin_medians = physics_engine.calibrate_baseline(valid_signals)

    feature_matrix = np.vstack([funnel.calculate_dsp_features(sig) for sig in valid_signals])
    baseline_mean = np.mean(feature_matrix, axis=0)
    baseline_std = np.std(feature_matrix, axis=0)

    meta = {
        "machine_id": config["machine_id"],
        "sample_rate": int(config["sample_rate"]),
        "rpm": float(config["rpm"]),
        "band_mode": band_mode,
        "resonance_band": list(funnel.resonance_band),
        "n_blocks": len(valid_signals),
        "rejected_blocks": [{"label": lbl, "reason": rsn} for lbl, rsn in rejected],
        "feature_names": FEATURE_NAMES,
        "baseline_mean": baseline_mean.tolist(),
        "baseline_std": baseline_std.tolist(),
        "baseline_band_medians": kin_medians,
        "baseline_candidate_rms": physics_engine.baseline_candidate_rms,
        "baseline_candidate_band_medians": physics_engine.baseline_candidate_band_medians,
        "pca_n_components": pca_summary["n_components"],
        "t2_limit": pca_summary["t2_limit"],
        "q_limit": pca_summary["q_limit"],
        "scaler_mean": pca_summary["scaler_mean"],
        "scaler_scale": pca_summary["scaler_scale"],
        "pca_mean": pca_summary["pca_mean"],
        "pca_components": pca_summary["pca_components"],
        "pca_eigenvalues": pca_summary["pca_eigenvalues"],
        "limit_diagnostics": pca_summary["limit_diagnostics"],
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
    Execute the upgraded 5-layer grey-box pipeline over an ordered sequence of real signal blocks.
    """
    if not named_signals:
        raise ValueError("No signals provided for inference.")

    band_mode = str(config.get("band_mode", "fixed"))
    funnel = ScadaAnomalyFunnel(
        sample_rate=int(config["sample_rate"]),
        rpm=float(config["rpm"]),
        resonance_band=config["resonance_band"],
        model_path=str(MODEL_PATH),
        band_mode=band_mode,
    )
    funnel.load_baseline()

    baseline_meta = load_baseline_meta()
    if baseline_meta is None:
        raise RuntimeError(
            "Baseline metadata (baseline_meta.json) not found. Train the healthy baseline first."
        )

    baseline_mean = np.asarray(baseline_meta["baseline_mean"], dtype=np.float64)

    health_gate = _build_sensor_gate(config)
    threshold = int(config["persistence_threshold"])
    window_size = max(5, threshold)
    persistence = AlarmPersistenceGate(window_size=window_size, trigger_threshold=threshold)
    health_tracker = PrognosticHealthTracker(history_capacity=max(50, len(named_signals)))

    physics_engine = KinematicPhysicsEngine(
        sample_rate=int(config["sample_rate"]),
        rpm=float(config["rpm"]),
        bearing_geometry=config["bearing_geom"],
        resonance_band=config["resonance_band"],
        band_mode=band_mode,
    )
    if "baseline_band_medians" in baseline_meta:
        physics_engine.baseline_band_medians = baseline_meta["baseline_band_medians"]
    if baseline_meta.get("baseline_candidate_rms") is not None:
        physics_engine.baseline_candidate_rms = baseline_meta["baseline_candidate_rms"]
    if baseline_meta.get("baseline_candidate_band_medians") is not None:
        physics_engine.baseline_candidate_band_medians = baseline_meta["baseline_candidate_band_medians"]

    records: list[dict[str, Any]] = []
    valid_signals: dict[int, np.ndarray] = {}

    for idx, (label, raw_signal) in enumerate(named_signals, start=1):
        is_valid, sensor_status = health_gate.validate_signal(raw_signal)
        valid_signals[idx] = raw_signal

        if not is_valid:
            persistence.reset()
            records.append(
                {
                    "snapshot": idx,
                    "label": label,
                    "sensor_valid": False,
                    "sensor_status": sensor_status,
                    "is_anomalous": False,
                    "persistence_count": 0,
                    "is_confirmed": False,
                    "health_score": None,
                    "trend_status": "SENSOR_ABORT",
                    "t2": None,
                    "t2_norm": None,
                    "q": None,
                    "q_norm": None,
                    "composite_stat": None,
                    "t2_contrib": {},
                    "q_contrib": {},
                    "t2_norm_contrib": {},
                    "q_norm_contrib": {},
                    "t2_contrib_pct": {},
                    "q_contrib_pct": {},
                    "top_t2_feature": "None",
                    "top_q_feature": "None",
                    "fault_flags": {},
                    "growth_ratios": {},
                    "dominant_fault": "None",
                    "secondary_active_faults": [],
                    "selected_resonance_band": None,
                    "candidate_band_growths": {},
                    "features": {name: np.nan for name in FEATURE_NAMES},
                    "pct_change": {name: np.nan for name in FEATURE_NAMES},
                }
            )
            continue

        scored = funnel.score_frame(raw_signal)
        feat_vec = scored["features"]
        is_anomalous = scored["is_anomalous"]
        contribs = compute_pca_feature_contributions(
            z=scored["z"],
            feature_names=FEATURE_NAMES,
            components=funnel.pca.components_,
            eigenvalues=funnel.eigenvalues_,
            t2_limit=funnel.t2_limit,
            q_limit=funnel.q_limit,
            pca_mean=funnel.pca.mean_,
        )
        health_score, trend_status = health_tracker.update_from_stat(scored["composite_stat"])
        is_confirmed = persistence.update_state(is_anomalous)

        if is_confirmed:
            kin_detail = physics_engine.analyze_faults_detailed(raw_signal)
            fault_flags = kin_detail["fault_flags"]
            growth_ratios = kin_detail["growth_ratios"]
            dominant_fault = kin_detail["dominant_fault"]
            secondary_faults = kin_detail["secondary_active_faults"]
            selected_band = kin_detail.get("selected_resonance_band", list(physics_engine.resonance_band))
            candidate_growths = kin_detail.get("candidate_band_growths", {})
        else:
            fault_flags = {}
            growth_ratios = {}
            dominant_fault = "None"
            secondary_faults = []
            selected_band = None
            candidate_growths = {}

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
                "t2": float(scored["t2"]),
                "t2_norm": float(scored["t2_norm"]),
                "q": float(scored["q"]),
                "q_norm": float(scored["q_norm"]),
                "composite_stat": float(scored["composite_stat"]),
                **contribs,
                "fault_flags": fault_flags,
                "growth_ratios": growth_ratios,
                "dominant_fault": dominant_fault,
                "secondary_active_faults": secondary_faults,
                "selected_resonance_band": selected_band,
                "candidate_band_growths": candidate_growths,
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


def run_dual_axis_inference(
    h_signals: list[tuple[str, np.ndarray]],
    v_signals: list[tuple[str, np.ndarray]],
    config: dict[str, Any],
    n_baseline: int | None = None,
) -> dict[str, Any]:
    """
    Evaluate Horizontal and Vertical axes with separate baselines and fuse via
    worst-case OR gating across Layer 3 confirmed alarms and min(HI_H, HI_V).
    """
    if len(h_signals) != len(v_signals):
        raise ValueError("Horizontal and Vertical signal sequences must have identical lengths.")
    n_base = n_baseline if n_baseline is not None else max(8, int(0.15 * len(h_signals)))

    global MODELS_DIR, MODEL_PATH, BASELINE_META_PATH
    orig_paths = (MODELS_DIR, MODEL_PATH, BASELINE_META_PATH)
    try:
        with tempfile.TemporaryDirectory() as tmp_h, tempfile.TemporaryDirectory() as tmp_v:
            MODELS_DIR = Path(tmp_h)
            MODEL_PATH = MODELS_DIR / "pca_baseline.pkl"
            BASELINE_META_PATH = MODELS_DIR / "baseline_meta.json"
            h_meta = train_baseline(h_signals[:n_base], config)
            h_res = run_inference(h_signals, config)

            MODELS_DIR = Path(tmp_v)
            MODEL_PATH = MODELS_DIR / "pca_baseline.pkl"
            BASELINE_META_PATH = MODELS_DIR / "baseline_meta.json"
            v_meta = train_baseline(v_signals[:n_base], config)
            v_res = run_inference(v_signals, config)
    finally:
        MODELS_DIR, MODEL_PATH, BASELINE_META_PATH = orig_paths

    fused_records: list[dict[str, Any]] = []
    for hr, vr in zip(h_res["records"], v_res["records"]):
        h_valid, v_valid = hr["sensor_valid"], vr["sensor_valid"]
        both_valid = h_valid and v_valid
        h_hi = hr["health_score"] if hr["health_score"] is not None else 100.0
        v_hi = vr["health_score"] if vr["health_score"] is not None else 100.0

        triggered_axis = "None"
        if hr["is_confirmed"] and vr["is_confirmed"]:
            triggered_axis = "Both"
        elif hr["is_confirmed"]:
            triggered_axis = "Horizontal"
        elif vr["is_confirmed"]:
            triggered_axis = "Vertical"

        fused_records.append(
            {
                "snapshot": hr["snapshot"],
                "label": hr["label"],
                "sensor_valid": bool(h_valid or v_valid),
                "h_is_anomalous": hr["is_anomalous"],
                "v_is_anomalous": vr["is_anomalous"],
                "dual_is_anomalous": bool(hr["is_anomalous"] or vr["is_anomalous"]),
                "h_is_confirmed": hr["is_confirmed"],
                "v_is_confirmed": vr["is_confirmed"],
                "dual_is_confirmed": bool(hr["is_confirmed"] or vr["is_confirmed"]),
                "triggered_axis": triggered_axis,
                "dual_health_score": round(min(h_hi, v_hi), 1) if both_valid else None,
                "h_dominant_fault": hr["dominant_fault"],
                "v_dominant_fault": vr["dominant_fault"],
            }
        )

    return {
        "n_baseline": n_base,
        "h_meta": h_meta,
        "v_meta": v_meta,
        "h_results": h_res,
        "v_results": v_res,
        "fused_records": fused_records,
    }

"""Phase 1.1 pytest sanity suite covering Layers 1, 2, 3, 4, and 5."""

from pathlib import Path
import sys
import tempfile

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EDGE_DIR = PROJECT_ROOT / "edge_pipeline"
if str(EDGE_DIR) not in sys.path:
    sys.path.insert(0, str(EDGE_DIR))

from anomaly_funnel import ScadaAnomalyFunnel, compute_pca_feature_contributions  # noqa: E402
from health_tracker import PrognosticHealthTracker  # noqa: E402
from kinematic_dsp import KinematicPhysicsEngine  # noqa: E402
import pipeline_runner  # noqa: E402
from sensor_health import SensorHealthGate  # noqa: E402
from temporal_persistence_gate import AlarmPersistenceGate  # noqa: E402


def test_layer1_sensor_health_gate_and_config_alignment():
    cfg = pipeline_runner.load_config()
    gate_default = SensorHealthGate()
    gate_cfg = SensorHealthGate.from_config(cfg)

    assert gate_default.max_clip_limit == float(cfg["sensor_clip_limit"])
    assert gate_cfg.max_clip_limit == float(cfg["sensor_clip_limit"])

    assert gate_cfg.validate_signal(np.array([])) == (False, "SENSOR_INVALID_OR_NAN")
    assert gate_cfg.validate_signal(np.array([0.1, np.nan, 0.2])) == (False, "SENSOR_INVALID_OR_NAN")
    assert gate_cfg.validate_signal(np.array([0.1, np.inf, 0.2])) == (False, "SENSOR_INVALID_OR_NAN")
    assert gate_cfg.validate_signal(np.zeros(256)) == (False, "SENSOR_DEAD_OR_UNGLUED")
    assert gate_cfg.validate_signal(np.full(256, 3.5)) == (False, "SENSOR_FLATLINE")

    rng = np.random.default_rng(7)
    clipped = rng.normal(0.0, 1.0, 1000)
    clipped[:60] = 55.0  # >5% above 50.0 g
    assert gate_cfg.validate_signal(clipped) == (False, "SENSOR_CLIPPING")

    healthy = rng.normal(0.0, 1.0, 1000)
    assert gate_cfg.validate_signal(healthy) == (True, "SENSOR_HEALTHY")


def test_layer2_deterministic_pca_and_contributions():
    rng = np.random.default_rng(42)
    baseline = [rng.normal(0.0, 1.0, 25600) for _ in range(12)]
    test_sig = rng.normal(0.0, 2.5, 25600)

    with tempfile.TemporaryDirectory() as tmp:
        f1 = ScadaAnomalyFunnel(model_path=str(Path(tmp) / "m1.pkl"))
        f2 = ScadaAnomalyFunnel(model_path=str(Path(tmp) / "m2.pkl"))
        f1.authorize_manual_training(baseline)
        f2.authorize_manual_training(baseline)

        s1 = f1.score_frame(test_sig)
        s2 = f2.score_frame(test_sig)

        assert np.isclose(s1["t2_norm"], s2["t2_norm"], atol=1e-12)
        assert np.isclose(s1["q_norm"], s2["q_norm"], atol=1e-12)
        assert s1["is_anomalous"] == s2["is_anomalous"]

        contrib = compute_pca_feature_contributions(
            z=s1["z"],
            feature_names=pipeline_runner.FEATURE_NAMES,
            components=f1.pca.components_,
            eigenvalues=f1.eigenvalues_,
            t2_limit=f1.t2_limit,
            q_limit=f1.q_limit,
            pca_mean=f1.pca.mean_,
        )
        assert abs(sum(contrib["t2_norm_contrib"].values()) - s1["t2_norm"]) < 1e-9
        assert abs(sum(contrib["q_norm_contrib"].values()) - s1["q_norm"]) < 1e-9


def test_layer3_persistence_hysteresis_and_reset():
    gate = AlarmPersistenceGate(window_size=5, trigger_threshold=3, clear_threshold=1)

    assert gate.update_state(True) is False
    assert gate.update_state(True) is False
    assert gate.update_state(True) is True   # Cold-start latch at 3rd anomaly
    assert gate.update_state(False) is True  # Queue [1,1,1,0] -> sum=3
    assert gate.update_state(False) is True  # Queue [1,1,1,0,0] -> sum=3
    assert gate.update_state(False) is True  # Queue [1,1,0,0,0] -> sum=2 > clear_threshold(1)
    assert gate.update_state(False) is False # Queue [1,0,0,0,0] -> sum=1 <= clear_threshold(1)

    gate.update_state(True)
    gate.reset()
    assert len(gate.state_queue) == 0
    assert gate.alarm_active is False


def test_layer4_slip_tolerance_and_secondary_faults():
    cfg = pipeline_runner.load_config()
    eng = KinematicPhysicsEngine(
        sample_rate=cfg["sample_rate"],
        rpm=cfg["rpm"],
        bearing_geometry=cfg["bearing_geom"],
        resonance_band=cfg["resonance_band"],
    )
    rng = np.random.default_rng(11)
    baseline = [rng.normal(0.0, 0.5, cfg["sample_rate"]) for _ in range(8)]
    eng.calibrate_baseline(baseline, slip_tol_pct=0.02)
    det = eng.analyze_faults_detailed(baseline[0], slip_tol_pct=0.02)
    assert "secondary_active_faults" in det
    assert isinstance(det["secondary_active_faults"], list)


def test_layer4_zero_frequency_window_overlap_all_conditions():
    cfg = pipeline_runner.load_config()
    bearing_keys = ["Outer_Race_BPFO", "Inner_Race_BPFI", "Cage_Defect_FTF", "Rolling_Element_BSF"]
    for rpm in (2100, 2250, 2400):
        eng = KinematicPhysicsEngine(
            sample_rate=cfg["sample_rate"],
            rpm=rpm,
            bearing_geometry=cfg["bearing_geom"],
            resonance_band=cfg["resonance_band"],
        )
        wins = eng.get_fault_frequency_windows(tolerance_hz=2.5, slip_tol_pct=0.02, max_tol_hz=3.5)
        for i, c1 in enumerate(bearing_keys):
            for c2 in bearing_keys[i + 1 :]:
                for f1, w1 in wins[c1]:
                    for f2, w2 in wins[c2]:
                        # Intervals [f1-w1, f1+w1] and [f2-w2, f2+w2] must be strictly disjoint
                        assert abs(f1 - f2) > (w1 + w2), f"Overlap at {rpm} RPM: {c1}({f1}±{w1}) vs {c2}({f2}±{w2})"


def test_layer5_health_indicator_bounds_and_monotonicity():
    tracker = PrognosticHealthTracker(history_capacity=50, ewma_alpha=1.0, decay_rate=0.35)
    scores = []
    for stat in (0.0, 0.5, 1.0, 5.0, 50.0, 1e6):
        hi, _ = tracker.update_from_stat(stat)
        assert 0.0 <= hi <= 100.0
        scores.append(hi)
    assert scores[0] == 100.0
    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))

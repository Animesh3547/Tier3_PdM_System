"""Dashboard workflow, data_provider helper, and terminology verification tests."""

import io
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"
EDGE_DIR = PROJECT_ROOT / "edge_pipeline"

for p in (str(DASHBOARD_DIR), str(EDGE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import data_provider  # noqa: E402
import pipeline_runner  # noqa: E402


def _make_csv_bytes(signal: np.ndarray, col_name: str = "Horizontal_vibration_signals") -> bytes:
    buf = io.StringIO()
    pd.DataFrame({col_name: signal}).to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def test_dashboard_helpers_regime_and_far():
    title, _ = data_provider.classify_statistical_regime(0.5, 0.8)
    assert title == "Within 99% Envelope"

    title, _ = data_provider.classify_statistical_regime(0.4, 2.3)
    assert title == "Q-Dominated Correlation/Shape Shift"

    title, _ = data_provider.classify_statistical_regime(3.1, 0.7)
    assert title == "T²-Dominated Energy Surge"

    title, desc = data_provider.classify_statistical_regime(2.0, 5.5)
    assert title == "Combined T² + Q Exceedance"
    assert "Q-residual" in desc

    recs = [
        {"sensor_valid": True, "is_confirmed": False},
        {"sensor_valid": True, "is_confirmed": True},
        {"sensor_valid": True, "is_confirmed": False},
        {"sensor_valid": True, "is_confirmed": False},
    ]
    assert data_provider.compute_in_sample_far(recs, 4) == 25.0


def test_modular_ui_terminology_honesty():
    ui_files = [
        DASHBOARD_DIR / "app.py",
        DASHBOARD_DIR / "data_provider.py",
        DASHBOARD_DIR / "views" / "overview.py",
        DASHBOARD_DIR / "views" / "diagnostics.py",
    ]
    banned = ("grey-box", "white-box", "physics engine", "Baseline FAR")
    for fpath in ui_files:
        text = fpath.read_text(encoding="utf-8")
        low = text.lower()
        for term in banned:
            assert term.lower() not in low, f"Forbidden term {term!r} found in {fpath}"


def test_xjtu_conditions_and_dual_axis_or(monkeypatch):
    cfg = pipeline_runner.load_config()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        monkeypatch.setattr(pipeline_runner, "MODELS_DIR", tmp_p)
        monkeypatch.setattr(pipeline_runner, "MODEL_PATH", tmp_p / "pca_baseline.pkl")
        monkeypatch.setattr(pipeline_runner, "BASELINE_META_PATH", tmp_p / "baseline_meta.json")

        # Verify Conditions 1, 2, and 3 apply distinct condition presets and run cleanly
        checks = [
            (PROJECT_ROOT / "Dataset" / "XJTU-SY" / "35Hz12kN" / "Bearing1_1", "Horizontal_vibration_signals", 2100, [8000, 12400]),
            (PROJECT_ROOT / "Dataset" / "XJTU-SY" / "37.5Hz11kN" / "Bearing2_1", "Vertical_vibration_signals", 2250, [4000, 8000]),
            (PROJECT_ROOT / "Dataset" / "XJTU-SY" / "40Hz10kN" / "Bearing3_1", "Dual-Axis OR", 2400, [2000, 6000]),
        ]
        for b_dir, mode, exp_rpm, exp_band in checks:
            res = data_provider.run_xjtu_sy_bearing(b_dir, cfg, channel=mode, baseline_pct=15)
            assert res["config"]["rpm"] == exp_rpm
            assert res["config"]["resonance_band"] == exp_band
            assert len(res["records"]) > 0
            assert "t2_contrib_pct" in res["records"][0]
            assert "q_contrib_pct" in res["records"][0]
            if mode == "Dual-Axis OR":
                assert res["axis_mode"] == "Dual-Axis OR"
                assert "h_results" in res and "v_results" in res
                assert "triggered_axis" in res["records"][0]


def test_custom_3step_single_and_multi_csv_with_apptest(monkeypatch):
    orig_cfg_text = (EDGE_DIR / "config.json").read_text(encoding="utf-8")
    rng = np.random.default_rng(123)
    fs = 25600
    t = np.arange(fs) / fs
    healthy_sigs = [(f"h_{i}.csv", 0.5 * np.sin(2 * np.pi * 35.0 * t) + rng.normal(0.0, 0.3, fs)) for i in range(6)]
    fault_sig = 0.5 * np.sin(2 * np.pi * 35.0 * t) + rng.normal(0.0, 1.8, fs)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        tmp_cfg = tmp_p / "config.json"
        tmp_cfg.write_text(orig_cfg_text, encoding="utf-8")

        monkeypatch.setattr(pipeline_runner, "CONFIG_PATH", tmp_cfg)
        monkeypatch.setattr(pipeline_runner, "MODELS_DIR", tmp_p / "models")
        monkeypatch.setattr(pipeline_runner, "MODEL_PATH", tmp_p / "models" / "pca_baseline.pkl")
        monkeypatch.setattr(pipeline_runner, "BASELINE_META_PATH", tmp_p / "models" / "baseline_meta.json")

        # 1. Empty startup state renders cleanly with zero errors
        at = AppTest.from_file(str(DASHBOARD_DIR / "app.py"), default_timeout=30)
        at.run()
        assert not at.exception
        assert len(at.dataframe) >= 1

        # 2. Step 1: Config form preserves condition_presets when saved
        cfg = pipeline_runner.load_config(tmp_cfg)
        updated = {**cfg, "machine_id": "CUSTOM_TEST_01"}
        pipeline_runner.save_config(updated, tmp_cfg)
        saved = json.loads(tmp_cfg.read_text(encoding="utf-8"))
        assert "condition_presets" in saved

        # 3. Step 2: Train baseline from CSV bytes
        entries_tr = [(lbl, _make_csv_bytes(sig)) for lbl, sig in healthy_sigs]
        sigs_tr = data_provider.load_signals_from_files(entries_tr, channel="Horizontal_vibration_signals", chunk_size=fs)
        meta = data_provider.train_baseline(sigs_tr, saved)
        assert meta["n_blocks"] == 6

        # 4a. Step 3a: Single CSV inference renders overview & diagnostics cleanly
        entries_single = [("single.csv", _make_csv_bytes(fault_sig))]
        sigs_single = data_provider.load_signals_from_files(entries_single, channel="Horizontal_vibration_signals", chunk_size=fs)
        res_single = data_provider.run_inference(sigs_single, saved)
        res_single["workflow"] = "custom"
        res_single["axis_mode"] = "Horizontal_vibration_signals"
        res_single["n_baseline"] = meta["n_blocks"]
        res_single["run_source"] = "Custom (1 snapshot)"

        at_single = AppTest.from_file(str(DASHBOARD_DIR / "app.py"), default_timeout=30)
        at_single.session_state["inference_results"] = res_single
        at_single.run()
        assert not at_single.exception
        assert any("Single-snapshot" in m.value for m in at_single.info)

        # 4b. Step 3b: Multi-CSV batch renders Page 1 and Page 2 cleanly
        entries_multi = entries_tr + [(f"f_{i}.csv", _make_csv_bytes(fault_sig)) for i in range(4)]
        sigs_multi = data_provider.load_signals_from_files(entries_multi, channel="Horizontal_vibration_signals", chunk_size=fs)
        res_multi = data_provider.run_inference(sigs_multi, saved)
        res_multi["workflow"] = "custom"
        res_multi["axis_mode"] = "Horizontal_vibration_signals"
        res_multi["n_baseline"] = meta["n_blocks"]
        res_multi["run_source"] = f"Custom ({len(sigs_multi)} snapshots)"

        at_multi = AppTest.from_file(str(DASHBOARD_DIR / "app.py"), default_timeout=30)
        at_multi.session_state["inference_results"] = res_multi
        at_multi.run()
        assert not at_multi.exception
        assert len(at_multi.metric) == 5

        at_diag = AppTest.from_file(str(DASHBOARD_DIR / "views" / "diagnostics.py"), default_timeout=30)
        at_diag.session_state["inference_results"] = res_multi
        at_diag.run()
        assert not at_diag.exception
        assert len(at_diag.metric) == 4

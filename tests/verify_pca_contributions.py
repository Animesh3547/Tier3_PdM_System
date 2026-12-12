"""Comprehensive verification suite for PCA T^2 and Q-residual feature contributions."""

from pathlib import Path
import sys
import tempfile

import numpy as np
from sklearn.decomposition import PCA
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EDGE_DIR = PROJECT_ROOT / "edge_pipeline"
DATASET_B1_1 = PROJECT_ROOT / "Dataset" / "XJTU-SY" / "35Hz12kN" / "Bearing1_1"

if str(EDGE_DIR) not in sys.path:
    sys.path.insert(0, str(EDGE_DIR))

from anomaly_funnel import compute_pca_feature_contributions  # noqa: E402
from data_ingestion import load_files_from_directory, load_signals_from_files  # noqa: E402
import pipeline_runner  # noqa: E402


def run_all_tests() -> None:
    config = pipeline_runner.load_config()
    file_entries = load_files_from_directory(DATASET_B1_1)
    named_signals = load_signals_from_files(file_entries, channel="Horizontal_vibration_signals")
    n_base = max(8, int(0.15 * len(named_signals)))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        pipeline_runner.MODELS_DIR = tmp_p
        pipeline_runner.MODEL_PATH = tmp_p / "pca_baseline.pkl"
        pipeline_runner.BASELINE_META_PATH = tmp_p / "baseline_meta.json"

        meta = pipeline_runner.train_baseline(named_signals[:n_base], config)
        results = pipeline_runner.run_inference(named_signals, config)

    records = results["records"]
    feature_names = pipeline_runner.FEATURE_NAMES

    # ------------------------------------------------------------------
    # TEST 1: Exact Mathematical Sum Check on Every Valid Snapshot
    # ------------------------------------------------------------------
    max_t2_err = 0.0
    max_q_err = 0.0
    for rec in records:
        if not rec["sensor_valid"]:
            continue
        t2_norm_sum = sum(rec["t2_norm_contrib"].values())
        q_norm_sum = sum(rec["q_norm_contrib"].values())
        t2_err = abs(t2_norm_sum - rec["t2_norm"])
        q_err = abs(q_norm_sum - rec["q_norm"])
        max_t2_err = max(max_t2_err, t2_err)
        max_q_err = max(max_q_err, q_err)

        assert t2_err < 1e-6, f"Snap {rec['snapshot']} T2 sum error {t2_err}"
        assert q_err < 1e-6, f"Snap {rec['snapshot']} Q sum error {q_err}"

        for key in ("t2_contrib", "q_contrib", "t2_norm_contrib", "q_norm_contrib", "t2_contrib_pct", "q_contrib_pct"):
            vals = list(rec[key].values())
            assert all(np.isfinite(v) and v >= 0.0 for v in vals), f"Invalid values in {key} at snap {rec['snapshot']}"

        if rec["t2"] > 1e-12:
            assert abs(sum(rec["t2_contrib_pct"].values()) - 100.0) < 1e-4
        if rec["q"] > 1e-12:
            assert abs(sum(rec["q_contrib_pct"].values()) - 100.0) < 1e-4

    print("=" * 88)
    print(f"TEST 1 (Exact Sum Check across {len(records)} Bearing1_1 snapshots): PASSED")
    print(f"  Max |sum(t2_norm_contrib) - t2_norm| = {max_t2_err:.3e}")
    print(f"  Max |sum(q_norm_contrib)  - q_norm|  = {max_q_err:.3e}")

    # ------------------------------------------------------------------
    # TEST 2: Synthetic +5 sigma Single-Feature Fault Injection Check
    # ------------------------------------------------------------------
    print("\n" + "=" * 88)
    print("TEST 2 (Synthetic +5 sigma Single-Feature Injection Check)")
    components = np.array(meta["pca_components"], dtype=np.float64)
    eigenvalues = np.array(meta["pca_eigenvalues"], dtype=np.float64)
    pca_mean = np.array(meta["pca_mean"], dtype=np.float64)
    t2_limit = float(meta["t2_limit"])
    q_limit = float(meta["q_limit"])

    for target_feat in ("Kurtosis", "RMS", "HF Band RMS"):
        idx = feature_names.index(target_feat)
        z_inj = np.zeros(len(feature_names), dtype=np.float64)
        z_inj[idx] = 5.0
        c = compute_pca_feature_contributions(
            z=z_inj,
            feature_names=feature_names,
            components=components,
            eigenvalues=eigenvalues,
            t2_limit=t2_limit,
            q_limit=q_limit,
            pca_mean=pca_mean,
        )
        combined_norm = {f: c["t2_norm_contrib"][f] + c["q_norm_contrib"][f] for f in feature_names}
        ranked = sorted(feature_names, key=lambda f: combined_norm[f], reverse=True)
        assert ranked[0] == target_feat, f"Expected {target_feat} rank #1, got {ranked[0]}"
        print(f"\n  Injected +5 sigma into [{target_feat}] -> Ranked #1: {ranked[0]} (PASSED)")
        print(f"    Top T2 share: {c['top_t2_feature']} ({c['t2_contrib_pct'][c['top_t2_feature']]:.2f}%) | "
              f"Top Q share: {c['top_q_feature']} ({c['q_contrib_pct'][c['top_q_feature']]:.2f}%)")
        for fname in ranked[:4]:
            print(
                f"      {fname:<13s} | T2%={c['t2_contrib_pct'][fname]:6.2f}% | "
                f"Q%={c['q_contrib_pct'][fname]:6.2f}% | TotalNorm={combined_norm[fname]:6.3f}"
            )

    # ------------------------------------------------------------------
    # TEST 3: Real Bearing Physics Check (Healthy vs Onset vs Severe Wear)
    # ------------------------------------------------------------------
    print("\n" + "=" * 88)
    print("TEST 3 (Real Bearing1_1 Physics Check: Healthy vs. Fault Onset vs. Severe Wear)")
    snap_healthy = records[4]  # Snapshot #5
    snap_onset = next(r for r in records if r["is_confirmed"])
    snap_severe = records[-2]  # Penultimate snapshot

    milestones = [
        ("Milestone A - Healthy Baseline (Snapshot #5)", snap_healthy),
        (f"Milestone B - Fault Onset (Snapshot #{snap_onset['snapshot']})", snap_onset),
        (f"Milestone C - Severe Wear (Snapshot #{snap_severe['snapshot']})", snap_severe),
    ]

    for title, r in milestones:
        print(f"\n  {title} [{r['label']}]")
        print(
            f"    t2_norm={r['t2_norm']:.3f} | q_norm={r['q_norm']:.3f} | "
            f"health_score={r['health_score']:.1f}% | dominant_fault={r['dominant_fault']}"
        )
        print(f"    Top T2 Driver: {r['top_t2_feature']} | Top Q Driver: {r['top_q_feature']}")
        print("    Feature        | % Chg vs Base | T2 Share (%) | T2/Lim Slice | Q Share (%) | Q/Lim Slice")
        print("    " + "-" * 86)
        ranked_feats = sorted(
            feature_names,
            key=lambda f: r["t2_norm_contrib"][f] + r["q_norm_contrib"][f],
            reverse=True,
        )
        for fname in ranked_feats:
            print(
                f"    {fname:<14s} | {r['pct_change'][fname]:+12.2f}% | "
                f"{r['t2_contrib_pct'][fname]:11.2f}% | {r['t2_norm_contrib'][fname]:12.4f} | "
                f"{r['q_contrib_pct'][fname]:10.2f}% | {r['q_norm_contrib'][fname]:11.4f}"
            )

    # ------------------------------------------------------------------
    # TEST 4: Edge Cases & Dashboard Regression Check
    # ------------------------------------------------------------------
    print("\n" + "=" * 88)
    print("TEST 4 (Edge Cases & Dashboard Regression Check)")

    # 4a. Zero-deviation input (z = 0, pca_mean = 0)
    c_zero = compute_pca_feature_contributions(
        z=np.zeros(len(feature_names)),
        feature_names=feature_names,
        components=components,
        eigenvalues=eigenvalues,
        t2_limit=t2_limit,
        q_limit=q_limit,
        pca_mean=np.zeros(len(feature_names)),
    )
    assert all(v == 0.0 for v in c_zero["t2_contrib_pct"].values())
    assert all(v == 0.0 for v in c_zero["q_contrib_pct"].values())
    assert c_zero["top_t2_feature"] == "None" and c_zero["top_q_feature"] == "None"
    print("  4a. Zero-deviation (x = mu) guard: PASSED")

    # 4b. Full-rank k = 7 PCs retained (Q = 0 exactly)
    rng = np.random.default_rng(42)
    z_sample = rng.normal(0, 1, size=(20, 7))
    full_pca = PCA(n_components=7).fit(z_sample)
    c_full = compute_pca_feature_contributions(
        z=np.array([1.5, -0.8, 2.0, 0.3, -1.2, 0.7, 1.1]),
        feature_names=feature_names,
        components=full_pca.components_,
        eigenvalues=full_pca.explained_variance_,
        t2_limit=10.0,
        q_limit=1.0,
        pca_mean=full_pca.mean_,
    )
    assert all(v == 0.0 for v in c_full["q_contrib_pct"].values())
    assert c_full["top_q_feature"] == "None"
    assert abs(sum(c_full["t2_contrib_pct"].values()) - 100.0) < 1e-4
    print("  4b. Full-rank k=7 (Q=0) guard: PASSED")

    # 4c. Layer 1 rejected signal safe handling in run_inference
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        pipeline_runner.MODELS_DIR = tmp_p
        pipeline_runner.MODEL_PATH = tmp_p / "pca_baseline.pkl"
        pipeline_runner.BASELINE_META_PATH = tmp_p / "baseline_meta.json"
        pipeline_runner.train_baseline(named_signals[:n_base], config)
        bad_res = pipeline_runner.run_inference(
            [("nan_frame.csv", np.array([0.1, np.nan, 0.2])), named_signals[0]],
            config,
        )
        assert bad_res["records"][0]["sensor_valid"] is False
        assert bad_res["records"][0]["top_t2_feature"] == "None"
        assert bad_res["records"][0]["t2_contrib"] == {}
        assert bad_res["records"][1]["sensor_valid"] is True
    print("  4c. Layer 1 rejected snapshot safety: PASSED")

    # 4d. Existing dashboard_single_file.py still runs cleanly
    at = AppTest.from_file(str(PROJECT_ROOT / "dashboard" / "dashboard_single_file.py"), default_timeout=60)
    at.session_state["inference_results"] = results
    at.run()
    assert not at.exception and not at.error, f"Dashboard regression: {at.exception} {at.error}"
    print("  4d. dashboard_single_file.py regression check: PASSED")
    print("=" * 88)


if __name__ == "__main__":
    run_all_tests()

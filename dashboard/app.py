"""Lean 2-page Decision-Support Dashboard for Bearing Condition Monitoring."""

import streamlit as st

from data_provider import (
    DEFAULT_DATASET_DIR,
    compute_kinematic_frequencies,
    get_condition_config,
    inspect_file_sources,
    list_xjtu_sy_bearings,
    load_baseline_meta,
    load_config,
    load_signals_from_files,
    run_inference,
    run_xjtu_sy_bearing,
    save_config,
    train_baseline,
)

st.set_page_config(
    page_title="Bearing PdM | Decision-Support Dashboard",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.06);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 8px;
        padding: 0.7rem 0.95rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _is_config_valid(config: dict) -> bool:
    """Validate resonance band and bearing geometry invariants."""
    try:
        fs = int(config["sample_rate"])
        low_hz, high_hz = config["resonance_band"]
        geom = config["bearing_geom"]
        return (
            0 < float(low_hz) < float(high_hz) < (0.5 * fs)
            and float(geom["roller_diameter"]) < float(geom["pitch_diameter"])
            and int(geom["n_rollers"]) >= 2
        )
    except (KeyError, TypeError, ValueError):
        return False


def _render_custom_workflow(config: dict, baseline_meta: dict | None, results: dict | None) -> None:
    """Workflow A: Guided 3-step custom bearing calibration and inference."""
    cfg_valid = _is_config_valid(config)
    step1_tag = "[Done]" if cfg_valid else "[Pending]"
    step2_tag = "[Done]" if baseline_meta is not None else "[Pending]"
    custom_done = bool(results and results.get("workflow") == "custom")
    step3_tag = "[Done]" if custom_done else "[Pending]"

    # --- STEP 1: CALIBRATE BEARING & MACHINE CONFIG ---
    with st.expander(f"Step 1: Calibrate Bearing & Machine Config {step1_tag}", expanded=not cfg_valid):
        st.caption("Edit & persist machine/bearing geometry to `edge_pipeline/config.json`.")
        geom = config["bearing_geom"]
        res_band = config["resonance_band"]

        with st.form("bearing_config_form"):
            machine_id = st.text_input("Machine ID", value=str(config["machine_id"]))
            c1, c2 = st.columns(2)
            rpm = c1.number_input("Shaft RPM", min_value=1.0, value=float(config["rpm"]), step=50.0)
            sample_rate = c2.number_input("Sample Rate (Hz)", min_value=100, value=int(config["sample_rate"]), step=100)

            r1, r2 = st.columns(2)
            low_hz = r1.number_input("Resonance Low (Hz)", min_value=1, value=int(res_band[0]), step=100)
            high_hz = r2.number_input("Resonance High (Hz)", min_value=2, value=int(res_band[1]), step=100)

            p1, p2 = st.columns(2)
            persistence_threshold = p1.number_input(
                "Persistence (M of 5)", min_value=1, max_value=5, value=int(config["persistence_threshold"])
            )
            sensor_clip_limit = p2.number_input(
                "Sensor Clip Limit", min_value=0.1, value=float(config.get("sensor_clip_limit", 50.0)), step=1.0
            )

            st.markdown("**Bearing Geometry**")
            g1, g2 = st.columns(2)
            n_rollers = g1.number_input("Rollers (n)", min_value=2, value=int(geom["n_rollers"]), step=1)
            contact_angle = g2.number_input(
                "Contact Angle (°)", min_value=0.0, max_value=89.0, value=float(geom["contact_angle"]), step=1.0
            )
            roller_diameter = g1.number_input(
                "Roller Dia d (mm)", min_value=0.1, value=float(geom["roller_diameter"]), step=0.1, format="%.2f"
            )
            pitch_diameter = g2.number_input(
                "Pitch Dia D (mm)", min_value=0.2, value=float(geom["pitch_diameter"]), step=0.1, format="%.2f"
            )

            if st.form_submit_button("Save Configuration", type="primary", width="stretch"):
                if high_hz <= low_hz or high_hz >= sample_rate / 2:
                    st.error("Resonance band must satisfy: 0 < Low < High < Sample Rate / 2.")
                elif roller_diameter >= pitch_diameter:
                    st.error("Roller diameter d must be smaller than Pitch diameter D.")
                else:
                    updated = {
                        **config,
                        "machine_id": machine_id.strip() or "ASSET_01",
                        "sample_rate": int(sample_rate),
                        "resonance_band": [int(low_hz), int(high_hz)],
                        "persistence_threshold": int(persistence_threshold),
                        "sensor_clip_limit": float(sensor_clip_limit),
                        "rpm": float(rpm) if rpm % 1 else int(rpm),
                        "bearing_geom": {
                            "n_rollers": int(n_rollers),
                            "roller_diameter": float(roller_diameter),
                            "pitch_diameter": float(pitch_diameter),
                            "contact_angle": float(contact_angle),
                        },
                    }
                    save_config(updated)
                    st.session_state["config_saved_msg"] = f"Configuration saved for {updated['machine_id']}."
                    st.rerun()

        if st.session_state.get("config_saved_msg"):
            st.success(st.session_state["config_saved_msg"])
        elif cfg_valid:
            st.success(f"Config valid ({config['machine_id']} · {config['rpm']} RPM).")

        kin = compute_kinematic_frequencies(config)
        st.caption(
            f"Kinematics: **1X** `{kin['1X']:.2f} Hz` · **BPFO** `{kin['BPFO']:.2f} Hz` · "
            f"**BPFI** `{kin['BPFI']:.2f} Hz` · **BSF** `{kin['BSF']:.2f} Hz` · **FTF** `{kin['FTF']:.2f} Hz`"
        )

    # --- STEP 2: TRAIN HEALTHY BASELINE ---
    with st.expander(f"Step 2: Train Healthy Baseline (.csv / .mat) {step2_tag}", expanded=(cfg_valid and baseline_meta is None)):
        train_files = st.file_uploader(
            "Healthy Baseline Files (min 4 blocks)",
            type=["csv", "mat"],
            accept_multiple_files=True,
            key="train_uploader",
        )
        if train_files:
            info = inspect_file_sources(train_files[0].name, train_files[0].getvalue())
            if info["channels"]:
                ch_tr = st.selectbox("Baseline Channel", options=info["channels"], key="tr_ch")
                chunk_tr = st.checkbox(f"Chunk by {config['sample_rate']} samples", value=True, key="tr_chk")
                if st.button("Train PCA Baseline", type="primary", width="stretch", key="btn_train_pca"):
                    with st.spinner("Calibrating StandardScaler & PCA (T² & Q) baseline..."):
                        try:
                            entries = [(f.name, f.getvalue()) for f in train_files]
                            sigs = load_signals_from_files(
                                entries,
                                channel=ch_tr,
                                chunk_size=int(config["sample_rate"]) if chunk_tr else None,
                            )
                            meta = train_baseline(sigs, config)
                            st.session_state["baseline_trained_msg"] = (
                                f"Baseline locked: {meta['n_blocks']} blocks, {meta['pca_n_components']} PCs."
                            )
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Training failed: {exc}")
            else:
                st.warning("No numeric signal channels detected in the uploaded file.")

        if baseline_meta:
            st.success(
                f"Active PCA Baseline: `{baseline_meta['n_blocks']}` blocks · "
                f"`k = {baseline_meta['pca_n_components']}` PCs · "
                f"`T²_lim = {baseline_meta['t2_limit']:.2f}` · "
                f"`Q_lim = {baseline_meta['q_limit']:.2f}`"
            )

    # --- STEP 3: DIAGNOSE MONITORING FILE(S) ---
    with st.expander(f"Step 3: Diagnose Monitoring File(s) {step3_tag}", expanded=(baseline_meta is not None and not custom_done)):
        if baseline_meta is None:
            st.caption("Complete Step 2 (Train Healthy Baseline) to enable inference.")
        inf_files = st.file_uploader(
            "Monitoring File(s) — 1 or multiple",
            type=["csv", "mat"],
            accept_multiple_files=True,
            key="inf_uploader",
        )
        ch_inf = None
        chunk_inf = True
        if inf_files:
            info_inf = inspect_file_sources(inf_files[0].name, inf_files[0].getvalue())
            if info_inf["channels"]:
                ch_inf = st.selectbox("Monitoring Channel", options=info_inf["channels"], key="inf_ch")
                chunk_inf = st.checkbox(f"Chunk by {config['sample_rate']} samples", value=True, key="inf_chk")
            else:
                st.warning("No numeric signal channels detected in the uploaded monitoring file.")

        can_run = bool(baseline_meta is not None and inf_files and ch_inf)
        if st.button("Run Diagnosis", type="primary", width="stretch", disabled=not can_run, key="btn_run_custom"):
            with st.spinner("Running 5-layer statistical & kinematic pipeline..."):
                try:
                    entries = [(f.name, f.getvalue()) for f in inf_files]
                    sigs = load_signals_from_files(
                        entries,
                        channel=ch_inf,
                        chunk_size=int(config["sample_rate"]) if chunk_inf else None,
                    )
                    res = run_inference(sigs, config)
                    res["workflow"] = "custom"
                    res["axis_mode"] = ch_inf
                    res["n_baseline"] = baseline_meta["n_blocks"]
                    unit = "snapshot" if len(sigs) == 1 else "snapshots"
                    res["run_source"] = f"Custom ({len(sigs)} {unit}, {ch_inf})"
                    st.session_state["inference_results"] = res
                    st.rerun()
                except Exception as exc:
                    st.error(f"Inference failed: {exc}")


def _render_xjtu_workflow(config: dict) -> None:
    """Workflow B: 1-Click XJTU-SY benchmark evaluation across Conditions 1, 2, and 3."""
    bearings = list_xjtu_sy_bearings(DEFAULT_DATASET_DIR)
    if not bearings:
        st.warning("No local XJTU-SY dataset folders found under `Dataset/XJTU-SY/`. Use Workflow A to upload files.")
        return

    selected_key = st.selectbox("Bearing Run (Conditions 1–3)", options=list(bearings.keys()), key="xjtu_bearing_select")
    cond_key = bearings[selected_key].parent.name
    preview_cfg = get_condition_config(config, condition_key=cond_key)
    preset = config.get("condition_presets", {}).get(cond_key, {})
    load_txt = f" · `{preset['load_kn']} kN`" if "load_kn" in preset else ""
    st.info(
        f"**Condition Preset (`{cond_key}`):** `{preview_cfg['rpm']} RPM`{load_txt} · "
        f"Resonance Band `{preview_cfg['resonance_band'][0]}–{preview_cfg['resonance_band'][1]} Hz`"
    )

    channel = st.selectbox(
        "Accelerometer Axis / Fusion Mode",
        options=["Horizontal_vibration_signals", "Vertical_vibration_signals", "Dual-Axis OR"],
        index=0,
        key="xjtu_axis_select",
    )
    baseline_pct = st.slider(
        "Healthy Baseline Window (%)",
        min_value=10,
        max_value=25,
        value=15,
        step=5,
        key="xjtu_baseline_pct",
    )

    if st.button("Run 5-Layer Pipeline", type="primary", width="stretch", key="btn_run_xjtu"):
        with st.spinner(f"Calibrating PCA baseline & evaluating {selected_key} ({channel})..."):
            try:
                res = run_xjtu_sy_bearing(
                    bearings[selected_key],
                    config,
                    channel=channel,
                    baseline_pct=baseline_pct,
                )
                res["workflow"] = "xjtu_sy"
                st.session_state["inference_results"] = res
                st.rerun()
            except Exception as exc:
                st.error(f"Pipeline execution failed: {exc}")


def _render_sidebar() -> None:
    """Render sidebar workbench with Workflow A (Custom 3-Step) and Workflow B (XJTU-SY)."""
    config = load_config()
    baseline_meta = load_baseline_meta()
    results = st.session_state.get("inference_results")
    active_cfg = results["config"] if results else config

    with st.sidebar:
        st.markdown("## Maintenance Workbench")
        st.caption(
            f"Asset: **{active_cfg['machine_id']}** · `{active_cfg['rpm']} RPM` · `{active_cfg['sample_rate']} Hz`"
        )

        if results:
            confirmed = sum(1 for r in results["records"] if r["is_confirmed"])
            st.success(
                f"Active Run: {results.get('run_source', 'Loaded Run')} "
                f"({len(results['records'])} frames, {confirmed} alarms)"
            )
        elif baseline_meta:
            st.info(
                f"PCA Baseline Ready: {baseline_meta['n_blocks']} blocks "
                f"({baseline_meta['pca_n_components']} PCs)"
            )
        else:
            st.warning("No monitoring run loaded yet")

        st.divider()

        workflow = st.radio(
            "Select Workflow",
            options=[
                "Workflow A — Custom 3-Step Diagnosis",
                "Workflow B — 1-Click XJTU-SY Benchmark",
            ],
            index=0,
            key="workbench_workflow",
        )

        st.divider()

        if workflow.startswith("Workflow A"):
            _render_custom_workflow(config, baseline_meta, results)
        else:
            _render_xjtu_workflow(config)


_render_sidebar()

pages = [
    st.Page("views/overview.py", title="Asset Health & Trend", icon="📊", default=True),
    st.Page("views/diagnostics.py", title="Physical Diagnosis", icon="🔬"),
]

nav = st.navigation(pages, position="top")
nav.run()

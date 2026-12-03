"""Lean 2-page Decision-Support Dashboard for Bearing Condition Monitoring."""

import streamlit as st

from data_provider import (
    DEFAULT_DATASET_DIR,
    compute_kinematic_frequencies,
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


def _render_sidebar() -> None:
    """Sidebar for selecting a bearing run / uploading data and verifying config.json."""
    config = load_config()
    baseline_meta = load_baseline_meta()
    results = st.session_state.get("inference_results")

    with st.sidebar:
        st.markdown("## Maintenance Workbench")
        st.caption(
            f"Asset: **{config['machine_id']}** · `{config['rpm']} RPM` · `{config['sample_rate']} Hz`"
        )

        if results:
            confirmed = sum(1 for r in results["records"] if r["is_confirmed"])
            st.success(
                f"Active Run: {results.get('run_source', 'Uploaded Dataset')} "
                f"({len(results['records'])} frames, {confirmed} alarms)"
            )
        elif baseline_meta:
            st.info(
                f"PCA Baseline Ready: {baseline_meta['n_blocks']} blocks "
                f"({baseline_meta['pca_n_components']} PCs)"
            )
        else:
            st.warning("No dataset run loaded yet")

        st.divider()

        mode = st.radio(
            "Data & Configuration",
            options=[
                "1. Select Bearing Run (XJTU-SY)",
                "2. Upload Custom (.csv / .mat)",
                "3. Bearing & Machine Config",
            ],
            index=0,
        )

        st.divider()

        # --- OPTION 1: ONE-CLICK XJTU-SY BEARING RUN ---
        if mode == "1. Select Bearing Run (XJTU-SY)":
            bearings = list_xjtu_sy_bearings(DEFAULT_DATASET_DIR)
            if not bearings:
                st.warning("No local XJTU-SY dataset folders found under `Dataset/XJTU-SY/`. Use Option 2 to upload files.")
            else:
                selected_key = st.selectbox("Bearing Run", options=list(bearings.keys()))
                channel = st.selectbox(
                    "Accelerometer Axis",
                    options=["Horizontal_vibration_signals", "Vertical_vibration_signals"],
                    index=0,
                )
                baseline_pct = st.slider(
                    "Healthy Baseline Window (%)",
                    min_value=10,
                    max_value=25,
                    value=15,
                    step=5,
                )
                if st.button("Run 5-Layer Pipeline", type="primary", width="stretch"):
                    with st.spinner(f"Calibrating PCA baseline & evaluating {selected_key}..."):
                        try:
                            res = run_xjtu_sy_bearing(
                                bearings[selected_key],
                                config,
                                channel=channel,
                                baseline_pct=baseline_pct,
                            )
                            st.session_state["inference_results"] = res
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Pipeline execution failed: {exc}")

        # --- OPTION 2: UPLOAD CUSTOM BASELINE / INFERENCE FILES ---
        elif mode == "2. Upload Custom (.csv / .mat)":
            tab_tr, tab_inf = st.tabs(["Training Baseline", "Inference Run"])

            with tab_tr:
                train_files = st.file_uploader(
                    "Healthy Baseline Files",
                    type=["csv", "mat"],
                    accept_multiple_files=True,
                    key="train_uploader",
                )
                if train_files:
                    info = inspect_file_sources(train_files[0].name, train_files[0].getvalue())
                    if info["channels"]:
                        ch = st.selectbox("Channel", options=info["channels"], key="tr_ch")
                        chunk = st.checkbox(f"Chunk by {config['sample_rate']} samples", value=True, key="tr_chk")
                        if st.button("Train PCA Baseline", type="primary", width="stretch"):
                            with st.spinner("Training PCA (T² & Q) baseline..."):
                                try:
                                    entries = [(f.name, f.getvalue()) for f in train_files]
                                    sigs = load_signals_from_files(
                                        entries,
                                        channel=ch,
                                        chunk_size=int(config["sample_rate"]) if chunk else None,
                                    )
                                    meta = train_baseline(sigs, config)
                                    st.success(f"PCA baseline trained ({meta['n_blocks']} blocks).")
                                    st.rerun()
                                except Exception as exc:
                                    st.error(f"Training failed: {exc}")

            with tab_inf:
                inf_files = st.file_uploader(
                    "Monitoring Dataset",
                    type=["csv", "mat"],
                    accept_multiple_files=True,
                    key="inf_uploader",
                )
                if inf_files:
                    info = inspect_file_sources(inf_files[0].name, inf_files[0].getvalue())
                    if info["channels"]:
                        ch = st.selectbox("Channel", options=info["channels"], key="inf_ch")
                        chunk = st.checkbox(f"Chunk by {config['sample_rate']} samples", value=True, key="inf_chk")
                        if st.button(
                            "Run Inference",
                            type="primary",
                            width="stretch",
                            disabled=(baseline_meta is None),
                        ):
                            with st.spinner("Evaluating inference dataset..."):
                                try:
                                    entries = [(f.name, f.getvalue()) for f in inf_files]
                                    sigs = load_signals_from_files(
                                        entries,
                                        channel=ch,
                                        chunk_size=int(config["sample_rate"]) if chunk else None,
                                    )
                                    res = run_inference(sigs, config)
                                    res["run_source"] = f"Uploaded ({len(sigs)} blocks)"
                                    st.session_state["inference_results"] = res
                                    st.rerun()
                                except Exception as exc:
                                    st.error(f"Inference failed: {exc}")

        # --- OPTION 3: BEARING & MACHINE CONFIG ---
        else:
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
                persistence_threshold = p1.number_input("Persistence (M of 5)", min_value=1, max_value=5, value=int(config["persistence_threshold"]))
                sensor_clip_limit = p2.number_input("Sensor Clip Limit", min_value=0.1, value=float(config.get("sensor_clip_limit", 50.0)), step=1.0)

                st.markdown("**Bearing Geometry**")
                g1, g2 = st.columns(2)
                n_rollers = g1.number_input("Rollers (n)", min_value=2, value=int(geom["n_rollers"]), step=1)
                contact_angle = g2.number_input("Contact Angle (°)", min_value=0.0, max_value=89.0, value=float(geom["contact_angle"]), step=1.0)
                roller_diameter = g1.number_input("Roller Dia d (mm)", min_value=0.1, value=float(geom["roller_diameter"]), step=0.1, format="%.2f")
                pitch_diameter = g2.number_input("Pitch Dia D (mm)", min_value=0.2, value=float(geom["pitch_diameter"]), step=0.1, format="%.2f")

                if st.form_submit_button("Save Configuration", type="primary", width="stretch"):
                    if high_hz <= low_hz or high_hz >= sample_rate / 2:
                        st.error("Resonance band must satisfy: 0 < Low < High < Sample Rate / 2.")
                    elif roller_diameter >= pitch_diameter:
                        st.error("Roller diameter d must be smaller than Pitch diameter D.")
                    else:
                        updated = {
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
                        st.success("Saved to config.json.")
                        st.rerun()

            kin = compute_kinematic_frequencies(config)
            st.caption(
                f"Kinematics: **1X** `{kin['1X']:.2f} Hz` · **BPFO** `{kin['BPFO']:.2f} Hz` · "
                f"**BPFI** `{kin['BPFI']:.2f} Hz` · **BSF** `{kin['BSF']:.2f} Hz` · **FTF** `{kin['FTF']:.2f} Hz`"
            )


_render_sidebar()

pages = [
    st.Page("views/overview.py", title="Asset Health & Trend", icon="📊", default=True),
    st.Page("views/diagnostics.py", title="Physical Diagnosis", icon="🔬"),
]

nav = st.navigation(pages, position="top")
nav.run()

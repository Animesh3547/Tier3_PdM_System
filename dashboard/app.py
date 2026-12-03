"""Main entry point and sidebar workbench for the Condition Monitoring Support Dashboard."""

import streamlit as st

from data_provider import (
    compute_kinematic_frequencies,
    inspect_file_sources,
    load_baseline_meta,
    load_config,
    load_signals_from_files,
    run_inference,
    save_config,
    train_baseline,
)

st.set_page_config(
    page_title="Bearing Condition Monitoring | PdM Support Dashboard",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean industrial styling without clutter
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.06);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 8px;
        padding: 0.75rem 1rem;
    }
    .status-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .badge-ok { background: rgba(16, 185, 129, 0.15); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.35); }
    .badge-warn { background: rgba(245, 158, 11, 0.15); color: #f59e0b; border: 1px solid rgba(245, 158, 11, 0.35); }
    .badge-crit { background: rgba(239, 68, 68, 0.15); color: #ef4444; border: 1px solid rgba(239, 68, 68, 0.35); }
    .badge-info { background: rgba(59, 130, 246, 0.15); color: #3b82f6; border: 1px solid rgba(59, 130, 246, 0.35); }
    </style>
    """,
    unsafe_allow_html=True,
)


def _render_sidebar_workbench() -> None:
    """Render the 3 maintenance-engineer workbench panels in the left sidebar."""
    config = load_config()
    baseline_meta = load_baseline_meta()
    inference_results = st.session_state.get("inference_results")

    with st.sidebar:
        st.markdown("## Engineering Workbench")
        st.caption(f"Asset: **{config['machine_id']}** · `{config['rpm']} RPM` · `{config['sample_rate']} Hz`")

        # Live pipeline readiness pills
        if baseline_meta:
            st.success(
                f"Baseline Ready: {baseline_meta['n_blocks']} blocks "
                f"({baseline_meta['rpm']} RPM @ {baseline_meta['sample_rate']} Hz)"
            )
        else:
            st.warning("Baseline Not Trained")

        if inference_results:
            total = len(inference_results["records"])
            confirmed = sum(1 for r in inference_results["records"] if r["is_confirmed"])
            st.info(f"Inference Loaded: {total} snapshots ({confirmed} confirmed alarms)")

        st.divider()

        mode = st.radio(
            "Select Action",
            options=[
                "1. Add Training Data",
                "2. Add Inference Dataset",
                "3. Bearing & Machine Config",
            ],
            index=0,
        )

        st.divider()

        # --- OPTION 1: ADD TRAINING DATA (HEALTHY BASELINE) ---
        if mode == "1. Add Training Data":
            st.subheader("Healthy Baseline Calibration")
            st.caption("Drag & drop or browse `.csv` / `.mat` files representing healthy operation.")

            train_files = st.file_uploader(
                "Upload Baseline Dataset",
                type=["csv", "mat"],
                accept_multiple_files=True,
                key="train_uploader",
            )

            if train_files:
                sample_info = inspect_file_sources(train_files[0].name, train_files[0].getvalue())
                channels = sample_info["channels"]
                if not channels:
                    st.error("No numeric vibration channels found in the uploaded file.")
                else:
                    selected_channel = st.selectbox(
                        "Vibration Channel / Variable",
                        options=channels,
                        key="train_channel",
                    )
                    use_chunking = st.checkbox(
                        f"Split long signals into {config['sample_rate']}-sample blocks",
                        value=True,
                        key="train_chunking",
                    )
                    if st.button("Train & Lock Baseline", type="primary", width="stretch"):
                        with st.spinner("Validating sensor health & training baseline model..."):
                            try:
                                file_entries = [(f.name, f.getvalue()) for f in train_files]
                                chunk_sz = int(config["sample_rate"]) if use_chunking else None
                                named_signals = load_signals_from_files(
                                    file_entries,
                                    channel=selected_channel,
                                    chunk_size=chunk_sz,
                                )
                                meta = train_baseline(named_signals, config)
                                st.session_state["baseline_meta"] = meta
                                st.success(
                                    f"Trained on {meta['n_blocks']} valid blocks "
                                    f"({len(meta['rejected_blocks'])} rejected)."
                                )
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Training failed: {exc}")

        # --- OPTION 2: ADD INFERENCE DATASET ---
        elif mode == "2. Add Inference Dataset":
            st.subheader("Fault & Trend Inference")
            st.caption("Drag & drop or browse `.csv` / `.mat` files to evaluate against the trained baseline.")

            if not baseline_meta:
                st.warning("Train a healthy baseline in Option 1 before running inference.")

            inf_files = st.file_uploader(
                "Upload Inference Dataset",
                type=["csv", "mat"],
                accept_multiple_files=True,
                key="inference_uploader",
            )

            if inf_files:
                sample_info = inspect_file_sources(inf_files[0].name, inf_files[0].getvalue())
                channels = sample_info["channels"]
                if not channels:
                    st.error("No numeric vibration channels found in the uploaded file.")
                else:
                    selected_channel = st.selectbox(
                        "Vibration Channel / Variable",
                        options=channels,
                        key="inf_channel",
                    )
                    use_chunking = st.checkbox(
                        f"Split long signals into {config['sample_rate']}-sample blocks",
                        value=True,
                        key="inf_chunking",
                    )
                    if st.button(
                        "Run Diagnostic Inference",
                        type="primary",
                        width="stretch",
                        disabled=(baseline_meta is None),
                    ):
                        with st.spinner("Running edge pipeline (Sensor Gate -> ML -> Persistence -> Kinematics)..."):
                            try:
                                file_entries = [(f.name, f.getvalue()) for f in inf_files]
                                chunk_sz = int(config["sample_rate"]) if use_chunking else None
                                named_signals = load_signals_from_files(
                                    file_entries,
                                    channel=selected_channel,
                                    chunk_size=chunk_sz,
                                )
                                results = run_inference(named_signals, config)
                                st.session_state["inference_results"] = results
                                st.success(f"Processed {len(results['records'])} snapshots.")
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Inference failed: {exc}")

        # --- OPTION 3: BEARING & MACHINE CONFIG (config.json) ---
        else:
            st.subheader("Bearing & Machine Parameters")
            st.caption("Saved directly to `edge_pipeline/config.json` for kinematic & DSP calculations.")

            geom = config["bearing_geom"]
            res_band = config["resonance_band"]

            with st.form("bearing_config_form"):
                machine_id = st.text_input("Machine ID", value=str(config["machine_id"]))
                col_a, col_b = st.columns(2)
                rpm = col_a.number_input("Shaft RPM", min_value=1.0, value=float(config["rpm"]), step=50.0)
                sample_rate = col_b.number_input(
                    "Sample Rate (Hz)",
                    min_value=100,
                    value=int(config["sample_rate"]),
                    step=100,
                )

                col_r1, col_r2 = st.columns(2)
                low_hz = col_r1.number_input("Resonance Low (Hz)", min_value=1, value=int(res_band[0]), step=100)
                high_hz = col_r2.number_input("Resonance High (Hz)", min_value=2, value=int(res_band[1]), step=100)

                col_p1, col_p2 = st.columns(2)
                persistence_threshold = col_p1.number_input(
                    "Persistence Threshold",
                    min_value=1,
                    max_value=20,
                    value=int(config["persistence_threshold"]),
                    step=1,
                )
                sensor_clip_limit = col_p2.number_input(
                    "Sensor Clip Limit",
                    min_value=0.1,
                    value=float(config.get("sensor_clip_limit", 4.95)),
                    step=1.0,
                    help="4.95 for ±5V DAQ signals; ~50.0 for acceleration datasets scaled in g.",
                )

                st.markdown("**Bearing Geometry**")
                col_g1, col_g2 = st.columns(2)
                n_rollers = col_g1.number_input(
                    "Rollers (n)",
                    min_value=2,
                    value=int(geom["n_rollers"]),
                    step=1,
                )
                contact_angle = col_g2.number_input(
                    "Contact Angle (°)",
                    min_value=0.0,
                    max_value=89.0,
                    value=float(geom["contact_angle"]),
                    step=1.0,
                )
                roller_diameter = col_g1.number_input(
                    "Roller Dia d (mm)",
                    min_value=0.1,
                    value=float(geom["roller_diameter"]),
                    step=0.1,
                    format="%.2f",
                )
                pitch_diameter = col_g2.number_input(
                    "Pitch Dia D (mm)",
                    min_value=0.2,
                    value=float(geom["pitch_diameter"]),
                    step=0.1,
                    format="%.2f",
                )

                submitted = st.form_submit_button("Save Configuration", type="primary", width="stretch")
                if submitted:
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
                        st.success("Configuration saved to config.json.")
                        st.rerun()

            # Live kinematic preview from saved config
            kin = compute_kinematic_frequencies(config)
            st.caption(
                f"Kinematics Preview: **1X** `{kin['1X']:.2f} Hz` · "
                f"**BPFO** `{kin['BPFO']:.2f} Hz` · **BPFI** `{kin['BPFI']:.2f} Hz` · "
                f"**BSF** `{kin['BSF']:.2f} Hz` · **FTF** `{kin['FTF']:.2f} Hz`"
            )


_render_sidebar_workbench()

pages = [
    st.Page("views/overview.py", title="Overview & Trends", icon="📊", default=True),
    st.Page("views/diagnostics.py", title="Spectral & Kinematics", icon="📈"),
    st.Page("views/audit_log.py", title="Diagnostic Log", icon="📋"),
]

nav = st.navigation(pages, position="top")
nav.run()

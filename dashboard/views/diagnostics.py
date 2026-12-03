"""Spectral & Kinematic Diagnostics page — Time Waveform, FFT, and Hilbert Envelope."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from data_provider import compute_snapshot_spectra, load_config

config = load_config()
results = st.session_state.get("inference_results")

st.title("Spectral & Kinematic Fault Diagnostics")

if not results:
    st.info(
        "No inference dataset loaded yet. Use **Sidebar → 1. Add Training Data** and "
        "**2. Add Inference Dataset** to inspect real vibration waveforms, FFT, and Envelope spectra."
    )
    st.stop()

records = results["records"]
signals = results["signals"]

# Snapshot scrubber
labels = [f"#{r['snapshot']} — {r['label']} ({'ALARM' if r['is_confirmed'] else ('WARN' if r['is_anomalous'] else 'OK')})" for r in records]
default_idx = next((i for i in range(len(records) - 1, -1, -1) if records[i]["is_confirmed"]), len(records) - 1)

selected_idx = st.selectbox(
    "Select Snapshot to Inspect",
    options=range(len(records)),
    index=default_idx,
    format_func=lambda i: labels[i],
)

rec = records[selected_idx]
signal = signals[rec["snapshot"]]
spec = compute_snapshot_spectra(signal, results["config"])
kin = spec["kinematics"]

# Snapshot Status Metrics
m1, m2, m3, m4 = st.columns(4)
m1.metric("Sensor Health Gate", rec["sensor_status"])
m2.metric("Health Index", f"{rec['health_score']:.1f}%" if rec["health_score"] is not None else "N/A")
m3.metric("Persistence Window", f"{rec['persistence_count']} / {results['trigger_threshold']}")
m4.metric("ML Anomaly Flag", "ANOMALOUS" if rec["is_anomalous"] else "NOMINAL")

# Time-Domain Waveform (downsampled cleanly for responsive rendering if > 8000 samples)
st.subheader("Time-Domain Acceleration Waveform")
step = max(1, len(signal) // 4000)
fs = int(results["config"]["sample_rate"])
time_s = np.arange(0, len(signal), step) / fs
wave_df = pd.DataFrame({"Time (s)": time_s, "Amplitude": signal[::step]})

wave_chart = (
    alt.Chart(wave_df)
    .mark_line(strokeWidth=1.0, color="#64748b")
    .encode(
        x=alt.X("Time (s):Q"),
        y=alt.Y("Amplitude:Q"),
        tooltip=[alt.Tooltip("Time (s):Q", format=".4f"), alt.Tooltip("Amplitude:Q", format=".4f")],
    )
    .properties(height=180)
)
st.altair_chart(wave_chart, width="stretch")

# Frequency range control for zoomed diagnostic inspection
max_freq_nyq = float(fs / 2.0)
col_ctrl1, col_ctrl2 = st.columns([1.0, 2.0])
freq_max = col_ctrl1.slider(
    "Diagnostic Spectrum Max Frequency (Hz)",
    min_value=100.0,
    max_value=max_freq_nyq,
    value=min(500.0, max_freq_nyq),
    step=50.0,
)
col_ctrl2.caption(
    f"Resonance Band for Envelope Filter: **{results['config']['resonance_band'][0]}–"
    f"{results['config']['resonance_band'][1]} Hz** · Shaft Speed: **{results['config']['rpm']} RPM**"
)

col_fft, col_env = st.columns(2)

# --- RAW FFT SPECTRUM WITH 1X, 2X, 3X MARKERS ---
with col_fft:
    st.subheader("Hann-Windowed FFT Spectrum")
    mask_fft = spec["raw_xf"] <= freq_max
    fft_df = pd.DataFrame({"Frequency (Hz)": spec["raw_xf"][mask_fft], "Magnitude": spec["raw_yf"][mask_fft]})

    fft_line = (
        alt.Chart(fft_df)
        .mark_line(color="#3b82f6", strokeWidth=1.5)
        .encode(
            x=alt.X("Frequency (Hz):Q"),
            y=alt.Y("Magnitude:Q"),
            tooltip=[alt.Tooltip("Frequency (Hz):Q", format=".2f"), alt.Tooltip("Magnitude:Q", format=".2f")],
        )
    )

    shaft_markers = pd.DataFrame(
        [
            {"Marker": f"1X ({kin['1X']:.1f} Hz)", "Freq": kin["1X"]},
            {"Marker": f"2X ({kin['2X']:.1f} Hz)", "Freq": kin["2X"]},
            {"Marker": f"3X ({kin['3X']:.1f} Hz)", "Freq": kin["3X"]},
        ]
    )
    shaft_markers = shaft_markers[shaft_markers["Freq"] <= freq_max]
    fft_rules = (
        alt.Chart(shaft_markers)
        .mark_rule(strokeDash=[5, 4], strokeWidth=1.5)
        .encode(
            x="Freq:Q",
            color=alt.Color("Marker:N", legend=alt.Legend(orient="bottom", title="Shaft Harmonics")),
            tooltip=["Marker:N", alt.Tooltip("Freq:Q", format=".2f")],
        )
    )
    st.altair_chart((fft_line + fft_rules).properties(height=320).interactive(), width="stretch")

# --- HILBERT ENVELOPE SPECTRUM WITH BPFO, BPFI, BSF, FTF MARKERS ---
with col_env:
    st.subheader("Hilbert Envelope Spectrum")
    # Skip exact 0 Hz bin in zoomed display when DC is present so bearing peaks remain legible
    mask_env = (spec["env_xf"] > 0.5) & (spec["env_xf"] <= freq_max)
    env_df = pd.DataFrame({"Frequency (Hz)": spec["env_xf"][mask_env], "Magnitude": spec["env_yf"][mask_env]})

    env_line = (
        alt.Chart(env_df)
        .mark_line(color="#8b5cf6", strokeWidth=1.5)
        .encode(
            x=alt.X("Frequency (Hz):Q"),
            y=alt.Y("Magnitude:Q"),
            tooltip=[alt.Tooltip("Frequency (Hz):Q", format=".2f"), alt.Tooltip("Magnitude:Q", format=".2f")],
        )
    )

    bearing_markers = pd.DataFrame(
        [
            {"Marker": f"FTF ({kin['FTF']:.1f} Hz)", "Freq": kin["FTF"]},
            {"Marker": f"BSF ({kin['BSF']:.1f} Hz)", "Freq": kin["BSF"]},
            {"Marker": f"BPFO ({kin['BPFO']:.1f} Hz)", "Freq": kin["BPFO"]},
            {"Marker": f"BPFI ({kin['BPFI']:.1f} Hz)", "Freq": kin["BPFI"]},
        ]
    )
    bearing_markers = bearing_markers[bearing_markers["Freq"] <= freq_max]
    env_rules = (
        alt.Chart(bearing_markers)
        .mark_rule(strokeDash=[5, 4], strokeWidth=1.5)
        .encode(
            x="Freq:Q",
            color=alt.Color("Marker:N", legend=alt.Legend(orient="bottom", title="Bearing Fault Frequencies")),
            tooltip=["Marker:N", alt.Tooltip("Freq:Q", format=".2f")],
        )
    )
    st.altair_chart((env_line + env_rules).properties(height=320).interactive(), width="stretch")

# --- KINEMATIC ATTRIBUTION TABLE ---
st.subheader("Kinematic Fault Attribution (Selected Snapshot)")
flags = spec["fault_flags"]
attr_df = pd.DataFrame(
    [
        {
            "Fault Signature": "Outer Race (BPFO)",
            "Spectrum": "Envelope",
            "Theoretical Hz": round(kin["BPFO"], 2),
            "Peak Matched (±2 Hz)": "MATCHED" if flags.get("Outer_Race_BPFO") else "Clear",
        },
        {
            "Fault Signature": "Inner Race (BPFI)",
            "Spectrum": "Envelope",
            "Theoretical Hz": round(kin["BPFI"], 2),
            "Peak Matched (±2 Hz)": "MATCHED" if flags.get("Inner_Race_BPFI") else "Clear",
        },
        {
            "Fault Signature": "Cage Defect (FTF)",
            "Spectrum": "Envelope",
            "Theoretical Hz": round(kin["FTF"], 2),
            "Peak Matched (±2 Hz)": "MATCHED" if flags.get("Cage_Defect_FTF") else "Clear",
        },
        {
            "Fault Signature": "Rolling Element (BSF)",
            "Spectrum": "Envelope",
            "Theoretical Hz": round(kin["BSF"], 2),
            "Peak Matched (±2 Hz)": "MATCHED" if flags.get("Rolling_Element_BSF") else "Clear",
        },
        {
            "Fault Signature": "Unbalance (1X RPM)",
            "Spectrum": "Raw FFT",
            "Theoretical Hz": round(kin["1X"], 2),
            "Peak Matched (±2 Hz)": "MATCHED" if flags.get("Unbalance_1X_RPM") else "Clear",
        },
        {
            "Fault Signature": "Misalignment (2X RPM)",
            "Spectrum": "Raw FFT",
            "Theoretical Hz": round(kin["2X"], 2),
            "Peak Matched (±2 Hz)": "MATCHED" if flags.get("Misalignment_2X_RPM") else "Clear",
        },
    ]
)
st.dataframe(attr_df, hide_index=True, width="stretch")

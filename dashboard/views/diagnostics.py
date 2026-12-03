"""Page 2 — Physical Diagnosis: STFT Spectrogram, Hilbert Envelope & Kinematic Attribution."""

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from data_provider import compute_snapshot_spectra

results = st.session_state.get("inference_results")

st.title("Physical Diagnosis — STFT & Hilbert Envelope")

if not results:
    st.info(
        "No active dataset run. Select a bearing in **Sidebar → 1. Select Bearing Run (XJTU-SY)** "
        "or upload files in Option 2 to inspect STFT spectrograms and kinematic envelope spectra."
    )
    st.stop()

records = results["records"]
signals = results["signals"]
cfg = results["config"]
band_medians = results["baseline_meta"].get("baseline_band_medians")

labels = [
    f"#{r['snapshot']} — {r['label']} ({'ALARM' if r['is_confirmed'] else ('WARN' if r['is_anomalous'] else 'OK')})"
    for r in records
]
# Default to penultimate severe snapshot if available (before final peak dropoff) or latest alarm
default_idx = max(0, len(records) - 2) if len(records) > 2 else len(records) - 1
selected_idx = st.selectbox(
    "Inspect Snapshot",
    options=range(len(records)),
    index=default_idx,
    format_func=lambda i: labels[i],
)

rec = records[selected_idx]
signal = signals[rec["snapshot"]]
spec = compute_snapshot_spectra(signal, cfg, baseline_band_medians=band_medians)
kin = spec["kinematics"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Sensor Gate", rec["sensor_status"])
m2.metric("Health Index", f"{rec['health_score']:.1f}%" if rec["health_score"] is not None else "N/A")
m3.metric("Persistence", f"{rec['persistence_count']} / {results['trigger_threshold']}")
m4.metric("Dominant Fault", spec["dominant_fault"])

# --- STFT SPECTROGRAM (JUSTIFYING THE RESONANCE BAND) ---
st.subheader("STFT Spectrogram & Structural Resonance Band")
fig, ax = plt.subplots(figsize=(11, 3.0), constrained_layout=True)
mesh = ax.pcolormesh(spec["stft_t"], spec["stft_f"], spec["stft_db"], shading="gouraud", cmap="inferno")
low_hz, high_hz = cfg["resonance_band"]
ax.axhline(low_hz, color="#22d3ee", linestyle="--", linewidth=1.4, label=f"Resonance Band ({low_hz}–{high_hz} Hz)")
ax.axhline(high_hz, color="#22d3ee", linestyle="--", linewidth=1.4)
ax.set_ylabel("Frequency (Hz)")
ax.set_xlabel("Time within Snapshot (s)")
ax.set_title(f"Snapshot #{rec['snapshot']} ({rec['label']}) — Short-Time Fourier Transform (dB)")
ax.legend(loc="upper right", fontsize=8.5)
fig.colorbar(mesh, ax=ax, label="Power (dB)")
st.pyplot(fig, width="stretch")
plt.close(fig)

st.divider()

# --- HILBERT ENVELOPE & RAW FFT SPECTRA ---
max_nyq = float(cfg["sample_rate"]) / 2.0
freq_max = st.slider(
    "Diagnostic Spectrum Zoom Ceiling (Hz)",
    min_value=100.0,
    max_value=min(1500.0, max_nyq),
    value=min(450.0, max_nyq),
    step=50.0,
)

col_env, col_fft = st.columns(2)

with col_env:
    st.subheader(f"Hilbert Envelope Spectrum ({low_hz}–{high_hz} Hz)")
    mask_env = (spec["env_xf"] >= 1.0) & (spec["env_xf"] <= freq_max)
    env_df = pd.DataFrame({"Frequency (Hz)": spec["env_xf"][mask_env], "Amplitude (g)": spec["env_yf"][mask_env]})

    env_line = (
        alt.Chart(env_df)
        .mark_line(color="#7c3aed", strokeWidth=1.5)
        .encode(
            x=alt.X("Frequency (Hz):Q"),
            y=alt.Y("Amplitude (g):Q"),
            tooltip=[alt.Tooltip("Frequency (Hz):Q", format=".2f"), alt.Tooltip("Amplitude (g):Q", format=".4f")],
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
        .mark_rule(strokeDash=[5, 4], strokeWidth=1.6)
        .encode(
            x="Freq:Q",
            color=alt.Color("Marker:N", legend=alt.Legend(orient="bottom", title="Bearing Fault Frequencies")),
            tooltip=["Marker:N", alt.Tooltip("Freq:Q", format=".2f")],
        )
    )
    st.altair_chart((env_line + env_rules).properties(height=320).interactive(), width="stretch")

with col_fft:
    st.subheader("Raw Hann-Windowed FFT Spectrum")
    mask_fft = (spec["raw_xf"] >= 1.0) & (spec["raw_xf"] <= freq_max)
    fft_df = pd.DataFrame({"Frequency (Hz)": spec["raw_xf"][mask_fft], "Amplitude (g)": spec["raw_yf"][mask_fft]})

    fft_line = (
        alt.Chart(fft_df)
        .mark_line(color="#2563eb", strokeWidth=1.5)
        .encode(
            x=alt.X("Frequency (Hz):Q"),
            y=alt.Y("Amplitude (g):Q"),
            tooltip=[alt.Tooltip("Frequency (Hz):Q", format=".2f"), alt.Tooltip("Amplitude (g):Q", format=".4f")],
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
        .mark_rule(strokeDash=[5, 4], strokeWidth=1.6)
        .encode(
            x="Freq:Q",
            color=alt.Color("Marker:N", legend=alt.Legend(orient="bottom", title="Shaft Harmonics")),
            tooltip=["Marker:N", alt.Tooltip("Freq:Q", format=".2f")],
        )
    )
    st.altair_chart((fft_line + fft_rules).properties(height=320).interactive(), width="stretch")

# --- KINEMATIC ENERGY GROWTH TABLE ---
st.subheader("Baseline-Relative Kinematic Band Growth")
ratios = spec["growth_ratios"]
flags = spec["fault_flags"]

attr_df = pd.DataFrame(
    [
        {
            "Fault Component": "Outer Race (BPFO, 1x–3x)",
            "Spectrum": "Hilbert Envelope",
            "Fundamental (Hz)": round(kin["BPFO"], 2),
            "Growth vs Baseline": f"{ratios['Outer_Race_BPFO']:.1f}x",
            "Attributed": "ACTIVE" if flags["Outer_Race_BPFO"] else "Clear",
        },
        {
            "Fault Component": "Inner Race (BPFI, 1x–3x ± 1X)",
            "Spectrum": "Hilbert Envelope",
            "Fundamental (Hz)": round(kin["BPFI"], 2),
            "Growth vs Baseline": f"{ratios['Inner_Race_BPFI']:.1f}x",
            "Attributed": "ACTIVE" if flags["Inner_Race_BPFI"] else "Clear",
        },
        {
            "Fault Component": "Cage Defect (FTF, 1x–2x)",
            "Spectrum": "Hilbert Envelope",
            "Fundamental (Hz)": round(kin["FTF"], 2),
            "Growth vs Baseline": f"{ratios['Cage_Defect_FTF']:.1f}x",
            "Attributed": "ACTIVE" if flags["Cage_Defect_FTF"] else "Clear",
        },
        {
            "Fault Component": "Rolling Element (BSF, 1x–2x)",
            "Spectrum": "Hilbert Envelope",
            "Fundamental (Hz)": round(kin["BSF"], 2),
            "Growth vs Baseline": f"{ratios['Rolling_Element_BSF']:.1f}x",
            "Attributed": "ACTIVE" if flags["Rolling_Element_BSF"] else "Clear",
        },
        {
            "Fault Component": "Unbalance (1X RPM)",
            "Spectrum": "Raw FFT",
            "Fundamental (Hz)": round(kin["1X"], 2),
            "Growth vs Baseline": f"{ratios['Unbalance_1X_RPM']:.1f}x",
            "Attributed": "ACTIVE" if flags["Unbalance_1X_RPM"] else "Clear",
        },
        {
            "Fault Component": "Misalignment (2X RPM)",
            "Spectrum": "Raw FFT",
            "Fundamental (Hz)": round(kin["2X"], 2),
            "Growth vs Baseline": f"{ratios['Misalignment_2X_RPM']:.1f}x",
            "Attributed": "ACTIVE" if flags["Misalignment_2X_RPM"] else "Clear",
        },
    ]
)
st.dataframe(attr_df, hide_index=True, width="stretch")

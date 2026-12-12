"""Page 2 — Physical Diagnosis: Kinematic Attribution, Hilbert Envelope, Raw FFT & STFT."""

import altair as alt
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from data_provider import compute_snapshot_spectra

results = st.session_state.get("inference_results")

st.title("Physical Diagnosis — Kinematic Attribution & Spectra")

if not results:
    st.info(
        "No active monitoring run. Use **Sidebar → Workflow A (Custom 3-Step Diagnosis)** or "
        "**Workflow B (1-Click XJTU-SY Benchmark)** to load data before inspecting physical spectra."
    )
    st.stop()

records = results["records"]
cfg = results["config"]
is_dual_axis = results.get("axis_mode") == "Dual-Axis OR"

labels = [
    f"#{r['snapshot']} — {r['label']} [{'ALARM' if r['is_confirmed'] else ('WARN' if r['is_anomalous'] else 'OK')}]"
    for r in records
]

run_sig = f"{results.get('run_source', '')}_{results.get('ran_at', '')}"
default_idx = max(0, len(records) - 2) if len(records) > 2 else len(records) - 1
if st.session_state.get("diag_run_sig") != run_sig:
    st.session_state["diag_run_sig"] = run_sig
    st.session_state["diag_snap_idx"] = default_idx

first_alarm_idx = next((i for i, r in enumerate(records) if r["is_confirmed"]), None)

ctrl1, ctrl2, ctrl3 = st.columns([2.2, 1.0, 1.0])
if ctrl2.button("First Alarm", disabled=(first_alarm_idx is None), width="stretch", key="diag_jump_first"):
    st.session_state["diag_snap_idx"] = first_alarm_idx
if ctrl3.button("Penultimate", width="stretch", key="diag_jump_penult"):
    st.session_state["diag_snap_idx"] = default_idx

cur_idx = min(int(st.session_state.get("diag_snap_idx", default_idx)), len(records) - 1)
selected_idx = ctrl1.selectbox(
    "Inspect Snapshot",
    options=range(len(records)),
    index=cur_idx,
    format_func=lambda i: labels[i],
    key="diag_snap_select",
)
st.session_state["diag_snap_idx"] = selected_idx
rec = records[selected_idx]

if is_dual_axis:
    axis_choice = st.radio(
        "Physical Axis to Inspect",
        options=["Auto (Worst-Case)", "Horizontal_vibration_signals", "Vertical_vibration_signals"],
        index=0,
        horizontal=True,
        key="diag_axis_choice",
    )
    if axis_choice == "Horizontal_vibration_signals":
        inspect_axis = "Horizontal"
    elif axis_choice == "Vertical_vibration_signals":
        inspect_axis = "Vertical"
    else:
        inspect_axis = rec.get("active_detail_axis", "Horizontal")

    axis_bundle = results["h_results"] if inspect_axis == "Horizontal" else results["v_results"]
    axis_rec = axis_bundle["records"][selected_idx]
    signal = axis_bundle["signals"][rec["snapshot"]]
    band_medians = axis_bundle["baseline_meta"].get("baseline_band_medians")
    st.caption(
        f"Inspecting `{inspect_axis}` axis · Triggered Axis (OR): `{rec.get('triggered_axis', 'None')}`"
    )
else:
    axis_rec = rec
    signal = results["signals"][rec["snapshot"]]
    band_medians = results["baseline_meta"].get("baseline_band_medians")

if not axis_rec["sensor_valid"]:
    st.error(f"Snapshot #{rec['snapshot']} rejected by Layer 1 Sensor Gate: `{axis_rec['sensor_status']}`.")
    st.stop()

spec = compute_snapshot_spectra(signal, cfg, baseline_band_medians=band_medians)
kin = spec["kinematics"]
sec_faults = spec.get("secondary_active_faults", [])

# --- 4 KPI CARDS ---
m1, m2, m3, m4 = st.columns(4)
m1.metric("Sensor Gate", axis_rec["sensor_status"])
m2.metric("Health Index", f"{rec['health_score']:.1f}%" if rec["health_score"] is not None else "N/A")
m3.metric("Persistence (M/5)", f"{rec['persistence_count']} / {results['trigger_threshold']}")
m4.metric("Primary Attributed Fault", spec["dominant_fault"])

if sec_faults:
    st.caption(f"Secondary Active Faults (above noise-floor guard): `{', '.join(sec_faults)}`")

st.divider()

# --- SECTION 1 (TOP PRIORITY): BASELINE-RELATIVE KINEMATIC BAND GROWTH TABLE ---
st.subheader("1. Baseline-Relative Kinematic Band Growth")
ratios = spec["growth_ratios"]
flags = spec["fault_flags"]
dominant = spec["dominant_fault"]

fault_rows_spec = [
    ("Outer_Race_BPFO", "Outer Race (BPFO, 1x–3x)", "Hilbert Envelope", kin["BPFO"]),
    ("Inner_Race_BPFI", "Inner Race (BPFI, 1x–3x ± 1X)", "Hilbert Envelope", kin["BPFI"]),
    ("Cage_Defect_FTF", "Cage Defect (FTF, 1x–2x)", "Hilbert Envelope", kin["FTF"]),
    ("Rolling_Element_BSF", "Rolling Element (BSF, 1x–2x)", "Hilbert Envelope", kin["BSF"]),
    ("Unbalance_1X_RPM", "Unbalance (1X RPM)", "Raw FFT", kin["1X"]),
    ("Misalignment_2X_RPM", "Misalignment (2X RPM)", "Raw FFT", kin["2X"]),
]

table_rows = []
for key, label, spectrum_src, fund_hz in fault_rows_spec:
    if key == dominant and flags.get(key, False):
        status = "Primary"
    elif flags.get(key, False):
        status = "Secondary Active"
    else:
        status = "Clear"
    table_rows.append(
        {
            "Fault Component": label,
            "Spectrum": spectrum_src,
            "Fundamental (Hz)": round(fund_hz, 2),
            "Growth vs Baseline": f"{ratios[key]:.2f}x",
            "Status": status,
        }
    )

attr_df = pd.DataFrame(table_rows)


def _style_status_row(row: pd.Series) -> list[str]:
    if row["Status"] == "Primary":
        return ["background-color: rgba(239, 68, 68, 0.14); font-weight: 600;"] * len(row)
    if row["Status"] == "Secondary Active":
        return ["background-color: rgba(245, 158, 11, 0.14);"] * len(row)
    return [""] * len(row)


st.dataframe(attr_df.style.apply(_style_status_row, axis=1), hide_index=True, width="stretch")

st.divider()

# --- SECTION 2: SIDE-BY-SIDE HILBERT ENVELOPE & RAW FFT SPECTRA ---
st.subheader("2. Hilbert Envelope & Raw FFT Spectra")
low_hz, high_hz = cfg["resonance_band"]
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
    st.markdown(f"**Hilbert Envelope Spectrum ({low_hz}–{high_hz} Hz)**")
    st.caption("DC-removed envelope demodulation inside the structural resonance band, overlaid with theoretical bearing fault frequencies.")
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
    st.markdown("**Raw Hann-Windowed FFT Spectrum**")
    st.caption("Coherent-gain normalized low-frequency spectrum highlighting 1X–3X shaft rotational harmonics.")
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

st.divider()

# --- SECTION 3: STFT SPECTROGRAM & STRUCTURAL RESONANCE BAND ---
st.subheader("3. STFT Spectrogram & Structural Resonance Band")
fig, ax = plt.subplots(figsize=(11, 3.0), constrained_layout=True)
mesh = ax.pcolormesh(spec["stft_t"], spec["stft_f"], spec["stft_db"], shading="gouraud", cmap="inferno")
ax.axhline(low_hz, color="#22d3ee", linestyle="--", linewidth=1.4, label=f"Resonance Band ({low_hz}–{high_hz} Hz)")
ax.axhline(high_hz, color="#22d3ee", linestyle="--", linewidth=1.4)
ax.set_ylabel("Frequency (Hz)")
ax.set_xlabel("Time within Snapshot (s)")
ax.set_title(f"Snapshot #{rec['snapshot']} ({rec['label']}) — Short-Time Fourier Transform (dB)")
ax.legend(loc="upper right", fontsize=8.5)
fig.colorbar(mesh, ax=ax, label="Power (dB)")
st.pyplot(fig, width="stretch")
plt.close(fig)

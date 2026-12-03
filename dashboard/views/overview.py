"""Overview & Degradation Trends page — Baseline Comparison, % Increase, and Health Index."""

import altair as alt
import pandas as pd
import streamlit as st

from data_provider import (
    FEATURE_NAMES,
    compute_kinematic_frequencies,
    load_baseline_meta,
    load_config,
)

config = load_config()
baseline_meta = load_baseline_meta()
results = st.session_state.get("inference_results")
kinematics = compute_kinematic_frequencies(config)

st.title("Condition Monitoring Overview & Degradation Trends")
st.caption(
    f"Asset **{config['machine_id']}** · Speed **{config['rpm']} RPM** (`1X = {kinematics['1X']:.2f} Hz`) · "
    f"Sampling **{config['sample_rate']} Hz** · Bearing `{config['bearing_geom']['n_rollers']} balls, "
    f"d={config['bearing_geom']['roller_diameter']} mm, D={config['bearing_geom']['pitch_diameter']} mm`"
)

if not results:
    # Clean onboarding & baseline state without any simulated/hardcoded numbers
    col_info, col_kin = st.columns([1.4, 1.0])

    with col_info:
        st.subheader("Workflow Status")
        if baseline_meta:
            st.success(
                f"Healthy baseline is calibrated from **{baseline_meta['n_blocks']} blocks** "
                f"(trained `{baseline_meta['trained_at'][:19]} UTC`). "
                "Upload an inference dataset in **Sidebar → 2. Add Inference Dataset** to visualize live diagnostics."
            )
            base_df = pd.DataFrame(
                {
                    "Feature": baseline_meta["feature_names"],
                    "Baseline Mean": [round(v, 4) for v in baseline_meta["baseline_mean"]],
                    "Baseline Std": [round(v, 4) for v in baseline_meta["baseline_std"]],
                }
            )
            st.markdown("**Calibrated Baseline Feature Matrix**")
            st.dataframe(base_df, hide_index=True, width="stretch")
        else:
            st.info(
                "No baseline or inference dataset loaded yet.\n\n"
                "**Getting Started (Left Sidebar):**\n"
                "1. **3. Bearing & Machine Config** — Verify RPM, sampling rate, and bearing geometry (`config.json`).\n"
                "2. **1. Add Training Data** — Upload healthy `.csv` or `.mat` vibration files to calibrate the baseline.\n"
                "3. **2. Add Inference Dataset** — Upload monitoring or run-to-failure files to evaluate health & faults."
            )

    with col_kin:
        st.subheader("Configured Bearing Kinematics")
        kin_df = pd.DataFrame(
            [
                {"Component": "1X Shaft Speed", "Frequency (Hz)": round(kinematics["1X"], 2), "Fault Mechanism": "Unbalance / Bent Shaft"},
                {"Component": "2X Shaft Harmonic", "Frequency (Hz)": round(kinematics["2X"], 2), "Fault Mechanism": "Misalignment / Looseness"},
                {"Component": "FTF (Cage)", "Frequency (Hz)": round(kinematics["FTF"], 2), "Fault Mechanism": "Cage Wear / Fracture"},
                {"Component": "BSF (Ball Spin)", "Frequency (Hz)": round(kinematics["BSF"], 2), "Fault Mechanism": "Rolling Element Defect"},
                {"Component": "BPFO (Outer Race)", "Frequency (Hz)": round(kinematics["BPFO"], 2), "Fault Mechanism": "Outer Race Spall"},
                {"Component": "BPFI (Inner Race)", "Frequency (Hz)": round(kinematics["BPFI"], 2), "Fault Mechanism": "Inner Race Spall"},
            ]
        )
        st.dataframe(kin_df, hide_index=True, width="stretch")
    st.stop()

# --- LIVE INFERENCE RESULTS VIEW ---
records = results["records"]
valid_records = [r for r in records if r["sensor_valid"]]

if not valid_records:
    st.error("All evaluated snapshots failed the Sensor Health Gate. Inspect the Diagnostic Log page for error reasons.")
    st.stop()

latest = valid_records[-1]
first_health = valid_records[0]["health_score"]
health_delta = round(latest["health_score"] - first_health, 1)

confirmed_faults = [
    k for k, v in latest["fault_flags"].items() if v
]
all_confirmed_ever = sorted(
    {k for r in valid_records if r["is_confirmed"] for k, v in r["fault_flags"].items() if v}
)

if latest["is_confirmed"]:
    pipeline_state = "CONFIRMED FAULT"
elif latest["is_anomalous"]:
    pipeline_state = f"TRANSIENT ({latest['persistence_count']}/{results['trigger_threshold']})"
else:
    pipeline_state = "NOMINAL"

# Executive KPI Row
k1, k2, k3, k4 = st.columns(4)
k1.metric("Latest Health Index", f"{latest['health_score']:.1f}%", delta=f"{health_delta:+.1f}% vs start")
k2.metric("Pipeline State", pipeline_state)
k3.metric("Trend Status", latest["trend_status"])
k4.metric(
    "Active Kinematic Fault",
    ", ".join(confirmed_faults) if confirmed_faults else ("Historical Match" if all_confirmed_ever else "None"),
    delta=f"{sum(1 for r in valid_records if r['is_confirmed'])} confirmed frames",
    delta_color="off",
)

st.divider()

# --- FEATURE MATRIX COMPARISON (% INCREASE VS BASELINE) ---
st.subheader("Feature Matrix vs. Healthy Baseline (% Change)")

snap_options = {f"#{r['snapshot']} — {r['label']}": r for r in valid_records}
selected_label = st.selectbox(
    "Inspect Snapshot Against Baseline",
    options=list(snap_options.keys()),
    index=len(snap_options) - 1,
)
inspected = snap_options[selected_label]
base_means = results["baseline_meta"]["baseline_mean"]

comp_rows = []
for fname, b_val in zip(FEATURE_NAMES, base_means):
    cur_val = inspected["features"][fname]
    pct = inspected["pct_change"][fname]
    comp_rows.append(
        {
            "Feature": fname,
            "Baseline Mean": b_val,
            "Snapshot Value": cur_val,
            "% Change vs Baseline": pct,
        }
    )
comp_df = pd.DataFrame(comp_rows)

col_chart, col_tbl = st.columns([1.2, 1.0])
with col_chart:
    bar = (
        alt.Chart(comp_df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("% Change vs Baseline:Q", title="% Change from Baseline"),
            y=alt.Y("Feature:N", sort=FEATURE_NAMES, title=None),
            color=alt.condition(
                alt.datum["% Change vs Baseline"] > 0,
                alt.value("#ef4444"),
                alt.value("#10b981"),
            ),
            tooltip=[
                alt.Tooltip("Feature:N"),
                alt.Tooltip("Baseline Mean:Q", format=".4f"),
                alt.Tooltip("Snapshot Value:Q", format=".4f"),
                alt.Tooltip("% Change vs Baseline:Q", format="+.2f"),
            ],
        )
        .properties(height=280)
    )
    zero_rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#888", strokeDash=[4, 4]).encode(x="x:Q")
    st.altair_chart(bar + zero_rule, width="stretch")

with col_tbl:
    display_df = comp_df.copy()
    display_df["Baseline Mean"] = display_df["Baseline Mean"].map(lambda x: f"{x:.4f}")
    display_df["Snapshot Value"] = display_df["Snapshot Value"].map(lambda x: f"{x:.4f}")
    display_df["% Change vs Baseline"] = display_df["% Change vs Baseline"].map(lambda x: f"{x:+.2f}%")
    st.dataframe(display_df, hide_index=True, width="stretch", height=285)

st.divider()

# --- DEGRADATION TRENDS ACROSS TIME ---
st.subheader("Degradation & Condition Indicator Trends")

trend_rows = []
for r in valid_records:
    row = {
        "Snapshot": r["snapshot"],
        "Label": r["label"],
        "Health Score (%)": r["health_score"],
        "State": "Confirmed Fault" if r["is_confirmed"] else ("Transient Anomaly" if r["is_anomalous"] else "Nominal"),
    }
    for fname in FEATURE_NAMES:
        row[f"{fname} (%Δ)"] = r["pct_change"][fname]
        row[fname] = r["features"][fname]
    trend_rows.append(row)

trend_df = pd.DataFrame(trend_rows)

col_h, col_f = st.columns(2)
with col_h:
    st.markdown("**Health Index Trajectory (%)**")
    health_line = (
        alt.Chart(trend_df)
        .mark_line(color="#3b82f6", strokeWidth=2.5)
        .encode(
            x=alt.X("Snapshot:Q", title="Snapshot Index"),
            y=alt.Y("Health Score (%):Q", scale=alt.Scale(domain=[0, 105])),
        )
    )
    health_pts = (
        alt.Chart(trend_df)
        .mark_circle(size=55)
        .encode(
            x="Snapshot:Q",
            y="Health Score (%):Q",
            color=alt.Color(
                "State:N",
                scale=alt.Scale(
                    domain=["Nominal", "Transient Anomaly", "Confirmed Fault"],
                    range=["#10b981", "#f59e0b", "#ef4444"],
                ),
            ),
            tooltip=["Snapshot:Q", "Label:N", alt.Tooltip("Health Score (%):Q", format=".1f"), "State:N"],
        )
    )
    st.altair_chart((health_line + health_pts).properties(height=300), width="stretch")

with col_f:
    selected_features = st.multiselect(
        "Features to Plot (% Change vs. Baseline)",
        options=FEATURE_NAMES,
        default=["RMS", "Kurtosis", "Crest Factor", "HF Energy"],
    )
    if selected_features:
        melt_cols = [f"{f} (%Δ)" for f in selected_features]
        melted = trend_df.melt(
            id_vars=["Snapshot", "Label"],
            value_vars=melt_cols,
            var_name="Indicator",
            value_name="% Change",
        )
        feat_chart = (
            alt.Chart(melted)
            .mark_line(strokeWidth=2)
            .encode(
                x=alt.X("Snapshot:Q", title="Snapshot Index"),
                y=alt.Y("% Change:Q", title="% Change vs. Baseline"),
                color="Indicator:N",
                tooltip=["Snapshot:Q", "Label:N", "Indicator:N", alt.Tooltip("% Change:Q", format="+.2f")],
            )
            .properties(height=260)
        )
        st.altair_chart(feat_chart, width="stretch")
    else:
        st.info("Select one or more features above to display % change trends.")

if all_confirmed_ever:
    st.warning(
        f"Confirmed kinematic fault matches observed across this dataset: **{', '.join(all_confirmed_ever)}**. "
        "Open **Spectral & Kinematics** in the top navigation bar to inspect the supporting FFT & Envelope peaks."
    )

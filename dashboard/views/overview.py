"""Page 1 — Asset Health & Trend: Statistical HI, PCA T2/Q Gates, and % Feature Change vs. Baseline."""

import altair as alt
import pandas as pd
import streamlit as st

from data_provider import FEATURE_NAMES, compute_kinematic_frequencies, load_config

config = load_config()
results = st.session_state.get("inference_results")
kinematics = compute_kinematic_frequencies(config)

st.title("Asset Health & Degradation Trend")
st.caption(
    f"Asset **{config['machine_id']}** · `{config['rpm']} RPM` (`1X = {kinematics['1X']:.2f} Hz`) · "
    f"`{config['sample_rate']} Hz` · Resonance Band `{config['resonance_band'][0]}–{config['resonance_band'][1]} Hz`"
)

if not results:
    c1, c2 = st.columns([1.3, 1.0])
    with c1:
        st.info(
            "Select a bearing run in **Sidebar → 1. Select Bearing Run (XJTU-SY)** and click "
            "**Run 5-Layer Pipeline** (or upload custom `.csv`/`.mat` files in Option 2)."
        )
    with c2:
        kin_df = pd.DataFrame(
            [
                {"Component": "1X Shaft Speed", "Hz": round(kinematics["1X"], 2), "Fault Mechanism": "Unbalance / Shaft Bow"},
                {"Component": "2X Harmonic", "Hz": round(kinematics["2X"], 2), "Fault Mechanism": "Misalignment / Looseness"},
                {"Component": "FTF (Cage)", "Hz": round(kinematics["FTF"], 2), "Fault Mechanism": "Cage Wear / Fracture"},
                {"Component": "BSF (Ball)", "Hz": round(kinematics["BSF"], 2), "Fault Mechanism": "Rolling Element Defect"},
                {"Component": "BPFO (Outer)", "Hz": round(kinematics["BPFO"], 2), "Fault Mechanism": "Outer Race Spall"},
                {"Component": "BPFI (Inner)", "Hz": round(kinematics["BPFI"], 2), "Fault Mechanism": "Inner Race Spall"},
            ]
        )
        st.dataframe(kin_df, hide_index=True, width="stretch")
    st.stop()

records = results["records"]
valid_records = [r for r in records if r["sensor_valid"]]
if not valid_records:
    st.error("All snapshots were rejected by Layer 1 Sensor Health Gate.")
    st.stop()

latest = valid_records[-1]
first_alarm = next((r["snapshot"] for r in valid_records if r["is_confirmed"]), None)
confirmed_count = sum(1 for r in valid_records if r["is_confirmed"])
healthy_base_n = results["baseline_meta"]["n_blocks"]
healthy_far = sum(1 for r in valid_records[:healthy_base_n] if r["is_confirmed"]) / max(1, healthy_base_n) * 100.0

if latest["is_confirmed"]:
    gate_state = "PERSISTENT ALARM"
elif latest["is_anomalous"]:
    gate_state = f"TRANSIENT ({latest['persistence_count']}/{results['trigger_threshold']})"
else:
    gate_state = "NOMINAL"

# Executive KPI Strip
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Statistical Health Index", f"{latest['health_score']:.1f}%", delta=f"{latest['health_score'] - valid_records[0]['health_score']:+.1f}% vs start")
k2.metric("Layer 3 Gate State", gate_state, delta=f"Baseline FAR: {healthy_far:.1f}%", delta_color="off")
k3.metric("Trend Direction", latest["trend_status"])
k4.metric("Inception Snapshot", f"#{first_alarm}" if first_alarm else "None", delta=f"{confirmed_count} confirmed frames", delta_color="off")
k5.metric("Primary Attributed Fault", latest["dominant_fault"])

st.divider()

# --- HEALTH INDEX & PCA T2/Q TRAJECTORIES ---
trend_rows = []
for r in valid_records:
    row = {
        "Snapshot": r["snapshot"],
        "Label": r["label"],
        "Health Index (%)": r["health_score"],
        "T2 / T2_lim": r["t2_norm"],
        "Q / Q_lim": r["q_norm"],
        "State": "Confirmed Alarm" if r["is_confirmed"] else ("Transient (>99%)" if r["is_anomalous"] else "Nominal"),
    }
    for fname in FEATURE_NAMES:
        row[f"{fname} (%Δ)"] = r["pct_change"][fname]
    trend_rows.append(row)
trend_df = pd.DataFrame(trend_rows)

col_hi, col_stat = st.columns(2)
with col_hi:
    st.subheader("Smoothed Statistical Health Index (%)")
    hi_line = (
        alt.Chart(trend_df)
        .mark_line(color="#2563eb", strokeWidth=2.4)
        .encode(x=alt.X("Snapshot:Q", title="Snapshot Index (min)"), y=alt.Y("Health Index (%):Q", scale=alt.Scale(domain=[0, 105])))
    )
    hi_pts = (
        alt.Chart(trend_df)
        .mark_circle(size=45)
        .encode(
            x="Snapshot:Q",
            y="Health Index (%):Q",
            color=alt.Color(
                "State:N",
                scale=alt.Scale(
                    domain=["Nominal", "Transient (>99%)", "Confirmed Alarm"],
                    range=["#10b981", "#f59e0b", "#ef4444"],
                ),
            ),
            tooltip=["Snapshot:Q", "Label:N", alt.Tooltip("Health Index (%):Q", format=".1f"), "State:N"],
        )
    )
    st.altair_chart((hi_line + hi_pts).properties(height=290), width="stretch")

with col_stat:
    st.subheader("PCA Hotelling T² & Q-Residual (Normalized to 99% Limit)")
    stat_melt = trend_df.melt(
        id_vars=["Snapshot", "Label"],
        value_vars=["T2 / T2_lim", "Q / Q_lim"],
        var_name="Statistic",
        value_name="Normalized Value",
    )
    stat_line = (
        alt.Chart(stat_melt)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("Snapshot:Q", title="Snapshot Index (min)"),
            y=alt.Y("Normalized Value:Q", scale=alt.Scale(type="symlog"), title="Ratio to 99% Limit (log)"),
            color="Statistic:N",
            tooltip=["Snapshot:Q", "Label:N", "Statistic:N", alt.Tooltip("Normalized Value:Q", format=".2f")],
        )
    )
    limit_rule = alt.Chart(pd.DataFrame({"y": [1.0]})).mark_rule(color="#ef4444", strokeDash=[5, 4]).encode(y="y:Q")
    st.altair_chart((stat_line + limit_rule).properties(height=290), width="stretch")

st.divider()

# --- BASELINE VS. SNAPSHOT FEATURE MATRIX (% CHANGE) ---
st.subheader("Feature Matrix Comparison vs. Healthy Baseline (% Increase)")
snap_options = {f"#{r['snapshot']} — {r['label']}": r for r in valid_records}
selected_label = st.selectbox("Select Snapshot to Compare Against Baseline", options=list(snap_options.keys()), index=len(snap_options) - 1)
inspected = snap_options[selected_label]
base_means = results["baseline_meta"]["baseline_mean"]

comp_df = pd.DataFrame(
    [
        {
            "Feature": fname,
            "Baseline Mean": b_val,
            "Snapshot Value": inspected["features"][fname],
            "% Change vs Baseline": inspected["pct_change"][fname],
        }
        for fname, b_val in zip(FEATURE_NAMES, base_means)
    ]
)

col_bar, col_tbl = st.columns([1.2, 1.0])
with col_bar:
    bar = (
        alt.Chart(comp_df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("% Change vs Baseline:Q", title="% Change from Baseline"),
            y=alt.Y("Feature:N", sort=FEATURE_NAMES, title=None),
            color=alt.condition(alt.datum["% Change vs Baseline"] > 0, alt.value("#ef4444"), alt.value("#10b981")),
            tooltip=[
                "Feature:N",
                alt.Tooltip("Baseline Mean:Q", format=".4f"),
                alt.Tooltip("Snapshot Value:Q", format=".4f"),
                alt.Tooltip("% Change vs Baseline:Q", format="+.2f"),
            ],
        )
        .properties(height=270)
    )
    st.altair_chart(bar, width="stretch")

with col_tbl:
    disp_df = comp_df.copy()
    disp_df["Baseline Mean"] = disp_df["Baseline Mean"].map(lambda x: f"{x:.4f}")
    disp_df["Snapshot Value"] = disp_df["Snapshot Value"].map(lambda x: f"{x:.4f}")
    disp_df["% Change vs Baseline"] = disp_df["% Change vs Baseline"].map(lambda x: f"{x:+.2f}%")
    st.dataframe(disp_df, hide_index=True, width="stretch", height=275)

# Multi-feature % change trend over run
selected_features = st.multiselect(
    "Track Individual Condition Indicators (% Change vs. Baseline)",
    options=FEATURE_NAMES,
    default=["RMS", "Kurtosis", "Crest Factor", "HF Band RMS"],
)
if selected_features:
    melted = trend_df.melt(
        id_vars=["Snapshot", "Label"],
        value_vars=[f"{f} (%Δ)" for f in selected_features],
        var_name="Indicator",
        value_name="% Change",
    )
    feat_chart = (
        alt.Chart(melted)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("Snapshot:Q", title="Snapshot Index (min)"),
            y=alt.Y("% Change:Q", title="% Change vs. Baseline"),
            color="Indicator:N",
            tooltip=["Snapshot:Q", "Label:N", "Indicator:N", alt.Tooltip("% Change:Q", format="+.2f")],
        )
        .properties(height=250)
    )
    st.altair_chart(feat_chart, width="stretch")

# Collapsible Frame Audit & CSV Export
with st.expander("Frame-by-Frame Diagnostic Audit Table & CSV Export"):
    audit_rows = [
        {
            "Snapshot": r["snapshot"],
            "File": r["label"],
            "Sensor Gate": r["sensor_status"],
            "Health (%)": r["health_score"],
            "T2/Lim": r["t2_norm"],
            "Q/Lim": r["q_norm"],
            "Confirmed Alarm": r["is_confirmed"],
            "Dominant Fault": r["dominant_fault"],
            **{f: round(r["features"][f], 4) if pd.notna(r["features"][f]) else None for f in FEATURE_NAMES},
        }
        for r in records
    ]
    audit_df = pd.DataFrame(audit_rows)
    st.dataframe(audit_df, hide_index=True, width="stretch", height=320)
    st.download_button(
        "Download Diagnostic Report (CSV)",
        data=audit_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{config['machine_id']}_diagnostic_report.csv",
        mime="text/csv",
    )

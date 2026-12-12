"""Page 1 — Asset Health, PCA T2/Q Gates, and Feature Contribution Explainability."""

import altair as alt
import pandas as pd
import streamlit as st

from data_provider import (
    DUAL_AXIS_NOMINAL_FWE_PCT,
    FEATURE_NAMES,
    classify_statistical_regime,
    compute_in_sample_far,
    compute_kinematic_frequencies,
    load_config,
)

results = st.session_state.get("inference_results")
config = results["config"] if results else load_config()
kinematics = results["kinematics"] if results else compute_kinematic_frequencies(config)

st.title("Asset Health & Degradation Trend")
st.caption(
    f"Asset **{config['machine_id']}** · `{config['rpm']} RPM` (`1X = {kinematics['1X']:.2f} Hz`) · "
    f"`{config['sample_rate']} Hz` · Resonance Band `{config['resonance_band'][0]}–{config['resonance_band'][1]} Hz`"
)

if not results:
    c1, c2 = st.columns([1.3, 1.0])
    with c1:
        st.info(
            "Use **Sidebar → Workflow A (Custom 3-Step Diagnosis)** to configure, calibrate, and diagnose custom "
            "`.csv`/`.mat` files, or switch to **Workflow B (1-Click XJTU-SY Benchmark)** to evaluate Condition 1–3 bearings."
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

is_single_frame = len(valid_records) == 1
is_dual_axis = results.get("axis_mode") == "Dual-Axis OR"
latest = valid_records[-1]
first_alarm = next((r["snapshot"] for r in valid_records if r["is_confirmed"]), None)
confirmed_count = sum(1 for r in valid_records if r["is_confirmed"])
n_baseline = int(results.get("n_baseline") or results["baseline_meta"]["n_blocks"])
in_sample_far = compute_in_sample_far(records, n_baseline)
secondary_faults = latest.get("secondary_active_faults", [])

if is_single_frame:
    gate_state = "N/A (Single Frame)"
    gate_sub = "PCA: Anomalous (>99%)" if latest["is_anomalous"] else "PCA: Nominal (<=99%)"
    hi_delta = "Single Snapshot"
    trend_display = "Single Frame"
    alarm_val = "N/A (1 Frame)"
    alarm_sub = "Requires sequential frames"
else:
    if latest["is_confirmed"]:
        gate_state = "PERSISTENT ALARM"
    elif latest["is_anomalous"]:
        gate_state = f"TRANSIENT ({latest['persistence_count']}/{results['trigger_threshold']})"
    else:
        gate_state = "NOMINAL"

    far_label = f"In-Sample Calibration FAR: {in_sample_far:.1f}%"
    if is_dual_axis and latest.get("triggered_axis", "None") != "None":
        gate_sub = f"{far_label} · Trigger Axis: {latest['triggered_axis']}"
    else:
        gate_sub = far_label
    hi_delta = f"{latest['health_score'] - valid_records[0]['health_score']:+.1f}% vs start"
    trend_display = latest["trend_status"]
    alarm_val = f"#{first_alarm}" if first_alarm else "None"
    alarm_sub = f"{confirmed_count} confirmed frames"

# --- TOP KPI STRIP (5 CARDS) ---
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Statistical Health Index", f"{latest['health_score']:.1f}%", delta=hi_delta)
k2.metric("Layer 3 Gate State", gate_state, delta=gate_sub, delta_color="off")
k3.metric("Trend Direction", trend_display)
k4.metric("First Confirmed Alarm", alarm_val, delta=alarm_sub, delta_color="off")
k5.metric(
    "Primary Attributed Fault",
    latest["dominant_fault"],
    delta=f"{len(secondary_faults)} secondary active",
    delta_color="off",
)

if is_dual_axis:
    st.caption(
        f"Dual-Axis OR Mode active (`Horizontal` + `Vertical` independent PCA baselines). "
        f"Unseen-data caveat: combining two independent 99% limits yields a nominal **{DUAL_AXIS_NOMINAL_FWE_PCT:.2f}%** "
        f"family-wise Type I exceedance rate ($1 - 0.99^2$)."
    )

st.divider()

# --- ROW 1: MULTI-FRAME DEGRADATION CHARTS OR SINGLE-FILE GUARD ---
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

if is_single_frame:
    st.info(
        "Single-snapshot upload detected (`1` frame). Layer 3 persistence (`M of 5`) and multi-frame EWMA HI trends "
        "require sequential snapshots—review the PCA Feature Contribution Breakdown below and open **Physical Diagnosis** "
        "(Page 2) for Envelope, FFT, and STFT inspection."
    )
else:
    col_hi, col_stat = st.columns(2)
    with col_hi:
        st.subheader("Statistical Health Index (%)")
        st.caption("EWMA-smoothed composite T²/Q score (90–100% inside 99% envelope).")
        hi_line = (
            alt.Chart(trend_df)
            .mark_line(color="#2563eb", strokeWidth=2.4)
            .encode(
                x=alt.X("Snapshot:Q", title="Snapshot Index"),
                y=alt.Y("Health Index (%):Q", scale=alt.Scale(domain=[0, 105])),
            )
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
        layers_hi = hi_line + hi_pts
        if 0 < n_baseline < len(valid_records):
            base_rule = (
                alt.Chart(pd.DataFrame({"x": [n_baseline + 0.5]}))
                .mark_rule(color="#10b981", strokeDash=[4, 4], strokeWidth=1.5)
                .encode(x="x:Q")
            )
            layers_hi = layers_hi + base_rule
        st.altair_chart(layers_hi.properties(height=290), width="stretch")

    with col_stat:
        st.subheader("Normalized PCA T² / T²_lim & Q / Q_lim")
        st.caption("Q-residual tracks broken feature correlations/shape shifts; T² tracks magnitude energy growth.")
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
                x=alt.X("Snapshot:Q", title="Snapshot Index"),
                y=alt.Y(
                    "Normalized Value:Q",
                    scale=alt.Scale(type="symlog", constant=1.0),
                    title="Ratio to 99% Limit (symlog)",
                ),
                color=alt.Color(
                    "Statistic:N",
                    scale=alt.Scale(
                        domain=["T2 / T2_lim", "Q / Q_lim"],
                        range=["#2563eb", "#f59e0b"],
                    ),
                ),
                tooltip=["Snapshot:Q", "Label:N", "Statistic:N", alt.Tooltip("Normalized Value:Q", format=".2f")],
            )
        )
        limit_rule = alt.Chart(pd.DataFrame({"y": [1.0]})).mark_rule(color="#ef4444", strokeDash=[5, 4]).encode(y="y:Q")
        st.altair_chart((stat_line + limit_rule).properties(height=290), width="stretch")

st.divider()

# --- ROW 2: PCA FEATURE CONTRIBUTION BREAKDOWN (EXPLAINABILITY BRIDGE) ---
st.subheader("PCA Feature Contribution Breakdown")

run_sig = f"{results.get('run_source', '')}_{results.get('ran_at', '')}"
default_idx = len(valid_records) - 1
if st.session_state.get("overview_run_sig") != run_sig:
    st.session_state["overview_run_sig"] = run_sig
    st.session_state["overview_snap_idx"] = default_idx

first_alarm_idx = next((i for i, r in enumerate(valid_records) if r["is_confirmed"]), None)
late_stage_idx = max(0, len(valid_records) - 2) if len(valid_records) > 2 else len(valid_records) - 1

ctrl1, ctrl2, ctrl3 = st.columns([2.2, 1.0, 1.0])
if ctrl2.button("First Confirmed Alarm", disabled=(first_alarm_idx is None), width="stretch", key="ov_jump_first"):
    st.session_state["overview_snap_idx"] = first_alarm_idx
if ctrl3.button("Late-Stage (Penultimate / Latest)", width="stretch", key="ov_jump_late"):
    st.session_state["overview_snap_idx"] = late_stage_idx

snap_labels = [f"#{r['snapshot']} — {r['label']}" for r in valid_records]
cur_idx = min(int(st.session_state.get("overview_snap_idx", default_idx)), len(valid_records) - 1)
selected_idx = ctrl1.selectbox(
    "Inspect Snapshot",
    options=range(len(valid_records)),
    index=cur_idx,
    format_func=lambda i: snap_labels[i],
    key="overview_snap_select",
)
st.session_state["overview_snap_idx"] = selected_idx
inspected = valid_records[selected_idx]

view_mode = st.radio(
    "Explainability View",
    options=["PCA T² & Q Contributions", "% Change vs. Healthy Baseline"],
    index=0,
    horizontal=True,
    key="overview_explain_view",
)

# Resolve matching baseline_mean for single-axis or Dual-Axis OR
if is_dual_axis and inspected.get("active_detail_axis") == "Vertical" and "v_baseline_meta" in results:
    base_means = results["v_baseline_meta"]["baseline_mean"]
else:
    base_means = results["baseline_meta"]["baseline_mean"]

if view_mode == "PCA T² & Q Contributions":
    t2_pct_map = inspected.get("t2_contrib_pct") or {f: 0.0 for f in FEATURE_NAMES}
    q_pct_map = inspected.get("q_contrib_pct") or {f: 0.0 for f in FEATURE_NAMES}

    contrib_rows = []
    for fname in FEATURE_NAMES:
        contrib_rows.append({"Feature": fname, "Statistic": "T² Share (%)", "Share (%)": float(t2_pct_map.get(fname, 0.0))})
        contrib_rows.append({"Feature": fname, "Statistic": "Q Share (%)", "Share (%)": float(q_pct_map.get(fname, 0.0))})
    contrib_df = pd.DataFrame(contrib_rows)

    col_chart, col_card = st.columns([1.25, 1.0])
    with col_chart:
        contrib_chart = (
            alt.Chart(contrib_df)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                x=alt.X("Share (%):Q", title="Exact Share of Statistic (%)", scale=alt.Scale(domain=[0, 100])),
                y=alt.Y("Feature:N", sort=FEATURE_NAMES, title=None),
                yOffset="Statistic:N",
                color=alt.Color(
                    "Statistic:N",
                    scale=alt.Scale(domain=["T² Share (%)", "Q Share (%)"], range=["#2563eb", "#f59e0b"]),
                    legend=alt.Legend(orient="bottom"),
                ),
                tooltip=["Feature:N", "Statistic:N", alt.Tooltip("Share (%):Q", format=".1f")],
            )
            .properties(height=280)
        )
        st.altair_chart(contrib_chart, width="stretch")

    with col_card:
        top_q = inspected.get("top_q_feature", "None")
        top_t2 = inspected.get("top_t2_feature", "None")
        q_share = float(q_pct_map.get(top_q, 0.0)) if top_q in q_pct_map else 0.0
        t2_share = float(t2_pct_map.get(top_t2, 0.0)) if top_t2 in t2_pct_map else 0.0
        q_delta = inspected["pct_change"].get(top_q, 0.0) if top_q in inspected["pct_change"] else 0.0
        t2_delta = inspected["pct_change"].get(top_t2, 0.0) if top_t2 in inspected["pct_change"] else 0.0
        regime_title, regime_desc = classify_statistical_regime(float(inspected["t2_norm"]), float(inspected["q_norm"]))

        with st.container(border=True):
            st.markdown(f"**Observational Feature Summary — Snapshot #{inspected['snapshot']}**")
            if is_dual_axis:
                st.caption(f"Representative Axis: `{inspected.get('active_detail_axis', 'Horizontal')}`")
            st.markdown(f"- **Top Q-Residual Contributor:** `{top_q}` (`{q_share:.1f}%` share · `{q_delta:+.1f}%Δ` vs. baseline)")
            st.markdown(f"- **Top Hotelling T² Contributor:** `{top_t2}` (`{t2_share:.1f}%` share · `{t2_delta:+.1f}%Δ` vs. baseline)")
            st.markdown(f"- **Statistical Regime:** `{regime_title}` — {regime_desc}")
            st.caption("Next step: Open the **Physical Diagnosis** tab to verify narrow-band envelope growth and STFT energy.")
else:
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

# --- ROW 3: PROGRESSIVE DISCLOSURE (COLLAPSED EXPANDERS) ---
if not is_single_frame:
    with st.expander("Individual Condition Indicators (% Change vs. Baseline)", expanded=False):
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
                    x=alt.X("Snapshot:Q", title="Snapshot Index"),
                    y=alt.Y("% Change:Q", title="% Change vs. Baseline"),
                    color="Indicator:N",
                    tooltip=["Snapshot:Q", "Label:N", "Indicator:N", alt.Tooltip("% Change:Q", format="+.2f")],
                )
                .properties(height=250)
            )
            st.altair_chart(feat_chart, width="stretch")

with st.expander("Frame-by-Frame Diagnostic Audit Table & CSV Export", expanded=False):
    audit_rows = []
    for r in records:
        row = {
            "Snapshot": r["snapshot"],
            "File": r["label"],
            "Sensor Gate": r["sensor_status"],
            "Health (%)": r["health_score"],
            "T2/Lim": round(r["t2_norm"], 3) if r["t2_norm"] is not None else None,
            "Q/Lim": round(r["q_norm"], 3) if r["q_norm"] is not None else None,
            "Top T2 Feature": r.get("top_t2_feature", "None"),
            "Top Q Feature": r.get("top_q_feature", "None"),
            "Confirmed Alarm": r["is_confirmed"],
            "Dominant Fault": r["dominant_fault"],
            "Secondary Active Faults": ", ".join(r.get("secondary_active_faults", [])),
        }
        if is_dual_axis:
            row["Trigger Axis"] = r.get("triggered_axis", "None")
        for f in FEATURE_NAMES:
            row[f] = round(r["features"][f], 4) if pd.notna(r["features"][f]) else None
        audit_rows.append(row)
    audit_df = pd.DataFrame(audit_rows)
    st.dataframe(audit_df, hide_index=True, width="stretch", height=320)
    st.download_button(
        "Download Diagnostic Report (CSV)",
        data=audit_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{config['machine_id']}_diagnostic_report.csv",
        mime="text/csv",
    )

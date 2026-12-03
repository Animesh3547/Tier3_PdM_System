"""Diagnostic Audit Log & CSV Export page."""

import pandas as pd
import streamlit as st

from data_provider import FEATURE_NAMES

results = st.session_state.get("inference_results")

st.title("Pipeline Diagnostic Log & Export")

if not results:
    st.info(
        "No inference run available yet. Upload baseline and inference datasets in the left sidebar."
    )
    st.stop()

records = results["records"]

total = len(records)
sensor_ok = sum(1 for r in records if r["sensor_valid"])
anomalous = sum(1 for r in records if r["is_anomalous"])
confirmed = sum(1 for r in records if r["is_confirmed"])

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Snapshots", total)
c2.metric("Sensor Gate Passed", f"{sensor_ok} / {total}")
c3.metric("ML Flagged Anomalies", anomalous)
c4.metric("Confirmed Alarms", confirmed)

st.divider()

filter_mode = st.radio(
    "Filter Records",
    options=["All Snapshots", "Anomalies & Alarms Only", "Confirmed Alarms Only", "Sensor Failures Only"],
    horizontal=True,
)

rows = []
for r in records:
    if filter_mode == "Anomalies & Alarms Only" and not (r["is_anomalous"] or r["is_confirmed"]):
        continue
    if filter_mode == "Confirmed Alarms Only" and not r["is_confirmed"]:
        continue
    if filter_mode == "Sensor Failures Only" and r["sensor_valid"]:
        continue

    matched_faults = ", ".join(k for k, v in r["fault_flags"].items() if v) or "None"
    row = {
        "Snapshot": r["snapshot"],
        "File / Block": r["label"],
        "Sensor Gate": r["sensor_status"],
        "Health (%)": r["health_score"],
        "Trend": r["trend_status"],
        "ML Anomaly": r["is_anomalous"],
        "Persistence": f"{r['persistence_count']}/{results['trigger_threshold']}",
        "Confirmed Alarm": r["is_confirmed"],
        "Kinematic Match": matched_faults,
    }
    for fname in FEATURE_NAMES:
        row[fname] = round(r["features"][fname], 4) if pd.notna(r["features"][fname]) else None
        row[f"{fname} (%Δ)"] = round(r["pct_change"][fname], 2) if pd.notna(r["pct_change"][fname]) else None
    rows.append(row)

log_df = pd.DataFrame(rows)
st.dataframe(log_df, hide_index=True, width="stretch", height=480)

if not log_df.empty:
    st.download_button(
        label="Export Diagnostic Report (CSV)",
        data=log_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{results['config']['machine_id']}_diagnostic_report.csv",
        mime="text/csv",
    )

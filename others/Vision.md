30/11/26 :
# vison  
1. this project is to be displayed to others to showcase  my understanding. Towards how one can utlise the conventional contion monitoring system , which will act as a support dashboard to the maintaince engineer incharge of the respective machines.

2. the dashboard will show trend chart of diffrent feature compared to baseline and will show % increase to get to know how bad and actually what is wrong with machine(bearing in this case ). eg, 1 feature doesnt tell much but feature matrix tells a meaningful logic behind what may be wrong with beairng .    Together with trend it will show a health index ( fusion of this matrix or any reliable stastical method to compute it .) The regression.

3.  classification of fault(risky one to add as i dont know how to do it properly) in classes using bearing kinematics for now (bpfo and all) to predict which part of bearing is at fault . WILL FIND THE SUITABLE TECHNIQUES

# Roadmap

1. first will remove any simulation or harcoded output( not for config.js as is it for the maintaince enginner to write teh data about bearing in that, so create option 3 in dashboard left hamburger to input the requireed bearing data for the bpfo ,etc calculations ... ) and then create a pipeline which will ingest data(.mat,csv etc format) from dashboard(left side hamburger 2 option ( add training data, add dataset to do inference upon)) either upload and drag and drop the the dataset .

2. revisulise the streamlit data to show it to professors for getting internship as a suport dasboard and easy to navigate with pages and section which are needed and discard which are not needed

3. after dashboard is polished i want to get whole architecutre pipeline and understand how this is working i have a rough idea but since i want to do cahnges i want a detail one.

4.  FORM HERE THE ARCHITECURE CHANGES WILL TAKE PLACE ,after getting idea i will fix the loop holes and upgrade it 
  ## 1 IT SHOULD WORK WELL FOR FIXED RPM AND LOAD
  ## 2 THE PIPLEINE SHOULD BE ABLE TO USE ANY DATASET PROPERLY BY DOING PRPROCESSING ON DATASET TO MATCH THE TRAINIGN AND INFERNCE STEPS
  ## DEFINE AND DO THE STASTICAL HEALTH INDEX CALCULATION PROPERL AFTER FINDING IT ON WEB 
  ## FINAL MAKE THE PROGNASTIC( MEANS THE PREDICTION /CLASSIFICATION ) PLAUSIABLE TO DEFEND BY USING THE ML MODELS WHICH ARE NOT THAT SHOPISTIACTED AND CAN BE TRAINED ON LESS AMOUNT OF DATA ( eg, svm , using )


5. some topics i came across while researching use as fitted (
    Stage A (Fault Inception): Fit PCA with Hotelling's T-squared and $Q$-residual (or Mahalanobis Distance) only on the healthy baseline, using a 3-sigma / 99% threshold + persistence rule (e.g., 3 consecutive snapshots above threshold to kill single-spike false alarms).Stage B (Degradation & Attribution): Track a smoothed Health Index curve and verify which kinematic frequency band drove the alarm (giving a human-readable root cause).

    Compute exact kinematic fault frequencies ($BPFO, BPFI, BSF, FTF$) from LDK UER204 geometry for all 3 RPM conditions.

     STFT spectrogram to inspect non-stationary energy growth and identify the high-frequency resonance band.2. Bandpass filter + Hilbert envelope spectrum to extract narrow-band energy around $BPFO, BPFI, BSF, FTF$ (and 2x–3x harmonics) plus RMS, kurtosis, and crest factor.


)


## ROADMAP 2.0
Your existing `Tier3_PdM_System` already has a stronger engineering backbone than most student projects—specifically **Layer 1 (Sensor Health Gate)**, **Layer 3 (Temporal Persistence Gate)**, and the **HITL Baseline concept**. Professors in reliability and Prognostics and Health Management (PHM) rarely see students think about dead sensors and transient false alarms before jumping to ML.

However, your proposed roadmap has **three structural traps** that would cost you weeks and actually weaken your pitch to a research professor. Here is a clear breakdown of what to do, what to cut, and the right order to execute.

---

### What NOT to Do (Traps to Cut Early)

1. **Do NOT polish the Streamlit dashboard before fixing the pipeline.**
In your roadmap, Steps 1–2 polish the UI and Steps 3–4 redesign the math. Professors do not evaluate you on frontend polish—they inspect whether your signal processing, statistics, and validation hold up under scrutiny. If you wire the UI first, you will have to rewrite it once you replace `IsolationForest` and the simulated feed.
2. **Do NOT build a universal "upload any `.mat` or `.csv`" parser.**
Public bearing datasets have completely different file structures, sampling rates, and nested formats. Spending two weeks fighting file-parsing edge cases adds zero scientific value. Standardize on **one clean internal data format** and write a single loader for XJTU-SY Condition 1 first.
3. **Do NOT force an SVM fault classifier onto small run-to-failure data.**
You already intuited this is risky—trust that instinct. Training a supervised classifier (like SVM) on 5 bearings per condition almost guarantees overfitting or train/test leakage, which a PHM professor will catch immediately. Worse, it is unnecessary here: **physics already classifies the fault**. If your Hilbert envelope spectrum isolates energy spikes at $BPFO$, $BPFI$, $BSF$, or $FTF$ relative to the healthy baseline, you get deterministic, explainable root-cause attribution with zero labeled failure data needed.
4. **Do NOT blur terminology between Diagnosis and Prognostics.**
In academic reliability labs, terms are strict:
* **Anomaly Detection:** Is the bearing deviating from healthy behavior? (Layer 2 + Layer 3)
* **Diagnostics:** Which physical component is damaged? (Layer 4 kinematic envelope ratios)
* **Prognostics:** How is damage progressing / what is the degradation trend? (Layer 5 Health Index curve)
Avoid claiming full Remaining Useful Life (RUL) prediction—frame Layer 5 honestly as **Health Indicator (HI) Trending and Degradation Rate Tracking**.



---

### What TO Do (High-Credibility Showcase for a Professor)

1. **Keep your 5-layer waterfall, and upgrade only the weak links:**
* **Keep:** Layer 1 (Sensor Health Gate) and Layer 3 (Temporal Persistence Gate).
* **Upgrade Layer 2 (Anomaly Funnel):** Replace `IsolationForest` with **Mahalanobis Distance** or **PCA ($T^2$ and $Q$-residual)** trained strictly on the first 10–15% of a bearing's life (healthy baseline) with a statistical threshold (e.g., 99% / 3-sigma).
* **Upgrade Layer 4 (Kinematic DSP):** Replace hardcoded resonance bands with an **STFT inspection step** to justify your bandpass filter window, then compute **Hilbert envelope energy** inside narrow bands around $BPFO, BPFI, BSF, FTF$ (plus 2x–3x harmonics) to attribute the fault physically.
* **Upgrade Layer 5 (Health Index):** Replace raw Euclidean norm deviation (which breaks when features have different scales) with a **standardized statistical Health Index** (such as smoothed Mahalanobis Distance or PCA $T^2$) and express feature growth as a clear **% change over baseline**.


2. **Prove it with one clean scientific validation (your strongest leverage):**
Run the pipeline offline on real **XJTU-SY Condition 1** bearings (fixed 2100 RPM, 12 kN) and document two concrete comparisons that professors love:
* **False-alarm suppression:** Alarm count *without* Layer 3 (Persistence Gate) vs. *with* Layer 3.
* **Early detection lead time:** When your grey-box Health Index + Envelope catches fault inception vs. a naive broadband RMS threshold.


3. **Keep the Streamlit dashboard strictly as a "Decision-Support View":**
Once the engine works cleanly on real data, wire only the panels a maintenance engineer actually needs:
* **Sidebar:** Select bearing run + input/verify bearing geometry & RPM (`config.json`).
* **Page 1 — Asset Health & Trend:** Health Index curve, baseline-vs-current feature % change table, and active layer gate status.
* **Page 2 — Physical Diagnosis:** STFT spectrogram + Hilbert envelope spectrum with vertical markers at $BPFO, BPFI, BSF, FTF$.



---

### Recommended Modular Order (Flip Your Roadmap)

Execute strictly one module at a time—do not move to the next until the current one is verified:

1. **Module 1 — Architecture Audit:** Map out exactly how data currently flows through your existing `edge_pipeline/` modules so you know every handoff and loophole before changing anything.
2. **Module 2 — Real Data & Physics Foundation:** Disconnect the synthetic injector, ingest real XJTU-SY Condition 1 files cleanly, and verify your kinematic frequencies + STFT resonance band + Hilbert envelope peaks.
3. **Module 3 — Statistical Health Index & Gate Tuning:** Swap `IsolationForest` for your transparent baseline model (Mahalanobis or PCA $T^2$/$Q$), verify the Persistence Gate, and log your lead-time / false-alarm results.
4. **Module 4 — Lean Support Dashboard:** Connect the verified pipeline outputs to your streamlined 2-page Streamlit interface for the demo.


   
# upgrade ( what has been added and changed update with time/date)

1. **2026-11-29 (Branch, Review & XJTU-SY Dataset Setup)**
   - Created `exp/upgrade` branch from `main` to keep experimental upgrades isolated.
   - Added `Review.md` documenting project architecture understanding, flaws, and proposed solutions.
   - Downloaded XJTU-SY Condition 1 (`35Hz12kN` — `2100 RPM`, `12 kN`, `Bearing1_1` to `Bearing1_5`, 616 CSVs + official PDF) into `Dataset/XJTU-SY/` and documented bearing model (`LDK UER204`), DAQ setup (`PCB 352C33`, `DT9837`, `25.6 kHz`), and theoretical frequencies (`BPFO`, `BPFI`, `BSF`, `FTF`, `1X–3X`) in `data.md`.

2. **2026-11-30 (Roadmap Task 1 & Task 2 — Real Data Pipeline & Redesigned Dashboard)**
   - Created Python `3.10.8` virtual environment (`.venv`) and installed `requirements.txt`.
   - **Removed simulations & hardcoded outputs:**
     - Removed `edge_pipeline/fault_injector.py` and deleted obsolete `dashboard/pages/` (`1_Overview.py`, `2_FFT.py`, `3_Envelope.py`, `4_Trend.py`).
     - Replaced simulated Gaussian noise in `edge_pipeline/train_baseline.py` and `edge_pipeline/orchestrator.py` with real `.csv`/`.mat` directory ingestion.
     - Replaced simulated signals and duplicate dead functions in `dashboard/data_provider.py` with a clean bridge to `edge_pipeline` (`compute_snapshot_spectra`, config/pipeline helpers).
   - **Added real data ingestion & pipeline runner:**
     - Added `edge_pipeline/data_ingestion.py` supporting `.csv` and `.mat` inspection, channel/variable selection, natural filename sorting, and optional window chunking.
     - Added `edge_pipeline/pipeline_runner.py` connecting ingested data to `SensorHealthGate`, `ScadaAnomalyFunnel`, `AlarmPersistenceGate`, `PrognosticHealthTracker`, and `KinematicPhysicsEngine`, while saving `models/baseline_meta.json` for baseline `% change` calculations.
   - **Redesigned Streamlit UI (`dashboard/app.py` + `dashboard/views/`):**
     - Left sidebar workbench with 3 options: `1. Add Training Data` (drag-and-drop baseline calibration), `2. Add Inference Dataset` (drag-and-drop inference execution), and `3. Bearing & Machine Config` (live edit/save to `edge_pipeline/config.json` with `sensor_clip_limit` and live kinematic preview).
     - Top navigation (`st.navigation(..., position="top")`) across 3 views: `dashboard/views/overview.py` (KPIs, Baseline vs. Snapshot `% Change` matrix, Health Index & `%Δ` trend charts), `dashboard/views/diagnostics.py` (snapshot scrubber, waveform, interactive Altair FFT with `1X–3X` markers and Hilbert Envelope with `FTF`/`BSF`/`BPFO`/`BPFI` markers, kinematic attribution table), and `dashboard/views/audit_log.py` (filterable log & CSV export).
     - Migrated `use_container_width=True` to `width="stretch"` for Streamlit `1.65.0` compatibility.

3. **2026-12-03 (Upgrade Log Initialized)**
   - Recorded all prior `exp/upgrade` changes under `# upgrade` in `Vision.md` per project logging workflow.

4. **2026-12-03 (Roadmap 2.0 — Module 1: Architecture Audit Completed & Verified)**
   - Mapped the 5-layer `edge_pipeline/` data flow and empirically verified all handoffs on XJTU-SY `Bearing1_1`; detailed findings moved to `working.md`.

5. **2026-12-03 (V1 Locked & Benchmarked on XJTU-SY Condition 1; Branched `exp/v2`)**
   - Updated `edge_pipeline/config.json` to XJTU-SY Condition 1 (`LDK UER204`, `25,600 Hz`, `2100 RPM`, `sensor_clip_limit=50.0`).
   - Added `benchmarks/run_v1_benchmark.py` and generated V1 metrics + plots (`benchmarks/v1_results/V1_REPORT.md`, `v1_health_curves.png`, `v1_isolation_forest_ablation.png`, `v1_kinematic_flags.png`) across all 5 Condition 1 bearings (`Bearing1_1`–`Bearing1_5`) including 5-seed `IsolationForest` jitter and RMS baseline comparison.
   - Committed V1 cleanly on `exp/upgrade` and created `exp/v2` for Roadmap 2.0 Modules 2–4.

6. **2026-12-03 (Roadmap 2.0 — Module 2: Real Data & Physics Foundation Completed & Verified on `exp/v2`)**
   - Hardened `edge_pipeline/sensor_health.py` (`NaN`/empty/flatline checks) and added `list_xjtu_sy_bearings` in `edge_pipeline/data_ingestion.py`.
   - Justified `[8000, 12400] Hz` resonance band via STFT analysis in `edge_pipeline/config.json`, fixed envelope DC removal + FFT normalization in `edge_pipeline/kinematic_dsp.py`, and verified 5/5 ground-truth dominant fault attribution across `Bearing1_1`–`Bearing1_5`.

7. **2026-12-03 (Roadmap 2.0 — Module 3: Statistical HI, Gate Tuning & 4-Stage Ablation Verified on `exp/v2`)**
   - Replaced `IsolationForest` with deterministic PCA ($T^2$ & $Q$-residual, 99% limits) in `edge_pipeline/anomaly_funnel.py`, added hysteresis & sensor-reset to `edge_pipeline/temporal_persistence_gate.py`, and upgraded `edge_pipeline/health_tracker.py` to an EWMA-smoothed non-saturating Statistical Health Index.
   - Ran apples-to-apples 4-stage ablation benchmark (`benchmarks/run_v2_ablation.py` → `benchmarks/v2_results/V2_COMPARISON_REPORT.md`): V3 achieved `0.0%` healthy FAR, zero seed jitter, `+2m` to `+56m` earlier detection over naive RMS, `0` Health-Index zero-saturation frames (vs. up to `101` in V1), and 5/5 ground-truth dominant fault attribution.

8. **2026-12-03 (Roadmap 2.0 — Module 4: Lean 2-Page Decision-Support Dashboard Verified on `exp/v2`)**
   - Streamlined `dashboard/` to 2 focused pages (`views/overview.py`: Asset Health, PCA $T^2$/$Q$, `% Change` Matrix & collapsible CSV export; `views/diagnostics.py`: STFT spectrogram with resonance band overlay, Hilbert Envelope + FFT kinematic markers & baseline-relative growth table; removed `views/audit_log.py`) and added 1-click XJTU-SY bearing selector in `dashboard/app.py` / `dashboard/data_provider.py`.
   - Verified via AST checks, persistence/pipeline integration checks, and Streamlit `AppTest` across all sidebar modes and views (0 errors, 0 warnings).

9. **2026-12-12 (Annotated Single-File Dashboard & PCA Feature Contribution Engine on `exp/v2`)**
   - Created `readme_2.md` and line-by-line annotated `dashboard/dashboard_single_file.py` (`826` lines).
   - Added Complete Decomposition Contribution (CDC) for $T^2$ and exact squared-residual decomposition for $Q$ in `edge_pipeline/anomaly_funnel.py` (`compute_pca_feature_contributions`), wired into `edge_pipeline/pipeline_runner.py` (`run_inference`) and `baseline_meta.json`.
   - Verified exact sum identities (`< 5e-13`), single-feature $+5\sigma$ injections, `Bearing1_1` onset-vs-severe milestones, edge cases, and dashboard regression via `tests/verify_pca_contributions.py`, and documented full PCA math in `pca.md`.

10. **2026-12-12 (Phase 1 Fortification & Catch Resolutions on `exp/v2`)**
   - Completed hygiene cleanup (`train_baseline.py` help text, `SensorHealthGate` `50.0` default + `from_config`, pinned `requirements.txt`, `tests/test_pipeline_sanity.py` `6/6` passing).
   - Added dual-axis OR evaluation (`run_dual_axis_inference`), non-overlapping slip-aware kinematic windows (`get_fault_frequency_windows` with `0` overlaps at `2100/2250/2400 RPM`), `Bearing1_5` Vertical trace (`#8–#52`), and cross-bearing OOS FAR + small-`n` limit diagnostics in `benchmarks/phase1_checks.py` (`phase1_summary.json`).
   - Background download of XJTU-SY Conditions 2 & 3 started for Phase 1.3.

11. **2026-12-12 (Phases 1.3, 2, and 3 Verified on `exp/v2`)**
   - **Phase 1.3:** Extracted full XJTU-SY Conditions 2 & 3 (`9,216` CSVs total) and configured per-condition STFT carrier bands (`[8000, 12400] Hz` at 2100 RPM, `[4000, 8000] Hz` at 2250 RPM, `[2000, 6000] Hz` at 2400 RPM) via `condition_presets` in `edge_pipeline/config.json` and `get_condition_config()`.
   - **Phase 2:** Updated `benchmarks/run_v2_ablation.py` to separate legacy V1 HI fixes from same-7D ML comparisons, added matched `IF (c=0.01)` 5-seed runs, and plotted `IF (c=0.05) + Layer 3` (`0.0%` calibration FAR alongside PCA+L3).
   - **Phase 3:** Executed `benchmarks/run_15bearing_benchmark.py` (`1326.5s`, `9,216` snapshots) producing `phase3_15bearing_summary.json`, `PHASE3_15BEARING_REPORT.md`, lifecycle plots, 15-bearing lead comparisons, onset-vs-severe `T²`/`Q` contribution charts, 5D vs. 7D ablation, and Layer 5 HI monotonicity/Spearman checks (`0` zero-saturated frames; median `rho = -0.934`). All details logged in `others/working.md`.


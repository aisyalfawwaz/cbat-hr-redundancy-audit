# Is Heart Rate Ever Redundant? An Equivalence-Testing Audit of HRV and EDA Across Ten Affective Computing Datasets

Reproducibility codebase for the *IEEE Transactions on Affective Computing* (*IEEE TAFFC*) study:

> **Is Heart Rate Ever Redundant? An Equivalence-Testing Audit of HRV and EDA Across Ten Affective Computing Datasets**

This repository implements leak-free ultra-short-term (UST) physiological feature extraction (`60 s` / `30 s` / `360 s` windows, fold-isolated standardization, convex Bateman `cvxEDA` deconvolution), the Conditional BPM Ablation Test (`CBAT`) with parametric & cluster-bootstrap TOST equivalence testing (`±0.03` Macro-F1 SESOI), HR–HRV cycle-length coupling audits (`Ln cvRMSSD`), preprocessing confound controls (`Exam Stress` and `CASE` subject-level vs. per-clip EDA normalization; `SMARTED` cohort & baseline-HR controls; strictly pre-task causal rest controls across `WESAD`, `CASE`, `EmoWear`, and `SWELL-KW`), paired ablation interaction contrasts (`ΔΔ_del`), and publication figure generation across **10 open-access benchmarks (22 Stage-1 evaluation conditions)**.

---

## 1. Environment Setup

Verified runtime environment:
- Python `3.11.9`
- GPU: `NVIDIA GeForce GTX 1650` (CUDA 12.1); CPU fallback is supported automatically

```bash
pip install -r requirements.txt
```

---

## 2. Benchmark Datasets & Upstream Licenses

All raw datasets are downloaded strictly read-only into `data/raw/<dataset>/`:

| Benchmark | Subjects | Primary Modality & Rate | Conditions Evaluated | Upstream Repository & License |
|---|---:|---|---|---|
| **Smerdov Esports** | 10 | 1 Hz Polar OH1 HR (pseudo-RR) + 1 Hz resampled GSR (36 Hz raw) | Mental Load (5-cl), PvP vs. PvC, Performance (5-cl) | GitHub (`smerdov/eSports_Sensors_Dataset`, CC-BY 4.0) |
| **CEPAV CS:GO** | 272–289 (300) | ECG HR & rMSSD + ICG + Finometer BP; no EDA | Challenge/Threat, Pre-Match Stress, Excitement | OSF (project `kgdsx`; file `6wxh3`; `https://osf.io/kgdsx/`, CC-BY 4.0) |
| **CEAP-360VR** | 32 | Empatica E4 PPG IBI + 4 Hz EDA + 1 Hz HR | Valence (Binary), Arousal (Binary) | GitHub (`cwi-dis/CEAP-360VR-Dataset`, CC-BY-NC 4.0) |
| **SMARTED** | 26 parsed of 27 archived (16 Healthy + 10 PwPD; excluding whitespace-delimited `p11`) | Microsoft Band 2 RR + GSR + HR | Arousal vs. Rest, Valence (Binary) | Zenodo (`6900984`, CC-BY 4.0) |
| **Wearable Exam Stress** | 10 | Empatica E4 PPG IBI + 4 Hz EDA + 1 Hz HR | Exam Stakes (Final vs. Midterm) | PhysioNet (`wearable-exam-stress/1.0.0`, ODC-By 1.0) |
| **DriveDB** | 11 marker-complete deduplicated sessions (from 18 records / 9-driver study) | 15.5 Hz frame-rate ECG-derived HR (pseudo-RR) + GSR (from multi-frequency WFDB archive) | Driving Stress (Rest / Highway / City) | PhysioNet (`drivedb/1.0.0`, ODC-By 1.0) |
| **WESAD** | 15 | 700 Hz chest ECG + 700 Hz chest EDA | Stress vs. Baseline, Amusement vs. Baseline, 3-Class | UCI / Univ. Siegen archive (non-commercial academic research) |
| **CASE** | 30 | 1000 Hz chest ECG + 1000 Hz GSR decimated to 4 Hz (`CASE_full.zip`) | High Arousal vs. Relaxed, Arousal, Valence (870) | Figshare (DOI: `10.6084/m9.figshare.8869157`, CC0 1.0) |
| **EmoWear** | 48 QC / 47 paired | 250 Hz BH3 chest ECG + 4 Hz E4 EDA + wrist PPG (`signals-e4-ibi.csv`) | Arousal (4,973), Valence (4,973), Wrist-PPG control | Zenodo (DOI: `10.5281/zenodo.10407278`, CC-BY 4.0) |
| **SWELL-KW** | 22 complete (25 enrolled; 20 rest-centered; 15 causal R1) | 1-min ECG HR, RMSSD & SCL (`D_Physiology_HR_HRV_SCL_final.csv`) | Stress vs. Neutral, 3-Class (962) | DANS (DOI: `10.17026/DANS-X55-69ZP`, CC-BY-NC-SA 4.0) |

---

## 3. End-to-End Reproduction Commands

> **Quick-Start Verification (No Raw Downloads Needed):** All frozen aggregate summary JSONs (`analysis/out/*.json`, including `emowear_ambulatory_concordance.json`, `results_hsic_bpm_control.json`, and `results_stage1_rf_consensus.json`) are bundled in this repository. Reviewers can immediately run `python analysis/ieee_taffc_eval.py --selftest`, `python analysis/run_regime_v3_reclass.py`, and `python analysis/generate_figures.py` out of the box to verify the statistical harness, regime reclassification, and all six SciencePlots IEEE PDF/PNG figures (including the standalone graphical abstract `fig0_graphical_abstract`).

```bash
# 1. Verify evaluation & statistical self-test harness
python analysis/ieee_taffc_eval.py --selftest

# 2. Download all 10 open-access datasets read-only into data/raw/ and inspect manifests
python analysis/download_datasets.py
python analysis/download_new_datasets.py
python analysis/inspect_datasets.py

# 3. Extract standardized UST features & run Stage 1-4 benchmarks (Datasets 1-6)
python analysis/extract_features.py
python analysis/run_experiments.py --stage all
python analysis/run_followup_controls.py

# 4. Run reviewer-requested methodological & confound controls
python analysis/run_reviewer_controls.py

# 5. Extract and evaluate 7th healthy-adult chest-ECG/EDA dataset (WESAD)
python analysis/extract_wesad.py
python analysis/run_wesad_experiments.py

# 6. Audit v2: 6-regime power/MDE, 35-test BH-FDR, SMARTED Welch TOST & causal WESAD controls
python analysis/run_causal_and_power_audit.py

# 7. Audit v3: Algebraic leakage R^2 verification & clean 12-feature (Ln cvRMSSD) tabular re-run
python analysis/run_tabular_leakfree_audit.py

# 8. Reclassify v3 regimes, then extract & evaluate 10-dataset expansion (CASE, EmoWear, SWELL-KW) and strict pre-task causal baselines
python analysis/run_regime_v3_reclass.py
python analysis/extract_new_datasets.py
python analysis/run_new_datasets_experiments.py
python analysis/run_reviewer9_controls.py

# 9. Final verification controls: 22-condition unpenalized BPM-only HSIC audit & leak-free ln(cvRMSSD) RandomForest consensus (+ S=5 CASE valence replication)
python analysis/run_hsic_bpm_control.py
python analysis/run_stage1_rf_consensus.py

# 10. Regenerate all six SciencePlots IEEE Transactions PDF/PNG figures
python analysis/generate_figures.py
```

### Public Release & Peer-Review Packaging
This reproducibility codebase is publicly hosted at <https://github.com/aisyalfawwaz/cbat-hr-redundancy-audit>. An anonymized snapshot (without local author metadata) is also packaged for double/single-blind review alongside submission; upon acceptance, mint an archival Zenodo release DOI and insert it into `CITATION.cff` and the manuscript `Acknowledgment`.

---

## 4. Citation

See `CITATION.cff` for machine-readable citation metadata and repository provenance (`https://github.com/aisyalfawwaz/cbat-hr-redundancy-audit`). After archiving a frozen release snapshot on Zenodo, insert the minted Zenodo DOI into `CITATION.cff` and the manuscript `Acknowledgment`.

---

## 5. Funding & Acknowledgment

This work is supported by the Indonesia Endowment Fund for Education Agency (Lembaga Pengelola Dana Pendidikan, LPDP), Ministry of Finance of the Republic of Indonesia.

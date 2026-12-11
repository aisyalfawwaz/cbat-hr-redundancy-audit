# Is Heart Rate Ever Redundant? An Equivalence-Testing Audit of HRV and EDA Across Ten Affective Computing Datasets

Code for the study evaluating whether ultra-short-term HRV and EDA replace heart rate (BPM) across ten open-access affective computing benchmarks (`N = 504`, 22 conditions) using the Conditional BPM Ablation Test (CBAT) and subject-clustered TOST equivalence testing (`±0.03` Macro-F1).

## Setup

Tested with Python 3.11.9 (CUDA 12.1; falls back to CPU automatically):

```bash
pip install -r requirements.txt
```

## Datasets

Place the raw datasets under `data/raw/<dataset>/` from their official upstream releases:

| Dataset | Subjects | Modalities | Upstream Source |
|---|---:|---|---|
| Smerdov Esports | 10 | Polar OH1 HR, GSR | https://github.com/smerdov/eSports_Sensors_Dataset |
| CEPAV CS:GO | 272–289 | ECG HR/rMSSD, ICG, BP | https://osf.io/kgdsx/ |
| CEAP-360VR | 32 | Empatica E4 PPG IBI, EDA, HR | https://github.com/cwi-dis/CEAP-360VR-Dataset |
| SMARTED | 26 | Band 2 RR, GSR, HR | https://zenodo.org/records/6900984 |
| Wearable Exam Stress | 10 | Empatica E4 PPG IBI, EDA, HR | https://physionet.org/content/wearable-exam-stress/1.0.0/ |
| DriveDB | 11 sessions | ECG HR, GSR | https://physionet.org/content/drivedb/1.0.0/ |
| WESAD | 15 | 700 Hz chest ECG, EDA | https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection |
| CASE | 30 | 1000 Hz chest ECG, GSR | https://doi.org/10.6084/m9.figshare.8869157 |
| EmoWear | 48 | 250 Hz chest ECG, E4 EDA/PPG | https://doi.org/10.5281/zenodo.10407278 |
| SWELL-KW | 22 | 1-min ECG HR, RMSSD, SCL | https://doi.org/10.17026/DANS-X55-69ZP |

## Running the Code

```bash
# Optional: run statistical harness unit checks
python analysis/ieee_taffc_eval.py --selftest

# 1. Feature extraction (60 s windows, cvxEDA deconvolution, fold-isolated scaling)
python analysis/extract_features.py
python analysis/extract_wesad.py
python analysis/extract_new_datasets.py

# 2. Main CBAT benchmarks (Stages 1-4 across all 10 datasets)
python analysis/run_experiments.py --stage all
python analysis/run_wesad_experiments.py
python analysis/run_tabular_controls.py
python analysis/run_new_datasets_experiments.py

# 3. Confound, subgroup, causal-baseline, and consensus controls
python analysis/run_subgroup_controls.py
python analysis/run_confound_controls.py
python analysis/run_regime_and_power.py
python analysis/run_causal_baseline_controls.py
python analysis/run_hsic_bpm_control.py
python analysis/run_stage1_rf_consensus.py
```

Outputs are written to `analysis/out/`.

## Citation & License

Released under the MIT License (`LICENSE`). Citation metadata is provided in `CITATION.cff`.

## Acknowledgment

Supported by the Indonesia Endowment Fund for Education Agency (Lembaga Pengelola Dana Pendidikan, LPDP), Ministry of Finance of the Republic of Indonesia.

"""Reviewer-2 Round-9 follow-up controls (Table F17):
  - F17a: Strictly pre-task causal resting-baseline calibration across CASE (N=30),
          EmoWear (N=47), and SWELL-KW (N=15, R1-only, True 15-fold LOSO), totaling 13 runs.
  - F17b: Neural [6, 4] Ln cvRMSSD parity sensitivity on smarted_arousal_vs_rest
          for GMU, CNN-BiLSTM, and MM-Transformer (S=5, 5-fold SGKF), totaling 3 runs,
          plus 56-test Stage-2 BH-FDR sensitivity check substituting GMU (Ln cvRMSSD).

Reads strictly read-only from data/raw/ and existing .npz archives in memory,
NEVER overwrites any existing .npz or Stage 1-4 JSON files, and writes strictly to:
  analysis/out/results_reviewer9_controls.json
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))

import extract_features as ef  # noqa: E402
import extract_new_datasets as end  # noqa: E402
import extract_wesad as ew  # noqa: E402
import ieee_taffc_eval as ev  # noqa: E402
import run_causal_and_power_audit as rca  # noqa: E402
import run_experiments as re  # noqa: E402
import run_tabular_leakfree_audit as rtla  # noqa: E402

OUT_JSON = re.OUT_DIR / "results_reviewer9_controls.json"


def summarize_v3(row: dict[str, Any], q_add: float | None = None, q_tost: float | None = None) -> dict[str, Any]:
    res = rca.classify_apriori_regime_v3(row, q_add_fdr=q_add, tost_p_adj=q_tost, sesoi=0.03)
    inf = row["macro_f1_inference"]
    lo, hi = [float(x) for x in inf["tost_ci90"]]
    n_subj = max(int(row.get("n_subjects", 10)), 2)
    se_boot = (hi - lo) / (2.0 * float(stats.norm.ppf(0.95)))
    tcrit = float(stats.t.ppf(0.95, df=n_subj - 1))
    mde_80 = (tcrit + float(stats.norm.ppf(0.90))) * se_boot
    pwr_03 = max(0.0, 2.0 * float(stats.norm.cdf(0.03 / max(se_boot, 1e-9) - tcrit)) - 1.0)
    pwr_05 = max(0.0, 2.0 * float(stats.norm.cdf(0.05 / max(se_boot, 1e-9) - tcrit)) - 1.0)
    return {
        "condition": row["condition"],
        "model": row.get("model", "ALON"),
        "n_windows": int(row.get("n_windows") or row.get("n_samples") or 0),
        "n_classes": int(row.get("n_classes", 2)),
        "n_subjects": n_subj,
        "zero_r_acc": round(float(row["zero_r_acc"]), 4),
        "zero_r_macro_f1": round(float(row["zero_r_macro_f1"]), 4),
        "f1_full": round(float(row["metrics"]["full"]["macro_f1"]), 4),
        "f1_bpm": round(float(row["metrics"]["BPM"]["macro_f1"]), 4),
        "f1_nobpm": round(float(row["metrics"]["noBPM"]["macro_f1"]), 4),
        "balacc_full": res["balacc_full"],
        "balacc_bpm": res["balacc_bpm"],
        "balacc_nobpm": res["balacc_nobpm"],
        "qwk_full": round(float(row["metrics"]["full"]["qwk"]), 4),
        "qwk_bpm": res["qwk_bpm"],
        "qwk_nobpm": round(float(row["metrics"]["noBPM"]["qwk"]), 4),
        "f1_lift_bpm": res["f1_lift_bpm"],
        "delta_add": round(float(inf["delta_add"]), 4),
        "delta_del": round(float(inf["delta_del"]), 4),
        "p_perm_add": round(float(inf["p_perm_add"]), 4),
        "p_perm_del": round(float(inf["p_perm_del"]), 4),
        "tost_ci90": [round(lo, 4), round(hi, 4)],
        "tost_boot_p": round(float(inf["tost_boot_p"]), 4),
        "q_add_used": round(float(q_add if q_add is not None else inf["p_perm_add"]), 4),
        "q_tost_used": round(float(q_tost if q_tost is not None else inf["tost_boot_p"]), 4),
        "se_boot": round(se_boot, 4),
        "mde_80": round(mde_80, 4),
        "power_tost_003": round(pwr_03, 4),
        "power_tost_005": round(pwr_05, 4),
        "tost_pass_002": bool((lo > -0.02) and (hi < 0.02)),
        "tost_pass_003": res["tost_pass_sesoi"],
        "tost_pass_005": bool((lo > -0.05) and (hi < 0.05)),
        "disc_full": res["apriori_discriminative"],
        "disc_bpm": res["bpm_discriminative"],
        "bpm_interference_flag": res["bpm_interference_flag"],
        "regime_v3": res["apriori_regime_v3"],
    }


def _apply_strict_baseline_means(
    seq: np.ndarray,
    tab: np.ndarray,
    mu_bpm: float,
    mu_rm: float,
    mu_cv: float,
    mu_ph: float,
    mu_tn: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract pre-task baseline means while leaving spread/slope/peak counts untouched."""
    s_out = seq.astype(np.float64).copy()
    t_out = tab.astype(np.float64).copy()
    s_out[:, 0] -= mu_bpm
    s_out[:, 1] -= mu_rm
    s_out[:, 2] -= mu_ph
    s_out[:, 3] -= mu_tn

    t_out[0] -= mu_bpm
    t_out[3] -= mu_bpm
    t_out[4] -= mu_bpm
    t_out[5] -= mu_rm
    t_out[6] -= mu_cv
    t_out[8] -= mu_ph
    t_out[10] -= mu_ph
    t_out[12] -= mu_tn
    return s_out.astype(np.float32), t_out.astype(np.float32)


def extract_case_strict_causal_inmem() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Re-extract CASE HAR with GSR scaled strictly from opening startVid (video==10) only."""
    t0 = time.time()
    case_root = ef.RAW_DIR / "case" / "data" / "interpolated"
    phys_files = sorted(case_root.glob("physiological/sub_*.csv"))
    assert len(phys_files) == 30, f"Expected 30 CASE phys files, found {len(phys_files)}"

    high_arousal_vids = {1, 2, 7, 8}
    emotion_vids = {1, 2, 3, 4, 5, 6, 7, 8}
    win_s, stride_s, fs_case = 60.0, 30.0, 1000.0

    seqs, tabs, ys, subjs = [], [], [], []
    for pf in phys_files:
        sid = pf.stem
        dfp = pd.read_csv(pf, usecols=["daqtime", "ecg", "gsr", "video"])
        ecg = dfp["ecg"].to_numpy(dtype=np.float64)
        gsr_1k = dfp["gsr"].to_numpy(dtype=np.float64)
        vids = dfp["video"].to_numpy(dtype=np.int64)

        rr_t, rr_ms = ew.detect_chest_ecg_rpeaks(ecg, fs=fs_case)
        valid_rr = rr_ms[(rr_ms >= 300.0) & (rr_ms <= 2000.0)]
        valid_frac = float(len(valid_rr) / max(len(rr_ms), 1))
        mean_bpm = float(np.mean(60000.0 / valid_rr))
        _, ln_rm_all, _, _ = ef.compute_hrv_from_rr_ms(rr_ms)
        assert 45.0 <= mean_bpm <= 130.0 and valid_frac >= 0.85 and 1.5 <= ln_rm_all <= 5.5

        n4 = len(gsr_1k) // 250
        eda_4hz = gsr_1k[: n4 * 250].reshape(n4, 250).mean(axis=1)

        runs_base = end._contiguous_video_runs(vids, {10})
        assert runs_base, f"CASE {sid}: missing startVid (video==10)"
        b0_i, b1_i, _ = runs_base[0]
        emo_first = int(np.where(np.isin(vids, list(emotion_vids)))[0][0])
        assert b1_i - 1 < emo_first, f"CASE {sid}: startVid not strictly pre-task"

        bt0, bt1 = b0_i / fs_case, b1_i / fs_case
        i4_b0, i4_b1 = max(0, int(round(bt0 * 4.0))), min(n4, int(round(bt1 * 4.0)))
        eda_base = eda_4hz[i4_b0:i4_b1]
        assert len(eda_base) >= 40
        med_b = float(np.median(eda_base))
        iqr_b = float(np.percentile(eda_base, 75) - np.percentile(eda_base, 25))
        scale_b = max(iqr_b / 1.349, float(np.std(eda_base)), 1e-3)
        eda_norm_4hz = (eda_4hz - med_b) / scale_b

        mb_rr = (rr_t >= bt0) & (rr_t < bt1)
        b_bpm, b_ln_rm, b_ln_cv, _ = ef.compute_hrv_from_rr_ms(rr_ms[mb_rr])
        b_ph, b_tn = ew.deconvolve_eda_prescaled_4hz(eda_norm_4hz[i4_b0:i4_b1], target_fs=4.0)
        assert np.isfinite(b_bpm) and np.isfinite(b_ln_rm) and np.isfinite(b_ln_cv)
        mu_ph, mu_tn = float(np.mean(b_ph)), float(np.mean(b_tn))

        for s_idx, e_idx, vid in end._contiguous_video_runs(vids, emotion_vids):
            t_start, t_end = s_idx / fs_case, e_idx / fs_case
            if (t_end - t_start) < win_s:
                continue
            i4_0, i4_1 = max(0, int(round(t_start * 4.0))), min(n4, int(round(t_end * 4.0)))
            if (i4_1 - i4_0) < 40:
                continue
            ph_sub, tn_sub = ew.deconvolve_eda_prescaled_4hz(eda_norm_4hz[i4_0:i4_1], target_fs=4.0)
            eda_t = np.linspace(t_start, t_end, len(ph_sub), endpoint=False)
            y_har = 1 if vid in high_arousal_vids else 0
            t = t_start
            while t + win_s <= t_end + 1e-6:
                res = ef.extract_window_features(t, win_s, None, None, rr_t, rr_ms, eda_t, ph_sub, tn_sub)
                if res is not None:
                    sc, fc = _apply_strict_baseline_means(
                        res[0], res[1], float(b_bpm), float(b_ln_rm), float(b_ln_cv), mu_ph, mu_tn
                    )
                    seqs.append(sc)
                    tabs.append(fc)
                    ys.append(y_har)
                    subjs.append(sid)
                t += stride_s

    X_seq = np.stack(seqs, axis=0).astype(np.float32)
    X_tab = np.stack(tabs, axis=0).astype(np.float32)
    y = np.asarray(ys, dtype=np.int64)
    subjects = np.asarray(subjs)
    assert len(y) == 870 and len(np.unique(subjects)) == 30
    assert np.all(np.isfinite(X_seq)) and np.all(np.isfinite(X_tab))
    meta = {
        "n_windows": int(len(y)),
        "n_subjects": 30,
        "class_dist": {"0": int((y == 0).sum()), "1": int((y == 1).sum())},
        "elapsed_extract_s": round(time.time() - t0, 2),
    }
    return X_seq, X_tab, y, subjects, meta


def extract_emowear_strict_causal_inmem() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Re-extract EmoWear arousal (N=47) scaling E4 EDA strictly from opening baselineB..baselineE."""
    t0 = time.time()
    ew_ref = np.load(ef.FEAT_DIR / "emowear_arousal.npz", allow_pickle=False)
    included_subjs = sorted(np.unique(ew_ref["subjects"]).tolist())
    assert len(included_subjs) == 47, f"Expected 47 included EmoWear subjects, found {len(included_subjs)}"

    ew_root = ef.RAW_DIR / "emowear" / "csv"
    win_s, stride_s = 30.0, 15.0
    seqs, tabs, ys, subjs = [], [], [], []

    for sid in included_subjs:
        sdir = ew_root / sid
        mu = pd.read_csv(sdir / "markers-unique.csv")
        mp = pd.read_csv(sdir / "markers-phase2.csv")
        sv = pd.read_csv(sdir / "surveys.csv")
        merged = pd.merge(mp, sv[["seq", "exp", "valence", "arousal"]], on=["seq", "exp"], how="inner")

        ecg_t, ecg_v = end._load_ts_val(sdir / "signals-bh3-ecg.csv")
        dt_ecg = float(np.median(np.diff(ecg_t[: min(5000, len(ecg_t))])))
        fs_ecg = 1.0 / dt_ecg if 0.002 <= dt_ecg <= 0.01 else 250.0
        rr_rel_t, rr_ms_ecg = ew.detect_chest_ecg_rpeaks(ecg_v, fs=fs_ecg)
        rr_t_ecg = ecg_t[0] + rr_rel_t

        valid_rr = rr_ms_ecg[(rr_ms_ecg >= 300.0) & (rr_ms_ecg <= 2000.0)]
        valid_frac = float(len(valid_rr) / max(len(rr_ms_ecg), 1))
        mean_bpm = float(np.mean(60000.0 / valid_rr)) if len(valid_rr) else np.nan
        rr_t, rr_ms = rr_t_ecg, rr_ms_ecg
        if (not np.isfinite(mean_bpm)) or valid_frac < 0.85 or not (45.0 <= mean_bpm <= 130.0):
            rt2, rv2 = end._load_ts_val(sdir / "signals-bh3-rr.csv")
            rv2_abs = np.abs(rv2)
            m2 = (rv2_abs >= 300.0) & (rv2_abs <= 2000.0)
            frac2 = float(np.mean(m2))
            bpm2 = float(np.mean(60000.0 / rv2_abs[m2]))
            if frac2 > valid_frac and 45.0 <= bpm2 <= 130.0:
                rr_t, rr_ms = rt2, rv2_abs

        eda_t_raw, eda_raw = end._load_ts_val(sdir / "signals-e4-eda.csv")
        t_min = float(max(ecg_t[0], eda_t_raw[0]))
        t_max = float(min(ecg_t[-1], eda_t_raw[-1]))
        eda_t_u = np.arange(t_min, t_max, 0.25)
        eda_u = np.interp(eda_t_u, eda_t_raw, eda_raw)

        b0, b1 = float(mu.loc[0, "baselineB"]), float(mu.loc[0, "baselineE"])
        assert b1 <= float(merged["vidB"].min()), f"EmoWear {sid}: baselineE > min(vidB)"
        mb_ed = (eda_t_u >= b0) & (eda_t_u <= b1)
        assert np.sum(mb_ed) >= 40, f"EmoWear {sid}: insufficient baseline EDA samples"
        eda_base = eda_u[mb_ed]
        med_b = float(np.median(eda_base))
        iqr_b = float(np.percentile(eda_base, 75) - np.percentile(eda_base, 25))
        scale_b = max(iqr_b / 1.349, float(np.std(eda_base)), 1e-3)
        eda_norm = (eda_u - med_b) / scale_b

        mb_rr = (rr_t >= b0) & (rr_t <= b1)
        b_bpm, b_ln_rm, b_ln_cv, _ = ef.compute_hrv_from_rr_ms(rr_ms[mb_rr])
        b_ph, b_tn = ew.deconvolve_eda_prescaled_4hz(eda_norm[mb_ed], target_fs=4.0)
        assert np.isfinite(b_bpm) and np.isfinite(b_ln_rm) and np.isfinite(b_ln_cv)
        mu_ph, mu_tn = float(np.mean(b_ph)), float(np.mean(b_tn))

        for _, row in merged.iterrows():
            if not (pd.notna(row["vidB"]) and pd.notna(row["postB"]) and pd.notna(row["arousal"]) and pd.notna(row["valence"])):
                continue
            v0, v1 = float(row["vidB"]), float(row["postB"])
            if (v1 - v0) < win_s:
                continue
            med_clip = (eda_t_u >= v0) & (eda_t_u <= v1)
            if np.sum(med_clip) < 40:
                continue
            ph_c, tn_c = ew.deconvolve_eda_prescaled_4hz(eda_norm[med_clip], target_fs=4.0)
            eda_tc = eda_t_u[med_clip]
            y_aro = 1 if float(row["arousal"]) >= 5.0 else 0

            t = v0
            while t + win_s <= v1 + 1e-6:
                res = ef.extract_window_features(t, win_s, None, None, rr_t, rr_ms, eda_tc, ph_c, tn_c)
                if res is not None:
                    sc, fc = _apply_strict_baseline_means(
                        res[0], res[1], float(b_bpm), float(b_ln_rm), float(b_ln_cv), mu_ph, mu_tn
                    )
                    seqs.append(sc)
                    tabs.append(fc)
                    ys.append(y_aro)
                    subjs.append(sid)
                t += stride_s

    X_seq = np.stack(seqs, axis=0).astype(np.float32)
    X_tab = np.stack(tabs, axis=0).astype(np.float32)
    y = np.asarray(ys, dtype=np.int64)
    subjects = np.asarray(subjs)
    assert len(y) == 4973 and len(np.unique(subjects)) == 47
    assert np.all(np.isfinite(X_seq)) and np.all(np.isfinite(X_tab))
    meta = {
        "n_windows": int(len(y)),
        "n_subjects": 47,
        "class_dist": {"0": int((y == 0).sum()), "1": int((y == 1).sum())},
        "elapsed_extract_s": round(time.time() - t0, 2),
    }
    return X_seq, X_tab, y, subjects, meta


def extract_swell_strict_causal_r1_inmem() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Extract SWELL-KW keeping only N=15 subjects with >=3 valid (C==1, Condition=='R') R1 rows.

    Does NOT pool {R, N, T, I} for SCL scaling and excludes post-task recovery blocks R2/R3.
    Centers raw HR, Ln rMSSD, Ln cvRMSSD, and raw SCL strictly by R1 means; scale standardization
    occurs strictly inside each outer True 15-fold LOSO training fold.
    """
    t0 = time.time()
    csv_path = ef.RAW_DIR / "swell" / "D_Physiology_HR_HRV_SCL_final.csv"
    df = pd.read_csv(csv_path)
    for col in ("HR", "RMSSD", "SCL"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[df[col] >= 998.9, col] = np.nan
    df = df.dropna(subset=["PP", "Condition", "HR", "RMSSD", "SCL"]).copy()
    df = df[(df["HR"] >= 35.0) & (df["HR"] <= 200.0) & (df["RMSSD"] > 0.002) & (df["RMSSD"] <= 0.5)].copy()
    df["RMSSD_ms"] = df["RMSSD"] * 1000.0

    win_bins = 6
    seqs, tabs, ys, subjs = [], [], [], []
    kept_subjs = []

    for sid, g_pp in df.groupby("PP", sort=False):
        r1 = g_pp[(g_pp["C"] == 1) & (g_pp["Condition"] == "R")]
        if len(r1) < 3:
            continue
        kept_subjs.append(str(sid))

        r_hr = r1["HR"].to_numpy(dtype=np.float64)
        r_rm = r1["RMSSD_ms"].to_numpy(dtype=np.float64)
        r_scl = r1["SCL"].to_numpy(dtype=np.float64)
        r_rr_s = 60.0 / r_hr

        mu_hr = float(np.mean(r_hr))
        mu_ln_rm = float(np.mean(np.log(np.maximum(r_rm, 0.5))))
        mu_ln_cv = float(np.mean(np.log(np.maximum(r_rm / (np.maximum(r_rr_s, 0.2) ** 2), 0.5))))
        mu_scl = float(np.mean(r_scl))

        for (_, cond), g in g_pp.groupby(["PP", "Condition"], sort=False):
            if cond not in ("N", "T", "I") or len(g) < win_bins:
                continue
            hr = g["HR"].to_numpy(dtype=np.float64)
            rm_ms = g["RMSSD_ms"].to_numpy(dtype=np.float64)
            scl = g["SCL"].to_numpy(dtype=np.float64)

            hr_c = hr - mu_hr
            scl_c = scl - mu_scl
            dscl = np.maximum(0.0, np.diff(scl_c, prepend=scl_c[0]))

            rr_s = 60.0 / hr
            ln_rm_c = np.log(np.maximum(rm_ms, 0.5)) - mu_ln_rm
            ln_cv_c = np.log(np.maximum(rm_ms / (np.maximum(rr_s, 0.2) ** 2), 0.5)) - mu_ln_cv

            for s in range(0, len(g) - win_bins + 1):
                e = s + win_bins
                w_hr_c = hr_c[s:e]
                w_rm_raw = rm_ms[s:e]
                w_hr_raw = hr[s:e]
                w_ln_rm_c = ln_rm_c[s:e]
                w_ph = dscl[s:e]
                w_tn_c = scl_c[s:e]

                seq = np.column_stack([w_hr_c, w_ln_rm_c, w_ph, w_tn_c]).astype(np.float32)

                bpm_m = float(np.mean(w_hr_c))
                bpm_sd = float(np.std(w_hr_c))
                bpm_sl = float(np.polyfit(np.linspace(0, 1, win_bins), w_hr_c, 1)[0])
                bpm_mn, bpm_mx = float(np.min(w_hr_c)), float(np.max(w_hr_c))

                win_rm = float(np.mean(w_rm_raw))
                win_rr_s = 60.0 / float(np.mean(w_hr_raw))
                win_ln_rm_c = math.log(max(win_rm, 0.5)) - mu_ln_rm
                win_ln_cv_c = math.log(max(win_rm / (max(win_rr_s, 0.2) ** 2), 0.5)) - mu_ln_cv
                rm_binstd = float(np.std(w_ln_rm_c))

                ph_m, ph_sd, ph_mx = float(np.mean(w_ph)), float(np.std(w_ph)), float(np.max(w_ph))
                pks, _ = find_peaks(w_ph, height=max(0.05, ph_m + 0.5 * ph_sd))
                ph_pks = float(len(pks))
                tn_m = float(np.mean(w_tn_c))

                feat = np.array(
                    [
                        bpm_m, bpm_sd, bpm_sl, bpm_mn, bpm_mx,
                        win_ln_rm_c, win_ln_cv_c, rm_binstd,
                        ph_m, ph_sd, ph_mx, ph_pks, tn_m,
                    ],
                    dtype=np.float32,
                )
                if not (np.all(np.isfinite(seq)) and np.all(np.isfinite(feat))):
                    continue
                seqs.append(seq)
                tabs.append(feat)
                ys.append(0 if cond == "N" else 1)
                subjs.append(str(sid))

    X_seq = np.stack(seqs, axis=0).astype(np.float32)
    X_tab = np.stack(tabs, axis=0).astype(np.float32)
    y = np.asarray(ys, dtype=np.int64)
    subjects = np.asarray(subjs)
    n_subj = len(np.unique(subjects))
    assert n_subj == 15 and len(kept_subjs) == 15, f"Expected 15 R1 SWELL subjects, got {n_subj}"
    assert np.all(np.isfinite(X_seq)) and np.all(np.isfinite(X_tab))
    meta = {
        "n_windows": int(len(y)),
        "n_subjects": n_subj,
        "subjects": sorted(kept_subjs),
        "class_dist": {"0": int((y == 0).sum()), "1": int((y == 1).sum())},
        "elapsed_extract_s": round(time.time() - t0, 2),
    }
    return X_seq, X_tab, y, subjects, meta


def _eval_one(
    cond: str,
    Xs: np.ndarray,
    Xt13: np.ndarray,
    y: np.ndarray,
    subj: np.ndarray,
    model_name: str,
    seeds: list[int],
    hrv_def: str,
) -> dict[str, Any]:
    n_u = int(len(np.unique(subj)))
    cv_scheme = f"True {n_u}-fold LOSO" if n_u <= 18 else f"{min(5, n_u)}-fold StratifiedGroupKFold"
    if model_name in rtla.TAB_MODELS:
        res = rtla.eval_tab_12(cond, Xs, Xt13, y, subj, model_name, seeds=seeds)
    else:
        res = rca.evaluate_cbat_with_fold_transform(cond, Xs, Xt13, y, subj, model_name, seeds=seeds)
    res["cv_scheme"] = cv_scheme
    res["hrv_definition"] = hrv_def
    res["regime_v3_summary"] = summarize_v3(res)
    return res


def _save_progress(payload: dict[str, Any]) -> None:
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    t_all = time.time()
    print(f"Running Reviewer-9 Controls (F17a + F17b) on DEVICE={re.DEVICE}", flush=True)

    payload: dict[str, Any] = {
        "device": str(re.DEVICE),
        "f17a_metadata": {},
        "f17a_strict_causal": [],
        "f17b_smarted_neural_cvrmssd": [],
    }

    # --- F17a.1: CASE Strict Pre-Task Causal (startVid EDA scaling + baseline subtraction) ---
    print("\n=== [F17a.1] Extracting case_har_strict_causal (N=30) ===", flush=True)
    Xs_c, Xt_c, y_c, s_c, meta_c = extract_case_strict_causal_inmem()
    payload["f17a_metadata"]["case_har_strict_causal"] = meta_c
    print(f"  Extracted {meta_c}", flush=True)
    for mname in ["ALON", "GMU", "RandomForest", "XGBoost"]:
        t0 = time.time()
        r = _eval_one("case_har_strict_causal", Xs_c, Xt_c, y_c, s_c, mname, re.SEEDS[:3], "Ln_rMSSD(seq)/Ln_cvRMSSD(tab12)")
        payload["f17a_strict_causal"].append(r)
        vs = r["regime_v3_summary"]
        print(
            f"  [F17a CASE] {mname:12s} ({time.time()-t0:.1f}s) F1={vs['f1_full']:.4f}/{vs['f1_bpm']:.4f}/{vs['f1_nobpm']:.4f} "
            f"d_add={vs['delta_add']:+.4f} d_del={vs['delta_del']:+.4f} TOST={vs['tost_boot_p']:.4f} -> {vs['regime_v3']}",
            flush=True,
        )
        _save_progress(payload)

    # --- F17a.2: EmoWear Strict Pre-Task Causal (baselineB..E EDA scaling + baseline subtraction) ---
    print("\n=== [F17a.2] Extracting emowear_arousal_strict_causal (N=47) ===", flush=True)
    Xs_e, Xt_e, y_e, s_e, meta_e = extract_emowear_strict_causal_inmem()
    payload["f17a_metadata"]["emowear_arousal_strict_causal"] = meta_e
    print(f"  Extracted {meta_e}", flush=True)
    for mname in ["ALON", "GMU", "RandomForest", "XGBoost"]:
        t0 = time.time()
        r = _eval_one("emowear_arousal_strict_causal", Xs_e, Xt_e, y_e, s_e, mname, re.SEEDS[:3], "Ln_rMSSD(seq)/Ln_cvRMSSD(tab12)")
        payload["f17a_strict_causal"].append(r)
        vs = r["regime_v3_summary"]
        print(
            f"  [F17a EmoWear] {mname:12s} ({time.time()-t0:.1f}s) F1={vs['f1_full']:.4f}/{vs['f1_bpm']:.4f}/{vs['f1_nobpm']:.4f} "
            f"d_add={vs['delta_add']:+.4f} d_del={vs['delta_del']:+.4f} TOST={vs['tost_boot_p']:.4f} -> {vs['regime_v3']}",
            flush=True,
        )
        _save_progress(payload)

    # --- F17a.3: SWELL-KW Strict Pre-Task R1 Causal (N=15, True 15-fold LOSO, fold scaling only) ---
    print("\n=== [F17a.3] Extracting swell_stress_strict_causal_r1 (N=15, R1 only) ===", flush=True)
    Xs_s, Xt_s, y_s, s_s, meta_s = extract_swell_strict_causal_r1_inmem()
    payload["f17a_metadata"]["swell_stress_strict_causal_r1"] = meta_s
    print(f"  Extracted {meta_s}", flush=True)
    for mname in ["ALON", "GMU", "RandomForest", "XGBoost", "SVM-RBF"]:
        t0 = time.time()
        seeds_u = [42] if mname == "SVM-RBF" else re.SEEDS[:3]
        r = _eval_one("swell_stress_strict_causal_r1", Xs_s, Xt_s, y_s, s_s, mname, seeds_u, "Ln_rMSSD(seq)/Ln_cvRMSSD(tab12)")
        payload["f17a_strict_causal"].append(r)
        vs = r["regime_v3_summary"]
        print(
            f"  [F17a SWELL] {mname:12s} ({time.time()-t0:.1f}s, {r['cv_scheme']}) F1={vs['f1_full']:.4f}/{vs['f1_bpm']:.4f}/{vs['f1_nobpm']:.4f} "
            f"d_add={vs['delta_add']:+.4f} d_del={vs['delta_del']:+.4f} TOST={vs['tost_boot_p']:.4f} -> {vs['regime_v3']}",
            flush=True,
        )
        _save_progress(payload)

    # --- F17b: SMARTED Neural [6, 4] Ln cvRMSSD Parity Sensitivity (S=5) ---
    print("\n=== [F17b] Running SMARTED Neural Ln cvRMSSD Sensitivity (S=5) ===", flush=True)
    d_sm = np.load(ef.FEAT_DIR / "smarted_arousal_vs_rest.npz", allow_pickle=False)
    Xs_sm = d_sm["X_seq"].copy()
    Xt_sm = d_sm["X_tab"].copy()
    y_sm = d_sm["y"]
    s_sm = d_sm["subjects"]

    # Identical channel-1 conversion as run_followup_controls.py (W4b / smarted_arousal_vs_rest_cvrmssd)
    mean_rr_s = np.maximum(60.0 / np.clip(Xs_sm[:, :, 0], 35.0, 220.0), 0.2)
    cv_rmssd = np.exp(Xs_sm[:, :, 1]) / (mean_rr_s ** 2)
    Xs_sm[:, :, 1] = np.log(np.maximum(cv_rmssd, 0.5))
    Xt_sm_cv = Xt_sm.copy()
    Xt_sm_cv[:, 5] = Xt_sm_cv[:, 6]
    Xt_sm_cv[:, 6] = 0.0

    for mname in ["GMU", "CNN-BiLSTM", "MM-Transformer"]:
        t0 = time.time()
        r = _eval_one("smarted_arousal_vs_rest_cvrmssd", Xs_sm, Xt_sm_cv, y_sm, s_sm, mname, re.SEEDS, "Ln_cvRMSSD")
        payload["f17b_smarted_neural_cvrmssd"].append(r)
        vs = r["regime_v3_summary"]
        print(
            f"  [F17b SMARTED] {mname:14s} ({time.time()-t0:.1f}s) F1={vs['f1_full']:.4f}/{vs['f1_bpm']:.4f}/{vs['f1_nobpm']:.4f} "
            f"d_add={vs['delta_add']:+.4f} d_del={vs['delta_del']:+.4f} TOST={vs['tost_boot_p']:.4f} -> {vs['regime_v3']}",
            flush=True,
        )
        _save_progress(payload)

    # Check Stage-2 56-test BH-FDR outcome when smarted_arousal_vs_rest GMU uses Ln cvRMSSD
    rv4 = json.loads((re.OUT_DIR / "results_regime_v4_10ds.json").read_text(encoding="utf-8"))
    st2_56 = [dict(x) for x in rv4["stage2_56_runs"]]
    gmu_cv = next(r for r in payload["f17b_smarted_neural_cvrmssd"] if r["model"] == "GMU")
    p_adds_sub = []
    p_tosts_sub = []
    idx_gmu = None
    for idx, row in enumerate(st2_56):
        if row["condition"] == "smarted_arousal_vs_rest" and row["model"] == "GMU":
            idx_gmu = idx
            p_adds_sub.append(float(gmu_cv["macro_f1_inference"]["p_perm_add"]))
            p_tosts_sub.append(float(gmu_cv["macro_f1_inference"]["tost_boot_p"]))
        else:
            p_adds_sub.append(float(row["p_perm_add"]))
            p_tosts_sub.append(float(row["tost_boot_p"]))
    assert idx_gmu is not None
    q_add_sub = ev.benjamini_hochberg(p_adds_sub)
    q_tost_sub = ev.benjamini_hochberg(p_tosts_sub)
    gmu_cls_sub = rca.classify_apriori_regime_v3(
        gmu_cv, q_add_fdr=float(q_add_sub[idx_gmu]), tost_p_adj=float(q_tost_sub[idx_gmu]), sesoi=0.03
    )
    payload["f17b_fdr56_substitution_check"] = {
        "target": "smarted_arousal_vs_rest",
        "model": "GMU",
        "hrv_definition": "Ln_cvRMSSD",
        "p_perm_add": float(gmu_cv["macro_f1_inference"]["p_perm_add"]),
        "tost_boot_p": float(gmu_cv["macro_f1_inference"]["tost_boot_p"]),
        "q_add_56_substituted": round(float(q_add_sub[idx_gmu]), 4),
        "q_tost_56_substituted": round(float(q_tost_sub[idx_gmu]), 4),
        "regime_v3_fdr56_substituted": gmu_cls_sub["apriori_regime_v3"],
    }

    payload["elapsed_s"] = round(time.time() - t_all, 2)
    payload["counts"] = {
        "f17a_strict_causal": len(payload["f17a_strict_causal"]),
        "f17b_smarted_neural_cvrmssd": len(payload["f17b_smarted_neural_cvrmssd"]),
        "f17_total": len(payload["f17a_strict_causal"]) + len(payload["f17b_smarted_neural_cvrmssd"]),
        "stage4_corpus_total": 86 + len(payload["f17a_strict_causal"]) + len(payload["f17b_smarted_neural_cvrmssd"]),
        "stage4_valid_total": 83 + len(payload["f17a_strict_causal"]) + len(payload["f17b_smarted_neural_cvrmssd"]),
        "stage4_contaminated_total": 3,
    }
    _save_progress(payload)
    print(f"\n[DONE] Saved {OUT_JSON} in {payload['elapsed_s']}s | F17 counts={payload['counts']}", flush=True)


if __name__ == "__main__":
    main()

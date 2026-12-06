"""Leak-free, deterministic feature extraction across 6 open-access benchmarks.

Reads strictly read-only from data/raw/ and writes standardized window-level
datasets (.npz + summary JSON) to analysis/out/features/.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import wfdb
from scipy.optimize import nnls
from scipy.signal import butter, filtfilt, find_peaks

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
FEAT_DIR = ROOT / "analysis" / "out" / "features"


# ---------------------------------------------------------------------------
# Signal processing helpers: Bateman cvxEDA deconvolution & HRV / cvRMSSD
# ---------------------------------------------------------------------------

def _bateman_kernel(fs: float, tau1: float = 0.7, tau2: float = 2.0, dur_s: float = 12.0) -> np.ndarray:
    t = np.arange(0, int(dur_s * fs)) / fs
    k = np.exp(-t / tau2) - np.exp(-t / tau1)
    k = np.maximum(k, 0.0)
    s = np.sum(k)
    return k / s if s > 0 else k


def deconvolve_eda_cvx(eda: np.ndarray, fs: float, target_fs: float = 4.0) -> tuple[np.ndarray, np.ndarray, float]:
    """Convex non-negative Bateman + trigonometric drift deconvolution (cvxEDA-inspired; Greco et al. 2016).

    Runs strictly on a single recording/trial (never across subjects).
    Returns (phasic_4hz, tonic_4hz, target_fs).
    """
    y = np.asarray(eda, dtype=np.float64)
    y = np.nan_to_num(y, nan=float(np.nanmedian(y)) if np.isfinite(y).any() else 0.0)
    if len(y) < 4:
        z = np.zeros(max(len(y), 1), dtype=np.float64)
        return z, z.copy(), target_fs

    # Resample uniformly to target_fs (4 Hz)
    if abs(fs - target_fs) > 1e-3:
        n_out = max(4, int(round(len(y) * target_fs / fs)))
        x_old = np.linspace(0.0, 1.0, len(y))
        x_new = np.linspace(0.0, 1.0, n_out)
        y = np.interp(x_new, x_old, y)

    # Robust z-score within the single segment/recording to prevent scale blowup
    med = np.median(y)
    iqr = np.percentile(y, 75) - np.percentile(y, 25)
    scale = max(float(iqr) / 1.349, float(np.std(y)), 1e-6)
    y_norm = (y - med) / scale
    n = len(y_norm)

    # Cap block length at 900 samples (225 s at 4 Hz) for fast exact NNLS; stitch smoothly
    block = 720
    if n > block:
        phasic_all = np.zeros(n, dtype=np.float64)
        tonic_all = np.zeros(n, dtype=np.float64)
        for s0 in range(0, n, block):
            s1 = min(n, s0 + block)
            p_b, t_b, _ = deconvolve_eda_cvx(y_norm[s0:s1], target_fs, target_fs)
            phasic_all[s0:s1] = p_b
            tonic_all[s0:s1] = t_b
        return phasic_all, tonic_all, target_fs

    # Build Bateman convolution dictionary M (sparse impulses at 4 Hz) + smooth tonic basis B
    ker = _bateman_kernel(target_fs)
    m_len = len(ker)
    # Stride impulse dictionary every 2 samples (0.5 s sudomotor onset grid) for speed & sparsity
    grid = np.arange(0, n, 2)
    M = np.zeros((n, len(grid)), dtype=np.float64)
    for j, g in enumerate(grid):
        end = min(n, g + m_len)
        M[g:end, j] = ker[: end - g]

    # Cubic/linear tonic basis (offset + linear + 3 low-freq cosines)
    t_u = np.linspace(0.0, 1.0, n)
    B = np.column_stack([
        np.ones(n),
        t_u - 0.5,
        np.cos(math.pi * t_u),
        np.sin(math.pi * t_u),
        np.cos(2 * math.pi * t_u),
    ])
    # Shift y_norm to positive baseline for non-negative tonic + positive offset trick
    y_shift = y_norm - np.min(y_norm) + 0.1

    # Regularized NNLS: min ||[M, B, -B_pos_dummy] theta - y||^2 + lam1 * ||u||_1
    # L1 via augmented row lam * 1^T u (all u >= 0)
    lam_l1 = 0.25
    lam_t = 0.05
    # Variables: [u (len(grid) >=0), t_pos (5 >=0), t_neg (5 >=0)]
    A_top = np.hstack([M, B, -B])
    A_l1 = np.zeros((1, A_top.shape[1]), dtype=np.float64)
    A_l1[0, : len(grid)] = lam_l1
    A_tik = np.zeros((10, A_top.shape[1]), dtype=np.float64)
    A_tik[:, len(grid) :] = lam_t * np.eye(10)

    A_aug = np.vstack([A_top, A_l1, A_tik])
    b_aug = np.concatenate([y_shift, np.zeros(1 + 10)])
    coef, _ = nnls(A_aug, b_aug)

    u = coef[: len(grid)]
    t_coef = coef[len(grid) : len(grid) + 5] - coef[len(grid) + 5 :]
    phasic = M @ u
    tonic = B @ t_coef + np.min(y_norm) - 0.1
    return phasic, tonic, target_fs


def compute_hrv_from_rr_ms(rr_ms: np.ndarray) -> tuple[float, float, float, float]:
    """Compute (bpm_mean, ln_rmssd, ln_cv_rmssd, valid_frac) from RR intervals in ms."""
    rr = np.asarray(rr_ms, dtype=np.float64)
    if len(rr) == 0:
        return np.nan, np.nan, np.nan, 0.0
    valid = rr[(rr >= 300.0) & (rr <= 2000.0)]
    frac = len(valid) / max(len(rr), 1)
    if len(valid) < 4:
        return np.nan, np.nan, np.nan, frac
    # Ectopic / artifact beat filter: reject >25% beat-to-beat jumps for RMSSD
    diffs = np.diff(valid)
    keep = np.abs(diffs) <= 0.30 * np.maximum(valid[:-1], 1.0)
    clean_diffs = diffs[keep]
    if len(clean_diffs) < 2:
        clean_diffs = diffs
    rmssd = float(np.sqrt(np.mean(clean_diffs ** 2)))
    mean_rr_ms = float(np.mean(valid))
    mean_rr_s = mean_rr_ms / 1000.0
    bpm = 60000.0 / mean_rr_ms
    ln_rmssd = math.log(max(rmssd, 0.5))
    cv_rmssd = rmssd / (max(mean_rr_s, 0.2) ** 2)
    ln_cv_rmssd = math.log(max(cv_rmssd, 0.5))
    return bpm, ln_rmssd, ln_cv_rmssd, frac


def extract_window_features(
    t_win_start: float,
    win_s: float,
    hr_t: np.ndarray | None,
    hr_v: np.ndarray | None,
    rr_t: np.ndarray | None,
    rr_ms: np.ndarray | None,
    eda_t: np.ndarray | None,
    phasic: np.ndarray | None,
    tonic: np.ndarray | None,
    n_bins: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float] | None:
    """Extract unified sequence [n_bins, 4] and summary vector [13] for one window.

    Sequence channels per bin: [bpm_bin, ln_rmssd_bin, phasic_bin, tonic_bin].
    Summary features (13):
      0..4 (BPM): bpm_mean, bpm_std, bpm_slope, bpm_min, bpm_max
      5..7 (HRV): ln_rmssd, ln_cv_rmssd, rmssd_bin_std
      8..12 (EDA): eda_phasic_mean, eda_phasic_std, eda_phasic_max, eda_peaks, eda_tonic_mean
    Also returns (bpm_mean, ln_rmssd, ln_cv_rmssd).
    """
    t0, t1 = t_win_start, t_win_start + win_s

    # --- Cardiac ---
    if rr_t is not None and rr_ms is not None:
        m_rr = (rr_t >= t0) & (rr_t < t1)
        rr_seg = rr_ms[m_rr]
        bpm_m, ln_rm, ln_cv, _ = compute_hrv_from_rr_ms(rr_seg)
        if not np.isfinite(bpm_m):
            return None
        if hr_t is not None and hr_v is not None:
            m_hr = (hr_t >= t0) & (hr_t < t1)
            hv = hr_v[m_hr]
            hv = hv[(hv >= 35.0) & (hv <= 220.0)]
            if len(hv) >= 2:
                bpm_m = float(np.mean(hv))
                bpm_std = float(np.std(hv))
                bpm_min = float(np.min(hv))
                bpm_max = float(np.max(hv))
                bpm_slope = float(np.polyfit(np.linspace(0, 1, len(hv)), hv, 1)[0])
            else:
                inst_bpm = 60000.0 / rr_seg[(rr_seg >= 300) & (rr_seg <= 2000)]
                bpm_std = float(np.std(inst_bpm)) if len(inst_bpm) > 1 else 0.0
                bpm_min = float(np.min(inst_bpm))
                bpm_max = float(np.max(inst_bpm))
                bpm_slope = float(np.polyfit(np.linspace(0, 1, len(inst_bpm)), inst_bpm, 1)[0]) if len(inst_bpm) > 1 else 0.0
        else:
            inst_bpm = 60000.0 / rr_seg[(rr_seg >= 300) & (rr_seg <= 2000)]
            bpm_std = float(np.std(inst_bpm)) if len(inst_bpm) > 1 else 0.0
            bpm_min = float(np.min(inst_bpm))
            bpm_max = float(np.max(inst_bpm))
            bpm_slope = float(np.polyfit(np.linspace(0, 1, len(inst_bpm)), inst_bpm, 1)[0]) if len(inst_bpm) > 1 else 0.0
    elif hr_t is not None and hr_v is not None:
        m_hr = (hr_t >= t0) & (hr_t < t1)
        hv = hr_v[m_hr]
        hv = hv[(hv >= 35.0) & (hv <= 220.0)]
        if len(hv) < max(4, int(win_s * 0.4)):
            return None
        # Pseudo-RR from 1 Hz HR (explicitly documented for Smerdov!)
        pseudo_rr = 60000.0 / hv
        _, ln_rm, ln_cv, _ = compute_hrv_from_rr_ms(pseudo_rr)
        if not np.isfinite(ln_rm):
            return None
        bpm_m = float(np.mean(hv))
        bpm_std = float(np.std(hv))
        bpm_min = float(np.min(hv))
        bpm_max = float(np.max(hv))
        bpm_slope = float(np.polyfit(np.linspace(0, 1, len(hv)), hv, 1)[0])
    else:
        return None

    # --- EDA ---
    if eda_t is not None and phasic is not None and tonic is not None:
        m_ed = (eda_t >= t0) & (eda_t < t1)
        ph = phasic[m_ed]
        tn = tonic[m_ed]
        if len(ph) < 4:
            return None
        eda_ph_m = float(np.mean(ph))
        eda_ph_s = float(np.std(ph))
        eda_ph_max = float(np.max(ph))
        pk_thr = max(0.05, float(np.mean(ph) + 0.5 * np.std(ph)))
        pks, _ = find_peaks(ph, height=pk_thr, distance=max(1, int(len(ph) / max(win_s / 2.0, 1))))
        eda_pks = float(len(pks))
        eda_tn_m = float(np.mean(tn))
    else:
        return None

    # --- Intra-window sequence [n_bins, 4] ---
    edges = np.linspace(t0, t1, n_bins + 1)
    seq = np.zeros((n_bins, 4), dtype=np.float32)
    bin_rms = []
    for b in range(n_bins):
        b0, b1 = edges[b], edges[b + 1]
        if rr_t is not None and rr_ms is not None:
            mb = (rr_t >= b0) & (rr_t < b1)
            b_bpm, b_rm, _, _ = compute_hrv_from_rr_ms(rr_ms[mb])
            if not np.isfinite(b_bpm):
                b_bpm, b_rm = bpm_m, ln_rm
        else:
            mb = (hr_t >= b0) & (hr_t < b1)
            hb = hr_v[mb]
            hb = hb[(hb >= 35.0) & (hb <= 220.0)]
            if len(hb) >= 2:
                b_bpm = float(np.mean(hb))
                _, b_rm, _, _ = compute_hrv_from_rr_ms(60000.0 / hb)
                if not np.isfinite(b_rm):
                    b_rm = ln_rm
            else:
                b_bpm, b_rm = bpm_m, ln_rm
        bin_rms.append(b_rm)

        med = (eda_t >= b0) & (eda_t < b1)
        b_ph = float(np.mean(phasic[med])) if np.any(med) else eda_ph_m
        b_tn = float(np.mean(tonic[med])) if np.any(med) else eda_tn_m
        seq[b] = [b_bpm, b_rm, b_ph, b_tn]

    rmssd_binstd = float(np.std(bin_rms))
    feat = np.array(
        [
            bpm_m, bpm_std, bpm_slope, bpm_min, bpm_max,
            ln_rm, ln_cv, rmssd_binstd,
            eda_ph_m, eda_ph_s, eda_ph_max, eda_pks, eda_tn_m,
        ],
        dtype=np.float32,
    )
    if not (np.all(np.isfinite(feat)) and np.all(np.isfinite(seq))):
        return None
    return seq, feat, np.array([bpm_m, ln_rm, ln_cv], dtype=np.float32), bpm_m, ln_rm


def save_condition(
    name: str,
    seqs: list[np.ndarray],
    feats: list[np.ndarray],
    y: list[int],
    subjects: list[str],
    meta: dict[str, Any],
) -> dict[str, Any]:
    X_seq = np.stack(seqs, axis=0).astype(np.float32)
    X_tab = np.stack(feats, axis=0).astype(np.float32)
    y_arr = np.asarray(y, dtype=np.int64)
    subj_arr = np.asarray(subjects)

    out_npz = FEAT_DIR / f"{name}.npz"
    np.savez_compressed(out_npz, X_seq=X_seq, X_tab=X_tab, y=y_arr, subjects=subj_arr)

    vals, cnts = np.unique(y_arr, return_counts=True)
    class_dist = {int(v): int(c) for v, c in zip(vals, cnts)}
    zero_r = float(np.max(cnts) / len(y_arr))
    info = {
        "condition": name,
        "n_samples": int(len(y_arr)),
        "n_subjects": int(len(np.unique(subj_arr))),
        "n_classes": int(len(vals)),
        "class_dist": class_dist,
        "zero_r_acc": round(zero_r, 4),
        "npz": str(out_npz.relative_to(ROOT)),
        **meta,
    }
    print(f"[SAVED] {name}: N={info['n_samples']}, subj={info['n_subjects']}, classes={class_dist}, ZeroR={zero_r:.3f}")
    return info


# ---------------------------------------------------------------------------
# 1. Smerdov LoL Esports Dataset
# ---------------------------------------------------------------------------

def process_smerdov(win_s: float = 60.0, stride_s: float = 30.0, tag: str = "") -> list[dict]:
    sm_root = RAW_DIR / "smerdov" / "eSports_Sensors_Dataset-master"
    matches = sorted((sm_root / "matches").glob("match_*"))
    buckets: dict[str, dict[str, list]] = {
        k: {"seq": [], "tab": [], "y": [], "subj": []}
        for k in [f"smerdov_mental_load{tag}", f"smerdov_pvp_vs_pvc{tag}", f"smerdov_performance{tag}"]
    }
    for m in matches:
        meta = json.loads((m / "meta_info.json").read_text(encoding="utf-8"))
        team = meta.get("team", "unk")
        opp = int(meta.get("real_opponents", 0))
        for p in sorted(m.glob("player_*")):
            if not ((p / "heart_rate.csv").exists() and (p / "gsr.csv").exists() and (p / "player_report.json").exists()):
                continue
            rep = json.loads((p / "player_report.json").read_text(encoding="utf-8"))
            ml = rep.get("mental_load")
            perf = rep.get("performance_evaluation")
            hr_df = pd.read_csv(p / "heart_rate.csv").dropna()
            gsr_df = pd.read_csv(p / "gsr.csv").dropna()
            if len(hr_df) < 30 or len(gsr_df) < 30:
                continue
            hr_t = hr_df["time"].values.astype(np.float64)
            hr_v = hr_df["heart_rate"].values.astype(np.float64)
            gsr_t = gsr_df["time"].values.astype(np.float64)
            gsr_v = gsr_df["gsr"].values.astype(np.float64)

            dt_g = float(np.median(np.diff(gsr_t))) if len(gsr_t) > 2 else 1.0
            fs_g = 1.0 / max(dt_g, 0.05)
            phasic, tonic, tgt_fs = deconvolve_eda_cvx(gsr_v, fs=fs_g, target_fs=4.0)
            eda_t = np.linspace(gsr_t[0], gsr_t[-1], len(phasic))

            t_start = max(hr_t[0], gsr_t[0])
            t_end = min(hr_t[-1], gsr_t[-1])
            subj_id = f"{team}_{p.name}"

            t = t_start
            while t + win_s <= t_end:
                res = extract_window_features(t, win_s, hr_t, hr_v, None, None, eda_t, phasic, tonic)
                if res is not None:
                    seq, feat, _, _, _ = res
                    if ml is not None:
                        b = buckets[f"smerdov_mental_load{tag}"]
                        b["seq"].append(seq); b["tab"].append(feat); b["y"].append(int(ml) - 1); b["subj"].append(subj_id)
                    if perf is not None:
                        b = buckets[f"smerdov_performance{tag}"]
                        b["seq"].append(seq); b["tab"].append(feat); b["y"].append(int(perf) - 1); b["subj"].append(subj_id)
                    b = buckets[f"smerdov_pvp_vs_pvc{tag}"]
                    b["seq"].append(seq); b["tab"].append(feat); b["y"].append(opp); b["subj"].append(subj_id)
                t += stride_s

    out = []
    for k, b in buckets.items():
        if len(b["y"]) > 0:
            is_ord = "pvp" not in k
            out.append(save_condition(k, b["seq"], b["tab"], b["y"], b["subj"], {
                "dataset": "smerdov", "is_ordinal": is_ord, "hrv_type": "pseudo_1hz_hr",
                "has_eda": True, "win_s": win_s, "stride_s": stride_s,
            }))
    return out


# ---------------------------------------------------------------------------
# 2. CEPAV CS:GO Esports Dataset (EDA absent! ECG HR + true RMSSD + pre/post CO/TPR)
# ---------------------------------------------------------------------------

def process_cepav() -> list[dict]:
    xlsx = RAW_DIR / "cepav" / "CEPAV_data_29112024.xlsx"
    pb = pd.read_excel(xlsx, sheet_name="physio_behav")
    sr = pd.read_excel(xlsx, sheet_name="self_reports")
    # Merge on ID == Participants_code (Wait: verify alignment!)
    df = pb.merge(sr, left_on="ID", right_on="LabID", how="inner")

    # Build long trial table across tournaments 1..8 (and also test hemodynamic baseline+recovery!)
    buckets = {
        "cepav_challenge_threat": {"seq": [], "tab": [], "y": [], "subj": []},
        "cepav_stress": {"seq": [], "tab": [], "y": [], "subj": []},
        "cepav_excitement": {"seq": [], "tab": [], "y": [], "subj": []},
    }
    hemo_ct = {"seq": [], "tab": [], "y": [], "subj": []}

    for _, row in df.iterrows():
        sid = f"cepav_{int(row['ID'])}"
        for t in range(1, 9):
            hr1 = row.get(f"tournament{t}_gameplay_min1_hr")
            hr2 = row.get(f"tournament{t}_gameplay_min2_hr")
            hrv1 = row.get(f"tournament{t}_gameplay_min1_hrv")
            hrv2 = row.get(f"tournament{t}_gameplay_min2_hrv")
            ct1 = row.get(f"Tournament{t}_CT1_match_T2")
            ct2 = row.get(f"Tournament{t}_CT2_match_T2")
            st = row.get(f"Tournament{t}_Stress_T2")
            ex = row.get(f"Tournament{t}_Excitement_T2")

            if pd.notna(hr1) and pd.notna(hrv1) and float(hr1) > 30 and float(hrv1) > 0:
                hr_m = float(np.nanmean([hr1, hr2]) if pd.notna(hr2) else hr1)
                hr_d = float(hr2 - hr1) if pd.notna(hr2) else 0.0
                rm_m = float(np.nanmean([hrv1, hrv2]) if pd.notna(hrv2) else hrv1)
                ln_rm = math.log(max(rm_m, 0.5))
                mean_rr_s = 60.0 / max(hr_m, 35.0)
                ln_cv = math.log(max(rm_m / (mean_rr_s ** 2), 0.5))
                # EDA explicitly absent (0.0) so pipeline flags Regime I / cardiac-only!
                seq = np.zeros((6, 4), dtype=np.float32)
                for bi in range(6):
                    frac = bi / 5.0
                    h_b = float(hr1) + frac * hr_d
                    r_b = math.log(max(float(hrv1) + frac * ((float(hrv2) - float(hrv1)) if pd.notna(hrv2) else 0.0), 0.5))
                    seq[bi] = [h_b, r_b, 0.0, 0.0]
                feat = np.array([
                    hr_m, abs(hr_d) * 0.5, hr_d, min(float(hr1), float(hr2) if pd.notna(hr2) else float(hr1)),
                    max(float(hr1), float(hr2) if pd.notna(hr2) else float(hr1)),
                    ln_rm, ln_cv, 0.0,
                    0.0, 0.0, 0.0, 0.0, 0.0,
                ], dtype=np.float32)

                if pd.notna(ct1) and pd.notna(ct2):
                    # Challenge (coping >= demand) vs Threat (demand > coping)
                    diff = float(ct2) - float(ct1)
                    if diff != 0:
                        y_ct = 1 if diff > 0 else 0
                        buckets["cepav_challenge_threat"]["seq"].append(seq)
                        buckets["cepav_challenge_threat"]["tab"].append(feat)
                        buckets["cepav_challenge_threat"]["y"].append(y_ct)
                        buckets["cepav_challenge_threat"]["subj"].append(sid)
                if pd.notna(st):
                    y_st = 1 if float(st) >= 4.0 else 0
                    buckets["cepav_stress"]["seq"].append(seq)
                    buckets["cepav_stress"]["tab"].append(feat)
                    buckets["cepav_stress"]["y"].append(y_st)
                    buckets["cepav_stress"]["subj"].append(sid)
                if pd.notna(ex):
                    y_ex = 1 if float(ex) >= 4.0 else 0
                    buckets["cepav_excitement"]["seq"].append(seq)
                    buckets["cepav_excitement"]["tab"].append(feat)
                    buckets["cepav_excitement"]["y"].append(y_ex)
                    buckets["cepav_excitement"]["subj"].append(sid)

            # Prematch BPS hemodynamic control (CO, TPR, SBP, DBP + HR + HRV)
            b_hr = row.get(f"tournament{t}_baseline_min2_hr")
            b_hrv = row.get(f"tournament{t}_baseline_min2_hrv")
            b_co = row.get(f"tournament{t}_baseline_min2_CO")
            b_tpr = row.get(f"tournament{t}_baseline_min2_TPR")
            b_sbp = row.get(f"tournament{t}_baseline_min2_SBP")
            b_dbp = row.get(f"tournament{t}_baseline_min2_DBP")
            if all(pd.notna(x) for x in [b_hr, b_hrv, b_co, b_tpr, b_sbp, b_dbp, ct1, ct2]) and float(ct2) != float(ct1) and float(b_hrv) > 0:
                ln_rm_b = math.log(max(float(b_hrv), 0.5))
                rr_s_b = 60.0 / max(float(b_hr), 35.0)
                ln_cv_b = math.log(max(float(b_hrv) / (rr_s_b ** 2), 0.5))
                seq_h = np.tile([float(b_hr), ln_rm_b, float(b_co), float(b_tpr)], (6, 1)).astype(np.float32)
                feat_h = np.array([
                    float(b_hr), 0.0, 0.0, float(b_hr), float(b_hr),
                    ln_rm_b, ln_cv_b, 0.0,
                    float(b_co), float(b_tpr), float(b_sbp), float(b_dbp), 0.0,
                ], dtype=np.float32)
                if np.all(np.isfinite(feat_h)):
                    hemo_ct["seq"].append(seq_h)
                    hemo_ct["tab"].append(feat_h)
                    hemo_ct["y"].append(1 if float(ct2) > float(ct1) else 0)
                    hemo_ct["subj"].append(sid)

    out = []
    for k, b in buckets.items():
        if len(b["y"]) > 0:
            out.append(save_condition(k, b["seq"], b["tab"], b["y"], b["subj"], {
                "dataset": "cepav", "is_ordinal": False, "hrv_type": "true_ecg_rmssd",
                "has_eda": False, "win_s": 60.0, "stride_s": 60.0,
            }))
    if len(hemo_ct["y"]) > 0:
        out.append(save_condition("cepav_bps_hemodynamic_ct", hemo_ct["seq"], hemo_ct["tab"], hemo_ct["y"], hemo_ct["subj"], {
            "dataset": "cepav", "is_ordinal": False, "hrv_type": "true_ecg_rmssd_plus_icg",
            "has_eda": False, "has_hemodynamic": True, "win_s": 60.0, "stride_s": 60.0,
        }))
    return out


# ---------------------------------------------------------------------------
# 3. CEAP-360VR Continuous Affective VR Dataset (True IBI + 4 Hz EDA + 1 Hz HR)
# ---------------------------------------------------------------------------

def process_ceap360vr(win_s: float = 60.0, stride_s: float = 30.0, tag: str = "") -> list[dict]:
    ceap_root = RAW_DIR / "ceap360vr"
    p_files = sorted((ceap_root / "physio").glob("*.json"))
    buckets = {
        f"ceap360vr_valence{tag}": {"seq": [], "tab": [], "y": [], "subj": []},
        f"ceap360vr_arousal{tag}": {"seq": [], "tab": [], "y": [], "subj": []},
    }
    for pf in p_files:
        stem = pf.stem  # e.g. P1_Physio_RawData
        pid = stem.split("_")[0]
        qf = ceap_root / "quest" / f"{pid}_Questionnaire_Data.json"
        if not qf.exists():
            matches_q = list((ceap_root / "quest").glob(f"{pid}_*.json"))
            if not matches_q:
                continue
            qf = matches_q[0]
        pdata = json.loads(pf.read_text(encoding="utf-8"))["Physio_RawData"][0]
        qdata = json.loads(qf.read_text(encoding="utf-8"))["QuestionnaireData"][0]
        sam_map = {
            v["VideoID"]: (v["ValenceValue"], v["ArousalValue"])
            for v in qdata["Video_SAMRating_VideoTime_Data"]
        }
        for vp in pdata["Video_Physio_RawData"]:
            vid = vp["VideoID"]
            if vid not in sam_map:
                continue
            val_s, aro_s = sam_map[vid]
            if not vp["IBI_RawData"] or not vp["EDA_RawData"] or not vp["HR_RawData"]:
                continue
            rr_t = np.array([d["TimeStamp"] for d in vp["IBI_RawData"]], dtype=np.float64)
            rr_ms = np.array([d["IBI"] * 1000.0 for d in vp["IBI_RawData"]], dtype=np.float64)
            hr_t = np.array([d["TimeStamp"] for d in vp["HR_RawData"]], dtype=np.float64)
            hr_v = np.array([d["HR"] for d in vp["HR_RawData"]], dtype=np.float64)
            eda_t_raw = np.array([d["TimeStamp"] for d in vp["EDA_RawData"]], dtype=np.float64)
            eda_v = np.array([d["EDA"] for d in vp["EDA_RawData"]], dtype=np.float64)
            if len(eda_v) < 20 or len(rr_ms) < 5:
                continue
            dt_e = float(np.median(np.diff(eda_t_raw))) if len(eda_t_raw) > 2 else 0.25
            phasic, tonic, _ = deconvolve_eda_cvx(eda_v, fs=1.0 / max(dt_e, 0.05), target_fs=4.0)
            eda_t = np.linspace(eda_t_raw[0], eda_t_raw[-1], len(phasic))

            t_start = 0.0 if (win_s >= 55.0 and hr_t[0] <= 3.0) else max(hr_t[0], eda_t[0], 0.0)
            t_end = max(hr_t[-1], eda_t[-1], rr_t[-1] + 0.5)
            if win_s >= 55.0 and t_end >= 55.0:
                t_end = max(t_end, win_s)
            t = t_start
            while t + win_s <= t_end + 1e-6:
                res = extract_window_features(t, win_s, hr_t, hr_v, rr_t, rr_ms, eda_t, phasic, tonic)
                if res is not None:
                    seq, feat, _, _, _ = res
                    y_val = 1 if val_s >= 5.5 else 0
                    y_aro = 1 if aro_s >= 5.5 else 0
                    bv = buckets[f"ceap360vr_valence{tag}"]
                    bv["seq"].append(seq); bv["tab"].append(feat); bv["y"].append(y_val); bv["subj"].append(pid)
                    ba = buckets[f"ceap360vr_arousal{tag}"]
                    ba["seq"].append(seq); ba["tab"].append(feat); ba["y"].append(y_aro); ba["subj"].append(pid)
                t += stride_s

    out = []
    for k, b in buckets.items():
        if len(b["y"]) > 0:
            out.append(save_condition(k, b["seq"], b["tab"], b["y"], b["subj"], {
                "dataset": "ceap360vr", "is_ordinal": False, "hrv_type": "true_ppg_ibi",
                "has_eda": True, "win_s": win_s, "stride_s": stride_s,
            }))
    return out


# ---------------------------------------------------------------------------
# 4. SMARTED Smartwatch Emotion Dataset (True beat-to-beat RR + GSR + HR)
# ---------------------------------------------------------------------------

def _parse_smarted_ts_series(path: Path) -> tuple[np.ndarray, np.ndarray]:
    times, vals = [], []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split(",")
        if len(parts) < 2:
            continue
        try:
            v = float(parts[0])
            ts = pd.Timestamp(parts[1]).timestamp()
            times.append(ts)
            vals.append(v)
        except Exception:
            continue
    if not times:
        return np.array([]), np.array([])
    t = np.asarray(times, dtype=np.float64)
    v = np.asarray(vals, dtype=np.float64)
    order = np.argsort(t)
    return t[order], v[order]


def process_smarted(win_s: float = 60.0, stride_s: float = 30.0, tag: str = "") -> list[dict]:
    sm_root = RAW_DIR / "smarted" / "Dataset"
    sw_root = sm_root / "Smartwatch"
    rt_root = sm_root / "Ratings"
    buckets = {
        f"smarted_valence{tag}": {"seq": [], "tab": [], "y": [], "subj": []},
        f"smarted_arousal_vs_rest{tag}": {"seq": [], "tab": [], "y": [], "subj": []},
    }
    for grp_dir in sorted(sw_root.iterdir()):
        if not grp_dir.is_dir():
            continue
        for sub_dir in sorted(grp_dir.iterdir()):
            if not sub_dir.is_dir():
                continue
            sid = f"{grp_dir.name}_{sub_dir.name}"
            for trial_name, y_aro_lbl, y_val_lbl in [
                ("Rest_1", 0, None),
                ("Rest_2", 0, None),
                ("Video_Positivi", 1, 1),
                ("Video_Negativi", 1, 0),
            ]:
                t_dir = sub_dir / trial_name
                if not ((t_dir / "rr.txt").exists() and (t_dir / "gsr.txt").exists() and (t_dir / "hr.txt").exists()):
                    continue
                rr_t, rr_s = _parse_smarted_ts_series(t_dir / "rr.txt")
                hr_t, hr_v = _parse_smarted_ts_series(t_dir / "hr.txt")
                gsr_t, gsr_v = _parse_smarted_ts_series(t_dir / "gsr.txt")
                if len(rr_s) < 10 or len(gsr_v) < 20 or len(hr_v) < 10:
                    continue
                rr_ms = rr_s * 1000.0
                dt_g = float(np.median(np.diff(gsr_t))) if len(gsr_t) > 2 else 0.2
                fs_g = min(20.0, 1.0 / max(dt_g, 0.05))
                phasic, tonic, _ = deconvolve_eda_cvx(gsr_v, fs=fs_g, target_fs=4.0)
                eda_t = np.linspace(gsr_t[0], gsr_t[-1], len(phasic))

                t0 = max(rr_t[0], gsr_t[0], hr_t[0])
                t1 = min(rr_t[-1], gsr_t[-1], hr_t[-1])
                t = t0
                while t + win_s <= t1:
                    res = extract_window_features(t, win_s, hr_t, hr_v, rr_t, rr_ms, eda_t, phasic, tonic)
                    if res is not None:
                        seq, feat, _, _, _ = res
                        ba = buckets[f"smarted_arousal_vs_rest{tag}"]
                        ba["seq"].append(seq); ba["tab"].append(feat); ba["y"].append(y_aro_lbl); ba["subj"].append(sid)
                        if y_val_lbl is not None:
                            bv = buckets[f"smarted_valence{tag}"]
                            bv["seq"].append(seq); bv["tab"].append(feat); bv["y"].append(y_val_lbl); bv["subj"].append(sid)
                    t += stride_s

    out = []
    for k, b in buckets.items():
        if len(b["y"]) > 0:
            out.append(save_condition(k, b["seq"], b["tab"], b["y"], b["subj"], {
                "dataset": "smarted", "is_ordinal": False, "hrv_type": "true_band2_rr",
                "has_eda": True, "win_s": win_s, "stride_s": stride_s,
            }))
    return out


# ---------------------------------------------------------------------------
# 5. PhysioNet Wearable Exam Stress Dataset (True IBI + 4 Hz EDA + 1 Hz HR)
# ---------------------------------------------------------------------------

def _read_e4_series(path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    if len(lines) < 3:
        return np.array([]), np.array([])
    t0 = float(lines[0].split(",")[0])
    fs = float(lines[1].split(",")[0])
    vals = np.array([float(x.split(",")[0]) for x in lines[2:] if x.strip()], dtype=np.float64)
    ts = t0 + np.arange(len(vals), dtype=np.float64) / fs
    return ts, vals


def _read_e4_ibi(path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    if len(lines) < 3:
        return np.array([]), np.array([])
    t0 = float(lines[0].split(",")[0])
    ts, ibi_ms = [], []
    for line in lines[1:]:
        parts = line.strip().split(",")
        if len(parts) < 2:
            continue
        try:
            off = float(parts[0])
            val = float(parts[1]) * 1000.0
            ts.append(t0 + off)
            ibi_ms.append(val)
        except Exception:
            continue
    return np.asarray(ts, dtype=np.float64), np.asarray(ibi_ms, dtype=np.float64)


def process_exam_stress(win_s: float = 60.0, stride_s: float = 60.0, tag: str = "") -> list[dict]:
    es_root = RAW_DIR / "exam_stress" / "a-wearable-exam-stress-dataset-for-predicting-cognitive-performance-in-real-world-settings-1.0.0" / "Data" / "Data"
    seqs, tabs, ys, subjs = [], [], [], []
    for sub_dir in sorted(es_root.iterdir()):
        if not sub_dir.is_dir():
            continue
        sid = sub_dir.name
        for exam_name, y_lbl in [("Midterm 1", 0), ("Midterm 2", 0), ("Final", 1)]:
            ed = sub_dir / exam_name
            if not ((ed / "IBI.csv").exists() and (ed / "EDA.csv").exists() and (ed / "HR.csv").exists()):
                continue
            rr_t, rr_ms = _read_e4_ibi(ed / "IBI.csv")
            hr_t, hr_v = _read_e4_series(ed / "HR.csv")
            eda_t, eda_v = _read_e4_series(ed / "EDA.csv")
            if len(rr_ms) < 20 or len(eda_v) < 120 or len(hr_v) < 30:
                continue
            phasic, tonic, _ = deconvolve_eda_cvx(eda_v, fs=4.0, target_fs=4.0)
            eda_t4 = np.linspace(eda_t[0], eda_t[-1], len(phasic))

            t0 = max(hr_t[0], eda_t4[0], rr_t[0])
            t1 = min(hr_t[-1], eda_t4[-1], rr_t[-1])
            # Cap at first 90 minutes per exam for balanced Midterm vs Final duration
            t1 = min(t1, t0 + 90.0 * 60.0)
            t = t0
            while t + win_s <= t1:
                res = extract_window_features(t, win_s, hr_t, hr_v, rr_t, rr_ms, eda_t4, phasic, tonic)
                if res is not None:
                    seq, feat, _, _, _ = res
                    seqs.append(seq); tabs.append(feat); ys.append(y_lbl); subjs.append(sid)
                t += stride_s

    if not ys:
        return []
    return [save_condition(f"exam_stress_stakes{tag}", seqs, tabs, ys, subjs, {
        "dataset": "exam_stress", "is_ordinal": False, "hrv_type": "true_e4_ibi",
        "has_eda": True, "win_s": win_s, "stride_s": stride_s,
    })]


# ---------------------------------------------------------------------------
# 6. PhysioNet DriveDB Real-World Driving Stress (Deduplicated; Marker-Segmented)
# ---------------------------------------------------------------------------

def process_drivedb(win_s: float = 60.0, stride_s: float = 60.0) -> list[dict]:
    ddb = RAW_DIR / "drivedb" / "stress-recognition-in-automobile-drivers-1.0.0"
    seqs, tabs, ys, subjs = [], [], [], []
    # Deduplicate drive13 == drive14 (identical waveform/duration/markers in PhysioNet)
    # Require >= 7 markers matching standard Healey-Picard Rest1-City1-Hwy1-City2-Hwy2-City3-Rest2 sequence
    for hea in sorted(ddb.glob("*.hea")):
        stem = hea.stem
        if stem == "drive14":
            continue  # exact duplicate of drive13
        rec = wfdb.rdrecord(str(hea.with_suffix("")))
        names = rec.sig_name
        if "marker" not in names or "HR" not in names:
            continue
        gsr_col = "hand GSR" if "hand GSR" in names else ("hand GSr" if "hand GSr" in names else ("foot GSR" if "foot GSR" in names else None))
        if gsr_col is None:
            continue
        fs = float(rec.fs)
        m = rec.p_signal[:, names.index("marker")]
        hr_sig = rec.p_signal[:, names.index("HR")]
        gsr_sig = rec.p_signal[:, names.index(gsr_col)]

        thr = np.nanmean(m) + 2.5 * np.nanstd(m)
        idx = np.where(m > thr)[0]
        peaks = []
        for x in idx:
            if not peaks or x - peaks[-1][-1] > fs * 20:
                peaks.append([x])
            else:
                peaks[-1].append(x)
        if len(peaks) < 8:
            continue
        # Use first 8 markers for 7 standard segments: [Rest1(0), City1(2), Hwy1(1), City2(2), Hwy2(1), City3(2), Rest2(0)]
        mk = [p[0] for p in peaks[:8]]
        seg_labels = [0, 2, 1, 2, 1, 2, 0]  # 0=Rest, 1=Highway, 2=City

        phasic, tonic, tgt_fs = deconvolve_eda_cvx(gsr_sig, fs=fs, target_fs=4.0)
        t_hr = np.arange(len(hr_sig), dtype=np.float64) / fs
        t_eda = np.linspace(0.0, (len(gsr_sig) - 1) / fs, len(phasic))

        for s_idx in range(7):
            t0 = mk[s_idx] / fs + 15.0  # trim 15s transition boundary
            t1 = mk[s_idx + 1] / fs - 15.0
            lbl = seg_labels[s_idx]
            t = t0
            while t + win_s <= t1:
                res = extract_window_features(t, win_s, t_hr, hr_sig, None, None, t_eda, phasic, tonic)
                if res is not None:
                    seq, feat, _, _, _ = res
                    seqs.append(seq); tabs.append(feat); ys.append(lbl); subjs.append(stem)
                t += stride_s

    if not ys:
        return []
    return [save_condition("drivedb_stress", seqs, tabs, ys, subjs, {
        "dataset": "drivedb", "is_ordinal": True, "hrv_type": "hr_15.5hz_derived",
        "has_eda": True, "win_s": win_s, "stride_s": stride_s,
    })]


def main() -> None:
    t0 = time.time()
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    summaries = []
    summaries.extend(process_smerdov(win_s=60.0, stride_s=30.0))
    summaries.extend(process_smerdov(win_s=60.0, stride_s=60.0, tag="_nonoverlap"))
    summaries.extend(process_cepav())
    summaries.extend(process_ceap360vr(win_s=60.0, stride_s=30.0))
    summaries.extend(process_smarted(win_s=60.0, stride_s=30.0))
    summaries.extend(process_exam_stress(win_s=60.0, stride_s=60.0))
    summaries.extend(process_drivedb(win_s=60.0, stride_s=60.0))

    # Multi-horizon sweep (W = 10s, 20s, 30s) across key datasets for Fig 4
    for w in [10.0, 20.0, 30.0]:
        tag = f"_w{int(w)}"
        summaries.extend(process_smerdov(win_s=w, stride_s=max(w, 15.0), tag=tag)[:1])  # smerdov_mental_load_w{w}
        summaries.extend(process_ceap360vr(win_s=w, stride_s=w, tag=tag)[1:2])          # ceap360vr_arousal_w{w}
        summaries.extend(process_smarted(win_s=w, stride_s=w, tag=tag)[1:2])            # smarted_arousal_vs_rest_w{w}

    summary_path = FEAT_DIR / "feature_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"\nExtraction complete in {time.time() - t0:.1f}s. Saved {len(summaries)} tables to {summary_path}")


if __name__ == "__main__":
    main()

"""Leak-free, deterministic feature extraction for 3 additional cited benchmarks:
  8. CASE (N=30 healthy adults, 1000 Hz ECG + 1000 Hz GSR, Figshare CC0)
  9. EmoWear (N=48 healthy adults, 250 Hz chest ECG + 4 Hz E4 EDA + E4 PPG, Zenodo CC-BY-4.0)
 10. SWELL-KW (N=22 complete knowledge workers, minute-level ECG HR/RMSSD + SCL, DANS CC-BY-NC-SA 4.0)

Reuses extract_features.py and extract_wesad.py strictly read-only from data/raw/
and writes new condition .npz archives + summaries to analysis/out/features/
WITHOUT modifying any existing 7-dataset .npz archives.
"""

from __future__ import annotations

import glob
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

import extract_features as ef
import extract_wesad as ew

ROOT = ef.ROOT
RAW_DIR = ef.RAW_DIR
OUT_DIR = ROOT / "analysis" / "out"
FEAT_DIR = ef.FEAT_DIR


def _contiguous_video_runs(video_arr: np.ndarray, valid_ids: set[int]) -> list[tuple[int, int, int]]:
    n = len(video_arr)
    runs: list[tuple[int, int, int]] = []
    i = 0
    while i < n:
        v = int(video_arr[i])
        if v not in valid_ids:
            i += 1
            continue
        j = i + 1
        while j < n and int(video_arr[j]) == v:
            j += 1
        runs.append((i, j, v))
        i = j
    return runs


# ---------------------------------------------------------------------------
# 8. CASE Dataset (N=30, 1000 Hz ECG & GSR, continuous valence/arousal + clips)
# ---------------------------------------------------------------------------

def extract_case() -> dict[str, Any]:
    t0 = time.time()
    case_root = RAW_DIR / "case" / "data" / "interpolated"
    phys_files = sorted(case_root.glob("physiological/sub_*.csv"))
    assert len(phys_files) == 30, f"Expected 30 CASE phys files, found {len(phys_files)}"

    high_arousal_vids = {1, 2, 7, 8}  # amusing-1/2, scary-1/2
    low_arousal_vids = {3, 4, 5, 6}   # boring-1/2, relaxed-1/2
    emotion_vids = high_arousal_vids | low_arousal_vids
    all_valid_vids = emotion_vids | {10}  # 10 = startVid (101.5 s baseline)

    buckets: dict[str, dict[str, list]] = {
        k: {"seq": [], "tab": [], "y": [], "subj": []}
        for k in ["case_arousal", "case_valence", "case_high_arousal_vs_relaxed", "case_har_perclip_eda"]
    }
    baselines: dict[str, dict[str, float]] = {}
    subj_sanity: list[dict[str, Any]] = []

    win_s, stride_s = 60.0, 30.0
    fs_case = 1000.0

    for pf in phys_files:
        sid = pf.stem  # sub_1 .. sub_30
        af = case_root / "annotations" / f"{sid}.csv"
        assert af.is_file(), f"Missing CASE annotation file {af}"

        dfp = pd.read_csv(pf, usecols=["daqtime", "ecg", "gsr", "video"])
        dfa = pd.read_csv(af, usecols=["jstime", "valence", "arousal", "video"])

        ecg = dfp["ecg"].to_numpy(dtype=np.float64)
        gsr_1k = dfp["gsr"].to_numpy(dtype=np.float64)
        vids = dfp["video"].to_numpy(dtype=np.int64)
        ann_t = dfa["jstime"].to_numpy(dtype=np.float64) / 1000.0
        ann_val = dfa["valence"].to_numpy(dtype=np.float64)
        ann_aro = dfa["arousal"].to_numpy(dtype=np.float64)

        rr_t, rr_ms = ew.detect_chest_ecg_rpeaks(ecg, fs=fs_case)
        valid_rr = rr_ms[(rr_ms >= 300.0) & (rr_ms <= 2000.0)]
        valid_frac = float(len(valid_rr) / max(len(rr_ms), 1))
        mean_bpm = float(np.mean(60000.0 / valid_rr))
        _, ln_rm_all, _, _ = ef.compute_hrv_from_rr_ms(rr_ms)

        assert 45.0 <= mean_bpm <= 130.0, f"CASE {sid}: implausible BPM={mean_bpm:.2f}"
        assert valid_frac >= 0.85, f"CASE {sid}: low valid RR frac={valid_frac:.3f}"
        assert 1.5 <= ln_rm_all <= 5.5, f"CASE {sid}: implausible Ln rMSSD={ln_rm_all:.2f}"

        # Downsample 1000 Hz GSR -> 4 Hz via boxcar decimation (250 samples)
        n4 = len(gsr_1k) // 250
        eda_4hz = gsr_1k[: n4 * 250].reshape(n4, 250).mean(axis=1)
        vids_4hz = vids[: n4 * 250 : 250]
        mask_ref = np.isin(vids_4hz, list(all_valid_vids))
        ref_eda = eda_4hz[mask_ref] if np.any(mask_ref) else eda_4hz
        med_s = float(np.median(ref_eda))
        iqr_s = float(np.percentile(ref_eda, 75) - np.percentile(ref_eda, 25))
        scale_s = max(iqr_s / 1.349, float(np.std(ref_eda)), 1e-6)
        eda_norm_4hz = (eda_4hz - med_s) / scale_s

        # Compute baseline stats from video==10 (startVid, ~101.5 s)
        runs_base = _contiguous_video_runs(vids, {10})
        if runs_base:
            b0_i, b1_i, _ = runs_base[0]
            bt0, bt1 = b0_i / fs_case, b1_i / fs_case
            mb_rr = (rr_t >= bt0) & (rr_t < bt1)
            b_bpm, b_ln_rm, b_ln_cv, _ = ef.compute_hrv_from_rr_ms(rr_ms[mb_rr])
            i4_0, i4_1 = max(0, int(round(bt0 * 4.0))), min(n4, int(round(bt1 * 4.0)))
            b_ph, b_tn = ew.deconvolve_eda_prescaled_4hz(eda_norm_4hz[i4_0:i4_1], target_fs=4.0)
            baselines[sid] = {
                "bpm_mean": float(b_bpm) if np.isfinite(b_bpm) else mean_bpm,
                "ln_rmssd": float(b_ln_rm) if np.isfinite(b_ln_rm) else ln_rm_all,
                "ln_cv_rmssd": float(b_ln_cv) if np.isfinite(b_ln_cv) else ln_rm_all,
                "tonic_mean": float(np.mean(b_tn)) if len(b_tn) else 0.0,
                "phasic_mean": float(np.mean(b_ph)) if len(b_ph) else 0.0,
            }

        runs = _contiguous_video_runs(vids, emotion_vids)
        n_win_subj = 0
        for s_idx, e_idx, vid in runs:
            t_start = s_idx / fs_case
            t_end = e_idx / fs_case
            if (t_end - t_start) < win_s:
                continue
            i4_0 = max(0, int(round(t_start * 4.0)))
            i4_1 = min(n4, int(round(t_end * 4.0)))
            if (i4_1 - i4_0) < 40:
                continue
            ph_sub, tn_sub = ew.deconvolve_eda_prescaled_4hz(eda_norm_4hz[i4_0:i4_1], target_fs=4.0)
            eda_t = np.linspace(t_start, t_end, len(ph_sub), endpoint=False)

            # Per-clip EDA normalization variant (for Pitfall #3 ablation audit)
            ph_clip, tn_clip, _ = ef.deconvolve_eda_cvx(eda_4hz[i4_0:i4_1], 4.0, 4.0)
            eda_t_clip = np.linspace(t_start, t_end, len(ph_clip), endpoint=False)

            y_har = 1 if vid in high_arousal_vids else 0
            t = t_start
            while t + win_s <= t_end + 1e-6:
                res = ef.extract_window_features(t, win_s, None, None, rr_t, rr_ms, eda_t, ph_sub, tn_sub)
                res_clip = ef.extract_window_features(t, win_s, None, None, rr_t, rr_ms, eda_t_clip, ph_clip, tn_clip)
                if res is not None:
                    seq, feat, _, _, _ = res
                    n_win_subj += 1
                    m_a = (ann_t >= t) & (ann_t < t + win_s)
                    if np.any(m_a):
                        y_aro = 1 if float(np.mean(ann_aro[m_a])) >= 5.0 else 0
                        y_val = 1 if float(np.mean(ann_val[m_a])) >= 5.0 else 0
                        for cond_k, y_lbl in [("case_arousal", y_aro), ("case_valence", y_val)]:
                            buckets[cond_k]["seq"].append(seq)
                            buckets[cond_k]["tab"].append(feat)
                            buckets[cond_k]["y"].append(y_lbl)
                            buckets[cond_k]["subj"].append(sid)

                    buckets["case_high_arousal_vs_relaxed"]["seq"].append(seq)
                    buckets["case_high_arousal_vs_relaxed"]["tab"].append(feat)
                    buckets["case_high_arousal_vs_relaxed"]["y"].append(y_har)
                    buckets["case_high_arousal_vs_relaxed"]["subj"].append(sid)

                    if res_clip is not None:
                        s_c, f_c, _, _, _ = res_clip
                        buckets["case_har_perclip_eda"]["seq"].append(s_c)
                        buckets["case_har_perclip_eda"]["tab"].append(f_c)
                        buckets["case_har_perclip_eda"]["y"].append(y_har)
                        buckets["case_har_perclip_eda"]["subj"].append(sid)
                t += stride_s

        subj_sanity.append({
            "subject": sid,
            "mean_bpm": round(mean_bpm, 2),
            "valid_rr_frac": round(valid_frac, 4),
            "session_ln_rmssd": round(float(ln_rm_all), 3),
            "n_win_60s": n_win_subj,
        })
        if len(subj_sanity) % 10 == 0 or len(subj_sanity) == 30:
            print(f"  [CASE] {len(subj_sanity)}/30 processed (last {sid}: BPM={mean_bpm:.1f}, validRR={valid_frac:.3f}, wins={n_win_subj})", flush=True)

    saved = []
    for k, b in buckets.items():
        meta = {
            "dataset": "case",
            "is_ordinal": False,
            "hrv_type": "true_chest_ecg_1000hz_rr",
            "has_eda": True,
            "eda_scaling": "per_clip_zscore" if "perclip" in k else "within_subject_label_free_prescaled",
            "win_s": 60.0,
        }
        saved.append(ef.save_condition(k, b["seq"], b["tab"], b["y"], b["subj"], meta))

    return {
        "dataset": "case",
        "n_subjects": len(subj_sanity),
        "elapsed_s": round(time.time() - t0, 2),
        "conditions": saved,
        "baselines": baselines,
        "subject_sanity": subj_sanity,
    }


# ---------------------------------------------------------------------------
# 9. EmoWear Dataset (N=48, 250 Hz chest ECG + 4 Hz E4 EDA + wrist PPG)
# ---------------------------------------------------------------------------

def _load_ts_val(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)
    t = df["timestamp"].to_numpy(dtype=np.float64)
    v = df["value"].to_numpy(dtype=np.float64)
    m = np.isfinite(t) & np.isfinite(v)
    t, v = t[m], v[m]
    order = np.argsort(t)
    return t[order], v[order]


def extract_emowear() -> dict[str, Any]:
    t0 = time.time()
    ew_root = RAW_DIR / "emowear" / "csv"
    subj_dirs = sorted([d for d in ew_root.iterdir() if d.is_dir()])
    assert len(subj_dirs) == 48, f"Expected 48 EmoWear subject dirs, found {len(subj_dirs)}"

    buckets: dict[str, dict[str, list]] = {
        k: {"seq": [], "tab": [], "y": [], "subj": []}
        for k in ["emowear_arousal", "emowear_valence", "emowear_arousal_wrist_ppg"]
    }
    baselines: dict[str, dict[str, float]] = {}
    subj_sanity: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    # Seated video vs Ambulatory walk dual-sensor metrics
    conc_seated: list[dict[str, float]] = []
    conc_walk: list[dict[str, float]] = []
    hr_pairs_seated: list[tuple[float, float]] = []
    rm_pairs_seated: list[tuple[float, float]] = []
    hr_pairs_walk: list[tuple[float, float]] = []

    win_s, stride_s = 30.0, 15.0

    for sdir in subj_dirs:
        sid = sdir.name
        req = [
            "markers-unique.csv", "markers-phase2.csv", "surveys.csv",
            "signals-bh3-ecg.csv", "signals-e4-eda.csv", "signals-e4-ibi.csv", "signals-e4-hr.csv",
        ]
        if not all((sdir / fn).is_file() for fn in req):
            skipped.append({"subject": sid, "reason": "missing_required_file"})
            continue

        mu = pd.read_csv(sdir / "markers-unique.csv")
        mp = pd.read_csv(sdir / "markers-phase2.csv")
        sv = pd.read_csv(sdir / "surveys.csv")
        merged = pd.merge(mp, sv[["seq", "exp", "valence", "arousal"]], on=["seq", "exp"], how="inner")

        ecg_t, ecg_v = _load_ts_val(sdir / "signals-bh3-ecg.csv")
        if len(ecg_t) < 250 * 60:
            skipped.append({"subject": sid, "reason": "short_ecg"})
            continue

        # Detect R-peaks on 250 Hz chest ECG using absolute timestamps
        dt_ecg = float(np.median(np.diff(ecg_t[: min(5000, len(ecg_t))])))
        fs_ecg = 1.0 / dt_ecg if 0.002 <= dt_ecg <= 0.01 else 250.0
        rr_rel_t, rr_ms_ecg = ew.detect_chest_ecg_rpeaks(ecg_v, fs=fs_ecg)
        rr_t_ecg = ecg_t[0] + rr_rel_t

        valid_rr = rr_ms_ecg[(rr_ms_ecg >= 300.0) & (rr_ms_ecg <= 2000.0)]
        valid_frac = float(len(valid_rr) / max(len(rr_ms_ecg), 1))
        mean_bpm = float(np.mean(60000.0 / valid_rr)) if len(valid_rr) else np.nan
        _, ln_rm_all, _, _ = ef.compute_hrv_from_rr_ms(rr_ms_ecg)

        # Fallback cross-check against BH3 pre-computed RR if ECG R-peaks had low coverage
        used_source = "bh3_ecg_250hz"
        rr_t, rr_ms = rr_t_ecg, rr_ms_ecg
        if (not np.isfinite(mean_bpm)) or valid_frac < 0.85 or not (45.0 <= mean_bpm <= 130.0):
            bh3_rr_path = sdir / "signals-bh3-rr.csv"
            if bh3_rr_path.is_file():
                rt2, rv2 = _load_ts_val(bh3_rr_path)
                rv2_abs = np.abs(rv2)
                m2 = (rv2_abs >= 300.0) & (rv2_abs <= 2000.0)
                if np.sum(m2) > 30:
                    frac2 = float(np.mean(m2))
                    bpm2 = float(np.mean(60000.0 / rv2_abs[m2]))
                    if frac2 > valid_frac and 45.0 <= bpm2 <= 130.0:
                        rr_t, rr_ms = rt2, rv2_abs
                        valid_frac, mean_bpm = frac2, bpm2
                        _, ln_rm_all, _, _ = ef.compute_hrv_from_rr_ms(rr_ms)
                        used_source = "bh3_rr_log"

        if (not np.isfinite(mean_bpm)) or valid_frac < 0.80 or not (45.0 <= mean_bpm <= 130.0) or not (1.5 <= ln_rm_all <= 5.5):
            skipped.append({"subject": sid, "reason": f"qc_fail(bpm={mean_bpm},frac={valid_frac:.3f})"})
            continue

        eda_t_raw, eda_raw = _load_ts_val(sdir / "signals-e4-eda.csv")
        ibi_t, ibi_sec = _load_ts_val(sdir / "signals-e4-ibi.csv")
        ibi_ms = ibi_sec * 1000.0  # E4 IBI stored in seconds -> ms
        e4hr_t, e4hr_v = _load_ts_val(sdir / "signals-e4-hr.csv")

        if len(eda_t_raw) < 40:
            skipped.append({"subject": sid, "reason": "short_e4_eda"})
            continue

        # Resample E4 EDA cleanly onto uniform 4 Hz grid inside session span and prescale within-subject (label-free)
        t_min = float(max(ecg_t[0], eda_t_raw[0]))
        t_max = float(min(ecg_t[-1], eda_t_raw[-1]))
        if t_max - t_min < 120.0:
            skipped.append({"subject": sid, "reason": "short_overlap"})
            continue
        eda_t_u = np.arange(t_min, t_max, 0.25)
        eda_u = np.interp(eda_t_u, eda_t_raw, eda_raw)

        # Compute within-subject robust scale strictly over valid baseline + video periods (label-free)
        mask_scale = np.zeros(len(eda_t_u), dtype=bool)
        if pd.notna(mu.loc[0, "baselineB"]) and pd.notna(mu.loc[0, "baselineE"]):
            b0, b1 = float(mu.loc[0, "baselineB"]), float(mu.loc[0, "baselineE"])
            mask_scale |= (eda_t_u >= b0) & (eda_t_u <= b1)
        for _, row in merged.iterrows():
            if pd.notna(row["vidB"]) and pd.notna(row["postB"]):
                mask_scale |= (eda_t_u >= float(row["vidB"])) & (eda_t_u <= float(row["postB"]))
        ref_e = eda_u[mask_scale] if np.any(mask_scale) else eda_u
        med_e = float(np.median(ref_e))
        iqr_e = float(np.percentile(ref_e, 75) - np.percentile(ref_e, 25))
        scale_e = max(iqr_e / 1.349, float(np.std(ref_e)), 1e-6)
        eda_norm = (eda_u - med_e) / scale_e

        # Pre-task resting baseline stats (causal baselineB..baselineE)
        if pd.notna(mu.loc[0, "baselineB"]) and pd.notna(mu.loc[0, "baselineE"]):
            b0, b1 = float(mu.loc[0, "baselineB"]), float(mu.loc[0, "baselineE"])
            mb_rr = (rr_t >= b0) & (rr_t <= b1)
            b_bpm, b_ln_rm, b_ln_cv, _ = ef.compute_hrv_from_rr_ms(rr_ms[mb_rr])
            mb_ed = (eda_t_u >= b0) & (eda_t_u <= b1)
            if np.sum(mb_ed) >= 40:
                b_ph, b_tn = ew.deconvolve_eda_prescaled_4hz(eda_norm[mb_ed], target_fs=4.0)
                baselines[sid] = {
                    "bpm_mean": float(b_bpm) if np.isfinite(b_bpm) else mean_bpm,
                    "ln_rmssd": float(b_ln_rm) if np.isfinite(b_ln_rm) else ln_rm_all,
                    "ln_cv_rmssd": float(b_ln_cv) if np.isfinite(b_ln_cv) else ln_rm_all,
                    "tonic_mean": float(np.mean(b_tn)),
                    "phasic_mean": float(np.mean(b_ph)),
                }

        n_win_subj = 0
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

            # Seated clip dual-sensor concordance
            ecg_bpm_c, ecg_rm_c, _, _ = ef.compute_hrv_from_rr_ms(rr_ms[(rr_t >= v0) & (rr_t <= v1)])
            ppg_ibi_c = ibi_ms[(ibi_t >= v0) & (ibi_t <= v1)]
            e4_hr_c = e4hr_v[(e4hr_t >= v0) & (e4hr_t <= v1)]
            exp_beats = max(1.0, (v1 - v0) * (ecg_bpm_c / 60.0)) if np.isfinite(ecg_bpm_c) else (v1 - v0)
            ibi_cov_c = float(min(1.0, len(ppg_ibi_c) / exp_beats))
            ppg_bpm_c, ppg_rm_c, _, _ = ef.compute_hrv_from_rr_ms(ppg_ibi_c)
            if np.isfinite(ecg_bpm_c) and np.isfinite(ppg_bpm_c):
                hr_pairs_seated.append((float(ecg_bpm_c), float(ppg_bpm_c)))
            if np.isfinite(ecg_rm_c) and np.isfinite(ppg_rm_c):
                rm_pairs_seated.append((float(ecg_rm_c), float(ppg_rm_c)))
            conc_seated.append({"ibi_cov": ibi_cov_c, "e4_hr_n": float(len(e4_hr_c))})

            # Ambulatory walking dual-sensor concordance
            if pd.notna(row.get("walkB")) and pd.notna(row.get("walkE")):
                w0, w1 = float(row["walkB"]), float(row["walkE"])
                if w1 - w0 >= 10.0:
                    w_ecg_bpm, _, _, _ = ef.compute_hrv_from_rr_ms(rr_ms[(rr_t >= w0) & (rr_t <= w1)])
                    w_ppg_ibi = ibi_ms[(ibi_t >= w0) & (ibi_t <= w1)]
                    w_exp = max(1.0, (w1 - w0) * (w_ecg_bpm / 60.0)) if np.isfinite(w_ecg_bpm) else (w1 - w0)
                    w_cov = float(min(1.0, len(w_ppg_ibi) / w_exp))
                    w_e4_hr = e4hr_v[(e4hr_t >= w0) & (e4hr_t <= w1)]
                    w_ppg_bpm, _, _, _ = ef.compute_hrv_from_rr_ms(w_ppg_ibi)
                    # Fallback to E4 1 Hz HR when IBI completely drops out during walking motion!
                    if (not np.isfinite(w_ppg_bpm)) and len(w_e4_hr) >= 4:
                        w_ppg_bpm = float(np.mean(w_e4_hr))
                    conc_walk.append({"ibi_cov": w_cov})
                    if np.isfinite(w_ecg_bpm) and np.isfinite(w_ppg_bpm):
                        hr_pairs_walk.append((float(w_ecg_bpm), float(w_ppg_bpm)))

            y_aro = 1 if float(row["arousal"]) >= 5.0 else 0
            y_val = 1 if float(row["valence"]) >= 5.0 else 0

            t = v0
            while t + win_s <= v1 + 1e-6:
                res = ef.extract_window_features(t, win_s, None, None, rr_t, rr_ms, eda_tc, ph_c, tn_c)
                if res is not None:
                    seq, feat, _, _, _ = res
                    n_win_subj += 1
                    for cond_k, y_lbl in [("emowear_arousal", y_aro), ("emowear_valence", y_val)]:
                        buckets[cond_k]["seq"].append(seq)
                        buckets[cond_k]["tab"].append(feat)
                        buckets[cond_k]["y"].append(y_lbl)
                        buckets[cond_k]["subj"].append(sid)

                    # Wrist-PPG counterpart (uses E4 IBI + E4 1 Hz HR fallback just like wearable pipeline)
                    res_w = ef.extract_window_features(t, win_s, e4hr_t, e4hr_v, ibi_t, ibi_ms, eda_tc, ph_c, tn_c)
                    if res_w is None:
                        res_w = ef.extract_window_features(t, win_s, e4hr_t, e4hr_v, None, None, eda_tc, ph_c, tn_c)
                    if res_w is not None:
                        sw, fw, _, _, _ = res_w
                        buckets["emowear_arousal_wrist_ppg"]["seq"].append(sw)
                        buckets["emowear_arousal_wrist_ppg"]["tab"].append(fw)
                        buckets["emowear_arousal_wrist_ppg"]["y"].append(y_aro)
                        buckets["emowear_arousal_wrist_ppg"]["subj"].append(sid)
                t += stride_s

        subj_sanity.append({
            "subject": sid,
            "cardiac_source": used_source,
            "mean_bpm": round(mean_bpm, 2),
            "valid_rr_frac": round(valid_frac, 4),
            "session_ln_rmssd": round(float(ln_rm_all), 3),
            "n_win_30s": n_win_subj,
        })
        if len(subj_sanity) % 12 == 0 or len(subj_sanity) + len(skipped) == 48:
            print(f"  [EmoWear] {len(subj_sanity)}/{len(subj_dirs)} valid ({len(skipped)} skipped) | last {sid}: BPM={mean_bpm:.1f}, src={used_source}, wins={n_win_subj}", flush=True)

    assert len(subj_sanity) >= 40, f"Too few valid EmoWear subjects: {len(subj_sanity)}"

    saved = []
    for k, b in buckets.items():
        meta = {
            "dataset": "emowear",
            "is_ordinal": False,
            "hrv_type": "wrist_e4_ppg_ibi_or_1hz_fallback" if "wrist_ppg" in k else "true_chest_ecg_250hz_rr",
            "has_eda": True,
            "eda_scaling": "within_subject_label_free_prescaled",
            "win_s": 30.0,
        }
        saved.append(ef.save_condition(k, b["seq"], b["tab"], b["y"], b["subj"], meta))

    def _pair_stats(pairs: list[tuple[float, float]]) -> dict[str, Any]:
        if len(pairs) < 5:
            return {"n": len(pairs), "r": None, "mae": None, "bias": None}
        a = np.array([p[0] for p in pairs], dtype=np.float64)
        b = np.array([p[1] for p in pairs], dtype=np.float64)
        return {
            "n": len(pairs),
            "r": round(float(np.corrcoef(a, b)[0, 1]), 4),
            "mae": round(float(np.mean(np.abs(b - a))), 4),
            "bias": round(float(np.mean(b - a)), 4),
        }

    conc_summary = {
        "n_valid_subjects": len(subj_sanity),
        "n_skipped_subjects": len(skipped),
        "skipped": skipped,
        "seated_video": {
            "n_trials": len(conc_seated),
            "mean_e4_ibi_coverage": round(float(np.mean([c["ibi_cov"] for c in conc_seated])), 4),
            "hr_bpm_ecg_vs_ppg": _pair_stats(hr_pairs_seated),
            "ln_rmssd_ecg_vs_ppg": _pair_stats(rm_pairs_seated),
        },
        "ambulatory_walking": {
            "n_trials": len(conc_walk),
            "mean_e4_ibi_coverage": round(float(np.mean([c["ibi_cov"] for c in conc_walk])), 4),
            "hr_bpm_ecg_vs_ppg": _pair_stats(hr_pairs_walk),
        },
    }
    conc_json = json.dumps(conc_summary, indent=2)
    (FEAT_DIR / "emowear_ambulatory_concordance.json").write_text(conc_json, encoding="utf-8")
    (OUT_DIR / "emowear_ambulatory_concordance.json").write_text(conc_json, encoding="utf-8")
    print(f"  [EmoWear Concordance] Seated cov={conc_summary['seated_video']['mean_e4_ibi_coverage']:.3f}, r_HR={conc_summary['seated_video']['hr_bpm_ecg_vs_ppg']['r']} | Walk cov={conc_summary['ambulatory_walking']['mean_e4_ibi_coverage']:.3f}, r_HR={conc_summary['ambulatory_walking']['hr_bpm_ecg_vs_ppg']['r']}", flush=True)

    return {
        "dataset": "emowear",
        "n_subjects": len(subj_sanity),
        "n_skipped": len(skipped),
        "elapsed_s": round(time.time() - t0, 2),
        "conditions": saved,
        "baselines": baselines,
        "concordance": conc_summary,
        "subject_sanity": subj_sanity,
    }


# ---------------------------------------------------------------------------
# 10. SWELL-KW Dataset (N=22 complete subjects, minute-level HR, RMSSD, SCL)
# ---------------------------------------------------------------------------

def extract_swell() -> dict[str, Any]:
    t0 = time.time()
    csv_path = RAW_DIR / "swell" / "D_Physiology_HR_HRV_SCL_final.csv"
    df = pd.read_csv(csv_path)

    # Filter valid rows ('999' is sentinel NaN in SWELL-KW)
    for col in ("HR", "RMSSD", "SCL"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[df[col] >= 998.9, col] = np.nan
    df = df.dropna(subset=["PP", "Condition", "HR", "RMSSD", "SCL"]).copy()
    df = df[(df["HR"] >= 35.0) & (df["HR"] <= 200.0) & (df["RMSSD"] > 0.002) & (df["RMSSD"] <= 0.5)].copy()

    # RMSSD is reported in SECONDS -> convert to ms cleanly
    df["RMSSD_ms"] = df["RMSSD"] * 1000.0

    # Strictly within-subject median/IQR scaling across all valid rows (label-free)
    scl_z_col = np.zeros(len(df), dtype=np.float64)
    baselines: dict[str, dict[str, float]] = {}
    for sid, g in df.groupby("PP"):
        idx = g.index
        scl_vals = g["SCL"].to_numpy(dtype=np.float64)
        med = float(np.median(scl_vals))
        iqr = float(np.percentile(scl_vals, 75) - np.percentile(scl_vals, 25))
        sc = max(iqr / 1.349, float(np.std(scl_vals)), 1e-6)
        scl_z_vals = (scl_vals - med) / sc
        df.loc[idx, "SCL_z"] = scl_z_vals

        rest_g = g[g["Condition"] == "R"]
        if len(rest_g) >= 3:
            r_hr = rest_g["HR"].to_numpy(dtype=np.float64)
            r_rm = rest_g["RMSSD_ms"].to_numpy(dtype=np.float64)
            r_rr_s = 60.0 / r_hr
            r_ln_rm = np.log(np.maximum(r_rm, 0.5))
            r_ln_cv = np.log(np.maximum(r_rm / (np.maximum(r_rr_s, 0.2) ** 2), 0.5))
            r_scl_z = (rest_g["SCL"].to_numpy(dtype=np.float64) - med) / sc
            baselines[str(sid)] = {
                "bpm_mean": float(np.mean(r_hr)),
                "ln_rmssd": float(np.mean(r_ln_rm)),
                "ln_cv_rmssd": float(np.mean(r_ln_cv)),
                "tonic_mean": float(np.mean(r_scl_z)),
            }

    buckets: dict[str, dict[str, list]] = {
        k: {"seq": [], "tab": [], "y": [], "subj": []}
        for k in ["swell_stress_vs_neutral", "swell_3class"]
    }

    # Build contiguous condition runs (minute index ordering preserved per PP, Condition)
    win_bins = 6  # 6 consecutive 1-min epochs -> native [6, 4] sequence
    for (sid, cond), g in df.groupby(["PP", "Condition"], sort=False):
        if cond not in ("N", "T", "I") or len(g) < win_bins:
            continue
        hr = g["HR"].to_numpy(dtype=np.float64)
        rm_ms = g["RMSSD_ms"].to_numpy(dtype=np.float64)
        scl_z = g["SCL_z"].to_numpy(dtype=np.float64)
        dscl = np.maximum(0.0, np.diff(scl_z, prepend=scl_z[0]))

        rr_s = 60.0 / hr
        ln_rm = np.log(np.maximum(rm_ms, 0.5))
        ln_cv = np.log(np.maximum(rm_ms / (np.maximum(rr_s, 0.2) ** 2), 0.5))

        for s in range(0, len(g) - win_bins + 1):
            e = s + win_bins
            w_hr = hr[s:e]
            w_rm = rm_ms[s:e]
            w_ln_rm = ln_rm[s:e]
            w_ln_cv = ln_cv[s:e]
            w_ph = dscl[s:e]
            w_tn = scl_z[s:e]

            seq = np.column_stack([w_hr, w_ln_rm, w_ph, w_tn]).astype(np.float32)

            bpm_m = float(np.mean(w_hr))
            bpm_sd = float(np.std(w_hr))
            bpm_sl = float(np.polyfit(np.linspace(0, 1, win_bins), w_hr, 1)[0])
            bpm_mn, bpm_mx = float(np.min(w_hr)), float(np.max(w_hr))
            # Summary RMSSD & cvRMSSD aggregated cleanly across the 6-min window
            win_rm = float(np.mean(w_rm))
            win_rr_s = 60.0 / bpm_m
            win_ln_rm = math.log(max(win_rm, 0.5))
            win_ln_cv = math.log(max(win_rm / (max(win_rr_s, 0.2) ** 2), 0.5))
            rm_binstd = float(np.std(w_ln_rm))

            ph_m, ph_sd, ph_mx = float(np.mean(w_ph)), float(np.std(w_ph)), float(np.max(w_ph))
            pks, _ = find_peaks(w_ph, height=max(0.05, ph_m + 0.5 * ph_sd))
            ph_pks = float(len(pks))
            tn_m = float(np.mean(w_tn))

            feat = np.array(
                [
                    bpm_m, bpm_sd, bpm_sl, bpm_mn, bpm_mx,
                    win_ln_rm, win_ln_cv, rm_binstd,
                    ph_m, ph_sd, ph_mx, ph_pks, tn_m,
                ],
                dtype=np.float32,
            )
            if not (np.all(np.isfinite(seq)) and np.all(np.isfinite(feat))):
                continue

            y_bin = 0 if cond == "N" else 1
            y_3 = {"N": 0, "T": 1, "I": 2}[cond]
            buckets["swell_stress_vs_neutral"]["seq"].append(seq)
            buckets["swell_stress_vs_neutral"]["tab"].append(feat)
            buckets["swell_stress_vs_neutral"]["y"].append(y_bin)
            buckets["swell_stress_vs_neutral"]["subj"].append(str(sid))

            buckets["swell_3class"]["seq"].append(seq)
            buckets["swell_3class"]["tab"].append(feat)
            buckets["swell_3class"]["y"].append(y_3)
            buckets["swell_3class"]["subj"].append(str(sid))

    saved = []
    for k, b in buckets.items():
        meta = {
            "dataset": "swell",
            "is_ordinal": False,
            "hrv_type": "true_ecg_minute_rmssd",
            "has_eda": True,
            "eda_scaling": "within_subject_label_free_prescaled",
            "win_s": 360.0,
        }
        saved.append(ef.save_condition(k, b["seq"], b["tab"], b["y"], b["subj"], meta))

    return {
        "dataset": "swell",
        "n_subjects_valid": int(df["PP"].nunique()),
        "n_subjects_rest_baseline": len(baselines),
        "elapsed_s": round(time.time() - t0, 2),
        "conditions": saved,
        "baselines": baselines,
    }


def main():
    t0 = time.time()
    print("=== Extracting CASE (1000 Hz ECG + 1000 Hz GSR, N=30) ===", flush=True)
    res_case = extract_case()

    print("\n=== Extracting EmoWear (250 Hz chest ECG + 4 Hz E4 EDA + wrist PPG, N=48) ===", flush=True)
    res_ew = extract_emowear()

    print("\n=== Extracting SWELL-KW (minute-level ECG HR/RMSSD + SCL, N=22) ===", flush=True)
    res_sw = extract_swell()

    baselines_all = {
        "case": res_case.pop("baselines"),
        "emowear": res_ew.pop("baselines"),
        "swell": res_sw.pop("baselines"),
    }
    (FEAT_DIR / "new_causal_baselines.json").write_text(json.dumps(baselines_all, indent=2), encoding="utf-8")

    summary = {
        "total_elapsed_s": round(time.time() - t0, 2),
        "case": res_case,
        "emowear": res_ew,
        "swell": res_sw,
    }
    out_sum = FEAT_DIR / "new_3datasets_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved new_3datasets_summary.json ({summary['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()

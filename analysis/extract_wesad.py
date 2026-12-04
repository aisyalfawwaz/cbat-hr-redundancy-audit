"""Leak-free, deterministic feature extraction for WESAD (7th benchmark: N=15 healthy adults).

Reads strictly read-only from data/raw/wesad/ and extracts 700 Hz chest ECG -> R-peaks
(true beat-to-beat RR intervals) and 700 Hz chest EDA -> convex Bateman cvxEDA deconvolution
with within-subject baseline-preserving scaling (strictly label-free).

Writes standardized window-level .npz archives + summary JSON to analysis/out/features/.
Does NOT touch any existing 6-dataset .npz files.
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import nnls
from scipy.signal import butter, filtfilt, find_peaks

import extract_features as ef

ROOT = ef.ROOT
RAW_WESAD = ROOT / "data" / "raw" / "wesad"
FEAT_DIR = ef.FEAT_DIR
FS_CHEST = 700.0
WESAD_SUBJECTS = ["S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11", "S13", "S14", "S15", "S16", "S17"]


def _resolve_wesad_root() -> Path:
    if (RAW_WESAD / "WESAD" / "S2" / "S2.pkl").exists():
        return RAW_WESAD / "WESAD"
    if (RAW_WESAD / "S2" / "S2.pkl").exists():
        return RAW_WESAD
    raise FileNotFoundError(f"Cannot locate extracted WESAD S*.pkl directories under {RAW_WESAD}")


def detect_chest_ecg_rpeaks(ecg: np.ndarray, fs: float = FS_CHEST) -> tuple[np.ndarray, np.ndarray]:
    """Polarity-invariant Pan-Tompkins-style QRS detection on 700 Hz chest ECG.

    Returns (rr_t_mid_s, rr_ms) in recording seconds and milliseconds.
    """
    sig = np.asarray(ecg, dtype=np.float64).squeeze()
    sig = np.nan_to_num(sig, nan=float(np.nanmedian(sig)) if np.isfinite(sig).any() else 0.0)

    nyq = 0.5 * fs
    b, a = butter(4, [5.0 / nyq, 18.0 / nyq], btype="bandpass")
    bp = filtfilt(b, a, sig)

    # Differentiate -> square -> 120 ms moving integration (invariant to lead polarity)
    diff_bp = np.diff(bp, prepend=bp[0])
    sq = diff_bp ** 2
    win_int = max(5, int(round(0.12 * fs)))
    kernel = np.ones(win_int, dtype=np.float64) / float(win_int)
    env = np.convolve(sq, kernel, mode="same")

    # Local adaptive threshold using rolling 15 s percentile/median
    min_dist = int(round(0.32 * fs))  # max ~187 BPM physiological floor
    # Segmentwise normalization over 15 s chunks avoids high-amplitude motion spikes masking clean beats
    blk = int(15 * fs)
    norm_env = np.zeros_like(env)
    for s0 in range(0, len(env), blk):
        s1 = min(len(env), s0 + blk)
        seg = env[s0:s1]
        p95 = float(np.percentile(seg, 95))
        scale = max(p95, float(np.percentile(env, 95)) * 0.25, 1e-9)
        norm_env[s0:s1] = seg / scale

    pks, _ = find_peaks(norm_env, height=0.28, distance=min_dist, prominence=0.15)
    if len(pks) < 10:
        pks, _ = find_peaks(norm_env, height=0.15, distance=min_dist)

    # Refine each peak to maximum |bp| within +/- 60 ms
    rad = int(round(0.06 * fs))
    refined = []
    abs_bp = np.abs(bp)
    for p in pks:
        lo = max(0, p - rad)
        hi = min(len(bp), p + rad + 1)
        refined.append(int(lo + np.argmax(abs_bp[lo:hi])))
    r_idx = np.unique(np.asarray(refined, dtype=np.int64))
    # Enforce minimum distance after refinement
    clean_idx = []
    for idx in r_idx:
        if not clean_idx or (idx - clean_idx[-1]) >= min_dist:
            clean_idx.append(idx)
    r_idx = np.asarray(clean_idx, dtype=np.int64)

    r_times = r_idx.astype(np.float64) / fs
    rr_ms = np.diff(r_times) * 1000.0
    rr_t = r_times[1:]
    return rr_t, rr_ms


def deconvolve_eda_prescaled_4hz(y_norm_4hz: np.ndarray, target_fs: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """Convex Bateman + smooth-tonic NNLS deconvolution preserving cross-condition offsets.

    Expects EDA already scaled strictly within-subject (label-free), so cross-condition
    tonic baseline shifts inside a session are NOT erased per condition block.
    """
    y = np.asarray(y_norm_4hz, dtype=np.float64)
    n = len(y)
    if n < 4:
        z = np.zeros(max(n, 1), dtype=np.float64)
        return z, z.copy()

    block = 720
    if n > block:
        phasic_all = np.zeros(n, dtype=np.float64)
        tonic_all = np.zeros(n, dtype=np.float64)
        for s0 in range(0, n, block):
            s1 = min(n, s0 + block)
            p_b, t_b = deconvolve_eda_prescaled_4hz(y[s0:s1], target_fs=target_fs)
            phasic_all[s0:s1] = p_b
            tonic_all[s0:s1] = t_b
        return phasic_all, tonic_all

    ker = ef._bateman_kernel(target_fs)
    m_len = len(ker)
    grid = np.arange(0, n, 2)
    M = np.zeros((n, len(grid)), dtype=np.float64)
    for j, g in enumerate(grid):
        end = min(n, g + m_len)
        M[g:end, j] = ker[: end - g]

    t_u = np.linspace(0.0, 1.0, n)
    B = np.column_stack([
        np.ones(n),
        t_u - 0.5,
        np.cos(np.pi * t_u),
        np.sin(np.pi * t_u),
        np.cos(2.0 * np.pi * t_u),
    ])
    y_min_shift = float(np.min(y)) - 0.1
    y_shift = y - y_min_shift

    lam_l1 = 0.25
    lam_t = 0.05
    A_top = np.hstack([M, B, -B])
    A_l1 = np.zeros((1, A_top.shape[1]), dtype=np.float64)
    A_l1[0, : len(grid)] = lam_l1
    A_tik = np.zeros((10, A_top.shape[1]), dtype=np.float64)
    A_tik[:, len(grid) :] = lam_t * np.eye(10)

    A_aug = np.vstack([A_top, A_l1, A_tik])
    b_aug = np.concatenate([y_shift, np.zeros(11)])
    coef, _ = nnls(A_aug, b_aug)

    u = coef[: len(grid)]
    t_coef = coef[len(grid) : len(grid) + 5] - coef[len(grid) + 5 :]
    phasic = M @ u
    tonic = B @ t_coef + y_min_shift
    return phasic, tonic


def _contiguous_runs(labels: np.ndarray, allowed: set[int]) -> list[tuple[int, int, int]]:
    """Find maximal contiguous [start, end) segments with identical label in allowed."""
    runs: list[tuple[int, int, int]] = []
    n = len(labels)
    i = 0
    while i < n:
        lbl = int(labels[i])
        if lbl not in allowed:
            i += 1
            continue
        j = i + 1
        while j < n and int(labels[j]) == lbl:
            j += 1
        runs.append((i, j, lbl))
        i = j
    return runs


def extract_wesad_all() -> dict[str, Any]:
    w_root = _resolve_wesad_root()
    t0 = time.time()

    horizons = [(60.0, 30.0, ""), (30.0, 15.0, "_w30"), (20.0, 10.0, "_w20"), (10.0, 5.0, "_w10")]
    buckets: dict[str, dict[str, list]] = {}
    for _, _, tag in horizons:
        for base in ["wesad_stress_vs_baseline", "wesad_amusement_vs_baseline", "wesad_3class"]:
            if tag and base != "wesad_stress_vs_baseline":
                continue
            buckets[f"{base}{tag}"] = {"seq": [], "tab": [], "y": [], "subj": []}

    subj_sanity: list[dict[str, Any]] = []
    for sid in WESAD_SUBJECTS:
        pkl_path = w_root / sid / f"{sid}.pkl"
        with open(pkl_path, "rb") as pf:
            data = pickle.load(pf, encoding="latin1")
        ecg = np.asarray(data["signal"]["chest"]["ECG"], dtype=np.float64).squeeze()
        eda_700 = np.asarray(data["signal"]["chest"]["EDA"], dtype=np.float64).squeeze()
        labels = np.asarray(data["label"], dtype=np.int64).squeeze()

        rr_t, rr_ms = detect_chest_ecg_rpeaks(ecg, fs=FS_CHEST)
        valid_rr = rr_ms[(rr_ms >= 300.0) & (rr_ms <= 2000.0)]
        valid_frac = float(len(valid_rr) / max(len(rr_ms), 1))
        bpm_inst = 60000.0 / valid_rr
        mean_bpm = float(np.mean(bpm_inst))
        _, ln_rm_all, ln_cv_all, _ = ef.compute_hrv_from_rr_ms(rr_ms)

        # Physiological sanity assertions (fail loudly if peak detector misbehaves)
        assert 45.0 <= mean_bpm <= 130.0, f"{sid}: implausible mean BPM={mean_bpm:.2f}"
        assert valid_frac >= 0.85, f"{sid}: low valid RR fraction={valid_frac:.3f}"
        assert 1.5 <= ln_rm_all <= 5.5, f"{sid}: implausible session Ln rMSSD={ln_rm_all:.2f}"

        # Resample 700 Hz chest EDA cleanly to 4 Hz via boxcar decimation (175 samples = 0.25 s)
        n4 = len(eda_700) // 175
        eda_4hz = eda_700[: n4 * 175].reshape(n4, 175).mean(axis=1)
        # Compute strictly within-subject robust median/IQR scale on valid labeled task + baseline periods
        lbl_4hz = labels[: n4 * 175 : 175]
        mask_valid = np.isin(lbl_4hz, [1, 2, 3])
        ref_eda = eda_4hz[mask_valid] if np.any(mask_valid) else eda_4hz
        med_s = float(np.median(ref_eda))
        iqr_s = float(np.percentile(ref_eda, 75) - np.percentile(ref_eda, 25))
        scale_s = max(iqr_s / 1.349, float(np.std(ref_eda)), 1e-6)
        eda_norm_4hz = (eda_4hz - med_s) / scale_s

        # Deconvolve strictly within each contiguous condition run {1: Baseline, 2: Stress, 3: Amusement}
        # while preserving within-subject baseline scale (no per-run re-centering)
        runs = _contiguous_runs(labels, {1, 2, 3})
        s_win_counts = {1: 0, 2: 0, 3: 0}
        for s_idx, e_idx, lbl in runs:
            t_start = s_idx / FS_CHEST
            t_end = e_idx / FS_CHEST
            if t_end - t_start < 15.0:
                continue
            i4_0 = max(0, int(round(t_start * 4.0)))
            i4_1 = min(n4, int(round(t_end * 4.0)))
            if i4_1 - i4_0 < 40:
                continue
            ph_seg, tn_seg = deconvolve_eda_prescaled_4hz(eda_norm_4hz[i4_0:i4_1], target_fs=4.0)
            eda_t_seg = np.linspace(t_start, t_end, len(ph_seg), endpoint=False)

            for win_s, stride_s, tag in horizons:
                if (t_end - t_start) < win_s:
                    continue
                t = t_start
                while t + win_s <= t_end + 1e-6:
                    res = ef.extract_window_features(t, win_s, None, None, rr_t, rr_ms, eda_t_seg, ph_seg, tn_seg)
                    if res is not None:
                        seq, feat, _, _, _ = res
                        if not tag:
                            s_win_counts[lbl] += 1
                        if lbl in (1, 2):
                            y_sb = 1 if lbl == 2 else 0
                            b = buckets[f"wesad_stress_vs_baseline{tag}"]
                            b["seq"].append(seq); b["tab"].append(feat); b["y"].append(y_sb); b["subj"].append(sid)
                        if not tag and lbl in (1, 3):
                            y_ab = 1 if lbl == 3 else 0
                            b = buckets["wesad_amusement_vs_baseline"]
                            b["seq"].append(seq); b["tab"].append(feat); b["y"].append(y_ab); b["subj"].append(sid)
                        if not tag:
                            y_3 = lbl - 1  # 0=Baseline, 1=Stress, 2=Amusement
                            b = buckets["wesad_3class"]
                            b["seq"].append(seq); b["tab"].append(feat); b["y"].append(y_3); b["subj"].append(sid)
                    t += stride_s

        subj_sanity.append({
            "subject": sid,
            "duration_s": round(len(ecg) / FS_CHEST, 1),
            "n_rpeaks": int(len(rr_ms) + 1),
            "valid_rr_frac": round(valid_frac, 4),
            "mean_bpm": round(mean_bpm, 2),
            "session_ln_rmssd": round(float(ln_rm_all), 3),
            "windows_60s": {"baseline": s_win_counts[1], "stress": s_win_counts[2], "amusement": s_win_counts[3]},
        })
        print(
            f"  [WESAD] {sid}: BPM={mean_bpm:.1f}, validRR={valid_frac:.3f}, "
            f"LnRMSSD={ln_rm_all:.2f}, win60={s_win_counts}",
            flush=True,
        )

    saved = []
    for k, b in buckets.items():
        if not b["y"]:
            continue
        meta = {
            "dataset": "wesad",
            "is_ordinal": (k == "wesad_3class"),
            "hrv_type": "true_chest_ecg_700hz_rr",
            "has_eda": True,
            "eda_scaling": "within_subject_label_free_prescaled",
            "win_s": 60.0 if "_w" not in k else float(k.split("_w")[-1]),
        }
        saved.append(ef.save_condition(k, b["seq"], b["tab"], b["y"], b["subj"], meta))

    summary = {
        "dataset": "wesad",
        "n_subjects": len(WESAD_SUBJECTS),
        "elapsed_s": round(time.time() - t0, 2),
        "conditions": saved,
        "subject_sanity": subj_sanity,
    }
    out_sum = FEAT_DIR / "wesad_extraction_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[OK] Saved WESAD summary -> {out_sum} ({summary['elapsed_s']} s)", flush=True)
    return summary


if __name__ == "__main__":
    extract_wesad_all()

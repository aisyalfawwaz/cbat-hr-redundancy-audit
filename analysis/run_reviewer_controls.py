"""Reviewer-2 methodological & confound control suite.

Computes strictly read-only from existing raw/extracted data without mutating any
frozen 6-dataset artifacts:
  Control A: Exam Stress subject-level (cross-session EDA baseline-preserving) normalization
  Control B: SMARTED Healthy vs PwPD baseline HR/HRV audit + within-subject z-scored controls
  Control C: Direct paired interaction contrasts (Delta-Delta_del & Delta-F1_full) for ALON ablations
  Control D: Strictly a-priori Regime classification + SESOI margin sensitivity (+/-0.02, 0.03, 0.05)

Writes verified output JSON to analysis/out/results_reviewer_controls.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import extract_features as ef
import extract_wesad as ew
import ieee_taffc_eval as ev
import run_experiments as re
import run_followup_controls as rfc


# ---------------------------------------------------------------------------
# A-Priori Three-Regime Taxonomy Classifier (Zero Post-Hoc Thresholds)
# ---------------------------------------------------------------------------

def classify_apriori_regime(row: dict[str, Any], q_add_fdr: float | None = None, sesoi: float = 0.03) -> dict[str, Any]:
    """Strictly a-priori, prevalence-invariant Regime assignment (zero post-hoc thresholds).

    Above-chance discriminative criterion (all three pre-specified):
      1. Balanced accuracy exceeds uniform chance 1/K + SESOI: BalAcc_full > (1/K) + 0.03
      2. Minimal non-negligible concordance floor: QWK_full >= 0.05
      3. Macro-F1 gain over majority Zero-R baseline exceeds SESOI: F1_full - F1_ZeroR > 0.03
    """
    m_full = row["metrics"]["full"]
    m_bpm = row["metrics"]["BPM"]
    n_classes = int(row.get("n_classes", 2))
    zr_acc = float(row["zero_r_acc"])
    zr_f1 = float(row["zero_r_macro_f1"])
    inf = row["macro_f1_inference"]

    acc_full = float(m_full["accuracy"])
    bal_acc = float(m_full["balanced_accuracy"])
    qwk_full = float(m_full["qwk"])
    f1_full = float(m_full["macro_f1"])
    f1_bpm = float(m_bpm["macro_f1"])

    chance_floor = 1.0 / float(max(n_classes, 2))
    lift_f1 = f1_full - zr_f1
    discriminative = (bal_acc > chance_floor + sesoi) and (qwk_full >= 0.05) and (lift_f1 > sesoi)

    delta_del = float(inf["delta_del"])
    delta_add = float(inf["delta_add"])
    q_add = float(q_add_fdr if q_add_fdr is not None else inf.get("q_fdr_add", inf["p_perm_add"]))
    ci90_lo, ci90_hi = [float(x) for x in inf["tost_ci90"]]
    tost_at_sesoi = bool((ci90_lo > -sesoi) and (ci90_hi < sesoi) and (float(inf["tost_boot_p"]) < 0.05 if abs(sesoi - 0.03) < 1e-9 else True))

    if not discriminative:
        label = "Regime II-C (Near-Chance / Signal Floor)"
    elif (delta_add > sesoi) and (q_add < 0.05) and tost_at_sesoi:
        label = "Regime III (Bimodal-Sufficient / Scalar-BPM Redundant)"
    elif (f1_bpm - zr_f1 > sesoi) and (abs(delta_add) <= sesoi):
        label = "Regime I (BPM-Dominant / Multimodal Null Gain)"
    elif (delta_del < -sesoi) and (float(inf["p_perm_del"]) < 0.05):
        label = "Regime II-I (BPM-Interference)"
    else:
        label = "Regime II-D (Discriminative Cardiac-Required)"

    return {
        "apriori_discriminative": bool(discriminative),
        "apriori_regime": label,
        "balacc_margin_over_chance": round(bal_acc - chance_floor, 4),
        "acc_margin_over_zeror": round(acc_full - zr_acc, 4),
        "f1_lift_over_zeror": round(lift_f1, 4),
        "qwk_full": round(qwk_full, 4),
        "tost_pass_sesoi": bool(tost_at_sesoi),
    }


# ---------------------------------------------------------------------------
# Control A: Exam Stress Within-Subject Cross-Session EDA Normalization
# ---------------------------------------------------------------------------

def build_exam_stress_subj_eda(win_s: float = 60.0, stride_s: float = 60.0) -> Path:
    """Extract Exam Stress windows using strictly within-subject cross-exam EDA scaling."""
    out_npz = ef.FEAT_DIR / "exam_stress_subj_eda.npz"
    es_root = ef.RAW_DIR / "exam_stress" / "a-wearable-exam-stress-dataset-for-predicting-cognitive-performance-in-real-world-settings-1.0.0" / "Data" / "Data"
    seqs, tabs, ys, subjs = [], [], [], []

    for sub_dir in sorted(es_root.iterdir()):
        if not sub_dir.is_dir():
            continue
        sid = sub_dir.name
        exam_raw = []
        eda_pool = []
        for exam_name, y_lbl in [("Midterm 1", 0), ("Midterm 2", 0), ("Final", 1)]:
            ed = sub_dir / exam_name
            if not ((ed / "IBI.csv").exists() and (ed / "EDA.csv").exists() and (ed / "HR.csv").exists()):
                continue
            rr_t, rr_ms = ef._read_e4_ibi(ed / "IBI.csv")
            hr_t, hr_v = ef._read_e4_series(ed / "HR.csv")
            eda_t, eda_v = ef._read_e4_series(ed / "EDA.csv")
            if len(rr_ms) < 20 or len(eda_v) < 120 or len(hr_v) < 30:
                continue
            # Cap strictly to 90 min parity before pooling unsupervised baseline stats
            t0 = max(hr_t[0], eda_t[0], rr_t[0])
            t1 = min(hr_t[-1], eda_t[-1], rr_t[-1], t0 + 90.0 * 60.0)
            m_ed_cap = (eda_t >= t0) & (eda_t <= t1)
            if np.any(m_ed_cap):
                eda_pool.append(eda_v[m_ed_cap])
            exam_raw.append((exam_name, y_lbl, rr_t, rr_ms, hr_t, hr_v, eda_t, eda_v, t0, t1))

        if not eda_pool:
            continue
        # Strictly within-subject unsupervised median + IQR across all available exams
        pooled = np.concatenate(eda_pool)
        med_s = float(np.median(pooled))
        iqr_s = float(np.percentile(pooled, 75) - np.percentile(pooled, 25))
        scale_s = max(iqr_s / 1.349, float(np.std(pooled)), 1e-6)

        for _en, y_lbl, rr_t, rr_ms, hr_t, hr_v, eda_t, eda_v, t0, t1 in exam_raw:
            eda_scaled = (eda_v - med_s) / scale_s
            phasic, tonic = ew.deconvolve_eda_prescaled_4hz(eda_scaled, target_fs=4.0)
            eda_t4 = np.linspace(eda_t[0], eda_t[-1], len(phasic))
            t = t0
            while t + win_s <= t1:
                res = ef.extract_window_features(t, win_s, hr_t, hr_v, rr_t, rr_ms, eda_t4, phasic, tonic)
                if res is not None:
                    seq, feat, _, _, _ = res
                    seqs.append(seq); tabs.append(feat); ys.append(y_lbl); subjs.append(sid)
                t += stride_s

    X_seq = np.asarray(seqs, dtype=np.float32)
    X_tab = np.asarray(tabs, dtype=np.float32)
    y = np.asarray(ys, dtype=np.int64)
    subjects = np.asarray(subjs)
    np.savez_compressed(out_npz, X_seq=X_seq, X_tab=X_tab, y=y, subjects=subjects)
    print(f"[ExamStress Subj-EDA] saved {out_npz}: N={len(y)}, subj={len(np.unique(subjects))}, pos={int((y==1).sum())}", flush=True)
    return out_npz


def run_control_a_exam_stress() -> dict[str, Any]:
    build_exam_stress_subj_eda()
    d = np.load(ef.FEAT_DIR / "exam_stress_subj_eda.npz", allow_pickle=False)
    X_seq, X_tab, y, subjects = d["X_seq"], d["X_tab"], d["y"], d["subjects"]

    # Check tonic separability difference vs old per-file normalized NPZ
    d_old = np.load(ef.FEAT_DIR / "exam_stress_stakes.npz", allow_pickle=False)
    Xt_old, y_old = d_old["X_tab"], d_old["y"]
    tonic_old_diff = float(np.mean(Xt_old[y_old == 1, 12]) - np.mean(Xt_old[y_old == 0, 12]))
    tonic_new_diff = float(np.mean(X_tab[y == 1, 12]) - np.mean(X_tab[y == 0, 12]))

    models = ["ALON", "RandomForest", "XGBoost"]
    cbat_runs = []
    for mname in models:
        t0 = time.time()
        res = rfc.evaluate_cbat_arrays("exam_stress_subj_eda", X_seq, X_tab, y, subjects, mname, seeds=re.SEEDS)
        res["apriori"] = classify_apriori_regime(res)
        cbat_runs.append(res)
        print(
            f"  [Control A | {mname}] ({time.time()-t0:.1f}s) "
            f"F1={res['metrics']['full']['macro_f1']:.4f}/{res['metrics']['BPM']['macro_f1']:.4f}/{res['metrics']['noBPM']['macro_f1']:.4f} "
            f"d_del={res['macro_f1_inference']['delta_del']:+.4f} CI={res['macro_f1_inference']['delta_del_ci95']}",
            flush=True,
        )

    # Ridge R^2 coupling audit on subject-scaled EDA
    bpm = X_tab[:, 0]
    splits = re.get_splits(X_tab, np.zeros(len(bpm), dtype=int), subjects)
    r2_rows = {}
    for label, cols in [("Ln_rMSSD+EDA", [5, 8, 12]), ("Ln_cvRMSSD+EDA", [6, 8, 12])]:
        preds = np.zeros_like(bpm, dtype=np.float64)
        for tr_i, te_i in splits:
            sc = StandardScaler()
            Xtr = sc.fit_transform(X_tab[tr_i][:, cols])
            Xte = sc.transform(X_tab[te_i][:, cols])
            m = Ridge(alpha=1.0).fit(Xtr, bpm[tr_i])
            preds[te_i] = m.predict(Xte)
        ss_res = float(np.sum((bpm - preds) ** 2))
        ss_tot = float(np.sum((bpm - np.mean(bpm)) ** 2))
        r2_rows[label] = round(1.0 - ss_res / max(ss_tot, 1e-12), 4)

    return {
        "n_samples": int(len(y)),
        "n_subjects": int(len(np.unique(subjects))),
        "class_counts": {"midterm_0": int((y == 0).sum()), "final_1": int((y == 1).sum())},
        "tonic_mean_shift_per_file": round(tonic_old_diff, 4),
        "tonic_mean_shift_subj_eda": round(tonic_new_diff, 4),
        "ridge_r2_bpm": r2_rows,
        "cbat_runs": cbat_runs,
    }


# ---------------------------------------------------------------------------
# Control B: SMARTED Cohort Baseline Audit & Within-Subject Z-Score Controls
# ---------------------------------------------------------------------------

def within_subject_zscore(X_seq: np.ndarray, X_tab: np.ndarray, subjects: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Label-free z-score standardization within each subject to remove baseline HR/EDA offsets."""
    Xs = X_seq.copy().astype(np.float64)
    Xt = X_tab.copy().astype(np.float64)
    for sid in np.unique(subjects):
        m = subjects == sid
        # Sequence [n_s, 6, 4]
        sub_s = Xs[m]
        mu_s = np.mean(sub_s, axis=(0, 1), keepdims=True)
        sd_s = np.maximum(np.std(sub_s, axis=(0, 1), keepdims=True), 1e-6)
        Xs[m] = (sub_s - mu_s) / sd_s
        # Tabular [n_s, 13]
        sub_t = Xt[m]
        mu_t = np.mean(sub_t, axis=0, keepdims=True)
        sd_t = np.maximum(np.std(sub_t, axis=0, keepdims=True), 1e-6)
        Xt[m] = (sub_t - mu_t) / sd_t
    return Xs.astype(np.float32), Xt.astype(np.float32)


def run_control_b_smarted() -> dict[str, Any]:
    d = np.load(ef.FEAT_DIR / "smarted_arousal_vs_rest.npz", allow_pickle=False)
    X_seq, X_tab, y, subjects = d["X_seq"], d["X_tab"], d["y"], d["subjects"]
    is_pwpd = np.array([str(s).startswith("PwPD_") for s in subjects])

    # 1. Subject-level resting vs active baseline HR/HRV/EDA comparison between cohorts
    cohort_stats: dict[str, dict[str, list[float]]] = {
        "healthy": {"rest_bpm": [], "video_bpm": [], "delta_bpm": [], "rest_ln_rmssd": [], "rest_ln_cvrmssd": []},
        "pwpd": {"rest_bpm": [], "video_bpm": [], "delta_bpm": [], "rest_ln_rmssd": [], "rest_ln_cvrmssd": []},
    }
    for sid in sorted(np.unique(subjects).tolist()):
        grp = "pwpd" if sid.startswith("PwPD_") else "healthy"
        ms = subjects == sid
        mr = ms & (y == 0)
        mv = ms & (y == 1)
        rb = float(np.mean(X_tab[mr, 0]))
        vb = float(np.mean(X_tab[mv, 0]))
        cohort_stats[grp]["rest_bpm"].append(rb)
        cohort_stats[grp]["video_bpm"].append(vb)
        cohort_stats[grp]["delta_bpm"].append(vb - rb)
        cohort_stats[grp]["rest_ln_rmssd"].append(float(np.mean(X_tab[mr, 5])))
        cohort_stats[grp]["rest_ln_cvrmssd"].append(float(np.mean(X_tab[mr, 6])))

    baseline_audit = {}
    for metric in ["rest_bpm", "video_bpm", "delta_bpm", "rest_ln_rmssd", "rest_ln_cvrmssd"]:
        h_vals = np.asarray(cohort_stats["healthy"][metric], dtype=np.float64)
        p_vals = np.asarray(cohort_stats["pwpd"][metric], dtype=np.float64)
        u_stat, u_p = stats.mannwhitneyu(h_vals, p_vals, alternative="two-sided")
        t_stat, t_p = stats.ttest_ind(h_vals, p_vals, equal_var=False)
        baseline_audit[metric] = {
            "healthy_mean": round(float(np.mean(h_vals)), 4),
            "healthy_sd": round(float(np.std(h_vals, ddof=1)), 4),
            "pwpd_mean": round(float(np.mean(p_vals)), 4),
            "pwpd_sd": round(float(np.std(p_vals, ddof=1)), 4),
            "mannwhitney_p": round(float(u_p), 4),
            "welch_p": round(float(t_p), 4),
        }

    # 2. Within-subject z-score baseline-HR-removed evaluation (Full, Healthy-only, PwPD-only)
    Xs_z, Xt_z = within_subject_zscore(X_seq, X_tab, subjects)
    z_runs = []
    specs = [
        ("smarted_all_subj_z", np.ones(len(y), dtype=bool)),
        ("smarted_healthy_subj_z", ~is_pwpd),
        ("smarted_pwpd_subj_z", is_pwpd),
    ]
    for cond_name, mask in specs:
        for mname in ["ALON", "RandomForest", "XGBoost"]:
            t0 = time.time()
            res = rfc.evaluate_cbat_arrays(cond_name, Xs_z[mask], Xt_z[mask], y[mask], subjects[mask], mname, seeds=re.SEEDS)
            res["apriori"] = classify_apriori_regime(res)
            z_runs.append(res)
            print(
                f"  [Control B | {cond_name} | {mname}] ({time.time()-t0:.1f}s) "
                f"F1={res['metrics']['full']['macro_f1']:.4f}/{res['metrics']['BPM']['macro_f1']:.4f}/{res['metrics']['noBPM']['macro_f1']:.4f} "
                f"d_del={res['macro_f1_inference']['delta_del']:+.4f} TOST={res['macro_f1_inference']['tost_boot_p']:.4f}",
                flush=True,
            )

    return {
        "cohort_baseline_audit": baseline_audit,
        "within_subject_zscore_runs": z_runs,
    }


# ---------------------------------------------------------------------------
# Control C: Direct Paired Interaction Contrasts (Delta-Delta_del) for ALON
# ---------------------------------------------------------------------------

def _collect_cm_stacks(
    cond_name: str,
    alon_flags: dict[str, bool],
    seeds: list[int],
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Run ALON variant and return (class_values, cm_stacks[mode], summary_row)."""
    d = np.load(ef.FEAT_DIR / f"{cond_name}.npz", allow_pickle=False)
    X_seq, y, subjects = d["X_seq"], d["y"], d["subjects"]
    n_classes = int(len(np.unique(y)))
    is_ordinal = n_classes > 2
    splits = re.get_splits(X_seq, y, subjects)
    uniq_subjects = sorted(np.unique(subjects).tolist())
    classes = np.arange(n_classes, dtype=np.int64)
    class_values = classes.astype(np.float64)

    all_preds: dict[str, list[dict]] = {"full": [], "BPM": [], "noBPM": []}
    for s in seeds:
        for fold_id, (tr_i, te_i) in enumerate(splits):
            ev.assert_subject_disjoint(subjects[tr_i], subjects[te_i], context=f"{cond_name}/abl/fold{fold_id}")
            for mode in ["full", "BPM", "noBPM"]:
                probs, _, _ = re.train_torch_fold(
                    "ALON", X_seq[tr_i], y[tr_i], subjects[tr_i], X_seq[te_i],
                    n_classes=n_classes, seed=s, is_ordinal=is_ordinal,
                    cbat_mode=mode, alon_flags=alon_flags, max_epochs=20, measure_bpm_grad=False,
                )
                y_hat = probs.argmax(axis=1)
                for u_s in np.unique(subjects[te_i]):
                    sm = subjects[te_i] == u_s
                    all_preds[mode].append({"subject": str(u_s), "y_true": y[te_i][sm], "y_pred": y_hat[sm]})

    cm_stacks: dict[str, np.ndarray] = {}
    f1s: dict[str, float] = {}
    for mode in ["full", "BPM", "noBPM"]:
        stack = np.zeros((len(uniq_subjects), n_classes, n_classes), dtype=np.int64)
        for si, u_s in enumerate(uniq_subjects):
            rows = [r for r in all_preds[mode] if r["subject"] == str(u_s)]
            s_yt = np.concatenate([r["y_true"] for r in rows])
            s_yp = np.concatenate([r["y_pred"] for r in rows])
            stack[si] = ev.confusion_matrix_from_indices(s_yt, s_yp, n_classes)
        cm_stacks[mode] = stack
        f1s[mode] = round(float(ev.metrics_from_confusion_matrix(stack.sum(axis=0), class_values)["macro_f1"]), 4)
    return class_values, cm_stacks, f1s


def paired_interaction_contrast(
    cm_full_a: np.ndarray,
    cm_nobpm_a: np.ndarray,
    cm_full_b: np.ndarray,
    cm_nobpm_b: np.ndarray,
    class_values: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired difference-in-differences: DeltaDelta = (F1_full_A - F1_noBPM_A) - (F1_full_B - F1_noBPM_B)."""
    n_subj = cm_full_a.shape[0]
    m = lambda cm: float(ev.metrics_from_confusion_matrix(cm, class_values)["macro_f1"])

    del_a = m(cm_full_a.sum(axis=0)) - m(cm_nobpm_a.sum(axis=0))
    del_b = m(cm_full_b.sum(axis=0)) - m(cm_nobpm_b.sum(axis=0))
    obs_dd = del_a - del_b
    obs_dfull = m(cm_full_a.sum(axis=0)) - m(cm_full_b.sum(axis=0))

    rng = np.random.default_rng(seed)
    boot_dd = np.empty(n_boot, dtype=np.float64)
    boot_dfull = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_subj, size=n_subj)
        fa, na = cm_full_a[idx].sum(axis=0), cm_nobpm_a[idx].sum(axis=0)
        fb, nb = cm_full_b[idx].sum(axis=0), cm_nobpm_b[idx].sum(axis=0)
        boot_dd[b] = (m(fa) - m(na)) - (m(fb) - m(nb))
        boot_dfull[b] = m(fa) - m(fb)

    # Exact or Monte Carlo paired permutation swapping variant labels (A <-> B) per subject
    rng_p = np.random.default_rng(seed + 100)
    ge_dd = 0
    ge_df = 0
    n_perm = 1024 if n_subj <= 10 else 5000
    for p in range(n_perm):
        if n_subj <= 10:
            mask = np.array([(p >> k) & 1 for k in range(n_subj)], dtype=bool)
        else:
            mask = rng_p.integers(0, 2, size=n_subj, dtype=bool)
        fa_p = cm_full_a[~mask].sum(axis=0) + cm_full_b[mask].sum(axis=0)
        na_p = cm_nobpm_a[~mask].sum(axis=0) + cm_nobpm_b[mask].sum(axis=0)
        fb_p = cm_full_b[~mask].sum(axis=0) + cm_full_a[mask].sum(axis=0)
        nb_p = cm_nobpm_b[~mask].sum(axis=0) + cm_nobpm_a[mask].sum(axis=0)
        dd_p = (m(fa_p) - m(na_p)) - (m(fb_p) - m(nb_p))
        df_p = m(fa_p) - m(fb_p)
        if abs(dd_p) >= abs(obs_dd) - 1e-12:
            ge_dd += 1
        if abs(df_p) >= abs(obs_dfull) - 1e-12:
            ge_df += 1
    denom = float(n_perm) if n_subj <= 10 else float(n_perm + 1)
    add_one = 0.0 if n_subj <= 10 else 1.0

    return {
        "delta_del_full": round(del_a, 4),
        "delta_del_var": round(del_b, 4),
        "diff_in_delta_del": round(obs_dd, 4),
        "diff_in_delta_del_ci95": [round(float(np.percentile(boot_dd, 2.5)), 4), round(float(np.percentile(boot_dd, 97.5)), 4)],
        "p_perm_diff_in_delta_del": round(float((ge_dd + add_one) / denom), 4),
        "diff_f1_full": round(obs_dfull, 4),
        "diff_f1_full_ci95": [round(float(np.percentile(boot_dfull, 2.5)), 4), round(float(np.percentile(boot_dfull, 97.5)), 4)],
        "p_perm_diff_f1_full": round(float((ge_df + add_one) / denom), 4),
    }


def run_control_c_ablation_interactions() -> list[dict[str, Any]]:
    variants = [
        ("ALON_Full", {"use_gat": True, "use_hsic": True, "use_adv": True}),
        ("ALON_wo_GATv2", {"use_gat": False, "use_hsic": True, "use_adv": True}),
        ("ALON_wo_HSIC", {"use_gat": True, "use_hsic": False, "use_adv": True}),
        ("ALON_wo_Adv", {"use_gat": True, "use_hsic": True, "use_adv": False}),
    ]
    rows = []
    for cond in ["smerdov_mental_load", "ceap360vr_arousal", "smarted_arousal_vs_rest"]:
        stacks_by_var = {}
        f1s_by_var = {}
        cvals = None
        for vname, flags in variants:
            t0 = time.time()
            cvals, st, f1s = _collect_cm_stacks(cond, flags, re.SEEDS)
            stacks_by_var[vname] = st
            f1s_by_var[vname] = f1s
            print(f"  [Control C | {cond} | {vname}] ({time.time()-t0:.1f}s) F1={f1s}", flush=True)

        full_st = stacks_by_var["ALON_Full"]
        for vname, _ in variants[1:]:
            var_st = stacks_by_var[vname]
            ic = paired_interaction_contrast(
                full_st["full"], full_st["noBPM"],
                var_st["full"], var_st["noBPM"],
                cvals,
            )
            ic["condition"] = cond
            ic["variant"] = vname
            ic["variant_f1"] = f1s_by_var[vname]
            ic["full_f1"] = f1s_by_var["ALON_Full"]
            rows.append(ic)
            print(
                f"    -> {cond} Full vs {vname}: dd_del={ic['diff_in_delta_del']:+.4f} "
                f"CI={ic['diff_in_delta_del_ci95']} (p={ic['p_perm_diff_in_delta_del']:.4f}) | "
                f"dF1_full={ic['diff_f1_full']:+.4f} CI={ic['diff_f1_full_ci95']} (p={ic['p_perm_diff_f1_full']:.4f})",
                flush=True,
            )
    return rows


# ---------------------------------------------------------------------------
# Control D: A-Priori Taxonomy + SESOI Margin Sensitivity on Existing Stage-1
# ---------------------------------------------------------------------------

def run_control_d_apriori_stage1() -> list[dict[str, Any]]:
    st1 = json.loads((re.OUT_DIR / "results_all_conditions.json").read_text(encoding="utf-8"))
    out = []
    for r in st1:
        ci90_lo, ci90_hi = r["macro_f1_inference"]["tost_ci90"]
        ap = classify_apriori_regime(r)
        out.append({
            "condition": r["condition"],
            "apriori_regime": ap["apriori_regime"],
            "apriori_discriminative": ap["apriori_discriminative"],
            "acc_margin_over_zeror": ap["acc_margin_over_zeror"],
            "f1_lift_over_zeror": ap["f1_lift_over_zeror"],
            "qwk_full": ap["qwk_full"],
            "tost_ci90": [ci90_lo, ci90_hi],
            "tost_pass_002": bool((ci90_lo > -0.02) and (ci90_hi < 0.02)),
            "tost_pass_003": bool(r["macro_f1_inference"]["tost_equivalent"]),
            "tost_pass_005": bool((ci90_lo > -0.05) and (ci90_hi < 0.05)),
        })
    return out


def main() -> None:
    t0 = time.time()
    print(f"Running Reviewer-2 Control Suite on DEVICE={re.DEVICE}", flush=True)
    ctrl_d = run_control_d_apriori_stage1()
    ctrl_a = run_control_a_exam_stress()
    ctrl_b = run_control_b_smarted()
    ctrl_c = run_control_c_ablation_interactions()

    out = {
        "elapsed_s": round(time.time() - t0, 2),
        "apriori_stage1_12cond": ctrl_d,
        "exam_stress_subj_eda_control": ctrl_a,
        "smarted_parkinson_and_baseline_controls": ctrl_b,
        "alon_paired_interaction_contrasts": ctrl_c,
    }
    out_path = re.OUT_DIR / "results_reviewer_controls.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Reviewer controls saved -> {out_path} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

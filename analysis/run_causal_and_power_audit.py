"""Audit v2: 6-Regime reclassification, Stage-1 power/MDE, Stage-2 35-test BH-FDR,
SMARTED baseline Welch TOST, SVM-RBF subj-z parity, and WESAD strictly causal
5-min resting-baseline calibration (Control E1 centering & Control E2 causal z-score).

Reads strictly read-only from data/raw/ and frozen analysis/out/*.json.
Writes verified results to analysis/out/results_audit_v2.json.
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))

import extract_features as ef  # noqa: E402
import extract_wesad as ew  # noqa: E402
import ieee_taffc_eval as ev  # noqa: E402
import run_experiments as re  # noqa: E402
import run_followup_controls as rfc  # noqa: E402
import run_reviewer_controls as rrc  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Six-Regime A-Priori Classifier (Separates II-R Required vs. II-U Inconclusive)
# ---------------------------------------------------------------------------

def classify_apriori_regime_v2(
    row: dict[str, Any],
    q_add_fdr: float | None = None,
    tost_p_adj: float | None = None,
    sesoi: float = 0.03,
) -> dict[str, Any]:
    """Strictly a-priori 6-regime classifier separating Regime II-R from Regime II-U.

    Gate (prevalence-invariant):
      1. BalAcc_full > (1 / K) + 0.03
      2. QWK_full >= 0.05
      3. F1_full - F1_ZeroR > 0.03

    Conditional on passing the gate (at SESOI delta = 0.03):
      - Regime III  : delta_add > +0.03 AND q_add < 0.05 AND TOST pass (q_tost < 0.05, 90% CI inside [-delta, +delta])
      - Regime I    : F1_BPM - F1_ZeroR > 0.03 AND |delta_add| <= 0.03
      - Regime II-R : delta_del > +0.03 AND p_perm_del < 0.05 (verified cardiac-required)
      - Regime II-I : delta_del < -0.03 AND p_perm_del < 0.05 (BPM-interference)
      - Regime II-U : discriminative, equivalence inconclusive (CI spans +/-0.03 without significant loss/gain)
    """
    m_full = row["metrics"]["full"]
    m_bpm = row["metrics"]["BPM"]
    n_classes = int(row.get("n_classes", 2))
    zr_f1 = float(row["zero_r_macro_f1"])
    inf = row["macro_f1_inference"]

    bal_acc = float(m_full["balanced_accuracy"])
    qwk_full = float(m_full["qwk"])
    f1_full = float(m_full["macro_f1"])
    f1_bpm = float(m_bpm["macro_f1"])

    chance_floor = 1.0 / float(max(n_classes, 2))
    lift_f1 = f1_full - zr_f1
    discriminative = (bal_acc > chance_floor + sesoi) and (qwk_full >= 0.05) and (lift_f1 > sesoi)

    delta_del = float(inf["delta_del"])
    delta_add = float(inf["delta_add"])
    p_del = float(inf["p_perm_del"])
    q_add = float(q_add_fdr if q_add_fdr is not None else inf.get("q_fdr_add", inf["p_perm_add"]))
    ci90_lo, ci90_hi = [float(x) for x in inf["tost_ci90"]]
    p_tost_use = float(tost_p_adj if tost_p_adj is not None else inf["tost_boot_p"])
    tost_at_sesoi = bool((ci90_lo > -sesoi) and (ci90_hi < sesoi) and (p_tost_use < 0.05 if abs(sesoi - 0.03) < 1e-9 else True))

    if not discriminative:
        label = "Regime II-C (Near-Chance / Signal Floor)"
    elif (delta_add > sesoi) and (q_add < 0.05) and tost_at_sesoi:
        label = "Regime III (Bimodal-Sufficient / Scalar-BPM Redundant)"
    elif (f1_bpm - zr_f1 > sesoi) and (abs(delta_add) <= sesoi):
        label = "Regime I (BPM-Dominant / Multimodal Null Gain)"
    elif (delta_del > sesoi) and (p_del < 0.05):
        label = "Regime II-R (Discriminative Cardiac-Required)"
    elif (delta_del < -sesoi) and (p_del < 0.05):
        label = "Regime II-I (BPM-Interference)"
    else:
        label = "Regime II-U (Discriminative, Equivalence Inconclusive)"

    return {
        "apriori_discriminative": bool(discriminative),
        "apriori_regime": label,
        "balacc_margin_over_chance": round(bal_acc - chance_floor, 4),
        "f1_lift_over_zeror": round(lift_f1, 4),
        "qwk_full": round(qwk_full, 4),
        "tost_pass_sesoi": bool(tost_at_sesoi),
    }


def classify_apriori_regime_v3(
    row: dict[str, Any],
    q_add_fdr: float | None = None,
    tost_p_adj: float | None = None,
    sesoi: float = 0.03,
) -> dict[str, Any]:
    """Symmetric BPM-only gated 6-regime classifier separating Regime III-R vs. III-N.

    Symmetric Discriminative Gate Disc(m) for m in {full, BPM}:
      BalAcc_m > (1 / K) + 0.03  AND  QWK_m >= 0.05  AND  (F1_m - F1_ZeroR) > 0.03

    Ordered cascade (Version 5):
      1. not Disc(full)                                  -> Regime II-C (Near-Chance / Signal Floor)
      2. delta_add > +0.03 AND q_add < 0.05 AND TOST pass:
           Disc(BPM) == True                             -> Regime III-R (True Scalar-BPM Redundancy)
           Disc(BPM) == False                            -> Regime III-N (BPM Non-Contributory / Bimodal-Only)
      3. Disc(BPM) AND |delta_add| <= 0.03               -> Regime I (BPM-Dominant / Multimodal Null Gain)
      4. delta_del > +0.03 AND p_perm_del < 0.05         -> Regime II-R (Discriminative Cardiac-Required)
      5. Else                                            -> Regime II-U (Discriminative, Equivalence Inconclusive)
         (records bpm_interference_flag = delta_del < -0.03 and p_del < 0.05 cleanly)
    """
    m_full = row["metrics"]["full"]
    m_bpm = row["metrics"]["BPM"]
    n_classes = int(row.get("n_classes", 2))
    zr_f1 = float(row["zero_r_macro_f1"])
    inf = row["macro_f1_inference"]

    chance_floor = 1.0 / float(max(n_classes, 2))

    bal_full = float(m_full["balanced_accuracy"])
    qwk_full = float(m_full["qwk"])
    f1_full = float(m_full["macro_f1"])
    lift_full = f1_full - zr_f1
    disc_full = (bal_full > chance_floor + sesoi) and (qwk_full >= 0.05) and (lift_full > sesoi)

    bal_bpm = float(m_bpm["balanced_accuracy"])
    qwk_bpm = float(m_bpm["qwk"])
    f1_bpm = float(m_bpm["macro_f1"])
    lift_bpm = f1_bpm - zr_f1
    disc_bpm = (bal_bpm > chance_floor + sesoi) and (qwk_bpm >= 0.05) and (lift_bpm > sesoi)

    delta_del = float(inf["delta_del"])
    delta_add = float(inf["delta_add"])
    p_del = float(inf["p_perm_del"])
    q_add = float(q_add_fdr if q_add_fdr is not None else inf.get("q_fdr_add", inf["p_perm_add"]))
    ci90_lo, ci90_hi = [float(x) for x in inf["tost_ci90"]]
    p_tost_use = float(tost_p_adj if tost_p_adj is not None else inf["tost_boot_p"])
    tost_at_sesoi = bool((ci90_lo > -sesoi) and (ci90_hi < sesoi) and (p_tost_use < 0.05 if abs(sesoi - 0.03) < 1e-9 else True))
    bpm_interference = bool(disc_full and (delta_del < -sesoi) and (p_del < 0.05))

    if not disc_full:
        label = "Regime II-C (Near-Chance / Signal Floor)"
    elif (delta_add > sesoi) and (q_add < 0.05) and tost_at_sesoi:
        if disc_bpm:
            label = "Regime III-R (True Scalar-BPM Redundancy)"
        else:
            label = "Regime III-N (BPM Non-Contributory / Bimodal-Only)"
    elif disc_bpm and (abs(delta_add) <= sesoi):
        label = "Regime I (BPM-Dominant / Multimodal Null Gain)"
    elif (delta_del > sesoi) and (p_del < 0.05):
        label = "Regime II-R (Discriminative Cardiac-Required)"
    else:
        label = "Regime II-U (Discriminative, Equivalence Inconclusive)"

    return {
        "apriori_discriminative": bool(disc_full),
        "bpm_discriminative": bool(disc_bpm),
        "balacc_full": round(bal_full, 4),
        "balacc_bpm": round(bal_bpm, 4),
        "balacc_nobpm": round(float(row["metrics"]["noBPM"]["balanced_accuracy"]), 4),
        "qwk_bpm": round(qwk_bpm, 4),
        "f1_lift_bpm": round(lift_bpm, 4),
        "apriori_regime_v3": label,
        "bpm_interference_flag": bpm_interference,
        "tost_pass_sesoi": bool(tost_at_sesoi),
    }


def compute_stage1_power_and_reclass() -> tuple[list[dict[str, Any]], dict[str, int]]:
    st1_12 = json.loads((re.OUT_DIR / "results_all_conditions.json").read_text(encoding="utf-8"))
    rw = json.loads((re.OUT_DIR / "results_wesad.json").read_text(encoding="utf-8"))
    all15 = [dict(r) for r in st1_12] + [dict(r) for r in rw["stage1_wesad"]]

    p_adds = [float(r["macro_f1_inference"]["p_perm_add"]) for r in all15]
    q_adds = ev.benjamini_hochberg(p_adds)

    rows = []
    counts: dict[str, int] = {}
    for r, q_val in zip(all15, q_adds):
        inf = r["macro_f1_inference"]
        lo, hi = [float(x) for x in inf["tost_ci90"]]
        n_subj = int(r["n_subjects"])
        dmin = max(abs(lo), abs(hi))
        se_boot = (hi - lo) / (2.0 * float(stats.norm.ppf(0.95)))
        tcrit = float(stats.t.ppf(0.95, df=n_subj - 1))
        pwr_03 = max(0.0, 2.0 * float(stats.norm.cdf(0.03 / max(se_boot, 1e-9) - tcrit)) - 1.0)
        pwr_05 = max(0.0, 2.0 * float(stats.norm.cdf(0.05 / max(se_boot, 1e-9) - tcrit)) - 1.0)
        mde_80 = (tcrit + float(stats.norm.ppf(0.90))) * se_boot

        ap = classify_apriori_regime_v2(r, q_add_fdr=float(q_val), sesoi=0.03)
        counts[ap["apriori_regime"]] = counts.get(ap["apriori_regime"], 0) + 1
        rows.append({
            "condition": r["condition"],
            "n_subjects": n_subj,
            "delta_add": float(inf["delta_add"]),
            "q_fdr_add_15cond": round(float(q_val), 4),
            "delta_del": float(inf["delta_del"]),
            "p_perm_del": float(inf["p_perm_del"]),
            "tost_ci90": [lo, hi],
            "tost_boot_p": float(inf["tost_boot_p"]),
            "se_boot": round(se_boot, 4),
            "delta_min_obs": round(dmin, 4),
            "power_tost_003": round(pwr_03, 4),
            "power_tost_005": round(pwr_05, 4),
            "mde_80": round(mde_80, 4),
            "tost_pass_002": bool((lo > -0.02) and (hi < 0.02)),
            "tost_pass_003": bool(ap["tost_pass_sesoi"]),
            "tost_pass_005": bool((lo > -0.05) and (hi < 0.05)),
            **ap,
        })
    return rows, counts


def compute_stage2_multiplicity_35() -> list[dict[str, Any]]:
    st2_12 = json.loads((re.OUT_DIR / "results_baselines.json").read_text(encoding="utf-8"))
    rw = json.loads((re.OUT_DIR / "results_wesad.json").read_text(encoding="utf-8"))
    s2_all = [r for r in (st2_12 + rw["stage2_wesad"]) if r.get("model") != "Zero-R"]
    assert len(s2_all) == 35, f"Expected 35 non-Zero-R Stage-2 rows, got {len(s2_all)}"

    p_adds = [float(r["macro_f1_inference"]["p_perm_add"]) for r in s2_all]
    p_tosts = [float(r["macro_f1_inference"]["tost_boot_p"]) for r in s2_all]
    q_adds = ev.benjamini_hochberg(p_adds)
    q_tosts = ev.benjamini_hochberg(p_tosts)

    out = []
    for r, qa, qt in zip(s2_all, q_adds, q_tosts):
        ap_unadj = classify_apriori_regime_v2(r, sesoi=0.03)
        ap_fdr35 = classify_apriori_regime_v2(r, q_add_fdr=float(qa), tost_p_adj=float(qt), sesoi=0.03)
        inf = r["macro_f1_inference"]
        out.append({
            "condition": r["condition"],
            "model": r["model"],
            "n_seeds": int(r.get("n_seeds", 1)),
            "delta_add": float(inf["delta_add"]),
            "p_perm_add": float(inf["p_perm_add"]),
            "q_add_35": round(float(qa), 4),
            "delta_del": float(inf["delta_del"]),
            "p_perm_del": float(inf["p_perm_del"]),
            "tost_boot_p": float(inf["tost_boot_p"]),
            "q_tost_35": round(float(qt), 4),
            "regime_unadjusted": ap_unadj["apriori_regime"],
            "regime_fdr35": ap_fdr35["apriori_regime"],
        })
    return out


# ---------------------------------------------------------------------------
# 2. SMARTED Cohort Baseline Welch TOST & Exact Rank Verification
# ---------------------------------------------------------------------------

def compute_smarted_baseline_tost() -> dict[str, Any]:
    f = np.load(ef.FEAT_DIR / "smarted_arousal_vs_rest.npz", allow_pickle=False)
    X_tab, y, subjects = f["X_tab"], f["y"], f["subjects"]

    specs = [
        ("rest_bpm", 0, 0, [5.0, 10.0, 12.0]),
        ("video_bpm", 0, 1, [5.0, 10.0, 12.0]),
        ("rest_ln_rmssd", 5, 0, [0.2, 0.3, 0.4]),
        ("rest_ln_cvrmssd", 6, 0, [0.2, 0.3, 0.4]),
    ]
    out: dict[str, Any] = {}
    for metric, col, lbl, margins in specs:
        h_vals, p_vals = [], []
        for sid in sorted(np.unique(subjects).tolist()):
            mask = (subjects == sid) & (y == lbl)
            val = float(np.mean(X_tab[mask, col]))
            (p_vals if str(sid).startswith("PwPD_") else h_vals).append(val)
        h = np.asarray(h_vals, dtype=np.float64)
        p = np.asarray(p_vals, dtype=np.float64)

        u_stat, u_p = stats.mannwhitneyu(h, p, alternative="two-sided")
        t_stat, t_p = stats.ttest_ind(h, p, equal_var=False)
        diff = float(np.mean(h) - np.mean(p))
        v1 = float(np.var(h, ddof=1)) / len(h)
        v2 = float(np.var(p, ddof=1)) / len(p)
        se = float(np.sqrt(v1 + v2))
        df = ((v1 + v2) ** 2) / ((v1 ** 2) / (len(h) - 1) + (v2 ** 2) / (len(p) - 1))
        ci90 = [round(diff - float(stats.t.ppf(0.95, df)) * se, 4), round(diff + float(stats.t.ppf(0.95, df)) * se, 4)]
        ci95 = [round(diff - float(stats.t.ppf(0.975, df)) * se, 4), round(diff + float(stats.t.ppf(0.975, df)) * se, 4)]
        sp = float(np.sqrt(((len(h) - 1) * np.var(h, ddof=1) + (len(p) - 1) * np.var(p, ddof=1)) / (len(h) + len(p) - 2)))

        tost_by_margin = {}
        for m in margins:
            p_lo = 1.0 - float(stats.t.cdf((diff + m) / se, df))
            p_hi = float(stats.t.cdf((diff - m) / se, df))
            tost_by_margin[f"+/-{m}"] = round(max(p_lo, p_hi), 4)

        out[metric] = {
            "n_healthy": int(len(h)),
            "n_pwpd": int(len(p)),
            "healthy_mean_sd": [round(float(np.mean(h)), 4), round(float(np.std(h, ddof=1)), 4)],
            "pwpd_mean_sd": [round(float(np.mean(p)), 4), round(float(np.std(p, ddof=1)), 4)],
            "diff_healthy_minus_pwpd": round(diff, 4),
            "welch_se": round(se, 4),
            "welch_df": round(float(df), 2),
            "welch_t": round(float(t_stat), 4),
            "welch_p": round(float(t_p), 4),
            "mannwhitney_u": round(float(u_stat), 1),
            "mannwhitney_p": round(float(u_p), 4),
            "cohens_d": round(diff / max(sp, 1e-12), 4),
            "ci90": ci90,
            "ci95": ci95,
            "welch_tost_p": tost_by_margin,
        }
    return out


# ---------------------------------------------------------------------------
# 3. Unified Fold-Capable CBAT Runner + Causal 5-Min WESAD Calibration (Control E)
# ---------------------------------------------------------------------------

def evaluate_cbat_with_fold_transform(
    cond_name: str,
    X_seq: np.ndarray,
    X_tab: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    model_name: str,
    seeds: list[int] = re.SEEDS,
    fold_transform: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None,
    max_epochs: int = 20,
) -> dict[str, Any]:
    """Run leak-free subject-disjoint CBAT with optional strictly causal per-fold transform."""
    n_classes = int(len(np.unique(y)))
    is_ordinal = n_classes > 2
    splits = re.get_splits(X_seq, y, subjects)

    is_torch = model_name in {"ALON", "GMU", "CNN-BiLSTM", "MM-Transformer"}
    seed_list = [seeds[0]] if model_name in {"Zero-R", "SVM-RBF"} else seeds

    all_preds: dict[str, list[dict]] = {"full": [], "BPM": [], "noBPM": []}
    seed_accs: dict[str, list[float]] = {"full": [], "BPM": [], "noBPM": []}
    seed_f1s: dict[str, list[float]] = {"full": [], "BPM": [], "noBPM": []}
    n_params = 0
    grad_norms = []
    l2_diffs = []

    for s in seed_list:
        per_mode_y: dict[str, list] = {"full": [], "BPM": [], "noBPM": []}
        per_mode_pred: dict[str, list] = {"full": [], "BPM": [], "noBPM": []}
        for fold_id, (tr_i, te_i) in enumerate(splits):
            ev.assert_subject_disjoint(subjects[tr_i], subjects[te_i], context=f"{cond_name}/{model_name}/fold{fold_id}")
            y_tr, y_te = y[tr_i], y[te_i]
            s_tr, s_te = subjects[tr_i], subjects[te_i]

            if fold_transform is not None:
                Xs_tr, Xs_te, Xt_tr, Xt_te = fold_transform(tr_i, te_i, s_tr, s_te)
            else:
                Xs_tr, Xs_te = X_seq[tr_i], X_seq[te_i]
                Xt_tr, Xt_te = X_tab[tr_i], X_tab[te_i]

            for mode in ["full", "BPM", "noBPM"]:
                if is_torch:
                    probs, n_p, gn = re.train_torch_fold(
                        model_name, Xs_tr, y_tr, s_tr, Xs_te,
                        n_classes=n_classes, seed=s, is_ordinal=is_ordinal,
                        cbat_mode=mode, alon_flags=None, max_epochs=max_epochs,
                        measure_bpm_grad=(s == seed_list[0] and mode == "full"),
                    )
                    n_params = n_p
                    if mode == "full" and gn > 0:
                        grad_norms.append(gn)
                else:
                    probs = re.train_tabular_fold(
                        model_name, Xt_tr, y_tr, s_tr, Xt_te,
                        n_classes=n_classes, seed=s, cbat_mode=mode,
                    )
                y_hat = probs.argmax(axis=1)
                per_mode_y[mode].append(y_te)
                per_mode_pred[mode].append(y_hat)
                for u_s in np.unique(s_te):
                    smask = s_te == u_s
                    all_preds[mode].append({
                        "seed": s,
                        "subject": str(u_s),
                        "y_true": y_te[smask],
                        "probs": probs[smask],
                        "y_pred": y_hat[smask],
                    })

            if s == seed_list[0]:
                xf = re.apply_cbat_mask_seq(Xs_te, "full")
                xn = re.apply_cbat_mask_seq(Xs_te, "noBPM")
                l2_diffs.append(float(np.linalg.norm(xf - xn)))

        for mode in ["full", "BPM", "noBPM"]:
            yt_s = np.concatenate(per_mode_y[mode])
            yp_s = np.concatenate(per_mode_pred[mode])
            seed_accs[mode].append(float(accuracy_score(yt_s, yp_s)))
            seed_f1s[mode].append(float(f1_score(yt_s, yp_s, average="macro", zero_division=0)))

    classes = np.arange(n_classes, dtype=np.int64)
    class_values = classes.astype(np.float64)
    uniq_subjects = sorted(np.unique(subjects).tolist())
    cm_stacks: dict[str, np.ndarray] = {}
    subj_scores: dict[str, dict[str, list[float]]] = {
        m: {"acc": [], "bacc": [], "macro_f1": [], "qwk": [], "mae": []}
        for m in ["full", "BPM", "noBPM"]
    }
    global_metrics: dict[str, dict[str, float]] = {}

    for mode in ["full", "BPM", "noBPM"]:
        yt_all = np.concatenate([d["y_true"] for d in all_preds[mode]])
        yp_all = np.concatenate([d["y_pred"] for d in all_preds[mode]])
        pr_all = np.concatenate([d["probs"] for d in all_preds[mode]])
        g_raw = ev.evaluate_predictions(yt_all, yp_all, classes, probs=pr_all)
        global_metrics[mode] = {k: (float(v) if v is not None else 0.0) for k, v in g_raw.items() if k != "n_samples"}

        stack = np.zeros((len(uniq_subjects), n_classes, n_classes), dtype=np.int64)
        for si, u_s in enumerate(uniq_subjects):
            sub_rows = [d for d in all_preds[mode] if d["subject"] == str(u_s)]
            s_yt = np.concatenate([r["y_true"] for r in sub_rows])
            s_yp = np.concatenate([r["y_pred"] for r in sub_rows])
            stack[si] = ev.confusion_matrix_from_indices(s_yt, s_yp, n_classes)

            s_acc, s_bacc, s_f1, s_qwk, s_mae = [], [], [], [], []
            for r in sub_rows:
                m_res = ev.evaluate_predictions(r["y_true"], r["y_pred"], classes, probs=r["probs"])
                s_acc.append(float(m_res["accuracy"]))
                s_bacc.append(float(m_res["balanced_accuracy"]))
                s_f1.append(float(m_res["macro_f1"]))
                s_qwk.append(float(m_res["qwk"]))
                s_mae.append(float(m_res["ordinal_mae"]))
            subj_scores[mode]["acc"].append(float(np.mean(s_acc)))
            subj_scores[mode]["bacc"].append(float(np.mean(s_bacc)))
            subj_scores[mode]["macro_f1"].append(float(np.mean(s_f1)))
            subj_scores[mode]["qwk"].append(float(np.mean(s_qwk)))
            subj_scores[mode]["mae"].append(float(np.mean(s_mae)))
        cm_stacks[mode] = stack

    f1_full = np.array(subj_scores["full"]["macro_f1"])
    f1_nobpm = np.array(subj_scores["noBPM"]["macro_f1"])
    acc_full = np.array(subj_scores["full"]["acc"])
    acc_nobpm = np.array(subj_scores["noBPM"]["acc"])

    boot_del_f1 = ev.subject_clustered_bootstrap_contrast(cm_stacks["full"], cm_stacks["noBPM"], class_values, "macro_f1", n_bootstrap=5000, seed=42)
    boot_add_f1 = ev.subject_clustered_bootstrap_contrast(cm_stacks["full"], cm_stacks["BPM"], class_values, "macro_f1", n_bootstrap=5000, seed=43)
    perm_del_f1 = ev.paired_subject_permutation_test(cm_stacks["full"], cm_stacks["noBPM"], class_values, "macro_f1", max_exact_n=12, n_perm=5000, seed=42)
    perm_add_f1 = ev.paired_subject_permutation_test(cm_stacks["full"], cm_stacks["BPM"], class_values, "macro_f1", max_exact_n=12, n_perm=5000, seed=43)
    tost_f1 = ev.tost_equivalence_test(f1_full - f1_nobpm, margin_delta=0.03, boot_deltas=boot_del_f1["boot_deltas"], alpha=0.05)

    boot_del_acc = ev.subject_clustered_bootstrap_contrast(cm_stacks["full"], cm_stacks["noBPM"], class_values, "accuracy", n_bootstrap=5000, seed=42)
    tost_acc = ev.tost_equivalence_test(acc_full - acc_nobpm, margin_delta=0.03, boot_deltas=boot_del_acc["boot_deltas"], alpha=0.05)

    p_f = np.concatenate([d["y_pred"] for d in all_preds["full"] if d["seed"] == seed_list[0]])
    p_n = np.concatenate([d["y_pred"] for d in all_preds["noBPM"] if d["seed"] == seed_list[0]])
    agree_pct = float(np.mean(p_f == p_n) * 100.0)
    agree_kappa = float(ev._cohen_kappa_unweighted(p_f, p_n, classes))

    counts = np.bincount(y, minlength=n_classes)
    maj_acc = float(counts.max() / len(y))
    zr_y = np.full_like(y, int(counts.argmax()))
    zr_f1 = float(f1_score(y, zr_y, average="macro", zero_division=0))

    delta_del = float(boot_del_f1["obs_delta"])
    delta_add = float(boot_add_f1["obs_delta"])
    if delta_add > 0.03:
        bcri_val: Any = round(delta_del / delta_add, 4)
    elif delta_add > 0.0:
        bcri_val = "GATED_DENOM"
    else:
        bcri_val = "GATED_NEG"

    return {
        "condition": cond_name,
        "model": model_name,
        "n_windows": int(len(y)),
        "n_subjects": int(len(uniq_subjects)),
        "n_classes": int(n_classes),
        "n_seeds": int(len(seed_list)),
        "n_params": int(n_params) if is_torch else "tabular",
        "zero_r_acc": round(maj_acc, 4),
        "zero_r_macro_f1": round(zr_f1, 4),
        "metrics": {m: {k: round(v, 4) for k, v in global_metrics[m].items()} for m in ["full", "BPM", "noBPM"]},
        "seed_summary": {
            m: {
                "acc_mean": round(float(np.mean(seed_accs[m])), 4),
                "acc_sd": round(float(np.std(seed_accs[m], ddof=1)) if len(seed_accs[m]) > 1 else 0.0, 4),
                "macro_f1_mean": round(float(np.mean(seed_f1s[m])), 4),
                "macro_f1_sd": round(float(np.std(seed_f1s[m], ddof=1)) if len(seed_f1s[m]) > 1 else 0.0, 4),
            }
            for m in ["full", "BPM", "noBPM"]
        },
        "macro_f1_inference": {
            "delta_del": round(delta_del, 4),
            "delta_del_ci95": [round(float(boot_del_f1["ci95_lo"]), 4), round(float(boot_del_f1["ci95_hi"]), 4)],
            "p_perm_del": round(float(perm_del_f1["p_two_sided"]), 4),
            "delta_add": round(delta_add, 4),
            "delta_add_ci95": [round(float(boot_add_f1["ci95_lo"]), 4), round(float(boot_add_f1["ci95_hi"]), 4)],
            "p_perm_add": round(float(perm_add_f1["p_one_sided_greater"]), 4),
            "tost_ci90": [round(float(tost_f1["boot_ci90_lo"]), 4), round(float(tost_f1["boot_ci90_hi"]), 4)],
            "tost_boot_p": round(float(tost_f1["boot_p_tost"]), 4),
            "tost_param_p": round(float(tost_f1["param_p_tost"]), 4),
            "tost_equivalent": bool(tost_f1["boot_equivalent"]),
            "bcri_gated": bcri_val,
        },
        "accuracy_inference": {
            "delta_del": round(float(boot_del_acc["obs_delta"]), 4),
            "tost_boot_p": round(float(tost_acc["boot_p_tost"]), 4),
            "tost_equivalent": bool(tost_acc["boot_equivalent"]),
        },
        "diagnostics": {
            "mask_l2_sum": round(float(np.sum(l2_diffs)), 2),
            "bpm_grad_norm_mean": round(float(np.mean(grad_norms)), 6) if grad_norms else 0.0,
            "full_vs_nobpm_agree_pct": round(agree_pct, 2),
            "full_vs_nobpm_kappa": round(agree_kappa, 4),
        },
    }


def extract_wesad_causal_baseline_datasets(cal_dur_s: float = 300.0) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract WESAD using ONLY each subject's initial 300s baseline for EDA & reactivity calibration.

    All 9 windows inside [t_b0, t_b0 + 300s] are discarded from evaluation so zero calibration
    samples leak into the evaluated Baseline, Stress, or Amusement sets.
    """
    w_root = ew._resolve_wesad_root()
    buckets = {
        "stress": {"seq": [], "tab": [], "y": [], "subj": []},
        "3class": {"seq": [], "tab": [], "y": [], "subj": []},
    }
    cal_stats: dict[str, dict[str, Any]] = {}
    meta_rows = []

    for sid in ew.WESAD_SUBJECTS:
        with open(w_root / sid / f"{sid}.pkl", "rb") as pf:
            data = pickle.load(pf, encoding="latin1")
        ecg = np.asarray(data["signal"]["chest"]["ECG"], dtype=np.float64).squeeze()
        eda_700 = np.asarray(data["signal"]["chest"]["EDA"], dtype=np.float64).squeeze()
        labels = np.asarray(data["label"], dtype=np.int64).squeeze()

        rr_t, rr_ms = ew.detect_chest_ecg_rpeaks(ecg, fs=ew.FS_CHEST)
        n4 = len(eda_700) // 175
        eda_4hz = eda_700[: n4 * 175].reshape(n4, 175).mean(axis=1)

        runs = ew._contiguous_runs(labels, {1, 2, 3})
        assert runs and runs[0][2] == 1, f"{sid}: opening valid run must be baseline label 1"
        b_s_idx, b_e_idx, _ = runs[0]
        t_b0 = b_s_idx / ew.FS_CHEST
        t_b1 = b_e_idx / ew.FS_CHEST
        assert (t_b1 - t_b0) >= cal_dur_s + 120.0, f"{sid}: baseline too short ({t_b1 - t_b0:.1f}s)"
        cal_end_t = t_b0 + cal_dur_s

        # 1. Causal EDA scaling strictly from [t_b0, t_b0 + 300s] resting samples
        i4_c0 = max(0, int(round(t_b0 * 4.0)))
        i4_c1 = min(n4, int(round(cal_end_t * 4.0)))
        eda_cal = eda_4hz[i4_c0:i4_c1]
        med_c = float(np.median(eda_cal))
        iqr_c = float(np.percentile(eda_cal, 75) - np.percentile(eda_cal, 25))
        scale_c = max(iqr_c / 1.349, float(np.std(eda_cal)), 1e-3)
        eda_norm_4hz = (eda_4hz - med_c) / scale_c

        cal_seqs, cal_tabs = [], []
        eval_counts = {1: 0, 2: 0, 3: 0}
        min_eval_base_t = 1e9

        for s_idx, e_idx, lbl in runs:
            t_start = s_idx / ew.FS_CHEST
            t_end = e_idx / ew.FS_CHEST
            if t_end - t_start < 60.0:
                continue
            i4_0 = max(0, int(round(t_start * 4.0)))
            i4_1 = min(n4, int(round(t_end * 4.0)))
            ph_seg, tn_seg = ew.deconvolve_eda_prescaled_4hz(eda_norm_4hz[i4_0:i4_1], target_fs=4.0)
            eda_t_seg = np.linspace(t_start, t_end, len(ph_seg), endpoint=False)

            if lbl == 1:
                # Strictly disjoint calibration prefix: [t_b0, cal_end_t]
                tc = t_start
                while tc + 60.0 <= cal_end_t + 1e-6:
                    res = ef.extract_window_features(tc, 60.0, None, None, rr_t, rr_ms, eda_t_seg, ph_seg, tn_seg)
                    if res is not None:
                        cal_seqs.append(res[0])
                        cal_tabs.append(res[1])
                    tc += 30.0
                # Strictly disjoint held-out Baseline evaluation: start >= cal_end_t
                t = cal_end_t
                assert t >= cal_end_t - 1e-6
            else:
                t = t_start

            while t + 60.0 <= t_end + 1e-6:
                res = ef.extract_window_features(t, 60.0, None, None, rr_t, rr_ms, eda_t_seg, ph_seg, tn_seg)
                if res is not None:
                    seq, feat, _, _, _ = res
                    if lbl == 1:
                        min_eval_base_t = min(min_eval_base_t, t)
                    eval_counts[lbl] += 1
                    if lbl in (1, 2):
                        y_sb = 1 if lbl == 2 else 0
                        buckets["stress"]["seq"].append(seq)
                        buckets["stress"]["tab"].append(feat)
                        buckets["stress"]["y"].append(y_sb)
                        buckets["stress"]["subj"].append(sid)
                    y_3 = lbl - 1
                    buckets["3class"]["seq"].append(seq)
                    buckets["3class"]["tab"].append(feat)
                    buckets["3class"]["y"].append(y_3)
                    buckets["3class"]["subj"].append(sid)
                t += 30.0

        assert len(cal_seqs) >= 5, f"{sid}: too few calibration windows ({len(cal_seqs)})"
        assert min_eval_base_t >= cal_end_t - 1e-6, f"{sid}: calibration-eval overlap detected"
        c_seq = np.asarray(cal_seqs, dtype=np.float64)
        c_tab = np.asarray(cal_tabs, dtype=np.float64)
        cal_stats[sid] = {
            "mu_seq": np.mean(c_seq, axis=(0, 1), keepdims=True)[0],
            "sd_seq": np.std(c_seq, axis=(0, 1), keepdims=True)[0],
            "mu_tab": np.mean(c_tab, axis=0),
            "sd_tab": np.std(c_tab, axis=0),
            "n_cal_windows": int(len(cal_seqs)),
        }
        meta_rows.append({
            "subject": sid,
            "n_cal_windows": int(len(cal_seqs)),
            "eval_windows": dict(eval_counts),
            "cal_rest_bpm_mean": round(float(np.mean(c_tab[:, 0])), 2),
        })

    datasets = {}
    for key, npz_name in [("stress", "wesad_stress_vs_baseline_causal_rest.npz"), ("3class", "wesad_3class_causal_rest.npz")]:
        b = buckets[key]
        arrs = {
            "X_seq": np.asarray(b["seq"], dtype=np.float32),
            "X_tab": np.asarray(b["tab"], dtype=np.float32),
            "y": np.asarray(b["y"], dtype=np.int64),
            "subjects": np.asarray(b["subj"]),
        }
        np.savez_compressed(ef.FEAT_DIR / npz_name, **arrs)
        datasets[key] = arrs
    return datasets, {"cal_stats": cal_stats, "subject_summary": meta_rows}


def run_control_e_causal_wesad_and_svm_parity() -> dict[str, Any]:
    datasets, cal_bundle = extract_wesad_causal_baseline_datasets(cal_dur_s=300.0)
    cal_stats = cal_bundle["cal_stats"]

    # Build centered causal arrays per subject: x_c = x - mu_rest5m
    centered: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for key in ["stress", "3class"]:
        d = datasets[key]
        Xs_c = d["X_seq"].copy().astype(np.float64)
        Xt_c = d["X_tab"].copy().astype(np.float64)
        for sid in np.unique(d["subjects"]):
            m = d["subjects"] == sid
            cs = cal_stats[str(sid)]
            Xs_c[m] = Xs_c[m] - cs["mu_seq"][None, :, :]
            Xt_c[m] = Xt_c[m] - cs["mu_tab"][None, :]
        centered[key] = (Xs_c.astype(np.float32), Xt_c.astype(np.float32), d["y"], d["subjects"])

    e1_rows = []
    e2_rows = []

    # E1: Causal Resting-Baseline Centering (stress + 3class)
    for key, cname in [("stress", "wesad_stress_causal_rest_center"), ("3class", "wesad_3class_causal_rest_center")]:
        Xs_c, Xt_c, y, subj = centered[key]
        for mname in ["ALON", "RandomForest", "XGBoost", "SVM-RBF"]:
            t0 = time.time()
            res = evaluate_cbat_with_fold_transform(cname, Xs_c, Xt_c, y, subj, mname, seeds=re.SEEDS)
            res["apriori_v2"] = classify_apriori_regime_v2(res)
            e1_rows.append(res)
            print(
                f"  [Control E1 | {cname} | {mname:12s}] ({time.time()-t0:.1f}s) "
                f"F1={res['metrics']['full']['macro_f1']:.4f}/{res['metrics']['BPM']['macro_f1']:.4f}/{res['metrics']['noBPM']['macro_f1']:.4f} "
                f"d_del={res['macro_f1_inference']['delta_del']:+.4f} CI={res['macro_f1_inference']['delta_del_ci95']} "
                f"Reg={res['apriori_v2']['apriori_regime']}",
                flush=True,
            )

    # E2: Causal Resting-Baseline Z-Score with training-fold SD floor (stress)
    Xs_c, Xt_c, y, subj = centered["stress"]

    def _causal_z_fold_transform(tr_i, te_i, s_tr, s_te):
        sig_tr_seq = np.std(Xs_c[tr_i], axis=(0, 1), keepdims=False)
        sig_tr_tab = np.std(Xt_c[tr_i], axis=0)
        Xs_tr = Xs_c[tr_i].copy().astype(np.float64)
        Xs_te = Xs_c[te_i].copy().astype(np.float64)
        Xt_tr = Xt_c[tr_i].copy().astype(np.float64)
        Xt_te = Xt_c[te_i].copy().astype(np.float64)
        for u_s in np.unique(s_tr):
            m = s_tr == u_s
            sd_s = np.maximum(cal_stats[str(u_s)]["sd_seq"], np.maximum(0.5 * sig_tr_seq, 1e-4))
            sd_t = np.maximum(cal_stats[str(u_s)]["sd_tab"], np.maximum(0.5 * sig_tr_tab, 1e-4))
            Xs_tr[m] = Xs_tr[m] / sd_s[None, :, :]
            Xt_tr[m] = Xt_tr[m] / sd_t[None, :]
        for u_s in np.unique(s_te):
            m = s_te == u_s
            sd_s = np.maximum(cal_stats[str(u_s)]["sd_seq"], np.maximum(0.5 * sig_tr_seq, 1e-4))
            sd_t = np.maximum(cal_stats[str(u_s)]["sd_tab"], np.maximum(0.5 * sig_tr_tab, 1e-4))
            Xs_te[m] = Xs_te[m] / sd_s[None, :, :]
            Xt_te[m] = Xt_te[m] / sd_t[None, :]
        return Xs_tr.astype(np.float32), Xs_te.astype(np.float32), Xt_tr.astype(np.float32), Xt_te.astype(np.float32)

    for mname in ["ALON", "RandomForest", "XGBoost", "SVM-RBF"]:
        t0 = time.time()
        res = evaluate_cbat_with_fold_transform(
            "wesad_stress_causal_rest_z", Xs_c, Xt_c, y, subj, mname,
            seeds=re.SEEDS, fold_transform=_causal_z_fold_transform,
        )
        res["apriori_v2"] = classify_apriori_regime_v2(res)
        e2_rows.append(res)
        print(
            f"  [Control E2 | causal_rest_z | {mname:12s}] ({time.time()-t0:.1f}s) "
            f"F1={res['metrics']['full']['macro_f1']:.4f}/{res['metrics']['BPM']['macro_f1']:.4f}/{res['metrics']['noBPM']['macro_f1']:.4f} "
            f"d_del={res['macro_f1_inference']['delta_del']:+.4f} CI={res['macro_f1_inference']['delta_del_ci95']} "
            f"Reg={res['apriori_v2']['apriori_regime']}",
            flush=True,
        )

    # SVM-RBF parity on transductive subj_z
    svm_subjz_rows = []
    for base_cond in ["wesad_stress_vs_baseline", "wesad_3class"]:
        d = np.load(ef.FEAT_DIR / f"{base_cond}.npz", allow_pickle=False)
        Xs_z, Xt_z = rrc.within_subject_zscore(d["X_seq"], d["X_tab"], d["subjects"])
        res = evaluate_cbat_with_fold_transform(f"{base_cond}_subj_z", Xs_z, Xt_z, d["y"], d["subjects"], "SVM-RBF", seeds=re.SEEDS)
        res["apriori_v2"] = classify_apriori_regime_v2(res)
        svm_subjz_rows.append(res)
        print(
            f"  [Parity SVM-RBF | {base_cond}_subj_z] F1={res['metrics']['full']['macro_f1']:.4f}/"
            f"{res['metrics']['BPM']['macro_f1']:.4f}/{res['metrics']['noBPM']['macro_f1']:.4f} "
            f"d_del={res['macro_f1_inference']['delta_del']:+.4f} Reg={res['apriori_v2']['apriori_regime']}",
            flush=True,
        )

    return {
        "subject_summary": cal_bundle["subject_summary"],
        "causal_rest_center": e1_rows,
        "causal_rest_z": e2_rows,
        "svm_rbf_transductive_subjz_parity": svm_subjz_rows,
    }


def main() -> None:
    t0 = time.time()
    print(f"Running Audit v2 on DEVICE={re.DEVICE}", flush=True)
    st1_rows, st1_counts = compute_stage1_power_and_reclass()
    print(f"[Stage-1 6-Regime Counts] {st1_counts}", flush=True)

    st2_mult = compute_stage2_multiplicity_35()
    smarted_tost = compute_smarted_baseline_tost()
    print(f"[SMARTED Rest BPM Welch TOST] {smarted_tost['rest_bpm']['welch_tost_p']}, U={smarted_tost['rest_bpm']['mannwhitney_u']}", flush=True)

    ctrl_e = run_control_e_causal_wesad_and_svm_parity()

    # Also reclassify prior Control A/B/Stage-4 subj_z rows with v2 regime classifier
    rrc_data = json.loads((re.OUT_DIR / "results_reviewer_controls.json").read_text(encoding="utf-8"))
    rw_data = json.loads((re.OUT_DIR / "results_wesad.json").read_text(encoding="utf-8"))
    prior_reclass = []
    for row in (
        rrc_data["exam_stress_subj_eda_control"]["cbat_runs"]
        + rrc_data["smarted_parkinson_and_baseline_controls"]["within_subject_zscore_runs"]
        + rw_data["stage4_wesad"]["within_subject_zscore_controls"]
    ):
        prior_reclass.append({
            "condition": row["condition"],
            "model": row["model"],
            **classify_apriori_regime_v2(row, sesoi=0.03),
        })

    out = {
        "elapsed_s": round(time.time() - t0, 2),
        "stage1_power_mde_and_v2": st1_rows,
        "stage1_v2_counts": st1_counts,
        "stage2_multiplicity_35": st2_mult,
        "smarted_baseline_tost": smarted_tost,
        "control_e_causal_wesad_and_svm_parity": ctrl_e,
        "prior_controls_v2_reclass": prior_reclass,
    }
    out_path = re.OUT_DIR / "results_audit_v2.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved Audit v2 -> {out_path} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

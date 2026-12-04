"""Bounded Reviewer-2 follow-up controls on smarted_arousal_vs_rest.

Writes strictly to analysis/out/results_followup.json without modifying existing
Stage 1-4 outputs or data/raw/.
  1. W4a: Stage-3 internal ALON ablations (wo_GATv2, wo_HSIC, wo_Adv) on smarted_arousal_vs_rest (S=5).
  2. W5a: SMARTED cohort subgroup stratification (Healthy AG+YG vs. PwPD, True N-fold LOSO, S=5).
  3. W4b: Multi-seed Ln cvRMSSD CBAT + TOST equivalence on ALON and RandomForest (S=5).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))

import ieee_taffc_eval as ev  # noqa: E402
import run_experiments as re  # noqa: E402


def evaluate_cbat_arrays(
    cond_name: str,
    X_seq: np.ndarray,
    X_tab: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    model_name: str,
    seeds: list[int] = re.SEEDS,
    alon_flags: dict[str, bool] | None = None,
    max_epochs: int = 20,
) -> dict[str, Any]:
    """Exact mirror of re.evaluate_cbat_condition operating on in-memory arrays."""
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

            for mode in ["full", "BPM", "noBPM"]:
                if is_torch:
                    probs, n_p, gn = re.train_torch_fold(
                        model_name,
                        X_seq[tr_i],
                        y_tr,
                        s_tr,
                        X_seq[te_i],
                        n_classes=n_classes,
                        seed=s,
                        is_ordinal=is_ordinal,
                        cbat_mode=mode,
                        alon_flags=alon_flags,
                        max_epochs=max_epochs,
                        measure_bpm_grad=(s == seed_list[0] and mode == "full"),
                    )
                    n_params = n_p
                    if mode == "full" and gn > 0:
                        grad_norms.append(gn)
                else:
                    probs = re.train_tabular_fold(
                        model_name,
                        X_tab[tr_i],
                        y_tr,
                        s_tr,
                        X_tab[te_i],
                        n_classes=n_classes,
                        seed=s,
                        cbat_mode=mode,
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
                xf = re.apply_cbat_mask_seq(X_seq[te_i], "full")
                xn = re.apply_cbat_mask_seq(X_seq[te_i], "noBPM")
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
        global_metrics[mode] = {
            k: (float(v) if v is not None else 0.0)
            for k, v in g_raw.items()
            if k != "n_samples"
        }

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

    if len(all_preds["full"]) >= len(uniq_subjects):
        p_f = np.concatenate([d["y_pred"] for d in all_preds["full"] if d["seed"] == seed_list[0]])
        p_n = np.concatenate([d["y_pred"] for d in all_preds["noBPM"] if d["seed"] == seed_list[0]])
        agree_pct = float(np.mean(p_f == p_n) * 100.0)
        agree_kappa = float(ev._cohen_kappa_unweighted(p_f, p_n, classes))
    else:
        agree_pct = 0.0
        agree_kappa = 0.0

    maj_cls = int(np.bincount(y, minlength=n_classes).argmax())
    y_zr = np.full_like(y, maj_cls)
    zr_acc = float(accuracy_score(y, y_zr))
    zr_f1 = float(f1_score(y, y_zr, average="macro", zero_division=0))

    integrity_ok = bool(np.mean(l2_diffs) > 1e-6)
    regime_f1 = ev.compute_gated_bcri_and_regime(
        m_full=global_metrics["full"]["macro_f1"],
        m_bpm=global_metrics["BPM"]["macro_f1"],
        m_nobpm=global_metrics["noBPM"]["macro_f1"],
        m_zeror=zr_f1,
        p_add_adj=float(perm_add_f1["p_one_sided_greater"]),
        tost_equivalent=bool(tost_f1["boot_equivalent"]),
        integrity_ok=integrity_ok,
        lift_margin=0.03,
        denom_margin=0.03,
    )

    return {
        "condition": cond_name,
        "model": model_name,
        "n_samples": int(len(y)),
        "n_subjects": int(len(uniq_subjects)),
        "n_classes": n_classes,
        "cv_scheme": f"True {len(uniq_subjects)}-fold LOSO" if len(uniq_subjects) <= 18 else f"{min(5, len(uniq_subjects))}-fold StratifiedGroupKFold",
        "n_seeds": len(seed_list),
        "n_params": n_params,
        "zero_r_acc": round(zr_acc, 4),
        "zero_r_macro_f1": round(zr_f1, 4),
        "metrics": {m: {k: round(float(v), 4) for k, v in global_metrics[m].items()} for m in ["full", "BPM", "noBPM"]},
        "seed_disp": {
            m: {
                "acc_mean": round(float(np.mean(seed_accs[m])), 4),
                "acc_sd": round(float(np.std(seed_accs[m])), 4),
                "f1_mean": round(float(np.mean(seed_f1s[m])), 4),
                "f1_sd": round(float(np.std(seed_f1s[m])), 4),
            }
            for m in ["full", "BPM", "noBPM"]
        },
        "macro_f1_inference": {
            "delta_del": round(float(boot_del_f1["obs_delta"]), 4),
            "delta_del_ci95": [round(float(boot_del_f1["ci95_lo"]), 4), round(float(boot_del_f1["ci95_hi"]), 4)],
            "delta_add": round(float(boot_add_f1["obs_delta"]), 4),
            "delta_add_ci95": [round(float(boot_add_f1["ci95_lo"]), 4), round(float(boot_add_f1["ci95_hi"]), 4)],
            "p_perm_del": round(float(perm_del_f1["p_two_sided"]), 4),
            "p_perm_add": round(float(perm_add_f1["p_one_sided_greater"]), 4),
            "perm_mode": str(perm_add_f1["mode"]),
            "tost_param_p": round(float(tost_f1["param_p_tost"]), 4),
            "tost_boot_p": round(float(tost_f1["boot_p_tost"]), 4),
            "tost_ci90": [round(float(tost_f1["boot_ci90_lo"]), 4), round(float(tost_f1["boot_ci90_hi"]), 4)],
            "tost_equivalent": bool(tost_f1["boot_equivalent"]),
        },
        "acc_inference": {
            "delta_del": round(float(boot_del_acc["obs_delta"]), 4),
            "delta_del_ci95": [round(float(boot_del_acc["ci95_lo"]), 4), round(float(boot_del_acc["ci95_hi"]), 4)],
            "tost_boot_p": round(float(tost_acc["boot_p_tost"]), 4),
            "tost_equivalent": bool(tost_acc["boot_equivalent"]),
        },
        "regime_classification": regime_f1,
        "integrity": {
            "mean_l2_x_diff": round(float(np.mean(l2_diffs)), 4),
            "mean_bpm_grad_norm": round(float(np.mean(grad_norms)), 5) if grad_norms else None,
            "pred_agreement_pct_seed0": round(agree_pct, 2),
            "pred_agreement_kappa_seed0": round(agree_kappa, 4),
        },
    }


def main() -> None:
    t0 = time.time()
    print(f"Running Reviewer-2 follow-up controls on DEVICE={re.DEVICE}", flush=True)

    # Load existing ALON_Full baseline for smarted_arousal_vs_rest if present
    baselines = json.loads((re.OUT_DIR / "results_baselines.json").read_text(encoding="utf-8"))
    smarted_alon_full = dict(next(r for r in baselines if r["condition"] == "smarted_arousal_vs_rest" and r["model"] == "ALON"))
    smarted_alon_full["ablation_variant"] = "ALON_Full"

    # 1. Stage-3 internal ablations on smarted_arousal_vs_rest (S=5)
    ablation_configs = [
        ("ALON_wo_GATv2", {"use_gat": False, "use_hsic": True, "use_adv": True}),
        ("ALON_wo_HSIC", {"use_gat": True, "use_hsic": False, "use_adv": True}),
        ("ALON_wo_Adv", {"use_gat": True, "use_hsic": True, "use_adv": False}),
    ]
    smarted_ablations = [smarted_alon_full]
    for aname, flags in ablation_configs:
        t_a = time.time()
        print(f"--- [W4a] smarted_arousal_vs_rest | {aname} (S=5) ---", flush=True)
        res = re.evaluate_cbat_condition("smarted_arousal_vs_rest", "ALON", seeds=re.SEEDS, alon_flags=flags)
        res["ablation_variant"] = aname
        smarted_ablations.append(res)
        print(
            f"  ({time.time()-t_a:.1f}s) F1={res['metrics']['full']['macro_f1']:.4f}/"
            f"{res['metrics']['BPM']['macro_f1']:.4f}/{res['metrics']['noBPM']['macro_f1']:.4f} | "
            f"TOST p_boot={res['macro_f1_inference']['tost_boot_p']:.4f} ({res['macro_f1_inference']['tost_equivalent']})",
            flush=True,
        )

    # 2. SMARTED cohort subgroup stratification (Healthy AG+YG vs PwPD, S=5)
    d = np.load(re.FEAT_DIR / "smarted_arousal_vs_rest.npz", allow_pickle=False)
    X_seq, X_tab, y, subjects = d["X_seq"], d["X_tab"], d["y"], d["subjects"]
    is_pwpd = np.array([str(s).startswith("PwPD_") for s in subjects])
    is_healthy = ~is_pwpd

    subgroups = []
    for sg_name, mask in [("smarted_healthy_only", is_healthy), ("smarted_pwpd_only", is_pwpd)]:
        Xs_sg, Xt_sg, y_sg, sub_sg = X_seq[mask], X_tab[mask], y[mask], subjects[mask]
        cnt0 = int((y_sg == 0).sum())
        cnt1 = int((y_sg == 1).sum())
        for mname in ["ALON", "RandomForest", "XGBoost"]:
            t_s = time.time()
            print(f"--- [W5a] {sg_name} ({len(np.unique(sub_sg))} subj, N={len(y_sg)}) | {mname} (S=5) ---", flush=True)
            res = evaluate_cbat_arrays(sg_name, Xs_sg, Xt_sg, y_sg, sub_sg, mname, seeds=re.SEEDS)
            res["subgroup"] = sg_name
            res["class_counts"] = {"0": cnt0, "1": cnt1}
            subgroups.append(res)
            print(
                f"  ({time.time()-t_s:.1f}s) F1={res['metrics']['full']['macro_f1']:.4f}/"
                f"{res['metrics']['BPM']['macro_f1']:.4f}/{res['metrics']['noBPM']['macro_f1']:.4f} | "
                f"QWK(noBPM)={res['metrics']['noBPM']['qwk']:.4f} | TOST p_boot={res['macro_f1_inference']['tost_boot_p']:.4f}",
                flush=True,
            )

    # 3. Multi-seed Ln cvRMSSD CBAT + TOST on ALON and RandomForest (S=5)
    X_seq_cv = X_seq.copy()
    mean_rr_s = np.maximum(60.0 / np.clip(X_seq_cv[:, :, 0], 35.0, 220.0), 0.2)
    cv_rmssd = np.exp(X_seq_cv[:, :, 1]) / (mean_rr_s ** 2)
    X_seq_cv[:, :, 1] = np.log(np.maximum(cv_rmssd, 0.5))

    X_tab_cv = X_tab.copy()
    X_tab_cv[:, 5] = X_tab_cv[:, 6]
    X_tab_cv[:, 6] = 0.0

    cvrmssd_cbat = []
    for mname in ["ALON", "RandomForest"]:
        t_c = time.time()
        print(f"--- [W4b] smarted_arousal_vs_rest Ln_cvRMSSD | {mname} (S=5) ---", flush=True)
        res = evaluate_cbat_arrays("smarted_arousal_vs_rest_cvrmssd", X_seq_cv, X_tab_cv, y, subjects, mname, seeds=re.SEEDS)
        res["hrv_definition"] = "Ln_cvRMSSD"
        cvrmssd_cbat.append(res)
        print(
            f"  ({time.time()-t_c:.1f}s) F1={res['metrics']['full']['macro_f1']:.4f}/"
            f"{res['metrics']['BPM']['macro_f1']:.4f}/{res['metrics']['noBPM']['macro_f1']:.4f} | "
            f"delta_del={res['macro_f1_inference']['delta_del']:+.4f} | TOST p_boot={res['macro_f1_inference']['tost_boot_p']:.4f}",
            flush=True,
        )

    out = {
        "smarted_stage3_ablations": smarted_ablations,
        "smarted_subgroup_stratification": subgroups,
        "smarted_cv_rmssd_cbat": cvrmssd_cbat,
    }
    p_out = re.OUT_DIR / "results_followup.json"
    p_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {p_out} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

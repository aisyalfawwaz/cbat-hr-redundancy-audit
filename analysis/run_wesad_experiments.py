"""Full CBAT Stage 1-4 evaluation on WESAD (7th benchmark: N=15 healthy adults, 700 Hz chest ECG+EDA).

Runs True 15-fold LOSO across S=5 seeds [42..46], computes unified 15-condition BH-FDR
by reading frozen Stage-1 results_all_conditions.json (read-only), runs paired interaction
contrasts on ALON ablations, and executes Stage-4 coupling / Ln cvRMSSD / within-subject
z-score / multi-horizon controls.

Writes verified JSON output strictly to analysis/out/results_wesad.json.
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import extract_features as ef
import ieee_taffc_eval as ev
import run_experiments as re
import run_followup_controls as rfc
import run_reviewer_controls as rrc


def evaluate_wesad_stage1() -> list[dict[str, Any]]:
    conds = ["wesad_stress_vs_baseline", "wesad_amusement_vs_baseline", "wesad_3class"]
    rows = []
    for cond in conds:
        t0 = time.time()
        print(f"--- [WESAD Stage 1] {cond} | ALON (True 15-fold LOSO, S=5) ---", flush=True)
        res = re.evaluate_cbat_condition(cond, "ALON", seeds=re.SEEDS)
        rows.append(res)
        print(
            f"  ({time.time()-t0:.1f}s) F1={res['metrics']['full']['macro_f1']:.4f}/"
            f"{res['metrics']['BPM']['macro_f1']:.4f}/{res['metrics']['noBPM']['macro_f1']:.4f} | "
            f"d_del={res['macro_f1_inference']['delta_del']:+.4f} CI={res['macro_f1_inference']['delta_del_ci95']} | "
            f"TOST p_boot={res['macro_f1_inference']['tost_boot_p']:.4f} ({res['macro_f1_inference']['tost_equivalent']})",
            flush=True,
        )
    return rows


def compute_unified_15cond_fdr(wesad_st1: list[dict[str, Any]]) -> list[dict[str, Any]]:
    st1_12 = json.loads((re.OUT_DIR / "results_all_conditions.json").read_text(encoding="utf-8"))
    combined = [dict(r) for r in st1_12] + [dict(r) for r in wesad_st1]
    p_adds = [float(r["macro_f1_inference"]["p_perm_add"]) for r in combined]
    q_adds = ev.benjamini_hochberg(p_adds)

    table = []
    for r, q_val in zip(combined, q_adds):
        ap = rrc.classify_apriori_regime(r, q_add_fdr=float(q_val), sesoi=0.03)
        ci90_lo, ci90_hi = r["macro_f1_inference"]["tost_ci90"]
        table.append({
            "condition": r["condition"],
            "p_perm_add": float(r["macro_f1_inference"]["p_perm_add"]),
            "q_fdr_add_15cond": round(float(q_val), 4),
            "delta_add": float(r["macro_f1_inference"]["delta_add"]),
            "delta_del": float(r["macro_f1_inference"]["delta_del"]),
            "tost_boot_p": float(r["macro_f1_inference"]["tost_boot_p"]),
            "tost_pass_002": bool((ci90_lo > -0.02) and (ci90_hi < 0.02)),
            "tost_pass_003": bool(r["macro_f1_inference"]["tost_equivalent"]),
            "tost_pass_005": bool((ci90_lo > -0.05) and (ci90_hi < 0.05)),
            **ap,
        })
    return table


def evaluate_wesad_stage2() -> list[dict[str, Any]]:
    models = ["Zero-R", "SVM-RBF", "RandomForest", "XGBoost", "CNN-BiLSTM", "MM-Transformer", "GMU", "ALON"]
    targets = ["wesad_stress_vs_baseline", "wesad_3class"]
    rows = []
    for cond in targets:
        for mname in models:
            t0 = time.time()
            res = re.evaluate_cbat_condition(cond, mname, seeds=re.SEEDS)
            res["apriori"] = rrc.classify_apriori_regime(res)
            rows.append(res)
            print(
                f"  [WESAD Stage 2] {cond} | {mname:14s} ({time.time()-t0:.1f}s) "
                f"F1={res['metrics']['full']['macro_f1']:.4f}/{res['metrics']['BPM']['macro_f1']:.4f}/{res['metrics']['noBPM']['macro_f1']:.4f} "
                f"d_del={res['macro_f1_inference']['delta_del']:+.4f} TOST={res['macro_f1_inference']['tost_boot_p']:.4f}",
                flush=True,
            )
    return rows


def evaluate_wesad_stage3() -> dict[str, Any]:
    variants = [
        ("ALON_Full", {"use_gat": True, "use_hsic": True, "use_adv": True}),
        ("ALON_wo_GATv2", {"use_gat": False, "use_hsic": True, "use_adv": True}),
        ("ALON_wo_HSIC", {"use_gat": True, "use_hsic": False, "use_adv": True}),
        ("ALON_wo_Adv", {"use_gat": True, "use_hsic": True, "use_adv": False}),
    ]
    ablation_rows = []
    interaction_rows = []
    for cond in ["wesad_stress_vs_baseline", "wesad_3class"]:
        stacks_by_var = {}
        f1s_by_var = {}
        cvals = None
        for vname, flags in variants:
            res = re.evaluate_cbat_condition(cond, "ALON", seeds=re.SEEDS, alon_flags=flags)
            res["ablation_variant"] = vname
            ablation_rows.append(res)
            cvals, st, f1s = rrc._collect_cm_stacks(cond, flags, re.SEEDS)
            stacks_by_var[vname] = st
            f1s_by_var[vname] = f1s
            print(f"  [WESAD Stage 3] {cond} | {vname}: F1={f1s}, d_del={res['macro_f1_inference']['delta_del']:+.4f}", flush=True)

        full_st = stacks_by_var["ALON_Full"]
        for vname, _ in variants[1:]:
            var_st = stacks_by_var[vname]
            ic = rrc.paired_interaction_contrast(
                full_st["full"], full_st["noBPM"],
                var_st["full"], var_st["noBPM"],
                cvals,
            )
            ic["condition"] = cond
            ic["variant"] = vname
            ic["variant_f1"] = f1s_by_var[vname]
            ic["full_f1"] = f1s_by_var["ALON_Full"]
            interaction_rows.append(ic)
    return {"ablations": ablation_rows, "paired_interactions": interaction_rows}


def evaluate_wesad_stage4() -> dict[str, Any]:
    conds = ["wesad_stress_vs_baseline", "wesad_amusement_vs_baseline", "wesad_3class"]
    r2_rows = re.run_hr_coupling_audit(conds)

    # Single-seed XGBoost Ln cvRMSSD sensitivity + multi-seed ALON/RF Ln cvRMSSD CBAT
    xgb_sens = []
    for cond in conds:
        d = np.load(ef.FEAT_DIR / f"{cond}.npz", allow_pickle=False)
        X_tab, y, subjects = d["X_tab"], d["y"], d["subjects"]
        n_classes = int(len(np.unique(y)))
        splits = re.get_splits(X_tab, y, subjects)
        for hrv_mode, use_cv in [("Ln_rMSSD+EDA", False), ("Ln_cvRMSSD+EDA", True)]:
            ys_t, ys_p = [], []
            for tr_i, te_i in splits:
                sc = StandardScaler()
                X_tr_sc = sc.fit_transform(X_tab[tr_i])
                X_te_sc = sc.transform(X_tab[te_i])
                X_tr_m = re.apply_hrv_only_mask_tab(X_tr_sc, use_cv_rmssd=use_cv)
                X_te_m = re.apply_hrv_only_mask_tab(X_te_sc, use_cv_rmssd=use_cv)
                cw = re._compute_class_weights(y[tr_i], n_classes)
                from xgboost import XGBClassifier
                clf = XGBClassifier(
                    n_estimators=100, max_depth=4, learning_rate=0.08, tree_method="hist",
                    subsample=0.85, colsample_bytree=0.85, random_state=42,
                    eval_metric="mlogloss" if n_classes > 2 else "logloss", n_jobs=-1,
                ).fit(X_tr_m, y[tr_i], sample_weight=cw[y[tr_i]])
                ys_t.append(y[te_i]); ys_p.append(clf.predict(X_te_m))
            m = ev.evaluate_predictions(np.concatenate(ys_t), np.concatenate(ys_p), np.arange(n_classes))
            xgb_sens.append({"condition": cond, "hrv_mode": hrv_mode, "macro_f1": round(float(m["macro_f1"]), 4), "qwk": round(float(m["qwk"]), 4)})

    # Multi-seed Ln cvRMSSD CBAT + TOST on ALON & RandomForest + within-subject z-score baseline control
    cvrmssd_multiseed = []
    subj_z_controls = []
    for cond in ["wesad_stress_vs_baseline", "wesad_3class"]:
        d = np.load(ef.FEAT_DIR / f"{cond}.npz", allow_pickle=False)
        X_seq, X_tab, y, subjects = d["X_seq"], d["X_tab"], d["y"], d["subjects"]

        X_seq_cv = X_seq.copy()
        mean_rr_s = np.maximum(60.0 / np.clip(X_seq_cv[:, :, 0], 35.0, 220.0), 0.2)
        cv_rmssd = np.exp(X_seq_cv[:, :, 1]) / (mean_rr_s ** 2)
        X_seq_cv[:, :, 1] = np.log(np.maximum(cv_rmssd, 0.5))

        X_tab_cv = X_tab.copy()
        X_tab_cv[:, 5] = X_tab_cv[:, 6]

        for mname in ["ALON", "RandomForest"]:
            res_cv = rfc.evaluate_cbat_arrays(f"{cond}_cvRMSSD", X_seq_cv, X_tab_cv, y, subjects, mname, seeds=re.SEEDS)
            res_cv["hrv_variant"] = "Ln_cvRMSSD"
            cvrmssd_multiseed.append(res_cv)

        Xs_z, Xt_z = rrc.within_subject_zscore(X_seq, X_tab, subjects)
        for mname in ["ALON", "RandomForest", "XGBoost"]:
            res_z = rfc.evaluate_cbat_arrays(f"{cond}_subj_z", Xs_z, Xt_z, y, subjects, mname, seeds=re.SEEDS)
            res_z["apriori"] = rrc.classify_apriori_regime(res_z)
            subj_z_controls.append(res_z)

    # Multi-horizon window sweep on wesad_stress_vs_baseline
    horizons = []
    for w_s, cname, sd_list in [
        (10, "wesad_stress_vs_baseline_w10", [42, 43, 44]),
        (20, "wesad_stress_vs_baseline_w20", [42, 43, 44]),
        (30, "wesad_stress_vs_baseline_w30", [42, 43, 44]),
        (60, "wesad_stress_vs_baseline", re.SEEDS),
    ]:
        res_w = re.evaluate_cbat_condition(cname, "ALON", seeds=sd_list)
        res_w["win_s"] = w_s
        horizons.append(res_w)

    return {
        "r2_coupling": r2_rows,
        "xgb_cvrmssd_sensitivity": xgb_sens,
        "multiseed_cvrmssd_cbat": cvrmssd_multiseed,
        "within_subject_zscore_controls": subj_z_controls,
        "window_horizon_sweep": horizons,
    }


def main() -> None:
    t0 = time.time()
    print(f"Running full WESAD CBAT Stage 1-4 evaluation on DEVICE={re.DEVICE}", flush=True)
    st1 = evaluate_wesad_stage1()
    fdr15 = compute_unified_15cond_fdr(st1)
    st2 = evaluate_wesad_stage2()
    st3 = evaluate_wesad_stage3()
    st4 = evaluate_wesad_stage4()

    out = {
        "elapsed_s": round(time.time() - t0, 2),
        "stage1_wesad": st1,
        "stage1_15cond_fdr_and_apriori": fdr15,
        "stage2_wesad": st2,
        "stage3_wesad": st3,
        "stage4_wesad": st4,
    }
    out_path = re.OUT_DIR / "results_wesad.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved WESAD benchmark results -> {out_path} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

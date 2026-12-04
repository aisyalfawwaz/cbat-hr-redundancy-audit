"""Audit v3: Complete leak-free 12-feature tabular CBAT re-evaluation & algebraic leakage audit.

Diagnoses and eliminates algebraic BPM reconstruction inside tabular `noBPM` ablation caused by
co-including Ln rMSSD (col 5) and Ln cvRMSSD (col 6), where:
    Ln rMSSD - Ln cvRMSSD = 2 * ln(mean_RR_s) = 2 * ln(60 / BPM).

Executes cleanly (zero writes to data/raw/ or frozen .npz caches):
  Part A: Algebraic leakage R^2 audit across 12 conditions (OLS, CV Linear, RF, exact algebraic formula, single-HRV)
  Part B: Full Stage-2 leak-free 12-feature (`Ln cvRMSSD`) re-run (5 targets x 3 tabular models) + 35-test BH-FDR
  Part C: Neural-parity 12-feature (`Ln rMSSD`-only) sensitivity across SMARTED & WESAD
  Part D: All affected Stage-4 controls (`Exam Subj-EDA`, `SMARTED` subgroups & `subj_z` + `GMU subj_z`,
          `WESAD` transductive `subj_z`, and `Control E` strictly causal 5-min WESAD calibration)

Writes verified output strictly to analysis/out/results_audit_v3_tabular.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))

import extract_features as ef  # noqa: E402
import ieee_taffc_eval as ev  # noqa: E402
import run_causal_and_power_audit as rca  # noqa: E402
import run_experiments as re  # noqa: E402
import run_reviewer_controls as rrc  # noqa: E402

COLS_CVRMSSD_12 = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12]
COLS_RMSSD_12 = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
TAB_MODELS = ["SVM-RBF", "RandomForest", "XGBoost"]


def eval_tab_12(
    cond_name: str,
    X_seq: np.ndarray,
    X_tab13: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    model_name: str,
    hrv_mode: str = "cvrmssd",
    seeds: list[int] = re.SEEDS,
    fold_transform=None,
) -> dict[str, Any]:
    """Run leak-free 12-feature tabular CBAT and tag exact feature provenance."""
    assert X_tab13.shape[1] == 13
    keep = COLS_CVRMSSD_12 if hrv_mode == "cvrmssd" else COLS_RMSSD_12
    X_tab12 = X_tab13[:, keep].copy()
    assert X_tab12.shape[1] == 12

    if fold_transform is None:
        res = rca.evaluate_cbat_with_fold_transform(
            cond_name, X_seq, X_tab12, y, subjects, model_name, seeds=seeds, fold_transform=None,
        )
    else:
        def _wrapped_ft(tr_i, te_i, s_tr, s_te):
            Xs_tr, Xs_te, Xt_tr, Xt_te = fold_transform(tr_i, te_i, s_tr, s_te)
            return Xs_tr, Xs_te, Xt_tr[:, keep], Xt_te[:, keep]

        res = rca.evaluate_cbat_with_fold_transform(
            cond_name, X_seq, X_tab12, y, subjects, model_name, seeds=seeds, fold_transform=_wrapped_ft,
        )

    # Also compute exact tabular noBPM masking L2 check on normalized 12-col features
    sc = StandardScaler().fit(X_tab12)
    x12_sc = sc.transform(X_tab12)
    tab_l2 = float(np.linalg.norm(re.apply_cbat_mask_tab(x12_sc, "full") - re.apply_cbat_mask_tab(x12_sc, "noBPM")))
    res["tab_hrv_mode"] = hrv_mode
    res["n_tab_features"] = 12
    res["diagnostics"]["mask_l2_tab"] = round(tab_l2, 2)
    assert tab_l2 > 1e-3, f"{cond_name}/{model_name}: zero tabular mask L2!"
    assert not any(np.isnan(list(res["metrics"]["full"].values()))), f"NaN in {cond_name}/{model_name}"
    return res


def run_part_a_algebraic_leakage_audit() -> list[dict[str, Any]]:
    """Quantify BPM reconstructibility across feature subsets (col5+col6 vs single-HRV)."""
    conds = [
        "smerdov_mental_load",
        "cepav_stress",
        "ceap360vr_arousal",
        "smarted_arousal_vs_rest",
        "exam_stress_stakes",
        "exam_stress_subj_eda",
        "drivedb_stress",
        "wesad_stress_vs_baseline",
        "wesad_amusement_vs_baseline",
        "wesad_3class",
        "wesad_stress_vs_baseline_causal_rest",
        "wesad_3class_causal_rest",
    ]
    rows = []
    for cname in conds:
        d = np.load(ef.FEAT_DIR / f"{cname}.npz", allow_pickle=False)
        X, y, s = d["X_tab"], d["y"], d["subjects"]
        bpm = X[:, 0]
        uniq_s = np.unique(s)
        splits = list(LeaveOneGroupOut().split(X, y, s)) if len(uniq_s) <= 18 else list(StratifiedGroupKFold(n_splits=5).split(X, y, s))

        # Exact closed-form algebraic reconstruction R^2
        diff = X[:, 5] - X[:, 6]
        bpm_alg = 60.0 / np.exp(np.clip(diff / 2.0, -5.0, 5.0))
        r2_exact = float(r2_score(bpm, bpm_alg))

        # In-sample OLS [Ln rMSSD, Ln cvRMSSD]
        ols = LinearRegression().fit(X[:, [5, 6]], bpm)
        r2_ols_56 = float(r2_score(bpm, ols.predict(X[:, [5, 6]])))

        def _cv_r2(cols: list[int], mdl_fn, scale: bool = False) -> float:
            yt, yp = [], []
            for tr, te in splits:
                Xtr, Xte = X[tr][:, cols], X[te][:, cols]
                if scale:
                    sc = StandardScaler()
                    Xtr = sc.fit_transform(Xtr)
                    Xte = sc.transform(Xte)
                m = mdl_fn().fit(Xtr, bpm[tr])
                yt.append(bpm[te])
                yp.append(m.predict(Xte))
            return float(r2_score(np.concatenate(yt), np.concatenate(yp)))

        rows.append({
            "condition": cname,
            "n_windows": int(len(y)),
            "n_subjects": int(len(uniq_s)),
            "ols_r2_56": round(r2_ols_56, 4),
            "cv_lin_r2_56": round(_cv_r2([5, 6], lambda: LinearRegression()), 4),
            "cv_rf_r2_56": round(_cv_r2([5, 6], lambda: RandomForestRegressor(50, max_depth=8, random_state=42, n_jobs=-1)), 4),
            "exact_alg_r2": round(r2_exact, 4),
            "cv_lin_r2_col5_rmssd": round(_cv_r2([5], lambda: LinearRegression()), 4),
            "cv_lin_r2_col6_cvrmssd": round(_cv_r2([6], lambda: LinearRegression()), 4),
            "cv_rf_r2_leaked13_noBPM": round(_cv_r2([5, 6, 7, 8, 9, 10, 11, 12], lambda: RandomForestRegressor(50, max_depth=8, random_state=42, n_jobs=-1), scale=True), 4),
            "cv_rf_r2_clean12_noBPM": round(_cv_r2([6, 7, 8, 9, 10, 11, 12], lambda: RandomForestRegressor(50, max_depth=8, random_state=42, n_jobs=-1), scale=True), 4),
            "cv_lin_r2_clean12_noBPM": round(_cv_r2([6, 7, 8, 9, 10, 11, 12], lambda: Ridge(alpha=1.0), scale=True), 4),
        })
    return rows


def run_part_b_stage2_and_fdr35() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Re-run all 15 Stage-2 tabular runs cleanly and recompute unified 35-test BH-FDR."""
    targets = [
        "smerdov_mental_load",
        "ceap360vr_arousal",
        "smarted_arousal_vs_rest",
        "wesad_stress_vs_baseline",
        "wesad_3class",
    ]
    tab_rows = []
    for cond in targets:
        d = np.load(ef.FEAT_DIR / f"{cond}.npz", allow_pickle=False)
        for mname in TAB_MODELS:
            t0 = time.time()
            res = eval_tab_12(cond, d["X_seq"], d["X_tab"], d["y"], d["subjects"], mname, hrv_mode="cvrmssd", seeds=re.SEEDS)
            res["apriori_v2"] = rca.classify_apriori_regime_v2(res)
            tab_rows.append(res)
            print(
                f"  [Part B | {cond:25s} | {mname:12s}] ({time.time()-t0:.1f}s) "
                f"F1={res['metrics']['full']['macro_f1']:.4f}/{res['metrics']['BPM']['macro_f1']:.4f}/{res['metrics']['noBPM']['macro_f1']:.4f} "
                f"d_del={res['macro_f1_inference']['delta_del']:+.4f} TOST={res['macro_f1_inference']['tost_boot_p']:.4f} "
                f"Unadj={res['apriori_v2']['apriori_regime']}",
                flush=True,
            )

    # Combine with 20 unaffected neural sequence rows
    base_12 = json.loads((re.OUT_DIR / "results_baselines.json").read_text(encoding="utf-8"))
    rw = json.loads((re.OUT_DIR / "results_wesad.json").read_text(encoding="utf-8"))
    neural_models = {"ALON", "GMU", "CNN-BiLSTM", "MM-Transformer"}
    neural_20 = [
        r for r in (base_12 + rw["stage2_wesad"])
        if r.get("model") in neural_models and r.get("condition") in targets
    ]
    assert len(neural_20) == 20, f"Expected 20 neural rows, got {len(neural_20)}"
    assert len(tab_rows) == 15, f"Expected 15 tabular rows, got {len(tab_rows)}"

    # Canonical Stage-2 ordering (by target order, then model order)
    model_order = {"SVM-RBF": 0, "RandomForest": 1, "XGBoost": 2, "CNN-BiLSTM": 3, "MM-Transformer": 4, "GMU": 5, "ALON": 6}
    t_idx = {c: i for i, c in enumerate(targets)}
    combined_35 = sorted(tab_rows + neural_20, key=lambda r: (t_idx[r["condition"]], model_order[r["model"]]))
    assert len(combined_35) == 35

    p_adds = [float(r["macro_f1_inference"]["p_perm_add"]) for r in combined_35]
    p_tosts = [float(r["macro_f1_inference"]["tost_boot_p"]) for r in combined_35]
    q_adds = ev.benjamini_hochberg(p_adds)
    q_tosts = ev.benjamini_hochberg(p_tosts)

    fdr35 = []
    for r, qa, qt in zip(combined_35, q_adds, q_tosts):
        ap_un = rca.classify_apriori_regime_v2(r, sesoi=0.03)
        ap_adj = rca.classify_apriori_regime_v2(r, q_add_fdr=float(qa), tost_p_adj=float(qt), sesoi=0.03)
        inf = r["macro_f1_inference"]
        fdr35.append({
            "condition": r["condition"],
            "model": r["model"],
            "is_tabular": r["model"] in set(TAB_MODELS),
            "n_seeds": int(r.get("n_seeds", 1)),
            "delta_add": float(inf["delta_add"]),
            "p_perm_add": float(inf["p_perm_add"]),
            "q_add_35": round(float(qa), 4),
            "delta_del": float(inf["delta_del"]),
            "p_perm_del": float(inf["p_perm_del"]),
            "tost_boot_p": float(inf["tost_boot_p"]),
            "q_tost_35": round(float(qt), 4),
            "regime_unadjusted": ap_un["apriori_regime"],
            "regime_fdr35": ap_adj["apriori_regime"],
        })
    return tab_rows, fdr35


def run_part_c_rmssd_parity_sensitivity() -> list[dict[str, Any]]:
    """Run single-HRV Ln rMSSD-only 12-feature neural-parity sensitivity across SMARTED & WESAD."""
    out = []
    for cond in ["smarted_arousal_vs_rest", "wesad_stress_vs_baseline", "wesad_3class"]:
        d = np.load(ef.FEAT_DIR / f"{cond}.npz", allow_pickle=False)
        for mname in TAB_MODELS:
            t0 = time.time()
            res = eval_tab_12(f"{cond}_rmssd12", d["X_seq"], d["X_tab"], d["y"], d["subjects"], mname, hrv_mode="rmssd", seeds=re.SEEDS)
            res["apriori_v2"] = rca.classify_apriori_regime_v2(res)
            out.append(res)
            print(
                f"  [Part C | {cond:25s} | {mname:12s}] ({time.time()-t0:.1f}s) "
                f"F1={res['metrics']['full']['macro_f1']:.4f}/{res['metrics']['BPM']['macro_f1']:.4f}/{res['metrics']['noBPM']['macro_f1']:.4f} "
                f"d_del={res['macro_f1_inference']['delta_del']:+.4f} TOST={res['macro_f1_inference']['tost_boot_p']:.4f}",
                flush=True,
            )
    return out


def run_part_d_stage4_controls() -> dict[str, Any]:
    """Re-run all tabular Stage-4 controls + GMU on smarted_all_subj_z + Control E causal WESAD."""
    # 1. Control A: Exam Stress cross-session EDA (RF, XGB)
    d_ex = np.load(ef.FEAT_DIR / "exam_stress_subj_eda.npz", allow_pickle=False)
    ctrl_a_tab = []
    for mname in ["RandomForest", "XGBoost"]:
        res = eval_tab_12("exam_stress_subj_eda", d_ex["X_seq"], d_ex["X_tab"], d_ex["y"], d_ex["subjects"], mname, seeds=re.SEEDS)
        res["apriori_v2"] = rca.classify_apriori_regime_v2(res)
        ctrl_a_tab.append(res)
        print(f"  [Control A | {mname}] F1={res['metrics']['full']['macro_f1']:.4f}/{res['metrics']['BPM']['macro_f1']:.4f}/{res['metrics']['noBPM']['macro_f1']:.4f} d_del={res['macro_f1_inference']['delta_del']:+.4f} Reg={res['apriori_v2']['apriori_regime']}", flush=True)

    # 2. Control B: SMARTED subgroups (Raw LOSO) & within-subject z-score (+ GMU sequence check)
    d_sm = np.load(ef.FEAT_DIR / "smarted_arousal_vs_rest.npz", allow_pickle=False)
    Xs_sm, Xt_sm, y_sm, sub_sm = d_sm["X_seq"], d_sm["X_tab"], d_sm["y"], d_sm["subjects"]
    is_pwpd = np.array([str(s).startswith("PwPD_") for s in sub_sm])

    smarted_subgroups_tab = []
    for sg_name, mask in [("smarted_healthy_only", ~is_pwpd), ("smarted_pwpd_only", is_pwpd)]:
        for mname in ["RandomForest", "XGBoost"]:
            res = eval_tab_12(sg_name, Xs_sm[mask], Xt_sm[mask], y_sm[mask], sub_sm[mask], mname, seeds=re.SEEDS)
            res["apriori_v2"] = rca.classify_apriori_regime_v2(res)
            smarted_subgroups_tab.append(res)
            print(f"  [Control B | {sg_name} | {mname}] F1={res['metrics']['full']['macro_f1']:.4f}/{res['metrics']['BPM']['macro_f1']:.4f}/{res['metrics']['noBPM']['macro_f1']:.4f} TOST={res['macro_f1_inference']['tost_boot_p']:.4f}", flush=True)

    Xs_sm_z, Xt_sm_z = rrc.within_subject_zscore(Xs_sm, Xt_sm, sub_sm)
    smarted_subjz = []
    for cond_name, mask in [
        ("smarted_all_subj_z", np.ones(len(y_sm), dtype=bool)),
        ("smarted_healthy_subj_z", ~is_pwpd),
        ("smarted_pwpd_subj_z", is_pwpd),
    ]:
        models_here = ["RandomForest", "XGBoost", "GMU"] if cond_name == "smarted_all_subj_z" else ["RandomForest", "XGBoost"]
        for mname in models_here:
            if mname == "GMU":
                res = rca.evaluate_cbat_with_fold_transform(cond_name, Xs_sm_z[mask], Xt_sm_z[mask][:, COLS_CVRMSSD_12], y_sm[mask], sub_sm[mask], "GMU", seeds=re.SEEDS)
            else:
                res = eval_tab_12(cond_name, Xs_sm_z[mask], Xt_sm_z[mask], y_sm[mask], sub_sm[mask], mname, seeds=re.SEEDS)
            res["apriori_v2"] = rca.classify_apriori_regime_v2(res)
            smarted_subjz.append(res)
            print(f"  [Control B | {cond_name} | {mname}] F1={res['metrics']['full']['macro_f1']:.4f}/{res['metrics']['BPM']['macro_f1']:.4f}/{res['metrics']['noBPM']['macro_f1']:.4f} TOST={res['macro_f1_inference']['tost_boot_p']:.4f} Reg={res['apriori_v2']['apriori_regime']}", flush=True)

    # 3. WESAD Transductive subj_z (RF, XGB, SVM-RBF)
    wesad_subjz_tab = []
    for base_cond in ["wesad_stress_vs_baseline", "wesad_3class"]:
        dw = np.load(ef.FEAT_DIR / f"{base_cond}.npz", allow_pickle=False)
        Xs_wz, Xt_wz = rrc.within_subject_zscore(dw["X_seq"], dw["X_tab"], dw["subjects"])
        for mname in ["RandomForest", "XGBoost", "SVM-RBF"]:
            res = eval_tab_12(f"{base_cond}_subj_z", Xs_wz, Xt_wz, dw["y"], dw["subjects"], mname, seeds=re.SEEDS)
            res["apriori_v2"] = rca.classify_apriori_regime_v2(res)
            wesad_subjz_tab.append(res)
            print(f"  [WESAD subj_z | {base_cond} | {mname}] F1={res['metrics']['full']['macro_f1']:.4f}/{res['metrics']['BPM']['macro_f1']:.4f}/{res['metrics']['noBPM']['macro_f1']:.4f} d_del={res['macro_f1_inference']['delta_del']:+.4f} TOST={res['macro_f1_inference']['tost_boot_p']:.4f} Reg={res['apriori_v2']['apriori_regime']}", flush=True)

    # 4. Control E: Strictly Causal 5-Min Resting-Baseline WESAD Calibration (RF, XGB, SVM-RBF)
    datasets, cal_bundle = rca.extract_wesad_causal_baseline_datasets(cal_dur_s=300.0)
    cal_stats = cal_bundle["cal_stats"]

    centered = {}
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

    causal_center_tab = []
    for key, cname in [("stress", "wesad_stress_causal_rest_center"), ("3class", "wesad_3class_causal_rest_center")]:
        Xs_c, Xt_c, y, subj = centered[key]
        for mname in ["RandomForest", "XGBoost", "SVM-RBF"]:
            res = eval_tab_12(cname, Xs_c, Xt_c, y, subj, mname, seeds=re.SEEDS)
            res["apriori_v2"] = rca.classify_apriori_regime_v2(res)
            causal_center_tab.append(res)
            print(f"  [Control E1 | {cname} | {mname}] F1={res['metrics']['full']['macro_f1']:.4f}/{res['metrics']['BPM']['macro_f1']:.4f}/{res['metrics']['noBPM']['macro_f1']:.4f} d_del={res['macro_f1_inference']['delta_del']:+.4f} Reg={res['apriori_v2']['apriori_regime']}", flush=True)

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
            Xs_tr[m] /= sd_s[None, :, :]
            Xt_tr[m] /= sd_t[None, :]
        for u_s in np.unique(s_te):
            m = s_te == u_s
            sd_s = np.maximum(cal_stats[str(u_s)]["sd_seq"], np.maximum(0.5 * sig_tr_seq, 1e-4))
            sd_t = np.maximum(cal_stats[str(u_s)]["sd_tab"], np.maximum(0.5 * sig_tr_tab, 1e-4))
            Xs_te[m] /= sd_s[None, :, :]
            Xt_te[m] /= sd_t[None, :]
        return Xs_tr.astype(np.float32), Xs_te.astype(np.float32), Xt_tr.astype(np.float32), Xt_te.astype(np.float32)

    causal_z_tab = []
    for mname in ["RandomForest", "XGBoost", "SVM-RBF"]:
        res = eval_tab_12("wesad_stress_causal_rest_z", Xs_c, Xt_c, y, subj, mname, seeds=re.SEEDS, fold_transform=_causal_z_fold_transform)
        res["apriori_v2"] = rca.classify_apriori_regime_v2(res)
        causal_z_tab.append(res)
        print(f"  [Control E2 | causal_rest_z | {mname}] F1={res['metrics']['full']['macro_f1']:.4f}/{res['metrics']['BPM']['macro_f1']:.4f}/{res['metrics']['noBPM']['macro_f1']:.4f} d_del={res['macro_f1_inference']['delta_del']:+.4f} TOST={res['macro_f1_inference']['tost_boot_p']:.4f} Reg={res['apriori_v2']['apriori_regime']}", flush=True)

    return {
        "exam_stress_subj_eda_tab": ctrl_a_tab,
        "smarted_subgroups_raw_tab": smarted_subgroups_tab,
        "smarted_subj_z": smarted_subjz,
        "wesad_transductive_subj_z_tab": wesad_subjz_tab,
        "wesad_causal_rest_center_tab": causal_center_tab,
        "wesad_causal_rest_z_tab": causal_z_tab,
    }


def main() -> None:
    t0 = time.time()
    print(f"Running Audit v3 Leak-Free Tabular Suite on DEVICE={re.DEVICE}", flush=True)
    alg_audit = run_part_a_algebraic_leakage_audit()
    st2_tab, st2_fdr35 = run_part_b_stage2_and_fdr35()
    st2_rmssd = run_part_c_rmssd_parity_sensitivity()
    st4_ctrls = run_part_d_stage4_controls()

    out = {
        "elapsed_s": round(time.time() - t0, 2),
        "algebraic_leakage_audit": alg_audit,
        "stage2_tabular_cvrmssd12": st2_tab,
        "stage2_multiplicity_35_v3": st2_fdr35,
        "stage2_rmssd_parity_sensitivity": st2_rmssd,
        "stage4_controls_leakfree": st4_ctrls,
    }
    p_out = re.OUT_DIR / "results_audit_v3_tabular.json"
    p_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved Audit v3 Leak-Free Tabular results -> {p_out} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

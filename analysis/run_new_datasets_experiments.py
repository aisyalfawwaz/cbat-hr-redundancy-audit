"""Unified GPU/CPU CBAT Stages 1-4 evaluation for CASE, EmoWear, and SWELL-KW.

Strictly preserves existing 7-dataset frozen JSONs and .npz archives.
Uses leak-free 12-feature (Ln cvRMSSD) tabular vectors via run_tabular_leakfree_audit.eval_tab_12,
symmetric a-priori Disc(full)/Disc(BPM) 6-regime classification via run_causal_and_power_audit.classify_apriori_regime_v3,
and unified 22-condition Stage-1 & 56-test Stage-2 BH-FDR multiplicity adjustments.

Writes verified outputs to:
  - analysis/out/results_10datasets.json
  - analysis/out/results_regime_v4_10ds.json
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))

import extract_features as ef  # noqa: E402
import ieee_taffc_eval as ev  # noqa: E402
import run_causal_and_power_audit as rca  # noqa: E402
import run_experiments as re  # noqa: E402
import run_reviewer_controls as rrc  # noqa: E402
import run_tabular_leakfree_audit as rtla  # noqa: E402

OUT_DIR = ROOT / "analysis" / "out"


def _summarize_v3(row: dict[str, Any], q_add: float | None = None, q_tost: float | None = None) -> dict[str, Any]:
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


def _short(reg: str) -> str:
    return reg.split(" (")[0]


def run_stage1_new_7() -> list[dict[str, Any]]:
    specs = [
        ("case_high_arousal_vs_relaxed", re.SEEDS),
        ("case_arousal", re.SEEDS),
        ("case_valence", re.SEEDS[:3]),
        ("emowear_arousal", re.SEEDS),
        ("emowear_valence", re.SEEDS[:3]),
        ("swell_stress_vs_neutral", re.SEEDS),
        ("swell_3class", re.SEEDS[:3]),
    ]
    rows = []
    for cond, seeds in specs:
        t0 = time.time()
        print(f"--- [Stage 1 New] {cond} | ALON (S={len(seeds)}) ---", flush=True)
        res = re.evaluate_cbat_condition(cond, "ALON", seeds=seeds)
        rows.append(res)
        s = _summarize_v3(res)
        print(
            f"  ({time.time()-t0:.1f}s) F1={s['f1_full']:.4f}/{s['f1_bpm']:.4f}/{s['f1_nobpm']:.4f} "
            f"d_add={s['delta_add']:+.4f} d_del={s['delta_del']:+.4f} TOST={s['tost_boot_p']:.4f} -> {s['regime_v3']}",
            flush=True,
        )
    return rows


def run_stage2_new_3targets(st1_new: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Select best discriminative CASE arousal target (prefer case_high_arousal_vs_relaxed if >= case_arousal or both close)
    by_c = {r["condition"]: r for r in st1_new}
    f1_har = float(by_c["case_high_arousal_vs_relaxed"]["metrics"]["full"]["macro_f1"])
    f1_ca = float(by_c["case_arousal"]["metrics"]["full"]["macro_f1"])
    case_target = "case_high_arousal_vs_relaxed" if f1_har >= f1_ca - 0.01 else "case_arousal"
    targets = [case_target, "emowear_arousal", "swell_stress_vs_neutral"]
    print(f"\n--- [Stage 2 New] Targets={targets} (12-feat leak-free tabular + neural) ---", flush=True)

    rows = []
    models = ["Zero-R", "SVM-RBF", "RandomForest", "XGBoost", "CNN-BiLSTM", "MM-Transformer", "GMU", "ALON"]
    for cond in targets:
        d = np.load(ef.FEAT_DIR / f"{cond}.npz", allow_pickle=False)
        Xs, Xt13, y, subj = d["X_seq"], d["X_tab"], d["y"], d["subjects"]
        for mname in models:
            t0 = time.time()
            if mname == "ALON" and cond in by_c and int(by_c[cond]["n_seeds"]) == len(re.SEEDS):
                res = dict(by_c[cond])
            elif mname in rtla.TAB_MODELS:
                seeds_m = [42] if mname == "SVM-RBF" else re.SEEDS
                res = rtla.eval_tab_12(cond, Xs, Xt13, y, subj, mname, hrv_mode="cvrmssd", seeds=seeds_m)
            elif mname == "Zero-R":
                res = re.evaluate_cbat_condition(cond, mname, seeds=[42])
            else:
                res = re.evaluate_cbat_condition(cond, mname, seeds=re.SEEDS)
            rows.append(res)
            inf = res["macro_f1_inference"]
            print(
                f"  [S2] {cond} | {mname:14s} ({time.time()-t0:.1f}s) "
                f"F1={res['metrics']['full']['macro_f1']:.4f}/{res['metrics']['BPM']['macro_f1']:.4f}/{res['metrics']['noBPM']['macro_f1']:.4f} "
                f"d_del={inf['delta_del']:+.4f} TOST={inf['tost_boot_p']:.4f}",
                flush=True,
            )
    return rows


def run_stage3_new(targets: list[str]) -> dict[str, Any]:
    variants = [
        ("ALON_Full", {"use_gat": True, "use_hsic": True, "use_adv": True}),
        ("ALON_wo_GATv2", {"use_gat": False, "use_hsic": True, "use_adv": True}),
        ("ALON_wo_HSIC", {"use_gat": True, "use_hsic": False, "use_adv": True}),
        ("ALON_wo_Adv", {"use_gat": True, "use_hsic": True, "use_adv": False}),
    ]
    abl_rows, int_rows = [], []
    for cond in targets:
        stacks_by_v = {}
        cvals = None
        for vname, flags in variants:
            res = re.evaluate_cbat_condition(cond, "ALON", seeds=re.SEEDS[:3], alon_flags=flags)
            res["ablation_variant"] = vname
            abl_rows.append(res)
            cvals, st, f1s = rrc._collect_cm_stacks(cond, flags, re.SEEDS[:3])
            stacks_by_v[vname] = st
            print(f"  [S3] {cond} | {vname:13s}: F1={f1s}, d_del={res['macro_f1_inference']['delta_del']:+.4f}", flush=True)
        full_st = stacks_by_v["ALON_Full"]
        for vname, _ in variants[1:]:
            vst = stacks_by_v[vname]
            ic = rrc.paired_interaction_contrast(full_st["full"], full_st["noBPM"], vst["full"], vst["noBPM"], cvals)
            ic["condition"] = cond
            ic["variant_removed"] = vname
            int_rows.append(ic)
            print(f"    Interaction {cond} Full vs {vname}: dd_del={ic['diff_in_delta_del']:+.4f} (p={ic['p_perm_diff_in_delta_del']:.4f}), dF1={ic['diff_f1_full']:+.4f} (p={ic['p_perm_diff_f1_full']:.4f})", flush=True)
    return {"ablation_runs": abl_rows, "interaction_contrasts": int_rows}


def run_stage4_new(case_target: str) -> dict[str, Any]:
    base_json = json.loads((ef.FEAT_DIR / "new_causal_baselines.json").read_text(encoding="utf-8"))

    # 1. Pitfall #1 (Forward Ridge R^2(BPM | HRV, EDA) matching run_experiments.py)
    #    & Pitfall #2 (Unified algebraic leakage matching run_tabular_leakfree_audit.py)
    from sklearn.ensemble import RandomForestRegressor

    new_conds = ["case_high_arousal_vs_relaxed", "emowear_arousal", "emowear_arousal_wrist_ppg", "swell_stress_vs_neutral"]
    fwd_rows = re.run_hr_coupling_audit(new_conds)
    fwd_map = {(r["condition"], r["features"]): r["cv_r2_bpm"] for r in fwd_rows}

    coupling_rows = []
    for cname in new_conds:
        d = np.load(ef.FEAT_DIR / f"{cname}.npz", allow_pickle=False)
        X, y, s = d["X_tab"], d["y"], d["subjects"]
        bpm = X[:, 0]
        splits = list(StratifiedGroupKFold(n_splits=5).split(X, y, s))

        # Auxiliary reverse diagnostic: Ridge R^2(HR -> Ln rMSSD) vs R^2(HR -> Ln cvRMSSD)
        p1 = {}
        for lbl, col_t in [("ln_rmssd", 5), ("ln_cvrmssd", 6)]:
            tgt = X[:, col_t]
            preds = np.zeros(len(tgt), dtype=np.float64)
            for tr, te in splits:
                sc = StandardScaler()
                m = Ridge(alpha=1.0).fit(sc.fit_transform(X[tr][:, [0, 1, 2]]), tgt[tr])
                preds[te] = m.predict(sc.transform(X[te][:, [0, 1, 2]]))
            p1[lbl] = round(float(r2_score(tgt, preds)), 4)

        # Canonical Pitfall #2 algebraic leakage audit (exact parity with run_tabular_leakfree_audit.py)
        diff = X[:, 5] - X[:, 6]
        bpm_alg = 60.0 / np.exp(np.clip(diff / 2.0, -5.0, 5.0))
        r2_alg = float(r2_score(bpm, bpm_alg))
        r2_ols_56 = float(r2_score(bpm, LinearRegression().fit(X[:, [5, 6]], bpm).predict(X[:, [5, 6]])))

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

        cv_lin_56 = _cv_r2([5, 6], lambda: LinearRegression())
        cv_rf_56 = _cv_r2([5, 6], lambda: RandomForestRegressor(50, max_depth=8, random_state=42, n_jobs=-1))
        cv_lin_c5 = _cv_r2([5], lambda: LinearRegression())
        cv_lin_c6 = _cv_r2([6], lambda: LinearRegression())
        cv_rf_13 = _cv_r2([5, 6, 7, 8, 9, 10, 11, 12], lambda: RandomForestRegressor(50, max_depth=8, random_state=42, n_jobs=-1), scale=True)
        cv_rf_12 = _cv_r2([6, 7, 8, 9, 10, 11, 12], lambda: RandomForestRegressor(50, max_depth=8, random_state=42, n_jobs=-1), scale=True)
        cv_lin_12 = _cv_r2([6, 7, 8, 9, 10, 11, 12], lambda: Ridge(alpha=1.0), scale=True)

        fwd_rmssd = fwd_map[(cname, "Ln_rMSSD+EDA")]
        fwd_cvrmssd = fwd_map[(cname, "Ln_cvRMSSD+EDA")]

        coupling_rows.append({
            "condition": cname,
            "n_samples": int(len(y)),
            "n_subjects": int(len(np.unique(s))),
            "cv_r2_bpm_ln_rmssd_eda": fwd_rmssd,
            "cv_r2_bpm_ln_cvrmssd_eda": fwd_cvrmssd,
            "ols_r2_56": round(r2_ols_56, 4),
            "cv_lin_r2_56": round(cv_lin_56, 4),
            "cv_rf_r2_56": round(cv_rf_56, 4),
            "r2_algebraic_exact_5_6": round(r2_alg, 4),
            "r2_cv_linear_5_6": round(cv_lin_56, 4),
            "cv_lin_r2_col5_rmssd": round(cv_lin_c5, 4),
            "cv_lin_r2_col6_cvrmssd": round(cv_lin_c6, 4),
            "r2_cv_linear_cvrmssd_only": round(cv_lin_c6, 4),
            "cv_rf_r2_leaked13_noBPM": round(cv_rf_13, 4),
            "cv_rf_r2_clean12_noBPM": round(cv_rf_12, 4),
            "cv_lin_r2_clean12_noBPM": round(cv_lin_12, 4),
            "r2_hr_to_ln_rmssd": p1["ln_rmssd"],
            "r2_hr_to_ln_cvrmssd": p1["ln_cvrmssd"],
        })
        print(f"  [P1/P2] {cname}: BPM|HRV+EDA={fwd_rmssd:+.4f} -> {fwd_cvrmssd:+.4f} | AlgR2={r2_alg:.4f} | Clean12Lin={cv_lin_12:+.4f}", flush=True)

    # 2. Pitfall #3: CASE per-clip EDA vs subject-level prescaled EDA
    perclip_rows = []
    d_pc = np.load(ef.FEAT_DIR / "case_har_perclip_eda.npz", allow_pickle=False)
    for mname in ["ALON", "RandomForest", "XGBoost"]:
        if mname in rtla.TAB_MODELS:
            r = rtla.eval_tab_12("case_har_perclip_eda", d_pc["X_seq"], d_pc["X_tab"], d_pc["y"], d_pc["subjects"], mname, seeds=re.SEEDS)
        else:
            r = re.evaluate_cbat_condition("case_har_perclip_eda", mname, seeds=re.SEEDS)
        perclip_rows.append(r)

    # 3. Pitfall #4a: Within-subject subj_z + Strictly Causal Resting-Baseline Centering across CASE, EmoWear, SWELL-KW
    def _apply_causal_rest_center(Xs: np.ndarray, Xt: np.ndarray, y: np.ndarray, subj: np.ndarray, bdict: dict[str, dict[str, float]]):
        keep = np.array([str(u) in bdict for u in subj], dtype=bool)
        Xs_k = Xs[keep].copy().astype(np.float64)
        Xt_k = Xt[keep].copy().astype(np.float64)
        y_k = y[keep].copy()
        s_k = subj[keep].copy()
        for sid in np.unique(s_k):
            m = s_k == sid
            b = bdict[str(sid)]
            mu_bpm = b["bpm_mean"]
            mu_rm = b["ln_rmssd"]
            mu_cv = b["ln_cv_rmssd"]
            mu_ph = b.get("phasic_mean", 0.0)
            mu_tn = b["tonic_mean"]
            Xs_k[m, :, 0] -= mu_bpm
            Xs_k[m, :, 1] -= mu_rm
            Xs_k[m, :, 2] -= mu_ph
            Xs_k[m, :, 3] -= mu_tn
            Xt_k[m, 0] -= mu_bpm
            Xt_k[m, 3] -= mu_bpm
            Xt_k[m, 4] -= mu_bpm
            Xt_k[m, 5] -= mu_rm
            Xt_k[m, 6] -= mu_cv
            Xt_k[m, 8] -= mu_ph
            Xt_k[m, 10] -= mu_ph
            Xt_k[m, 12] -= mu_tn
        return Xs_k.astype(np.float32), Xt_k.astype(np.float32), y_k, s_k

    cal_rows = []
    cal_specs = [
        (case_target, base_json["case"], ["ALON", "GMU", "RandomForest", "XGBoost"]),
        ("emowear_arousal", base_json["emowear"], ["ALON", "GMU", "RandomForest", "XGBoost"]),
        ("swell_stress_vs_neutral", base_json["swell"], ["ALON", "GMU", "RandomForest", "XGBoost", "SVM-RBF"]),
    ]
    for cond, bdict, mlist in cal_specs:
        d = np.load(ef.FEAT_DIR / f"{cond}.npz", allow_pickle=False)
        # (a) Causal Rest Center
        Xsc, Xtc, yc, sc_subj = _apply_causal_rest_center(d["X_seq"], d["X_tab"], d["y"], d["subjects"], bdict)
        # (b) Transductive subj_z
        Xsz, Xtz = rrc.within_subject_zscore(d["X_seq"], d["X_tab"], d["subjects"])
        for tag, arrs in [(f"{cond}_causal_rest", (Xsc, Xtc, yc, sc_subj)), (f"{cond}_subj_z", (Xsz, Xtz, d["y"], d["subjects"]))]:
            Xa, Xta, ya, sa = arrs
            for mname in mlist:
                seeds_u = [42] if mname == "SVM-RBF" else re.SEEDS[:3]
                if mname in rtla.TAB_MODELS:
                    r = rtla.eval_tab_12(tag, Xa, Xta, ya, sa, mname, seeds=seeds_u)
                else:
                    r = rca.evaluate_cbat_with_fold_transform(tag, Xa, Xta, ya, sa, mname, seeds=seeds_u)
                cal_rows.append(r)
                s = _summarize_v3(r)
                print(f"  [Calib] {tag:34s} | {mname:12s}: F1={s['f1_full']:.4f}/{s['f1_bpm']:.4f}/{s['f1_nobpm']:.4f} d_del={s['delta_del']:+.4f} -> {s['regime_v3']}", flush=True)

    # 4. Pitfall #4b: EmoWear Wrist PPG CBAT comparison (chest ECG vs wrist PPG on identical N=47)
    wrist_rows = []
    dw = np.load(ef.FEAT_DIR / "emowear_arousal_wrist_ppg.npz", allow_pickle=False)
    for mname in ["ALON", "GMU", "RandomForest", "XGBoost"]:
        if mname in rtla.TAB_MODELS:
            r = rtla.eval_tab_12("emowear_arousal_wrist_ppg", dw["X_seq"], dw["X_tab"], dw["y"], dw["subjects"], mname, seeds=re.SEEDS[:3])
        else:
            r = re.evaluate_cbat_condition("emowear_arousal_wrist_ppg", mname, seeds=re.SEEDS[:3])
        wrist_rows.append(r)
        s = _summarize_v3(r)
        print(f"  [Wrist-PPG] emowear_arousal_wrist_ppg | {mname:12s}: F1={s['f1_full']:.4f}/{s['f1_bpm']:.4f}/{s['f1_nobpm']:.4f} d_del={s['delta_del']:+.4f} -> {s['regime_v3']}", flush=True)

    return {
        "coupling_and_algebraic_audit": coupling_rows,
        "case_perclip_eda": perclip_rows,
        "calibration_controls": cal_rows,
        "emowear_wrist_ppg": wrist_rows,
    }


def main() -> None:
    t0 = time.time()
    print(f"Running 3-dataset GPU/CPU CBAT suite on DEVICE={re.DEVICE}", flush=True)

    ckpt_path = OUT_DIR / "_ckpt_10datasets.json"
    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {}

    if "st1_new" not in ckpt:
        ckpt["st1_new"] = run_stage1_new_7()
        ckpt_path.write_text(json.dumps(ckpt, indent=2), encoding="utf-8")
    st1_new = ckpt["st1_new"]

    if "st2_new" not in ckpt:
        ckpt["st2_new"] = run_stage2_new_3targets(st1_new)
        ckpt_path.write_text(json.dumps(ckpt, indent=2), encoding="utf-8")
    st2_new = ckpt["st2_new"]
    case_target = st2_new[0]["condition"]

    # Choose 2 discriminative new targets for Stage 3 (CASE discrete arousal & CASE valence)
    s3_targets = [case_target, "case_valence"]
    if "st3_new" not in ckpt:
        ckpt["st3_new"] = run_stage3_new(s3_targets)
        ckpt_path.write_text(json.dumps(ckpt, indent=2), encoding="utf-8")
    st3_new = ckpt["st3_new"]

    st4_new = run_stage4_new(case_target)

    out_raw = {
        "elapsed_s": round(time.time() - t0, 2),
        "stage1_new_7": st1_new,
        "stage2_new_3targets": st2_new,
        "stage3_new": st3_new,
        "stage4_new": st4_new,
    }
    (OUT_DIR / "results_10datasets.json").write_text(json.dumps(out_raw, indent=2), encoding="utf-8")

    # Build unified 10-dataset Regime v3 (22-condition Stage-1 & 56-test Stage-2) summary
    st1_12 = json.loads((OUT_DIR / "results_all_conditions.json").read_text(encoding="utf-8"))
    wes = json.loads((OUT_DIR / "results_wesad.json").read_text(encoding="utf-8"))
    reg_v3 = json.loads((OUT_DIR / "results_regime_v3.json").read_text(encoding="utf-8"))

    all22_raw = list(st1_12) + list(wes["stage1_wesad"]) + list(st1_new)
    assert len(all22_raw) == 22, f"Expected 22 Stage-1 conditions, got {len(all22_raw)}"
    q22 = ev.benjamini_hochberg([float(r["macro_f1_inference"]["p_perm_add"]) for r in all22_raw])
    st1_22 = [_summarize_v3(r, q_add=q) for r, q in zip(all22_raw, q22)]
    st1_counts_22 = dict(Counter(_short(r["regime_v3"]) for r in st1_22))

    # Merge Stage 2 (35 prior non-Zero-R + 21 new non-Zero-R = 56 runs)
    base = json.loads((OUT_DIR / "results_baselines.json").read_text(encoding="utf-8"))
    v3_tab = json.loads((OUT_DIR / "results_audit_v3_tabular.json").read_text(encoding="utf-8"))
    tab_set = {"SVM-RBF", "RandomForest", "XGBoost"}
    raw_s2_prior = [r for r in (list(base) + list(wes["stage2_wesad"])) if r["model"] not in tab_set and r["model"] != "Zero-R"]
    by_key_prior = {(r["condition"], r["model"]): r for r in list(v3_tab["stage2_tabular_cvrmssd12"]) + raw_s2_prior}
    prior_35 = [by_key_prior[(m["condition"], m["model"])] for m in v3_tab["stage2_multiplicity_35_v3"]]
    new_21 = [r for r in st2_new if r["model"] != "Zero-R"]
    all56_raw = prior_35 + new_21
    assert len(all56_raw) == 56, f"Expected 56 non-Zero-R Stage-2 runs, got {len(all56_raw)}"

    q56_add = ev.benjamini_hochberg([float(r["macro_f1_inference"]["p_perm_add"]) for r in all56_raw])
    q56_tost = ev.benjamini_hochberg([float(r["macro_f1_inference"]["tost_boot_p"]) for r in all56_raw])
    st2_56 = []
    for r, qa, qt in zip(all56_raw, q56_add, q56_tost):
        u = _summarize_v3(r, q_add=float(r["macro_f1_inference"]["p_perm_add"]), q_tost=float(r["macro_f1_inference"]["tost_boot_p"]))
        f = _summarize_v3(r, q_add=qa, q_tost=qt)
        u["regime_v3_unadj"] = u.pop("regime_v3")
        u["regime_v3_fdr56"] = f["regime_v3"]
        u["q_add_56"] = round(float(qa), 4)
        u["q_tost_56"] = round(float(qt), 4)
        st2_56.append(u)
    st2_56_counts = dict(Counter(_short(r["regime_v3_fdr56"]) for r in st2_56))

    # Stage 4 summaries under symmetric Regime v3
    st4_cal = [_summarize_v3(r) for r in st4_new["calibration_controls"]]
    st4_perclip = [_summarize_v3(r) for r in st4_new["case_perclip_eda"]]
    st4_wrist = [_summarize_v3(r) for r in st4_new["emowear_wrist_ppg"]]

    unified_v4 = {
        "elapsed_s": out_raw["elapsed_s"],
        "stage1_22_conditions": st1_22,
        "stage1_22_counts": st1_counts_22,
        "stage2_56_runs": st2_56,
        "stage2_56_fdr_counts": st2_56_counts,
        "stage2_new_21_rows_with_zeror": [_summarize_v3(r) for r in st2_new],
        "stage3_new_interactions": st3_new["interaction_contrasts"],
        "stage4_coupling_algebraic": st4_new["coupling_and_algebraic_audit"],
        "stage4_case_perclip_eda": st4_perclip,
        "stage4_calibration_controls": st4_cal,
        "stage4_emowear_wrist_ppg": st4_wrist,
    }
    (OUT_DIR / "results_regime_v4_10ds.json").write_text(json.dumps(unified_v4, indent=2), encoding="utf-8")

    print("\n============================================================", flush=True)
    print(f"22-Condition Stage-1 Regime Counts: {st1_counts_22}", flush=True)
    print(f"56-Test Stage-2 BH-FDR Counts:      {st2_56_counts}", flush=True)
    print(f"[DONE] Saved results_10datasets.json & results_regime_v4_10ds.json ({out_raw['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()

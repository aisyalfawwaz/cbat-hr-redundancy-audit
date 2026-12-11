"""Stage-1 cross-model consensus audit: leak-free 12-feature ln(cvRMSSD) RandomForest across all 22 conditions.

Reuses the 8 already-frozen 5-seed leak-free Stage-2 RandomForest runs (exact protocol parity) and computes
the remaining 14 Stage-1 conditions (S=3 seeds, matching Stage-1 secondary seed count), then applies unified
22-test BH-FDR and the re-ordered six-regime cascade (Gate 3 II-R before Gate 4 I).
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ANALYSIS_DIR = Path(__file__).resolve().parent
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

import ieee_taffc_eval as ev
import run_experiments as rx

OUT_DIR = rx.OUT_DIR
FEAT_DIR = rx.FEAT_DIR

STAGE1_ORDER = [
    ("smerdov_mental_load", 5),
    ("smerdov_pvp_vs_pvc", 3),
    ("smerdov_performance", 3),
    ("cepav_challenge_threat", 3),
    ("cepav_stress", 3),
    ("cepav_excitement", 3),
    ("ceap360vr_valence", 3),
    ("ceap360vr_arousal", 5),
    ("smarted_valence", 3),
    ("smarted_arousal_vs_rest", 5),
    ("exam_stress_stakes", 3),
    ("drivedb_stress", 3),
    ("wesad_stress_vs_baseline", 5),
    ("wesad_amusement_vs_baseline", 5),
    ("wesad_3class", 5),
    ("case_high_arousal_vs_relaxed", 5),
    ("case_arousal", 5),
    ("case_valence", 3),
    ("emowear_arousal", 5),
    ("emowear_valence", 3),
    ("swell_stress_vs_neutral", 5),
    ("swell_3class", 3),
]


def load_frozen_stage2_rf(rv4: dict) -> dict[str, dict]:
    out = {}
    for r in rv4["stage2_56_runs"]:
        if r["model"] == "RandomForest":
            out[r["condition"]] = {
                "condition": r["condition"],
                "source": "frozen_stage2_cvrmssd12",
                "n_classes": int(r["n_classes"]),
                "n_subjects": int(r["n_subjects"]),
                "n_seeds": 5,
                "zero_r_macro_f1": round(float(r["zero_r_macro_f1"]), 4),
                "f1_full": round(float(r["f1_full"]), 4),
                "f1_bpm": round(float(r["f1_bpm"]), 4),
                "f1_nobpm": round(float(r["f1_nobpm"]), 4),
                "balacc_full": round(float(r["balacc_full"]), 4),
                "balacc_bpm": round(float(r["balacc_bpm"]), 4),
                "qwk_full": round(float(r["qwk_full"]), 4),
                "qwk_bpm": round(float(r["qwk_bpm"]), 4),
                "disc_full": bool(r["disc_full"]),
                "disc_bpm": bool(r["disc_bpm"]),
                "delta_add": round(float(r["delta_add"]), 4),
                "delta_del": round(float(r["delta_del"]), 4),
                "p_perm_add": round(float(r["p_perm_add"]), 4),
                "p_perm_del": round(float(r["p_perm_del"]), 4),
                "tost_ci90": [round(float(x), 4) for x in r["tost_ci90"]],
                "tost_boot_p": round(float(r["tost_boot_p"]), 4),
                "ni_pass_003": bool(r["tost_ci90"][1] < 0.03),
            }
    return out


def evaluate_rf_condition(cond_name: str, n_seeds: int, zr_f1: float) -> dict:
    data = np.load(FEAT_DIR / f"{cond_name}.npz", allow_pickle=False)
    X_tab = data["X_tab"]
    y = data["y"]
    subjects = data["subjects"]
    n_classes = int(len(np.unique(y)))
    splits = rx.get_splits(X_tab, y, subjects)
    seed_list = rx.SEEDS[:n_seeds]

    all_preds: dict[str, list[dict]] = {"full": [], "BPM": [], "noBPM": []}
    for s in seed_list:
        for fold_id, (tr_i, te_i) in enumerate(splits):
            ev.assert_subject_disjoint(subjects[tr_i], subjects[te_i], context=f"{cond_name}/RF_s1/fold{fold_id}")
            y_tr, y_te = y[tr_i], y[te_i]
            s_tr, s_te = subjects[tr_i], subjects[te_i]
            for mode in ["full", "BPM", "noBPM"]:
                probs = rx.train_tabular_fold(
                    "RandomForest", X_tab[tr_i], y_tr, s_tr, X_tab[te_i],
                    n_classes=n_classes, seed=s, cbat_mode=mode, tab_hrv_mode="cvrmssd",
                )
                y_hat = probs.argmax(axis=1)
                for u_s in np.unique(s_te):
                    smask = s_te == u_s
                    all_preds[mode].append({
                        "seed": s, "subject": str(u_s),
                        "y_true": y_te[smask], "probs": probs[smask], "y_pred": y_hat[smask],
                    })

    classes = np.arange(n_classes, dtype=np.int64)
    metrics_pooled = {}
    uniq_subjs = sorted(set(str(s) for s in subjects))
    n_s = len(uniq_subjs)
    for mode in ["full", "BPM", "noBPM"]:
        y_all = np.concatenate([p["y_true"] for p in all_preds[mode]])
        yh_all = np.concatenate([p["y_pred"] for p in all_preds[mode]])
        pr_all = np.concatenate([p["probs"] for p in all_preds[mode]])
        metrics_pooled[mode] = ev.evaluate_predictions(y_all, yh_all, classes, probs=pr_all)

    da_pooled = float(metrics_pooled["full"]["macro_f1"] - metrics_pooled["BPM"]["macro_f1"])
    dd_pooled = float(metrics_pooled["full"]["macro_f1"] - metrics_pooled["noBPM"]["macro_f1"])

    cms = {}
    for mode in ["full", "BPM", "noBPM"]:
        arr = np.zeros((n_s, n_classes, n_classes), dtype=np.int64)
        for si, u in enumerate(uniq_subjs):
            yt = np.concatenate([p["y_true"] for p in all_preds[mode] if p["subject"] == u])
            yp = np.concatenate([p["y_pred"] for p in all_preds[mode] if p["subject"] == u])
            np.add.at(arr[si], (yt, yp), 1)
        cms[mode] = arr

    def cm_macro_f1(cm_batch: np.ndarray) -> np.ndarray:
        tp = np.diagonal(cm_batch, axis1=1, axis2=2).astype(np.float64)
        fp = cm_batch.sum(axis=1) - tp
        fn = cm_batch.sum(axis=2) - tp
        denom = 2.0 * tp + fp + fn
        f1 = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1.0), 0.0)
        return f1.mean(axis=1)

    rng = np.random.default_rng(2026)
    idx_b = rng.integers(0, n_s, size=(5000, n_s))
    d_del_b = cm_macro_f1(cms["full"][idx_b].sum(axis=1)) - cm_macro_f1(cms["noBPM"][idx_b].sum(axis=1))

    if n_s <= 12:
        bits = ((np.arange(1 << n_s)[:, None] >> np.arange(n_s)) & 1).astype(bool)
    else:
        bits = rng.integers(0, 2, size=(5000, n_s)).astype(bool)

    def perm_delta_p(cm_a: np.ndarray, cm_b: np.ndarray, obs: float, two_sided: bool) -> float:
        b_m = bits[:, :, None, None]
        sum_a = np.where(b_m, cm_b[None], cm_a[None]).sum(axis=1)
        sum_b = np.where(b_m, cm_a[None], cm_b[None]).sum(axis=1)
        d = cm_macro_f1(sum_a) - cm_macro_f1(sum_b)
        if two_sided:
            return float((np.sum(np.abs(d) >= abs(obs) - 1e-12) + 1) / (len(d) + 1)) if n_s > 12 else float(np.mean(np.abs(d) >= abs(obs) - 1e-12))
        return float((np.sum(d >= obs - 1e-12) + 1) / (len(d) + 1)) if n_s > 12 else float(np.mean(d >= obs - 1e-12))

    p_add = perm_delta_p(cms["full"], cms["BPM"], da_pooled, two_sided=False)
    p_del = perm_delta_p(cms["full"], cms["noBPM"], dd_pooled, two_sided=True)
    ci90 = [float(np.quantile(d_del_b, 0.05)), float(np.quantile(d_del_b, 0.95))]
    tost_p = float(max(np.mean(d_del_b <= -0.03), np.mean(d_del_b >= 0.03)))

    def _disc(m: dict) -> bool:
        return (
            m["balanced_accuracy"] > (1.0 / n_classes + 0.03)
            and m["qwk"] >= 0.05
            and (m["macro_f1"] - zr_f1) > 0.03
        )

    return {
        "condition": cond_name,
        "source": "computed_rf_cvrmssd12",
        "n_classes": n_classes,
        "n_subjects": n_s,
        "n_seeds": n_seeds,
        "zero_r_macro_f1": round(zr_f1, 4),
        "f1_full": round(float(metrics_pooled["full"]["macro_f1"]), 4),
        "f1_bpm": round(float(metrics_pooled["BPM"]["macro_f1"]), 4),
        "f1_nobpm": round(float(metrics_pooled["noBPM"]["macro_f1"]), 4),
        "balacc_full": round(float(metrics_pooled["full"]["balanced_accuracy"]), 4),
        "balacc_bpm": round(float(metrics_pooled["BPM"]["balanced_accuracy"]), 4),
        "qwk_full": round(float(metrics_pooled["full"]["qwk"]), 4),
        "qwk_bpm": round(float(metrics_pooled["BPM"]["qwk"]), 4),
        "disc_full": _disc(metrics_pooled["full"]),
        "disc_bpm": _disc(metrics_pooled["BPM"]),
        "delta_add": round(da_pooled, 4),
        "delta_del": round(dd_pooled, 4),
        "p_perm_add": round(p_add, 4),
        "p_perm_del": round(p_del, 4),
        "tost_ci90": [round(ci90[0], 4), round(ci90[1], 4)],
        "tost_boot_p": round(tost_p, 4),
        "ni_pass_003": bool(ci90[1] < 0.03),
    }


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = min(prev, pvals[idx] * m / (rank + 1))
        q[idx] = val
        prev = val
    return [round(float(x), 4) for x in q]


def assign_regime_reordered(r: dict, q_add: float, q_tost: float | None = None) -> str:
    if not r["disc_full"]:
        return "II-C"
    tost_p_eff = q_tost if q_tost is not None else r["tost_boot_p"]
    tost_ok = (r["tost_ci90"][0] > -0.03 and r["tost_ci90"][1] < 0.03 and tost_p_eff < 0.05)
    if r["delta_add"] > 0.03 and q_add < 0.05 and tost_ok:
        return "III-R" if r["disc_bpm"] else "III-N"
    if r["delta_del"] > 0.03 and r["p_perm_del"] < 0.05:
        return "II-R"
    if r["disc_bpm"] and abs(r["delta_add"]) <= 0.03:
        return "I"
    return "II-U"


def run_case_valence_s5_replication() -> dict[str, dict]:
    """Multi-model S=5 replication check for borderline unadjusted RF case_valence equivalence."""
    data = np.load(FEAT_DIR / "case_valence.npz", allow_pickle=False)
    X_seq, X_tab, y, subjects = data["X_seq"], data["X_tab"], data["y"], data["subjects"]
    n_classes = int(len(np.unique(y)))
    classes = np.arange(n_classes, dtype=np.int64)
    splits = rx.get_splits(X_tab, y, subjects)
    uniq_subjs = sorted(set(str(s) for s in subjects))
    n_s = len(uniq_subjs)
    seed_list = rx.SEEDS[:5]

    rep: dict[str, dict] = {}
    for mname in ("RandomForest", "XGBoost", "GMU"):
        all_preds: dict[str, list[dict]] = {"full": [], "BPM": [], "noBPM": []}
        for s in seed_list:
            for fold_id, (tr_i, te_i) in enumerate(splits):
                ev.assert_subject_disjoint(subjects[tr_i], subjects[te_i], context=f"case_valence/{mname}/fold{fold_id}")
                y_tr, y_te = y[tr_i], y[te_i]
                s_tr, s_te = subjects[tr_i], subjects[te_i]
                for mode in ("full", "BPM", "noBPM"):
                    if mname in ("RandomForest", "XGBoost"):
                        probs = rx.train_tabular_fold(
                            mname, X_tab[tr_i], y_tr, s_tr, X_tab[te_i],
                            n_classes=n_classes, seed=s, cbat_mode=mode, tab_hrv_mode="cvrmssd",
                        )
                    else:
                        probs, _, _ = rx.train_torch_fold(
                            "GMU", X_seq[tr_i], y_tr, s_tr, X_seq[te_i],
                            n_classes=n_classes, seed=s, cbat_mode=mode, is_ordinal=False,
                        )
                    y_hat = probs.argmax(axis=1)
                    for u_s in np.unique(s_te):
                        smask = s_te == u_s
                        all_preds[mode].append({
                            "seed": s, "subject": str(u_s),
                            "y_true": y_te[smask], "probs": probs[smask], "y_pred": y_hat[smask],
                        })

        m_pool = {}
        cms = {}
        for mode in ("full", "BPM", "noBPM"):
            yt_all = np.concatenate([p["y_true"] for p in all_preds[mode]])
            yp_all = np.concatenate([p["y_pred"] for p in all_preds[mode]])
            pr_all = np.concatenate([p["probs"] for p in all_preds[mode]])
            m_pool[mode] = ev.evaluate_predictions(yt_all, yp_all, classes, probs=pr_all)
            arr = np.zeros((n_s, n_classes, n_classes), dtype=np.int64)
            for si, u in enumerate(uniq_subjs):
                yt = np.concatenate([p["y_true"] for p in all_preds[mode] if p["subject"] == u])
                yp = np.concatenate([p["y_pred"] for p in all_preds[mode] if p["subject"] == u])
                np.add.at(arr[si], (yt, yp), 1)
            cms[mode] = arr

        da = float(m_pool["full"]["macro_f1"] - m_pool["BPM"]["macro_f1"])
        dd = float(m_pool["full"]["macro_f1"] - m_pool["noBPM"]["macro_f1"])
        class_values = classes.astype(np.float64)
        boot_del = ev.subject_clustered_bootstrap_contrast(
            cms["full"], cms["noBPM"], class_values, "macro_f1", n_bootstrap=5000, seed=42,
        )
        perm_add = ev.paired_subject_permutation_test(
            cms["full"], cms["BPM"], class_values, "macro_f1", max_exact_n=12, n_perm=5000, seed=43,
        )
        tost_res = ev.tost_equivalence_test(
            np.zeros(n_s, dtype=np.float64), margin_delta=0.03, boot_deltas=boot_del["boot_deltas"], alpha=0.05,
        )
        p_add = float(perm_add["p_one_sided_greater"])
        ci90 = [float(tost_res["boot_ci90_lo"]), float(tost_res["boot_ci90_hi"])]
        tost_p = float(tost_res["boot_p_tost"])
        rep[mname] = {
            "f1_full": round(float(m_pool["full"]["macro_f1"]), 4),
            "f1_bpm": round(float(m_pool["BPM"]["macro_f1"]), 4),
            "f1_nobpm": round(float(m_pool["noBPM"]["macro_f1"]), 4),
            "balacc_bpm": round(float(m_pool["BPM"]["balanced_accuracy"]), 4),
            "qwk_bpm": round(float(m_pool["BPM"]["qwk"]), 4),
            "delta_add": round(da, 4),
            "p_perm_add": round(p_add, 4),
            "delta_del": round(dd, 4),
            "tost_ci90": [round(ci90[0], 4), round(ci90[1], 4)],
            "tost_boot_p": round(tost_p, 4),
        }
    return rep


def main() -> None:
    t0 = time.time()
    rv4 = json.loads((OUT_DIR / "results_regime_v4_10ds.json").read_text(encoding="utf-8"))
    zr_map = {r["condition"]: float(r["zero_r_macro_f1"]) for r in rv4["stage1_22_conditions"]}
    frozen = load_frozen_stage2_rf(rv4)

    rows = []
    for cond, ns in STAGE1_ORDER:
        if cond in frozen:
            res = frozen[cond]
            print(f"[{cond:30s}] (cached) F1={res['f1_full']:.4f}/{res['f1_bpm']:.4f}/{res['f1_nobpm']:.4f}", flush=True)
        else:
            tc = time.time()
            res = evaluate_rf_condition(cond, ns, zr_map[cond])
            print(
                f"[{cond:30s}] ({time.time()-tc:5.1f}s) "
                f"F1={res['f1_full']:.4f}/{res['f1_bpm']:.4f}/{res['f1_nobpm']:.4f} "
                f"dd={res['delta_del']:+.4f} tost_p={res['tost_boot_p']:.4f}",
                flush=True,
            )
        rows.append(res)

    qs = bh_fdr([r["p_perm_add"] for r in rows])
    qt = bh_fdr([r["tost_boot_p"] for r in rows])
    for r, q, q_tost in zip(rows, qs, qt):
        r["q_fdr_22"] = q
        r["q_tost_22"] = q_tost
        r["regime_rf"] = assign_regime_reordered(r, q, q_tost=None)
        r["regime_rf_fdr_tost"] = assign_regime_reordered(r, q, q_tost=q_tost)

    counts = dict(Counter(r["regime_rf"] for r in rows))
    counts_fdr_tost = dict(Counter(r["regime_rf_fdr_tost"] for r in rows))
    case_val_rep = run_case_valence_s5_replication()

    payload = {
        "description": "Stage-1 leak-free 12-feature ln(cvRMSSD) RandomForest consensus audit across all 22 conditions",
        "elapsed_s": round(time.time() - t0, 1),
        "regime_counts": counts,
        "regime_counts_fdr_tost": counts_fdr_tost,
        "conditions": rows,
        "case_valence_s5_replication": case_val_rep,
    }
    out_p = OUT_DIR / "results_stage1_rf_consensus.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nDONE in {payload['elapsed_s']}s | RF Unadj={counts} | RF FDR-TOST={counts_fdr_tost}")
    for r in rows:
        print(
            f"  {r['condition']:30s}: {r['regime_rf']:5s}/{r['regime_rf_fdr_tost']:5s} "
            f"(F1={r['f1_full']:.4f}/{r['f1_bpm']:.4f}/{r['f1_nobpm']:.4f}, "
            f"q_add={r['q_fdr_22']:.4f}, tost_p={r['tost_boot_p']:.4f}, q_tost={r['q_tost_22']:.4f})"
        )


if __name__ == "__main__":
    main()

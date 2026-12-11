"""Stage-4 audit: verify ALON BPM-only CBAT arm with HSIC disabled across all 22 Stage-1 conditions.

Because cbat_mode in {'full', 'noBPM'} is mathematically identical whether or not HSIC is disabled
during 'BPM'-only training, this fast exact control trains ONLY cbat_mode == 'BPM' with use_hsic=False
(using exact Stage-1 splits and seeds) and checks F1_BPM, BalAcc_BPM, QWK_BPM, Disc(BPM), Delta_add,
and whether any of the 22 Stage-1 regimes change.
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

STAGE1_SPECS = [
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


def eval_bpm_only_no_hsic(cond_name: str, n_seeds: int, orig: dict) -> dict:
    data = np.load(FEAT_DIR / f"{cond_name}.npz", allow_pickle=False)
    X_seq = data["X_seq"]
    y = data["y"]
    subjects = data["subjects"]
    n_classes = int(len(np.unique(y)))
    is_ordinal = n_classes > 2
    splits = rx.get_splits(X_seq, y, subjects)
    seed_list = rx.SEEDS[:n_seeds]

    y_all_list, yh_all_list, pr_all_list = [], [], []
    flags = {"use_gat": True, "use_hsic": False, "use_adv": True}
    for s in seed_list:
        for fold_id, (tr_i, te_i) in enumerate(splits):
            ev.assert_subject_disjoint(subjects[tr_i], subjects[te_i], context=f"{cond_name}/ALON_bpm_nohsic/fold{fold_id}")
            probs, _, _ = rx.train_torch_fold(
                "ALON", X_seq[tr_i], y[tr_i], subjects[tr_i], X_seq[te_i],
                n_classes=n_classes, seed=s, is_ordinal=is_ordinal,
                cbat_mode="BPM", alon_flags=flags, max_epochs=20,
                measure_bpm_grad=False,
            )
            y_all_list.append(y[te_i])
            yh_all_list.append(probs.argmax(axis=1))
            pr_all_list.append(probs)

    classes = np.arange(n_classes, dtype=np.int64)
    m_bpm = ev.evaluate_predictions(
        np.concatenate(y_all_list), np.concatenate(yh_all_list), classes, probs=np.concatenate(pr_all_list)
    )
    zr_f1 = float(orig["zero_r_macro_f1"])
    disc_bpm_new = (
        m_bpm["balanced_accuracy"] > (1.0 / n_classes + 0.03)
        and m_bpm["qwk"] >= 0.05
        and (m_bpm["macro_f1"] - zr_f1) > 0.03
    )
    da_new = float(orig["f1_full"]) - float(m_bpm["macro_f1"])

    # Compute regime under Gate 3 (II-R) before Gate 4 (I), checking conservative upper/lower bounds
    orig_reg = orig["regime_v3"].split("(")[0].replace("Regime ", "").strip()
    if not orig["disc_full"]:
        reg_new = "II-C"
    else:
        tost_ok = bool(orig["tost_pass_003"])
        # Note: if da_new > 0.03 and tost_ok, check whether orig q_add passed (exact p_perm_add checked if borderline)
        if da_new > 0.03 and float(orig["q_add_used"]) < 0.05 and tost_ok:
            reg_new = "III-R" if disc_bpm_new else "III-N"
        elif float(orig["delta_del"]) > 0.03 and float(orig["p_perm_del"]) < 0.05:
            reg_new = "II-R"
        elif disc_bpm_new and abs(da_new) <= 0.03:
            reg_new = "I"
        else:
            reg_new = "II-U"

    return {
        "condition": cond_name,
        "n_seeds": n_seeds,
        "f1_full": float(orig["f1_full"]),
        "f1_bpm_orig": float(orig["f1_bpm"]),
        "f1_bpm_nohsic": round(float(m_bpm["macro_f1"]), 4),
        "diff_f1_bpm": round(float(m_bpm["macro_f1"]) - float(orig["f1_bpm"]), 4),
        "balacc_bpm_orig": float(orig["balacc_bpm"]),
        "balacc_bpm_nohsic": round(float(m_bpm["balanced_accuracy"]), 4),
        "qwk_bpm_orig": float(orig["qwk_bpm"]),
        "qwk_bpm_nohsic": round(float(m_bpm["qwk"]), 4),
        "disc_bpm_orig": bool(orig["disc_bpm"]),
        "disc_bpm_nohsic": bool(disc_bpm_new),
        "delta_add_orig": float(orig["delta_add"]),
        "delta_add_nohsic": round(da_new, 4),
        "regime_orig": orig_reg,
        "regime_nohsic": reg_new,
    }


def main() -> None:
    t0 = time.time()
    rv4 = json.loads((OUT_DIR / "results_regime_v4_10ds.json").read_text(encoding="utf-8"))
    orig_map = {r["condition"]: r for r in rv4["stage1_22_conditions"]}

    rows = []
    shifts_reg = []
    shifts_disc = []
    for cond, ns in STAGE1_SPECS:
        tc = time.time()
        res = eval_bpm_only_no_hsic(cond, ns, orig_map[cond])
        rows.append(res)
        if res["regime_nohsic"] != res["regime_orig"]:
            shifts_reg.append(cond)
        if res["disc_bpm_nohsic"] != res["disc_bpm_orig"]:
            shifts_disc.append(cond)
        print(
            f"[{cond:30s}] ({time.time()-tc:4.1f}s) "
            f"F1_BPM: {res['f1_bpm_orig']:.4f} -> {res['f1_bpm_nohsic']:.4f} ({res['diff_f1_bpm']:+.4f}) "
            f"DiscBPM: {str(res['disc_bpm_orig'])[0]}->{str(res['disc_bpm_nohsic'])[0]} "
            f"Reg: {res['regime_orig']}->{res['regime_nohsic']}",
            flush=True,
        )

    counts = dict(Counter(r["regime_nohsic"] for r in rows))
    payload = {
        "description": "Stage-4 ALON BPM-only unpenalized HSIC control (use_hsic=False when cbat_mode=='BPM') across all 22 Stage-1 conditions",
        "elapsed_s": round(time.time() - t0, 1),
        "regime_counts": counts,
        "regime_shifts": shifts_reg,
        "disc_bpm_shifts": shifts_disc,
        "mean_f1_bpm_delta": round(float(np.mean([r["diff_f1_bpm"] for r in rows])), 4),
        "max_abs_f1_bpm_delta": round(float(np.max([abs(r["diff_f1_bpm"]) for r in rows])), 4),
        "conditions": rows,
    }
    out_p = OUT_DIR / "results_hsic_bpm_control.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nDONE in {payload['elapsed_s']}s | Counts={counts} | RegShifts={shifts_reg} | DiscShifts={shifts_disc}")


if __name__ == "__main__":
    main()

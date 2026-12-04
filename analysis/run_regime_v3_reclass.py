"""Deterministic Version 5 Regime-v3 Reclassification: Symmetric BPM-Only Gate & III-R vs. III-N Split.

Reads frozen analysis/out/*.json outputs strictly read-only (zero retraining, zero raw edits)
and outputs analysis/out/results_regime_v3.json with complete Stage-1, Stage-2 (unadjusted & 35-test BH-FDR),
Stage-4 controls, single-HRV sensitivity, and multi-horizon Regime v3 classifications plus programmatic checks.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))

import ieee_taffc_eval as ev  # noqa: E402
import run_causal_and_power_audit as rca  # noqa: E402

OUT_DIR = ROOT / "analysis" / "out"
OUT_JSON = OUT_DIR / "results_regime_v3.json"


def _summarize_row(row: dict[str, Any], q_add: float | None = None, q_tost: float | None = None) -> dict[str, Any]:
    res = rca.classify_apriori_regime_v3(row, q_add_fdr=q_add, tost_p_adj=q_tost, sesoi=0.03)
    inf = row["macro_f1_inference"]
    return {
        "condition": row.get("condition", f"{row.get('base_condition', '')}_w{row.get('window_s', '')}"),
        "model": row.get("model", "ALON"),
        "n_classes": int(row.get("n_classes", 2)),
        "n_subjects": int(row.get("n_subjects", 0)),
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
        "tost_boot_p": round(float(inf["tost_boot_p"]), 4),
        "q_add_used": round(float(q_add if q_add is not None else inf["p_perm_add"]), 4),
        "q_tost_used": round(float(q_tost if q_tost is not None else inf["tost_boot_p"]), 4),
        "disc_full": res["apriori_discriminative"],
        "disc_bpm": res["bpm_discriminative"],
        "tost_pass_003": res["tost_pass_sesoi"],
        "bpm_interference_flag": res["bpm_interference_flag"],
        "regime_v3": res["apriori_regime_v3"],
    }


def _short(reg: str) -> str:
    return reg.split(" (")[0]


def main() -> None:
    t0 = time.time()
    st1_12 = json.loads((OUT_DIR / "results_all_conditions.json").read_text(encoding="utf-8"))
    wes = json.loads((OUT_DIR / "results_wesad.json").read_text(encoding="utf-8"))
    base = json.loads((OUT_DIR / "results_baselines.json").read_text(encoding="utf-8"))
    ctrl = json.loads((OUT_DIR / "results_controls.json").read_text(encoding="utf-8"))
    foll = json.loads((OUT_DIR / "results_followup.json").read_text(encoding="utf-8"))
    rc = json.loads((OUT_DIR / "results_reviewer_controls.json").read_text(encoding="utf-8"))
    v2 = json.loads((OUT_DIR / "results_audit_v2.json").read_text(encoding="utf-8"))
    v3 = json.loads((OUT_DIR / "results_audit_v3_tabular.json").read_text(encoding="utf-8"))

    # 1. Stage 1 (15 conditions, unified 15-condition BH-FDR)
    all15 = list(st1_12) + list(wes["stage1_wesad"])
    q15 = ev.benjamini_hochberg([float(r["macro_f1_inference"]["p_perm_add"]) for r in all15])
    st1_rows = [_summarize_row(r, q_add=q) for r, q in zip(all15, q15)]
    st1_counts = dict(Counter(_short(r["regime_v3"]) for r in st1_rows))

    # 2. Stage 2 (35 non-Zero-R runs: 20 unaffected neural + 15 leak-free 12-feat tabular)
    tab_set = {"SVM-RBF", "RandomForest", "XGBoost"}
    raw_s2 = [r for r in (list(base) + list(wes["stage2_wesad"])) if r["model"] not in tab_set and r["model"] != "Zero-R"]
    # Keep deterministic Stage-2 target x model ordering mirroring results_audit_v3_tabular
    by_key = {(r["condition"], r["model"]): r for r in list(v3["stage2_tabular_cvrmssd12"]) + raw_s2}
    s2_ordered = [by_key[(m["condition"], m["model"])] for m in v3["stage2_multiplicity_35_v3"]]
    q35_add = ev.benjamini_hochberg([float(r["macro_f1_inference"]["p_perm_add"]) for r in s2_ordered])
    q35_tost = ev.benjamini_hochberg([float(r["macro_f1_inference"]["tost_boot_p"]) for r in s2_ordered])

    st2_rows = []
    for r, qa, qt in zip(s2_ordered, q35_add, q35_tost):
        unadj = _summarize_row(r, q_add=float(r["macro_f1_inference"]["p_perm_add"]), q_tost=float(r["macro_f1_inference"]["tost_boot_p"]))
        fdr35 = _summarize_row(r, q_add=qa, q_tost=qt)
        unadj["regime_v3_unadj"] = unadj.pop("regime_v3")
        unadj["regime_v3_fdr35"] = fdr35["regime_v3"]
        unadj["q_add_35"] = round(float(qa), 4)
        unadj["q_tost_35"] = round(float(qt), 4)
        st2_rows.append(unadj)
    st2_unadj_counts = dict(Counter(_short(r["regime_v3_unadj"]) for r in st2_rows))
    st2_fdr35_counts = dict(Counter(_short(r["regime_v3_fdr35"]) for r in st2_rows))

    # 3. Stage-4 Controls (Exam Subj-EDA, SMARTED Subgroups & Subj-Z, WESAD Subj-Z & Causal E)
    st4 = v3["stage4_controls_leakfree"]
    exam_rows = [_summarize_row(r) for r in rc["exam_stress_subj_eda_control"]["cbat_runs"] if r["model"] == "ALON"]
    exam_rows += [_summarize_row(r) for r in st4["exam_stress_subj_eda_tab"]]

    smarted_sub_rows = []
    for r in foll["smarted_subgroup_stratification"]:
        if r["model"] == "ALON":
            smarted_sub_rows.append(_summarize_row(r))
    smarted_sub_rows += [_summarize_row(r) for r in st4["smarted_subgroups_raw_tab"]]

    smarted_z_rows = [_summarize_row(r) for r in rc["smarted_parkinson_and_baseline_controls"]["within_subject_zscore_runs"] if r["model"] == "ALON"]
    smarted_z_rows += [_summarize_row(r) for r in st4["smarted_subj_z"]]

    wesad_z_rows = [_summarize_row(r) for r in wes["stage4_wesad"]["within_subject_zscore_controls"] if r["model"] == "ALON"]
    wesad_z_rows += [_summarize_row(r) for r in st4["wesad_transductive_subj_z_tab"]]

    causal_e1_rows = [_summarize_row(r) for r in v2["control_e_causal_wesad_and_svm_parity"]["causal_rest_center"] if r["model"] == "ALON"]
    causal_e1_rows += [_summarize_row(r) for r in st4["wesad_causal_rest_center_tab"]]

    causal_e2_rows = [_summarize_row(r) for r in v2["control_e_causal_wesad_and_svm_parity"]["causal_rest_z"] if r["model"] == "ALON"]
    causal_e2_rows += [_summarize_row(r) for r in st4["wesad_causal_rest_z_tab"]]

    # 4. Single-HRV & Window-Horizon SMARTED sensitivity
    single_hrv_rows = [_summarize_row(r) for r in foll["smarted_cv_rmssd_cbat"] if r["model"] == "ALON"]
    single_hrv_rows += [_summarize_row(r) for r in v3["stage2_rmssd_parity_sensitivity"]]
    horizon_rows = [_summarize_row(r) for r in ctrl["window_horizon_sweep"] if r["base_condition"] == "smarted_arousal_vs_rest"]

    # Programmatic Verification Assertions
    assert st1_counts == {
        "Regime II-C": 7,
        "Regime I": 3,
        "Regime II-R": 1,
        "Regime II-U": 3,
        "Regime III-N": 1,
    }, f"Unexpected Stage-1 counts: {st1_counts}"
    sm_st1 = next(r for r in st1_rows if r["condition"] == "smarted_arousal_vs_rest")
    assert sm_st1["disc_bpm"] is False and _short(sm_st1["regime_v3"]) == "Regime III-N"

    assert st2_fdr35_counts == {
        "Regime II-C": 14,
        "Regime II-U": 20,
        "Regime III-N": 1,
    }, f"Unexpected Stage-2 FDR-35 counts: {st2_fdr35_counts}"
    sm_gmu = next(r for r in st2_rows if r["condition"] == "smarted_arousal_vs_rest" and r["model"] == "GMU")
    assert sm_gmu["disc_bpm"] is False and _short(sm_gmu["regime_v3_fdr35"]) == "Regime III-N"

    sm_z_gmu = next(r for r in smarted_z_rows if r["condition"] == "smarted_all_subj_z" and r["model"] == "GMU")
    sm_z_rf = next(r for r in smarted_z_rows if r["condition"] == "smarted_all_subj_z" and r["model"] == "RandomForest")
    sm_h_alon = next(r for r in smarted_z_rows if r["condition"] == "smarted_healthy_subj_z" and r["model"] == "ALON")
    assert _short(sm_z_gmu["regime_v3"]) == "Regime III-N" and sm_z_gmu["disc_bpm"] is False
    assert _short(sm_z_rf["regime_v3"]) == "Regime III-N" and sm_z_rf["disc_bpm"] is False
    assert _short(sm_h_alon["regime_v3"]) == "Regime II-U" and sm_h_alon["bpm_interference_flag"] is True

    # Verify zero Regime I or II-R runs violate disc_bpm (except II-R checks full/del; check all Regime I strictly pass disc_bpm)
    all_checked = st1_rows + exam_rows + smarted_sub_rows + smarted_z_rows + wesad_z_rows + causal_e1_rows + causal_e2_rows + single_hrv_rows + horizon_rows
    for r in all_checked:
        reg = r["regime_v3"]
        if reg.startswith("Regime I ") or reg.startswith("Regime III-R"):
            assert r["disc_bpm"] is True, f"Regime I / III-R failed disc_bpm: {r}"
        assert "II-D" not in reg and "II-I" not in reg, f"Legacy regime leaked: {reg}"
    for r in st2_rows:
        for k in ("regime_v3_unadj", "regime_v3_fdr35"):
            assert "II-D" not in r[k] and "II-I" not in r[k]

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 3),
        "stage1_15cond_counts": st1_counts,
        "stage1_15cond": st1_rows,
        "stage2_unadj_counts": st2_unadj_counts,
        "stage2_fdr35_counts": st2_fdr35_counts,
        "stage2_35tests": st2_rows,
        "stage4_exam_subj_eda": exam_rows,
        "stage4_smarted_subgroups_raw": smarted_sub_rows,
        "stage4_smarted_subj_z": smarted_z_rows,
        "stage4_wesad_subj_z": wesad_z_rows,
        "stage4_wesad_causal_e1_center": causal_e1_rows,
        "stage4_wesad_causal_e2_z": causal_e2_rows,
        "stage4_single_hrv_sensitivity": single_hrv_rows,
        "stage4_smarted_horizons": horizon_rows,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON} in {payload['elapsed_s']}s")
    print("Stage-1 counts:", st1_counts)
    print("Stage-2 unadj counts:", st2_unadj_counts)
    print("Stage-2 FDR-35 counts:", st2_fdr35_counts)
    print("SMARTED Stage-1 BPM BalAcc/QWK/Disc:", sm_st1["balacc_bpm"], sm_st1["qwk_bpm"], sm_st1["disc_bpm"], sm_st1["regime_v3"])
    print("SMARTED GMU Stage-2 BPM BalAcc/QWK/Disc:", sm_gmu["balacc_bpm"], sm_gmu["qwk_bpm"], sm_gmu["disc_bpm"], sm_gmu["regime_v3_fdr35"])
    print("SMARTED subj_z GMU / RF:", sm_z_gmu["regime_v3"], "|", sm_z_rf["regime_v3"])
    print("SMARTED healthy_subj_z ALON:", sm_h_alon["regime_v3"], "interference_flag=", sm_h_alon["bpm_interference_flag"])


if __name__ == "__main__":
    main()

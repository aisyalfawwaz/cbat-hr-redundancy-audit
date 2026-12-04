"""Read-only deep schema and sample-count inspector for all 6 datasets in data/raw/."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_PATH = ROOT / "analysis" / "out" / "dataset_manifest.json"


def inspect_smerdov() -> dict:
    sm_root = RAW_DIR / "smerdov" / "eSports_Sensors_Dataset-master"
    matches = sorted((sm_root / "matches").glob("match_*"))
    ml_all, ml_both = Counter(), Counter()
    perf_both, opp_both = Counter(), Counter()
    subj_both = set()
    n_pm, n_both = 0, 0
    hr_dts, gsr_dts = [], []
    for m in matches:
        meta = json.loads((m / "meta_info.json").read_text(encoding="utf-8"))
        team = meta.get("team", "unk")
        for p in sorted(m.glob("player_*")):
            n_pm += 1
            if not (p / "player_report.json").exists():
                continue
            rep = json.loads((p / "player_report.json").read_text(encoding="utf-8"))
            ml_all[rep.get("mental_load")] += 1
            if (p / "heart_rate.csv").exists() and (p / "gsr.csv").exists():
                n_both += 1
                subj_both.add(f"{team}_{p.name}")
                ml_both[rep.get("mental_load")] += 1
                perf_both[rep.get("performance_evaluation")] += 1
                opp_both[meta.get("real_opponents")] += 1
                hr = pd.read_csv(p / "heart_rate.csv")
                gsr = pd.read_csv(p / "gsr.csv")
                if len(hr) > 5:
                    hr_dts.append(float(np.median(np.diff(hr["time"].values))))
                if len(gsr) > 5:
                    gsr_dts.append(float(np.median(np.diff(gsr["time"].values))))
    return {
        "matches": len(matches),
        "player_matches_total": n_pm,
        "player_matches_hr_gsr": n_both,
        "subjects_with_hr_gsr": sorted(subj_both),
        "mental_load_all": dict(sorted((str(k), v) for k, v in ml_all.items())),
        "mental_load_hr_gsr": dict(sorted((str(k), v) for k, v in ml_both.items())),
        "perf_hr_gsr": dict(sorted((str(k), v) for k, v in perf_both.items())),
        "real_opponents_hr_gsr": dict(sorted((str(k), v) for k, v in opp_both.items())),
        "median_dt_hr_s": float(np.median(hr_dts)) if hr_dts else None,
        "median_dt_gsr_s": float(np.median(gsr_dts)) if gsr_dts else None,
    }


def inspect_cepav() -> dict:
    xlsx = RAW_DIR / "cepav" / "CEPAV_data_29112024.xlsx"
    pb = pd.read_excel(xlsx, sheet_name="physio_behav")
    sr = pd.read_excel(xlsx, sheet_name="self_reports")
    tournaments = {}
    for t in range(1, 9):
        hr_c = f"tournament{t}_gameplay_min1_hr"
        hrv_c = f"tournament{t}_gameplay_min1_hrv"
        co_c = f"tournament{t}_gameplay_min1_CO"
        tpr_c = f"tournament{t}_gameplay_min1_TPR"
        ct1_c = f"Tournament{t}_CT1_match_T2"
        ct2_c = f"Tournament{t}_CT2_match_T2"
        st_c = f"Tournament{t}_Stress_T2"
        ex_c = f"Tournament{t}_Excitement_T2"
        tournaments[f"T{t}"] = {
            "hr": int(pb[hr_c].notna().sum()) if hr_c in pb else 0,
            "hrv": int(pb[hrv_c].notna().sum()) if hrv_c in pb else 0,
            "CO": int(pb[co_c].notna().sum()) if co_c in pb else 0,
            "TPR": int(pb[tpr_c].notna().sum()) if tpr_c in pb else 0,
            "CT1": int(sr[ct1_c].notna().sum()) if ct1_c in sr else 0,
            "CT2": int(sr[ct2_c].notna().sum()) if ct2_c in sr else 0,
            "Stress": int(sr[st_c].notna().sum()) if st_c in sr else 0,
            "Excitement": int(sr[ex_c].notna().sum()) if ex_c in sr else 0,
        }
    return {
        "physio_behav_rows": int(pb.shape[0]),
        "physio_behav_cols": int(pb.shape[1]),
        "self_reports_rows": int(sr.shape[0]),
        "unique_ids_pb": int(pb["ID"].nunique()),
        "tournaments": tournaments,
    }


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "smerdov": inspect_smerdov(),
        "cepav": inspect_cepav(),
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

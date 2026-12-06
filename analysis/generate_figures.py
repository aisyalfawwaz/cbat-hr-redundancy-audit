"""Generate publication-grade IEEE TAFFC vector PDF & 300 DPI PNG figures from verified JSON results (10-dataset corpus)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "analysis" / "out"
FIG_DIR = ROOT / "paper" / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.1,
    "ytick.labelsize": 7.1,
    "legend.fontsize": 6.3,
    "figure.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

SHORT_NAMES = {
    "smerdov_mental_load": "Smerdov LoL: Load (5-cl)",
    "smerdov_pvp_vs_pvc": "Smerdov LoL: PvP vs. PvC",
    "smerdov_performance": "Smerdov LoL: Perf. (5-cl)",
    "cepav_challenge_threat": "CEPAV CS:GO: Chal. vs. Threat",
    "cepav_stress": "CEPAV CS:GO: Pre-Match Stress",
    "cepav_excitement": "CEPAV CS:GO: Excitement",
    "ceap360vr_valence": "CEAP-360VR: Affect Valence",
    "ceap360vr_arousal": "CEAP-360VR: Affect Arousal",
    "smarted_valence": "SMARTED: Emotion Valence",
    "smarted_arousal_vs_rest": "SMARTED: Arousal vs. Rest",
    "exam_stress_stakes": "Exam Stress: Final vs. Mid.",
    "drivedb_stress": "DriveDB: Driving Stress (3-cl)",
    "wesad_stress_vs_baseline": "WESAD: Stress vs. Baseline",
    "wesad_amusement_vs_baseline": "WESAD: Amusement vs. Base.",
    "wesad_3class": "WESAD: 3-Class Affect/Stress",
    "case_high_arousal_vs_relaxed": "CASE: High Arousal vs. Relax",
    "case_arousal": "CASE: Affect Arousal",
    "case_valence": "CASE: Affect Valence",
    "emowear_arousal": "EmoWear: Affect Arousal",
    "emowear_valence": "EmoWear: Affect Valence",
    "swell_stress_vs_neutral": "SWELL-KW: Stress vs. Neutral",
    "swell_3class": "SWELL-KW: 3-Class Knowledge",
}

APRIORI_STYLE = {
    "Regime II-C (Near-Chance / Signal Floor)": ("#7F7F7F", "s", "Regime II-C (Near-Chance)"),
    "Regime I (BPM-Dominant / Multimodal Null Gain)": ("#E69F00", "^", "Regime I (BPM-Dominant)"),
    "Regime II-R (Discriminative Cardiac-Required)": ("#D55E00", "P", "Regime II-R (Cardiac-Required)"),
    "Regime II-U (Discriminative, Equivalence Inconclusive)": ("#0072B2", "o", "Regime II-U (Equiv. Inconclusive)"),
    "Regime III-N (BPM Non-Contributory / Bimodal-Only)": ("#009E73", "D", "Regime III-N (BPM Non-Contrib.)"),
    "Regime III-R (True Scalar-BPM Redundancy)": ("#882255", "*", "Regime III-R (Redundant, Artifact Only)"),
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig1_regime_landscape(
    all_cond_12: list[dict],
    wesad_st1: list[dict],
    new_st1_7: list[dict],
    reg_v4_st1: list[dict],
) -> None:
    combined = list(all_cond_12) + list(wesad_st1) + list(new_st1_7)
    ap_map = {r["condition"]: r["regime_v3"] for r in reg_v4_st1}

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 5.65), gridspec_kw={"width_ratios": [1.10, 1.12], "wspace": 0.25}
    )

    y_pos = np.arange(len(combined))
    labels = [SHORT_NAMES.get(r["condition"], r["condition"]) for r in combined]
    deltas = [r["macro_f1_inference"]["delta_del"] for r in combined]
    lo = [r["macro_f1_inference"]["delta_del"] - r["macro_f1_inference"]["delta_del_ci95"][0] for r in combined]
    hi = [r["macro_f1_inference"]["delta_del_ci95"][1] - r["macro_f1_inference"]["delta_del"] for r in combined]
    vregs = [ap_map[r["condition"]] for r in combined]

    ax1.axvspan(-0.03, 0.03, color="#009E73", alpha=0.12)
    ax1.axvline(0.0, color="#333333", linestyle="--", linewidth=0.9)
    ax1.axhline(11.5, color="#888888", linestyle="-.", linewidth=0.75, alpha=0.7)
    ax1.axhline(14.5, color="#888888", linestyle="-.", linewidth=0.75, alpha=0.7)

    for i in range(len(combined)):
        col, mk, _ = APRIORI_STYLE[vregs[i]]
        ax1.errorbar(
            deltas[i], y_pos[i], xerr=[[max(0.0, lo[i])], [max(0.0, hi[i])]],
            fmt=mk, color=col, ecolor=col, elinewidth=1.35, capsize=2.8,
            markersize=5.4, markeredgecolor="black", markeredgewidth=0.45,
        )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=7.2)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.095, 0.235)
    ax1.set_xlabel(r"Paired Deletion Contrast $\Delta_{\mathrm{del}} = \mathrm{F1}_{\mathrm{full}} - \mathrm{F1}_{\mathrm{noBPM}}$ (95% CI)", fontsize=8.4)
    ax1.set_title("(a) BPM Removal Impact & TOST SESOI Across 22 Conditions", fontsize=9.2)
    ax1.grid(axis="x", linestyle=":", alpha=0.45)

    stage1_regimes = [
        "Regime II-C (Near-Chance / Signal Floor)",
        "Regime I (BPM-Dominant / Multimodal Null Gain)",
        "Regime II-R (Discriminative Cardiac-Required)",
        "Regime II-U (Discriminative, Equivalence Inconclusive)",
        "Regime III-N (BPM Non-Contributory / Bimodal-Only)",
    ]
    handles = [
        plt.Line2D([0], [0], marker=APRIORI_STYLE[r][1], color="w", markerfacecolor=APRIORI_STYLE[r][0],
                   markeredgecolor="black", markeredgewidth=0.5, markersize=5.8, label=APRIORI_STYLE[r][2])
        for r in stage1_regimes
    ]
    handles.append(mpatches.Patch(facecolor="#009E73", alpha=0.18, label=r"TOST $\pm 0.03$ SESOI (0/22 III-R)"))
    ax1.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.99, 0.085), frameon=True, framealpha=0.95, fontsize=6.4)

    # Panel (b): Multimodal Value-Added vs BalAcc Margin over Uniform Chance 1/K
    d_add = [r["macro_f1_inference"]["delta_add"] for r in combined]
    bal_m = [
        float(r["metrics"]["full"]["balanced_accuracy"]) - (1.0 / float(r["n_classes"]))
        for r in combined
    ]
    # Annotate only the 11 discriminative conditions individually; group the 11 floor tasks cleanly
    disc_offsets = {
        "wesad_stress_vs_baseline": (-62, -6),
        "wesad_3class": (12, 10),
        "wesad_amusement_vs_baseline": (-50, -20),
        "case_valence": (-24, 28),
        "smarted_arousal_vs_rest": (18, 8),
        "cepav_stress": (-34, 28),
        "exam_stress_stakes": (-50, 12),
        "smerdov_pvp_vs_pvc": (4, 38),
        "drivedb_stress": (56, 4),
        "case_high_arousal_vs_relaxed": (42, -16),
        "case_arousal": (-58, 6),
    }
    short_tags = {
        "smerdov_pvp_vs_pvc": "Sm:PvP",
        "cepav_stress": "CP:Stress",
        "smarted_arousal_vs_rest": "SM:Aro",
        "exam_stress_stakes": "Exam",
        "drivedb_stress": "Drive",
        "wesad_stress_vs_baseline": "WES:Stress",
        "wesad_amusement_vs_baseline": "WES:Amuse",
        "wesad_3class": "WES:3-cl",
        "case_high_arousal_vs_relaxed": "CS:HAR",
        "case_arousal": "CS:Aro",
        "case_valence": "CS:Val",
    }
    for i in range(len(combined)):
        cname = combined[i]["condition"]
        col, mk, _ = APRIORI_STYLE[vregs[i]]
        ax2.scatter(d_add[i], bal_m[i], color=col, marker=mk, s=52, edgecolor="black", linewidth=0.5, zorder=3)
        if cname in disc_offsets:
            ox, oy = disc_offsets[cname]
            ax2.annotate(
                short_tags[cname],
                (d_add[i], bal_m[i]),
                xytext=(ox, oy),
                textcoords="offset points",
                fontsize=7.2,
                arrowprops=dict(arrowstyle="-", color="#555555", lw=0.65, shrinkA=0, shrinkB=3.5),
            )

    ax2.annotate(
        "11 Regime II-C Floor Tasks\n(Sm:Load/Perf, CP:Chal/Excit,\nCEAP-VR, SM:Val, EmoWear, SWELL)",
        xy=(0.015, -0.005),
        xytext=(0.175, -0.062),
        ha="center",
        va="center",
        fontsize=6.9,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F4F4F4", edgecolor="#7F7F7F", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#7F7F7F", lw=0.85, connectionstyle="arc3,rad=-0.12"),
    )

    ax2.axhline(0.03, color="#7F7F7F", linestyle="--", linewidth=0.9, label="Chance+SESOI Gate (+0.03 BalAcc)")
    ax2.axvline(0.0, color="#D55E00", linestyle=":", linewidth=0.9, label=r"Null Multimodal Gain ($\Delta_{\mathrm{add}}=0$)")
    ax2.set_ylim(-0.105, 0.435)
    ax2.set_xlim(-0.145, 0.315)
    ax2.set_xlabel(r"Multimodal Value-Added $\Delta_{\mathrm{add}} = \mathrm{F1}_{\mathrm{full}} - \mathrm{F1}_{\mathrm{BPM}}$", fontsize=8.4)
    ax2.set_ylabel(r"Balanced Accuracy Margin Over $1/K$ Chance", fontsize=8.4)
    ax2.set_title("(b) A-Priori Regime Space Across 10 Benchmarks", fontsize=9.2)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.6)

    fig.subplots_adjust(left=0.175, right=0.985, bottom=0.11, top=0.93)
    save_fig(fig, "fig1_regime_landscape")


def plot_fig2_hr_hrv_coupling(
    controls: dict,
    wesad: dict,
    baselines: list[dict],
    audit_v2: dict,
    audit_v3: dict,
    d10: dict,
    rv4: dict,
    r9_ctrl: dict,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), gridspec_kw={"width_ratios": [1.18, 1.05]})

    # Panel (a): Forward cross-validated R^2(BPM | HRV, EDA) across all 9 HRV+EDA benchmarks (CEPAV lacks EDA)
    r2_list = list(controls["hr_hrv_r2_coupling"]) + list(wesad["stage4_wesad"]["r2_coupling"])
    new_r2_map = {r["condition"]: r for r in rv4["stage4_coupling_algebraic"]}

    order = [
        ("smerdov_mental_load", "Smerdov (1 Hz)", "old"),
        ("drivedb_stress", "DriveDB (15.5 Hz)", "old"),
        ("ceap360vr_arousal", "CEAP-VR (E4 IBI)", "old"),
        ("smarted_arousal_vs_rest", "SMARTED (Band2)", "old"),
        ("exam_stress_stakes", "Exam (E4 IBI)", "old"),
        ("wesad_stress_vs_baseline", "WESAD Stress", "old"),
        ("wesad_3class", "WESAD 3-Cl", "old"),
        ("case_high_arousal_vs_relaxed", "CASE (ECG)", "new"),
        ("emowear_arousal", "EmoW. (Chest)", "new"),
        ("emowear_arousal_wrist_ppg", "EmoW. (PPG)", "new"),
        ("swell_stress_vs_neutral", "SWELL (1-min)", "new"),
    ]
    y = np.arange(len(order))
    h = 0.36
    r2_std, r2_cv = [], []
    for c, _lbl, src in order:
        if src == "old":
            r2_std.append(next(r["cv_r2_bpm"] for r in r2_list if r["condition"] == c and r["features"] == "Ln_rMSSD+EDA"))
            r2_cv.append(next(r["cv_r2_bpm"] for r in r2_list if r["condition"] == c and r["features"] == "Ln_cvRMSSD+EDA"))
        else:
            r2_std.append(new_r2_map[c]["cv_r2_bpm_ln_rmssd_eda"])
            r2_cv.append(new_r2_map[c]["cv_r2_bpm_ln_cvrmssd_eda"])

    ax1.barh(y - h / 2, r2_std, height=h, color="#D55E00", edgecolor="black", linewidth=0.42, label=r"Raw $\ln(\mathrm{rMSSD})$ (+EDA)")
    ax1.barh(y + h / 2, r2_cv, height=h, color="#009E73", edgecolor="black", linewidth=0.42, label=r"Cycle-Corrected $\ln(\mathrm{cvRMSSD})$ (+EDA)")
    ax1.axvline(0.0, color="#333333", linewidth=0.8)
    ax1.axhline(6.5, color="#888888", linestyle="-.", linewidth=0.75, alpha=0.7)
    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl, _ in order], fontsize=7.5)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.28, 0.88)
    ax1.set_xlabel(r"Cross-Validated $R^2(\mathrm{BPM} \mid \mathrm{HRV}, \mathrm{EDA})$")
    ax1.set_title(r"(a) HR-HRV Cycle-Length Coupling Audit Across 9 HRV+EDA Benchmarks")
    ax1.grid(axis="x", linestyle=":", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=6.6)

    # Panel (b): Pitfall #3 & #4 Normalization and Calibration Controls (10-Dataset Audit + Strictly Pre-Task Causal)
    st1 = json.loads((OUT_DIR / "results_all_conditions.json").read_text(encoding="utf-8"))
    st4 = audit_v3["stage4_controls_leakfree"]
    st2_tab = audit_v3["stage2_tabular_cvrmssd12"]
    rev_ctrl = json.loads((OUT_DIR / "results_reviewer_controls.json").read_text(encoding="utf-8"))
    f17a = r9_ctrl["f17a_strict_causal"]

    ex_orig = next(r for r in st1 if r["condition"] == "exam_stress_stakes")
    ex_new_alon = next(r for r in rev_ctrl["exam_stress_subj_eda_control"]["cbat_runs"] if r["model"] == "ALON")
    ex_new_rf = next(r for r in st4["exam_stress_subj_eda_tab"] if r["model"] == "RandomForest")

    cs_raw_alon = next(r for r in d10["stage1_new_7"] if r["condition"] == "case_high_arousal_vs_relaxed")
    cs_perclip_alon = next(r for r in d10["stage4_new"]["case_perclip_eda"] if r["model"] == "ALON")
    cs_causal_alon = next(r for r in f17a if r["condition"] == "case_har_strict_causal" and r["model"] == "ALON")
    cs_subjz_alon = next(r for r in d10["stage4_new"]["calibration_controls"] if r["condition"] == "case_high_arousal_vs_relaxed_subj_z" and r["model"] == "ALON")

    sm_raw_gmu = next(r for r in baselines if r["condition"] == "smarted_arousal_vs_rest" and r["model"] == "GMU")
    sm_z_gmu = next(r for r in st4["smarted_subj_z"] if r["condition"] == "smarted_all_subj_z" and r["model"] == "GMU")

    we_raw_xgb = next(r for r in st2_tab if r["condition"] == "wesad_stress_vs_baseline" and r["model"] == "XGBoost")
    we_cz_xgb = next(r for r in st4["wesad_causal_rest_z_tab"] if r["model"] == "XGBoost")
    we_z_xgb = next(r for r in st4["wesad_transductive_subj_z_tab"]
                    if r["condition"] == "wesad_stress_vs_baseline_subj_z" and r["model"] == "XGBoost")

    sw_raw_alon = next(r for r in d10["stage1_new_7"] if r["condition"] == "swell_stress_vs_neutral")
    sw_causal_alon = next(r for r in f17a if r["condition"] == "swell_stress_strict_causal_r1" and r["model"] == "ALON")
    sw_subjz_alon = next(r for r in d10["stage4_new"]["calibration_controls"] if r["condition"] == "swell_stress_vs_neutral_subj_z" and r["model"] == "ALON")

    # Distinct marker shape per regime (hollow for non-III regimes, filled for III-N / Artifact III-R)
    ctrl_items = [
        ("Exam: Per-File EDA (ALON)", ex_orig, "#D55E00", "^", False),
        ("Exam: Subj-EDA (ALON)", ex_new_alon, "#D55E00", "^", False),
        ("Exam: Subj-EDA (RF, 12-feat)", ex_new_rf, "#E69F00", "v", False),
        ("CASE HAR: Per-Clip EDA (ALON) *", cs_perclip_alon, "#882255", "*", True),
        ("CASE HAR: Subj-EDA (ALON)", cs_raw_alon, "#E69F00", "v", False),
        ("CASE HAR: Strict Causal (ALON)", cs_causal_alon, "#E69F00", "v", False),
        ("CASE HAR: Subj-Z (ALON)", cs_subjz_alon, "#E69F00", "v", False),
        ("SMARTED: Raw (GMU, Seq)", sm_raw_gmu, "#009E73", "D", True),
        ("SMARTED: Subj-Z (GMU, Seq)", sm_z_gmu, "#009E73", "D", True),
        ("WESAD Stress: Raw (XGB, 12-feat)", we_raw_xgb, "#0072B2", "o", False),
        ("WESAD Stress: Causal Z (XGB)", we_cz_xgb, "#D55E00", "^", False),
        ("WESAD Stress: Transd. Z (XGB)", we_z_xgb, "#D55E00", "^", False),
        ("SWELL-KW: Raw (ALON)", sw_raw_alon, "#7F7F7F", "s", False),
        ("SWELL-KW: Strict Causal R1 (ALON)", sw_causal_alon, "#E69F00", "v", False),
        ("SWELL-KW: Subj-Z (ALON)", sw_subjz_alon, "#D55E00", "^", False),
    ]
    yp = np.arange(len(ctrl_items))
    ax2.axvspan(-0.03, 0.03, color="#009E73", alpha=0.12)
    ax2.axvline(0.0, color="#333333", linestyle="--", linewidth=0.85)
    for i, (_lbl, row, col, mk, filled) in enumerate(ctrl_items):
        inf = row["macro_f1_inference"]
        dd = inf["delta_del"]
        c_lo, c_hi = inf["delta_del_ci95"]
        ax2.errorbar(
            dd, i, xerr=[[max(0.0, dd - c_lo)], [max(0.0, c_hi - dd)]],
            fmt=mk, color=col, ecolor=col, elinewidth=1.3, capsize=2.8,
            markersize=6.2 if mk == "*" else 5.0,
            markerfacecolor=col if filled else "white",
            markeredgecolor="black" if filled else col,
            markeredgewidth=1.25 if not filled else 0.5, zorder=3,
        )
    ax2.set_yticks(yp)
    ax2.set_yticklabels([lbl for lbl, _, _, _, _ in ctrl_items], fontsize=6.4)
    ax2.set_ylim(len(ctrl_items) - 0.3, -2.9)
    ax2.set_xlim(-0.165, 0.325)
    ax2.set_xlabel(r"Paired Deletion Contrast $\Delta_{\mathrm{del}}$ (95% CI)")
    ax2.set_title("(b) Pitfall #3 & #4 EDA and Causal Calibration Controls")
    ax2.grid(axis="x", linestyle=":", alpha=0.45)
    h2 = [
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#882255", markeredgecolor="black", markeredgewidth=0.5, markersize=6.8, label="Regime III-R (CASE Artifact)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#009E73", markeredgecolor="black", markeredgewidth=0.5, markersize=4.8, label="Regime III-N (Non-Contrib.)"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="white", markeredgecolor="#D55E00", markeredgewidth=1.2, markersize=5.0, label="Regime II-R (Cardiac-Req.)"),
        plt.Line2D([0], [0], marker="v", color="w", markerfacecolor="white", markeredgecolor="#E69F00", markeredgewidth=1.2, markersize=5.0, label="Regime I (BPM-Dom.)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#0072B2", markeredgewidth=1.2, markersize=4.8, label="Regime II-U (Inconc.)"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="white", markeredgecolor="#7F7F7F", markeredgewidth=1.2, markersize=4.6, label="Regime II-C (Floor)"),
    ]
    ax2.legend(handles=h2, loc="upper left", ncol=2, frameon=True, framealpha=0.95, fontsize=5.15, columnspacing=0.8, handletextpad=0.35)

    fig.tight_layout()
    save_fig(fig, "fig2_hr_hrv_coupling")


def plot_fig3_baselines_and_ablations(
    baselines: list[dict],
    wesad: dict,
    rev_ctrl: dict,
    audit_v3: dict,
    d10: dict,
    rv4: dict,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.25), gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.42})

    models_order = ["Zero-R", "SVM-RBF", "RandomForest", "XGBoost", "CNN-BiLSTM", "MM-Transformer", "GMU", "ALON"]
    tab_set = {"SVM-RBF", "RandomForest", "XGBoost"}
    all_base = (
        list(audit_v3["stage2_tabular_cvrmssd12"])
        + [r for r in (list(baselines) + list(wesad["stage2_wesad"])) if r["model"] not in tab_set]
        + list(d10["stage2_new_3targets"])
    )
    # Full 8 Stage-2 primary targets across the 10-dataset corpus (heatmap layout removes bar/legend crowding)
    targets = [
        ("smerdov_mental_load", "Sm:Load (5-cl)"),
        ("ceap360vr_arousal", "VR:Arousal"),
        ("smarted_arousal_vs_rest", "SM:Arousal"),
        ("wesad_stress_vs_baseline", "WES:Stress"),
        ("wesad_3class", "WES:3-Class"),
        ("case_high_arousal_vs_relaxed", "CS:HAR"),
        ("emowear_arousal", "EW:Arousal"),
        ("swell_stress_vs_neutral", "SW:Stress"),
    ]
    mat = np.zeros((len(targets), len(models_order)), dtype=float)
    for ti, (tkey, _tlbl) in enumerate(targets):
        for mi, m in enumerate(models_order):
            row = next((r for r in all_base if r["condition"] == tkey and r["model"] == m), None)
            mat[ti, mi] = row["metrics"]["noBPM"]["macro_f1"] if row else 0.0

    im = ax1.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0.10, vmax=0.92)
    for ti in range(len(targets)):
        for mi in range(len(models_order)):
            v = mat[ti, mi]
            txt_col = "white" if v >= 0.56 else "#111111"
            ax1.text(mi, ti, f"{v:.3f}", ha="center", va="center", color=txt_col, fontsize=6.7, fontweight="semibold" if (ti == 2 and mi == 6) else "normal")

    # Subtle highlight box around Stage-2 BH-FDR Regime III-N anchor (SM:Arousal, GMU)
    rect_iiin = mpatches.Rectangle((6 - 0.48, 2 - 0.48), 0.96, 0.96, fill=False, edgecolor="#D55E00", linewidth=1.8, linestyle="--")
    ax1.add_patch(rect_iiin)

    ax1.set_xticks(np.arange(len(models_order)))
    ax1.set_xticklabels(models_order, rotation=28, ha="right", fontsize=7.4)
    ax1.set_yticks(np.arange(len(targets)))
    ax1.set_yticklabels([lbl for _, lbl in targets], fontsize=7.5)
    ax1.set_title(r"(a) $\mathrm{noBPM}$ Macro-F1 Across All 8 Stage-2 Targets (Dashed: FDR III-N)")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.03)
    cbar.ax.tick_params(labelsize=6.8)
    cbar.set_label("Pooled Macro-F1", fontsize=7.6)

    # Panel (b): Complete 21 Direct Paired Ablation Interaction Contrasts Delta-Delta_del (95% CI)
    new_ic = []
    for r in rv4["stage3_new_interactions"]:
        rr = dict(r)
        rr["variant"] = r["variant_removed"]
        new_ic.append(rr)
    ic_all = list(rev_ctrl["alon_paired_interaction_contrasts"]) + list(wesad["stage3_wesad"]["paired_interactions"]) + new_ic

    show_specs = [
        ("smerdov_mental_load", "ALON_wo_GATv2", "Sm:Load | w/o GATv2", "#0072B2"),
        ("smerdov_mental_load", "ALON_wo_HSIC", "Sm:Load | w/o HSIC", "#0072B2"),
        ("smerdov_mental_load", "ALON_wo_Adv", "Sm:Load | w/o DANN", "#0072B2"),
        ("ceap360vr_arousal", "ALON_wo_GATv2", "VR:Aro | w/o GATv2", "#E69F00"),
        ("ceap360vr_arousal", "ALON_wo_HSIC", "VR:Aro | w/o HSIC", "#E69F00"),
        ("ceap360vr_arousal", "ALON_wo_Adv", "VR:Aro | w/o DANN", "#E69F00"),
        ("smarted_arousal_vs_rest", "ALON_wo_GATv2", "SM:Aro | w/o GATv2", "#009E73"),
        ("smarted_arousal_vs_rest", "ALON_wo_HSIC", "SM:Aro | w/o HSIC", "#009E73"),
        ("smarted_arousal_vs_rest", "ALON_wo_Adv", "SM:Aro | w/o DANN", "#009E73"),
        ("wesad_stress_vs_baseline", "ALON_wo_GATv2", "WES:Stress | w/o GATv2", "#56B4E9"),
        ("wesad_stress_vs_baseline", "ALON_wo_HSIC", "WES:Stress | w/o HSIC", "#56B4E9"),
        ("wesad_stress_vs_baseline", "ALON_wo_Adv", "WES:Stress | w/o DANN", "#56B4E9"),
        ("wesad_3class", "ALON_wo_GATv2", "WES:3cl | w/o GATv2", "#CC79A7"),
        ("wesad_3class", "ALON_wo_HSIC", "WES:3cl | w/o HSIC", "#CC79A7"),
        ("wesad_3class", "ALON_wo_Adv", "WES:3cl | w/o DANN", "#CC79A7"),
        ("case_high_arousal_vs_relaxed", "ALON_wo_GATv2", "CS:HAR | w/o GATv2", "#D55E00"),
        ("case_high_arousal_vs_relaxed", "ALON_wo_HSIC", "CS:HAR | w/o HSIC", "#D55E00"),
        ("case_high_arousal_vs_relaxed", "ALON_wo_Adv", "CS:HAR | w/o DANN", "#D55E00"),
        ("case_valence", "ALON_wo_GATv2", "CS:Val | w/o GATv2", "#882255"),
        ("case_valence", "ALON_wo_HSIC", "CS:Val | w/o HSIC", "#882255"),
        ("case_valence", "ALON_wo_Adv", "CS:Val | w/o DANN", "#882255"),
    ]
    yp = np.arange(len(show_specs))
    ax2.axvline(0.0, color="#333333", linestyle="--", linewidth=0.9)
    for i, (ckey, vkey, lbl, col) in enumerate(show_specs):
        row = next(r for r in ic_all if r["condition"] == ckey and r["variant"] == vkey)
        dd = row["diff_in_delta_del"]
        c_lo, c_hi = row["diff_in_delta_del_ci95"]
        ax2.errorbar(
            dd, i, xerr=[[max(0.0, dd - c_lo)], [max(0.0, c_hi - dd)]],
            fmt="o", color=col, ecolor=col, elinewidth=1.2, capsize=2.3,
            markersize=4.4, markeredgecolor="black", markeredgewidth=0.4,
        )
    ax2.set_yticks(yp)
    ax2.set_yticklabels([lbl for _, _, lbl, _ in show_specs], fontsize=6.4)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.072, 0.058)
    ax2.set_xlabel(r"Paired Interaction $\Delta\Delta_{\mathrm{del}} = \Delta_{\mathrm{del}}(\mathrm{Full}) - \Delta_{\mathrm{del}}(\mathrm{Var})$ (95% CI)")
    ax2.set_title(r"(b) All 21 Paired Ablation Contrasts (7 Tasks, 5 Corpora; 0/21 Sig.)")
    ax2.grid(axis="x", linestyle=":", alpha=0.45)

    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.14, top=0.91)
    save_fig(fig, "fig3_baselines_and_ablations")


def plot_figS1_window_horizon(controls: dict, wesad: dict) -> None:
    rows = list(controls["window_horizon_sweep"])
    w_rows = []
    for r in wesad["stage4_wesad"]["window_horizon_sweep"]:
        rr = dict(r)
        rr["base_condition"] = "wesad_stress_vs_baseline"
        rr["window_s"] = int(r["win_s"])
        w_rows.append(rr)
    all_rows = rows + w_rows

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0))
    bases = [
        ("smerdov_mental_load", "Smerdov LoL: Mental Load", "#0072B2", "o"),
        ("ceap360vr_arousal", "CEAP-360VR: Affect Arousal", "#E69F00", "s"),
        ("smarted_arousal_vs_rest", "SMARTED: Arousal vs. Rest", "#009E73", "^"),
        ("wesad_stress_vs_baseline", "WESAD: Stress vs. Baseline", "#D55E00", "D"),
    ]
    for idx, (bkey, blbl, col, mk) in enumerate(bases):
        sub = sorted([r for r in all_rows if r["base_condition"] == bkey], key=lambda x: x["window_s"])
        ws = np.array([r["window_s"] for r in sub], dtype=float)
        ws_j = ws + (idx - 1.5) * 0.45
        f1_full = [r["metrics"]["full"]["macro_f1"] for r in sub]
        f1_nobpm = [r["metrics"]["noBPM"]["macro_f1"] for r in sub]
        d_del = [r["macro_f1_inference"]["delta_del"] for r in sub]
        ci90 = [r["macro_f1_inference"]["tost_ci90"] for r in sub]
        tost_ok = [bool(r["macro_f1_inference"]["tost_equivalent"]) for r in sub]

        ax1.plot(ws, f1_full, marker=mk, color=col, linewidth=1.6, label=blbl)
        ax1.plot(ws, f1_nobpm, marker=mk, color=col, linestyle="--", linewidth=1.2, alpha=0.75)

        ax2.plot(ws_j, d_del, color=col, linewidth=1.5, label=blbl)
        for wi, dd, (c_lo, c_hi), ok in zip(ws_j, d_del, ci90, tost_ok):
            ax2.errorbar(
                wi, dd,
                yerr=[[max(0.0, dd - c_lo)], [max(0.0, c_hi - dd)]],
                fmt=mk, color=col, ecolor=col, elinewidth=1.0, capsize=2.5,
                alpha=0.95 if ok else 0.78, markersize=5.8,
                markerfacecolor=col if ok else "white", markeredgecolor=col, markeredgewidth=1.4, zorder=4,
            )

    ax1.set_xticks([10, 20, 30, 60])
    ax1.set_ylim(0.10, 0.98)
    ax1.set_xlabel("Analysis Window Horizon $W$ (seconds)")
    ax1.set_ylabel("Pooled Macro-F1")
    ax1.set_title("(a) Decoding Performance vs. Window Horizon")
    ax1.grid(True, linestyle=":", alpha=0.45)
    h1, _ = ax1.get_legend_handles_labels()
    h1.extend([
        plt.Line2D([0], [0], color="#333333", linestyle="-", lw=1.5, label="Solid: Full"),
        plt.Line2D([0], [0], color="#333333", linestyle="--", lw=1.2, label="Dashed: noBPM"),
    ])
    ax1.legend(handles=h1, loc="center right", bbox_to_anchor=(0.99, 0.28), ncol=2, frameon=True, framealpha=0.95, fontsize=6.0)

    ax2.axhspan(-0.03, 0.03, color="#009E73", alpha=0.12, label=r"TOST $\pm 0.03$ SESOI")
    ax2.axhline(0.0, color="#333333", linestyle="--", linewidth=0.8)
    ax2.set_xticks([10, 20, 30, 60])
    ax2.set_ylim(-0.075, 0.155)
    ax2.set_xlabel("Analysis Window Horizon $W$ (seconds)")
    ax2.set_ylabel(r"$\Delta_{\mathrm{del}}$ with 90% TOST CI")
    ax2.set_title("(b) BPM Removal Sensitivity Across Horizons")
    ax2.grid(True, linestyle=":", alpha=0.45)
    h2, _ = ax2.get_legend_handles_labels()
    h2.extend([
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#333333", markeredgecolor="#333333", markersize=5.8, label="Filled: TOST Pass"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#333333", markeredgewidth=1.3, markersize=5.8, label="Open: TOST Fail"),
    ])
    ax2.legend(handles=h2, loc="upper left", ncol=2, frameon=True, framealpha=0.95, fontsize=6.2)

    fig.tight_layout()
    save_fig(fig, "figS1_window_horizon")


def plot_figS2_ambulatory_and_calibration(
    conc: dict,
    d10: dict,
    wesad: dict,
    audit_v2: dict,
    audit_v3: dict,
    r9_ctrl: dict,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.25), gridspec_kw={"width_ratios": [0.95, 1.28]})

    # Panel (a): EmoWear BH3 Chest ECG vs Empatica E4 Wrist PPG Concordance
    sv = conc["seated_video"]
    wk = conc["ambulatory_walking"]
    metrics_lbl = ["E4 IBI Coverage\n(Proportion)", r"HR Concordance ($r$)" + "\nECG vs. PPG", r"HR MAE / 20" + "\n(BPM / 20)"]
    seated_vals = [sv["mean_e4_ibi_coverage"], sv["hr_bpm_ecg_vs_ppg"]["r"], sv["hr_bpm_ecg_vs_ppg"]["mae"] / 20.0]
    walk_vals = [wk["mean_e4_ibi_coverage"], wk["hr_bpm_ecg_vs_ppg"]["r"], wk["hr_bpm_ecg_vs_ppg"]["mae"] / 20.0]

    x1 = np.arange(len(metrics_lbl))
    w1 = 0.35
    b1 = ax1.bar(x1 - w1 / 2, seated_vals, width=w1, color="#0072B2", edgecolor="black", linewidth=0.45, label="Seated Video (n=1,776)")
    b2 = ax1.bar(x1 + w1 / 2, walk_vals, width=w1, color="#D55E00", edgecolor="black", linewidth=0.45, label="Ambulatory Walking (n=1,776)")
    for rect, raw_v in zip(b1, [sv["mean_e4_ibi_coverage"], sv["hr_bpm_ecg_vs_ppg"]["r"], sv["hr_bpm_ecg_vs_ppg"]["mae"]]):
        txt = f"{raw_v + 1e-9:.2f} BPM" if raw_v > 1.0 else f"{raw_v + 1e-9:.3f}"
        ax1.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.025, txt, ha="center", va="bottom", fontsize=6.4)
    for rect, raw_v in zip(b2, [wk["mean_e4_ibi_coverage"], wk["hr_bpm_ecg_vs_ppg"]["r"], wk["hr_bpm_ecg_vs_ppg"]["mae"]]):
        txt = f"{raw_v + 1e-9:.2f} BPM" if raw_v > 1.0 else f"{raw_v + 1e-9:.3f}"
        ax1.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.025, txt, ha="center", va="bottom", fontsize=6.4)

    ax1.set_xticks(x1)
    ax1.set_xticklabels(metrics_lbl, fontsize=7.0)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_ylabel("Proportion / Pearson r / Normalized MAE")
    ax1.set_title("(a) EmoWear Motion Collapse: Chest ECG vs. Wrist PPG")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.4)

    # Panel (b): Raw vs Strictly Pre-Task Causal Rest (F17a/Control E) vs Transductive Subj-Z across WESAD, CASE HAR, SWELL-KW
    f17a = r9_ctrl["f17a_strict_causal"]
    we_raw = next(r for r in wesad["stage1_wesad"] if r["condition"] == "wesad_stress_vs_baseline")
    we_cc = next(r for r in audit_v2["control_e_causal_wesad_and_svm_parity"]["causal_rest_center"]
                 if r["condition"] == "wesad_stress_causal_rest_center" and r["model"] == "ALON")
    we_tz = next(r for r in wesad["stage4_wesad"]["within_subject_zscore_controls"]
                 if r["condition"] == "wesad_stress_vs_baseline_subj_z" and r["model"] == "ALON")

    cs_raw = next(r for r in d10["stage1_new_7"] if r["condition"] == "case_high_arousal_vs_relaxed")
    cs_cc = next(r for r in f17a if r["condition"] == "case_har_strict_causal" and r["model"] == "ALON")
    cs_tz = next(r for r in d10["stage4_new"]["calibration_controls"] if r["condition"] == "case_high_arousal_vs_relaxed_subj_z" and r["model"] == "ALON")

    sw_raw = next(r for r in d10["stage1_new_7"] if r["condition"] == "swell_stress_vs_neutral")
    sw_cc = next(r for r in f17a if r["condition"] == "swell_stress_strict_causal_r1" and r["model"] == "ALON")
    sw_tz = next(r for r in d10["stage4_new"]["calibration_controls"] if r["condition"] == "swell_stress_vs_neutral_subj_z" and r["model"] == "ALON")

    cal_specs = [
        ("WESAD\nRaw", we_raw),
        ("WESAD\nStrict Causal", we_cc),
        ("WESAD\nSubj-Z", we_tz),
        ("CASE\nRaw", cs_raw),
        ("CASE\nStrict Causal", cs_cc),
        ("CASE\nSubj-Z", cs_tz),
        ("SWELL\nRaw", sw_raw),
        ("SWELL\nCausal R1", sw_cc),
        ("SWELL\nSubj-Z", sw_tz),
    ]
    x2 = np.arange(len(cal_specs))
    w2 = 0.25
    f1_full = [r["metrics"]["full"]["macro_f1"] for _, r in cal_specs]
    f1_bpm = [r["metrics"]["BPM"]["macro_f1"] for _, r in cal_specs]
    f1_nobpm = [r["metrics"]["noBPM"]["macro_f1"] for _, r in cal_specs]

    ax2.bar(x2 - w2, f1_full, width=w2 * 0.92, color="#0072B2", edgecolor="black", linewidth=0.35, label="Full Trimodal")
    ax2.bar(x2, f1_bpm, width=w2 * 0.92, color="#E69F00", edgecolor="black", linewidth=0.35, label="BPM-Only")
    ax2.bar(x2 + w2, f1_nobpm, width=w2 * 0.92, color="#009E73", edgecolor="black", linewidth=0.35, label="noBPM (HRV+EDA)")
    ax2.axvline(2.5, color="#888888", linestyle="-.", linewidth=0.75, alpha=0.7)
    ax2.axvline(5.5, color="#888888", linestyle="-.", linewidth=0.75, alpha=0.7)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for lbl, _ in cal_specs], fontsize=5.8)
    ax2.set_ylim(0.35, 1.05)
    ax2.set_ylabel("ALON Pooled Macro-F1")
    ax2.set_title("(b) Strictly Pre-Task Causal vs. Transductive Subj-Z Calibration")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper right", ncol=3, frameon=True, framealpha=0.95, fontsize=6.0)

    fig.tight_layout()
    save_fig(fig, "figS2_ambulatory_calibration")


def main() -> None:
    all_cond = json.loads((OUT_DIR / "results_all_conditions.json").read_text(encoding="utf-8"))
    baselines = json.loads((OUT_DIR / "results_baselines.json").read_text(encoding="utf-8"))
    controls = json.loads((OUT_DIR / "results_controls.json").read_text(encoding="utf-8"))
    rev_ctrl = json.loads((OUT_DIR / "results_reviewer_controls.json").read_text(encoding="utf-8"))
    wesad = json.loads((OUT_DIR / "results_wesad.json").read_text(encoding="utf-8"))
    audit_v2 = json.loads((OUT_DIR / "results_audit_v2.json").read_text(encoding="utf-8"))
    audit_v3 = json.loads((OUT_DIR / "results_audit_v3_tabular.json").read_text(encoding="utf-8"))
    d10 = json.loads((OUT_DIR / "results_10datasets.json").read_text(encoding="utf-8"))
    rv4 = json.loads((OUT_DIR / "results_regime_v4_10ds.json").read_text(encoding="utf-8"))
    r9_ctrl = json.loads((OUT_DIR / "results_reviewer9_controls.json").read_text(encoding="utf-8"))
    conc_path = OUT_DIR / "emowear_ambulatory_concordance.json"
    if not conc_path.exists():
        conc_path = OUT_DIR / "features" / "emowear_ambulatory_concordance.json"
    conc = json.loads(conc_path.read_text(encoding="utf-8"))

    plot_fig1_regime_landscape(all_cond, wesad["stage1_wesad"], d10["stage1_new_7"], rv4["stage1_22_conditions"])
    plot_fig2_hr_hrv_coupling(controls, wesad, baselines, audit_v2, audit_v3, d10, rv4, r9_ctrl)
    plot_fig3_baselines_and_ablations(baselines, wesad, rev_ctrl, audit_v3, d10, rv4)
    plot_figS1_window_horizon(controls, wesad)
    plot_figS2_ambulatory_and_calibration(conc, d10, wesad, audit_v2, audit_v3, r9_ctrl)
    print(f"Generated 5 updated vector PDF + 300 DPI PNG figures in {FIG_DIR}")


if __name__ == "__main__":
    main()

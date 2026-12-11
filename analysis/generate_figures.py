"""Generate authentic IEEE Transactions publication figures using garrettj403/SciencePlots
('science' + 'ieee' + 'no-latex' style: Times New Roman / STIX math serif typography, full
four-spine boxed scientific frames, inward ticks on all sides, 600 DPI PNG + vector PDF,
and grayscale-safe marker/hatching redundancy) from frozen verified JSON results across
the 10-dataset affective computing corpus, plus an IEEE Transactions Graphical Abstract (Fig. 0)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import numpy as np
import scienceplots  # noqa: F401  (registers 'science' & 'ieee' styles)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "analysis" / "out"
FIG_DIR = ROOT / "paper" / "figures"

# ---------------------------------------------------------------------------
# Authentic IEEE Transactions Visual Design System (SciencePlots 'ieee')
# ---------------------------------------------------------------------------
plt.style.use(["science", "ieee", "no-latex"])

INK = "#111111"          # Pure IEEE black-charcoal ink
SLATE = "#2E3440"        # Secondary labels
MUTED = "#555555"        # Muted annotations / floor rows
SPINE = "#000000"        # Classic IEEE crisp black axis box
GRID = "#D9DEE5"         # Fine scientific dotted grid
BAND_ALT = "#F7F8FA"     # Subtle academic zebra shading
SESOI_FILL = "#007F6E"   # Print-safe teal equivalence shading
SESOI_EDGE = "#00695C"   # Crisp equivalence threshold

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.2,
    "axes.titlesize": 9.4,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.labelsize": 8.8,
    "axes.labelcolor": INK,
    "axes.edgecolor": SPINE,
    "axes.linewidth": 0.65,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "xtick.labelsize": 7.9,
    "ytick.labelsize": 7.9,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.minor.visible": False,
    "ytick.minor.visible": False,
    "legend.fontsize": 7.4,
    "legend.frameon": True,
    "legend.edgecolor": "#444444",
    "legend.fancybox": False,
    "legend.framealpha": 0.96,
    "figure.dpi": 600,
    "savefig.dpi": 600,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

SHORT_NAMES = {
    "smerdov_mental_load": "Smerdov: Mental Load (5-cl)",
    "smerdov_pvp_vs_pvc": "Smerdov: PvP vs. PvC",
    "smerdov_performance": "Smerdov: Performance (5-cl)",
    "cepav_challenge_threat": "CEPAV: Challenge vs. Threat",
    "cepav_stress": "CEPAV: Pre-Match Stress",
    "cepav_excitement": "CEPAV: Excitement",
    "ceap360vr_valence": "CEAP-360VR: Valence",
    "ceap360vr_arousal": "CEAP-360VR: Arousal",
    "smarted_valence": "SMARTED: Valence",
    "smarted_arousal_vs_rest": "SMARTED: Arousal vs. Rest",
    "exam_stress_stakes": "Exam Stress: Midterm vs. Final",
    "drivedb_stress": "DriveDB: Driving Stress (3-cl)",
    "wesad_stress_vs_baseline": "WESAD: Stress vs. Baseline",
    "wesad_amusement_vs_baseline": "WESAD: Amusement vs. Base.",
    "wesad_3class": "WESAD: 3-Class Affect/Stress",
    "case_high_arousal_vs_relaxed": "CASE: High Arousal vs. Relaxed",
    "case_arousal": "CASE: Arousal",
    "case_valence": "CASE: Valence",
    "emowear_arousal": "EmoWear: Arousal",
    "emowear_valence": "EmoWear: Valence",
    "swell_stress_vs_neutral": "SWELL-KW: Stress vs. Neutral",
    "swell_3class": "SWELL-KW: 3-Class Work",
}

# Print-safe IEEE Transactions 6-Regime Palette (color + distinct marker redundancy)
# Tuple: (primary_color, soft_tint, edge_tint, marker, short_code, display_label)
REGIME_META = {
    "Regime II-R (Discriminative Cardiac-Required)": (
        "#C82423", "#FDF2F2", "#E5989B", "P", "II-R", "Regime II-R (HR-required)"
    ),
    "Regime I (BPM-Dominant / Multimodal Null Gain)": (
        "#C96A00", "#FFF8EE", "#E6B566", "^", "I", "Regime I (HR-adequate)"
    ),
    "Regime II-U (Discriminative, Equivalence Inconclusive)": (
        "#0C5DA5", "#F0F6FC", "#8FB8DE", "o", "II-U", "Regime II-U (inconclusive)"
    ),
    "Regime III-N (BPM Non-Contributory / Bimodal-Only)": (
        "#007F6E", "#EEF9F7", "#76C7BA", "D", "III-N", "Regime III-N (HR non-contributory)"
    ),
    "Regime II-C (Near-Chance / Signal Floor)": (
        "#666666", "#F7F7F7", "#BDBDBD", "s", "II-C", "Regime II-C (signal floor)"
    ),
    "Regime III-R (True Scalar-BPM Redundancy)": (
        "#7B2CBF", "#F8F0FF", "#C49AE8", "*", "III-R", "Regime III-R (true HR redundancy)"
    ),
}

REGIME_ORDER_FIG1 = [
    "Regime II-R (Discriminative Cardiac-Required)",
    "Regime I (BPM-Dominant / Multimodal Null Gain)",
    "Regime II-U (Discriminative, Equivalence Inconclusive)",
    "Regime III-N (BPM Non-Contributory / Bimodal-Only)",
    "Regime II-C (Near-Chance / Signal Floor)",
]


def add_ieee_panel_title(ax: plt.Axes, letter: str, title: str, y: float = 1.025) -> None:
    """Place a classic IEEE Transactions Times-serif '(a) Title' panel heading."""
    ax.text(
        0.0, y, f"({letter}) {title}",
        transform=ax.transAxes,
        fontsize=9.3, fontweight="bold", color=INK,
        va="bottom", ha="left",
    )


def _draw_rbox(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str = "#FFFFFF",
    ec: str = "#333333",
    lw: float = 0.75,
    ls: str = "-",
    rad: float = 0.40,
    zorder: int = 2,
) -> mpatches.FancyBboxPatch:
    box = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(box)
    return box


def _draw_tag(
    ax: plt.Axes,
    xc: float,
    yc: float,
    text: str,
    fc: str,
    ec: str,
    tc: str,
    fs: float = 6.7,
    bold: bool = True,
    pad: float = 0.14,
    zorder: int = 6,
) -> None:
    ax.text(
        xc, yc, text, ha="center", va="center",
        fontsize=fs, fontweight="bold" if bold else "normal", color=tc,
        bbox=dict(boxstyle=f"square,pad={pad}", facecolor=fc, edgecolor=ec, linewidth=0.65),
        zorder=zorder,
    )


def save_fig(fig: plt.Figure, stem: str, dpi: int = 600) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=dpi, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 0: IEEE Transactions Graphical Abstract (Gate 3 II-R -> Gate 4 I)
# ---------------------------------------------------------------------------
def plot_fig0_graphical_abstract(reg_v4_st1: list[dict]) -> None:
    """Create a 100% vector IEEE Transactions Graphical Abstract (Times serif / STIX math)."""
    counts = {}
    for r in reg_v4_st1:
        counts[r["regime_v3"]] = counts.get(r["regime_v3"], 0) + 1

    n_iic = counts.get("Regime II-C (Near-Chance / Signal Floor)", 0)
    n_iiir = counts.get("Regime III-R (True Scalar-BPM Redundancy)", 0)
    n_iiin = counts.get("Regime III-N (BPM Non-Contributory / Bimodal-Only)", 0)
    n_i = counts.get("Regime I (BPM-Dominant / Multimodal Null Gain)", 0)
    n_iir = counts.get("Regime II-R (Discriminative Cardiac-Required)", 0)
    n_iiu = counts.get("Regime II-U (Discriminative, Equivalence Inconclusive)", 0)
    n_tot = len(reg_v4_st1)

    fig, ax = plt.subplots(figsize=(14.4, 8.0))
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 58.0)
    ax.axis("off")

    # ---- TOP IEEE EDITORIAL HEADER (y = 51.8 .. 57.2) ----
    _draw_rbox(ax, 1.0, 51.8, 98.0, 5.4, fc="#0B2545", ec="#0B2545", lw=0.8, rad=0.45, zorder=2)
    ax.text(
        2.3, 55.25,
        "Is Heart Rate Ever Redundant?  Six-Regime Equivalence Partitioning Across 10 Corpora",
        ha="left", va="center", fontsize=11.4, fontweight="bold", color="#FFFFFF", zorder=4,
    )
    ax.text(
        2.3, 53.05,
        r"Subject-Disjoint Conditional BPM Ablation Test (CBAT)  $\cdot$  Symmetric Chance Gates  $\cdot$  $\pm 0.03$ Macro-F1 TOST  $\cdot$  10 Datasets ($N = 504$)",
        ha="left", va="center", fontsize=8.0, color="#D8E2EC", zorder=4,
    )
    _draw_rbox(ax, 73.2, 52.45, 24.8, 4.1, fc="#133A63", ec="#8FB8DE", lw=0.8, rad=0.35, zorder=3)
    ax.text(85.6, 55.35, "TRUE HR REDUNDANCY (REGIME III-R)", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color="#E6C6FF", zorder=4)
    ax.text(
        85.6, 53.55,
        f"{n_iiir}/{n_tot} Stage-1  \u00b7  0/56 Stage-2  \u00b7  0/99 Valid Stage-4",
        ha="center", va="center", fontsize=7.2, fontweight="bold", color="#FFFFFF", zorder=4,
    )

    # =========================================================================
    # ZONE 1 (LEFT, x = 1.0 .. 25.0): Multimodal Input & 4-Pitfall Audit
    # =========================================================================
    _draw_rbox(ax, 1.0, 2.2, 24.0, 48.2, fc="#FAFAFA", ec="#444444", lw=0.85, rad=0.45, zorder=1)
    _draw_rbox(ax, 1.7, 46.9, 22.6, 2.7, fc="#0B2545", ec="none", rad=0.3, zorder=3)
    ax.text(2.7, 48.25, "(1)  AUTONOMIC INPUTS & 4-PITFALL AUDIT", ha="left", va="center",
            fontsize=7.6, fontweight="bold", color="#FFFFFF", zorder=4)

    # Sub-card 1A: Authentic Scientific Waveforms (y = 30.8 .. 45.9)
    _draw_rbox(ax, 1.7, 30.8, 22.6, 15.1, fc="#FFFFFF", ec="#888888", lw=0.65, rad=0.35, zorder=2)
    ax.text(2.4, 44.7, "Autonomic Summary Streams", ha="left", va="center",
            fontsize=7.9, fontweight="bold", color=INK, zorder=4)

    t = np.linspace(0.0, 1.0, 260)
    wx = 2.4 + t * 11.2

    ecg = np.zeros_like(t)
    for c in (0.14, 0.44, 0.74):
        ecg += 0.14 * np.exp(-((t - (c - 0.055)) / 0.018) ** 2)
        ecg -= 0.18 * np.exp(-((t - (c - 0.014)) / 0.007) ** 2)
        ecg += 1.00 * np.exp(-((t - c) / 0.008) ** 2)
        ecg -= 0.28 * np.exp(-((t - (c + 0.016)) / 0.008) ** 2)
        ecg += 0.24 * np.exp(-((t - (c + 0.075)) / 0.025) ** 2)
    y_ecg = 40.9 + ecg * 1.9
    ax.fill_between(wx, 40.4, y_ecg, color="#FDE8E8", alpha=0.6, zorder=3)
    ax.plot(wx, y_ecg, color="#C82423", lw=1.2, zorder=4)
    ax.text(14.1, 42.35, "Scalar HR (BPM)", ha="left", va="center", fontsize=7.5, fontweight="bold", color="#C82423", zorder=4)
    ax.text(14.1, 40.95, "Chest ECG / PPG", ha="left", va="center", fontsize=6.7, color=MUTED, zorder=4)

    hrv = 0.45 * np.sin(2 * np.pi * 2.1 * t) + 0.25 * np.cos(2 * np.pi * 5.2 * t + 0.6)
    y_hrv = 37.1 + hrv * 1.05
    ax.fill_between(wx, 36.1, y_hrv, color="#E6F0FA", alpha=0.6, zorder=3)
    ax.plot(wx, y_hrv, color="#0C5DA5", lw=1.2, zorder=4)
    ax.scatter(wx[::32], y_hrv[::32], s=9, color="#0C5DA5", edgecolor="white", lw=0.4, zorder=5)
    ax.text(14.1, 37.9, "HRV Summary", ha="left", va="center", fontsize=7.5, fontweight="bold", color="#0C5DA5", zorder=4)
    ax.text(14.1, 36.45, r"$\ln\mathrm{rMSSD}$ / $\ln\mathrm{cvRMSSD}$", ha="left", va="center", fontsize=6.5, color=MUTED, zorder=4)

    tonic = 0.25 + 0.22 * t + 0.06 * np.sin(np.pi * t)
    phasic = np.zeros_like(t)
    for onset, amp in ((0.12, 0.85), (0.39, 1.05), (0.68, 0.72)):
        dt = np.maximum(0.0, t - onset)
        kern = np.where(t >= onset, np.exp(-dt / 0.08) - np.exp(-dt / 0.02), 0.0)
        phasic += amp * kern / (kern.max() + 1e-9)
    y_eda_t = 31.8 + tonic * 1.35
    y_eda_p = y_eda_t + phasic * 1.7
    ax.plot(wx, y_eda_t, color="#555555", lw=0.9, ls="--", zorder=3)
    ax.fill_between(wx, y_eda_t, y_eda_p, color="#D8F3EE", alpha=0.75, zorder=3)
    ax.plot(wx, y_eda_p, color="#007F6E", lw=1.2, zorder=4)
    ax.text(14.1, 33.4, "Convex EDA", ha="left", va="center", fontsize=7.5, fontweight="bold", color="#007F6E", zorder=4)
    ax.text(14.1, 32.0, "Phasic + Tonic", ha="left", va="center", fontsize=6.7, color=MUTED, zorder=4)

    # Sub-card 1B: 10 Public Corpora
    _draw_rbox(ax, 1.7, 20.6, 22.6, 9.2, fc="#FFFFFF", ec="#888888", lw=0.65, rad=0.35, zorder=2)
    ax.text(2.4, 28.65, r"10 Public Corpora ($N = 504$; 22 Tasks)", ha="left", va="center",
            fontsize=7.8, fontweight="bold", color=INK, zorder=4)
    domain_chips = [
        (2.3, 25.25, 10.4, 2.35, "#F0F6FC", "#0C5DA5", "Esports & VR", "Smerdov, CEPAV, CEAP"),
        (13.3, 25.25, 10.4, 2.35, "#FDF2F2", "#C82423", "Lab Stress & Exams", "WESAD, Exam Stress"),
        (2.3, 22.45, 10.4, 2.35, "#EEF9F7", "#007F6E", "Affective Video", "CASE, SMARTED"),
        (13.3, 22.45, 10.4, 2.35, "#FFF8EE", "#C96A00", "Real-World", "DriveDB, EmoWear, SWELL"),
    ]
    for cx, cy, cw, ch, cfc, cec, ctitle, csub in domain_chips:
        _draw_rbox(ax, cx, cy, cw, ch, fc=cfc, ec=cec, lw=0.6, rad=0.2, zorder=3)
        ax.text(cx + cw / 2, cy + 1.58, ctitle, ha="center", va="center", fontsize=6.8, fontweight="bold", color=cec, zorder=4)
        ax.text(cx + cw / 2, cy + 0.62, csub, ha="center", va="center", fontsize=6.1, color=SLATE, zorder=4)
    ax.text(13.0, 21.35, "Strict Subject-Disjoint Splits: LOSO / LODO / 5-Fold SGKF",
            ha="center", va="center", fontsize=6.5, fontweight="bold", color=SLATE, zorder=4)

    # Sub-card 1C: Four-Pitfall Audit Shield
    _draw_rbox(ax, 1.7, 3.1, 22.6, 16.5, fc="#FFFFFF", ec="#888888", lw=0.65, rad=0.35, zorder=2)
    ax.text(2.4, 18.4, "Four-Pitfall Leakage & Artifact Audit", ha="left", va="center",
            fontsize=7.8, fontweight="bold", color=INK, zorder=4)
    pitfalls = [
        ("#1", "1/15.5 Hz pseudo-RR", r"$\ln\mathrm{cvRMSSD}$ fix", "#FDF2F2", "#C82423"),
        ("#2", "Dual-HRV algebra leak", "Single-HRV 12-feat", "#FFF8EE", "#C96A00"),
        ("#3", "Per-clip EDA (3.46x)", "Within-subject EDA", "#F8F0FF", "#7B2CBF"),
        ("#4", "Transd. Z / PPG drop", "Causal pre-task rest", "#F0F6FC", "#0C5DA5"),
    ]
    for pi, (pid, pbad, pfix, pbg, pcol) in enumerate(pitfalls):
        py = 14.3 - pi * 3.55
        _draw_rbox(ax, 2.3, py, 21.4, 2.9, fc=pbg, ec="#CCCCCC", lw=0.55, rad=0.25, zorder=3)
        ax.text(3.25, py + 1.45, pid, ha="center", va="center", fontsize=6.8, fontweight="bold", color="white",
                bbox=dict(boxstyle="square,pad=0.16", facecolor=pcol, edgecolor="none"), zorder=4)
        ax.text(4.65, py + 1.45, pbad, ha="left", va="center", fontsize=6.6, fontweight="bold", color=INK, zorder=4)
        ax.text(13.85, py + 1.45, r"$\rightarrow$", ha="center", va="center", fontsize=8.0, fontweight="bold", color=pcol, zorder=4)
        ax.text(14.6, py + 1.45, pfix, ha="left", va="center", fontsize=6.5, fontweight="bold", color="#00695C", zorder=4)

    ax.annotate(
        "", xy=(27.3, 44.0), xytext=(25.1, 44.0),
        arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.36", color="#111111", lw=1.6),
        zorder=5,
    )

    # =========================================================================
    # ZONE 2 (CENTER, x = 27.4 .. 67.6): CBAT Refitting & Six-Regime Cascade
    # =========================================================================
    _draw_rbox(ax, 27.4, 2.2, 40.2, 48.2, fc="#FFFFFF", ec="#444444", lw=0.85, rad=0.45, zorder=1)
    _draw_rbox(ax, 28.1, 46.9, 38.8, 2.7, fc="#00695C", ec="none", rad=0.3, zorder=3)
    ax.text(29.1, 48.25, "(2)  CBAT REFITTING & ORDERED SIX-REGIME CASCADE", ha="left", va="center",
            fontsize=7.6, fontweight="bold", color="#FFFFFF", zorder=4)

    _draw_rbox(ax, 28.4, 40.1, 34.0, 5.8, fc="#FAFAFA", ec="#666666", lw=0.65, rad=0.35, zorder=2)
    ax.text(29.2, 44.85, "Matched Three-Arm LOCO Refitting (ALON + 7 Baselines)",
            ha="left", va="center", fontsize=7.5, fontweight="bold", color=INK, zorder=4)
    arms = [
        (29.1, 42.3, 10.3, 1.85, "#0C5DA5", "Full (HR+HRV+EDA)"),
        (40.25, 42.3, 10.3, 1.85, "#C96A00", "HR-Only (BPM)"),
        (51.4, 42.3, 10.3, 1.85, "#007F6E", "noBPM (HRV+EDA)"),
    ]
    for ax0, ay0, aw, ah, acol, albl in arms:
        _draw_rbox(ax, ax0, ay0, aw, ah, fc=acol, ec="none", rad=0.22, zorder=3)
        ax.text(ax0 + aw / 2, ay0 + ah / 2, albl, ha="center", va="center",
                fontsize=6.7, fontweight="bold", color="#FFFFFF", zorder=4)
    ax.text(
        45.4, 41.05,
        r"$\Delta_{\mathrm{add}} = \mathrm{F1}_{\mathrm{full}} - \mathrm{F1}_{\mathrm{BPM}}$"
        "     |     "
        r"$\Delta_{\mathrm{del}} = \mathrm{F1}_{\mathrm{full}} - \mathrm{F1}_{\mathrm{noBPM}}$",
        ha="center", va="center", fontsize=7.3, fontweight="bold", color=INK, zorder=4,
    )

    ax.annotate(
        "", xy=(39.7, 38.45), xytext=(39.7, 40.05),
        arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.28", color="#111111", lw=1.4),
        zorder=4,
    )

    # Card coordinates in Zone 3 (ordered matching non-crossing Gate 1 -> 2 -> 3[II-R] -> 4[I/II-U]!)
    card_h = 6.15
    card_gap = 1.02
    card_stride = card_h + card_gap
    card_y0 = [39.65 - k * card_stride for k in range(6)]
    card_yc = [y0 + card_h / 2.0 for y0 in card_y0]
    # Order: 0=II-C, 1=III-R, 2=III-N, 3=II-R (Gate 3!), 4=I (Gate 4 YES!), 5=II-U (Gate 4 NO!)

    def _draw_gate(x: float, y: float, w: float, h: float, step_tag: str, title: str, detail: str, border_col: str, bg_col: str) -> None:
        _draw_rbox(ax, x, y, w, h, fc=bg_col, ec=border_col, lw=0.95, rad=0.35, zorder=3)
        ax.text(
            x + 0.65, y + h - 0.85, step_tag,
            ha="left", va="center", fontsize=6.4, fontweight="bold", color="#FFFFFF",
            bbox=dict(boxstyle="square,pad=0.14", facecolor=border_col, edgecolor="none"),
            zorder=5,
        )
        ax.text(x + 4.9, y + h - 0.88, title, ha="left", va="center",
                fontsize=7.5, fontweight="bold", color=INK, zorder=5)
        ax.text(x + w / 2.0, y + 1.25, detail, ha="center", va="center",
                fontsize=6.75, color=SLATE, zorder=5)

    _draw_gate(
        28.6, 33.8, 22.2, 4.6, "GATE 1", "Full Model Beats Chance?",
        r"$\mathrm{Disc}(\mathrm{full})$: $\mathrm{BalAcc} > 1/K + 0.03$,  $\mathrm{QWK} \geq 0.05$" + "\n"
        + r"AND $\mathrm{F1}_{\mathrm{full}} - \mathrm{F1}_{\mathrm{Zero\text{-}R}} > 0.03$",
        border_col="#444444", bg_col="#FAFAFA",
    )
    _draw_gate(
        28.6, 25.0, 22.2, 5.7, "GATE 2", "Multimodal Gain + TOST?",
        r"$\Delta_{\mathrm{add}} > +0.03$ (BH-FDR $q < 0.05$)" + "\n"
        + r"AND $\pm 0.03$ TOST ($90\%\ \mathrm{CI} \subset (-0.03, +0.03)$) + integrity",
        border_col="#007F6E", bg_col="#EEF9F7",
    )
    _draw_rbox(ax, 53.2, 26.8, 11.4, 6.4, fc="#F8F0FF", ec="#7B2CBF", lw=0.95, rad=0.35, zorder=3)
    ax.text(58.9, 32.1, "GATE 2b", ha="center", va="center", fontsize=6.3, fontweight="bold", color="#FFFFFF",
            bbox=dict(boxstyle="square,pad=0.14", facecolor="#7B2CBF", edgecolor="none"), zorder=5)
    ax.text(58.9, 30.15, "HR-Only Beats\nChance?", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=INK, zorder=5)
    ax.text(58.9, 27.85, r"$\mathrm{Disc}(\mathrm{BPM})$", ha="center", va="center",
            fontsize=7.1, fontweight="bold", color="#7B2CBF", zorder=5)

    # Gate 3 = HR Removal Hurts Decoding? -> Regime II-R (HR-Required)
    _draw_gate(
        28.6, 18.6, 22.2, 4.5, "GATE 3", "HR Removal Hurts Decoding?",
        r"$\Delta_{\mathrm{del}} > +0.03$  AND  $p_{\mathrm{perm,del}} < 0.05$" + "\n(evaluated ahead of Gate 4)",
        border_col="#C82423", bg_col="#FDF2F2",
    )
    # Gate 4 = HR-Only Valid & Null Gain? -> Regime I (HR-Adequate) vs Regime II-U
    _draw_gate(
        28.6, 8.0, 22.2, 4.7, "GATE 4", "HR-Only Valid & Null Gain?",
        r"$\mathrm{Disc}(\mathrm{BPM})$ passes  AND  $|\Delta_{\mathrm{add}}| \leq 0.03$" + "\n(HR matches full; no sig. deletion drop)",
        border_col="#C96A00", bg_col="#FFF8EE",
    )

    for y_top, y_bot, lbl_txt, lbl_fc, lbl_tc in [
        (33.8, 30.75, "YES", "#EEF9F7", "#00695C"),
        (25.0, 23.15, "NO", "#FDF2F2", "#A61C1C"),
        (18.6, 12.75, "NO", "#FDF2F2", "#A61C1C"),
    ]:
        ax.annotate(
            "", xy=(39.7, y_bot), xytext=(39.7, y_top),
            arrowprops=dict(arrowstyle="-|>,head_length=0.48,head_width=0.26", color="#222222", lw=1.25),
            zorder=4,
        )
        _draw_tag(ax, 39.7, 0.5 * (y_top + y_bot) + 0.1, lbl_txt, lbl_fc, "#888888", lbl_tc, fs=6.3, pad=0.12)

    x_tgt = 70.1

    def _elbow(pts: list[tuple[float, float]], col: str, lw: float = 1.45) -> None:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs[:-1], ys[:-1], color=col, ls="-", lw=lw, solid_joinstyle="round", zorder=4)
        ax.annotate(
            "", xy=pts[-1], xytext=pts[-2],
            arrowprops=dict(arrowstyle="-|>,head_length=0.52,head_width=0.30", color=col, lw=lw),
            zorder=4,
        )

    _elbow([(50.8, 36.1), (64.6, 36.1), (64.6, card_yc[0]), (x_tgt, card_yc[0])], "#666666")
    _draw_tag(ax, 57.6, 37.35, "NO", "#F2F2F2", "#666666", "#333333", fs=6.3, pad=0.12)

    ax.annotate(
        "", xy=(53.15, 29.8), xytext=(50.8, 29.8),
        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.24", color="#007F6E", lw=1.4),
        zorder=4,
    )
    _draw_tag(ax, 52.0, 31.1, "YES", "#EEF9F7", "#007F6E", "#00695C", fs=6.0, pad=0.09)

    _elbow([(64.6, 31.8), (66.0, 31.8), (66.0, card_yc[1]), (x_tgt, card_yc[1])], "#7B2CBF")
    _draw_tag(ax, 66.0, 33.8, "YES", "#F8F0FF", "#7B2CBF", "#7B2CBF", fs=5.9, pad=0.09)

    _elbow([(64.6, card_yc[2]), (x_tgt, card_yc[2])], "#007F6E")
    _draw_tag(ax, 66.0, card_yc[2] + 1.25, "NO", "#EEF9F7", "#007F6E", "#00695C", fs=5.9, pad=0.09)

    # Gate 3 YES -> Card 3 (II-R)
    _elbow([(50.8, card_yc[3]), (x_tgt, card_yc[3])], "#C82423")
    _draw_tag(ax, 59.5, card_yc[3] + 1.25, "YES", "#FDF2F2", "#C82423", "#A61C1C", fs=6.3, pad=0.12)

    # Gate 4 YES -> Card 4 (I), NO -> Card 5 (II-U)
    _elbow([(50.8, 11.4), (56.5, 11.4), (56.5, card_yc[4]), (x_tgt, card_yc[4])], "#C96A00")
    _draw_tag(ax, 56.5, 12.9, "YES", "#FFF8EE", "#C96A00", "#A65600", fs=6.3, pad=0.12)

    _elbow([(50.8, 9.2), (56.5, 9.2), (56.5, card_yc[5]), (x_tgt, card_yc[5])], "#0C5DA5")
    _draw_tag(ax, 56.5, 7.9, "NO", "#F0F6FC", "#0C5DA5", "#0C5DA5", fs=6.3, pad=0.12)

    _draw_rbox(ax, 28.6, 3.0, 22.2, 3.8, fc="#FAFAFA", ec="#888888", lw=0.65, rad=0.3, zorder=2)
    ax.text(39.7, 5.75, "Statistical Multiplicity & Cross-Model Audits",
            ha="center", va="center", fontsize=6.8, fontweight="bold", color=INK, zorder=4)
    ax.text(
        39.7, 4.08,
        r"Clustered bootstrap ($B=5{,}000$) & permutations; BH-FDR (22 & 56)" + "\n"
        + r"RF $\ln\mathrm{cvRMSSD}$ (22 tasks): 0/22 repl. III-R; HSIC ctrl: 0/22 shifts",
        ha="center", va="center", fontsize=5.65, color=MUTED, zorder=4,
    )

    # =========================================================================
    # ZONE 3 (RIGHT, x = 70.2 .. 99.0): Six Empirical Regime Signature Cards
    # =========================================================================
    _draw_rbox(ax, 70.2, 2.2, 28.8, 48.2, fc="#FAFAFA", ec="#444444", lw=0.85, rad=0.45, zorder=1)
    _draw_rbox(ax, 70.9, 46.9, 27.4, 2.7, fc="#222222", ec="none", rad=0.3, zorder=3)
    ax.text(71.9, 48.25, "(3)  SIX REGIME SIGNATURES & STAGE-1 TALLIES", ha="left", va="center",
            fontsize=7.6, fontweight="bold", color="#FFFFFF", zorder=4)

    cards = [
        (
            "Regime II-C (Near-Chance / Signal Floor)",
            f"{n_iic}/{n_tot}",
            "Near-chance decoding across arms",
            "Smerdov Load/Perf, CEAP-VR, EmoWear, raw SWELL",
            (0.28, 0.26, 0.27),
            None,
        ),
        (
            "Regime III-R (True Scalar-BPM Redundancy)",
            f"{n_iiir}/{n_tot}",
            "HR valid, HRV+EDA lifts & replaces HR",
            "0/56 Stage-2 · 0/99 valid Stage-4 (1/102 CASE artifact)",
            (0.86, 0.56, 0.85),
            "EMPTY",
        ),
        (
            "Regime III-N (BPM Non-Contributory / Bimodal-Only)",
            f"{n_iiin}/{n_tot}",
            "HR sits at chance; HRV+EDA decodes",
            "SMARTED Arousal (fragile across subgroups/HRV)",
            (0.76, 0.25, 0.74),
            None,
        ),
        (
            "Regime II-R (Discriminative Cardiac-Required)",
            f"{n_iir}/{n_tot}",
            "Deleting HR causes significant F1 drop",
            "Causal WESAD; Exam (ALON); Smerdov PvP & CEPAV (RF)",
            (0.76, 0.79, 0.34),
            None,
        ),
        (
            "Regime I (BPM-Dominant / Multimodal Null Gain)",
            f"{n_i}/{n_tot}",
            "HR matches full; no sig. deletion drop",
            "Smerdov PvP, CEPAV Stress, DriveDB, CASE High Aro.*",
            (0.68, 0.66, 0.60),
            None,
        ),
        (
            "Regime II-U (Discriminative, Equivalence Inconclusive)",
            f"{n_iiu}/{n_tot}",
            r"Small-$N$ variance or noBPM > Full (> $\pm 0.03$)",
            "Uncalibrated WESAD (N=15), CASE Arousal/Valence",
            (0.84, 0.58, 0.86),
            "WIDE_CI",
        ),
    ]

    bar_cols = ("#0C5DA5", "#C96A00", "#007F6E")
    bar_hatches = ("", "///", "...")
    for k, (rk, tally, desc1, desc2, bh, flag) in enumerate(cards):
        col, tint, etint, _mk, code, _dlbl = REGIME_META[rk]
        plain_map = {
            "II-C": "Signal Floor",
            "III-R": "True HR Redundancy",
            "III-N": "HR Non-Contributory",
            "II-R": "HR-Required",
            "I": "HR-Adequate",
            "II-U": "Inconclusive",
        }
        y0 = card_y0[k]
        is_empty = (flag == "EMPTY")
        _draw_rbox(
            ax, 70.9, y0, 27.4, card_h,
            fc="#FFFFFF" if not is_empty else "#F8F0FF",
            ec=col if is_empty else "#AAAAAA",
            lw=1.1 if is_empty else 0.7,
            ls="--" if is_empty else "-",
            rad=0.3, zorder=2,
        )
        _draw_rbox(ax, 70.9, y0 + 0.3, 0.68, card_h - 0.6, fc=col, ec="none", rad=0.15, zorder=3)

        ax.text(72.1, y0 + card_h - 1.32, f"Regime {code}", ha="left", va="center",
                fontsize=7.3, fontweight="bold", color=col, zorder=4)
        ax.text(77.6 if len(code) <= 4 else 78.2, y0 + card_h - 1.32, f"\u00b7 {plain_map[code]}", ha="left", va="center",
                fontsize=6.9, fontweight="bold", color=INK, zorder=4)
        _draw_tag(ax, 89.0, y0 + card_h - 1.32, tally, tint, col, col, fs=6.6, pad=0.12, zorder=5)

        ax.text(72.1, y0 + 2.85, desc1, ha="left", va="center", fontsize=6.55, fontweight="bold", color=SLATE, zorder=4)
        ax.text(72.1, y0 + 1.20, desc2, ha="left", va="center", fontsize=5.75, color=MUTED, zorder=4)

        gx0, gy0, gw, gh = 90.8, y0 + 0.85, 6.7, 4.45
        _draw_rbox(ax, gx0, gy0, gw, gh, fc=tint, ec="#BBBBBB", lw=0.5, rad=0.2, zorder=3)
        y_ch = gy0 + 0.36 * gh
        ax.plot([gx0 + 0.3, gx0 + gw - 0.3], [y_ch, y_ch], color="#444444", ls="--", lw=0.65, zorder=4)
        for bi, (val, bc, ht) in enumerate(zip(bh, bar_cols, bar_hatches)):
            bx = gx0 + 0.75 + bi * 1.95
            bw = 1.35
            bh_px = val * (gh - 0.75)
            ax.add_patch(
                mpatches.Rectangle(
                    (bx, gy0 + 0.25), bw, bh_px,
                    facecolor=bc, edgecolor="#222222", linewidth=0.35,
                    hatch=ht if not is_empty else "",
                    alpha=0.32 if is_empty else 0.92, zorder=5,
                )
            )
        if is_empty:
            ax.text(
                gx0 + gw / 2, gy0 + gh / 2, "NOT\nOBSERVED",
                ha="center", va="center", fontsize=5.9, fontweight="bold", color="#7B2CBF",
                bbox=dict(boxstyle="square,pad=0.14", facecolor="#FFFFFF", edgecolor="#7B2CBF", lw=0.7),
                zorder=6,
            )
        elif flag == "WIDE_CI":
            bx_nb = gx0 + 0.75 + 2 * 1.95 + 0.675
            by_top = gy0 + 0.25 + bh[2] * (gh - 0.75)
            ax.plot([bx_nb, bx_nb], [by_top - 1.15, min(gy0 + gh - 0.2, by_top + 0.45)], color="#111111", lw=0.95, zorder=6)
            ax.plot([bx_nb - 0.45, bx_nb + 0.45], [by_top - 1.15, by_top - 1.15], color="#111111", lw=0.9, zorder=6)

    # Footer Legend Bar
    _draw_rbox(ax, 1.0, 0.25, 98.0, 1.55, fc="#F5F5F5", ec="#666666", lw=0.6, rad=0.25, zorder=2)
    ax.text(2.1, 1.02, "Signature Key:", ha="left", va="center", fontsize=6.9, fontweight="bold", color=INK, zorder=4)
    key_items = [
        (12.2, "#0C5DA5", "", "Full (HR+HRV+EDA)"),
        (25.2, "#C96A00", "///", "HR-Only (BPM)"),
        (36.4, "#007F6E", "...", "noBPM (HRV+EDA)"),
    ]
    for kx, kc, ht, klbl in key_items:
        ax.add_patch(mpatches.Rectangle((kx, 0.72), 1.05, 0.60, facecolor=kc, edgecolor="#222222", lw=0.4, hatch=ht, zorder=4))
        ax.text(kx + 1.4, 1.02, klbl, ha="left", va="center", fontsize=6.7, color=INK, zorder=4)
    ax.plot([49.8, 51.6], [1.02, 1.02], color="#333333", ls="--", lw=0.9, zorder=4)
    ax.text(52.0, 1.02, r"Chance Gate $\mathrm{Disc}(m)$", ha="left", va="center", fontsize=6.7, color=INK, zorder=4)
    ax.text(
        98.0, 1.02,
        r"*CASE High Arousal clears $\pm 0.03$ TOST ($p = 0.027$) but sits in Regime I ($\Delta_{\mathrm{add}} = +0.012$).",
        ha="right", va="center", fontsize=6.4, style="italic", color=MUTED, zorder=4,
    )

    save_fig(fig, "fig0_graphical_abstract", dpi=300)


# ---------------------------------------------------------------------------
# Figure 1: IEEE Transactions Six-Regime Evaluation Across 10 Datasets
# ---------------------------------------------------------------------------
def plot_fig1_regime_landscape(
    all_cond_12: list[dict],
    wesad_st1: list[dict],
    new_st1_7: list[dict],
    reg_v4_st1: list[dict],
) -> None:
    combined = list(all_cond_12) + list(wesad_st1) + list(new_st1_7)
    ap_map = {r["condition"]: r["regime_v3"] for r in reg_v4_st1}

    grouped: list[dict] = []
    block_spans: list[tuple[str, int, int]] = []
    for reg_key in REGIME_ORDER_FIG1:
        sub = [r for r in combined if ap_map[r["condition"]] == reg_key]
        sub.sort(key=lambda x: x["macro_f1_inference"]["delta_del"], reverse=True)
        start_idx = len(grouped)
        grouped.extend(sub)
        block_spans.append((reg_key, start_idx, len(grouped) - 1))

    fig = plt.figure(figsize=(13.6, 5.75))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.22, 1.0], wspace=0.22)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # Shared IEEE Legend (strictly boxed, classic Times serif)
    legend_specs = [
        ("Regime II-R (Discriminative Cardiac-Required)", "II-R: HR-required (1/22)"),
        ("Regime I (BPM-Dominant / Multimodal Null Gain)", "I: HR-adequate (4/22)"),
        ("Regime II-U (Discriminative, Equivalence Inconclusive)", "II-U: Inconclusive (5/22)"),
        ("Regime III-N (BPM Non-Contributory / Bimodal-Only)", "III-N: HR non-contributory (1/22)"),
        ("Regime II-C (Near-Chance / Signal Floor)", "II-C: Signal floor (11/22)"),
        ("Regime III-R (True Scalar-BPM Redundancy)", "III-R: True HR redundancy (0/22)"),
    ]
    top_handles = []
    for rk, lbl in legend_specs:
        col, _tint, _etint, mk, _code, _dlbl = REGIME_META[rk]
        is_zero = rk.startswith("Regime III-R")
        top_handles.append(
            plt.Line2D(
                [0], [0], marker=mk, linestyle="None",
                markerfacecolor="white" if is_zero else col,
                markeredgecolor=col if is_zero else "#111111",
                markeredgewidth=0.9 if is_zero else 0.5,
                markersize=7.6 if mk == "*" else 6.0,
                label=lbl,
            )
        )
    leg = fig.legend(
        handles=top_handles,
        loc="upper center",
        bbox_to_anchor=(0.59, 0.965),
        ncol=3,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#333333",
        fontsize=7.6,
        columnspacing=1.35,
        handletextpad=0.35,
        borderpad=0.42,
    )
    leg.get_frame().set_linewidth(0.6)

    # ---- Panel (a): Dual-Interval Forest Plot ----
    n = len(grouped)
    y_pos = np.arange(n)

    for reg_key, s_i, e_i in block_spans:
        col, tint, _etint, _mk, _code, _dlbl = REGIME_META[reg_key]
        if not reg_key.startswith("Regime II-C"):
            ax1.axhspan(s_i - 0.48, e_i + 0.48, color=tint, alpha=0.65, zorder=0)
        if s_i > 0:
            ax1.axhline(s_i - 0.5, color="#888888", linewidth=0.55, linestyle="-", zorder=1)
        ax1.plot(
            [-0.097, -0.097], [s_i - 0.36, e_i + 0.36],
            color=col, ls="-", linewidth=3.2, solid_capstyle="butt", clip_on=False, zorder=4,
        )

    ax1.axvspan(-0.03, 0.03, color=SESOI_FILL, alpha=0.09, zorder=1)
    ax1.axvline(-0.03, color=SESOI_EDGE, linestyle="--", linewidth=0.75, zorder=2)
    ax1.axvline(0.03, color=SESOI_EDGE, linestyle="--", linewidth=0.75, zorder=2)
    ax1.axvline(0.0, color="#222222", linestyle="-", linewidth=0.65, zorder=2)

    gutter_x0 = 0.218
    ax1.axvspan(gutter_x0, 0.308, color="#FFFFFF", alpha=0.98, zorder=1)
    ax1.axvline(gutter_x0, color="#444444", linewidth=0.6, zorder=2)

    for i, r in enumerate(grouped):
        cname = r["condition"]
        rk = ap_map[cname]
        col, tint, etint, mk, code, _dlbl = REGIME_META[rk]
        inf = r["macro_f1_inference"]
        dd = inf["delta_del"]
        c95_lo, c95_hi = inf["delta_del_ci95"]
        c90_lo, c90_hi = inf["tost_ci90"]
        is_floor = rk.startswith("Regime II-C")
        bar_col = "#7A7A7A" if is_floor else col

        ax1.errorbar(
            dd, i, xerr=[[max(0.0, dd - c95_lo)], [max(0.0, c95_hi - dd)]],
            fmt="none", ecolor=bar_col, elinewidth=0.95, capsize=2.2, capthick=0.75,
            alpha=0.75 if is_floor else 0.90, zorder=3,
        )
        ax1.plot(
            [c90_lo, c90_hi], [i, i],
            color=bar_col, ls="-", linewidth=2.6 if not is_floor else 1.9,
            solid_capstyle="butt", alpha=0.80 if is_floor else 0.98, zorder=4,
        )
        ax1.scatter(
            dd, i, color=bar_col, marker=mk,
            s=40 if mk in ("P", "D") else 32,
            edgecolor="#111111" if not is_floor else "white",
            linewidth=0.55, zorder=5,
        )
        ax1.text(
            0.225, i, f"{dd:+.3f}",
            va="center", ha="left", fontsize=7.5,
            color=MUTED if is_floor else INK,
            fontweight="bold" if not is_floor else "normal",
            zorder=5,
        )
        pill_txt = "I*" if cname == "case_high_arousal_vs_relaxed" else code
        ax1.text(
            0.286, i, pill_txt,
            va="center", ha="center", fontsize=6.7, fontweight="bold",
            color=col,
            bbox=dict(boxstyle="square,pad=0.14", facecolor=tint, edgecolor=col, linewidth=0.55),
            zorder=5,
        )

    ax1.text(0.0, -0.68, r"$\pm 0.03$ SESOI", ha="center", va="bottom",
             fontsize=7.1, fontweight="bold", color=SESOI_EDGE)
    ax1.text(0.244, -0.68, r"$\Delta_{\mathrm{del}}$", ha="center", va="bottom",
             fontsize=7.5, fontweight="bold", color=INK)
    ax1.text(0.286, -0.68, "Regime", ha="center", va="bottom",
             fontsize=7.2, fontweight="bold", color=INK)

    labels = [SHORT_NAMES[r["condition"]] for r in grouped]
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=7.9)
    for tick_lbl, r in zip(ax1.get_yticklabels(), grouped):
        tick_lbl.set_color(MUTED if ap_map[r["condition"]].startswith("Regime II-C") else INK)
    ax1.set_ylim(n - 0.45, -1.55)
    ax1.set_xlim(-0.098, 0.308)
    ax1.set_xticks([-0.05, 0.0, 0.05, 0.10, 0.15, 0.20])
    ax1.tick_params(axis="y", which="both", right=False)
    ax1.set_xlabel(r"HR Deletion Impact $\Delta_{\mathrm{del}} = \mathrm{F1}_{\mathrm{full}} - \mathrm{F1}_{\mathrm{noBPM}}$ (Thick: 90% TOST CI; Thin: 95% CI)", fontsize=8.5)
    ax1.grid(axis="x", color=GRID, linestyle=":", linewidth=0.55, zorder=0)
    ax1.text(
        0.005, -0.118,
        r"*CASE High Arousal clears $\pm 0.03$ TOST ($90\%\ \mathrm{CI}=[-0.018,+0.026]$, $p=0.027$) but sits in Regime I ($\Delta_{\mathrm{add}}=+0.012$).",
        transform=ax1.transAxes, fontsize=6.9, color=MUTED, style="italic", ha="left", va="top",
    )
    add_ieee_panel_title(ax1, "a", "HR Deletion Impact Grouped by Regime (Dual 90% / 95% CIs)")

    # ---- Panel (b): IEEE SciencePlots Phase Space ----
    ax2.axhspan(-0.112, 0.03, color="#F3F4F6", alpha=0.95, zorder=0)
    ax2.fill_between([-0.03, 0.03], 0.03, 0.44, color="#FFF8EE", alpha=0.55, zorder=0)
    ax2.fill_between([0.03, 0.32], 0.03, 0.44, color="#EEF9F7", alpha=0.55, zorder=0)
    ax2.fill_between([-0.15, -0.03], 0.03, 0.44, color="#FDF2F2", alpha=0.45, zorder=0)

    ax2.axhline(0.03, color="#111111", linestyle="--", linewidth=0.85, zorder=2)
    ax2.axvline(0.0, color="#444444", linestyle="-", linewidth=0.65, zorder=2)
    ax2.axvline(0.03, color=SESOI_EDGE, linestyle=":", linewidth=0.85, zorder=2)
    ax2.axvline(-0.03, color="#C96A00", linestyle=":", linewidth=0.80, zorder=2)

    ax2.text(0.305, 0.422, "Multimodal Gain Zone\n" + r"($\Delta_{\mathrm{add}} > +0.03$; 0/22 III-R)",
             ha="right", va="top", fontsize=7.2, fontweight="bold", color="#00695C",
             bbox=dict(boxstyle="square,pad=0.24", facecolor="white", edgecolor="#007F6E", lw=0.6))
    ax2.text(-0.138, 0.422, "HR-Only Leads\n" + r"($\Delta_{\mathrm{add}} < -0.03$)",
             ha="left", va="top", fontsize=7.0, fontweight="bold", color="#C82423")
    ax2.text(0.308, 0.023, "Chance + SESOI Gate (+0.03 BalAcc)",
             ha="right", va="top", fontsize=7.0, color="#222222", fontweight="bold")

    d_add = [r["macro_f1_inference"]["delta_add"] for r in combined]
    bal_m = [
        float(r["metrics"]["full"]["balanced_accuracy"]) - (1.0 / float(r["n_classes"]))
        for r in combined
    ]

    disc_offsets = {
        "wesad_stress_vs_baseline": (-66, -4),
        "wesad_3class": (10, -24),
        "wesad_amusement_vs_baseline": (-68, -22),
        "case_valence": (12, 36),
        "smarted_arousal_vs_rest": (18, 12),
        "cepav_stress": (-40, 32),
        "exam_stress_stakes": (-56, 16),
        "smerdov_pvp_vs_pvc": (4, 62),
        "drivedb_stress": (56, 6),
        "case_high_arousal_vs_relaxed": (48, -6),
        "case_arousal": (-64, 4),
    }
    short_tags = {
        "smerdov_pvp_vs_pvc": "Smerdov: PvP",
        "cepav_stress": "CEPAV: Stress",
        "smarted_arousal_vs_rest": "SMARTED: Arousal (III-N)",
        "exam_stress_stakes": "Exam Stress (II-R)",
        "drivedb_stress": "DriveDB",
        "wesad_stress_vs_baseline": "WESAD: Stress",
        "wesad_amusement_vs_baseline": "WESAD: Amuse.",
        "wesad_3class": "WESAD: 3-Class",
        "case_high_arousal_vs_relaxed": "CASE: High Arousal*",
        "case_arousal": "CASE: Arousal",
        "case_valence": "CASE: Valence",
    }

    for i, r in enumerate(combined):
        cname = r["condition"]
        rk = ap_map[cname]
        col, tint, etint, mk, _code, _dlbl = REGIME_META[rk]
        is_floor = rk.startswith("Regime II-C")
        jx = -0.004 if cname == "smerdov_pvp_vs_pvc" else (+0.004 if cname == "drivedb_stress" else 0.0)
        ax2.scatter(
            d_add[i] + jx, bal_m[i],
            color="#888888" if is_floor else col,
            marker=mk,
            s=36 if is_floor else 66,
            edgecolor="#111111" if not is_floor else "white",
            linewidth=0.65,
            alpha=0.80 if is_floor else 1.0,
            zorder=4,
        )
        if cname in disc_offsets:
            ox, oy = disc_offsets[cname]
            is_key = cname in ("smarted_arousal_vs_rest", "exam_stress_stakes")
            ax2.annotate(
                short_tags[cname],
                (d_add[i] + jx, bal_m[i]),
                xytext=(ox, oy),
                textcoords="offset points",
                fontsize=7.1 if is_key else 6.9,
                fontweight="bold" if is_key else "normal",
                color=col if is_key else INK,
                bbox=dict(
                    boxstyle="square,pad=0.18",
                    facecolor=tint if is_key else "white",
                    edgecolor=col if is_key else "#666666",
                    linewidth=0.7 if is_key else 0.5,
                    alpha=0.96,
                ),
                arrowprops=dict(arrowstyle="-", color="#333333", lw=0.65, shrinkA=0, shrinkB=5),
                zorder=5,
            )

    ax2.annotate(
        "Signal Floor Zone (11 Regime II-C Tasks)\nSmerdov Load/Perf, CEPAV Chal./Excit.,\nCEAP-VR, SMARTED Val., EmoWear, SWELL-KW",
        xy=(0.012, -0.008),
        xytext=(0.172, -0.068),
        ha="center", va="center",
        fontsize=6.8, color=INK,
        bbox=dict(boxstyle="square,pad=0.30", facecolor="white", edgecolor="#444444", lw=0.65),
        arrowprops=dict(arrowstyle="->", color="#222222", lw=0.75, connectionstyle="arc3,rad=-0.12"),
        zorder=5,
    )

    ax2.set_ylim(-0.112, 0.438)
    ax2.set_xlim(-0.148, 0.318)
    ax2.set_xlabel(r"Multimodal Gain $\Delta_{\mathrm{add}} = \mathrm{F1}_{\mathrm{full}} - \mathrm{F1}_{\mathrm{BPM}}$", fontsize=8.6)
    ax2.set_ylabel(r"Balanced Accuracy Margin Over $1/K$ Chance", fontsize=8.6)
    ax2.grid(True, color=GRID, linestyle=":", linewidth=0.55, zorder=1)
    add_ieee_panel_title(ax2, "b", "Six-Regime Phase Space Across 10 Benchmarks")

    fig.subplots_adjust(left=0.205, right=0.985, bottom=0.11, top=0.825)
    save_fig(fig, "fig1_regime_landscape")


# ---------------------------------------------------------------------------
# Figure 2: IEEE Transactions Coupling Audit & Calibration Controls (Re-Ordered)
# ---------------------------------------------------------------------------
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
    fig = plt.figure(figsize=(13.6, 5.15))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.02, 1.18], wspace=0.42)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # ---- Panel (a): 12/12 Coupling Audit ----
    r2_list = list(controls["hr_hrv_r2_coupling"]) + list(wesad["stage4_wesad"]["r2_coupling"])
    new_r2_map = {r["condition"]: r for r in rv4["stage4_coupling_algebraic"]}

    order = [
        ("smerdov_mental_load", "Smerdov (1 Hz)", "old"),
        ("drivedb_stress", "DriveDB (15.5 Hz)", "old"),
        ("ceap360vr_arousal", "CEAP-360VR (E4)", "old"),
        ("smarted_arousal_vs_rest", "SMARTED (Band 2)", "old"),
        ("exam_stress_stakes", "Exam Stress (E4)", "old"),
        ("emowear_arousal_wrist_ppg", "EmoWear (Wrist PPG)", "new"),
        ("case_high_arousal_vs_relaxed", "CASE (1000 Hz ECG)", "new"),
        ("emowear_arousal", "EmoWear (Chest ECG)", "new"),
        ("swell_stress_vs_neutral", "SWELL-KW (1-min)", "new"),
        ("wesad_amusement_vs_baseline", "WESAD Amuse. (ECG)", "old"),
        ("wesad_stress_vs_baseline", "WESAD Stress (ECG)", "old"),
        ("wesad_3class", "WESAD 3-Class (ECG)", "old"),
    ]

    r2_std, r2_cv = [], []
    for c, _lbl, src in order:
        if src == "old":
            r2_std.append(next(r["cv_r2_bpm"] for r in r2_list if r["condition"] == c and r["features"] == "Ln_rMSSD+EDA"))
            r2_cv.append(next(r["cv_r2_bpm"] for r in r2_list if r["condition"] == c and r["features"] == "Ln_cvRMSSD+EDA"))
        else:
            r2_std.append(new_r2_map[c]["cv_r2_bpm_ln_rmssd_eda"])
            r2_cv.append(new_r2_map[c]["cv_r2_bpm_ln_cvrmssd_eda"])

    y = np.arange(len(order))

    tier_spans = [
        (0, 1, "#FDF2F2", "#C82423", "Pseudo-RR"),
        (2, 5, "#FAFAFA", "#555555", "Wearable PPG / Band"),
        (6, 9, "#FFFFFF", "#333333", "Passive / office / amuse. ECG"),
        (10, 11, "#F0F6FC", "#0C5DA5", "Acute lab ECG"),
    ]
    for s_i, e_i, bg, tcol, tlbl in tier_spans:
        ax1.axhspan(s_i - 0.47, e_i + 0.47, color=bg, alpha=0.80, zorder=0)
        if s_i > 0:
            ax1.axhline(s_i - 0.5, color="#888888", linewidth=0.55, zorder=1)
        ax1.plot([-0.330, -0.330], [s_i - 0.34, e_i + 0.34], color=tcol, ls="-", linewidth=3.0, solid_capstyle="butt", clip_on=False, zorder=4)
        if s_i in (0, 2, 6):
            ax1.text(0.895, s_i - 0.32, tlbl, ha="right", va="top", fontsize=6.4, fontweight="bold", color=tcol, zorder=4)
        elif s_i == 10:
            ax1.text(-0.305, s_i - 0.36, tlbl, ha="left", va="top", fontsize=6.4, fontweight="bold", color=tcol, zorder=4)

    ax1.add_patch(
        mpatches.Rectangle(
            (0.24, 9.56), 0.65, 1.88,
            facecolor="#E6F0FA", edgecolor="#0C5DA5", linewidth=0.75, alpha=0.50, zorder=1,
        )
    )
    ax1.annotate(
        "Residual coupling\nafter correction\n" + r"($R^2 = 0.30\mathrm{-}0.34$)",
        xy=(0.24, 10.5), xytext=(-0.05, 10.5),
        ha="center", va="center", fontsize=6.5, fontweight="bold", color="#0C5DA5",
        bbox=dict(boxstyle="square,pad=0.20", facecolor="white", edgecolor="#0C5DA5", lw=0.65),
        arrowprops=dict(arrowstyle="-|>,head_length=0.4,head_width=0.22", color="#0C5DA5", lw=0.9),
        zorder=5,
    )

    ax1.axvline(0.0, color="#222222", linestyle="--", linewidth=0.75, zorder=2)

    col_raw = "#C96A00"
    col_cv = "#007F6E"

    def _fmt_r2(val: float) -> str:
        return "0.00" if abs(val) < 0.005 else f"{val:+.2f}"

    for i in range(len(order)):
        v0, v1 = r2_std[i], r2_cv[i]
        if abs(v1 - v0) > 0.045:
            ax1.annotate(
                "", xy=(v1, i), xytext=(v0, i),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.40,head_width=0.20",
                    color="#222222" if v1 < v0 else "#777777",
                    lw=1.35, shrinkA=4.5, shrinkB=5.0,
                ),
                zorder=3,
            )
        else:
            ax1.plot([v0, v1], [i, i], color="#777777", ls="-", lw=1.2, zorder=3)

        ax1.scatter(v0, i, color=col_raw, marker="o", s=46, edgecolor="#111111", linewidth=0.55, zorder=4)
        ax1.scatter(v1, i, color=col_cv, marker="D", s=44, edgecolor="#111111", linewidth=0.55, zorder=5)

        if v0 >= v1:
            if v0 - v1 > 0.14:
                ax1.text(v0 + 0.024, i, _fmt_r2(v0), va="center", ha="left", fontsize=7.1, color="#8C4800", fontweight="bold")
                ax1.text(v1 - 0.024, i, _fmt_r2(v1), va="center", ha="right", fontsize=7.1, color="#00695C", fontweight="bold")
            else:
                ax1.text(max(v0, v1) + 0.024, i, f"{_fmt_r2(v0)} \u2192 {_fmt_r2(v1)}", va="center", ha="left", fontsize=6.8, color=MUTED)
        else:
            if v1 - v0 > 0.12:
                ax1.text(v0 - 0.024, i, _fmt_r2(v0), va="center", ha="right", fontsize=6.9, color="#8C4800")
                ax1.text(v1 + 0.024, i, _fmt_r2(v1), va="center", ha="left", fontsize=7.1, color="#00695C", fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl, _ in order], fontsize=8.0, color=INK)
    ax1.set_ylim(len(order) - 0.45, -0.65)
    ax1.set_xlim(-0.335, 0.91)
    ax1.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    ax1.tick_params(axis="y", which="both", right=False)
    ax1.set_xlabel(r"Cross-Validated Ridge $R^2(\mathrm{BPM} \mid \mathrm{HRV}, \mathrm{EDA})$", fontsize=8.7)
    ax1.grid(axis="x", color=GRID, linestyle=":", linewidth=0.55, zorder=0)

    h1 = [
        plt.Line2D([0], [0], marker="o", linestyle="None", markerfacecolor=col_raw, markeredgecolor="#111111",
                   markeredgewidth=0.55, markersize=6.4, label=r"Raw $\ln(\mathrm{rMSSD})$ (+EDA)"),
        plt.Line2D([0], [0], marker="D", linestyle="None", markerfacecolor=col_cv, markeredgecolor="#111111",
                   markeredgewidth=0.55, markersize=6.0, label=r"Cycle-Corrected $\ln(\mathrm{cvRMSSD})$ (+EDA)"),
    ]
    l1 = ax1.legend(
        handles=h1, loc="lower center", bbox_to_anchor=(0.50, 1.018),
        ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#333333",
        fontsize=7.3, columnspacing=1.0, handletextpad=0.35, borderpad=0.34,
    )
    l1.get_frame().set_linewidth(0.55)
    add_ieee_panel_title(ax1, "a", "HR-HRV Cycle-Length Coupling Audit (9 Corpora, 12 Configs)", y=1.155)

    # ---- Panel (b): Pitfall #3 & #4 Controls (Updated Gate 3 II-R before Gate 4 I!) ----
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

    ctrl_items = [
        ("Exam: Per-file EDA (ALON)", ex_orig, "Regime II-R (Discriminative Cardiac-Required)", False),
        ("Exam: Subject EDA (ALON)", ex_new_alon, "Regime II-R (Discriminative Cardiac-Required)", False),
        ("Exam: Subject EDA (RF)", ex_new_rf, "Regime I (BPM-Dominant / Multimodal Null Gain)", False),
        ("CASE High Aro.: Per-clip EDA (ALON)*", cs_perclip_alon, "Regime III-R (True Scalar-BPM Redundancy)", True),
        ("CASE High Aro.: Subject EDA (ALON)", cs_raw_alon, "Regime I (BPM-Dominant / Multimodal Null Gain)", False),
        ("CASE High Aro.: Strict causal (ALON)", cs_causal_alon, "Regime I (BPM-Dominant / Multimodal Null Gain)", False),
        ("CASE High Aro.: Subj-Z (ALON)", cs_subjz_alon, "Regime II-R (Discriminative Cardiac-Required)", False),
        ("SMARTED: Raw (GMU)", sm_raw_gmu, "Regime III-N (BPM Non-Contributory / Bimodal-Only)", True),
        ("SMARTED: Subj-Z (GMU)", sm_z_gmu, "Regime III-N (BPM Non-Contributory / Bimodal-Only)", True),
        ("WESAD Stress: Raw (XGB)", we_raw_xgb, "Regime II-U (Discriminative, Equivalence Inconclusive)", False),
        ("WESAD Stress: Causal rest Z (XGB)", we_cz_xgb, "Regime II-R (Discriminative Cardiac-Required)", False),
        ("WESAD Stress: Transd. Z (XGB)", we_z_xgb, "Regime II-R (Discriminative Cardiac-Required)", False),
        ("SWELL-KW: Raw (ALON)", sw_raw_alon, "Regime II-C (Near-Chance / Signal Floor)", False),
        ("SWELL-KW: Strict causal R1 (ALON)", sw_causal_alon, "Regime I (BPM-Dominant / Multimodal Null Gain)", False),
        ("SWELL-KW: Subj-Z (ALON)", sw_subjz_alon, "Regime II-R (Discriminative Cardiac-Required)", False),
    ]

    corpus_blocks = [(0, 2, BAND_ALT), (3, 6, "#FFFFFF"), (7, 8, BAND_ALT), (9, 11, "#FFFFFF"), (12, 14, BAND_ALT)]
    for s_i, e_i, bg in corpus_blocks:
        ax2.axhspan(s_i - 0.48, e_i + 0.48, color=bg, alpha=0.90, zorder=0)
        if s_i > 0:
            ax2.axhline(s_i - 0.5, color="#888888", linewidth=0.55, zorder=1)
    ax2.axhspan(2.52, 3.48, color="#F8F0FF", alpha=0.95, zorder=0)

    ax2.axvspan(-0.03, 0.03, color=SESOI_FILL, alpha=0.09, zorder=1)
    ax2.axvline(-0.03, color=SESOI_EDGE, linestyle="--", linewidth=0.75, zorder=2)
    ax2.axvline(0.03, color=SESOI_EDGE, linestyle="--", linewidth=0.75, zorder=2)
    ax2.axvline(0.0, color="#222222", linestyle="-", linewidth=0.65, zorder=2)

    g2_x0 = 0.268
    ax2.axvspan(g2_x0, 0.365, color="#FFFFFF", alpha=0.98, zorder=1)
    ax2.axvline(g2_x0, color="#444444", linewidth=0.6, zorder=2)

    for i, (_lbl, row, rk, filled) in enumerate(ctrl_items):
        col, tint, etint, mk, code, _dlbl = REGIME_META[rk]
        inf = row["macro_f1_inference"]
        dd = inf["delta_del"]
        c95_lo, c95_hi = inf["delta_del_ci95"]
        c90_lo, c90_hi = inf["tost_ci90"]
        ax2.errorbar(
            dd, i, xerr=[[max(0.0, dd - c95_lo)], [max(0.0, c95_hi - dd)]],
            fmt="none", ecolor=col, elinewidth=0.95, capsize=2.2, capthick=0.80, zorder=3,
        )
        ax2.plot([c90_lo, c90_hi], [i, i], color=col, ls="-", linewidth=2.6, solid_capstyle="butt", zorder=4)
        ax2.scatter(
            dd, i,
            color=col if filled else "white",
            marker=mk,
            s=74 if mk == "*" else (44 if mk in ("P", "D") else 36),
            edgecolor="#111111" if filled else col,
            linewidth=0.65 if filled else 1.35,
            zorder=5,
        )
        pill_label = "III-R*" if code == "III-R" else code
        ax2.text(
            0.316, i, pill_label,
            va="center", ha="center", fontsize=6.8, fontweight="bold",
            color=col,
            bbox=dict(boxstyle="square,pad=0.14", facecolor=tint, edgecolor=col, linewidth=0.55),
            zorder=5,
        )

    ax2.annotate(
        "Sole artifact (1/102)",
        xy=(0.031, 3.0), xytext=(0.115, 3.0),
        va="center", ha="left", fontsize=6.7, fontweight="bold", color="#7B2CBF",
        bbox=dict(boxstyle="square,pad=0.16", facecolor="#F8F0FF", edgecolor="#7B2CBF", lw=0.65),
        arrowprops=dict(arrowstyle="->", color="#7B2CBF", lw=0.85),
        zorder=6,
    )

    ax2.set_yticks(np.arange(len(ctrl_items)))
    ax2.set_yticklabels([lbl for lbl, _, _, _ in ctrl_items], fontsize=7.8, color=INK)
    ax2.get_yticklabels()[3].set_color("#7B2CBF")
    ax2.get_yticklabels()[3].set_fontweight("bold")
    ax2.set_ylim(len(ctrl_items) - 0.45, -1.25)
    ax2.set_xlim(-0.160, 0.365)
    ax2.set_xticks([-0.1, 0.0, 0.1, 0.2])
    ax2.tick_params(axis="y", which="both", right=False)
    ax2.text(0.0, -0.60, r"$\pm 0.03$", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=SESOI_EDGE)
    ax2.text(0.316, -0.60, "Regime", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=INK)
    ax2.set_xlabel(r"HR Deletion Impact $\Delta_{\mathrm{del}}$ (Thick: 90% TOST CI; Thin: 95% CI)", fontsize=8.5)
    ax2.grid(axis="x", color=GRID, linestyle=":", linewidth=0.55, zorder=0)

    h2 = [
        plt.Line2D([0], [0], marker="*", linestyle="None", markerfacecolor="#7B2CBF", markeredgecolor="#111111", markeredgewidth=0.5, markersize=8.0, label="III-R (CASE artifact)"),
        plt.Line2D([0], [0], marker="D", linestyle="None", markerfacecolor="#007F6E", markeredgecolor="#111111", markeredgewidth=0.5, markersize=5.4, label="III-N (HR non-contrib.)"),
        plt.Line2D([0], [0], marker="P", linestyle="None", markerfacecolor="white", markeredgecolor="#C82423", markeredgewidth=1.3, markersize=5.8, label="II-R (HR-required)"),
        plt.Line2D([0], [0], marker="^", linestyle="None", markerfacecolor="white", markeredgecolor="#C96A00", markeredgewidth=1.3, markersize=5.5, label="I (HR-adequate)"),
        plt.Line2D([0], [0], marker="o", linestyle="None", markerfacecolor="white", markeredgecolor="#0C5DA5", markeredgewidth=1.3, markersize=5.3, label="II-U (inconclusive)"),
        plt.Line2D([0], [0], marker="s", linestyle="None", markerfacecolor="white", markeredgecolor="#666666", markeredgewidth=1.3, markersize=5.1, label="II-C (signal floor)"),
    ]
    l2 = ax2.legend(
        handles=h2, loc="lower center", bbox_to_anchor=(0.48, 1.012),
        ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#333333",
        fontsize=6.7, columnspacing=0.8, handletextpad=0.3, borderpad=0.32,
    )
    l2.get_frame().set_linewidth(0.55)
    add_ieee_panel_title(ax2, "b", "Pitfall #3 & #4 EDA Scaling and Calibration Controls", y=1.155)

    fig.subplots_adjust(left=0.145, right=0.985, bottom=0.105, top=0.790)
    save_fig(fig, "fig2_hr_hrv_coupling")


# ---------------------------------------------------------------------------
# Figure 3: IEEE Transactions Cross-Architecture Parsimony & 21 Ablations
# ---------------------------------------------------------------------------
def plot_fig3_baselines_and_ablations(
    baselines: list[dict],
    wesad: dict,
    rev_ctrl: dict,
    audit_v3: dict,
    d10: dict,
    rv4: dict,
) -> None:
    fig = plt.figure(figsize=(13.6, 5.15))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.16, 1.04], wspace=0.42)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    models_order = ["Zero-R", "SVM-RBF", "RandomForest", "XGBoost", "CNN-BiLSTM", "MM-Transformer", "GMU", "ALON"]
    models_disp = ["Zero-R", "SVM-RBF", "RF", "XGBoost", "CNN-BiLSTM", "MM-Trans.", "GMU", "ALON"]
    tab_set = {"SVM-RBF", "RandomForest", "XGBoost"}
    all_base = (
        list(audit_v3["stage2_tabular_cvrmssd12"])
        + [r for r in (list(baselines) + list(wesad["stage2_wesad"])) if r["model"] not in tab_set]
        + list(d10["stage2_new_3targets"])
    )
    targets = [
        ("smerdov_mental_load", "Smerdov: Load (5-cl)"),
        ("ceap360vr_arousal", "CEAP-VR: Arousal"),
        ("smarted_arousal_vs_rest", "SMARTED: Arousal"),
        ("wesad_stress_vs_baseline", "WESAD: Stress"),
        ("wesad_3class", "WESAD: 3-Class"),
        ("case_high_arousal_vs_relaxed", "CASE: High Arousal"),
        ("emowear_arousal", "EmoWear: Arousal"),
        ("swell_stress_vs_neutral", "SWELL-KW: Stress"),
    ]
    mat = np.zeros((len(targets), len(models_order)), dtype=float)
    for ti, (tkey, _tlbl) in enumerate(targets):
        for mi, m in enumerate(models_order):
            row = next((r for r in all_base if r["condition"] == tkey and r["model"] == m), None)
            mat[ti, mi] = row["metrics"]["noBPM"]["macro_f1"] if row else 0.0

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "ieee_blues",
        ["#F8FAFC", "#D9E8F5", "#8CBAD9", "#357AB8", "#0C5DA5", "#082E58"],
    )
    im = ax1.imshow(mat, cmap=cmap, aspect="auto", vmin=0.10, vmax=0.92)

    ax1.set_xticks(np.arange(-0.5, len(models_order), 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, len(targets), 1), minor=True)
    ax1.grid(which="minor", color="white", linestyle="-", linewidth=1.4)
    ax1.tick_params(which="minor", bottom=False, left=False, top=False, right=False)
    ax1.tick_params(which="major", top=False, right=False)

    ax1.axvline(0.5, color="#111111", linewidth=1.1, zorder=4)
    ax1.axvline(3.5, color="#111111", linewidth=1.1, zorder=4)

    for ti in range(len(targets)):
        row_best_mi = int(np.argmax(mat[ti, 1:])) + 1
        for mi in range(len(models_order)):
            v = mat[ti, mi]
            txt_col = "white" if v >= 0.52 else INK
            is_best = (mi == row_best_mi)
            is_fdr_iiin = (ti == 2 and mi == 6)
            label_s = f"{v + 1e-9:.3f}" + (r"$^{\star}$" if is_best else "")
            y_text = ti - 0.14 if is_fdr_iiin else ti
            ax1.text(
                mi, y_text, label_s,
                ha="center", va="center", color=txt_col,
                fontsize=7.6 if (is_best or is_fdr_iiin) else 7.4,
                fontweight="bold" if (is_best or is_fdr_iiin) else "normal",
                zorder=5,
            )

    rect_iiin = mpatches.Rectangle(
        (6 - 0.47, 2 - 0.47), 0.94, 0.94,
        fill=False, edgecolor="#C82423", linewidth=2.0, linestyle="-", zorder=6,
    )
    ax1.add_patch(rect_iiin)
    ax1.text(
        6.0, 2.38, "FDR III-N", ha="center", va="bottom",
        fontsize=5.7, fontweight="bold", color="#FFFFFF",
        bbox=dict(boxstyle="square,pad=0.10", facecolor="#C82423", edgecolor="none"),
        zorder=7,
    )

    fam_specs = [
        (0.0, "Floor", "#F2F2F2", "#333333"),
        (2.0, r"Tabular 12-feat ($\ln\mathrm{cvRMSSD}$)", "#F0F6FC", "#0C5DA5"),
        (5.5, r"Sequence [6, 4] ($\ln\mathrm{rMSSD}$)", "#EEF9F7", "#00695C"),
    ]
    for fx, ft, fbg, fcol in fam_specs:
        ax1.text(
            fx, -0.74, ft, ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=fcol,
            bbox=dict(boxstyle="square,pad=0.18", facecolor=fbg, edgecolor=fcol, lw=0.5),
            clip_on=False,
        )

    ax1.set_xticks(np.arange(len(models_order)))
    ax1.set_xticklabels(models_disp, rotation=24, ha="right", fontsize=8.0, color=INK)
    ax1.set_yticks(np.arange(len(targets)))
    ax1.set_yticklabels([lbl for _, lbl in targets], fontsize=8.1, color=INK)

    cbar = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.025)
    cbar.outline.set_edgecolor("#111111")
    cbar.outline.set_linewidth(0.6)
    cbar.ax.tick_params(labelsize=7.5, color=INK, direction="in")
    cbar.set_label(r"Pooled $\mathrm{noBPM}$ Macro-F1 ($\star$ = row best)", fontsize=8.2, color=INK)
    add_ieee_panel_title(ax1, "a", r"Bimodal ($\mathrm{noBPM}$) Macro-F1 Across 8 Stage-2 Targets", y=1.115)

    # ---- Panel (b): All 21 Paired Ablation Contrasts ----
    new_ic = []
    for r in rv4["stage3_new_interactions"]:
        rr = dict(r)
        rr["variant"] = r["variant_removed"]
        new_ic.append(rr)
    ic_all = list(rev_ctrl["alon_paired_interaction_contrasts"]) + list(wesad["stage3_wesad"]["paired_interactions"]) + new_ic

    mod_style = {
        "ALON_wo_GATv2": ("#0C5DA5", "o", "w/o GATv2"),
        "ALON_wo_HSIC": ("#C96A00", "s", "w/o HSIC"),
        "ALON_wo_Adv": ("#007F6E", "D", "w/o DANN"),
    }
    task_blocks = [
        ("smerdov_mental_load", "Smerdov: Load"),
        ("ceap360vr_arousal", "CEAP-VR: Aro."),
        ("smarted_arousal_vs_rest", "SMARTED: Aro."),
        ("wesad_stress_vs_baseline", "WESAD: Stress"),
        ("wesad_3class", "WESAD: 3-Cl"),
        ("case_high_arousal_vs_relaxed", "CASE: High Aro."),
        ("case_valence", "CASE: Valence"),
    ]
    show_specs = []
    for ckey, tname in task_blocks:
        for vkey in ("ALON_wo_GATv2", "ALON_wo_HSIC", "ALON_wo_Adv"):
            show_specs.append((ckey, tname, vkey))

    for bi, (_ckey, tname) in enumerate(task_blocks):
        y0, y1 = bi * 3, bi * 3 + 2
        bg = BAND_ALT if bi % 2 == 0 else "#FFFFFF"
        ax2.axhspan(y0 - 0.48, y1 + 0.48, color=bg, alpha=0.92, zorder=0)
        if bi > 0:
            ax2.axhline(y0 - 0.5, color="#888888", linewidth=0.55, zorder=1)
        ax2.text(-0.075, (y0 + y1) / 2.0, tname, va="center", ha="right", fontsize=7.8, fontweight="bold", color=INK, clip_on=False)

    ax2.axvspan(-0.03, 0.03, color=SESOI_FILL, alpha=0.06, zorder=0)
    ax2.axvline(0.0, color="#111111", linestyle="--", linewidth=0.80, zorder=2)
    p_gutter_x0 = 0.044
    ax2.axvspan(p_gutter_x0, 0.068, color="#FFFFFF", alpha=0.98, zorder=1)
    ax2.axvline(p_gutter_x0, color="#444444", linewidth=0.6, zorder=2)

    for i, (ckey, _tname, vkey) in enumerate(show_specs):
        col, mk, _mlbl = mod_style[vkey]
        row = next(r for r in ic_all if r["condition"] == ckey and r["variant"] == vkey)
        dd = row["diff_in_delta_del"]
        c_lo, c_hi = row["diff_in_delta_del_ci95"]
        pval = row["p_perm_diff_in_delta_del"]
        ax2.errorbar(
            dd, i, xerr=[[max(0.0, dd - c_lo)], [max(0.0, c_hi - dd)]],
            fmt=mk, color=col, ecolor=col, elinewidth=1.20, capsize=2.2, capthick=0.85,
            markersize=4.8, markerfacecolor=col, markeredgecolor="#111111", markeredgewidth=0.5,
            zorder=4,
        )
        p_txt = f"{pval:.3f}" if pval < 0.10 else f"{pval:.2f}"
        ax2.text(
            0.056, i, p_txt,
            va="center", ha="center", fontsize=6.7,
            color="#A65600" if pval < 0.08 else MUTED,
            fontweight="bold" if pval < 0.08 else "normal",
            zorder=5,
        )

    ax2.text(0.056, -0.65, r"$p_{\mathrm{perm}}$", ha="center", va="bottom",
             fontsize=7.3, fontweight="bold", color=INK)
    ax2.set_yticks(np.arange(len(show_specs)))
    ax2.set_yticklabels(["" for _ in show_specs])
    ax2.tick_params(axis="y", length=0, right=False)
    ax2.set_ylim(len(show_specs) - 0.4, -1.35)
    ax2.set_xlim(-0.070, 0.068)
    ax2.set_xticks([-0.06, -0.04, -0.02, 0.0, 0.02, 0.04])
    ax2.set_xlabel(r"Paired Interaction $\Delta\Delta_{\mathrm{del}} = \Delta_{\mathrm{del}}(\mathrm{Full}) - \Delta_{\mathrm{del}}(\mathrm{Var})$ (95% CI)", fontsize=8.5)
    ax2.grid(axis="x", color=GRID, linestyle=":", linewidth=0.55, zorder=0)

    h_mod = [
        plt.Line2D([0], [0], marker=mk, linestyle="None", markerfacecolor=col, markeredgecolor="#111111",
                   markeredgewidth=0.5, markersize=5.8, label=mlbl)
        for _vk, (col, mk, mlbl) in mod_style.items()
    ]
    l_m = ax2.legend(
        handles=h_mod, loc="lower center", bbox_to_anchor=(0.44, 1.015),
        ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#333333",
        fontsize=7.3, columnspacing=0.95, handletextpad=0.35, borderpad=0.32,
    )
    l_m.get_frame().set_linewidth(0.55)
    ax2.text(
        0.02, 0.03, "0 / 21 significant (all " + r"$p_{\mathrm{perm}} \geq 0.056$)",
        transform=ax2.transAxes, ha="left", va="bottom",
        fontsize=7.0, fontweight="bold", color=INK,
        bbox=dict(boxstyle="square,pad=0.22", facecolor="#FFFFFF", edgecolor="#444444", lw=0.6),
        zorder=5,
    )
    add_ieee_panel_title(ax2, "b", "All 21 Paired Ablation Contrasts (7 Tasks, 5 Corpora)", y=1.115)

    fig.subplots_adjust(left=0.145, right=0.985, bottom=0.125, top=0.815)
    save_fig(fig, "fig3_baselines_and_ablations")


# ---------------------------------------------------------------------------
# Supplemental Figure S1: IEEE Transactions Multi-Horizon Window Sweep
# ---------------------------------------------------------------------------
def plot_figS1_window_horizon(controls: dict, wesad: dict) -> None:
    rows = list(controls["window_horizon_sweep"])
    w_rows = []
    for r in wesad["stage4_wesad"]["window_horizon_sweep"]:
        rr = dict(r)
        rr["base_condition"] = "wesad_stress_vs_baseline"
        rr["window_s"] = int(r["win_s"])
        w_rows.append(rr)
    all_rows = rows + w_rows

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.55), gridspec_kw={"wspace": 0.22})

    bases = [
        ("wesad_stress_vs_baseline", "WESAD: Stress vs. Baseline", "#0C5DA5", "o", "II-U"),
        ("smarted_arousal_vs_rest", "SMARTED: Arousal vs. Rest", "#007F6E", "D", "III-N"),
        ("ceap360vr_arousal", "CEAP-360VR: Arousal", "#C96A00", "s", "II-C"),
        ("smerdov_mental_load", "Smerdov: Mental Load", "#555555", "^", "II-C"),
    ]

    for w_val in (10, 20, 30, 60):
        ax1.axvline(w_val, color=GRID, linestyle=":", linewidth=0.6, zorder=0)
        ax2.axvline(w_val, color=GRID, linestyle=":", linewidth=0.6, zorder=0)

    ax2.axhspan(-0.03, 0.03, color=SESOI_FILL, alpha=0.09, zorder=0)
    ax2.axhline(-0.03, color=SESOI_EDGE, linestyle="--", linewidth=0.75, zorder=1)
    ax2.axhline(0.03, color=SESOI_EDGE, linestyle="--", linewidth=0.75, zorder=1)
    ax2.axhline(0.0, color="#222222", linestyle="-", linewidth=0.65, zorder=1)

    for idx, (bkey, blbl, col, mk, rcode) in enumerate(bases):
        sub = sorted([r for r in all_rows if r["base_condition"] == bkey], key=lambda x: x["window_s"])
        ws = np.array([r["window_s"] for r in sub], dtype=float)
        ws_j = ws + (idx - 1.5) * 0.90
        f1_full = np.array([r["metrics"]["full"]["macro_f1"] for r in sub])
        f1_nobpm = np.array([r["metrics"]["noBPM"]["macro_f1"] for r in sub])
        d_del = [r["macro_f1_inference"]["delta_del"] for r in sub]
        ci90 = [r["macro_f1_inference"]["tost_ci90"] for r in sub]
        tost_ok = [bool(r["macro_f1_inference"]["tost_equivalent"]) for r in sub]

        ax1.fill_between(ws, f1_full, f1_nobpm, color=col, alpha=0.09, zorder=1)
        ax1.plot(ws, f1_full, marker=mk, color=col, ls="-", linewidth=1.6, markersize=5.8,
                 markeredgecolor="#111111", markeredgewidth=0.55, zorder=3)
        ax1.plot(ws, f1_nobpm, marker=mk, color=col, linestyle="--", linewidth=1.25,
                 markersize=5.2, markerfacecolor="white", markeredgecolor=col, markeredgewidth=1.1, zorder=2)

        y_end = 0.5 * (f1_full[-1] + f1_nobpm[-1])
        ax1.text(
            62.0, y_end, f"{rcode}",
            va="center", ha="left", fontsize=7.2, fontweight="bold", color=col,
            bbox=dict(boxstyle="square,pad=0.14", facecolor="white", edgecolor=col, lw=0.6),
        )

        ax2.plot(ws_j, d_del, color=col, linewidth=1.35, zorder=2)
        for wi, dd, (c_lo, c_hi), ok in zip(ws_j, d_del, ci90, tost_ok):
            ax2.errorbar(
                wi, dd,
                yerr=[[max(0.0, dd - c_lo)], [max(0.0, c_hi - dd)]],
                fmt=mk, color=col, ecolor=col, elinewidth=1.15, capsize=2.5, capthick=0.85,
                markersize=6.0,
                markerfacecolor=col if ok else "white",
                markeredgecolor="#111111" if ok else col,
                markeredgewidth=0.6 if ok else 1.25,
                zorder=4,
            )

    ax1.set_xticks([10, 20, 30, 60])
    ax1.set_xlim(6, 68.5)
    ax1.set_ylim(0.08, 0.96)
    ax1.set_xlabel("Analysis Window Horizon $W$ (seconds)", fontsize=8.8)
    ax1.set_ylabel("ALON Pooled Macro-F1", fontsize=8.8)
    ax1.grid(axis="y", color=GRID, linestyle=":", linewidth=0.55, zorder=0)
    h_ls = [
        plt.Line2D([0], [0], color="#222222", linestyle="-", lw=1.6, marker="o", markersize=4.8, markeredgecolor="#111111", label="Solid / filled: Full trimodal"),
        plt.Line2D([0], [0], color="#222222", linestyle="--", lw=1.25, marker="o", markersize=4.8, markerfacecolor="white", markeredgecolor="#222222", label="Dashed / open: noBPM"),
    ]
    l_ls = ax1.legend(handles=h_ls, loc="lower right", bbox_to_anchor=(0.98, 0.24), frameon=True,
                      facecolor="#FFFFFF", edgecolor="#333333", fontsize=7.2)
    l_ls.get_frame().set_linewidth(0.55)
    add_ieee_panel_title(ax1, "a", "Decoding Performance Across Window Horizons")

    ax2.set_xticks([10, 20, 30, 60])
    ax2.set_xlim(5.5, 65.5)
    ax2.set_ylim(-0.072, 0.125)
    ax2.set_xlabel("Analysis Window Horizon $W$ (seconds)", fontsize=8.8)
    ax2.set_ylabel(r"HR Deletion Impact $\Delta_{\mathrm{del}}$ (90% TOST CI)", fontsize=8.8)
    ax2.grid(axis="y", color=GRID, linestyle=":", linewidth=0.55, zorder=0)
    ax2.text(46.0, -0.034, r"$\pm 0.03$ TOST SESOI", ha="center", va="top",
             fontsize=7.2, fontweight="bold", color=SESOI_EDGE)
    ax2.text(
        0.02, 0.96, "SMARTED passes III-N at all 4 horizons\n" + r"($p_{\mathrm{boot}} = 0.0002\mathrm{-}0.0438$)",
        transform=ax2.transAxes, ha="left", va="top", fontsize=7.2, fontweight="bold", color="#00695C",
        bbox=dict(boxstyle="square,pad=0.22", facecolor="#EEF9F7", edgecolor="#007F6E", lw=0.6),
    )
    h_mk = [
        plt.Line2D([0], [0], marker="D", linestyle="None", markerfacecolor="#222222", markeredgecolor="#111111", markersize=5.6, label="Filled: TOST pass"),
        plt.Line2D([0], [0], marker="o", linestyle="None", markerfacecolor="white", markeredgecolor="#222222", markeredgewidth=1.2, markersize=5.4, label="Open: TOST fail"),
    ]
    l_mk = ax2.legend(handles=h_mk, loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#333333", fontsize=7.2)
    l_mk.get_frame().set_linewidth(0.55)
    add_ieee_panel_title(ax2, "b", "HR Removal Sensitivity Across Horizons (90% TOST CI)")

    shared_h = [
        plt.Line2D([0], [0], color=col, lw=1.6, marker=mk, markersize=5.8, markeredgecolor="#111111", markeredgewidth=0.55, label=blbl)
        for _bk, blbl, col, mk, _rc in bases
    ]
    l_sh = fig.legend(
        handles=shared_h, loc="upper center", bbox_to_anchor=(0.51, 1.005),
        ncol=4, frameon=True, facecolor="#FFFFFF", edgecolor="#333333",
        fontsize=7.8, columnspacing=1.25, handletextpad=0.4, borderpad=0.40,
    )
    l_sh.get_frame().set_linewidth(0.6)

    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.135, top=0.83)
    save_fig(fig, "figS1_window_horizon")


# ---------------------------------------------------------------------------
# Supplemental Figure S2: IEEE Transactions Motion Collapse & Calibration
# ---------------------------------------------------------------------------
def plot_figS2_ambulatory_and_calibration(
    conc: dict,
    d10: dict,
    wesad: dict,
    audit_v2: dict,
    audit_v3: dict,
    r9_ctrl: dict,
) -> None:
    fig = plt.figure(figsize=(13.2, 4.75))
    outer = GridSpec(1, 2, figure=fig, width_ratios=[0.96, 1.30], wspace=0.26)
    gs_a = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 0], width_ratios=[1.65, 1.0], wspace=0.34)
    ax1a = fig.add_subplot(gs_a[0, 0])
    ax1b = fig.add_subplot(gs_a[0, 1])
    ax2 = fig.add_subplot(outer[0, 1])

    col_seat = "#0C5DA5"
    col_walk = "#C82423"

    sv = conc["seated_video"]
    wk = conc["ambulatory_walking"]

    x_a1 = np.array([0.0, 1.0])
    w_bar = 0.34
    s_a1 = [sv["mean_e4_ibi_coverage"], sv["hr_bpm_ecg_vs_ppg"]["r"]]
    w_a1 = [wk["mean_e4_ibi_coverage"], wk["hr_bpm_ecg_vs_ppg"]["r"]]
    b1 = ax1a.bar(x_a1 - w_bar / 2, s_a1, width=w_bar, color=col_seat, edgecolor="#111111", linewidth=0.6, zorder=3,
                  label="Seated Video ($n = 1{,}776$)")
    b2 = ax1a.bar(x_a1 + w_bar / 2, w_a1, width=w_bar, color=col_walk, edgecolor="#111111", linewidth=0.6, hatch="///", zorder=3,
                  label="Ambulatory Walking ($n = 1{,}776$)")

    for rect, v in zip(b1, s_a1):
        ax1a.text(rect.get_x() + rect.get_width() / 2, v + 0.022, f"{v + 1e-9:.3f}",
                  ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col_seat)
    for rect, v in zip(b2, w_a1):
        ax1a.text(rect.get_x() + rect.get_width() / 2, v + 0.022, f"{v + 1e-9:.3f}",
                  ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col_walk)

    ax1a.text(0.17, 0.27, "\u221211.5\u00d7\ncoverage", ha="center", va="center",
              fontsize=7.1, fontweight="bold", color="#A61C1C",
              bbox=dict(boxstyle="square,pad=0.18", facecolor="#FDF2F2", edgecolor="#C82423", lw=0.6))
    ax1a.text(1.17, 0.72, "\u22120.382 $r$", ha="center", va="center",
              fontsize=7.1, fontweight="bold", color="#A61C1C",
              bbox=dict(boxstyle="square,pad=0.18", facecolor="#FDF2F2", edgecolor="#C82423", lw=0.6))

    ax1a.set_xticks(x_a1)
    ax1a.set_xticklabels(["E4 IBI Coverage\n(Proportion)", "HR Concordance\n(Pearson $r$)"], fontsize=8.0, color=INK)
    ax1a.set_ylim(0.0, 1.06)
    ax1a.set_ylabel("Proportion / Pearson $r$", fontsize=8.5)
    ax1a.grid(axis="y", color=GRID, linestyle=":", linewidth=0.55, zorder=0)

    s_mae = sv["hr_bpm_ecg_vs_ppg"]["mae"]
    w_mae = wk["hr_bpm_ecg_vs_ppg"]["mae"]
    ax1b.bar([-w_bar / 2], [s_mae], width=w_bar, color=col_seat, edgecolor="#111111", linewidth=0.6, zorder=3)
    ax1b.bar([w_bar / 2], [w_mae], width=w_bar, color=col_walk, edgecolor="#111111", linewidth=0.6, hatch="///", zorder=3)
    ax1b.text(-w_bar / 2, s_mae + 0.45, f"{s_mae + 1e-9:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col_seat)
    ax1b.text(w_bar / 2, w_mae + 0.45, f"{w_mae + 1e-9:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col_walk)
    ax1b.text(-0.18, 12.0, "9.3\u00d7\nerror", ha="center", va="center",
              fontsize=7.1, fontweight="bold", color="#A61C1C",
              bbox=dict(boxstyle="square,pad=0.18", facecolor="#FDF2F2", edgecolor="#C82423", lw=0.6))
    ax1b.set_xticks([0.0])
    ax1b.set_xticklabels(["HR Error\n(MAE, BPM)"], fontsize=8.0, color=INK)
    ax1b.set_xlim(-0.55, 0.55)
    ax1b.set_ylim(0.0, 20.5)
    ax1b.set_ylabel("HR MAE (BPM)", fontsize=8.5)
    ax1b.grid(axis="y", color=GRID, linestyle=":", linewidth=0.55, zorder=0)

    l_a = ax1a.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.022),
        ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#333333",
        fontsize=7.2, columnspacing=1.0, handletextpad=0.35, borderpad=0.30,
    )
    l_a.get_frame().set_linewidth(0.55)
    add_ieee_panel_title(ax1a, "a", "EmoWear Motion Collapse: Chest ECG vs. Wrist PPG", y=1.145)

    # ---- Panel (b): Strictly Pre-Task Causal vs. Transductive Subj-Z ----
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

    # Updated Gate-3-before-Gate-4 regimes: CASE Subj-Z (ALON) -> II-R, WESAD Causal Rest (ALON) -> II-R
    cal_specs = [
        ("Raw", we_raw, "II-U", "#0C5DA5"),
        ("Causal\nRest", we_cc, "II-R", "#C82423"),
        ("Subj-Z", we_tz, "II-R", "#C82423"),
        ("Raw", cs_raw, "I", "#C96A00"),
        ("Causal\nStart", cs_cc, "I", "#C96A00"),
        ("Subj-Z", cs_tz, "II-R", "#C82423"),
        ("Raw", sw_raw, "II-C", "#666666"),
        ("Causal\nR1", sw_cc, "I", "#C96A00"),
        ("Subj-Z", sw_tz, "II-R", "#C82423"),
    ]
    x2 = np.array([0.0, 1.0, 2.0, 3.35, 4.35, 5.35, 6.70, 7.70, 8.70])
    w2 = 0.255
    f1_full = [r["metrics"]["full"]["macro_f1"] for _, r, _, _ in cal_specs]
    f1_bpm = [r["metrics"]["BPM"]["macro_f1"] for _, r, _, _ in cal_specs]
    f1_nobpm = [r["metrics"]["noBPM"]["macro_f1"] for _, r, _, _ in cal_specs]

    for x_lo, x_hi, ctitle in [
        (-0.50, 2.50, "WESAD: Stress"),
        (2.85, 5.85, "CASE: High Arousal"),
        (6.20, 9.20, "SWELL-KW: Stress"),
    ]:
        ax2.axvspan(x_lo, x_hi, color=BAND_ALT, alpha=0.88, zorder=0)
        ax2.text((x_lo + x_hi) / 2.0, 1.072, ctitle, ha="center", va="top",
                 fontsize=8.1, fontweight="bold", color=INK)

    ax2.bar(x2 - w2, f1_full, width=w2 * 0.90, color="#0C5DA5", edgecolor="#111111", linewidth=0.55, label="Full Trimodal", zorder=3)
    ax2.bar(x2, f1_bpm, width=w2 * 0.90, color="#C96A00", edgecolor="#111111", linewidth=0.55, hatch="///", label="HR-Only (BPM)", zorder=3)
    ax2.bar(x2 + w2, f1_nobpm, width=w2 * 0.90, color="#007F6E", edgecolor="#111111", linewidth=0.55, hatch="...", label="noBPM (HRV+EDA)", zorder=3)

    for xi, (_lbl, _row, rcode, rcol), vf, vb, vn in zip(x2, cal_specs, f1_full, f1_bpm, f1_nobpm):
        y_top = max(vf, vb, vn) + 0.025
        ax2.text(
            xi, y_top, rcode, ha="center", va="bottom",
            fontsize=6.6, fontweight="bold", color=rcol,
            bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor=rcol, lw=0.6),
            zorder=4,
        )

    ax2.annotate(
        "+19.6 pp vs.\nCausal R1\n(N=22 vs. 15)",
        xy=(8.70, f1_bpm[8] + 0.005),
        xytext=(7.38, 0.870),
        ha="center", va="center",
        fontsize=6.6, fontweight="bold", color="#A61C1C",
        bbox=dict(boxstyle="square,pad=0.18", facecolor="#FDF2F2", edgecolor="#C82423", lw=0.6),
        arrowprops=dict(arrowstyle="->", color="#C82423", lw=0.85, connectionstyle="arc3,rad=-0.18"),
        zorder=5,
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for lbl, _, _, _ in cal_specs], fontsize=7.6, color=INK)
    ax2.set_xlim(-0.58, 9.28)
    ax2.set_ylim(0.35, 1.09)
    ax2.set_ylabel("ALON Pooled Macro-F1", fontsize=8.5)
    ax2.grid(axis="y", color=GRID, linestyle=":", linewidth=0.55, zorder=0)
    l_b = ax2.legend(
        loc="lower center", bbox_to_anchor=(0.50, 1.022),
        ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#333333",
        fontsize=7.3, columnspacing=1.0, handletextpad=0.35, borderpad=0.30,
    )
    l_b.get_frame().set_linewidth(0.55)
    add_ieee_panel_title(ax2, "b", "Strictly Pre-Task Causal vs. Transductive Subj-Z Calibration", y=1.145)

    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.145, top=0.800)
    save_fig(fig, "figS2_ambulatory_calibration")


def main() -> None:
    all_cond = json.loads((OUT_DIR / "results_all_conditions.json").read_text(encoding="utf-8"))
    baselines = json.loads((OUT_DIR / "results_baselines.json").read_text(encoding="utf-8"))
    controls = json.loads((OUT_DIR / "results_controls.json").read_text(encoding="utf-8"))
    wesad = json.loads((OUT_DIR / "results_wesad.json").read_text(encoding="utf-8"))
    rev_ctrl = json.loads((OUT_DIR / "results_reviewer_controls.json").read_text(encoding="utf-8"))
    audit_v2 = json.loads((OUT_DIR / "results_audit_v2.json").read_text(encoding="utf-8"))
    audit_v3 = json.loads((OUT_DIR / "results_audit_v3_tabular.json").read_text(encoding="utf-8"))
    d10 = json.loads((OUT_DIR / "results_10datasets.json").read_text(encoding="utf-8"))
    rv4 = json.loads((OUT_DIR / "results_regime_v4_10ds.json").read_text(encoding="utf-8"))
    conc = json.loads((OUT_DIR / "emowear_ambulatory_concordance.json").read_text(encoding="utf-8"))
    r9_ctrl = json.loads((OUT_DIR / "results_reviewer9_controls.json").read_text(encoding="utf-8"))

    plot_fig0_graphical_abstract(rv4["stage1_22_conditions"])
    plot_fig1_regime_landscape(all_cond, wesad["stage1_wesad"], d10["stage1_new_7"], rv4["stage1_22_conditions"])
    plot_fig2_hr_hrv_coupling(controls, wesad, baselines, audit_v2, audit_v3, d10, rv4, r9_ctrl)
    plot_fig3_baselines_and_ablations(baselines, wesad, rev_ctrl, audit_v3, d10, rv4)
    plot_figS1_window_horizon(controls, wesad)
    plot_figS2_ambulatory_and_calibration(conc, d10, wesad, audit_v2, audit_v3, r9_ctrl)
    print(f"Generated 6 SciencePlots IEEE Transactions figures (600 DPI PNG + vector PDF) in {FIG_DIR}")


if __name__ == "__main__":
    main()

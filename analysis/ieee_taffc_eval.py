#!/usr/bin/env python3
"""
IEEE TAFFC Statistical Evaluation & CBAT Diagnostic Harness
===========================================================

Plug-and-play evaluation script for the three-regime autonomic workload / affect
benchmark and Conditional BPM Ablation Test (CBAT) under ALON and baselines.

Verified dependencies: Python 3.11 stdlib + NumPy + SciPy (no pandas/sklearn required).

Key Capabilities:
  1. Subject-disjointness assertions across train/test splits.
  2. Imbalanced & ordinal classification metrics:
       Accuracy, Balanced Accuracy, Macro-F1, Quadratic Weighted Kappa (QWK),
       Ordinal MAE, Spearman rho, Majority-Class (Zero-R) accuracy,
       Multi-class Brier score, and Expected Calibration Error (ECE).
  3. Paired contrasts:
       delta_del = M_full - M_noBPM  (redundancy / deletion test)
       delta_add = M_full - M_BPM    (multimodal added-value test)
  4. Subject-clustered statistical inference:
       - Subject-clustered bootstrap 95% (and 90% TOST) CIs (default B = 10,000)
       - Exact (N_subj <= 12) or Monte-Carlo paired subject sign-flip permutation tests
       - Parametric paired-t TOST & subject-bootstrap TOST equivalence testing (+/- delta)
       - Holm-Bonferroni FWER and Benjamini-Hochberg FDR multiplicity adjustments
  5. Gated descriptive BCRI + automated Regime I / II / III classification.
  6. Ablation integrity diagnostics (X_full vs X_noBPM L2 norm, prediction agreement %,
     Cohen's kappa, zero-variance/tie red flags) and HR-corrected HRV helpers
     (cvRMSSD = rMSSD / mean_RR**2, ln_cvRMSSD, and R^2(BPM | bimodal features)).

CSV Input Schema (--input <path.csv>):
  Required columns:
    condition, model, fold, subject_id, config, y_true, y_pred
    where config in {"full", "noBPM", "BPM"} (case-insensitive normalized).
  Optional columns:
    seed           (int/str, default "0")
    train_subjects (semicolon/pipe-separated subject IDs for fold leakage assertion)
    prob_0 .. prob_{K-1} (predicted class probabilities for Brier / ECE)
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import platform
import random
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import scipy
from scipy import stats


# ==============================================================================
# 1. Subject-Disjointness & Data Leakage Guards
# ==============================================================================

def assert_subject_disjoint(
    train_subjects: Iterable[str],
    test_subjects: Iterable[str],
    context: str = "",
) -> None:
    """Assert strict subject disjointness between training and test partitions."""
    train_set = {str(s).strip() for s in train_subjects if str(s).strip()}
    test_set = {str(s).strip() for s in test_subjects if str(s).strip()}
    overlap = train_set & test_set
    assert not overlap, (
        f"Subject leakage detected{' (' + context + ')' if context else ''}: "
        f"overlapping subjects = {sorted(overlap)}"
    )
    assert len(train_set) > 0 and len(test_set) > 0, (
        f"Empty train or test subject set{' (' + context + ')' if context else ''}."
    )


def verify_fold_disjointness(rows: Sequence[dict]) -> Tuple[int, List[str]]:
    """Verify subject disjointness on every fold that provides train_subjects."""
    fold_train: Dict[Tuple[str, str], set] = defaultdict(set)
    fold_test: Dict[Tuple[str, str], set] = defaultdict(set)
    for row in rows:
        cond = row["condition"]
        fold = str(row["fold"])
        subj = str(row["subject_id"]).strip()
        fold_test[(cond, fold)].add(subj)
        raw_train = row.get("train_subjects", "")
        if raw_train:
            parts = [p.strip() for p in raw_train.replace("|", ";").split(";") if p.strip()]
            fold_train[(cond, fold)].update(parts)

    checked = 0
    notes: List[str] = []
    for key, test_set in sorted(fold_test.items()):
        train_set = fold_train.get(key, set())
        if train_set:
            assert_subject_disjoint(train_set, test_set, context=f"condition={key[0]}, fold={key[1]}")
            checked += 1
    if checked == 0:
        notes.append("WARNING: 'train_subjects' column absent; verified test subject groupings only.")
    return checked, notes


# ==============================================================================
# 2. Core Ordinal, Imbalanced, & Calibration Metrics
# ==============================================================================

def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks (handling ties) without SciPy constant warnings."""
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def compute_spearman_rho(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Spearman rank correlation safely (returns 0.0 on zero-variance vectors)."""
    if len(y_true) < 2:
        return 0.0
    rx = _average_ranks(y_true.astype(np.float64))
    ry = _average_ranks(y_pred.astype(np.float64))
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    denom = math.sqrt(float(np.dot(dx, dx) * np.dot(dy, dy)))
    if denom <= 1e-15:
        return 0.0
    return float(np.dot(dx, dy) / denom)


def confusion_matrix_from_indices(
    y_true_idx: np.ndarray,
    y_pred_idx: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Fast confusion matrix O[i, j] (true=i, pred=j) using np.bincount."""
    flat = y_true_idx.astype(np.int64) * num_classes + y_pred_idx.astype(np.int64)
    counts = np.bincount(flat, minlength=num_classes * num_classes)
    return counts.reshape((num_classes, num_classes))


def metrics_from_confusion_matrix(
    cm: np.ndarray,
    class_values: np.ndarray,
) -> Dict[str, float]:
    """Derive Accuracy, Balanced Accuracy, Macro-F1, QWK, Ordinal MAE, and Zero-R Acc."""
    n = int(cm.sum())
    k = cm.shape[0]
    if n == 0:
        return {
            "accuracy": 0.0,
            "balanced_accuracy": 0.0,
            "macro_f1": 0.0,
            "qwk": 0.0,
            "ordinal_mae": 0.0,
            "majority_class_acc": 0.0,
        }

    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    pred_count = cm.sum(axis=0).astype(np.float64)

    accuracy = float(tp.sum() / n)
    majority_class_acc = float(support.max() / n)

    present = support > 0
    recalls = np.zeros(k, dtype=np.float64)
    recalls[present] = tp[present] / support[present]
    balanced_accuracy = float(recalls[present].mean()) if np.any(present) else 0.0

    f1_denom = 2.0 * tp + (pred_count - tp) + (support - tp)
    f1_scores = np.zeros(k, dtype=np.float64)
    valid_f1 = f1_denom > 0
    f1_scores[valid_f1] = (2.0 * tp[valid_f1]) / f1_denom[valid_f1]
    macro_f1 = float(f1_scores[present].mean()) if np.any(present) else 0.0

    # Quadratic Weighted Kappa
    if k < 2:
        qwk = 0.0
    else:
        idx = np.arange(k, dtype=np.float64)
        w = ((idx[:, None] - idx[None, :]) ** 2) / float((k - 1) ** 2)
        expected = np.outer(support, pred_count) / float(n)
        denom_qwk = float((w * expected).sum())
        num_qwk = float((w * cm).sum())
        if denom_qwk <= 1e-15:
            qwk = 1.0 if num_qwk <= 1e-15 else 0.0
        else:
            qwk = 1.0 - (num_qwk / denom_qwk)

    # Ordinal MAE using class_values
    abs_err_mat = np.abs(class_values[:, None] - class_values[None, :])
    ordinal_mae = float((abs_err_mat * cm).sum() / n)

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "qwk": float(qwk),
        "ordinal_mae": ordinal_mae,
        "majority_class_acc": majority_class_acc,
    }


def compute_brier_and_ece(
    y_true_idx: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 15,
) -> Tuple[float, float]:
    """Compute multi-class Brier score (range [0, 2]) and uniform-bin ECE."""
    n, k = probs.shape
    if n == 0:
        return 0.0, 0.0
    one_hot = np.zeros((n, k), dtype=np.float64)
    one_hot[np.arange(n), y_true_idx] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == y_true_idx).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(mask.sum())
        if count > 0:
            acc_b = float(correct[mask].mean())
            conf_b = float(confidences[mask].mean())
            ece += (count / float(n)) * abs(acc_b - conf_b)
    return brier, float(ece)


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: np.ndarray,
    probs: Optional[np.ndarray] = None,
) -> Dict[str, Optional[float]]:
    """Compute the full IEEE TAFFC metric suite for a prediction array."""
    class_to_idx = {int(c): i for i, c in enumerate(classes)}
    yt_idx = np.array([class_to_idx[int(v)] for v in y_true], dtype=np.int64)
    yp_idx = np.array([class_to_idx[int(v)] for v in y_pred], dtype=np.int64)

    cm = confusion_matrix_from_indices(yt_idx, yp_idx, len(classes))
    out: Dict[str, Optional[float]] = metrics_from_confusion_matrix(cm, classes.astype(np.float64))
    out["spearman_rho"] = compute_spearman_rho(y_true, y_pred)
    if probs is not None:
        brier, ece = compute_brier_and_ece(yt_idx, probs)
        out["brier_score"] = brier
        out["ece"] = ece
    else:
        out["brier_score"] = None
        out["ece"] = None
    out["n_samples"] = float(len(y_true))
    return out


# ==============================================================================
# 3. Subject-Clustered Inference, TOST, & Multiplicity Corrections
# ==============================================================================

def _subject_confusion_stack(
    subject_ids: Sequence[str],
    y_true_idx_by_subj: Dict[str, np.ndarray],
    y_pred_idx_by_subj: Dict[str, np.ndarray],
    num_classes: int,
) -> np.ndarray:
    """Build array of shape (N_subj, K, K) for ultra-fast clustered resampling."""
    stack = np.zeros((len(subject_ids), num_classes, num_classes), dtype=np.int64)
    for i, sid in enumerate(subject_ids):
        stack[i] = confusion_matrix_from_indices(
            y_true_idx_by_subj[sid], y_pred_idx_by_subj[sid], num_classes
        )
    return stack


def subject_clustered_bootstrap_contrast(
    cm_a_stack: np.ndarray,
    cm_b_stack: np.ndarray,
    class_values: np.ndarray,
    metric_name: str,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Subject-clustered bootstrap for paired contrast delta = M(A) - M(B).

    Resamples subjects with replacement (B replicates), pools confusion matrices
    across sampled subjects, and computes both 95% percentile CI and 90% CI (for TOST).
    """
    n_subj = cm_a_stack.shape[0]
    rng = np.random.default_rng(seed)

    obs_a = metrics_from_confusion_matrix(cm_a_stack.sum(axis=0), class_values)[metric_name]
    obs_b = metrics_from_confusion_matrix(cm_b_stack.sum(axis=0), class_values)[metric_name]
    obs_delta = obs_a - obs_b

    boot_deltas = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n_subj, size=n_subj)
        cm_a_b = cm_a_stack[idx].sum(axis=0)
        cm_b_b = cm_b_stack[idx].sum(axis=0)
        m_a = metrics_from_confusion_matrix(cm_a_b, class_values)[metric_name]
        m_b = metrics_from_confusion_matrix(cm_b_b, class_values)[metric_name]
        boot_deltas[b] = m_a - m_b

    ci95_lo, ci95_hi = np.percentile(boot_deltas, [2.5, 97.5])
    ci90_lo, ci90_hi = np.percentile(boot_deltas, [5.0, 95.0])
    return {
        "obs_a": float(obs_a),
        "obs_b": float(obs_b),
        "obs_delta": float(obs_delta),
        "boot_mean": float(boot_deltas.mean()),
        "boot_sd": float(boot_deltas.std(ddof=1)),
        "ci95_lo": float(ci95_lo),
        "ci95_hi": float(ci95_hi),
        "ci90_lo": float(ci90_lo),
        "ci90_hi": float(ci90_hi),
        "boot_deltas": boot_deltas,  # kept internally for bootstrap TOST
    }


def paired_subject_permutation_test(
    cm_a_stack: np.ndarray,
    cm_b_stack: np.ndarray,
    class_values: np.ndarray,
    metric_name: str,
    max_exact_n: int = 12,
    n_perm: int = 10000,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Cluster-valid paired permutation test swapping config labels (A <-> B) per subject.

    Uses exact enumeration of all 2^N_subj subject swaps when N_subj <= 12,
    and Monte-Carlo sampling otherwise. Preserves within-subject window correlation
    and works cleanly even for nonlinear dataset metrics (Macro-F1, QWK).
    """
    n_subj = cm_a_stack.shape[0]
    obs_a = metrics_from_confusion_matrix(cm_a_stack.sum(axis=0), class_values)[metric_name]
    obs_b = metrics_from_confusion_matrix(cm_b_stack.sum(axis=0), class_values)[metric_name]
    obs_delta = obs_a - obs_b
    abs_obs = abs(obs_delta)

    if n_subj <= max_exact_n:
        total = 1 << n_subj
        ge_count = 0
        gt_one_sided = 0
        for bits in itertools.product((0, 1), repeat=n_subj):
            mask = np.array(bits, dtype=bool)
            cm_p1 = cm_a_stack[~mask].sum(axis=0) + cm_b_stack[mask].sum(axis=0)
            cm_p2 = cm_b_stack[~mask].sum(axis=0) + cm_a_stack[mask].sum(axis=0)
            d = (
                metrics_from_confusion_matrix(cm_p1, class_values)[metric_name]
                - metrics_from_confusion_matrix(cm_p2, class_values)[metric_name]
            )
            if abs(d) >= abs_obs - 1e-12:
                ge_count += 1
            if d >= obs_delta - 1e-12:
                gt_one_sided += 1
        p_two = ge_count / float(total)
        p_one_gt = gt_one_sided / float(total)
        mode = f"exact_2^{n_subj}={total}"
    else:
        rng = np.random.default_rng(seed)
        ge_count = 0
        gt_one_sided = 0
        for _ in range(n_perm):
            mask = rng.integers(0, 2, size=n_subj, dtype=bool)
            cm_p1 = cm_a_stack[~mask].sum(axis=0) + cm_b_stack[mask].sum(axis=0)
            cm_p2 = cm_b_stack[~mask].sum(axis=0) + cm_a_stack[mask].sum(axis=0)
            d = (
                metrics_from_confusion_matrix(cm_p1, class_values)[metric_name]
                - metrics_from_confusion_matrix(cm_p2, class_values)[metric_name]
            )
            if abs(d) >= abs_obs - 1e-12:
                ge_count += 1
            if d >= obs_delta - 1e-12:
                gt_one_sided += 1
        p_two = (ge_count + 1.0) / float(n_perm + 1.0)
        p_one_gt = (gt_one_sided + 1.0) / float(n_perm + 1.0)
        mode = f"monte_carlo_R={n_perm}"

    return {
        "obs_delta": float(obs_delta),
        "p_two_sided": float(p_two),
        "p_one_sided_greater": float(p_one_gt),
        "mode": mode,
    }


def tost_equivalence_test(
    subject_diffs: np.ndarray,
    margin_delta: float,
    boot_deltas: Optional[np.ndarray] = None,
    alpha: float = 0.05,
) -> Dict[str, object]:
    """
    Two One-Sided Tests (TOST) for practical equivalence within [-delta, +delta].

    Computes both:
      1) Parametric paired Student-t TOST across per-subject differences d_s.
      2) Non-parametric subject-clustered bootstrap TOST (from 90% CI & tail probs).
    """
    assert margin_delta > 0.0, "Equivalence margin delta must be strictly positive."
    n = len(subject_diffs)
    mean_d = float(np.mean(subject_diffs))
    sd_d = float(np.std(subject_diffs, ddof=1)) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(n) if n > 0 else 0.0
    zero_var_flag = se_d <= 1e-15

    if n < 2:
        p_t1, p_t2, p_tost_param = 1.0, 1.0, 1.0
    elif zero_var_flag:
        # Zero subject variance: warn explicitly so masking bugs are never disguised as equivalence!
        in_margin = abs(mean_d) < margin_delta
        p_t1 = 0.0 if in_margin else 1.0
        p_t2 = 0.0 if in_margin else 1.0
        p_tost_param = 0.0 if in_margin else 1.0
    else:
        df = n - 1
        t1 = (mean_d + margin_delta) / se_d  # H01: mu <= -delta
        t2 = (mean_d - margin_delta) / se_d  # H02: mu >= +delta
        p_t1 = float(1.0 - stats.t.cdf(t1, df=df))
        p_t2 = float(stats.t.cdf(t2, df=df))
        p_tost_param = max(p_t1, p_t2)

    out: Dict[str, object] = {
        "margin_delta": float(margin_delta),
        "param_mean_diff": mean_d,
        "param_se": float(se_d),
        "param_p_lower": p_t1,
        "param_p_upper": p_t2,
        "param_p_tost": float(p_tost_param),
        "param_equivalent": bool(p_tost_param < alpha),
        "zero_variance_flag": bool(zero_var_flag),
    }

    if boot_deltas is not None and len(boot_deltas) > 0:
        b_cnt = float(len(boot_deltas))
        p_b1 = float((np.sum(boot_deltas <= -margin_delta) + 1.0) / (b_cnt + 1.0))
        p_b2 = float((np.sum(boot_deltas >= margin_delta) + 1.0) / (b_cnt + 1.0))
        ci90_lo, ci90_hi = np.percentile(boot_deltas, [100.0 * alpha, 100.0 * (1.0 - alpha)])
        p_boot_tost = max(p_b1, p_b2)
        ci_inside = (ci90_lo > -margin_delta) and (ci90_hi < margin_delta)
        out.update({
            "boot_p_lower": p_b1,
            "boot_p_upper": p_b2,
            "boot_p_tost": float(p_boot_tost),
            "boot_ci90_lo": float(ci90_lo),
            "boot_ci90_hi": float(ci90_hi),
            "boot_equivalent": bool(p_boot_tost < alpha and ci_inside),
        })

    return out


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni FWER-adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def benjamini_hochberg(p_values: Sequence[float]) -> List[float]:
    """Step-up Benjamini-Hochberg FDR q-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    q_values = [0.0] * m
    running_min = 1.0
    for rev_rank, (orig_idx, p) in enumerate(reversed(indexed)):
        rank_1based = m - rev_rank
        val = min(1.0, (m / float(rank_1based)) * float(p))
        running_min = min(running_min, val)
        q_values[orig_idx] = running_min
    return q_values


# ==============================================================================
# 4. Gated Descriptive BCRI & Three-Regime Taxonomy Classifier
# ==============================================================================

def compute_gated_bcri_and_regime(
    m_full: float,
    m_bpm: float,
    m_nobpm: float,
    m_zeror: float,
    p_add_adj: float,
    tost_equivalent: bool,
    integrity_ok: bool,
    lift_margin: float = 0.03,
    denom_margin: float = 0.03,
    alpha: float = 0.05,
) -> Dict[str, object]:
    """
    Compute gated descriptive BCRI and classify into Regime I / II / III.

    Regimes:
      - Regime I (Construct/Resolution-Collapsed):
          max(M_full, M_BPM) <= M_ZeroR + lift_margin
      - Regime III (Bimodal-Sufficient / Scalar-BPM Redundant):
          Not Regime I, M_full - M_BPM > 0 with p_add_adj < alpha,
          TOST equivalence holds for delta_del within +/- delta, and integrity_ok.
      - Regime II (Cardiac-Required / Non-Redundant or Negative Multimodal Transfer):
          Not Regime I and fails Regime III criteria (BPM deletion degrades performance,
          TOST fails, or M_BPM >= M_full).
    """
    delta_del = m_full - m_nobpm
    delta_add = m_full - m_bpm
    max_lift = max(m_full, m_bpm) - m_zeror

    # Gated descriptive BCRI
    if max_lift <= lift_margin:
        bcri: Optional[float] = None
        bcri_status = "GATED_COLLAPSED"
    elif delta_add < 0.0:
        bcri = None
        bcri_status = "GATED_NEGATIVE_TRANSFER"
    elif delta_add <= denom_margin:
        bcri = None
        bcri_status = "GATED_NEAR_ZERO_DENOM"
    else:
        bcri = float(delta_del / delta_add)
        bcri_status = "VALID"

    # Three-regime classification
    if max_lift <= lift_margin:
        regime = "Regime I (Construct/Resolution-Collapsed)"
    elif (
        integrity_ok
        and (m_full > m_zeror + lift_margin)
        and (delta_add > 0.0)
        and (p_add_adj < alpha)
        and tost_equivalent
    ):
        regime = "Regime III (Bimodal-Sufficient / Scalar-BPM Redundant)"
    else:
        regime = "Regime II (Cardiac-Required / Non-Redundant)"

    return {
        "bcri_gated": bcri,
        "bcri_gate_status": bcri_status,
        "regime": regime,
        "delta_del": float(delta_del),
        "delta_add": float(delta_add),
        "lift_over_zeror": float(max_lift),
    }


# ==============================================================================
# 5. Ablation Integrity Check & HR-Corrected HRV Helpers
# ==============================================================================

def _cohen_kappa_unweighted(y_a: np.ndarray, y_b: np.ndarray, classes: np.ndarray) -> float:
    """Compute unweighted Cohen's kappa between two discrete prediction vectors."""
    class_to_idx = {int(c): i for i, c in enumerate(classes)}
    idx_a = np.array([class_to_idx[int(v)] for v in y_a], dtype=np.int64)
    idx_b = np.array([class_to_idx[int(v)] for v in y_b], dtype=np.int64)
    cm = confusion_matrix_from_indices(idx_a, idx_b, len(classes))
    n = float(cm.sum())
    if n == 0:
        return 0.0
    p_o = float(np.trace(cm) / n)
    p_e = float(np.sum(cm.sum(axis=0) * cm.sum(axis=1)) / (n * n))
    if abs(1.0 - p_e) <= 1e-15:
        return 1.0 if abs(p_o - 1.0) <= 1e-15 else 0.0
    return float((p_o - p_e) / (1.0 - p_e))


def ablation_integrity_check(
    X_full: np.ndarray,
    X_noBPM: np.ndarray,
    y_pred_full: np.ndarray,
    y_pred_noBPM: np.ndarray,
    classes: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """
    Verify feature ablation actually modified model inputs and report prediction flip rates.

    Flags an INTEGRITY_ERROR if L2(X_full - X_noBPM) == 0, and emits a
    ZERO_FLIP_WARNING if inputs differ yet 0% of test predictions changed.
    """
    diff = np.asarray(X_full, dtype=np.float64) - np.asarray(X_noBPM, dtype=np.float64)
    l2_diff = float(np.linalg.norm(diff))
    mean_abs_diff = float(np.mean(np.abs(diff)))

    yp_f = np.asarray(y_pred_full, dtype=np.int64)
    yp_n = np.asarray(y_pred_noBPM, dtype=np.int64)
    if classes is None:
        classes = np.unique(np.concatenate([yp_f, yp_n]))

    n = len(yp_f)
    n_agree = int(np.sum(yp_f == yp_n))
    n_flipped = n - n_agree
    agree_pct = 100.0 * n_agree / float(n) if n > 0 else 0.0
    kappa_agree = _cohen_kappa_unweighted(yp_f, yp_n, classes)

    flags: List[str] = []
    if l2_diff <= 1e-12:
        flags.append("INTEGRITY_ERROR: X_full and X_noBPM are numerically identical (L2 diff == 0).")
    if l2_diff > 1e-12 and n_flipped == 0:
        flags.append("ZERO_FLIP_WARNING: Inputs differ but 0 window predictions changed (verify BPM gradient flow).")

    return {
        "l2_diff": l2_diff,
        "mean_abs_diff": mean_abs_diff,
        "n_windows": n,
        "n_flipped": n_flipped,
        "prediction_agreement_pct": float(agree_pct),
        "prediction_cohen_kappa": float(kappa_agree),
        "integrity_ok": bool(l2_diff > 1e-12),
        "flags": flags,
    }


def compute_hr_corrected_rmssd(
    rmssd_ms: np.ndarray,
    mean_rr_s: Optional[np.ndarray] = None,
    mean_bpm: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """
    Compute heart-rate-corrected rMSSD (cvRMSSD) to address RR-interval coupling (M2).

    Formula:
      mean_rr_s = 60.0 / mean_bpm (when mean_rr_s is omitted)
      cvRMSSD   = rMSSD_ms / (mean_rr_s ** 2)
      ln_cvRMSSD = ln(cvRMSSD)
    Also returns raw ln_rMSSD for paired comparison.
    """
    rmssd = np.asarray(rmssd_ms, dtype=np.float64)
    if mean_rr_s is None:
        if mean_bpm is None:
            raise ValueError("Provide either mean_rr_s or mean_bpm.")
        bpm = np.asarray(mean_bpm, dtype=np.float64)
        if np.any(bpm <= 0):
            raise ValueError("mean_bpm must be strictly positive.")
        rr_s = 60.0 / bpm
    else:
        rr_s = np.asarray(mean_rr_s, dtype=np.float64)

    if np.any(rmssd <= 0) or np.any(rr_s <= 0):
        raise ValueError("rmssd_ms and mean_rr_s must be strictly positive for log transform.")

    cv_rmssd = rmssd / (rr_s ** 2)
    return {
        "mean_rr_s": rr_s,
        "ln_rmssd": np.log(rmssd),
        "cv_rmssd": cv_rmssd,
        "ln_cv_rmssd": np.log(cv_rmssd),
    }


def compute_bpm_coupling_r2(
    bpm: np.ndarray,
    ln_rmssd: np.ndarray,
    eda_phasic: Optional[np.ndarray] = None,
) -> float:
    """Estimate OLS R^2 of predicting mean BPM from Ln rMSSD (and optionally cvxEDA)."""
    y = np.asarray(bpm, dtype=np.float64)
    cols = [np.ones_like(y), np.asarray(ln_rmssd, dtype=np.float64)]
    if eda_phasic is not None:
        cols.append(np.asarray(eda_phasic, dtype=np.float64))
    X = np.column_stack(cols)
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ beta
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot <= 1e-15:
        return 0.0
    return float(max(0.0, 1.0 - ss_res / ss_tot))


# ==============================================================================
# 6. CSV Loader & Multi-Condition Evaluation Pipeline
# ==============================================================================

def _normalize_config(raw: str) -> str:
    key = raw.strip().lower()
    if key in ("full", "a_full"):
        return "full"
    if key in ("nobpm", "no_bpm", "a_nobpm"):
        return "noBPM"
    if key in ("bpm", "a_bpm"):
        return "BPM"
    raise ValueError(f"Unknown config value '{raw}'; expected full, noBPM, or BPM.")


def load_predictions_csv(path: Path) -> List[dict]:
    """Load prediction records from CSV without requiring pandas."""
    rows: List[dict] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"condition", "model", "fold", "subject_id", "config", "y_true", "y_pred"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            missing = sorted(required - set(reader.fieldnames or []))
            raise ValueError(f"CSV missing required columns: {missing}")
        prob_cols = sorted(
            [c for c in reader.fieldnames if c.startswith("prob_")],
            key=lambda c: int(c.split("_", 1)[1]),
        )
        for row in reader:
            parsed = {
                "condition": row["condition"].strip(),
                "model": row["model"].strip(),
                "fold": row["fold"].strip(),
                "subject_id": row["subject_id"].strip(),
                "seed": row.get("seed", "0").strip() or "0",
                "config": _normalize_config(row["config"]),
                "y_true": int(float(row["y_true"])),
                "y_pred": int(float(row["y_pred"])),
                "train_subjects": row.get("train_subjects", "").strip(),
                "probs": [float(row[c]) for c in prob_cols] if prob_cols else None,
            }
            rows.append(parsed)
    return rows


def _zeror_metric_value(y_true: np.ndarray, classes: np.ndarray, metric_name: str) -> float:
    """Compute trivial Majority-Class (Zero-R) performance on the chosen metric."""
    counts = Counter(int(v) for v in y_true)
    maj_label = counts.most_common(1)[0][0]
    y_zeror = np.full_like(y_true, maj_label)
    res = evaluate_predictions(y_true, y_zeror, classes)
    return float(res[metric_name])


def evaluate_grouped_records(
    rows: Sequence[dict],
    primary_metric: str = "macro_f1",
    equiv_margin: float = 0.03,
    lift_margin: float = 0.03,
    denom_margin: float = 0.03,
    n_bootstrap: int = 10000,
    seed: int = 42,
    ablation_inputs: Optional[Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]]] = None,
) -> Dict[str, object]:
    """
    Run the complete IEEE TAFFC evaluation pipeline grouped by (condition, model).

    Multi-seed design:
      - Overall metrics and seed SD are averaged over seeds.
      - Subject-level statistical tests pool within-subject predictions per config
        so subjects remain the independent clustering unit (avoiding seed pseudoreplication).
    """
    folds_checked, fold_notes = verify_fold_disjointness(rows)

    grouped: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for r in rows:
        grouped[(r["condition"], r["model"])].append(r)

    results: List[Dict[str, object]] = []
    for (cond, model), grp in sorted(grouped.items()):
        classes = np.array(sorted({r["y_true"] for r in grp} | {r["y_pred"] for r in grp}), dtype=np.int64)
        class_vals = classes.astype(np.float64)
        class_to_idx = {int(c): i for i, c in enumerate(classes)}

        by_cfg_seed: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
        by_cfg_subj: Dict[str, Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))
        for r in grp:
            by_cfg_seed[(r["config"], r["seed"])].append(r)
            by_cfg_subj[r["config"]][r["subject_id"]].append(r)

        missing_cfgs = [c for c in ("full", "noBPM", "BPM") if c not in by_cfg_subj]
        if missing_cfgs:
            raise ValueError(f"({cond}, {model}) missing CBAT configs: {missing_cfgs}")

        subjects = sorted(
            set(by_cfg_subj["full"].keys())
            & set(by_cfg_subj["noBPM"].keys())
            & set(by_cfg_subj["BPM"].keys())
        )
        assert len(subjects) >= 2, f"Need >=2 shared subjects for ({cond}, {model}); got {len(subjects)}."

        # Exact Zero-R baseline evaluated on primary_metric from config=='full' ground-truth labels
        full_labels = np.array([r["y_true"] for r in grp if r["config"] == "full"], dtype=np.int64)
        zeror_pm = _zeror_metric_value(full_labels, classes, primary_metric)

        # Per-config pooled + multi-seed summary
        cfg_summary: Dict[str, Dict[str, object]] = {}
        seeds = sorted({r["seed"] for r in grp})
        for cfg in ("full", "noBPM", "BPM"):
            seed_metrics = []
            for sd in seeds:
                sub_rows = by_cfg_seed[(cfg, sd)]
                if not sub_rows:
                    continue
                yt = np.array([r["y_true"] for r in sub_rows], dtype=np.int64)
                yp = np.array([r["y_pred"] for r in sub_rows], dtype=np.int64)
                pr = np.array([r["probs"] for r in sub_rows], dtype=np.float64) if sub_rows[0]["probs"] is not None else None
                seed_metrics.append(evaluate_predictions(yt, yp, classes, pr))

            agg: Dict[str, object] = {"n_seeds": len(seed_metrics)}
            metric_keys = [
                "accuracy", "balanced_accuracy", "macro_f1", "qwk",
                "ordinal_mae", "spearman_rho", "majority_class_acc", "brier_score", "ece",
            ]
            for mk in metric_keys:
                vals = [m[mk] for m in seed_metrics if m[mk] is not None]
                if vals:
                    agg[mk] = float(np.mean(vals))
                    agg[f"{mk}_seed_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                else:
                    agg[mk] = None
                    agg[f"{mk}_seed_sd"] = None
            if cfg == "full":
                agg["zeror_primary_metric"] = zeror_pm
            cfg_summary[cfg] = agg

        # Subject-level stacks across shared subjects
        yt_by_s = {}
        yp_by_s: Dict[str, Dict[str, np.ndarray]] = defaultdict(dict)
        subj_metric_by_cfg: Dict[str, Dict[str, np.ndarray]] = {
            cfg: {primary_metric: np.zeros(len(subjects), dtype=np.float64)}
            for cfg in ("full", "noBPM", "BPM")
        }
        for i_s, sid in enumerate(subjects):
            rows_f = sorted(by_cfg_subj["full"][sid], key=lambda x: (x["seed"], x["fold"]))
            rows_n = sorted(by_cfg_subj["noBPM"][sid], key=lambda x: (x["seed"], x["fold"]))
            rows_b = sorted(by_cfg_subj["BPM"][sid], key=lambda x: (x["seed"], x["fold"]))
            yt_f = np.array([class_to_idx[r["y_true"]] for r in rows_f], dtype=np.int64)
            yt_n = np.array([class_to_idx[r["y_true"]] for r in rows_n], dtype=np.int64)
            yt_b = np.array([class_to_idx[r["y_true"]] for r in rows_b], dtype=np.int64)
            assert np.array_equal(yt_f, yt_n) and np.array_equal(yt_f, yt_b), (
                f"Label mismatch across CBAT configs for ({cond}, {model}, subject={sid})."
            )
            yt_by_s[sid] = yt_f
            yp_by_s["full"][sid] = np.array([class_to_idx[r["y_pred"]] for r in rows_f], dtype=np.int64)
            yp_by_s["noBPM"][sid] = np.array([class_to_idx[r["y_pred"]] for r in rows_n], dtype=np.int64)
            yp_by_s["BPM"][sid] = np.array([class_to_idx[r["y_pred"]] for r in rows_b], dtype=np.int64)

            for cfg in ("full", "noBPM", "BPM"):
                cm_s = confusion_matrix_from_indices(yt_f, yp_by_s[cfg][sid], len(classes))
                subj_metric_by_cfg[cfg][primary_metric][i_s] = metrics_from_confusion_matrix(cm_s, class_vals)[primary_metric]

        cm_full = _subject_confusion_stack(subjects, yt_by_s, yp_by_s["full"], len(classes))
        cm_nobpm = _subject_confusion_stack(subjects, yt_by_s, yp_by_s["noBPM"], len(classes))
        cm_bpm = _subject_confusion_stack(subjects, yt_by_s, yp_by_s["BPM"], len(classes))

        # Contrasts: delta_del = full - noBPM; delta_add = full - BPM
        boot_del = subject_clustered_bootstrap_contrast(
            cm_full, cm_nobpm, class_vals, primary_metric, n_bootstrap=n_bootstrap, seed=seed
        )
        boot_add = subject_clustered_bootstrap_contrast(
            cm_full, cm_bpm, class_vals, primary_metric, n_bootstrap=n_bootstrap, seed=seed + 1
        )
        perm_del = paired_subject_permutation_test(
            cm_full, cm_nobpm, class_vals, primary_metric, seed=seed
        )
        perm_add = paired_subject_permutation_test(
            cm_full, cm_bpm, class_vals, primary_metric, seed=seed + 1
        )

        # Subject-level diffs for parametric TOST + bootstrap TOST
        diffs_del_subj = subj_metric_by_cfg["full"][primary_metric] - subj_metric_by_cfg["noBPM"][primary_metric]
        tost_del = tost_equivalence_test(
            diffs_del_subj, margin_delta=equiv_margin, boot_deltas=boot_del["boot_deltas"]
        )
        boot_del.pop("boot_deltas", None)
        boot_add.pop("boot_deltas", None)

        # Prediction agreement & input ablation integrity
        all_yp_full = np.concatenate([yp_by_s["full"][s] for s in subjects])
        all_yp_nobpm = np.concatenate([yp_by_s["noBPM"][s] for s in subjects])
        if ablation_inputs and (cond, model) in ablation_inputs:
            xf, xn = ablation_inputs[(cond, model)]
            integ = ablation_integrity_check(xf, xn, all_yp_full, all_yp_nobpm, classes=np.arange(len(classes)))
        else:
            n_win = len(all_yp_full)
            n_agree = int(np.sum(all_yp_full == all_yp_nobpm))
            integ = {
                "l2_diff": None,
                "mean_abs_diff": None,
                "n_windows": n_win,
                "n_flipped": n_win - n_agree,
                "prediction_agreement_pct": 100.0 * n_agree / float(n_win),
                "prediction_cohen_kappa": _cohen_kappa_unweighted(all_yp_full, all_yp_nobpm, np.arange(len(classes))),
                "integrity_ok": True,
                "flags": ["INFO: Raw X_full/X_noBPM matrices not supplied; L2 input check skipped."],
            }

        results.append({
            "condition": cond,
            "model": model,
            "n_subjects": len(subjects),
            "n_windows_per_seed": int(len(grp) / (3 * max(1, len(seeds)))),
            "n_seeds": len(seeds),
            "primary_metric": primary_metric,
            "configs": cfg_summary,
            "contrast_del": {"bootstrap": boot_del, "permutation": perm_del, "tost": tost_del},
            "contrast_add": {"bootstrap": boot_add, "permutation": perm_add},
            "ablation_integrity": integ,
        })

    # Apply Holm-Bonferroni & Benjamini-Hochberg across all condition-model rows
    p_del_raw = [r["contrast_del"]["permutation"]["p_two_sided"] for r in results]
    p_add_raw = [r["contrast_add"]["permutation"]["p_one_sided_greater"] for r in results]
    p_del_holm = holm_bonferroni(p_del_raw)
    p_del_bh = benjamini_hochberg(p_del_raw)
    p_add_holm = holm_bonferroni(p_add_raw)
    p_add_bh = benjamini_hochberg(p_add_raw)

    for idx, r in enumerate(results):
        r["contrast_del"]["permutation"]["p_holm"] = p_del_holm[idx]
        r["contrast_del"]["permutation"]["q_bh_fdr"] = p_del_bh[idx]
        r["contrast_add"]["permutation"]["p_holm"] = p_add_holm[idx]
        r["contrast_add"]["permutation"]["q_bh_fdr"] = p_add_bh[idx]

        pm = r["primary_metric"]
        m_full = float(r["configs"]["full"][pm])
        m_bpm = float(r["configs"]["BPM"][pm])
        m_nobpm = float(r["configs"]["noBPM"][pm])
        m_zeror_pm = float(r["configs"]["full"]["zeror_primary_metric"])
        tost_eq = bool(r["contrast_del"]["tost"].get("boot_equivalent", r["contrast_del"]["tost"]["param_equivalent"]))
        integ_ok = bool(r["ablation_integrity"]["integrity_ok"]) and not bool(r["contrast_del"]["tost"]["zero_variance_flag"])

        r["regime_classification"] = compute_gated_bcri_and_regime(
            m_full=m_full,
            m_bpm=m_bpm,
            m_nobpm=m_nobpm,
            m_zeror=m_zeror_pm,
            p_add_adj=p_add_bh[idx],
            tost_equivalent=tost_eq,
            integrity_ok=integ_ok,
            lift_margin=lift_margin,
            denom_margin=denom_margin,
        )

    return {
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "n_bootstrap": n_bootstrap,
            "equiv_margin_delta": equiv_margin,
            "lift_margin": lift_margin,
            "denom_margin": denom_margin,
            "folds_disjointness_checked": folds_checked,
            "notes": fold_notes,
        },
        "evaluations": results,
    }


# ==============================================================================
# 7. Synthetic Self-Test Suite (--selftest)
# ==============================================================================

def _make_synthetic_dataset(seed: int = 2026) -> Tuple[List[dict], Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]]]:
    """
    Generate synthetic multi-subject 5-class ordinal data covering all 3 regimes.
    STRICTLY FOR SOFTWARE VERIFICATION (--selftest); NOT REAL EXPERIMENTAL DATA.
    """
    rng = np.random.default_rng(seed)
    classes = np.array([1, 2, 3, 4, 5], dtype=np.int64)
    # Imbalanced 5-class prior (class 3 = 38%, matching realistic Likert workload skew)
    class_probs = np.array([0.08, 0.17, 0.38, 0.25, 0.12])
    n_subj = 12
    n_win_per_subj = 45
    seeds = ["0", "1", "2"]

    scenarios = [
        # (condition_name, model_name, p_correct_full, p_correct_nobpm, p_correct_bpm)
        ("SYN_RegimeIII_Workload", "ALON", 0.68, 0.67, 0.44),
        ("SYN_RegimeII_CardiacDom", "ALON", 0.72, 0.52, 0.69),
        ("SYN_RegimeI_Collapsed", "ALON", 0.39, 0.38, 0.40),
    ]

    rows: List[dict] = []
    ablation_inputs: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {}
    all_subjs = [f"SUBJ_{i:02d}" for i in range(n_subj)]

    for cond, model, p_f, p_n, p_b in scenarios:
        # Create synthetic feature arrays verifying L2(X_full - X_noBPM) > 0
        total_w = n_subj * n_win_per_subj * len(seeds)
        x_full = rng.normal(0.0, 1.0, size=(total_w, 3))
        x_nobpm = x_full.copy()
        x_nobpm[:, 0] = 0.0  # mask BPM column 0
        ablation_inputs[(cond, model)] = (x_full, x_nobpm)

        for sd in seeds:
            for s_idx, sid in enumerate(all_subjs):
                fold = f"LOSO_{s_idx:02d}"
                train_str = ";".join(s for s in all_subjs if s != sid)
                y_true = rng.choice(classes, size=n_win_per_subj, p=class_probs)

                # Slight subject-specific difficulty offset
                subj_shift = rng.normal(0.0, 0.03)

                def _sim_preds(p_acc: float, collapsed: bool = False) -> Tuple[np.ndarray, np.ndarray]:
                    if collapsed:
                        # Uninformative predictions: noisy majority-class / prior baseline
                        preds = np.full_like(y_true, 3)
                        noise_mask = rng.random(n_win_per_subj) < 0.18
                        preds[noise_mask] = rng.choice(classes, size=int(noise_mask.sum()), p=class_probs)
                        probs = np.tile(class_probs, (n_win_per_subj, 1))
                        return preds, probs

                    p_eff = float(np.clip(p_acc + subj_shift, 0.1, 0.95))
                    preds = np.empty_like(y_true)
                    probs = np.zeros((n_win_per_subj, len(classes)), dtype=np.float64)
                    for i, yt in enumerate(y_true):
                        idx_t = int(yt - 1)
                        if rng.random() < p_eff:
                            preds[i] = yt
                            probs[i] = 0.06
                            probs[i, idx_t] = 0.76
                        else:
                            # Adjacent ordinal mistake more likely than distant mistake
                            step = rng.choice([-1, 1])
                            yp = int(np.clip(yt + step, 1, 5))
                            if yp == yt:
                                yp = 2 if yt == 1 else 4
                            preds[i] = yp
                            probs[i] = 0.10
                            probs[i, int(yp - 1)] = 0.50
                            probs[i, idx_t] = 0.20
                        probs[i] /= probs[i].sum()
                    return preds, probs

                is_collapsed = cond == "SYN_RegimeI_Collapsed"
                yp_f, pr_f = _sim_preds(p_f, collapsed=is_collapsed)
                # For Regime III, correlate full & noBPM errors realistically (~90%+ agreement)
                if cond == "SYN_RegimeIII_Workload":
                    yp_n = yp_f.copy()
                    pr_n = pr_f.copy()
                    flip_mask = rng.random(n_win_per_subj) < 0.12
                    for i in np.where(flip_mask)[0]:
                        yp_n[i] = int(np.clip(y_true[i] + rng.choice([-1, 0, 1]), 1, 5))
                        pr_n[i] = np.roll(pr_f[i], 1)
                        pr_n[i] /= pr_n[i].sum()
                else:
                    yp_n, pr_n = _sim_preds(p_n, collapsed=is_collapsed)

                yp_b, pr_b = _sim_preds(p_b, collapsed=is_collapsed)

                for cfg, yp, pr in (("full", yp_f, pr_f), ("noBPM", yp_n, pr_n), ("BPM", yp_b, pr_b)):
                    for i in range(n_win_per_subj):
                        rows.append({
                            "condition": cond,
                            "model": model,
                            "fold": fold,
                            "subject_id": sid,
                            "seed": sd,
                            "config": cfg,
                            "y_true": int(y_true[i]),
                            "y_pred": int(yp[i]),
                            "train_subjects": train_str,
                            "probs": pr[i].tolist(),
                        })
    return rows, ablation_inputs


def run_selftest(n_bootstrap: int = 2000) -> Tuple[int, str]:
    """Execute self-verification checks and return (exit_code, formatted_report)."""
    lines: List[str] = []
    lines.append("=" * 84)
    lines.append("SYNTHETIC SELF-TEST ONLY (DO NOT CITE SYNTHETIC NUMBERS IN PAPER OR paper/facts.md)")
    lines.append("=" * 84)

    # 1. Verify subject-disjointness assertion catches leakage
    assert_subject_disjoint(["S01", "S02"], ["S03"], context="disjoint_ok")
    leak_caught = False
    try:
        assert_subject_disjoint(["S01", "S02"], ["S02", "S03"], context="intentional_leak_test")
    except AssertionError as exc:
        leak_caught = True
        lines.append(f"[PASS] Subject-disjointness guard caught leakage: {exc}")
    assert leak_caught, "Subject-disjointness guard failed to raise on overlapping subject!"

    # 2. Verify ablation integrity bug detection (identical X_full and X_noBPM)
    dummy_x = np.ones((20, 3))
    dummy_y = np.array([1, 2, 3, 4, 5] * 4)
    bug_check = ablation_integrity_check(dummy_x, dummy_x.copy(), dummy_y, dummy_y)
    assert not bug_check["integrity_ok"] and len(bug_check["flags"]) >= 1
    lines.append(f"[PASS] Ablation integrity guard flagged zero-diff inputs: {bug_check['flags'][0]}")

    # 3. Verify HR-corrected HRV (cvRMSSD = rMSSD / mean_RR**2) & R^2 coupling helper
    rng = np.random.default_rng(7)
    bpm_syn = np.linspace(65.0, 120.0, 100) + rng.normal(0.0, 2.0, 100)
    rr_s_syn = 60.0 / bpm_syn
    # Simulate physiological cycle-length compression of rMSSD with rising HR
    rmssd_syn = 45.0 * (rr_s_syn ** 2) * np.exp(rng.normal(0.0, 0.15, 100))
    eda_syn = rng.normal(0.5, 0.2, 100)
    hr_corr = compute_hr_corrected_rmssd(rmssd_ms=rmssd_syn, mean_bpm=bpm_syn)
    r2_coupling = compute_bpm_coupling_r2(bpm_syn, hr_corr["ln_rmssd"], eda_syn)
    r2_corrected = compute_bpm_coupling_r2(bpm_syn, hr_corr["ln_cv_rmssd"], eda_syn)
    assert r2_coupling > 0.5 and r2_corrected < r2_coupling
    lines.append(
        f"[PASS] HR-corrected HRV helper: R^2(BPM | Ln_rMSSD, EDA)={r2_coupling:.3f} -> "
        f"after cvRMSSD=rMSSD/mean_RR^2: R^2={r2_corrected:.3f}"
    )

    # 4. Run full pipeline on 3 synthetic regimes (accuracy + macro_f1 checks) & CSV round-trip
    rows, ab_inputs = _make_synthetic_dataset(seed=2026)

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = Path(tmpdir) / "syn_test.csv"
        fieldnames = [
            "condition", "model", "fold", "subject_id", "seed",
            "config", "y_true", "y_pred", "train_subjects",
            "prob_0", "prob_1", "prob_2", "prob_3", "prob_4",
        ]
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                row_out = {k: r[k] for k in fieldnames[:9]}
                for idx_p, pv in enumerate(r["probs"]):
                    row_out[f"prob_{idx_p}"] = f"{pv:.6f}"
                writer.writerow(row_out)
        loaded_rows = load_predictions_csv(csv_path)
    assert len(loaded_rows) == len(rows)
    lines.append(f"[PASS] CSV loader round-trip verified ({len(loaded_rows)} synthetic rows).")

    report_acc = evaluate_grouped_records(
        loaded_rows,
        primary_metric="accuracy",
        equiv_margin=0.05,
        lift_margin=0.05,
        denom_margin=0.03,
        n_bootstrap=n_bootstrap,
        seed=42,
        ablation_inputs=ab_inputs,
    )
    report_f1 = evaluate_grouped_records(
        loaded_rows,
        primary_metric="macro_f1",
        equiv_margin=0.05,
        lift_margin=0.05,
        denom_margin=0.03,
        n_bootstrap=n_bootstrap,
        seed=42,
        ablation_inputs=ab_inputs,
    )

    env = report_acc["environment"]
    lines.append(
        f"[INFO] Environment: Python {env['python']}, NumPy {env['numpy']}, SciPy {env['scipy']}, "
        f"B={env['n_bootstrap']}, folds_verified={env['folds_disjointness_checked']}"
    )
    lines.append("-" * 84)
    lines.append("Synthetic 3-Regime Pipeline Check (Primary Metric = Accuracy, +/-delta = 0.05):")
    regimes_acc = {}
    for item in report_acc["evaluations"]:
        cond = item["condition"]
        reg = item["regime_classification"]["regime"]
        regimes_acc[cond] = reg
        cf = item["configs"]["full"]
        cn = item["configs"]["noBPM"]
        cb = item["configs"]["BPM"]
        cd = item["contrast_del"]
        ca = item["contrast_add"]
        bcri_val = item["regime_classification"]["bcri_gated"]
        bcri_str = f"{bcri_val:.4f}" if bcri_val is not None else "None"
        lines.append(
            f"  {cond}: Acc(full={cf['accuracy']:.4f}, noBPM={cn['accuracy']:.4f}, "
            f"BPM={cb['accuracy']:.4f}, ZeroR={cf['majority_class_acc']:.4f}) | "
            f"MacroF1={cf['macro_f1']:.4f}, QWK={cf['qwk']:.4f}, MAE={cf['ordinal_mae']:.4f}, "
            f"rho={cf['spearman_rho']:.4f}, Brier={cf['brier_score']:.4f}, ECE={cf['ece']:.4f}"
        )
        lines.append(
            f"    delta_del={cd['bootstrap']['obs_delta']:+.4f} "
            f"(95% CI [{cd['bootstrap']['ci95_lo']:+.4f}, {cd['bootstrap']['ci95_hi']:+.4f}], "
            f"90% CI [{cd['tost']['boot_ci90_lo']:+.4f}, {cd['tost']['boot_ci90_hi']:+.4f}], "
            f"p_perm_BH={cd['permutation']['q_bh_fdr']:.4f}, p_TOST_boot={cd['tost']['boot_p_tost']:.4f}, "
            f"p_TOST_param={cd['tost']['param_p_tost']:.4f})"
        )
        lines.append(
            f"    delta_add={ca['bootstrap']['obs_delta']:+.4f} "
            f"(p_add_BH={ca['permutation']['q_bh_fdr']:.4f}) | "
            f"BCRI_gated={bcri_str} ({item['regime_classification']['bcri_gate_status']}) -> {reg}"
        )
        lines.append(
            f"    Integrity: L2={item['ablation_integrity']['l2_diff']:.2f}, "
            f"agree={item['ablation_integrity']['prediction_agreement_pct']:.2f}%, "
            f"kappa={item['ablation_integrity']['prediction_cohen_kappa']:.3f}"
        )

    assert "Regime III" in regimes_acc["SYN_RegimeIII_Workload"]
    assert "Regime II" in regimes_acc["SYN_RegimeII_CardiacDom"]
    assert "Regime I" in regimes_acc["SYN_RegimeI_Collapsed"]
    lines.append("[PASS] All 3 synthetic regimes (Regime I / II / III) classified cleanly under Accuracy.")

    lines.append("-" * 84)
    lines.append("Synthetic Macro-F1 Summary (Verify Multiplicity & Ordinal Sensitivity):")
    regimes_f1 = {}
    for item in report_f1["evaluations"]:
        cond = item["condition"]
        reg = item["regime_classification"]["regime"]
        regimes_f1[cond] = reg
        cf = item["configs"]["full"]
        cd = item["contrast_del"]
        lines.append(
            f"  {cond}: MacroF1_full={cf['macro_f1']:.4f} vs ZeroR_MacroF1={cf['zeror_primary_metric']:.4f} | "
            f"delta_del_F1={cd['bootstrap']['obs_delta']:+.4f}, p_Holm={cd['permutation']['p_holm']:.4f}, "
            f"q_BH={cd['permutation']['q_bh_fdr']:.4f} -> {reg}"
        )

    assert "Regime III" in regimes_f1["SYN_RegimeIII_Workload"]
    assert "Regime II" in regimes_f1["SYN_RegimeII_CardiacDom"]
    assert "Regime I" in regimes_f1["SYN_RegimeI_Collapsed"]
    lines.append("[PASS] All 3 synthetic regimes (Regime I / II / III) classified cleanly under Macro-F1.")

    lines.append("=" * 84)
    lines.append("SELFTEST STATUS: ALL CHECKS PASSED (EXIT CODE 0)")
    lines.append("=" * 84)
    return 0, "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="IEEE TAFFC Statistical Evaluation & CBAT Diagnostic Harness"
    )
    parser.add_argument("--input", type=Path, help="Path to predictions CSV file")
    parser.add_argument("--output-json", type=Path, help="Optional path to save JSON report")
    parser.add_argument(
        "--primary-metric",
        type=str,
        default="macro_f1",
        choices=["accuracy", "balanced_accuracy", "macro_f1", "qwk"],
        help="Primary metric for contrasts, TOST, and Regime classification (default: macro_f1)",
    )
    parser.add_argument("--equiv-margin", type=float, default=0.03, help="TOST margin delta (default: 0.03)")
    parser.add_argument("--lift-margin", type=float, default=0.03, help="Minimum lift over Zero-R (default: 0.03)")
    parser.add_argument("--denom-margin", type=float, default=0.03, help="Minimum delta_add to gate BCRI (default: 0.03)")
    parser.add_argument("--n-bootstrap", type=int, default=10000, help="Bootstrap replicates (default: 10000)")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42)")
    parser.add_argument("--selftest", action="store_true", help="Run synthetic sanity test suite")
    args = parser.parse_args()

    if args.selftest:
        code, text = run_selftest(n_bootstrap=args.n_bootstrap)
        print(text)
        return code

    if not args.input:
        parser.error("Must specify either --input <csv> or --selftest.")

    rows = load_predictions_csv(args.input)
    report = evaluate_grouped_records(
        rows=rows,
        primary_metric=args.primary_metric,
        equiv_margin=args.equiv_margin,
        lift_margin=args.lift_margin,
        denom_margin=args.denom_margin,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    payload = json.dumps(report, indent=2)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(payload, encoding="utf-8")
        print(f"Wrote evaluation JSON to {args.output_json}")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

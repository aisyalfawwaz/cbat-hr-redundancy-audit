"""End-to-end leak-free CBAT training, multi-seed benchmarking, controls, and statistical engine.

Imports verification, ordinal/imbalanced metrics, TOST equivalence, and FDR helpers
directly from analysis/ieee_taffc_eval.py.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

import ieee_taffc_eval as ev

ROOT = Path(__file__).resolve().parent.parent
FEAT_DIR = ROOT / "analysis" / "out" / "features"
OUT_DIR = ROOT / "analysis" / "out"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [42, 43, 44, 45, 46]


# ---------------------------------------------------------------------------
# Feature masking helpers (identical architecture, verified L2 difference)
# ---------------------------------------------------------------------------

def apply_cbat_mask_seq(X: np.ndarray, mode: str) -> np.ndarray:
    """X shape [N, 6, 4]: channels [0=bpm, 1=ln_rmssd, 2=phasic, 3=tonic]."""
    out = X.copy()
    if mode == "full":
        return out
    if mode == "BPM":
        out[:, :, 1:] = 0.0
        return out
    if mode == "noBPM":
        out[:, :, 0] = 0.0
        return out
    raise ValueError(f"Unknown CBAT mode: {mode}")


def apply_cbat_mask_tab(X: np.ndarray, mode: str) -> np.ndarray:
    """Mask 12-feat leak-free [0..4=BPM, 5..6=HRV, 7..11=EDA] or legacy 13-feat [0..4=BPM, 5..7=HRV, 8..12=EDA] tabular vectors."""
    out = X.copy()
    if mode == "full":
        return out
    if mode == "BPM":
        out[:, 5:] = 0.0
        return out
    if mode == "noBPM":
        out[:, :5] = 0.0
        return out
    raise ValueError(f"Unknown CBAT mode: {mode}")


def apply_hrv_only_mask_tab(X: np.ndarray, use_cv_rmssd: bool) -> np.ndarray:
    """Select either standard Ln rMSSD (col 5) or HR-corrected Ln cvRMSSD (col 6) + EDA, BPM zeroed."""
    out = X.copy()
    out[:, :5] = 0.0
    if use_cv_rmssd:
        out[:, 5] = out[:, 6]
    out[:, 6] = 0.0
    return out


# ---------------------------------------------------------------------------
# PyTorch Models: ALON, GMU, 1D-CNN+BiLSTM, Multimodal Transformer
# ---------------------------------------------------------------------------

class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return GradReverse.apply(x, lambd)


def rbf_hsic(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Biased empirical HSIC with median-heuristic RBF kernels (Gretton et al. 2005)."""
    n = x.size(0)
    if n < 4:
        return torch.tensor(0.0, device=x.device)
    if n > 64:
        idx = torch.randperm(n, device=x.device)[:64]
        x = x[idx]
        y = y[idx]
        n = 64
    dx2 = torch.cdist(x, x, p=2) ** 2
    dy2 = torch.cdist(y, y, p=2) ** 2
    sig_x = torch.clamp(torch.median(dx2.detach()), min=1e-4)
    sig_y = torch.clamp(torch.median(dy2.detach()), min=1e-4)
    K = torch.exp(-dx2 / (2.0 * sig_x))
    L = torch.exp(-dy2 / (2.0 * sig_y))
    Kc = K - K.mean(dim=1, keepdim=True) - K.mean(dim=0, keepdim=True) + K.mean()
    Lc = L - L.mean(dim=1, keepdim=True) - L.mean(dim=0, keepdim=True) + L.mean()
    return torch.sum(Kc * Lc) / float((n - 1) ** 2)


def _gpu_macro_f1(y_true: torch.Tensor, y_pred: torch.Tensor, n_classes: int) -> float:
    f1s = []
    for c in range(n_classes):
        tp = ((y_true == c) & (y_pred == c)).sum().item()
        fp = ((y_true != c) & (y_pred == c)).sum().item()
        fn = ((y_true == c) & (y_pred != c)).sum().item()
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1s.append(2.0 * tp / denom)
        elif ((y_true == c).sum().item() > 0) or ((y_pred == c).sum().item() > 0):
            f1s.append(0.0)
    return float(sum(f1s) / max(len(f1s), 1))


class TwoNodeGATv2(nn.Module):
    """Exact GATv2 layer (Brody et al., ICLR 2022) over V=2 modality nodes with self-loops."""

    def __init__(self, in_dim: int, out_dim: int, heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = out_dim // heads
        self.W_l = nn.Linear(in_dim, out_dim, bias=False)
        self.W_r = nn.Linear(in_dim, out_dim, bias=False)
        self.a = nn.Parameter(torch.randn(heads, self.head_dim) * 0.05)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: [B, 2, in_dim]
        B, V, _ = h.shape
        hl = self.W_l(h).view(B, V, self.heads, self.head_dim)  # [B, V, H, D]
        hr = self.W_r(h).view(B, V, self.heads, self.head_dim)
        # Pairwise scores e_ij for i,j in {0,1}
        e_in = F.leaky_relu(hl.unsqueeze(2) + hr.unsqueeze(1), negative_slope=0.2)  # [B, V, V, H, D]
        e = torch.einsum("bijhd,hd->bijh", e_in, self.a)  # [B, V, V, H]
        alpha = self.drop(torch.softmax(e, dim=2))
        out = torch.einsum("bijh,bjhd->bihd", alpha, hr).reshape(B, V, -1)
        return self.norm(h + out)


class ALONNet(nn.Module):
    """Autonomic Latent Orthogonalization Network (ALON)."""

    def __init__(
        self,
        n_classes: int,
        n_train_subj: int,
        d_model: int = 32,
        use_gat: bool = True,
        use_hsic: bool = True,
        use_adv: bool = True,
    ) -> None:
        super().__init__()
        self.use_gat = use_gat
        self.use_hsic = use_hsic
        self.use_adv = use_adv

        self.cardiac_proj = nn.Linear(2, d_model)
        self.eda_proj = nn.Linear(2, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 6, d_model) * 0.02)

        enc_layer_c = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.15, batch_first=True, activation="gelu",
        )
        enc_layer_e = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.15, batch_first=True, activation="gelu",
        )
        self.cardiac_enc = nn.TransformerEncoder(enc_layer_c, num_layers=1)
        self.eda_enc = nn.TransformerEncoder(enc_layer_e, num_layers=1)

        if use_gat:
            self.gat = TwoNodeGATv2(d_model, d_model, heads=4, dropout=0.1)
        else:
            self.mlp_fuse = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.LayerNorm(d_model))

        self.task_proj = nn.Sequential(
            nn.Linear(d_model * 2 if use_gat else d_model, 32),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.classifier = nn.Linear(32, n_classes)
        self.subj_disc = nn.Sequential(
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, max(n_train_subj, 2)),
        )

    def forward(self, x_seq: torch.Tensor, grl_lambda: float = 0.3) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # x_seq: [B, 6, 4] -> cardiac=[0,1], eda=[2,3]
        hc = self.cardiac_enc(self.cardiac_proj(x_seq[:, :, :2]) + self.pos_emb).mean(dim=1)
        he = self.eda_enc(self.eda_proj(x_seq[:, :, 2:]) + self.pos_emb).mean(dim=1)
        if self.use_gat:
            nodes = torch.stack([hc, he], dim=1)  # [B, 2, d_model]
            g_out = self.gat(nodes).reshape(x_seq.size(0), -1)
            z = self.task_proj(g_out)
        else:
            fused = self.mlp_fuse(torch.cat([hc, he], dim=-1))
            z = self.task_proj(fused)

        logits = self.classifier(z)
        subj_logits = self.subj_disc(grad_reverse(z, grl_lambda)) if self.use_adv else torch.zeros(x_seq.size(0), 2, device=x_seq.device)
        # HSIC penalizes statistical dependence between task latent z and cross-modal cardiac-rate mean summary
        bpm_proxy = x_seq[:, :, 0:1].mean(dim=1)
        return logits, z, subj_logits, bpm_proxy


class GMUNet(nn.Module):
    """Parsimonious Gated Multimodal Unit (Arevalo et al., 2017) matched-capacity control."""

    def __init__(self, n_classes: int, d_hid: int = 32) -> None:
        super().__init__()
        self.enc_c = nn.Sequential(nn.Linear(12, d_hid), nn.Tanh())
        self.enc_e = nn.Sequential(nn.Linear(12, d_hid), nn.Tanh())
        self.gate = nn.Sequential(nn.Linear(24, d_hid), nn.Sigmoid())
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(d_hid, 32), nn.ReLU(), nn.Linear(32, n_classes))

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        xc = x_seq[:, :, :2].reshape(x_seq.size(0), -1)
        xe = x_seq[:, :, 2:].reshape(x_seq.size(0), -1)
        hc = self.enc_c(xc)
        he = self.enc_e(xe)
        z_g = self.gate(torch.cat([xc, xe], dim=-1))
        h = z_g * hc + (1.0 - z_g) * he
        return self.head(h)


class CNNBiLSTMNet(nn.Module):
    def __init__(self, n_classes: int, d_hid: int = 32) -> None:
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(4, d_hid, kernel_size=3, padding=1), nn.GELU())
        self.lstm = nn.LSTM(d_hid, d_hid // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(d_hid, 32), nn.ReLU(), nn.Linear(32, n_classes))

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        h = self.conv(x_seq.transpose(1, 2)).transpose(1, 2)
        h, _ = self.lstm(h)
        return self.head(h.mean(dim=1))


class MultimodalTransformerNet(nn.Module):
    def __init__(self, n_classes: int, d_model: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(4, d_model)
        self.pos = nn.Parameter(torch.randn(1, 6, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=d_model * 2, dropout=0.15, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(d_model, 32), nn.GELU(), nn.Linear(32, n_classes))

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        h = self.enc(self.proj(x_seq) + self.pos).mean(dim=1)
        return self.head(h)


# ---------------------------------------------------------------------------
# Training & Inner-CV Helpers
# ---------------------------------------------------------------------------

def get_splits(X: np.ndarray, y: np.ndarray, subjects: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    uniq_subj = np.unique(subjects)
    if len(uniq_subj) <= 18:
        logo = LeaveOneGroupOut()
        return list(logo.split(X, y, groups=subjects))
    n_splits = min(5, len(uniq_subj))
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    return list(sgkf.split(X, y, groups=subjects))


def get_inner_val_split(y_tr: np.ndarray, subj_tr: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    uniq = np.unique(subj_tr)
    if len(uniq) < 3:
        idx = np.arange(len(y_tr))
        return idx, idx
    rng = np.random.default_rng(seed)
    n_val = max(1, int(round(0.2 * len(uniq))))
    val_subjs = set(rng.choice(uniq, size=n_val, replace=False).tolist())
    val_mask = np.array([s in val_subjs for s in subj_tr])
    tr_idx = np.where(~val_mask)[0]
    va_idx = np.where(val_mask)[0]
    if len(tr_idx) < 5 or len(va_idx) < 2 or len(np.unique(y_tr[tr_idx])) < 2:
        idx = np.arange(len(y_tr))
        return idx, idx
    return tr_idx, va_idx


def _compute_class_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    cnts = np.bincount(y, minlength=n_classes).astype(np.float64)
    cnts = np.maximum(cnts, 1.0)
    w = len(y) / (n_classes * cnts)
    return np.clip(w, 0.25, 4.0)


def train_torch_fold(
    model_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    subj_tr: np.ndarray,
    X_te: np.ndarray,
    n_classes: int,
    seed: int,
    is_ordinal: bool,
    cbat_mode: str,
    alon_flags: dict[str, bool] | None = None,
    max_epochs: int = 20,
    measure_bpm_grad: bool = False,
) -> tuple[np.ndarray, int, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Fit scaler strictly on training data (channel-wise over [N*6, 4])
    N_tr, T, C = X_tr.shape
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr.reshape(-1, C)).reshape(N_tr, T, C)
    X_te_sc = scaler.transform(X_te.reshape(-1, C)).reshape(X_te.shape[0], T, C)

    X_tr_m = apply_cbat_mask_seq(X_tr_sc, cbat_mode)
    X_te_m = apply_cbat_mask_seq(X_te_sc, cbat_mode)

    tr_idx, va_idx = get_inner_val_split(y_tr, subj_tr, seed)
    uniq_tr_s = sorted(np.unique(subj_tr[tr_idx]).tolist())
    s_map = {s: i for i, s in enumerate(uniq_tr_s)}
    s_tr_ids = np.array([s_map.get(s, 0) for s in subj_tr[tr_idx]], dtype=np.int64)

    flags = alon_flags or {"use_gat": True, "use_hsic": True, "use_adv": True}
    if model_name == "ALON":
        model = ALONNet(n_classes=n_classes, n_train_subj=len(uniq_tr_s), **flags).to(DEVICE)
    elif model_name == "GMU":
        model = GMUNet(n_classes=n_classes).to(DEVICE)
    elif model_name == "CNN-BiLSTM":
        model = CNNBiLSTMNet(n_classes=n_classes).to(DEVICE)
    elif model_name == "MM-Transformer":
        model = MultimodalTransformerNet(n_classes=n_classes).to(DEVICE)
    else:
        raise ValueError(model_name)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    cw = torch.tensor(_compute_class_weights(y_tr[tr_idx], n_classes), dtype=torch.float32, device=DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-3)

    x_t = torch.tensor(X_tr_m[tr_idx], dtype=torch.float32, device=DEVICE)
    y_t = torch.tensor(y_tr[tr_idx], dtype=torch.long, device=DEVICE)
    s_t = torch.tensor(s_tr_ids, dtype=torch.long, device=DEVICE)
    x_v = torch.tensor(X_tr_m[va_idx], dtype=torch.float32, device=DEVICE)
    y_v_t = torch.tensor(y_tr[va_idx], dtype=torch.long, device=DEVICE)

    batch_size = min(4096, max(32, len(tr_idx)))
    best_score = -1e9
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    patience = 0
    bpm_grad_norm = 0.0
    grad_samples = 0

    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(len(tr_idx), device=DEVICE)
        for start in range(0, len(tr_idx), batch_size):
            b_idx = perm[start : start + batch_size]
            xb = x_t[b_idx]
            yb = y_t[b_idx]
            sb = s_t[b_idx]
            need_grad = measure_bpm_grad and cbat_mode == "full" and ep < 2
            if need_grad:
                xb = xb.clone().detach().requires_grad_(True)

            opt.zero_grad(set_to_none=True)
            if model_name == "ALON":
                logits, z, s_logits, bpm_p = model(xb, grl_lambda=0.25)
                loss = F.cross_entropy(logits, yb, weight=cw)
                if flags.get("use_hsic", True) and not (flags.get("disable_hsic_in_bpm", False) and cbat_mode == "BPM"):
                    loss = loss + 0.10 * rbf_hsic(z, bpm_p)
                if flags.get("use_adv", True) and len(uniq_tr_s) > 1:
                    loss = loss + 0.10 * F.cross_entropy(s_logits, sb)
            else:
                logits = model(xb)
                loss = F.cross_entropy(logits, yb, weight=cw)

            if is_ordinal and n_classes > 2:
                probs = torch.softmax(logits, dim=-1)
                ranks = torch.arange(n_classes, dtype=torch.float32, device=DEVICE)
                pred_ord = (probs * ranks).sum(dim=-1)
                loss = loss + 0.15 * F.smooth_l1_loss(pred_ord, yb.float())

            loss.backward()
            if need_grad and xb.grad is not None:
                bpm_grad_norm += float(xb.grad[:, :, 0].norm().item())
                grad_samples += 1
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        if (ep % 2 == 1) or (ep == max_epochs - 1):
            model.eval()
            with torch.no_grad():
                v_logits = model(x_v)[0] if model_name == "ALON" else model(x_v)
                val_f1 = _gpu_macro_f1(y_v_t, v_logits.argmax(dim=-1), n_classes)
            if val_f1 > best_score + 1e-4:
                best_score = val_f1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 2
                if patience >= 6:
                    break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        xt_te = torch.tensor(X_te_m, dtype=torch.float32, device=DEVICE)
        te_logits = model(xt_te)[0] if model_name == "ALON" else model(xt_te)
        probs_te = torch.softmax(te_logits, dim=-1).cpu().numpy()
    mean_grad = bpm_grad_norm / max(grad_samples, 1)
    return probs_te, n_params, mean_grad


def train_tabular_fold(
    model_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    subj_tr: np.ndarray,
    X_te: np.ndarray,
    n_classes: int,
    seed: int,
    cbat_mode: str,
    use_cv_rmssd_only: bool = False,
    tab_hrv_mode: str = "cvrmssd",
) -> np.ndarray:
    """Train a tabular classifier strictly on leak-free 12 features (never co-including Ln rMSSD and Ln cvRMSSD)."""
    if use_cv_rmssd_only:
        tab_hrv_mode = "cvrmssd"
    if X_tr.shape[1] == 13:
        if tab_hrv_mode == "cvrmssd":
            keep_cols = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12]
        elif tab_hrv_mode == "rmssd":
            keep_cols = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
        else:
            raise ValueError(f"Unsupported tab_hrv_mode={tab_hrv_mode!r}; must be 'cvrmssd' or 'rmssd'")
        X_tr_12 = X_tr[:, keep_cols]
        X_te_12 = X_te[:, keep_cols]
    elif X_tr.shape[1] == 12:
        X_tr_12 = X_tr
        X_te_12 = X_te
    else:
        raise ValueError(f"Expected 12 or 13 tabular features, got {X_tr.shape[1]}")
    assert X_tr_12.shape[1] == 12 and X_te_12.shape[1] == 12, "Must use exactly 12 leak-free tabular features"

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr_12)
    X_te_sc = scaler.transform(X_te_12)
    X_tr_m = apply_cbat_mask_tab(X_tr_sc, cbat_mode)
    X_te_m = apply_cbat_mask_tab(X_te_sc, cbat_mode)

    if model_name == "Zero-R":
        maj = int(np.bincount(y_tr, minlength=n_classes).argmax())
        probs = np.full((len(X_te), n_classes), 1e-6, dtype=np.float64)
        probs[:, maj] = 1.0 - (n_classes - 1) * 1e-6
        return probs

    tr_idx, va_idx = get_inner_val_split(y_tr, subj_tr, seed)
    best_model = None
    best_f1 = -1.0

    if model_name == "SVM-RBF":
        cands = [0.5, 2.0, 8.0] if len(tr_idx) != len(va_idx) else [1.0]
        best_c = 1.0
        for c_val in cands:
            clf = SVC(C=c_val, kernel="rbf", class_weight="balanced", probability=False, random_state=seed)
            clf.fit(X_tr_m[tr_idx], y_tr[tr_idx])
            if len(tr_idx) == len(va_idx):
                best_c = c_val
                break
            f1 = f1_score(y_tr[va_idx], clf.predict(X_tr_m[va_idx]), average="macro", zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_c = c_val
        best_model = SVC(C=best_c, kernel="rbf", class_weight="balanced", probability=True, random_state=seed).fit(X_tr_m, y_tr)
    elif model_name == "RandomForest":
        cands = [4, 8, None] if len(tr_idx) != len(va_idx) else [6]
        best_md = 6
        for md in cands:
            clf = RandomForestClassifier(n_estimators=100, max_depth=md, class_weight="balanced", random_state=seed, n_jobs=-1)
            clf.fit(X_tr_m[tr_idx], y_tr[tr_idx])
            if len(tr_idx) == len(va_idx):
                best_md = md
                break
            f1 = f1_score(y_tr[va_idx], clf.predict(X_tr_m[va_idx]), average="macro", zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_md = md
        best_model = RandomForestClassifier(n_estimators=100, max_depth=best_md, class_weight="balanced", random_state=seed, n_jobs=-1).fit(X_tr_m, y_tr)
    elif model_name == "XGBoost":
        cands = [(3, 0.06), (5, 0.1)] if len(tr_idx) != len(va_idx) else [(4, 0.08)]
        cw = _compute_class_weights(y_tr[tr_idx], n_classes)
        sw = cw[y_tr[tr_idx]]
        best_cfg = (4, 0.08)
        for md, lr in cands:
            if len(np.unique(y_tr[tr_idx])) < n_classes:
                continue
            clf = XGBClassifier(
                n_estimators=100, max_depth=md, learning_rate=lr, tree_method="hist",
                subsample=0.85, colsample_bytree=0.85, random_state=seed,
                eval_metric="mlogloss" if n_classes > 2 else "logloss", n_jobs=-1,
            )
            clf.fit(X_tr_m[tr_idx], y_tr[tr_idx], sample_weight=sw)
            if len(tr_idx) == len(va_idx):
                best_cfg = (md, lr)
                break
            f1 = f1_score(y_tr[va_idx], clf.predict(X_tr_m[va_idx]), average="macro", zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_cfg = (md, lr)
        cw_all = _compute_class_weights(y_tr, n_classes)
        best_model = XGBClassifier(
            n_estimators=100, max_depth=best_cfg[0], learning_rate=best_cfg[1], tree_method="hist",
            subsample=0.85, colsample_bytree=0.85, random_state=seed,
            eval_metric="mlogloss" if n_classes > 2 else "logloss", n_jobs=-1,
        ).fit(X_tr_m, y_tr, sample_weight=cw_all[y_tr])
    else:
        raise ValueError(model_name)

    probs = best_model.predict_proba(X_te_m)
    # Pad missing columns if any outer training fold missed a rare class
    if probs.shape[1] != n_classes:
        full_p = np.zeros((len(X_te), n_classes), dtype=np.float64)
        for ci, cls in enumerate(best_model.classes_):
            full_p[:, int(cls)] = probs[:, ci]
        probs = full_p
    return probs


# ---------------------------------------------------------------------------
# Full CBAT Evaluation Wrapper Using ieee_taffc_eval.py
# ---------------------------------------------------------------------------

def evaluate_cbat_condition(
    cond_name: str,
    model_name: str,
    seeds: list[int] = SEEDS,
    alon_flags: dict[str, bool] | None = None,
    max_epochs: int = 20,
) -> dict[str, Any]:
    data = np.load(FEAT_DIR / f"{cond_name}.npz", allow_pickle=False)
    X_seq = data["X_seq"]
    X_tab = data["X_tab"]
    y = data["y"]
    subjects = data["subjects"]
    n_classes = int(len(np.unique(y)))
    is_ordinal = n_classes > 2
    splits = get_splits(X_seq, y, subjects)

    is_torch = model_name in {"ALON", "GMU", "CNN-BiLSTM", "MM-Transformer"}
    seed_list = [seeds[0]] if model_name in {"Zero-R", "SVM-RBF"} else seeds

    all_preds: dict[str, list[dict]] = {"full": [], "BPM": [], "noBPM": []}
    seed_accs: dict[str, list[float]] = {"full": [], "BPM": [], "noBPM": []}
    seed_f1s: dict[str, list[float]] = {"full": [], "BPM": [], "noBPM": []}
    n_params = 0
    grad_norms = []
    l2_diffs = []
    subj_metrics_per_seed: dict[str, dict[str, list[dict]]] = {"full": {}, "BPM": {}, "noBPM": {}}

    for s in seed_list:
        fold_y_all, fold_p_full, fold_p_nobpm = [], [], []
        per_mode_y: dict[str, list] = {"full": [], "BPM": [], "noBPM": []}
        per_mode_pred: dict[str, list] = {"full": [], "BPM": [], "noBPM": []}
        for fold_id, (tr_i, te_i) in enumerate(splits):
            ev.assert_subject_disjoint(subjects[tr_i], subjects[te_i], context=f"{cond_name}/{model_name}/fold{fold_id}")
            y_tr, y_te = y[tr_i], y[te_i]
            s_tr, s_te = subjects[tr_i], subjects[te_i]

            for mode in ["full", "BPM", "noBPM"]:
                if is_torch:
                    probs, n_p, gn = train_torch_fold(
                        model_name, X_seq[tr_i], y_tr, s_tr, X_seq[te_i],
                        n_classes=n_classes, seed=s, is_ordinal=is_ordinal,
                        cbat_mode=mode, alon_flags=alon_flags, max_epochs=max_epochs,
                        measure_bpm_grad=(s == seed_list[0] and mode == "full"),
                    )
                    n_params = n_p
                    if mode == "full" and gn > 0:
                        grad_norms.append(gn)
                else:
                    probs = train_tabular_fold(
                        model_name, X_tab[tr_i], y_tr, s_tr, X_tab[te_i],
                        n_classes=n_classes, seed=s, cbat_mode=mode,
                    )
                y_hat = probs.argmax(axis=1)
                per_mode_y[mode].append(y_te)
                per_mode_pred[mode].append(y_hat)

                # Store subject-level fold metrics (averaged across seeds later per subject)
                for u_s in np.unique(s_te):
                    smask = s_te == u_s
                    all_preds[mode].append({
                        "seed": s,
                        "subject": str(u_s),
                        "y_true": y_te[smask],
                        "probs": probs[smask],
                        "y_pred": y_hat[smask],
                    })

            # L2 input diff check on first seed
            if s == seed_list[0]:
                xf = apply_cbat_mask_seq(X_seq[te_i], "full")
                xn = apply_cbat_mask_seq(X_seq[te_i], "noBPM")
                l2_diffs.append(float(np.linalg.norm(xf - xn)))
                fold_y_all.append(y_te)
                fold_p_full.append(per_mode_pred["full"][-1])
                fold_p_nobpm.append(per_mode_pred["noBPM"][-1])

        for mode in ["full", "BPM", "noBPM"]:
            yt_s = np.concatenate(per_mode_y[mode])
            yp_s = np.concatenate(per_mode_pred[mode])
            seed_accs[mode].append(float(accuracy_score(yt_s, yp_s)))
            seed_f1s[mode].append(float(f1_score(yt_s, yp_s, average="macro", zero_division=0)))

    # Aggregate per-subject confusion matrices across seeds (shape: [N_subj, K, K])
    classes = np.arange(n_classes, dtype=np.int64)
    class_values = classes.astype(np.float64)
    uniq_subjects = sorted(np.unique(subjects).tolist())
    cm_stacks: dict[str, np.ndarray] = {}
    subj_scores: dict[str, dict[str, list[float]]] = {
        m: {"acc": [], "bacc": [], "macro_f1": [], "qwk": [], "mae": []}
        for m in ["full", "BPM", "noBPM"]
    }
    global_metrics: dict[str, dict[str, float]] = {}
    for mode in ["full", "BPM", "noBPM"]:
        yt_all = np.concatenate([d["y_true"] for d in all_preds[mode]])
        yp_all = np.concatenate([d["y_pred"] for d in all_preds[mode]])
        pr_all = np.concatenate([d["probs"] for d in all_preds[mode]])
        g_raw = ev.evaluate_predictions(yt_all, yp_all, classes, probs=pr_all)
        global_metrics[mode] = {
            k: (float(v) if v is not None else 0.0)
            for k, v in g_raw.items()
            if k != "n_samples"
        }

        stack = np.zeros((len(uniq_subjects), n_classes, n_classes), dtype=np.int64)
        for si, u_s in enumerate(uniq_subjects):
            sub_rows = [d for d in all_preds[mode] if d["subject"] == str(u_s)]
            s_yt = np.concatenate([r["y_true"] for r in sub_rows])
            s_yp = np.concatenate([r["y_pred"] for r in sub_rows])
            stack[si] = ev.confusion_matrix_from_indices(s_yt, s_yp, n_classes)

            s_acc, s_bacc, s_f1, s_qwk, s_mae = [], [], [], [], []
            for r in sub_rows:
                m_res = ev.evaluate_predictions(r["y_true"], r["y_pred"], classes, probs=r["probs"])
                s_acc.append(float(m_res["accuracy"]))
                s_bacc.append(float(m_res["balanced_accuracy"]))
                s_f1.append(float(m_res["macro_f1"]))
                s_qwk.append(float(m_res["qwk"]))
                s_mae.append(float(m_res["ordinal_mae"]))
            subj_scores[mode]["acc"].append(float(np.mean(s_acc)))
            subj_scores[mode]["bacc"].append(float(np.mean(s_bacc)))
            subj_scores[mode]["macro_f1"].append(float(np.mean(s_f1)))
            subj_scores[mode]["qwk"].append(float(np.mean(s_qwk)))
            subj_scores[mode]["mae"].append(float(np.mean(s_mae)))
        cm_stacks[mode] = stack

    # Statistical contrasts across subjects on both Accuracy and Macro-F1
    f1_full = np.array(subj_scores["full"]["macro_f1"])
    f1_nobpm = np.array(subj_scores["noBPM"]["macro_f1"])
    acc_full = np.array(subj_scores["full"]["acc"])
    acc_nobpm = np.array(subj_scores["noBPM"]["acc"])

    boot_del_f1 = ev.subject_clustered_bootstrap_contrast(cm_stacks["full"], cm_stacks["noBPM"], class_values, "macro_f1", n_bootstrap=5000, seed=42)
    boot_add_f1 = ev.subject_clustered_bootstrap_contrast(cm_stacks["full"], cm_stacks["BPM"], class_values, "macro_f1", n_bootstrap=5000, seed=43)
    perm_del_f1 = ev.paired_subject_permutation_test(cm_stacks["full"], cm_stacks["noBPM"], class_values, "macro_f1", max_exact_n=12, n_perm=5000, seed=42)
    perm_add_f1 = ev.paired_subject_permutation_test(cm_stacks["full"], cm_stacks["BPM"], class_values, "macro_f1", max_exact_n=12, n_perm=5000, seed=43)
    tost_f1 = ev.tost_equivalence_test(f1_full - f1_nobpm, margin_delta=0.03, boot_deltas=boot_del_f1["boot_deltas"], alpha=0.05)

    boot_del_acc = ev.subject_clustered_bootstrap_contrast(cm_stacks["full"], cm_stacks["noBPM"], class_values, "accuracy", n_bootstrap=5000, seed=42)
    tost_acc = ev.tost_equivalence_test(acc_full - acc_nobpm, margin_delta=0.03, boot_deltas=boot_del_acc["boot_deltas"], alpha=0.05)

    # Prediction agreement & unweighted Cohen's kappa on seed 0
    if len(all_preds["full"]) >= len(uniq_subjects):
        p_f = np.concatenate([d["y_pred"] for d in all_preds["full"] if d["seed"] == seed_list[0]])
        p_n = np.concatenate([d["y_pred"] for d in all_preds["noBPM"] if d["seed"] == seed_list[0]])
        agree_pct = float(np.mean(p_f == p_n) * 100.0)
        agree_kappa = float(ev._cohen_kappa_unweighted(p_f, p_n, classes))
    else:
        agree_pct = 0.0
        agree_kappa = 0.0

    # Zero-R macro-F1 & accuracy
    maj_cls = int(np.bincount(y, minlength=n_classes).argmax())
    y_zr = np.full_like(y, maj_cls)
    zr_acc = float(accuracy_score(y, y_zr))
    zr_f1 = float(f1_score(y, y_zr, average="macro", zero_division=0))

    integrity_ok = bool(np.mean(l2_diffs) > 1e-6)
    regime_f1 = ev.compute_gated_bcri_and_regime(
        m_full=global_metrics["full"]["macro_f1"],
        m_bpm=global_metrics["BPM"]["macro_f1"],
        m_nobpm=global_metrics["noBPM"]["macro_f1"],
        m_zeror=zr_f1,
        p_add_adj=float(perm_add_f1["p_one_sided_greater"]),
        tost_equivalent=bool(tost_f1["boot_equivalent"]),
        integrity_ok=integrity_ok,
        lift_margin=0.03,
        denom_margin=0.03,
    )

    return {
        "condition": cond_name,
        "model": model_name,
        "n_samples": int(len(y)),
        "n_subjects": int(len(uniq_subjects)),
        "n_classes": n_classes,
        "cv_scheme": f"True {len(uniq_subjects)}-fold LOSO" if len(uniq_subjects) <= 18 else f"{min(5, len(uniq_subjects))}-fold StratifiedGroupKFold",
        "n_seeds": len(seed_list),
        "n_params": n_params,
        "zero_r_acc": round(zr_acc, 4),
        "zero_r_macro_f1": round(zr_f1, 4),
        "metrics": {m: {k: round(float(v), 4) for k, v in global_metrics[m].items()} for m in ["full", "BPM", "noBPM"]},
        "seed_disp": {
            m: {
                "acc_mean": round(float(np.mean(seed_accs[m])), 4),
                "acc_sd": round(float(np.std(seed_accs[m])), 4),
                "f1_mean": round(float(np.mean(seed_f1s[m])), 4),
                "f1_sd": round(float(np.std(seed_f1s[m])), 4),
            }
            for m in ["full", "BPM", "noBPM"]
        },
        "macro_f1_inference": {
            "delta_del": round(float(boot_del_f1["obs_delta"]), 4),
            "delta_del_ci95": [round(float(boot_del_f1["ci95_lo"]), 4), round(float(boot_del_f1["ci95_hi"]), 4)],
            "delta_add": round(float(boot_add_f1["obs_delta"]), 4),
            "delta_add_ci95": [round(float(boot_add_f1["ci95_lo"]), 4), round(float(boot_add_f1["ci95_hi"]), 4)],
            "p_perm_del": round(float(perm_del_f1["p_two_sided"]), 4),
            "p_perm_add": round(float(perm_add_f1["p_one_sided_greater"]), 4),
            "perm_mode": str(perm_add_f1["mode"]),
            "tost_param_p": round(float(tost_f1["param_p_tost"]), 4),
            "tost_boot_p": round(float(tost_f1["boot_p_tost"]), 4),
            "tost_ci90": [round(float(tost_f1["boot_ci90_lo"]), 4), round(float(tost_f1["boot_ci90_hi"]), 4)],
            "tost_equivalent": bool(tost_f1["boot_equivalent"]),
        },
        "acc_inference": {
            "delta_del": round(float(boot_del_acc["obs_delta"]), 4),
            "delta_del_ci95": [round(float(boot_del_acc["ci95_lo"]), 4), round(float(boot_del_acc["ci95_hi"]), 4)],
            "tost_boot_p": round(float(tost_acc["boot_p_tost"]), 4),
            "tost_equivalent": bool(tost_acc["boot_equivalent"]),
        },
        "regime_classification": regime_f1,
        "integrity": {
            "mean_l2_x_diff": round(float(np.mean(l2_diffs)), 4),
            "mean_bpm_grad_norm": round(float(np.mean(grad_norms)), 5) if grad_norms else None,
            "pred_agreement_pct_seed0": round(agree_pct, 2),
            "pred_agreement_kappa_seed0": round(agree_kappa, 4),
        },
    }


def run_hr_coupling_audit(conditions: list[str]) -> list[dict[str, Any]]:
    """Compute cross-validated R^2(BPM | HRV, EDA) for standard vs HR-corrected cvRMSSD."""
    from sklearn.linear_model import Ridge

    rows = []
    for cond in conditions:
        d = np.load(FEAT_DIR / f"{cond}.npz", allow_pickle=False)
        X_tab = d["X_tab"]
        subjects = d["subjects"]
        bpm = X_tab[:, 0]
        splits = get_splits(X_tab, np.zeros(len(bpm), dtype=int), subjects)

        for label, cols in [("Ln_rMSSD+EDA", [5, 8, 12]), ("Ln_cvRMSSD+EDA", [6, 8, 12])]:
            preds = np.zeros_like(bpm, dtype=np.float64)
            for tr_i, te_i in splits:
                sc = StandardScaler()
                Xtr = sc.fit_transform(X_tab[tr_i][:, cols])
                Xte = sc.transform(X_tab[te_i][:, cols])
                m = Ridge(alpha=1.0).fit(Xtr, bpm[tr_i])
                preds[te_i] = m.predict(Xte)
            ss_res = float(np.sum((bpm - preds) ** 2))
            ss_tot = float(np.sum((bpm - np.mean(bpm)) ** 2))
            r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
            rows.append({"condition": cond, "features": label, "cv_r2_bpm": round(r2, 4)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "1", "2", "3", "4"], default="all")
    parser.add_argument("--smoke", action="store_true", help="Run Condition 1 timing sanity check only")
    parser.add_argument("--force", action="store_true", help="Ignore existing checkpoint JSONs")
    args = parser.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Running IEEE TAFFC experiment suite (stage={args.stage}) on DEVICE={DEVICE}", flush=True)

    primary_targets = {"smerdov_mental_load", "ceap360vr_arousal", "smarted_arousal_vs_rest"}

    if args.smoke:
        ts = time.time()
        res_smoke = evaluate_cbat_condition("smerdov_mental_load", "ALON", seeds=SEEDS)
        dt = time.time() - ts
        print(
            f"SMOKE OK in {dt:.2f}s | params={res_smoke['n_params']} | "
            f"F1(full/BPM/noBPM)={res_smoke['metrics']['full']['macro_f1']:.3f}/"
            f"{res_smoke['metrics']['BPM']['macro_f1']:.3f}/{res_smoke['metrics']['noBPM']['macro_f1']:.3f} | "
            f"L2={res_smoke['integrity']['mean_l2_x_diff']} | grad={res_smoke['integrity']['mean_bpm_grad_norm']}",
            flush=True,
        )
        return

    # Stage 1: All 12 core conditions with ALON
    core_conditions = [
        "smerdov_mental_load",
        "smerdov_pvp_vs_pvc",
        "smerdov_performance",
        "cepav_challenge_threat",
        "cepav_stress",
        "cepav_excitement",
        "ceap360vr_valence",
        "ceap360vr_arousal",
        "smarted_valence",
        "smarted_arousal_vs_rest",
        "exam_stress_stakes",
        "drivedb_stress",
    ]
    p_all_cond = OUT_DIR / "results_all_conditions.json"
    p_all_partial = OUT_DIR / "_partial_stage1.json"

    if args.stage in ("all", "1"):
        if p_all_cond.exists() and not args.force:
            all_cond_results = json.loads(p_all_cond.read_text(encoding="utf-8"))
            print(f"[SKIP] Loaded existing {p_all_cond.name} ({len(all_cond_results)} conditions)", flush=True)
        else:
            existing = {}
            if p_all_partial.exists() and not args.force:
                for row in json.loads(p_all_partial.read_text(encoding="utf-8")):
                    existing[row["condition"]] = row
            all_cond_results = []
            for c in core_conditions:
                if c in existing:
                    all_cond_results.append(existing[c])
                    print(f"[CKPT] Reused {c}", flush=True)
                    continue
                tc = time.time()
                s_use = SEEDS if c in primary_targets else SEEDS[:3]
                print(f"\n--- [Stage 1 / Table II] ALON CBAT on {c} (S={len(s_use)} seeds) ---", flush=True)
                res_alon = evaluate_cbat_condition(c, "ALON", seeds=s_use)
                all_cond_results.append(res_alon)
                p_all_partial.write_text(json.dumps(all_cond_results, indent=2), encoding="utf-8")
                print(
                    f"  -> ({time.time()-tc:.1f}s) F1(full/BPM/noBPM)={res_alon['metrics']['full']['macro_f1']:.3f}/"
                    f"{res_alon['metrics']['BPM']['macro_f1']:.3f}/{res_alon['metrics']['noBPM']['macro_f1']:.3f} | "
                    f"Regime={res_alon['regime_classification']['regime']} | TOST={res_alon['macro_f1_inference']['tost_equivalent']}",
                    flush=True,
                )

            p_adds = [r["macro_f1_inference"]["p_perm_add"] for r in all_cond_results]
            q_adds = ev.benjamini_hochberg(p_adds)
            for r, q in zip(all_cond_results, q_adds):
                r["macro_f1_inference"]["q_fdr_add"] = round(float(q), 4)
                r["regime_classification"] = ev.compute_gated_bcri_and_regime(
                    m_full=r["metrics"]["full"]["macro_f1"],
                    m_bpm=r["metrics"]["BPM"]["macro_f1"],
                    m_nobpm=r["metrics"]["noBPM"]["macro_f1"],
                    m_zeror=r["zero_r_macro_f1"],
                    p_add_adj=float(q),
                    tost_equivalent=bool(r["macro_f1_inference"]["tost_equivalent"]),
                    integrity_ok=bool(r["integrity"]["mean_l2_x_diff"] > 1e-6),
                    lift_margin=0.03,
                    denom_margin=0.03,
                )
            p_all_cond.write_text(json.dumps(all_cond_results, indent=2), encoding="utf-8")
            if p_all_partial.exists():
                p_all_partial.unlink()
            print(f"[SAVED] {p_all_cond} in {time.time()-t0:.1f}s", flush=True)
    else:
        all_cond_results = json.loads(p_all_cond.read_text(encoding="utf-8"))

    # Stage 2: Cross-Architecture Benchmarks (Table III)
    if args.stage in ("all", "2"):
        t2 = time.time()
        bench_targets = ["smerdov_mental_load", "ceap360vr_arousal", "smarted_arousal_vs_rest"]
        bench_models = ["Zero-R", "SVM-RBF", "RandomForest", "XGBoost", "CNN-BiLSTM", "MM-Transformer", "GMU", "ALON"]
        p_base = OUT_DIR / "results_baselines.json"
        p_base_partial = OUT_DIR / "_partial_stage2.json"
        if p_base.exists() and not args.force:
            print(f"[SKIP] Loaded existing {p_base.name}", flush=True)
        else:
            existing_b = {}
            if p_base_partial.exists() and not args.force:
                for row in json.loads(p_base_partial.read_text(encoding="utf-8")):
                    existing_b[(row["condition"], row["model"])] = row
            baseline_results = []
            for c in bench_targets:
                for m in bench_models:
                    if (c, m) in existing_b:
                        baseline_results.append(existing_b[(c, m)])
                        continue
                    if m == "ALON":
                        r = next(x for x in all_cond_results if x["condition"] == c)
                    else:
                        tb = time.time()
                        print(f"--- [Stage 2 / Table III] {c} | {m} ---", flush=True)
                        r = evaluate_cbat_condition(c, m, seeds=SEEDS)
                        print(f"    ({time.time()-tb:.1f}s) F1 full/noBPM={r['metrics']['full']['macro_f1']:.3f}/{r['metrics']['noBPM']['macro_f1']:.3f}", flush=True)
                    baseline_results.append(r)
                    p_base_partial.write_text(json.dumps(baseline_results, indent=2), encoding="utf-8")
            p_base.write_text(json.dumps(baseline_results, indent=2), encoding="utf-8")
            if p_base_partial.exists():
                p_base_partial.unlink()
            print(f"[SAVED] {p_base} in {time.time()-t2:.1f}s", flush=True)

    # Stage 3: Internal Component Ablations (Table IV)
    if args.stage in ("all", "3"):
        t3 = time.time()
        ablation_configs = [
            ("ALON_Full", {"use_gat": True, "use_hsic": True, "use_adv": True}),
            ("ALON_wo_GATv2", {"use_gat": False, "use_hsic": True, "use_adv": True}),
            ("ALON_wo_HSIC", {"use_gat": True, "use_hsic": False, "use_adv": True}),
            ("ALON_wo_Adv", {"use_gat": True, "use_hsic": True, "use_adv": False}),
        ]
        p_abl = OUT_DIR / "results_ablations.json"
        if p_abl.exists() and not args.force:
            print(f"[SKIP] Loaded existing {p_abl.name}", flush=True)
        else:
            ablation_results = []
            for c in ["smerdov_mental_load", "ceap360vr_arousal"]:
                for aname, flags in ablation_configs:
                    if aname == "ALON_Full":
                        r = dict(next(x for x in all_cond_results if x["condition"] == c))
                        r["ablation_variant"] = "ALON_Full"
                    else:
                        ta = time.time()
                        print(f"--- [Stage 3 / Table IV] {c} | {aname} ---", flush=True)
                        r = evaluate_cbat_condition(c, "ALON", seeds=SEEDS[:3], alon_flags=flags)
                        r["ablation_variant"] = aname
                        print(f"    ({time.time()-ta:.1f}s) F1 full={r['metrics']['full']['macro_f1']:.3f}, noBPM={r['metrics']['noBPM']['macro_f1']:.3f}", flush=True)
                    ablation_results.append(r)
            p_abl.write_text(json.dumps(ablation_results, indent=2), encoding="utf-8")
            print(f"[SAVED] {p_abl} in {time.time()-t3:.1f}s", flush=True)

    # Stage 4: Scientific Controls
    if args.stage in ("all", "4"):
        t4 = time.time()
        p_ctrl = OUT_DIR / "results_controls.json"
        if p_ctrl.exists() and not args.force:
            print(f"[SKIP] Loaded existing {p_ctrl.name}", flush=True)
        else:
            print("--- [Stage 4 / Controls] nonoverlap, CEPAV hemodynamic, coupling, horizon sweep ---", flush=True)
            nonoverlap = evaluate_cbat_condition("smerdov_mental_load_nonoverlap", "ALON", seeds=SEEDS[:3])
            cepav_hemo = evaluate_cbat_condition("cepav_bps_hemodynamic_ct", "ALON", seeds=SEEDS[:3])
            coupling = run_hr_coupling_audit(["smerdov_mental_load", "ceap360vr_arousal", "smarted_arousal_vs_rest", "exam_stress_stakes", "drivedb_stress"])

            horizon_rows = []
            for base in ["smerdov_mental_load", "ceap360vr_arousal", "smarted_arousal_vs_rest"]:
                for w in [10, 20, 30, 60]:
                    if w == 60:
                        r = dict(next(x for x in all_cond_results if x["condition"] == base))
                        r["window_s"] = 60
                        r["base_condition"] = base
                        horizon_rows.append(r)
                    else:
                        cname = f"{base}_w{w}"
                        if (FEAT_DIR / f"{cname}.npz").exists():
                            th = time.time()
                            print(f"--- [Horizon] {cname} ---", flush=True)
                            r = evaluate_cbat_condition(cname, "ALON", seeds=SEEDS[:3])
                            r["window_s"] = w
                            r["base_condition"] = base
                            horizon_rows.append(r)
                            print(f"    ({time.time()-th:.1f}s) F1 full={r['metrics']['full']['macro_f1']:.3f}", flush=True)

            cv_rmssd_rows = []
            for c in ["smerdov_mental_load", "ceap360vr_arousal", "smarted_arousal_vs_rest", "exam_stress_stakes"]:
                d = np.load(FEAT_DIR / f"{c}.npz", allow_pickle=False)
                Xt, y, sub = d["X_tab"], d["y"], d["subjects"]
                nc = int(len(np.unique(y)))
                sp = get_splits(Xt, y, sub)
                for mode_lbl, use_cv in [("Ln_rMSSD+EDA", False), ("Ln_cvRMSSD+EDA", True)]:
                    y_all, p_all = [], []
                    for tr_i, te_i in sp:
                        pr = train_tabular_fold(
                            "XGBoost", Xt[tr_i], y[tr_i], sub[tr_i], Xt[te_i], nc, 42, "noBPM",
                            tab_hrv_mode=("cvrmssd" if use_cv else "rmssd"),
                        )
                        y_all.append(y[te_i]); p_all.append(pr)
                    classes_cv = np.arange(nc, dtype=np.int64)
                    y_all_c = np.concatenate(y_all)
                    p_all_c = np.concatenate(p_all)
                    m_res = ev.evaluate_predictions(y_all_c, p_all_c.argmax(axis=1), classes_cv, probs=p_all_c)
                    cv_rmssd_rows.append({
                        "condition": c,
                        "hrv_feature": mode_lbl,
                        **{k: round(float(v), 4) for k, v in m_res.items() if v is not None},
                    })

            controls = {
                "smerdov_nonoverlap": nonoverlap,
                "cepav_bps_hemodynamic_ct": cepav_hemo,
                "hr_hrv_r2_coupling": coupling,
                "cv_rmssd_sensitivity": cv_rmssd_rows,
                "window_horizon_sweep": horizon_rows,
            }
            p_ctrl.write_text(json.dumps(controls, indent=2), encoding="utf-8")
            print(f"[SAVED] {p_ctrl} in {time.time()-t4:.1f}s", flush=True)

    print(f"\nSTAGE {args.stage} COMPLETE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

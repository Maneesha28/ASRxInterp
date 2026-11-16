"""Logistic probes in PyTorch: standardized features, L2 penalty, full-batch L-BFGS.

Optional hashed word-identity term (B-lex): an embedding of one scalar per bucket, which
is the same model as a one-hot over 65,536 buckets without materialising it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ..io import stable_hash


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class ProbeFit:
    w: np.ndarray            # weights in standardized space
    b: float
    emb: np.ndarray | None   # hash-bucket weights
    mean: np.ndarray
    std: np.ndarray
    l2: float
    n_iter: int
    loss: float

    @property
    def w_raw(self) -> np.ndarray:
        """Weights in raw feature space (for geometry comparisons)."""
        return self.w / self.std

    def decision(self, X: np.ndarray | None, hash_ids: np.ndarray | None = None, device=None) -> np.ndarray:
        device = device or get_device()
        out = np.full(len(hash_ids) if X is None else len(X), self.b, dtype=np.float64)
        if X is not None and X.shape[1]:
            Xs = _standardize_np(X, self.mean, self.std)
            out += Xs @ self.w.astype(np.float64)
        if self.emb is not None and hash_ids is not None:
            out += self.emb[hash_ids]
        return out


def _standardize_np(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    Xs = (np.asarray(X, dtype=np.float64) - mean) / std
    return np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0)


def class_balanced_weights(y: np.ndarray) -> np.ndarray:
    y = y.astype(int)
    n, n1 = len(y), int(y.sum())
    n0 = n - n1
    w = np.where(y == 1, n / (2 * max(n1, 1)), n / (2 * max(n0, 1)))
    return w.astype(np.float64)


def group_balanced_weights(groups: np.ndarray) -> np.ndarray:
    """Each group receives equal total weight (sampling groups equally, in expectation)."""
    g = np.asarray(groups).astype(str)
    u, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
    return (len(g) / (len(u) * cnt[inv])).astype(np.float64)


def hash_words(words) -> np.ndarray:
    codes, uniq = pd.factorize(pd.Series(list(words), dtype=object))
    h = np.array([stable_hash("w", w, mod=65536) for w in uniq], dtype=np.int64)
    return h[codes]


def fit_logreg(X: np.ndarray | None, y: np.ndarray, sample_weight: np.ndarray | None, l2: float,
               hash_ids: np.ndarray | None = None, n_hash: int = 0, max_iter: int = 200,
               init: ProbeFit | None = None, device=None, mean=None, std=None) -> ProbeFit:
    device = device or get_device()
    n = len(y)
    d = 0 if X is None else X.shape[1]
    if d:
        Xf = np.asarray(X, dtype=np.float32)
        if mean is None:
            mean = np.nanmean(Xf, 0).astype(np.float64)
            std = np.nanstd(Xf, 0).astype(np.float64)
            mean = np.nan_to_num(mean)
            std = np.where((std > 1e-8) & np.isfinite(std), std, 1.0)
        Xt = torch.from_numpy(Xf).to(device)
        Xt = (Xt - torch.tensor(mean, dtype=torch.float32, device=device)) / torch.tensor(
            std, dtype=torch.float32, device=device)
        Xt = torch.nan_to_num(Xt, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        mean, std = np.zeros(0), np.ones(0)
        Xt = None
    yt = torch.tensor(y, dtype=torch.float32, device=device)
    sw = np.ones(n) if sample_weight is None else sample_weight
    swt = torch.tensor(sw / sw.sum(), dtype=torch.float32, device=device)
    w = torch.zeros(d, device=device, dtype=torch.float32, requires_grad=True)
    b = torch.zeros(1, device=device, dtype=torch.float32, requires_grad=True)
    params = [w, b]
    emb = None
    if hash_ids is not None and n_hash:
        emb = torch.zeros(n_hash, device=device, dtype=torch.float32, requires_grad=True)
        hid = torch.tensor(hash_ids, device=device)
        params.append(emb)
    if init is not None:
        with torch.no_grad():
            if d:
                w.copy_(torch.tensor(init.w, dtype=torch.float32))
            b.fill_(init.b)
            if emb is not None and init.emb is not None:
                emb.copy_(torch.tensor(init.emb, dtype=torch.float32))
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=max_iter, history_size=20, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-7, tolerance_change=1e-10)
    n_eval = [0]

    def closure():
        opt.zero_grad()
        z = b.expand(n)
        if d:
            z = z + Xt @ w
        if emb is not None:
            z = z + emb[hid]
        loss = (swt * F.binary_cross_entropy_with_logits(z, yt, reduction="none")).sum()
        reg = (w * w).sum() + ((emb * emb).sum() if emb is not None else 0.0)
        tot = loss + l2 * reg
        tot.backward()
        n_eval[0] += 1
        return tot

    final = opt.step(closure)
    return ProbeFit(w=w.detach().cpu().numpy().astype(np.float64), b=float(b.item()),
                    emb=None if emb is None else emb.detach().cpu().numpy().astype(np.float64),
                    mean=mean, std=std, l2=l2, n_iter=n_eval[0], loss=float(final.detach()))

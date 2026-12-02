"""Ablation of Cantone, Marrocco & Bria (2024) design choices, on top of the C5 harness.

Cantone et al. differ from this project in four choices. Each one is a `data.*` option the harness understands, so
every ablation run is an ordinary, hashed, resumable C5 run:

    keep_features: [...]            mRMR feature selection: train on the top-k features only (ranking below)
    domain_norm: minmax_source      MinMax scaling fit on source train, applied to every dataset
    domain_norm: minmax             MinMax scaling fit separately on each dataset (target: its unlabelled train pool)
    undersample: {ratio, splits}    benign rows cut to `ratio` x attack rows in the listed splits (Cantone: 10:1)
    attack_family: DoS              single-attack task: benign + one attack family, in every split and target

Everything that is fit (mRMR ranking, MinMax ranges, the undersampling draw) uses source data or a target's
unlabelled pool only. The frozen source-val threshold is unchanged, so the headline metrics stay comparable with C6.
"""

import numpy as np
from sklearn.metrics import mutual_info_score


def _bin(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Quantile bins as integer codes. Ties collapse into one bin, so a binary flag stays binary."""
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1]))
    return np.searchsorted(edges, x, side="right")


def mrmr_rank(X: np.ndarray, y: np.ndarray, names: list[str], k: int, n_bins: int = 32, max_rows: int = 200_000,
              seed: int = 0) -> list[dict]:
    """Greedy mRMR (MID form): first the feature with the highest I(f; y), then repeatedly the feature maximising
    I(f; y) - mean_s I(f; s) over the already selected s. Mutual information is computed on quantile-binned values
    (a fast, deterministic estimate). Returns the top-k as [{feature, relevance, redundancy, score}] in order;
    the top-j for any j < k is a prefix, so one ranking serves every k."""
    rng = np.random.default_rng(seed)
    if len(y) > max_rows:
        idx = rng.choice(len(y), max_rows, replace=False)
        X, y = X[idx], y[idx]
    B = np.column_stack([_bin(X[:, j], n_bins) for j in range(X.shape[1])])
    rel = np.array([mutual_info_score(y, B[:, j]) for j in range(B.shape[1])])
    remaining = [j for j in range(B.shape[1]) if len(np.unique(B[:, j])) > 1]
    red_sum = np.zeros(B.shape[1])
    out: list[dict] = []
    while remaining and len(out) < k:
        red = red_sum / max(len(out), 1)
        scores = rel - red
        j = max(remaining, key=lambda i: (scores[i], -i))         # ties: earlier column, so the order is stable
        out.append({"feature": names[j], "relevance": float(rel[j]), "redundancy": float(red[j]),
                    "score": float(scores[j])})
        remaining.remove(j)
        for i in remaining:
            red_sum[i] += mutual_info_score(B[:, j], B[:, i])
    return out


class MinMaxNorm:
    """Per-feature MinMax scaling to [0, 1] with the fitted range (Cantone et al.'s preprocessing). Values outside
    the fitted range are NOT clipped, so a shifted target shows up as values below 0 or above 1."""

    def fit(self, X: np.ndarray) -> "MinMaxNorm":
        self.lo = X.min(0).astype(np.float64)
        span = X.max(0).astype(np.float64) - self.lo
        self.span = np.where(span > 0, span, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.lo) / self.span).astype(np.float32)


def undersample_mask(y: np.ndarray, ratio: float, seed: int) -> np.ndarray:
    """Boolean mask keeping every attack row and a random min(#benign, ratio x #attack) benign rows."""
    rng = np.random.default_rng(seed)
    keep = y == 1
    benign = np.flatnonzero(y == 0)
    n = min(len(benign), int(round(ratio * keep.sum())))
    keep[rng.choice(benign, n, replace=False)] = True
    return keep

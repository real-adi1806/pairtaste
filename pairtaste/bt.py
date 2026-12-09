"""Bradley-Terry reward model on image embeddings.

The reward of an image is r(x) = w . x. The chance a person picks image a over image b is
sigmoid(r(a) - r(b)). Training minimises the negative log likelihood of the picks plus an L2
pull towards a starting vector w0 (zero for a model trained from scratch, the crowd model for a
fine-tune). This is the reward-model half of RLHF, small enough to solve exactly with Newton's
method.
"""

from __future__ import annotations

import numpy as np

DEFAULT_L2 = 1.0
MAX_NEWTON_STEPS = 50
GRAD_TOL = 1e-7


def softplus(z: np.ndarray) -> np.ndarray:
    """log(1 + exp(z)) without overflow."""
    return np.logaddexp(0.0, z)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def pair_diffs(features: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Rows are x_winner minus x_loser for each (winner, loser) pair of row indices."""
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    return features[pairs[:, 0]] - features[pairs[:, 1]]


def loss(w: np.ndarray, diffs: np.ndarray, weights: np.ndarray | None = None,
         l2: float = DEFAULT_L2, w0: np.ndarray | None = None) -> float:
    """Negative log likelihood of the picks plus l2 * ||w - w0||^2."""
    w0 = np.zeros_like(w) if w0 is None else w0
    weights = np.ones(len(diffs)) if weights is None else weights
    margins = diffs @ w
    return float(weights @ softplus(-margins) + l2 * np.sum((w - w0) ** 2))


def grad(w: np.ndarray, diffs: np.ndarray, weights: np.ndarray | None = None,
         l2: float = DEFAULT_L2, w0: np.ndarray | None = None) -> np.ndarray:
    """Gradient of `loss` with respect to w."""
    w0 = np.zeros_like(w) if w0 is None else w0
    weights = np.ones(len(diffs)) if weights is None else weights
    p_wrong = sigmoid(-(diffs @ w))
    return -(diffs.T @ (weights * p_wrong)) + 2.0 * l2 * (w - w0)


def fit(diffs: np.ndarray, weights: np.ndarray | None = None, l2: float = DEFAULT_L2,
        w0: np.ndarray | None = None, dim: int | None = None) -> np.ndarray:
    """Exact minimiser of `loss` by damped Newton steps. With no picks it returns w0."""
    if dim is None:
        dim = diffs.shape[1] if diffs.ndim == 2 and diffs.shape[0] else len(w0)
    w0 = np.zeros(dim) if w0 is None else np.asarray(w0, dtype=np.float64)
    if diffs.shape[0] == 0:
        return w0.copy()
    if l2 <= 0:
        raise ValueError("l2 must be positive so the problem has a unique answer")
    diffs = np.asarray(diffs, dtype=np.float64)
    weights = np.ones(len(diffs)) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w0.copy()
    eye = np.eye(dim)
    current = loss(w, diffs, weights, l2, w0)
    for _ in range(MAX_NEWTON_STEPS):
        g = grad(w, diffs, weights, l2, w0)
        if np.max(np.abs(g)) < GRAD_TOL:
            break
        s = sigmoid(diffs @ w)
        curvature = weights * s * (1.0 - s)
        hessian = (diffs * curvature[:, None]).T @ diffs + 2.0 * l2 * eye
        step = np.linalg.solve(hessian, g)
        t = 1.0
        while t > 1e-6:
            candidate = w - t * step
            new = loss(candidate, diffs, weights, l2, w0)
            if new <= current:
                w, current = candidate, new
                break
            t *= 0.5
        else:
            break  # no step lowers the loss: already at the minimum to float precision
    return w


def pairwise_accuracy(scores: np.ndarray, pairs: np.ndarray) -> float:
    """Share of (winner, loser) pairs where the winner scores higher. A tie counts as half."""
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    if len(pairs) == 0:
        raise ValueError("no pairs to score")
    a, b = scores[pairs[:, 0]], scores[pairs[:, 1]]
    return float(np.mean((a > b) + 0.5 * (a == b)))

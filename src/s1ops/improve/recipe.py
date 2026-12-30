"""How `s1 compile` trains: the one function `train`, and `learn_directions`, which reads texts without labels.

`improve/compiler.py` splits, calibrates, certifies and writes the file, and knows nothing of what is in
here but `Trained`. NumPy and SciPy alone.

The recipe: a table with one column for each answer, each trained to tell its answer from the rest
(squared hinge loss, L2 penalty). It is a convex problem, so there is one best table and no luck in
reaching it. With few labels, the texts without labels say which words go together (`learn_directions`),
and a word no label covers takes its weight from the ones it goes with. That is folded into the table, so
the file and its speed are the same.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

RECIPE = "hinge/1"
"""Names what `train`, `learn_directions` and the constants here do. A change that changes a model is a new name."""
OPTION_WEIGHT = 3.0
"""The weight of the text that describes an answer, beside a labeled text's 1."""
TEACHER_WEIGHT = 1.0
PENALTIES = (3.0, 1.0, 0.3)
"""Tried by cross-fitting: noisy labels want a larger one. With fewer than `FEW_LABELS` labels the last is taken,
since so few cannot tell them apart."""
FEW_LABELS = 1200
DIRECTION_LABELS = 3000
"""Up to this many labels the texts without labels are read for directions; with more, they no longer help."""
_DIRECTION_TEXTS = 5000
_RANK = 150
_CURVATURE = 0.6
"""About the mean curvature of the loss over the rows: 2 where a score still costs, else 0."""
_NEWTON, _CONJUGATE = 6, 5
_TOGETHER = 8
"""Answers solved at once by one thread. Fixed, not the number of processors, so the result is not theirs to change."""


@dataclass(frozen=True)
class Trained:
    """What `train` returns, in floating point; the compiler rounds `table` to 8-bit integers.

    A text `x` (one row of `X`) is scored as `x @ table`, whose first `linear` columns are added to the
    outputs as they are and whose others are the input of `layers`, dense layers `(weights, bias)` with
    a ReLU between them. `bias` is added at the end."""

    table: np.ndarray
    """`features x (linear + embedding)`."""
    linear: int
    bias: np.ndarray
    """One number for each output."""
    layers: tuple[tuple[np.ndarray, np.ndarray], ...] = ()


def train(X, Y: np.ndarray, *, primitive: str, weight: np.ndarray, directions: np.ndarray | None, penalties: Sequence[float], seed: int) -> list[Trained]:
    """One model for each of `penalties` (largest first), trained on `X`, a SciPy CSR matrix with one row for each example
    and one column for each feature, and `Y`, the target probabilities (`n x outputs`). A noul has one
    output, the score of `true`, and a choice or score one for each answer.

    The rows are the labeled examples (`weight` 1, targets of 0 and 1), then the descriptions of a
    choice's answers (`OPTION_WEIGHT`), then the texts a teacher answered (`TEACHER_WEIGHT`, its
    probabilities). A row's hashed features have length 1 together; a pair of records has its
    comparisons (`runtime.compiled.pair_values`) in the last columns beside them. `directions` is what
    `learn_directions` gave, or `None`.

    To train another way, replace this function; the compiler calls it once for each fold and once for
    the finished model. `primitive` and `seed` are for a recipe that needs them; this one does not."""
    from scipy.sparse import csr_matrix, hstack

    d, k = X.shape[1], Y.shape[1]
    X = X.astype(np.float32)
    Y, weight = Y.astype(np.float32), weight.astype(np.float32)
    if directions is not None:
        X = hstack([X, csr_matrix(np.asarray(X @ directions))], format="csr")
    XT = X.T.tocsr()
    # Each answer against the rest is a problem of its own.
    parts = [slice(i, i + _TOGETHER) for i in range(0, k, _TOGETHER)]
    with ThreadPoolExecutor(min(len(parts), os.cpu_count() or 1)) as pool:
        solved = list(pool.map(lambda part: _newton(X, XT, Y[:, part], weight, penalties), parts))
    out = []
    for i in range(len(penalties)):
        table = np.hstack([part[i][0] for part in solved])
        if directions is not None:
            table = table[:d] + directions @ table[d:]
        out.append(Trained(table=table, linear=k, bias=np.concatenate([part[i][1] for part in solved])))
    return out


def _loss(S: np.ndarray, Y: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The squared hinge of each score, weighted, and its slope: an answer that is right should score over
    1, one that is wrong under -1, and a target between the two asks for both in proportion."""
    low, high = np.maximum(0, 1 - S), np.maximum(0, 1 + S)
    return w * (Y * low * low + (1 - Y) * high * high), 2 * w * ((1 - Y) * high - Y * low)


def _newton(X, XT, Y: np.ndarray, weight: np.ndarray, penalties: Sequence[float]) -> list[tuple[np.ndarray, np.ndarray]]:
    """The table and bias for each penalty: Newton steps, each by a few steps of conjugate gradients, for
    several answers at once. A penalty starts from the table of the one before it. Sparse products only:
    they are as quick here as LAPACK on the rows' inner products, and do not crawl on a busy machine."""
    n, d = X.shape
    k = Y.shape[1]
    w = weight[:, None]
    bias_scale = _CURVATURE * float(weight.sum())
    squared = X.copy()
    squared.data = squared.data**2
    curved = (_CURVATURE * np.asarray(squared.T @ weight)).astype(np.float32)[:, None]
    W = np.zeros((d, k), dtype=np.float32)
    b = ((2 * Y - 1) * w).sum(axis=0) / w.sum()
    S = np.tile(b, (n, 1))

    def dot(a, c, a_bias, c_bias) -> np.ndarray:
        return np.einsum("ij,ij->j", a, c) + a_bias * c_bias

    out = []
    for penalty in penalties:

        def objective(S: np.ndarray, W: np.ndarray) -> np.ndarray:
            return _loss(S, Y, w)[0].sum(axis=0) + 0.5 * penalty * np.einsum("ij,ij->j", W, W)

        scale = curved + np.float32(penalty)
        now = objective(S, W)
        for _ in range(_NEWTON):
            slope = _loss(S, Y, w)[1]
            curve = 2 * w * (Y * (S < 1) + (1 - Y) * (S > -1))
            r, r_bias = -(XT @ slope) - penalty * W, -slope.sum(axis=0)
            step, step_bias, moved = np.zeros_like(W), np.zeros(k, dtype=np.float32), np.zeros_like(S)
            z, z_bias = r / scale, r_bias / bias_scale
            q, q_bias = z.copy(), z_bias.copy()
            rz = dot(r, z, r_bias, z_bias)
            first = rz.copy()
            for _ in range(_CONJUGATE):
                along = X @ q + q_bias
                bent = curve * along
                h, h_bias = XT @ bent + penalty * q, bent.sum(axis=0)
                a = np.where(rz > 1e-4 * first, rz / (dot(q, h, q_bias, h_bias) + 1e-20), 0).astype(np.float32)
                step += a * q
                step_bias += a * q_bias
                moved += a * along
                r -= a * h
                r_bias = r_bias - a * h_bias
                z, z_bias = r / scale, r_bias / bias_scale
                after = dot(r, z, r_bias, z_bias)
                turn = (after / (rz + 1e-20)).astype(np.float32)
                q, q_bias, rz = z + turn * q, z_bias + turn * q_bias, after
                if (rz <= 1e-2 * first).all():
                    break
            size = np.ones(k, dtype=np.float32)
            for _ in range(6):
                worse = objective(S + size * moved, W + size * step) > now * (1 + 1e-6)
                if not worse.any():
                    break
                size[worse] *= 0.5
            W += size * step
            b = b + size * step_bias
            S += size * moved
            before, now = now, objective(S, W)
            if float((before - now).sum()) < 1e-3 * float(now.sum()):
                break
        out.append((W.copy(), b.copy()))
    return out


def learn_directions(pool, seed: int, vectors: np.ndarray | None = None) -> np.ndarray | None:
    """Which features go together, from the rows of texts whose labels are not read: a map from the
    columns of `pool` to a few directions, or `None` with fewer than 50 texts.

    The directions are the texts' own (their largest singular vectors) and, when a helper gave each text
    a vector, the ones that best foretell it from the text's features (ridge regression)."""
    m = pool.shape[0]
    if m < 50:
        return None
    rng = np.random.default_rng([seed, 4])
    chosen = np.sort(rng.permutation(m)[:_DIRECTION_TEXTS])
    pool = pool[chosen].astype(np.float32)
    # A feature of one text alone goes with nothing.
    shared = np.flatnonzero(np.bincount(pool.indices, minlength=pool.shape[1]) > 1)
    out = []
    rank = min(_RANK, len(chosen) - 1, len(shared) - 1)
    if rank >= 1:
        some = np.zeros((pool.shape[1], rank), dtype=np.float32)
        some[shared] = _singular(pool[:, shared], rank, rng)
        out.append(some)
    if vectors is not None:
        out.append(_foretell(pool, vectors[chosen].astype(np.float32)))
    # Each set as long, over the texts, as a text's own features.
    out = [V / math.sqrt(float(((pool @ V) ** 2).sum(axis=1).mean()) + 1e-12) for V in out]
    return np.hstack(out).astype(np.float32) if out else None


def _foretell(X, V: np.ndarray, penalty: float = 0.5) -> np.ndarray:
    """The ridge regression of `V` on the rows of `X`, by conjugate gradients on the rows' coefficients."""
    XT = X.T.tocsr()
    A, r = np.zeros_like(V), V.copy()
    q, rr = r.copy(), np.einsum("ij,ij->j", r, r)
    first = rr.copy() + 1e-20
    for _ in range(50):
        h = X @ (XT @ q) + penalty * q
        a = rr / (np.einsum("ij,ij->j", q, h) + 1e-20)
        A += a * q
        r -= a * h
        after = np.einsum("ij,ij->j", r, r)
        if (after <= 1e-6 * first).all():
            break
        q, rr = r + after / (rr + 1e-20) * q, after
    return np.asarray(XT @ A)


def _singular(X, k: int, rng: np.random.Generator) -> np.ndarray:
    """About the `k` leading right singular vectors of a sparse matrix, by random projection."""
    width = min(k + 20, *X.shape)
    Q = np.linalg.qr(X @ rng.standard_normal((X.shape[1], width)).astype(np.float32))[0]
    for _ in range(2):
        Q = np.linalg.qr(X @ np.asarray(X.T @ Q))[0]
    B = np.asarray(X.T @ Q)
    size, E = np.linalg.eigh(B.T @ B)
    top = np.argsort(-size)[:k]
    return B @ E[:, top] / np.sqrt(np.maximum(size[top], 1e-12))

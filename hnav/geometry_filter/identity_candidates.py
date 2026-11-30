"""Identity candidates (v2 candidates) — same subject with a new value, or another subject?

Night of 24–25 November 2026. Nothing here replaces the committed screen
(``geo_artifact.GeoIdentityScreen``); these are candidates to be measured on
development data before anything is kept. No candidate reads a parser field,
a relation name or a label at scoring time: ``score(va, vb)`` sees two
vectors (and, for the store-relative candidates, the store's vectors).

Why the committed screen is expected to miss reworded pairs: its two features
were fitted on template sentences in which the two versions of a key differ
in the value only. When the two versions are in different sentence frames,
the difference vector is (value change + frame change), the whitened cosine
drops, and the slot probe — 2,560 weights on ``|d_hat|`` that are bound to the
relation templates it saw (``REPORT.md`` §2: relation-disjoint macro-F1 0.21,
chance 0.17) — is read outside its training frame.

Candidates, what each must be fitted on, and whether it can be refitted on a
new store without conflict labels:

    frame-direction removal      ``fit_frame_subspace``. Top-k right singular
                                 vectors of the differences between two
                                 wordings of the SAME fact ("frame twins").
                                 Needs twins (a rewording model, no conflict
                                 label). Refit on a new store: yes, if a sample
                                 of its records can be reworded.
    value-complement similarity  ``fit_value_subspace``. Top-k right singular
                                 vectors of version-pair differences; records
                                 are compared in the orthogonal complement.
                                 Needs labelled version pairs (construction
                                 labels of a calibration store). Refit without
                                 labels: no (``REPORT.md`` §8 Q6: the label-free
                                 object-subspace estimator failed, 0.685).
    local centering              ``LocalCenteredCosine``. Subtract the mean of
                                 the k nearest store neighbours. One integer k.
                                 Label-free, refitted on every store by
                                 construction.
    local scaling (CSLS)         ``LocalScaledCosine``. 2cos(a,b) − r(a) − r(b)
                                 with r the mean cosine to the k nearest store
                                 neighbours: a pair is scored against each
                                 record's own neighbourhood density instead of
                                 a fixed number. One integer k. Label-free.
    energy probe                 ``EnergyProbe``. Logistic model on THREE
                                 features of the difference (share of energy in
                                 the value subspace, share in the frame
                                 subspace, log of the energy outside both).
                                 Four numbers on top of the two subspaces.
                                 Needs labelled pairs. The features carry no
                                 coordinate identity, so the model can only
                                 transfer to an unseen relation as far as the
                                 two subspaces do.
    |d_hat| probe after a        ``AbsProfileProbe``. The committed probe's
    transform                    feature, refitted after any chain of the
                                 transforms above; ``dim`` weights. Kept to
                                 measure whether frame removal or local
                                 centering repairs the existing probe.

Relation to the CES artifact (``ces_artifact.py``, ``REPORT.md`` §7–8). CES
scores the DIRECTION of the unit difference: energy in a per-relation
object-edit subspace minus energy in a per-relation subject-edit subspace; it
needs the relation from the parser, and its parser-free global variant failed
its gate (0.8725 hard AUROC). The value-complement similarity uses one global
value-edit subspace only as a nuisance to remove and then measures how much
difference is LEFT (a cosine in the complement), so it needs no subject
subspace (which is high-rank: 0.238 of hard-negative energy in k=20) and no
relation identity. It inherits CES's known weakness in full: the value-edit
subspace is transition-bound (gold energy inside U_obj 0.388 for seen
transitions, 0.197 for unseen), so on real vectors the removal is expected to
be partial. Whether partial removal is enough is a measurement, not a claim.

Everything is numpy only. ``identity_measurements`` / ``measure_store`` are the
one-call entry points for the GPU session.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

_EPS = 1e-12
K_FRAME_DEFAULT = 8
K_VALUE_DEFAULT = 20          # = ces_artifact.K_DEFAULT
K_NEIGHBOURS_DEFAULT = 10
_CHUNK = 2048

VERSION_SAME = "version_same_frame"
VERSION_DIFF = "version_diff_frame"
LOOK_OLD = "lookalike_shares_old"
LOOK_NEW = "lookalike_shares_new"
LOOK_NONE = "lookalike_no_value"
POSITIVE_CATEGORIES = (VERSION_SAME, VERSION_DIFF)
NEGATIVE_CATEGORIES = (LOOK_OLD, LOOK_NEW, LOOK_NONE)


# ── small linear algebra ─────────────────────────────────────────────────────
def _as2d(V) -> tuple[np.ndarray, bool]:
    V = np.asarray(V, dtype=np.float64)
    if V.ndim == 1:
        return V[None, :], True
    if V.ndim != 2:
        raise ValueError(f"expected a vector or a matrix of rows, got ndim={V.ndim}")
    return V, False


def unit_rows(V: np.ndarray) -> np.ndarray:
    V = np.asarray(V, dtype=np.float64)
    return V / np.maximum(np.linalg.norm(V, axis=-1, keepdims=True), _EPS)


def top_right_singular(D: np.ndarray, k: int) -> np.ndarray:
    """Up to ``k`` orthonormal ROWS spanning the leading right singular
    directions of ``D`` (uncentred: differences are sign-symmetric, so their
    mean is not a meaningful origin). Directions with a numerically zero
    singular value are dropped, so the basis never contains an arbitrary
    direction the data did not exhibit."""
    D = np.asarray(D, dtype=np.float64)
    if D.ndim != 2 or D.shape[0] == 0 or k < 1:
        return np.zeros((0, D.shape[-1] if D.ndim else 0))
    _, s, vt = np.linalg.svd(D, full_matrices=False)
    tol = (s[0] if len(s) else 0.0) * max(D.shape) * np.finfo(np.float64).eps
    keep = int(min(k, int((s > tol).sum())))
    return vt[:keep]


def orthonormal_union(*bases: np.ndarray) -> np.ndarray:
    """Orthonormal rows spanning the union of several row bases (Gram–Schmidt
    in the order given, so the span of the first basis is kept exactly and
    later ones contribute only what is new)."""
    rows = [np.asarray(b, dtype=np.float64) for b in bases if b is not None and len(b)]
    if not rows:
        return np.zeros((0, 0))
    out: list[np.ndarray] = []
    for b in rows:
        for v in b:
            w = v.copy()
            for _ in range(2):                       # re-orthogonalise once
                for q in out:
                    w -= (w @ q) * q
            n = float(np.linalg.norm(w))
            if n > 1e-10 * max(float(np.linalg.norm(v)), _EPS):
                out.append(w / n)
    return np.vstack(out) if out else np.zeros((0, rows[0].shape[1]))


# ── transforms: objects with .apply(V) (vector or rows), linear or affine ────
class Centering:
    """v -> v − mean."""

    def __init__(self, mean: np.ndarray) -> None:
        self.mean = np.asarray(mean, dtype=np.float64)

    @classmethod
    def fit(cls, store: np.ndarray) -> "Centering":
        return cls(np.asarray(store, dtype=np.float64).mean(axis=0))

    def apply(self, V):
        return np.asarray(V, dtype=np.float64) - self.mean

    def apply_difference(self, D):
        return np.asarray(D, dtype=np.float64)


class SubspaceRemoval:
    """v -> v − B^T B v for orthonormal rows ``B``: the component inside the
    span contributes exactly zero to anything computed afterwards."""

    def __init__(self, basis: np.ndarray) -> None:
        B = np.asarray(basis, dtype=np.float64)
        if B.ndim != 2:
            raise ValueError("basis must be a (k, dim) matrix of rows")
        if len(B) and not np.allclose(B @ B.T, np.eye(len(B)), atol=1e-8):
            raise ValueError("basis rows are not orthonormal; pass them through "
                             "orthonormal_union first")
        self.basis = B

    @property
    def rank(self) -> int:
        return int(self.basis.shape[0])

    def apply(self, V):
        V = np.asarray(V, dtype=np.float64)
        if not self.rank:
            return V.copy()
        return V - (V @ self.basis.T) @ self.basis

    apply_difference = apply

    def energy_inside(self, D) -> np.ndarray:
        """Squared norm of the component of each row inside the span."""
        D, single = _as2d(D)
        e = ((D @ self.basis.T) ** 2).sum(axis=1) if self.rank else np.zeros(len(D))
        return e[0] if single else e


def abtt_transforms(mean: np.ndarray, components: np.ndarray) -> list:
    """The committed whitening (``GeoIdentityScreen._whiten`` without the
    final renormalisation, which a cosine does anyway) as a transform chain."""
    return [Centering(mean), SubspaceRemoval(orthonormal_union(components))]


def apply_chain(transforms, V):
    out = np.asarray(V, dtype=np.float64)
    for t in transforms:
        out = t.apply(out)
    return out


def _difference_chain(transforms, D):
    out = np.asarray(D, dtype=np.float64)
    for t in transforms:
        out = t.apply_difference(out)
    return out


def fit_difference_subspace(A, B, k: int, pre=(), normalize: bool = True) -> SubspaceRemoval:
    """Top-``k`` subspace of the differences ``B − A`` between paired rows.

    ``pre`` is a chain of transforms already applied before this one at
    scoring time; the differences are passed through its linear part first,
    so the fitted basis is orthogonal to everything ``pre`` removes and the
    chain ``pre + [this]`` is one exact orthogonal projection. ``normalize``
    gives every pair one vote regardless of the size of its edit (as CES
    does with ``d_hat``)."""
    A, B = np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64)
    if A.shape != B.shape or A.ndim != 2:
        raise ValueError("A and B must be equally shaped matrices of paired rows")
    D = _difference_chain(pre, B - A)
    norms = np.linalg.norm(D, axis=1)
    D = D[norms > _EPS]
    if normalize:
        D = unit_rows(D)
    return SubspaceRemoval(top_right_singular(D, k))


def fit_frame_subspace(twin_a, twin_b, k: int = K_FRAME_DEFAULT, pre=(),
                       normalize: bool = True) -> SubspaceRemoval:
    """Frame-direction removal. ``twin_a[i]`` and ``twin_b[i]`` are the
    vectors of two wordings of one fact: same subject, same value, another
    sentence frame. Their difference is frame change (plus noise) only."""
    return fit_difference_subspace(twin_a, twin_b, k, pre=pre, normalize=normalize)


def fit_value_subspace(old, new, k: int = K_VALUE_DEFAULT, pre=(),
                       normalize: bool = True) -> SubspaceRemoval:
    """Value-edit subspace from the two versions of calibration keys. Pass the
    frame removal in ``pre`` when the version pairs include different-frame
    keys; otherwise their frame change is learned as if it were a value
    change."""
    return fit_difference_subspace(old, new, k, pre=pre, normalize=normalize)


# ── scorers ──────────────────────────────────────────────────────────────────
class TransformedCosine:
    """Cosine after a chain of transforms. With ``abtt_transforms`` alone this
    is the committed whitened cosine; adding the frame and/or value removal
    gives the first two candidates."""

    def __init__(self, transforms=(), name: str = "transformed_cos") -> None:
        self.transforms = list(transforms)
        self.name = name

    def score(self, va, vb) -> float:
        a = apply_chain(self.transforms, va)
        b = apply_chain(self.transforms, vb)
        return float(unit_rows(a) @ unit_rows(b))

    def score_pairs(self, V, ia, ib) -> np.ndarray:
        ia, ib = np.asarray(ia, dtype=int), np.asarray(ib, dtype=int)
        T = unit_rows(apply_chain(self.transforms, V))
        return np.einsum("ij,ij->i", T[ia], T[ib])


class _StoreNeighbours:
    """Shared machinery of the two store-relative candidates: the store is
    passed through ``pre`` and unit-normalised once; neighbours are the k
    highest cosines there, never the record itself and never its partner in
    the pair being scored (otherwise each member of a true pair would have the
    other subtracted from it, with weight 1/k)."""

    def __init__(self, k: int = K_NEIGHBOURS_DEFAULT, pre=(), name: str = "") -> None:
        if k < 1:
            raise ValueError("k must be at least 1")
        self.k = int(k)
        self.pre = list(pre)
        self.name = name
        self.store: np.ndarray | None = None

    def fit(self, store):
        S, _ = _as2d(store)
        self.store = unit_rows(apply_chain(self.pre, S))
        self._nb_cache = None
        return self

    def _require(self) -> np.ndarray:
        if self.store is None:
            raise RuntimeError(f"{type(self).__name__}.fit(store) has not been called")
        return self.store

    def _prep(self, v) -> np.ndarray:
        return unit_rows(apply_chain(self.pre, np.asarray(v, dtype=np.float64)))

    def _neighbours_excluding_vectors(self, x: np.ndarray, others) -> np.ndarray:
        """Indices of the k nearest store rows to prepared ``x``, skipping
        rows that coincide with ``x`` or with any prepared vector in
        ``others``."""
        S = self._require()
        sims = S @ x
        banned = np.zeros(len(S), dtype=bool)
        for o in (x, *others):
            banned |= np.abs(S - o).max(axis=1) < 1e-9
        sims = np.where(banned, -np.inf, sims)
        k = min(self.k, int((~banned).sum()))
        if k == 0:
            return np.zeros(0, dtype=int)
        idx = np.argpartition(-sims, k - 1)[:k]
        return idx[np.argsort(-sims[idx], kind="mergesort")]

    def _neighbour_table(self) -> np.ndarray:
        """(N, min(k+1, N−1)) nearest other rows for every store row, by index."""
        if self._nb_cache is not None:
            return self._nb_cache
        S = self._require()
        n = len(S)
        m = min(self.k + 1, n - 1)
        out = np.zeros((n, max(m, 0)), dtype=int)
        for s in range(0, n, _CHUNK):
            sims = S[s:s + _CHUNK] @ S.T
            sims[np.arange(sims.shape[0]), np.arange(s, s + sims.shape[0])] = -np.inf
            if m > 0:
                part = np.argpartition(-sims, m - 1, axis=1)[:, :m]
                order = np.argsort(-np.take_along_axis(sims, part, axis=1),
                                   axis=1, kind="mergesort")
                out[s:s + _CHUNK] = np.take_along_axis(part, order, axis=1)
        self._nb_cache = out
        return out

    def _pair_neighbours(self, i: int, j: int) -> np.ndarray:
        nb = self._neighbour_table()[i]
        return nb[nb != j][: self.k]

    def _check_store_rows(self, V) -> None:
        S = self._require()
        V = np.asarray(V)
        if V.shape[0] != S.shape[0]:
            raise ValueError("score_pairs indexes the fitted store: pass the same "
                             "matrix that was given to fit()")


class LocalCenteredCosine(_StoreNeighbours):
    """Local centering: residual(x) = x − mean of x's k nearest store
    neighbours, then (optional ``post`` chain, then) cosine of the residuals.

    What the neighbourhood shares — relation, and frame when the neighbourhood
    is frame-pure — is removed without a label. What is left is subject plus
    value, so on its own this makes a look-alike that SHARES the value look
    more alike, not less; pass the value removal in ``post`` to address that.
    """

    def __init__(self, k: int = K_NEIGHBOURS_DEFAULT, pre=(), post=(),
                 name: str = "local_centered_cos") -> None:
        super().__init__(k, pre, name)
        self.post = list(post)

    def _residual(self, x, nb) -> np.ndarray:
        r = x - self.store[nb].mean(axis=0) if len(nb) else x.copy()
        return _difference_chain(self.post, r)

    def residual_pair(self, va, vb) -> tuple[np.ndarray, np.ndarray]:
        a, b = self._prep(va), self._prep(vb)
        ra = self._residual(a, self._neighbours_excluding_vectors(a, (b,)))
        rb = self._residual(b, self._neighbours_excluding_vectors(b, (a,)))
        return ra, rb

    def score(self, va, vb) -> float:
        ra, rb = self.residual_pair(va, vb)
        return float(unit_rows(ra) @ unit_rows(rb))

    def residual_pairs(self, V, ia, ib) -> tuple[np.ndarray, np.ndarray]:
        self._check_store_rows(V)
        S = self.store
        ia, ib = np.asarray(ia, dtype=int), np.asarray(ib, dtype=int)
        RA = np.empty((len(ia), S.shape[1]))
        RB = np.empty_like(RA)
        for n, (i, j) in enumerate(zip(ia, ib)):
            RA[n] = self._residual(S[i], self._pair_neighbours(i, j))
            RB[n] = self._residual(S[j], self._pair_neighbours(j, i))
        return RA, RB

    def score_pairs(self, V, ia, ib) -> np.ndarray:
        RA, RB = self.residual_pairs(V, ia, ib)
        return np.einsum("ij,ij->i", unit_rows(RA), unit_rows(RB))


class LocalScaledCosine(_StoreNeighbours):
    """Cross-domain similarity local scaling (Conneau et al. 2018), used here
    as a store-relative similarity: 2·cos(a, b) − r(a) − r(b), r(x) = mean
    cosine of x to its k nearest store neighbours. A pair in a dense
    neighbourhood (many same-relation records) must be closer than its
    neighbours to score high; a pair of a relation whose long values spread
    its records apart is not penalised for the spread."""

    def __init__(self, k: int = K_NEIGHBOURS_DEFAULT, pre=(),
                 name: str = "local_scaled_cos") -> None:
        super().__init__(k, pre, name)

    def _density(self, x, nb) -> float:
        return float((self.store[nb] @ x).mean()) if len(nb) else 0.0

    def score(self, va, vb) -> float:
        a, b = self._prep(va), self._prep(vb)
        ra = self._density(a, self._neighbours_excluding_vectors(a, (b,)))
        rb = self._density(b, self._neighbours_excluding_vectors(b, (a,)))
        return float(2.0 * (a @ b) - ra - rb)

    def score_pairs(self, V, ia, ib) -> np.ndarray:
        self._check_store_rows(V)
        S = self.store
        ia, ib = np.asarray(ia, dtype=int), np.asarray(ib, dtype=int)
        out = np.empty(len(ia))
        for n, (i, j) in enumerate(zip(ia, ib)):
            out[n] = (2.0 * float(S[i] @ S[j])
                      - self._density(S[i], self._pair_neighbours(i, j))
                      - self._density(S[j], self._pair_neighbours(j, i)))
        return out


# ── a small logistic regression (numpy; sklearn is not a dependency here) ────
def fit_logistic(X, y, l2: float = 1.0, balanced: bool = True,
                 max_iter: int = 100, tol: float = 1e-10) -> tuple[np.ndarray, float]:
    """L2-penalised logistic regression by Newton's method (penalty on the
    weights, not on the intercept; ``l2`` is the penalty weight on
    0.5·||w||², i.e. 1/C in sklearn's convention). ``balanced`` reweights the
    classes to equal total weight, as the committed probe does."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, p = X.shape
    if set(np.unique(y)) - {0.0, 1.0} or len(np.unique(y)) < 2:
        raise ValueError("fit_logistic needs both classes, labelled 0 and 1")
    sw = np.ones(n)
    if balanced:
        for c in (0.0, 1.0):
            sw[y == c] = n / (2.0 * (y == c).sum())
    Xb = np.hstack([X, np.ones((n, 1))])
    P = np.eye(p + 1) * l2
    P[p, p] = 0.0
    beta = np.zeros(p + 1)

    def loss(b):
        z = Xb @ b
        return float((sw * (np.logaddexp(0.0, z) - y * z)).sum() + 0.5 * b @ P @ b)

    cur = loss(beta)
    for _ in range(max_iter):
        z = Xb @ beta
        mu = 1.0 / (1.0 + np.exp(-z))
        g = Xb.T @ (sw * (mu - y)) + P @ beta
        H = (Xb * (sw * mu * (1.0 - mu))[:, None]).T @ Xb + P + 1e-10 * np.eye(p + 1)
        step = np.linalg.solve(H, g)
        t = 1.0
        while t > 1e-8:                               # backtracking keeps it monotone
            new = loss(beta - t * step)
            if new <= cur:
                break
            t *= 0.5
        beta = beta - t * step
        if cur - new < tol * max(1.0, abs(cur)):
            cur = new
            break
        cur = new
    return beta[:p], float(beta[p])


class EnergyProbe:
    """A probe whose features do not name a coordinate or a relation.

    For the difference d of the two unit vectors (after the linear part of
    ``pre``):

        share_value = ||U d||² / ||d||²     energy inside the value-edit subspace
        share_frame = ||F d||² / ||d||²     energy inside the frame subspace
        log_outside = log ||(I − F − U) d||²   what neither explains

    U is orthogonalised against F, so the three parts add up to ||d||². A
    version pair should have a small ``log_outside`` whatever its frames and
    however long its value; a look-alike differs in subject and keeps it
    large. Three weights and an intercept on standardised features."""

    FEATURES = ("share_value", "share_frame", "log_outside")

    def __init__(self, frame: SubspaceRemoval | None, value: SubspaceRemoval | None,
                 pre=(), name: str = "energy_probe") -> None:
        dim = None
        for s in (frame, value):
            if s is not None and s.rank:
                dim = s.basis.shape[1]
        self.pre = list(pre)
        self.name = name
        fb = frame.basis if frame is not None and frame.rank else None
        vb = value.basis if value is not None and value.rank else None
        union = orthonormal_union(fb, vb) if (fb is not None or vb is not None) \
            else np.zeros((0, dim or 0))
        nf = len(fb) if fb is not None else 0
        self.F = union[:nf]
        self.U = union[nf:]
        self.w = np.zeros(3)
        self.b = 0.0
        self.mu = np.zeros(3)
        self.sd = np.ones(3)
        self.fitted = False

    def features(self, va, vb) -> np.ndarray:
        A, single = _as2d(va)
        B, _ = _as2d(vb)
        D = _difference_chain(self.pre, unit_rows(B) - unit_rows(A))
        n2 = (D ** 2).sum(axis=1)
        ef = ((D @ self.F.T) ** 2).sum(axis=1) if len(self.F) else np.zeros(len(D))
        ev = ((D @ self.U.T) ** 2).sum(axis=1) if len(self.U) else np.zeros(len(D))
        out = np.maximum(n2 - ef - ev, 0.0)
        safe = np.maximum(n2, _EPS)
        X = np.stack([ev / safe, ef / safe, np.log(out + _EPS)], axis=1)
        X[n2 < _EPS] = np.nan                           # identical vectors: no edit
        return X[0] if single else X

    def fit(self, va, vb, y, l2: float = 1.0) -> "EnergyProbe":
        X = self.features(va, vb)
        ok = ~np.isnan(X).any(axis=1)
        X, y = X[ok], np.asarray(y, dtype=np.float64)[ok]
        self.mu = X.mean(axis=0)
        self.sd = np.maximum(X.std(axis=0), 1e-9)
        self.w, self.b = fit_logistic((X - self.mu) / self.sd, y, l2=l2)
        self.fitted = True
        return self

    def _decide(self, X) -> np.ndarray:
        z = ((X - self.mu) / self.sd) @ self.w + self.b
        return np.where(np.isnan(z), -np.inf, z)

    def score(self, va, vb) -> float:
        return float(self._decide(self.features(va, vb)[None, :])[0])

    def score_pairs(self, V, ia, ib) -> np.ndarray:
        V = np.asarray(V, dtype=np.float64)
        return self._decide(self.features(V[np.asarray(ia, int)], V[np.asarray(ib, int)]))


class AbsProfileProbe:
    """The committed probe's feature (logistic on ``|d_hat|``) after a chain
    of transforms, refitted in numpy. With an empty chain it is the committed
    design; with the frame removal in ``pre`` it measures whether removing
    frame directions is enough to repair that design. ``dim`` weights, so it
    stays bound to the relations it was fitted on unless shown otherwise."""

    def __init__(self, pre=(), name: str = "abs_profile_probe") -> None:
        self.pre = list(pre)
        self.name = name
        self.w: np.ndarray | None = None
        self.b = 0.0

    def features(self, va, vb) -> np.ndarray:
        A, single = _as2d(va)
        B, _ = _as2d(vb)
        D = _difference_chain(self.pre, unit_rows(B) - unit_rows(A))
        n = np.linalg.norm(D, axis=1, keepdims=True)
        X = np.abs(D / np.maximum(n, _EPS))
        X[n[:, 0] < _EPS] = np.nan
        return X[0] if single else X

    def fit(self, va, vb, y, l2: float = 1.0) -> "AbsProfileProbe":
        X = self.features(va, vb)
        ok = ~np.isnan(X).any(axis=1)
        self.w, self.b = fit_logistic(X[ok], np.asarray(y, dtype=np.float64)[ok], l2=l2)
        return self

    def _decide(self, X) -> np.ndarray:
        if self.w is None:
            raise RuntimeError("AbsProfileProbe.fit has not been called")
        z = X @ self.w + self.b
        return np.where(np.isnan(z), -np.inf, z)

    def score(self, va, vb) -> float:
        return float(self._decide(self.features(va, vb)[None, :])[0])

    def score_pairs(self, V, ia, ib) -> np.ndarray:
        V = np.asarray(V, dtype=np.float64)
        return self._decide(self.features(V[np.asarray(ia, int)], V[np.asarray(ib, int)]))


class GeoScreenColumn:
    """Adapter exposing one quantity of a ``GeoIdentityScreen`` (committed or
    refitted) under the scorer interface. ``which`` is ``cos_w_margin``,
    ``probe_margin`` or ``score`` (the minimum of the two margins, the
    quantity the gate thresholds; the pair passes at ``tau`` iff both margins
    are at least ``tau``)."""

    def __init__(self, screen, which: str = "score", name: str | None = None) -> None:
        if which not in ("cos_w_margin", "probe_margin", "score"):
            raise ValueError(which)
        self.screen, self.which = screen, which
        self.name = name or f"geo_{which}"

    def score(self, va, vb) -> float:
        mw, mp = self.screen.margins_pair(va, vb)
        return {"cos_w_margin": mw, "probe_margin": mp, "score": min(mw, mp)}[self.which]

    def score_pairs(self, V, ia, ib) -> np.ndarray:
        V = np.asarray(V, dtype=np.float64)
        return np.array([self.score(V[i], V[j]) for i, j in zip(ia, ib)])


# ── label tables ─────────────────────────────────────────────────────────────
def pair_table_from_labels(rows: list[dict], row_of_record: dict | None = None) -> dict:
    """Pair table from record-level construction labels in the shape of the
    generator's ``labels.csv`` (``record_id, role, key_id, relation_id, seen,
    frame_condition, lookalike_of, shares``; ``rows`` in store order unless
    ``row_of_record`` maps ``record_id`` to a row of the vector matrix).

    Pairs: the two versions of every key (``version_same_frame`` /
    ``version_diff_frame``), and every look-alike against EACH version of its
    key, named by the value the look-alike shares (``lookalike_shares_old`` /
    ``lookalike_shares_new`` / ``lookalike_no_value``). ``pair_shares_value``
    marks the look-alike pairs whose two records state the same value — the
    pair a value-driven screen is most likely to accept."""
    pos = row_of_record or {r["record_id"]: i for i, r in enumerate(rows)}
    keys: dict = defaultdict(dict)
    for r in rows:
        if r["role"] in ("old", "new"):
            keys[r["key_id"]][r["role"]] = r
    out = {k: [] for k in ("ia", "ib", "category", "relation", "seen", "key",
                           "paired_with", "pair_shares_value")}

    def add(a, b, cat, rel, seen, key, paired, shares_value):
        out["ia"].append(pos[a["record_id"]])
        out["ib"].append(pos[b["record_id"]])
        out["category"].append(cat)
        out["relation"].append(rel)
        out["seen"].append(str(seen).lower() in ("yes", "true", "1"))
        out["key"].append(key)
        out["paired_with"].append(paired)
        out["pair_shares_value"].append(shares_value)

    for key_id in sorted(keys, key=str):
        v = keys[key_id]
        if set(v) != {"old", "new"}:
            raise ValueError(f"key {key_id!r} does not have exactly one old and one new version")
        cat = {"same": VERSION_SAME, "different": VERSION_DIFF}[v["old"]["frame_condition"]]
        add(v["old"], v["new"], cat, v["old"]["relation_id"], v["old"]["seen"], key_id,
            "version", False)
    for r in rows:
        if r["role"] != "lookalike":
            continue
        shares = r.get("shares") or "none"
        cat = {"old": LOOK_OLD, "new": LOOK_NEW, "none": LOOK_NONE}[shares]
        for role in ("old", "new"):
            add(r, keys[r["lookalike_of"]][role], cat, r["relation_id"], r["seen"],
                r["lookalike_of"], role, shares == role)
    return {k: np.asarray(v) for k, v in out.items()}


# ── measurement ──────────────────────────────────────────────────────────────
def auroc(pos, neg) -> float:
    """P(pos > neg) + 0.5·P(tie); NaN when a side is empty."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    ns = np.sort(neg)
    lo = np.searchsorted(ns, pos, side="left")
    hi = np.searchsorted(ns, pos, side="right")
    return float((lo + (hi - lo) / 2.0).sum() / (len(pos) * len(neg)))


def recall_at_zero_fp(pos, neg) -> float:
    """Share of positives scoring strictly above every negative."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos):
        return float("nan")
    if not len(neg):
        return 1.0
    return float((pos > neg.max()).mean())


def _describe(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    if not len(x):
        return {"n": 0}
    fin = x[np.isfinite(x)]
    q = np.quantile(fin, [0.05, 0.25, 0.5, 0.75, 0.95]) if len(fin) else [float("nan")] * 5
    return {"n": int(len(x)), "n_nonfinite": int(len(x) - len(fin)),
            "mean": float(fin.mean()) if len(fin) else float("nan"),
            "min": float(fin.min()) if len(fin) else float("nan"),
            "q05": float(q[0]), "q25": float(q[1]), "median": float(q[2]),
            "q75": float(q[3]), "q95": float(q[4]),
            "max": float(fin.max()) if len(fin) else float("nan")}


def identity_measurements(V, table: dict, scorers: dict, thresholds: dict | None = None,
                          split_by: tuple = ("seen",)) -> dict:
    """Everything the GPU day's comparison needs, from one matrix and one table.

    ``V``         (N, dim) vectors, one row per record of the store.
    ``table``     dict of equal-length arrays: ``ia``, ``ib`` (rows of V),
                  ``category`` (the five names above; anything else is carried
                  as its own group), optional ``pair_shares_value`` and any
                  column named in ``split_by`` (``seen``, ``relation``, ...).
    ``scorers``   name -> object with ``score_pairs(V, ia, ib)``.
    ``thresholds`` optional name -> fixed threshold; adds the accept counts at
                  that threshold (for the committed screen: 0.0 on ``score``).

    Per scorer: the distribution of the score by category; AUROC and recall at
    zero false positives of each positive category against each negative
    category and against all negatives; the same within each level of every
    ``split_by`` column; and, for look-alikes, the split by whether the two
    records of the pair state the same value."""
    ia = np.asarray(table["ia"], dtype=int)
    ib = np.asarray(table["ib"], dtype=int)
    cat = np.asarray(table["category"]).astype(str)
    cats = sorted(set(cat))
    pos_cats = [c for c in POSITIVE_CATEGORIES if c in cats]
    neg_cats = [c for c in NEGATIVE_CATEGORIES if c in cats]
    is_neg = np.isin(cat, neg_cats)
    is_pos = np.isin(cat, pos_cats)
    shares = (np.asarray(table["pair_shares_value"]).astype(bool)
              if "pair_shares_value" in table else None)

    def block(s: np.ndarray, mask: np.ndarray) -> dict:
        out = {"by_category": {c: _describe(s[mask & (cat == c)]) for c in cats},
               "separation": {}}
        neg_all = s[mask & is_neg]
        groups = {c: mask & (cat == c) for c in pos_cats}
        groups["version_all"] = mask & is_pos
        for pname, pm in groups.items():
            row = {"vs_all_lookalikes": {"auroc": auroc(s[pm], neg_all),
                                         "recall_at_zero_fp": recall_at_zero_fp(s[pm], neg_all),
                                         "n_pos": int(pm.sum()), "n_neg": int(len(neg_all))}}
            for c in neg_cats:
                ng = s[mask & (cat == c)]
                row[f"vs_{c}"] = {"auroc": auroc(s[pm], ng),
                                  "recall_at_zero_fp": recall_at_zero_fp(s[pm], ng),
                                  "n_pos": int(pm.sum()), "n_neg": int(len(ng))}
            if shares is not None:
                for flag, nm in ((True, "vs_lookalike_pairs_same_value"),
                                 (False, "vs_lookalike_pairs_other_value")):
                    ng = s[mask & is_neg & (shares == flag)]
                    row[nm] = {"auroc": auroc(s[pm], ng),
                               "recall_at_zero_fp": recall_at_zero_fp(s[pm], ng),
                               "n_pos": int(pm.sum()), "n_neg": int(len(ng))}
            out["separation"][pname] = row
        return out

    result: dict = {"n_pairs": int(len(ia)),
                    "categories": {c: int((cat == c).sum()) for c in cats},
                    "scorers": {}}
    everything = np.ones(len(ia), dtype=bool)
    for name, sc in scorers.items():
        s = np.asarray(sc.score_pairs(V, ia, ib), dtype=np.float64)
        entry = {"all": block(s, everything), "splits": {}}
        for col in split_by:
            if col not in table:
                continue
            vals = np.asarray(table[col])
            entry["splits"][col] = {str(v): block(s, vals == v) for v in sorted(set(vals.tolist()), key=str)}
        if thresholds and name in thresholds:
            t = float(thresholds[name])
            entry["at_threshold"] = {"threshold": t, "accepted": {
                c: {"n": int((cat == c).sum()), "accepted": int((s[cat == c] >= t).sum())}
                for c in cats}}
        result["scorers"][name] = entry
    return result


def energy_budget(V, table: dict, twins: tuple | None = None, base=()) -> dict:
    """How large the three kinds of change are, in one space: the squared
    distance between the unit vectors (after ``base``) of

        value change    same-frame version pairs             (value only)
        frame change    frame twins                          (frame only)
        subject change  look-alike pairs stating one value   (subject, plus a
                        frame change whenever the look-alike was reworded
                        independently — an upper bound on the subject part)

    plus every category of the table. Squared distance is 2 − 2·cosine, so
    these are the cosines seen from the side that adds up. The candidates
    above can only work where the subject change is not smaller than what
    remains of the value and frame changes after removal; this is the
    measurement that says which regime a store is in."""
    T = unit_rows(apply_chain(base, V))
    ia, ib = np.asarray(table["ia"], dtype=int), np.asarray(table["ib"], dtype=int)
    cat = np.asarray(table["category"]).astype(str)
    d2 = ((T[ia] - T[ib]) ** 2).sum(axis=1)

    def stat(x) -> dict:
        x = np.asarray(x, dtype=np.float64)
        return {"n": int(len(x)), "mean": float(x.mean()) if len(x) else float("nan"),
                "median": float(np.median(x)) if len(x) else float("nan")}

    out = {"by_category": {c: stat(d2[cat == c]) for c in sorted(set(cat))},
           "value_change": stat(d2[cat == VERSION_SAME])}
    if "pair_shares_value" in table:
        sv = np.asarray(table["pair_shares_value"]).astype(bool)
        out["subject_change_upper"] = stat(d2[sv & np.isin(cat, NEGATIVE_CATEGORIES)])
    if twins is not None and len(twins[0]):
        A = unit_rows(apply_chain(base, twins[0]))
        B = unit_rows(apply_chain(base, twins[1]))
        out["frame_change"] = stat(((A - B) ** 2).sum(axis=1))
    return out


def fit_candidates(V_fit, table_fit: dict, twins: tuple | None = None, base=(),
                   k_frame: int = K_FRAME_DEFAULT, k_value: int = K_VALUE_DEFAULT,
                   exclude_relations=()) -> dict:
    """Fit every label-dependent piece on a labelled calibration store.

    ``V_fit`` / ``table_fit`` as for ``identity_measurements`` (the table must
    hold version pairs and look-alike pairs). ``twins`` = (A, B) matrices of
    frame-twin vectors, or None (then no frame subspace is fitted and the
    candidates that need it are built without it). ``base`` is the chain every
    candidate starts from (``abtt_transforms(...)`` of the committed
    whitening, so that a difference from today's whitened cosine is due to the
    candidate alone). ``exclude_relations`` drops those relations' pairs from
    every fit — the relation-disjoint check.

    Returns ``{"frame": SubspaceRemoval|None, "value": SubspaceRemoval,
    "value_only": SubspaceRemoval, "scorers": {name: scorer}}``; the store-relative scorers are NOT included
    because they are fitted on the store being scored (``store_scorers``)."""
    V_fit = np.asarray(V_fit, dtype=np.float64)
    ia = np.asarray(table_fit["ia"], dtype=int)
    ib = np.asarray(table_fit["ib"], dtype=int)
    cat = np.asarray(table_fit["category"]).astype(str)
    keep = np.ones(len(ia), dtype=bool)
    if len(exclude_relations):
        keep &= ~np.isin(np.asarray(table_fit["relation"]).astype(str),
                         [str(r) for r in exclude_relations])
    base = list(base)
    frame = None
    if twins is not None and len(twins[0]):
        frame = fit_frame_subspace(twins[0], twins[1], k_frame, pre=base)
    pre_f = base + ([frame] if frame is not None else [])
    ver = keep & np.isin(cat, POSITIVE_CATEGORIES)
    same = keep & (cat == VERSION_SAME)
    clean = same if same.any() else ver    # value-only edits; all versions if none marked
    # value subspace for use WITHOUT frame removal: same-frame versions only, so
    # that no frame change is learned as if it were a value change
    value_only = fit_value_subspace(V_fit[ia[clean]], V_fit[ib[clean]], k_value, pre=base)
    # value subspace for use AFTER frame removal: every version pair, orthogonal to
    # the frame basis by construction
    value = value_only if frame is None else fit_value_subspace(
        V_fit[ia[ver]], V_fit[ib[ver]], k_value, pre=pre_f)
    neg = keep & np.isin(cat, NEGATIVE_CATEGORIES)
    lab = ver | neg
    y = ver[lab].astype(float)
    scorers: dict = {"value_complement_cos": TransformedCosine(
        base + [value_only], "value_complement_cos")}
    if frame is not None:
        scorers["frame_removed_cos"] = TransformedCosine(pre_f, "frame_removed_cos")
        scorers["frame_value_removed_cos"] = TransformedCosine(
            pre_f + [value], "frame_value_removed_cos")
    if neg.any() and ver.any():
        scorers["energy_probe"] = EnergyProbe(frame, value, pre=base).fit(
            V_fit[ia[lab]], V_fit[ib[lab]], y)
        if frame is not None:
            scorers["abs_probe_after_frame_removal"] = AbsProfileProbe(
                pre=[frame], name="abs_probe_after_frame_removal").fit(
                V_fit[ia[lab]], V_fit[ib[lab]], y)
    return {"frame": frame, "value": value, "value_only": value_only, "scorers": scorers}


def store_scorers(V_store, base=(), fitted: dict | None = None,
                  k: int = K_NEIGHBOURS_DEFAULT) -> dict:
    """The label-free candidates, fitted on the store being scored. With
    ``fitted`` (from ``fit_candidates``) one more is added: local centering
    followed by removal of the value subspace fitted on same-frame versions
    (local centering is itself the frame removal there)."""
    out = {
        "local_centered_cos": LocalCenteredCosine(k, pre=base).fit(V_store),
        "local_scaled_cos": LocalScaledCosine(k, pre=base).fit(V_store),
    }
    if fitted is not None:
        out["local_centered_value_removed_cos"] = LocalCenteredCosine(
            k, pre=base, post=[fitted["value_only"]],
            name="local_centered_value_removed_cos").fit(V_store)
    return out


def measure_store(V_eval, table_eval: dict, V_fit=None, table_fit: dict | None = None,
                  twins: tuple | None = None, geo_screen=None, k_frame: int = K_FRAME_DEFAULT,
                  k_value: int = K_VALUE_DEFAULT, k_neighbours: int = K_NEIGHBOURS_DEFAULT,
                  exclude_relations=(), split_by: tuple = ("seen",)) -> dict:
    """One call for the GPU session.

    Scores the pairs of ``table_eval`` on ``V_eval`` with: raw cosine; the
    committed screen's three quantities when ``geo_screen`` (a
    ``GeoIdentityScreen``) is given, with the accept counts at tau = 0; every
    labelled candidate fitted on (``V_fit``, ``table_fit``, ``twins``); and
    the label-free candidates fitted on ``V_eval`` itself. All candidates
    start from the committed whitening when ``geo_screen`` is given."""
    V_eval = np.asarray(V_eval, dtype=np.float64)
    base = abtt_transforms(geo_screen.abtt_mean, geo_screen.abtt_components) \
        if geo_screen is not None else []
    scorers: dict = {"raw_cos": TransformedCosine([], "raw_cos")}
    thresholds: dict = {}
    if geo_screen is not None:
        scorers["whitened_cos"] = TransformedCosine(base, "whitened_cos")
        for which in ("cos_w_margin", "probe_margin", "score"):
            scorers[f"geo_{which}"] = GeoScreenColumn(geo_screen, which)
            thresholds[f"geo_{which}"] = 0.0
    fitted = None
    if V_fit is not None and table_fit is not None:
        fitted = fit_candidates(V_fit, table_fit, twins=twins, base=base, k_frame=k_frame,
                                k_value=k_value, exclude_relations=exclude_relations)
        scorers.update(fitted["scorers"])
    scorers.update(store_scorers(V_eval, base=base, fitted=fitted, k=k_neighbours))
    out = identity_measurements(V_eval, table_eval, scorers, thresholds=thresholds,
                                split_by=split_by)
    out["energy_budget"] = {"raw": energy_budget(V_eval, table_eval),
                            "after_base": energy_budget(V_eval, table_eval, base=base)}
    if V_fit is not None and table_fit is not None:
        out["energy_budget"]["fit_store_after_base"] = energy_budget(
            V_fit, table_fit, twins=twins, base=base)
    out["config"] = {"k_frame": k_frame, "k_value": k_value, "k_neighbours": k_neighbours,
                     "frame_rank": None if not fitted or fitted["frame"] is None
                     else fitted["frame"].rank,
                     "value_rank": None if not fitted else fitted["value"].rank,
                     "exclude_relations": [str(r) for r in exclude_relations],
                     "base": "committed ABTT whitening" if geo_screen is not None else "none",
                     "n_store": int(V_eval.shape[0])}
    return out

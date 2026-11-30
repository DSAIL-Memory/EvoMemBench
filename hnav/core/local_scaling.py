"""Similarity scores and thresholds computed from a store's own distribution.

A fixed cosine threshold assumes every region of a store is equally dense. It
is not: sentences of one template sit close to each other whatever their
subject, reworded sentences sit lower everywhere, and relations whose value is
a person sit lower than relations whose value is a place. A fixed number then
rejects true version pairs in sparse regions and admits look-alikes in dense
ones. The functions here rescale a similarity by the neighbourhood of the two
records, and derive a threshold from the unlabeled pairwise distribution, so
the same rule yields different numbers on different stores.

Everything is a pure function of a square similarity matrix ``S`` (``S[i, j]``
is the similarity of record i and record j, higher is closer; the diagonal is
ignored) or of a 1-D array of pair scores. numpy only; no benchmark knowledge,
no labels, no gold.

Notation. ``N(a)`` is the set of the other records of the store. ``top_k(a)``
is the multiset of the k largest values of ``s(a, c)`` for c in ``N(a)``. When
the store holds fewer than k other records, the k_eff = min(k, |N(a)|)
available ones are used.

The ``floor`` option. With ``floor=f`` every off-diagonal similarity is
replaced by ``max(s, f)`` before anything else is computed. This is a declared
variant, not an approximation: all scores below are then exactly computable
from the list of pairs with ``s >= f`` alone (a store's pairs below f need not
be known), and every pair below f gets a floored CSLS and a floored local
margin of at most 0. ``floor=None`` uses the similarities as they are.

Scores (all symmetric in a and b unless stated):

``knn_mean_similarity``   r(a) = mean(top_k(a))
``csls``                  2 s(a,b) - r(a) - r(b)       (Conneau et al. 2018)
``local_margin``          combine_{x in (a,b)} [ s(a,b) - mean(top_k(x) without the partner) ]
``row_zscore``            z_a(b) = (s(a,b) - mu_a) / sigma_a     (not symmetric)
``neighbour_rank``        rank_a(b) = #{c != a, b : s(a,c) > s(a,b)}  (not symmetric)
``mutual_rank``           max(rank_a(b), rank_b(a))
``symmetric``             min / mean / max of M and its transpose

Threshold rules (label-free):

``threshold_pair_budget``      the score of the ceil(m N)-th best pair
``threshold_quantile``         the same, stated as a quantile of all pairs
``threshold_neighbour_sigma``  mean_a r(a) + c * std_a r(a)
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

__all__ = [
    "knn_mean_similarity", "knn_mean_from_neighbour_lists", "csls",
    "csls_from_parts", "local_margin", "row_zscore", "neighbour_rank",
    "mutual_rank", "symmetric", "upper_triangle", "threshold_pair_budget",
    "threshold_quantile", "threshold_neighbour_sigma",
]


# ── helpers ──────────────────────────────────────────────────────────────────
def _check_k(k: int) -> int:
    if int(k) != k or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    return int(k)


def _prepare(S, floor: float | None) -> np.ndarray:
    """Validated float64 copy of ``S`` with the optional floor applied to the
    off-diagonal entries. The input is never modified."""
    M = np.array(S, dtype=np.float64, copy=True)
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError(f"S must be a square matrix, got shape {M.shape}")
    if np.isnan(M).any():
        raise ValueError("S contains NaN")
    if floor is not None:
        if math.isnan(float(floor)):
            raise ValueError("floor is NaN")
        d = np.diag(M).copy()
        np.maximum(M, float(floor), out=M)
        np.fill_diagonal(M, d)
    return M


def _others_sorted(M: np.ndarray) -> np.ndarray:
    """(N, N-1) array: each row's similarities to the OTHER records, sorted
    in descending order."""
    n = M.shape[0]
    mask = ~np.eye(n, dtype=bool)
    others = M[mask].reshape(n, n - 1)
    return -np.sort(-others, axis=1)


def _empty_value(floor: float | None) -> float:
    """Neighbourhood mean of a record with no neighbour at all: the floor when
    one is declared (every unknown similarity is the floor), else 0."""
    return 0.0 if floor is None else float(floor)


# ── neighbourhood mean and CSLS ──────────────────────────────────────────────
def knn_mean_similarity(S, k: int = 10, floor: float | None = None) -> np.ndarray:
    """r(a) = (1 / k_eff) * sum(top_k(a)),  k_eff = min(k, N - 1).

    The mean similarity of each record to its k nearest other records. In a
    store of one record there is no neighbour and r is ``floor`` (or 0)."""
    k = _check_k(k)
    M = _prepare(S, floor)
    n = M.shape[0]
    if n < 2:
        return np.full(n, _empty_value(floor))
    srt = _others_sorted(M)
    return srt[:, :min(k, n - 1)].mean(axis=1)


def knn_mean_from_neighbour_lists(neighbour_sims: Sequence[Sequence[float]],
                                  k: int, floor: float,
                                  n_records: int | None = None) -> np.ndarray:
    """r(a) under ``floor`` when only the similarities at or above the floor
    are known.

    ``neighbour_sims[a]`` holds the known similarities of record a (those
    >= floor, any order). Missing neighbours are the floor by definition:

        r(a) = ( sum(top_min(k_eff, d)) + (k_eff - min(k_eff, d)) * floor ) / k_eff

    with d = len(neighbour_sims[a]) and k_eff = min(k, n_records - 1). Equal
    to ``knn_mean_similarity(S, k, floor)`` on the full matrix. Without a
    floor the unfloored r(a) is NOT recoverable from a truncated list; the
    floored value is an upper bound on it."""
    k = _check_k(k)
    n = len(neighbour_sims) if n_records is None else int(n_records)
    k_eff = min(k, n - 1)
    out = np.empty(len(neighbour_sims))
    for i, sims in enumerate(neighbour_sims):
        if k_eff < 1:
            out[i] = float(floor)
            continue
        v = np.sort(np.asarray(sims, dtype=np.float64))[::-1][:k_eff]
        if len(v) and v.min() < floor:
            raise ValueError("a listed similarity lies below the floor")
        out[i] = (v.sum() + (k_eff - len(v)) * float(floor)) / k_eff
    return out


def csls_from_parts(s, r_a, r_b):
    """CSLS(a, b) = 2 s(a, b) - r(a) - r(b), from already computed parts."""
    return 2.0 * np.asarray(s, dtype=np.float64) - r_a - r_b


def csls(S, k: int = 10, floor: float | None = None) -> np.ndarray:
    """Cross-domain similarity local scaling, one store against itself.

        CSLS(a, b) = 2 s(a, b) - r(a) - r(b),   r = knn_mean_similarity(S, k)

    A pair inside a dense neighbourhood (both r large) is penalised; a pair
    whose members have no other close neighbour is lifted. As in the original,
    the partner b is one of a's neighbours and counts in r(a); use
    :func:`local_margin` for the leave-the-partner-out form.

    Properties: adding a constant to every similarity leaves CSLS unchanged;
    multiplying every similarity by c > 0 multiplies CSLS by c. The diagonal
    of the result is not meaningful."""
    M = _prepare(S, floor)
    r = knn_mean_similarity(M, k)
    if M.shape[0] < 2:
        r = np.full(M.shape[0], _empty_value(floor))
    return 2.0 * M - r[:, None] - r[None, :]


# ── leave-the-partner-out margin ─────────────────────────────────────────────
def _directed_margin(M: np.ndarray, k: int, floor: float | None) -> np.ndarray:
    n = M.shape[0]
    if n < 3:
        return M - _empty_value(floor)
    srt = _others_sorted(M)                       # (n, n-1) descending
    k_eff = min(k, n - 2)                         # others, partner removed
    top_k = srt[:, :k_eff].sum(axis=1)[:, None]   # sum of the k_eff largest
    top_k1 = srt[:, :k_eff + 1].sum(axis=1)[:, None]
    kth = srt[:, k_eff - 1][:, None]
    # partner among the k_eff largest (by value; ties do not change the sum):
    # drop it and take one more; otherwise the k_eff largest are all others.
    in_top = M >= kth
    mean_others = np.where(in_top, top_k1 - M, top_k) / k_eff
    return M - mean_others


def local_margin(S, k: int = 10, floor: float | None = None,
                 combine: str = "min") -> np.ndarray:
    """How far a pair stands above each member's OTHER neighbours.

        m_a(b)  = s(a, b) - mean( top_k of { s(a, c) : c != a, c != b } )
        margin  = combine( m_a(b), m_b(a) ),   combine in {min, mean, max}

    k_eff = min(k, N - 2). A version pair inside a template cluster keeps the
    same margin whether the cluster sits at 0.88 or at 0.82, which is the
    property a fixed cosine threshold lacks. With ``combine="mean"`` and the
    partner counted back in, this is CSLS up to a factor. In a store of two
    records there is no other neighbour and the margin is s - floor (or s).

    Invariant to adding a constant to every similarity."""
    k = _check_k(k)
    M = _prepare(S, floor)
    return symmetric(_directed_margin(M, k, floor), combine)


# ── per-record standardisation ───────────────────────────────────────────────
def row_zscore(S, k: int | None = None, floor: float | None = None,
               sigma_min: float = 1e-3) -> np.ndarray:
    """z_a(b) = ( s(a, b) - mu_a ) / max(sigma_a, sigma_min).

    mu_a and sigma_a (population standard deviation) are taken over the
    similarities of a to all other records (``k=None``) or to its k nearest
    other records. NOT symmetric: row a standardises by a's neighbourhood;
    pass the result to :func:`symmetric`. With ``k=None`` each row is
    invariant to an affine map s -> c s + d (c > 0) of that row as long as
    sigma_a stays above ``sigma_min``."""
    M = _prepare(S, floor)
    n = M.shape[0]
    if n < 2:
        return np.zeros_like(M)
    srt = _others_sorted(M)
    if k is not None:
        srt = srt[:, :min(_check_k(k), n - 1)]
    mu = srt.mean(axis=1)[:, None]
    sd = np.maximum(srt.std(axis=1), float(sigma_min))[:, None]
    return (M - mu) / sd


def neighbour_rank(S, floor: float | None = None) -> np.ndarray:
    """rank_a(b) = #{ c != a, c != b : s(a, c) > s(a, b) }   (0 = nearest).

    Strict inequality: tied neighbours share the better rank. Depends only on
    the order of each row, so it is invariant to any strictly increasing map
    of the similarities. NOT symmetric; see :func:`mutual_rank`. With a floor,
    every pair below it ties at the floor and has rank equal to the number of
    a's neighbours above the floor."""
    M = _prepare(S, floor)
    n = M.shape[0]
    if n < 2:
        return np.zeros_like(M, dtype=np.int64)
    srt_asc = np.sort(M + np.where(np.eye(n, dtype=bool), -np.inf, 0.0), axis=1)
    # number of row entries (self excluded: it is -inf) strictly greater
    rank = np.empty((n, n), dtype=np.int64)
    for i in range(n):
        rank[i] = n - np.searchsorted(srt_asc[i], M[i], side="right")
    np.fill_diagonal(rank, 0)
    return rank


def mutual_rank(S, floor: float | None = None) -> np.ndarray:
    """max( rank_a(b), rank_b(a) ). 0 means mutual nearest neighbours. A pair
    of look-alikes in a dense cluster has many closer neighbours on at least
    one side; the two versions of one key usually do not."""
    r = neighbour_rank(S, floor)
    return np.maximum(r, r.T)


def symmetric(M, how: str = "min") -> np.ndarray:
    """Symmetric combination of a directed score: min / mean / max of M[a, b]
    and M[b, a]. ``min`` asks both records to agree and is the strict choice."""
    M = np.asarray(M, dtype=np.float64)
    if how == "min":
        return np.minimum(M, M.T)
    if how == "max":
        return np.maximum(M, M.T)
    if how == "mean":
        return 0.5 * (M + M.T)
    raise ValueError(f"unknown combination {how!r}; use min, mean or max")


# ── store-level threshold rules ──────────────────────────────────────────────
def upper_triangle(M) -> np.ndarray:
    """The N (N - 1) / 2 unordered pair scores of a symmetric matrix."""
    M = np.asarray(M)
    i, j = np.triu_indices(M.shape[0], k=1)
    return M[i, j]


def threshold_pair_budget(pair_scores, n_records: int,
                          pairs_per_record: float) -> float:
    """The score of the n-th best pair, n = ceil(pairs_per_record * n_records).

    A store of N records has ~N^2 / 2 pairs but at most a few version pairs
    per record, so the rule is stated as a budget per record, not as a
    fraction of pairs: ``score >= threshold`` admits n pairs (more only on
    ties). The same budget gives a lower number on a store whose similarities
    are lower throughout. ``pair_scores`` may be only the top part of the
    distribution (for instance the pairs above a floor); the function refuses
    when it holds fewer than n scores, because the answer would then lie in
    the part that was not given."""
    if not (pairs_per_record > 0) or n_records < 2:
        raise ValueError("need pairs_per_record > 0 and n_records >= 2")
    v = np.asarray(pair_scores, dtype=np.float64).ravel()
    if np.isnan(v).any():
        raise ValueError("pair_scores contains NaN")
    n = int(math.ceil(pairs_per_record * n_records - 1e-9))
    n = min(max(n, 1), n_records * (n_records - 1) // 2)
    if n > len(v):
        raise ValueError(f"budget asks for the {n}-th best pair but only "
                         f"{len(v)} pair scores were given")
    return float(np.partition(v, len(v) - n)[len(v) - n])


def threshold_quantile(pair_scores, q: float, n_records: int) -> float:
    """The upper-quantile rule: the score below which a fraction q of ALL
    N (N - 1) / 2 pairs of the store lie, i.e. the n-th best pair with
    n = ceil((1 - q) * N (N - 1) / 2). ``pair_scores`` may be the top part
    only, as in :func:`threshold_pair_budget`."""
    if not 0.0 < q < 1.0:
        raise ValueError("q must lie strictly between 0 and 1")
    total = n_records * (n_records - 1) / 2.0
    return threshold_pair_budget(pair_scores, n_records,
                                 (1.0 - q) * total / n_records)


def threshold_neighbour_sigma(S, k: int = 10, c: float = 1.0,
                              floor: float | None = None) -> float:
    """mean_a r(a) + c * std_a r(a), r = knn_mean_similarity(S, k, floor).

    c population standard deviations above the store's mean neighbourhood
    similarity: a pair must be closer than records of this store typically
    are to their k nearest neighbours. Shifting every similarity by d shifts
    the threshold by d; scaling by g > 0 scales it by g."""
    r = knn_mean_similarity(S, k, floor)
    return float(r.mean() + c * r.std())

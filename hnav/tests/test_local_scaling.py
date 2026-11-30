"""Closed-form checks for hnav/core/local_scaling.py.

Every expected number is derived by hand in the test or recomputed by a
brute-force loop written here, never taken from the module under test.
"""
from __future__ import annotations

import ast
import math
import pathlib

import numpy as np
import pytest

from hnav.core import local_scaling as ls


# ── constructions ────────────────────────────────────────────────────────────
def equicorrelated(m: int, rho: float, dim_offset: int, dim: int) -> np.ndarray:
    """m unit vectors with pairwise cosine exactly rho:
    v_i = sqrt(rho) u + sqrt(1 - rho) e_i, on axes private to this cluster."""
    V = np.zeros((m, dim))
    V[:, dim_offset] = math.sqrt(rho)
    for i in range(m):
        V[i, dim_offset + 1 + i] = math.sqrt(1.0 - rho)
    return V


def planted_store():
    """A dense cluster of 6 look-alikes (pairwise cosine 0.95) and one
    isolated version pair (cosine 0.90), mutually orthogonal otherwise."""
    dim = 20
    dense = equicorrelated(6, 0.95, 0, dim)          # records 0..5
    pair = equicorrelated(2, 0.90, 10, dim)          # records 6, 7
    V = np.vstack([dense, pair])
    return V @ V.T


def brute_r(S, k):
    n = len(S)
    out = []
    for i in range(n):
        others = sorted((S[i][j] for j in range(n) if j != i), reverse=True)
        top = others[:k]
        out.append(sum(top) / len(top))
    return np.array(out)


def brute_margin_directed(S, k, a, b):
    n = len(S)
    others = sorted((S[a][c] for c in range(n) if c not in (a, b)), reverse=True)
    top = others[:k]
    return S[a][b] - sum(top) / len(top)


def brute_rank(S, a, b):
    return sum(1 for c in range(len(S)) if c not in (a, b) and S[a][c] > S[a][b])


def random_cosines(n, dim, seed):
    rng = np.random.default_rng(seed)
    V = rng.normal(size=(n, dim))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    return V @ V.T


# ── orthonormal store ────────────────────────────────────────────────────────
def test_orthonormal_store_has_zero_everything():
    S = np.eye(7)
    assert np.allclose(ls.knn_mean_similarity(S, 3), 0.0)
    C = ls.csls(S, 3)
    off = ~np.eye(7, dtype=bool)
    assert np.allclose(C[off], 0.0)
    assert np.allclose(ls.local_margin(S, 3)[off], 0.0)
    assert (ls.mutual_rank(S)[off] == 0).all()        # all tied: best rank
    assert ls.threshold_neighbour_sigma(S, 3, c=2.0) == pytest.approx(0.0)


# ── the planted case: raw cosine misorders, the scaled scores do not ─────────
def test_planted_dense_cluster_and_sparse_pair():
    S = planted_store()
    assert S[0, 1] == pytest.approx(0.95) and S[6, 7] == pytest.approx(0.90)
    assert S[0, 6] == pytest.approx(0.0)
    assert S[0, 1] > S[6, 7]                          # raw cosine: wrong order

    k = 2
    r = ls.knn_mean_similarity(S, k)
    assert np.allclose(r[:6], 0.95)                   # two neighbours at 0.95
    assert np.allclose(r[6:], (0.90 + 0.0) / 2)       # partner and nothing else
    C = ls.csls(S, k)
    assert C[0, 1] == pytest.approx(2 * 0.95 - 0.95 - 0.95)       # 0
    assert C[6, 7] == pytest.approx(2 * 0.90 - 0.45 - 0.45)       # 0.9
    assert C[6, 7] > C[0, 1]

    Mg = ls.local_margin(S, k)
    assert Mg[0, 1] == pytest.approx(0.95 - 0.95)     # others still at 0.95
    assert Mg[6, 7] == pytest.approx(0.90 - 0.0)
    assert Mg[6, 7] > Mg[0, 1]

    R = ls.mutual_rank(S)
    assert R[6, 7] == 0 and R[0, 1] == 0              # ties share the best rank
    Z = ls.symmetric(ls.row_zscore(S), "min")
    # row 6: one neighbour at 0.9, six at 0 -> mu = 0.9/7, var = 0.81*6/49
    mu, sd = 0.9 / 7, math.sqrt(0.81 * 6 / 49)
    assert Z[6, 7] == pytest.approx((0.9 - mu) / sd)
    # row 0: five at 0.95, two at 0 -> mu = 4.75/7
    mu0 = 4.75 / 7
    sd0 = math.sqrt((5 * (0.95 - mu0) ** 2 + 2 * mu0 ** 2) / 7)
    assert Z[0, 1] == pytest.approx((0.95 - mu0) / sd0)
    assert Z[6, 7] > Z[0, 1]


def test_same_contrast_at_two_base_levels_gives_the_same_margin():
    """A version pair 0.09 above its template cluster scores the same whether
    the cluster sits at 0.88 (place-valued) or 0.82 (person-valued); raw
    cosine separates the two by 0.06 and a fixed threshold between them keeps
    one and drops the other."""
    def cluster(base, pair):
        n = 8
        S = np.full((n, n), base)
        S[0, 1] = S[1, 0] = pair
        np.fill_diagonal(S, 1.0)
        return S
    hi, lo = cluster(0.88, 0.97), cluster(0.82, 0.91)
    k = 5
    for fn in (lambda S: ls.csls(S, k), lambda S: ls.local_margin(S, k)):
        assert fn(hi)[0, 1] == pytest.approx(fn(lo)[0, 1])
        assert fn(hi)[2, 3] == pytest.approx(fn(lo)[2, 3])
        assert fn(hi)[0, 1] > fn(hi)[2, 3]
    # closed forms: r(0) = (pair + 4 base)/5 ; r(2) = base
    assert ls.csls(hi, k)[0, 1] == pytest.approx(2 * 0.97 - 2 * (0.97 + 4 * 0.88) / 5)
    assert ls.csls(hi, k)[2, 3] == pytest.approx(0.0)
    assert ls.local_margin(hi, k)[0, 1] == pytest.approx(0.09)
    # look-alike pair (0, 2): record 0 has its partner above -> negative side
    assert ls.local_margin(hi, k)[0, 2] == pytest.approx(0.88 - (0.97 + 4 * 0.88) / 5)
    assert ls.mutual_rank(hi)[0, 1] == 0 and ls.mutual_rank(hi)[0, 2] == 1


# ── against brute force on random stores ─────────────────────────────────────
@pytest.mark.parametrize("n,k,seed", [(9, 3, 0), (12, 5, 1), (5, 1, 2), (6, 10, 3)])
def test_matches_brute_force(n, k, seed):
    S = random_cosines(n, 6, seed)
    r = ls.knn_mean_similarity(S, k)
    assert np.allclose(r, brute_r(S, k))
    C = ls.csls(S, k)
    Md = ls.local_margin(S, k, combine="min")
    Mm = ls.local_margin(S, k, combine="mean")
    R = ls.neighbour_rank(S)
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            assert C[a, b] == pytest.approx(2 * S[a, b] - r[a] - r[b])
            ma = brute_margin_directed(S, k, a, b)
            mb = brute_margin_directed(S, k, b, a)
            assert Md[a, b] == pytest.approx(min(ma, mb))
            assert Mm[a, b] == pytest.approx((ma + mb) / 2)
            assert R[a, b] == brute_rank(S, a, b)
    assert np.array_equal(ls.mutual_rank(S), np.maximum(R, R.T))


def test_k_larger_than_the_store_uses_all_neighbours():
    S = random_cosines(4, 5, 7)
    off = S[~np.eye(4, dtype=bool)].reshape(4, 3)
    assert np.allclose(ls.knn_mean_similarity(S, 50), off.mean(axis=1))
    assert np.allclose(ls.knn_mean_similarity(S, 50), ls.knn_mean_similarity(S, 3))
    assert np.allclose(ls.local_margin(S, 50), ls.local_margin(S, 2))
    assert np.allclose(ls.row_zscore(S, k=50), ls.row_zscore(S, k=None))


def test_degenerate_store_sizes():
    one = np.array([[1.0]])
    assert ls.knn_mean_similarity(one, 3).tolist() == [0.0]
    assert ls.knn_mean_similarity(one, 3, floor=0.8).tolist() == [0.8]
    two = np.array([[1.0, 0.6], [0.6, 1.0]])
    assert np.allclose(ls.knn_mean_similarity(two, 3), 0.6)
    assert ls.csls(two, 3)[0, 1] == pytest.approx(0.0)
    assert ls.local_margin(two, 3)[0, 1] == pytest.approx(0.6)      # no others
    assert ls.local_margin(two, 3, floor=0.5)[0, 1] == pytest.approx(0.1)
    assert ls.mutual_rank(two)[0, 1] == 0


# ── invariances ──────────────────────────────────────────────────────────────
def test_invariances():
    S = random_cosines(10, 6, 11)
    off = ~np.eye(10, dtype=bool)
    k = 4
    # shift: CSLS and margin unchanged; scale: multiplied
    assert np.allclose(ls.csls(S + 0.3, k)[off], ls.csls(S, k)[off])
    assert np.allclose(ls.local_margin(S - 0.2, k)[off], ls.local_margin(S, k)[off])
    assert np.allclose(ls.csls(2.5 * S, k)[off], 2.5 * ls.csls(S, k)[off])
    # z-score: affine-invariant
    assert np.allclose(ls.row_zscore(3.0 * S + 0.4)[off], ls.row_zscore(S)[off])
    # rank: invariant to any strictly increasing map
    assert np.array_equal(ls.neighbour_rank(np.exp(5 * S))[off],
                          ls.neighbour_rank(S)[off])
    # permutation equivariance
    p = np.random.default_rng(0).permutation(10)
    Sp = S[np.ix_(p, p)]
    assert np.allclose(ls.csls(Sp, k), ls.csls(S, k)[np.ix_(p, p)])
    assert np.allclose(ls.local_margin(Sp, k), ls.local_margin(S, k)[np.ix_(p, p)])
    # symmetry of the symmetric scores
    for M in (ls.csls(S, k), ls.local_margin(S, k), ls.mutual_rank(S)):
        assert np.allclose(M, M.T)
    # the threshold rule moves with the store
    t = ls.threshold_neighbour_sigma(S, k, c=1.5)
    assert ls.threshold_neighbour_sigma(S - 0.07, k, c=1.5) == pytest.approx(t - 0.07)
    assert ls.threshold_neighbour_sigma(0.5 * S, k, c=1.5) == pytest.approx(0.5 * t)


def test_input_is_not_modified_and_bad_input_is_refused():
    S = random_cosines(6, 4, 5)
    keep = S.copy()
    ls.csls(S, 2, floor=0.5); ls.local_margin(S, 2, floor=0.5)
    ls.neighbour_rank(S, floor=0.5); ls.row_zscore(S, 2, floor=0.5)
    assert np.array_equal(S, keep)
    with pytest.raises(ValueError):
        ls.csls(np.zeros((3, 4)), 2)
    with pytest.raises(ValueError):
        ls.knn_mean_similarity(S, 0)
    bad = S.copy(); bad[0, 1] = np.nan
    with pytest.raises(ValueError):
        ls.csls(bad, 2)
    with pytest.raises(ValueError):
        ls.symmetric(S, "median")


# ── the floor variant ────────────────────────────────────────────────────────
def test_floor_makes_scores_computable_from_the_truncated_pair_list():
    S = random_cosines(30, 4, 21)       # low dimension: many pairs above 0.5
    f, k, n = 0.5, 3, 30
    lists = [[S[a, b] for b in range(n) if b != a and S[a, b] >= f]
             for a in range(n)]
    assert min(len(x) for x in lists) < k < max(len(x) for x in lists)
    r_trunc = ls.knn_mean_from_neighbour_lists(lists, k, f, n_records=n)
    r_full = ls.knn_mean_similarity(S, k, floor=f)
    assert np.allclose(r_trunc, r_full)
    # the floored r is an upper bound on the unfloored r, strict somewhere
    r_true = ls.knn_mean_similarity(S, k)
    assert (r_full >= r_true - 1e-12).all() and (r_full > r_true + 1e-9).any()
    # every pair below the floor has floored CSLS and floored margin <= 0
    C, Mg = ls.csls(S, k, floor=f), ls.local_margin(S, k, floor=f)
    below = (S < f) & ~np.eye(n, dtype=bool)
    assert below.any()
    assert (C[below] <= 1e-12).all() and (Mg[below] <= 1e-12).all()
    # and a below-floor pair's rank is its record's count of known neighbours
    R = ls.neighbour_rank(S, floor=f)
    a, b = np.argwhere(below)[0]
    assert R[a, b] == len(lists[a])
    with pytest.raises(ValueError):
        ls.knn_mean_from_neighbour_lists([[0.4]], 2, 0.5, n_records=5)


def test_neighbour_lists_closed_form():
    # one known neighbour at 0.9, k = 4, floor 0.8 -> (0.9 + 3 * 0.8) / 4
    r = ls.knn_mean_from_neighbour_lists([[0.9], [], [0.95, 0.85, 0.9, 0.99, 0.81]],
                                         4, 0.8, n_records=100)
    assert r[0] == pytest.approx((0.9 + 3 * 0.8) / 4)
    assert r[1] == pytest.approx(0.8)
    assert r[2] == pytest.approx((0.99 + 0.95 + 0.9 + 0.85) / 4)
    # k capped by the store: 3 records -> k_eff = 2
    r = ls.knn_mean_from_neighbour_lists([[0.9]], 4, 0.8, n_records=3)
    assert r[0] == pytest.approx((0.9 + 0.8) / 2)


# ── threshold rules ──────────────────────────────────────────────────────────
def test_pair_budget_rule():
    scores = np.array([0.99, 0.97, 0.95, 0.93, 0.91, 0.5, 0.4, 0.3, 0.2, 0.1])
    # 5 records -> 10 pairs; budget 0.6 per record -> 3 pairs -> third best
    assert ls.threshold_pair_budget(scores, 5, 0.6) == 0.95
    assert (scores >= 0.95).sum() == 3
    assert ls.threshold_pair_budget(scores, 5, 0.2) == 0.99
    # the same budget on a uniformly lower store gives a lower number
    assert ls.threshold_pair_budget(scores - 0.08, 5, 0.6) == pytest.approx(0.87)
    # top part only is enough, as long as it reaches the budget
    assert ls.threshold_pair_budget(scores[:4], 5, 0.6) == 0.95
    with pytest.raises(ValueError):
        ls.threshold_pair_budget(scores[:2], 5, 0.6)
    # budget beyond the number of pairs is capped at all pairs
    assert ls.threshold_pair_budget(scores, 5, 100.0) == 0.1
    # quantile form: q = 0.7 of 10 pairs below -> 3 above
    assert ls.threshold_quantile(scores, 0.7, 5) == 0.95
    with pytest.raises(ValueError):
        ls.threshold_quantile(scores, 1.0, 5)


def test_budget_rule_on_a_matrix_and_sigma_rule_closed_form():
    S = planted_store()
    pairs = ls.upper_triangle(S)
    assert len(pairs) == 8 * 7 // 2
    # 15 pairs at 0.95, one at 0.90, the rest 0: budget 2/record = 16 pairs
    assert ls.threshold_pair_budget(pairs, 8, 2.0) == pytest.approx(0.90)
    assert ls.threshold_pair_budget(pairs, 8, 15 / 8) == pytest.approx(0.95)
    # sigma rule, k = 1: r = 0.95 x6, 0.90 x2
    r = np.array([0.95] * 6 + [0.90] * 2)
    assert ls.threshold_neighbour_sigma(S, 1, c=1.0) == pytest.approx(r.mean() + r.std())


# ── layering ─────────────────────────────────────────────────────────────────
def test_module_imports_numpy_and_stdlib_only():
    src = pathlib.Path(ls.__file__).read_text(encoding="utf-8")
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add((node.module or "").split(".")[0])
    assert mods <= {"__future__", "math", "typing", "numpy"}, mods

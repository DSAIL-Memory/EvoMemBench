"""Pair-isolation measures: every value against a hand computation or an
independent implementation (the dense ``local_scaling`` functions), plus the
case the module cannot solve, stated as a test."""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import pytest

from hnav.core import local_scaling as ls
from hnav.core import pair_isolation as iso
from hnav.core.supersession import plan_deletions

# 0 - 1 is the pair under study; 2 is a third record near 0; 3 and 4 near 1
EDGES = [(0, 1, 0.95), (0, 2, 0.90), (1, 3, 0.85), (1, 4, 0.80), (2, 3, 0.82)]


def _t(edges=EDGES, n=6):
    return iso.neighbour_table(n, edges)


def _dense(S):
    n = len(S)
    return iso.neighbour_table(n, [(i, j, float(S[i, j]))
                                   for i in range(n) for j in range(i + 1, n)])


def _random_similarity(seed, n=9):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X @ X.T


def test_module_is_pure_python_and_core_clean():
    src = Path(iso.__file__).read_text(encoding="utf-8")
    assert "import numpy" not in src and "hnav.stage" not in src
    assert "hnav.labeling" not in src and "hnav.adapters" not in src


def test_neighbour_table_is_symmetric_and_keeps_the_best_duplicate():
    t = iso.neighbour_table(3, [(0, 1, 0.5), (1, 0, 0.7), (0, 1, 0.6), (1, 2, 0.4)])
    assert t == {0: {1: 0.7}, 1: {0: 0.7, 2: 0.4}, 2: {1: 0.4}}
    for bad in ([(0, 0, 0.5)], [(0, 3, 0.5)], [(0, 1, float("nan"))]):
        with pytest.raises(ValueError):
            iso.neighbour_table(3, bad)
    with pytest.raises(KeyError):
        iso.runner_up_gap(t, 0, 2)


def test_runner_up_gap_by_hand():
    t = _t()
    # k = 1: record 0's best other is 0.90, record 1's is 0.85
    assert iso.runner_up_gap(t, 0, 1) == pytest.approx(min(0.95 - 0.90, 0.95 - 0.85))
    assert iso.runner_up_gap(t, 1, 0) == iso.runner_up_gap(t, 0, 1)
    # k = 2 without a floor: record 0 has ONE other neighbour, its mean is 0.90
    assert iso.runner_up_gap(t, 0, 1, 2) == pytest.approx(0.95 - 0.90)
    # k = 2 with floor 0.80: record 0 -> mean(0.90, 0.80) = 0.85,
    # record 1 -> mean(0.85, 0.80) = 0.825
    assert iso.runner_up_gap(t, 0, 1, 2, floor=0.80) == pytest.approx(0.95 - 0.85)
    # the pair may be scored elsewhere
    assert iso.runner_up_gap(t, 0, 1, s=1.0) == pytest.approx(1.0 - 0.90)
    with pytest.raises(ValueError):
        iso.runner_up_gap(t, 0, 1, 0)
    with pytest.raises(ValueError):          # 0.80 listed, floor above it
        iso.runner_up_gap(t, 0, 1, 2, floor=0.84)


def test_an_isolated_pair_has_nothing_to_compete_with():
    t = iso.neighbour_table(2, [(0, 1, 0.93)])
    assert iso.runner_up_gap(t, 0, 1) == math.inf
    assert iso.runner_up_gap(t, 0, 1, 3, floor=0.80) == pytest.approx(0.13)
    assert iso.runner_up_ratio(t, 0, 1, base=0.80) == math.inf
    assert iso.crowd_count(t, 0, 1, 0.5) == 0
    assert iso.shared_neighbours(t, 0, 1) == (0, 0, 0)
    assert iso.neighbour_jaccard(t, 0, 1) == 0.0
    assert iso.profile_gap(t, 0, 1) is None


@pytest.mark.parametrize("k", [1, 2, 3, 5])
def test_runner_up_gap_equals_the_dense_local_margin(k):
    # independent implementation: local_scaling.local_margin on the matrix
    S = _random_similarity(3)
    t = _dense(S)
    want = ls.local_margin(S, k=k, combine="min")
    for i in range(len(S)):
        for j in range(i + 1, len(S)):
            assert iso.runner_up_gap(t, i, j, k) == pytest.approx(want[i, j])


def test_floored_gap_equals_the_dense_floored_margin_from_the_truncated_table():
    S = _random_similarity(5)
    f = 0.1
    n = len(S)
    kept = iso.neighbour_table(n, [(i, j, float(S[i, j])) for i in range(n)
                                   for j in range(i + 1, n) if S[i, j] >= f])
    want = ls.local_margin(S, k=3, floor=f, combine="min")
    pairs = [(i, j) for i in kept for j in kept[i] if i < j]
    assert len(pairs) >= 5 and len(pairs) < n * (n - 1) // 2     # truly truncated
    for i, j in pairs:
        assert iso.runner_up_gap(kept, i, j, 3, floor=f) == pytest.approx(want[i, j])


def test_gap_is_shift_invariant_and_ratio_is_scale_invariant():
    S = _random_similarity(8)
    t, shifted = _dense(S), _dense(S + 0.37)
    scaled = _dense(2.5 * S)
    for i, j in ((0, 1), (2, 7), (3, 4)):
        assert iso.runner_up_gap(shifted, i, j, 2) == pytest.approx(
            iso.runner_up_gap(t, i, j, 2))
        # base 0 scales with the similarities, so the ratio does not move
        r = iso.runner_up_ratio(t, i, j, 2, base=-5.0)
        assert iso.runner_up_ratio(_dense(S * 2.5), i, j, 2, base=-12.5) == pytest.approx(r)
    assert scaled[0][1] == pytest.approx(2.5 * t[0][1])


def test_runner_up_ratio_by_hand():
    t = _t()
    # base 0.80: record 0 -> (0.95 - 0.80) / (0.90 - 0.80) = 1.5,
    # record 1 -> 0.15 / 0.05 = 3; min = 1.5
    assert iso.runner_up_ratio(t, 0, 1, base=0.80) == pytest.approx(1.5)
    # k = 2: record 0 -> 0.15 / (0.85 - 0.80) = 3, record 1 -> 0.15 / 0.025 = 6
    assert iso.runner_up_ratio(t, 0, 1, 2, base=0.80) == pytest.approx(3.0)


def test_crowd_count_by_hand_and_against_the_gap():
    t = _t()
    assert iso.crowd_count(t, 0, 1, 0.0) == 0
    assert iso.crowd_count(t, 0, 1, 0.05) == 1          # 0.90 >= 0.95 - 0.05
    assert iso.crowd_count(t, 0, 1, 0.15) == 2          # record 1: 0.85 and 0.80
    with pytest.raises(ValueError):
        iso.crowd_count(t, 0, 1, -0.1)
    # no third record within the band  <=>  the k = 1 gap exceeds the band
    S = _random_similarity(11)
    d = _dense(S)
    for i in range(len(S)):
        for j in range(i + 1, len(S)):
            for band in (0.0, 0.1, 0.3):
                assert (iso.crowd_count(d, i, j, band) == 0) == (
                    iso.runner_up_gap(d, i, j) > band)


def test_shared_neighbours_by_hand_with_k_and_min_score():
    #      0 and 1 share 2 and 3; 0 alone has 4; 1 alone has 5
    e = [(0, 1, 0.99), (0, 2, 0.9), (1, 2, 0.8), (0, 3, 0.7), (1, 3, 0.95),
         (0, 4, 0.6), (1, 5, 0.5)]
    t = iso.neighbour_table(6, e)
    assert iso.shared_neighbours(t, 0, 1) == (2, 1, 1)
    assert iso.neighbour_jaccard(t, 0, 1) == pytest.approx(2 / 4)
    # the single nearest other neighbour: 2 for record 0, 3 for record 1
    assert iso.shared_neighbours(t, 0, 1, k=1) == (0, 1, 1)
    # at or above 0.75: {2} for record 0, {2, 3} for record 1
    assert iso.shared_neighbours(t, 0, 1, min_score=0.75) == (1, 0, 1)
    assert iso.neighbour_jaccard(t, 0, 1, min_score=0.75) == pytest.approx(0.5)
    # ties at the k-th score are all kept
    tie = iso.neighbour_table(5, [(0, 1, 0.9), (0, 2, 0.5), (0, 3, 0.5), (1, 4, 0.5)])
    assert iso.shared_neighbours(tie, 0, 1, k=1) == (0, 2, 1)
    # profile: |0.9 - 0.8| and |0.7 - 0.95| over the two common neighbours
    assert iso.profile_gap(t, 0, 1) == pytest.approx((0.1 + 0.25) / 2)


def test_closer_earlier_partner_is_directed_and_respects_unknown_serials():
    # 2 is the later record; 0 and 1 are earlier; 2 is closer to 1 than to 0
    t = iso.neighbour_table(4, [(0, 2, 0.90), (1, 2, 0.95), (2, 3, 0.99)])
    serials = [1, 2, 5, 9]
    assert iso.closer_earlier_partner(t, serials, 0, 2)          # 1 beats 0
    assert not iso.closer_earlier_partner(t, serials, 1, 2)      # 3 is LATER than 2
    assert not iso.closer_earlier_partner(t, serials, 0, 2, slack=0.05)
    assert not iso.closer_earlier_partner(t, [1, None, 5, 9], 0, 2)
    with pytest.raises(ValueError):
        iso.closer_earlier_partner(t, serials, 0, 2, slack=-1)


def test_deleting_partners_and_the_tie_rule_of_the_guard():
    t = iso.neighbour_table(5, [(0, 1, 0.9), (0, 2, 0.9), (0, 3, 0.95), (3, 4, 0.8)])
    serials = [5, 7, 8, 1, None]
    # record 3 is closer but EARLIER; the later partners tie at 0.9
    assert iso.deleting_partners(t, serials, 0) == [1, 2]
    assert iso.deleting_partners(t, serials, 2) == []
    assert iso.deleting_partners(t, serials, 4) == []            # unknown serial
    drop = {0, 3, 4}
    seen = []
    kept = iso.guard_deletions(serials, t, drop,
                               lambda i, j: seen.append((i, j)) or j != 2)
    # 0 needs EVERY tied partner to pass and 2 fails; 3 passes; 4 has no later
    # partner (it would have been deleted transitively) and is spared
    assert kept == {3}
    assert set(seen) >= {(3, 0)}
    assert iso.guard_deletions(serials, t, drop, lambda i, j: True) == {0, 3}
    assert iso.guard_deletions(serials, t, drop, lambda i, j: False) == set()


def test_guard_is_a_subset_of_any_plan_on_random_graphs():
    rng = random.Random(7)
    for _ in range(40):
        n = rng.randint(4, 12)
        edges = [(i, j, round(rng.uniform(0.8, 1.0), 2)) for i in range(n)
                 for j in range(i + 1, n) if rng.random() < 0.35]
        serials = rng.sample(range(100), n)
        t = iso.neighbour_table(n, edges)
        for rule in ("component", "nearest_partner", "mutual_nearest"):
            plan = plan_deletions(serials, edges, rule)
            kept = iso.guard_deletions(
                serials, t, plan, lambda i, j: iso.runner_up_gap(t, i, j) >= 0.03)
            assert kept <= plan


def test_a_version_pair_in_the_open_survives_and_a_look_alike_in_a_crowd_does_not():
    # version pair 0 -> 1 at 0.95 with one distant third record; look-alike
    # 2 -> 3 at 0.93 among four records all near 0.92 (a template crowd)
    e = [(0, 1, 0.95), (0, 4, 0.82),
         (2, 3, 0.93), (2, 5, 0.92), (2, 6, 0.92), (3, 5, 0.92), (3, 6, 0.91),
         (5, 6, 0.92)]
    serials = [1, 9, 2, 8, 3, 4, 5]
    t = iso.neighbour_table(7, e)
    plan = plan_deletions(serials, e, "nearest_partner")
    assert {0, 2} <= plan
    kept = iso.guard_deletions(serials, t, plan,
                               lambda i, j: iso.runner_up_gap(t, i, j, floor=0.80) >= 0.05)
    assert 0 in kept and 2 not in kept
    assert iso.crowd_count(t, 2, 3, 0.02) == 2 and iso.crowd_count(t, 0, 1, 0.02) == 0


def test_two_isolated_pairs_are_indistinguishable_whatever_they_are():
    # The limit of the whole module. Pair (0, 1) is "my newer version", pair
    # (2, 3) is "somebody else's record"; neither has any other neighbour. The
    # two sub-tables are isomorphic, so every measure agrees and no guard
    # built from the table and the serials can keep one and spare the other.
    t = iso.neighbour_table(4, [(0, 1, 0.93), (2, 3, 0.93)])
    serials = [1, 2, 3, 4]

    def all_measures(i, j):
        return (iso.runner_up_gap(t, i, j), iso.runner_up_gap(t, i, j, 5, floor=0.8),
                iso.runner_up_ratio(t, i, j, base=0.8), iso.crowd_count(t, i, j, 0.1),
                iso.shared_neighbours(t, i, j), iso.neighbour_jaccard(t, i, j),
                iso.profile_gap(t, i, j),
                iso.closer_earlier_partner(t, serials, i, j))

    assert all_measures(0, 1) == all_measures(2, 3)

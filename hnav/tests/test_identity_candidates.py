"""Identity candidates — closed-form and planted-case checks.

Every number is compared with a value known in advance: a projected-out
direction contributes exactly zero, a score does not move when the removed
component is changed, a planted case has a known order, a logistic fit meets
its closed form. No embedding, no model, no file.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from hnav.geometry_filter import identity_candidates as ic
from hnav.geometry_filter.geo_artifact import GeoIdentityScreen

DIM = 24


def _basis(rng, k, dim=DIM):
    return np.linalg.qr(rng.normal(size=(dim, k)))[0].T


# ── linear algebra ───────────────────────────────────────────────────────────
def test_top_right_singular_recovers_a_planted_subspace_and_drops_null_directions():
    rng = np.random.default_rng(0)
    B = _basis(rng, 3)
    D = rng.normal(size=(40, 3)) @ B                    # rank exactly 3
    got = ic.top_right_singular(D, 8)                   # asked for more than exists
    assert got.shape == (3, DIM)
    assert np.allclose(got @ got.T, np.eye(3), atol=1e-12)
    assert np.allclose(got.T @ got, B.T @ B, atol=1e-10)   # same projector


def test_orthonormal_union_keeps_the_first_span_and_adds_only_what_is_new():
    rng = np.random.default_rng(1)
    B = _basis(rng, 5)
    first, second = B[:2], np.vstack([B[1] + B[2], B[0]])   # second adds one new direction
    U = ic.orthonormal_union(first, second)
    assert U.shape == (3, DIM)
    assert np.allclose(U @ U.T, np.eye(3), atol=1e-12)
    assert np.allclose(U[:2], first, atol=1e-12)
    assert np.allclose(U.T @ U, B[:3].T @ B[:3], atol=1e-10)


def test_subspace_removal_rejects_a_non_orthonormal_basis():
    with pytest.raises(ValueError):
        ic.SubspaceRemoval(np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]))


# ── frame-direction removal ──────────────────────────────────────────────────
def _planted(rng, n=60, k_frame=2, noise=0.0):
    """Frame twins: same content, coefficients on k_frame frame directions differ."""
    F = _basis(rng, k_frame + 4)
    frame, rest = F[:k_frame], F[k_frame:]
    content = rng.normal(size=(n, 4)) @ rest
    a = content + rng.normal(size=(n, k_frame)) @ frame
    b = content + rng.normal(size=(n, k_frame)) @ frame
    if noise:
        a = a + noise * rng.normal(size=a.shape)
        b = b + noise * rng.normal(size=b.shape)
    return frame, rest, a, b


def test_frame_removal_makes_frame_twins_identical_and_removed_component_is_zero():
    rng = np.random.default_rng(2)
    frame, rest, a, b = _planted(rng)
    fr = ic.fit_frame_subspace(a, b, k=2)
    assert fr.rank == 2
    assert np.allclose(fr.basis.T @ fr.basis, frame.T @ frame, atol=1e-10)
    # a pure frame direction contributes exactly nothing afterwards
    assert np.abs(fr.apply(frame)).max() < 1e-12
    sc = ic.TransformedCosine([fr])
    for i in range(5):
        assert sc.score(a[i], b[i]) == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(sc.score_pairs(np.vstack([a, b]), np.arange(60), 60 + np.arange(60)),
                       1.0, atol=1e-12)


def test_score_is_invariant_to_the_removed_component():
    rng = np.random.default_rng(3)
    frame, _, a, b = _planted(rng)
    fr = ic.fit_frame_subspace(a, b, k=2)
    sc = ic.TransformedCosine([fr])
    x, y = rng.normal(size=DIM), rng.normal(size=DIM)
    base = sc.score(x, y)
    shifted = sc.score(x + 7.0 * frame[0] - 3.0 * frame[1], y + 11.0 * frame[1])
    assert shifted == pytest.approx(base, abs=1e-12)
    # and the plain cosine DOES move, so the invariance is not vacuous
    plain = ic.TransformedCosine([])
    assert abs(plain.score(x + 7.0 * frame[0], y) - plain.score(x, y)) > 1e-3


def test_fit_after_a_pre_chain_is_orthogonal_to_what_the_chain_removes():
    rng = np.random.default_rng(4)
    frame, rest, a, b = _planted(rng, noise=0.05)
    first = ic.SubspaceRemoval(frame[:1])
    second = ic.fit_frame_subspace(a, b, k=3, pre=[first])
    assert np.abs(second.basis @ first.basis.T).max() < 1e-10
    # so the chain is one orthogonal projection: order does not matter
    x = rng.normal(size=DIM)
    assert np.allclose(second.apply(first.apply(x)), first.apply(second.apply(x)), atol=1e-12)


# ── value-complement similarity ──────────────────────────────────────────────
def test_value_complement_orders_a_planted_case_that_plain_cosine_gets_wrong():
    """Versions differ by a LARGE value edit, the look-alike by a small subject
    change and shares the value: plain cosine prefers the look-alike; in the
    complement of the value subspace the versions coincide exactly."""
    rng = np.random.default_rng(5)
    B = _basis(rng, 8)
    value_dirs, subj_dirs = B[:3], B[3:]
    subj = rng.normal(size=(30, 5)) @ subj_dirs
    old = subj + 3.0 * rng.normal(size=(30, 3)) @ value_dirs
    new = subj + 3.0 * rng.normal(size=(30, 3)) @ value_dirs
    look = old + 0.6 * rng.normal(size=(30, 5)) @ subj_dirs       # other subject, same value
    val = ic.fit_value_subspace(old[:20], new[:20], k=3)
    assert np.allclose(val.basis.T @ val.basis, value_dirs.T @ value_dirs, atol=1e-10)
    plain, comp = ic.TransformedCosine([]), ic.TransformedCosine([val])
    wins_plain = wins_comp = 0
    for i in range(20, 30):                                       # held-out keys
        assert comp.score(old[i], new[i]) == pytest.approx(1.0, abs=1e-12)
        wins_plain += plain.score(old[i], new[i]) > plain.score(old[i], look[i])
        wins_comp += comp.score(old[i], new[i]) > comp.score(old[i], look[i])
    assert wins_comp == 10 and wins_plain <= 2
    # invariance: changing the value of one record does not move its score
    x = old[25] + 5.0 * value_dirs[1]
    assert comp.score(x, look[25]) == pytest.approx(comp.score(old[25], look[25]), abs=1e-12)


def test_abtt_transforms_equal_the_committed_whitened_cosine():
    rng = np.random.default_rng(6)
    comps = _basis(rng, 3)
    mean = 0.1 * rng.normal(size=DIM)
    screen = GeoIdentityScreen(rng.normal(size=DIM), 0.0, mean, comps, 0.0, 0.0, 1.0, 1.0)
    sc = ic.TransformedCosine(ic.abtt_transforms(mean, comps))
    for _ in range(5):
        a, b = rng.normal(size=DIM), rng.normal(size=DIM)
        assert sc.score(a, b) == pytest.approx(float(screen._whiten(a) @ screen._whiten(b)),
                                               abs=1e-12)
        col = ic.GeoScreenColumn(screen, "score")
        assert col.score(a, b) == screen.score_pair(a, b)


# ── local centering and local scaling ────────────────────────────────────────
def _two_clusters(rng, n=12):
    """Two tight clusters far apart; every record = cluster centre + small own
    part of its own size (so that no two neighbours are exactly equidistant)."""
    B = _basis(rng, 2 + 2 * n, dim=2 + 2 * n)
    c1, c2 = 5.0 * B[0], 5.0 * B[1]
    own = rng.uniform(0.1, 0.6, size=(2 * n, 1)) * B[2:]
    return np.vstack([c1 + own[:n], c2 + own[n:]]), B


def test_local_centering_residual_matches_a_hand_computed_neighbour_mean():
    rng = np.random.default_rng(7)
    S, _ = _two_clusters(rng)
    lc = ic.LocalCenteredCosine(k=3).fit(S)
    U = ic.unit_rows(S)
    i, j = 0, 1
    sims = U @ U[i]
    sims[[i, j]] = -np.inf                                 # self and partner are excluded
    nb = np.argsort(-sims)[:3]
    want_a = U[i] - U[nb].mean(axis=0)
    ra, rb = lc.residual_pair(S[i], S[j])
    assert np.allclose(ra, want_a, atol=1e-12)
    RA, RB = lc.residual_pairs(S, [i], [j])
    assert np.allclose(RA[0], ra, atol=1e-12) and np.allclose(RB[0], rb, atol=1e-12)


def test_local_scorers_agree_between_single_pair_and_batch_paths():
    rng = np.random.default_rng(8)
    S = rng.normal(size=(40, DIM))
    ia, ib = np.array([0, 3, 7, 12]), np.array([1, 30, 8, 2])
    for cls in (ic.LocalCenteredCosine, ic.LocalScaledCosine):
        sc = cls(k=5).fit(S)
        batch = sc.score_pairs(S, ia, ib)
        single = np.array([sc.score(S[i], S[j]) for i, j in zip(ia, ib)])
        assert np.allclose(batch, single, atol=1e-10)
        assert np.allclose(batch, sc.score_pairs(S, ib, ia), atol=1e-12)     # symmetric


def test_local_centering_removes_what_the_neighbourhood_shares():
    """Two records of one subject sit in two different 'frame' clusters. Plain
    cosine between them is near zero (the cluster centres dominate); after
    local centering the shared subject part decides."""
    rng = np.random.default_rng(9)
    n = 12
    B = _basis(rng, 2 + 2 * n + 1, dim=40)
    c1, c2, subj = 5.0 * B[0], 5.0 * B[1], B[-1]
    own = 0.3 * B[2:-1]
    S = np.vstack([c1 + own[:n], c2 + own[n:]])
    S[0] = c1 + 0.6 * subj                                  # same subject, frame 1
    S[n] = c2 + 0.6 * subj                                  # same subject, frame 2
    plain = ic.TransformedCosine([])
    lc = ic.LocalCenteredCosine(k=5).fit(S)
    assert plain.score(S[0], S[n]) < 0.05
    assert lc.score(S[0], S[n]) > 0.9
    assert lc.score(S[0], S[n + 1]) < 0.2                   # another subject of frame 2


def test_local_scaling_matches_its_formula():
    rng = np.random.default_rng(10)
    S = rng.normal(size=(30, DIM))
    U = ic.unit_rows(S)
    sc = ic.LocalScaledCosine(k=4).fit(S)
    i, j = 2, 9

    def dens(p, q):
        sims = U @ U[p]
        sims[[p, q]] = -np.inf
        return np.sort(sims)[::-1][:4].mean()

    want = 2 * float(U[i] @ U[j]) - dens(i, j) - dens(j, i)
    assert sc.score(S[i], S[j]) == pytest.approx(want, abs=1e-12)


def test_store_scorers_refuse_use_before_fit_and_a_foreign_matrix():
    sc = ic.LocalCenteredCosine(k=2)
    with pytest.raises(RuntimeError):
        sc.score(np.ones(3), np.ones(3))
    sc.fit(np.eye(5))
    with pytest.raises(ValueError):
        sc.score_pairs(np.eye(4), [0], [1])


# ── logistic regression and the probes ───────────────────────────────────────
def test_fit_logistic_meets_the_closed_form_on_a_two_by_two_table():
    """One binary feature, no penalty, no reweighting: the maximum-likelihood
    intercept is the log-odds at x=0 and the weight is the log odds ratio."""
    n00, n01, n10, n11 = 30, 10, 12, 28          # counts (x, y)
    X = np.r_[np.zeros(n00 + n01), np.ones(n10 + n11)][:, None]
    y = np.r_[np.zeros(n00), np.ones(n01), np.zeros(n10), np.ones(n11)]
    w, b = ic.fit_logistic(X, y, l2=0.0, balanced=False)
    assert b == pytest.approx(math.log(n01 / n00), abs=1e-6)
    assert w[0] == pytest.approx(math.log((n11 / n10) / (n01 / n00)), abs=1e-6)


def test_fit_logistic_balanced_shifts_only_the_intercept_as_theory_says():
    """Class reweighting by c1/c0 adds log(c1/c0) to the intercept of a
    saturated model and leaves the log odds ratio alone."""
    n00, n01, n10, n11 = 60, 10, 24, 28
    X = np.r_[np.zeros(n00 + n01), np.ones(n10 + n11)][:, None]
    y = np.r_[np.zeros(n00), np.ones(n01), np.zeros(n10), np.ones(n11)]
    w0, b0 = ic.fit_logistic(X, y, l2=0.0, balanced=False)
    w1, b1 = ic.fit_logistic(X, y, l2=0.0, balanced=True)
    n0, n1 = n00 + n10, n01 + n11
    assert w1[0] == pytest.approx(w0[0], abs=1e-6)
    assert b1 - b0 == pytest.approx(math.log(n0 / n1), abs=1e-6)


def test_energy_probe_features_are_the_three_energy_parts():
    rng = np.random.default_rng(11)
    B = _basis(rng, 6)
    frame, value = ic.SubspaceRemoval(B[:2]), ic.SubspaceRemoval(B[2:4])
    probe = ic.EnergyProbe(frame, value)
    a = B[4] / 1.0                                           # unit vectors
    d = 0.3 * B[0] + 0.4 * B[2] + 0.5 * B[5]                 # frame, value, outside
    b = a + d
    scale = np.linalg.norm(b)                                # features use unit vectors
    dd = b / scale - a
    n2 = float(dd @ dd)
    ef = float(((dd @ B[:2].T) ** 2).sum())
    ev = float(((dd @ B[2:4].T) ** 2).sum())
    got = probe.features(a, b)
    assert got[0] == pytest.approx(ev / n2, abs=1e-12)
    assert got[1] == pytest.approx(ef / n2, abs=1e-12)
    assert got[2] == pytest.approx(math.log(n2 - ef - ev + 1e-12), abs=1e-9)
    # identical vectors: no edit, never accepted
    probe.fitted = True
    assert probe.score(a, a) == -np.inf


def test_energy_probe_overlapping_bases_never_count_energy_twice():
    rng = np.random.default_rng(12)
    B = _basis(rng, 4)
    frame = ic.SubspaceRemoval(B[:2])
    value = ic.SubspaceRemoval(ic.orthonormal_union(np.vstack([B[1], B[2]])))  # shares B[1]
    probe = ic.EnergyProbe(frame, value)
    assert probe.F.shape[0] == 2 and probe.U.shape[0] == 1
    X = probe.features(rng.normal(size=(50, DIM)), rng.normal(size=(50, DIM)))
    assert (X[:, 0] + X[:, 1] <= 1.0 + 1e-12).all()


def test_energy_probe_transfers_to_a_relation_with_unseen_coordinates():
    """Planted: every relation has its own value directions inside one shared
    value subspace. The 3-feature probe fitted on relations A,B separates
    relation C; that is the property the design is after. (A statement about
    this planted geometry, not about real embeddings.)"""
    rng = np.random.default_rng(13)
    B = _basis(rng, 16, dim=48)
    V_sub, S_sub = B[:6], B[6:]

    def pairs(n, coords):
        subj = rng.normal(size=(n, 10)) @ S_sub
        z1, z2 = np.zeros((n, 6)), np.zeros((n, 6))
        z1[:, coords] = rng.normal(size=(n, len(coords)))
        z2[:, coords] = rng.normal(size=(n, len(coords)))
        old, new = subj + z1 @ V_sub, subj + z2 @ V_sub
        look = rng.normal(size=(n, 10)) @ S_sub + z1 @ V_sub      # other subject, same value
        return old, new, look

    oa, na, la = pairs(40, [0, 1])
    ob, nb, lb = pairs(40, [2, 3])
    oc, nc, lc_ = pairs(40, [4, 5])
    value = ic.SubspaceRemoval(V_sub)
    probe = ic.EnergyProbe(None, value).fit(
        np.vstack([oa, ob, oa, ob]), np.vstack([na, nb, la, lb]),
        np.r_[np.ones(80), np.zeros(80)])
    pos = probe.score_pairs(np.vstack([oc, nc]), np.arange(40), 40 + np.arange(40))
    neg = probe.score_pairs(np.vstack([oc, lc_]), np.arange(40), 40 + np.arange(40))
    assert ic.auroc(pos, neg) == 1.0
    assert pos.min() > 0 > neg.max()


def test_abs_profile_probe_with_empty_chain_uses_the_committed_feature():
    rng = np.random.default_rng(14)
    a, b = rng.normal(size=DIM), rng.normal(size=DIM)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    d = b - a
    assert np.allclose(ic.AbsProfileProbe().features(a, b), np.abs(d / np.linalg.norm(d)),
                       atol=1e-12)
    # and after a removal the removed coordinates carry exactly no feature mass
    e0 = np.zeros((1, DIM)); e0[0, 0] = 1.0
    got = ic.AbsProfileProbe(pre=[ic.SubspaceRemoval(e0)]).features(a, b)
    assert got[0] == 0.0 and np.linalg.norm(got) == pytest.approx(1.0, abs=1e-12)


# ── tables and measurement ───────────────────────────────────────────────────
def _labels():
    def rec(rid, role, key, frame="none", look=None, shares=None):
        return {"record_id": rid, "role": role, "key_id": key, "relation_id": "r1",
                "seen": "yes", "frame_condition": frame, "lookalike_of": look, "shares": shares}
    return [rec("a0", "old", "k1", "same"), rec("a1", "new", "k1", "same"),
            rec("b0", "old", "k2", "different"), rec("b1", "new", "k2", "different"),
            rec("l1", "lookalike", "x1", look="k1", shares="old"),
            rec("l2", "lookalike", "x2", look="k2", shares="new"),
            rec("l3", "lookalike", "x3", look="k2", shares=""),
            rec("u1", "unique", "u1")]


def test_pair_table_from_labels_builds_the_five_categories():
    t = ic.pair_table_from_labels(_labels())
    got = sorted(zip(t["ia"].tolist(), t["ib"].tolist(), t["category"].tolist(),
                     t["pair_shares_value"].tolist()))
    want = sorted([
        (0, 1, ic.VERSION_SAME, False), (2, 3, ic.VERSION_DIFF, False),
        (4, 0, ic.LOOK_OLD, True), (4, 1, ic.LOOK_OLD, False),
        (5, 2, ic.LOOK_NEW, False), (5, 3, ic.LOOK_NEW, True),
        (6, 2, ic.LOOK_NONE, False), (6, 3, ic.LOOK_NONE, False)])
    assert got == want
    assert t["seen"].all()
    bad = _labels()[:1]
    with pytest.raises(ValueError):
        ic.pair_table_from_labels(bad)


def test_auroc_and_recall_at_zero_fp_on_hand_cases():
    assert ic.auroc([3, 2], [1, 2]) == pytest.approx((1 + 1 + 1 + 0.5) / 4)
    assert ic.recall_at_zero_fp([5, 2, 3], [1, 3]) == pytest.approx(1 / 3)   # ties do not count
    assert ic.recall_at_zero_fp([1.0], []) == 1.0
    assert math.isnan(ic.auroc([], [1.0]))


class _Planted:
    """Scorer returning planted numbers, to check the measurement's bookkeeping."""

    def __init__(self, s):
        self.s = np.asarray(s, float)

    def score_pairs(self, V, ia, ib):
        return self.s


def test_identity_measurements_bookkeeping_against_hand_counts():
    t = ic.pair_table_from_labels(_labels())
    order = {(i, j): n for n, (i, j) in enumerate(zip(t["ia"].tolist(), t["ib"].tolist()))}
    s = np.zeros(len(t["ia"]))
    s[order[(0, 1)]] = 0.9          # same-frame version
    s[order[(2, 3)]] = 0.4          # different-frame version
    s[order[(4, 0)]] = 0.6          # look-alike, same value as its partner
    s[order[(4, 1)]] = 0.1
    s[order[(5, 2)]] = 0.2
    s[order[(5, 3)]] = 0.5          # look-alike, same value as its partner
    s[order[(6, 2)]] = 0.3
    s[order[(6, 3)]] = 0.0
    m = ic.identity_measurements(np.zeros((8, 2)), t, {"p": _Planted(s)},
                                 thresholds={"p": 0.45})
    sep = m["scorers"]["p"]["all"]["separation"]
    assert sep[ic.VERSION_SAME]["vs_all_lookalikes"] == {
        "auroc": 1.0, "recall_at_zero_fp": 1.0, "n_pos": 1, "n_neg": 6}
    assert sep[ic.VERSION_DIFF]["vs_all_lookalikes"]["auroc"] == pytest.approx(4 / 6)
    assert sep[ic.VERSION_DIFF]["vs_all_lookalikes"]["recall_at_zero_fp"] == 0.0
    assert sep[ic.VERSION_DIFF]["vs_lookalike_pairs_same_value"]["auroc"] == 0.0
    assert sep[ic.VERSION_DIFF]["vs_lookalike_pairs_other_value"]["auroc"] == 1.0
    assert sep[ic.VERSION_DIFF][f"vs_{ic.LOOK_NONE}"]["auroc"] == 1.0
    assert sep["version_all"]["vs_all_lookalikes"]["auroc"] == pytest.approx(10 / 12)
    acc = m["scorers"]["p"]["at_threshold"]["accepted"]
    assert acc[ic.VERSION_SAME] == {"n": 1, "accepted": 1}
    assert acc[ic.VERSION_DIFF] == {"n": 1, "accepted": 0}
    assert acc[ic.LOOK_OLD] == {"n": 2, "accepted": 1}
    assert m["scorers"]["p"]["all"]["by_category"][ic.LOOK_NEW]["max"] == 0.5
    assert set(m["scorers"]["p"]["splits"]["seen"]) == {"True"}


def test_measure_store_runs_end_to_end_and_fitting_respects_excluded_relations():
    rng = np.random.default_rng(15)
    rows, vecs, twins_a, twins_b = [], [], [], []
    B = _basis(rng, 12, dim=32)
    frame_dir, value_dirs, subj_dirs = B[0], B[1:4], B[4:]
    for k in range(30):
        rel = f"r{k % 3}"
        subj = rng.normal(size=8) @ subj_dirs
        diff = k % 2 == 1
        v_old = rng.normal(size=3) @ value_dirs
        v_new = rng.normal(size=3) @ value_dirs
        for role, val, fr in (("old", v_old, 0.0), ("new", v_new, 1.5 if diff else 0.0)):
            rows.append({"record_id": f"{role}{k}", "role": role, "key_id": f"k{k}",
                         "relation_id": rel, "seen": "yes",
                         "frame_condition": "different" if diff else "same",
                         "lookalike_of": None, "shares": None})
            vecs.append(subj + val + fr * frame_dir)
        rows.append({"record_id": f"l{k}", "role": "lookalike", "key_id": f"x{k}",
                     "relation_id": rel, "seen": "yes", "frame_condition": "none",
                     "lookalike_of": f"k{k}", "shares": "old"})
        vecs.append(rng.normal(size=8) @ subj_dirs + v_old)
        twins_a.append(subj + v_old)
        twins_b.append(subj + v_old + 1.5 * frame_dir)
    V = np.vstack(vecs)
    table = ic.pair_table_from_labels(rows)
    out = ic.measure_store(V, table, V_fit=V, table_fit=table,
                           twins=(np.vstack(twins_a), np.vstack(twins_b)),
                           k_frame=1, k_value=3, k_neighbours=4, split_by=("relation",))
    sc = out["scorers"]
    assert out["config"]["frame_rank"] == 1 and out["config"]["value_rank"] == 3
    # exact geometry: with frame and value removed every version pair coincides
    fv = sc["frame_value_removed_cos"]["all"]
    assert fv["by_category"][ic.VERSION_DIFF]["min"] == pytest.approx(1.0, abs=1e-9)
    assert fv["separation"]["version_all"]["vs_all_lookalikes"]["recall_at_zero_fp"] == 1.0
    # value removal alone leaves the frame change in the different-frame pairs
    vc = sc["value_complement_cos"]["all"]["by_category"]
    assert vc[ic.VERSION_SAME]["min"] == pytest.approx(1.0, abs=1e-9)
    assert vc[ic.VERSION_DIFF]["max"] < 1.0 - 1e-3
    assert set(sc["raw_cos"]["splits"]["relation"]) == {"r0", "r1", "r2"}
    # excluded relations contribute nothing to the fit: the fitted value basis
    # equals the one fitted on a table with those relations' rows deleted
    keep = table["relation"] != "r2"
    sub = {k: v[keep] for k, v in table.items()}
    tw = (np.vstack(twins_a), np.vstack(twins_b))
    f1 = ic.fit_candidates(V, table, twins=tw, k_frame=1, k_value=3, exclude_relations=["r2"])
    f2 = ic.fit_candidates(V, sub, twins=tw, k_frame=1, k_value=3)
    assert np.allclose(f1["value"].basis.T @ f1["value"].basis,
                       f2["value"].basis.T @ f2["value"].basis, atol=1e-12)
    assert np.allclose(f1["scorers"]["energy_probe"].w, f2["scorers"]["energy_probe"].w)


def test_energy_budget_is_two_minus_two_cosine_per_group():
    e = np.eye(6)
    c, s_ = math.cos(0.3), math.sin(0.3)
    V = np.vstack([e[0], c * e[0] + s_ * e[1],            # same-frame versions, angle 0.3
                   e[2], e[3],                            # look-alike vs old: orthogonal
                   5.0 * e[4]])                           # length must not matter
    table = {"ia": np.array([0, 2, 2]), "ib": np.array([1, 0, 1]),
             "category": np.array([ic.VERSION_SAME, ic.LOOK_OLD, ic.LOOK_OLD]),
             "pair_shares_value": np.array([False, True, False])}
    tw = (np.vstack([e[4]]), np.vstack([-3.0 * e[4]]))    # opposite directions: 2 - 2(-1)
    got = ic.energy_budget(V, table, twins=tw)
    assert got["value_change"]["mean"] == pytest.approx(2 - 2 * c, abs=1e-12)
    assert got["subject_change_upper"] == {"n": 1, "mean": pytest.approx(2.0), "median": pytest.approx(2.0)}
    assert got["frame_change"]["mean"] == pytest.approx(4.0, abs=1e-12)
    assert got["by_category"][ic.LOOK_OLD]["n"] == 2
    # after removing e1 the two versions coincide: the value change is exactly zero
    got2 = ic.energy_budget(V, table, base=[ic.SubspaceRemoval(e[1:2])])
    assert got2["value_change"]["mean"] == pytest.approx(0.0, abs=1e-15)

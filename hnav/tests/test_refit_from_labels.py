"""Refit of the GEO identity screen from construction labels.

Three kinds of check:
  * nothing moved: the functions taken out of ``geo_artifact.main`` give, on
    random inputs, exactly what the fitter's former inline code gives (that
    code is kept here verbatim as the oracle), and the committed artifact still
    loads with its pinned fingerprint;
  * known answers: planted separable stores give a perfect screen and an
    operating point; planted inseparable stores give the flagged result;
  * smoke: the toy generated stores with ``HashEmbedder`` vectors and
    ``StubNLI`` run end to end (structure only; these carry no semantics).
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from hnav.core.embedding import HashEmbedder
from hnav.core.read_gate import StubNLI
from hnav.geometry_filter import geo_artifact as ga
from hnav.geometry_filter import refit_from_labels as rf
from hnav.geometry_filter.construction_labels import from_rows, load_store
from hnav.geometry_filter.geo_artifact import GeoIdentityScreen
from hnav.geometry_filter.refit_from_labels import RefitError, RefitGrid, refit
from hnav.tests.test_construction_labels import build_toy

REPO = Path(__file__).resolve().parents[2]
COMMITTED_FINGERPRINT = "335b4540d61cf6b79a7ead27cc7b107b84b5646a3a7618e53abfc943e89ccb2a"
EPS = 1e-12


# ── nothing moved ────────────────────────────────────────────────────────────
def old_inline_anchor_code(F, yy, nn):
    """geo_artifact.main as committed before the split (up to commit a3ccddd)."""
    s_w = float(F[:, 0].std(ddof=1))
    s_p = float(F[:, 1].std(ddof=1))
    best = (-1.0, None)
    for t_w in np.unique(np.quantile(F[:, 0], np.linspace(0, 1, 200))):
        m = nn & (F[:, 0] >= t_w)
        neg = F[m & ~yy, 1]
        t_p = float(neg.max()) + 1e-12 if len(neg) else -np.inf
        rec = float(((F[:, 1] > t_p) & m & yy).sum() / max(yy.sum(), 1))
        if rec > best[0]:
            best = (rec, (float(t_w), t_p))
    return best[1][0], best[1][1], s_w, s_p, best[0]


@pytest.mark.parametrize("seed", range(6))
def test_anchor_function_is_the_former_inline_code(seed):
    rng = np.random.default_rng(seed)
    n = 400
    yy = rng.random(n) < 0.3
    F = rng.normal(size=(n, 2)) + yy[:, None] * rng.uniform(0, 2)
    nn = rng.random(n) < 0.8
    if seed == 5:
        nn &= yy                                        # no NLI-passing false pair
    got = ga.anchors_and_scales(F, yy, nn)
    assert got == old_inline_anchor_code(F, yy, nn)     # exact, not approximate
    if seed == 5:
        assert got[1] == -np.inf


def test_anchor_is_the_best_zero_false_positive_point_by_brute_force():
    rng = np.random.default_rng(11)
    n = 300
    yy = rng.random(n) < 0.4
    F = rng.normal(size=(n, 2)) + 1.2 * yy[:, None]
    nn = rng.random(n) < 0.85
    T_w, T_p, s_w, s_p, rec = ga.anchors_and_scales(F, yy, nn)
    admitted = nn & (F[:, 0] >= T_w) & (F[:, 1] > T_p)
    assert not (admitted & ~yy).any() and 0 < rec < 1
    assert rec == pytest.approx((admitted & yy).sum() / yy.sum())
    assert (s_w, s_p) == pytest.approx((np.std(F[:, 0], ddof=1), np.std(F[:, 1], ddof=1)))
    # no other threshold pair taken from the data does better without a false pair
    best = 0.0
    for t_w in np.unique(np.quantile(F[:, 0], np.linspace(0, 1, 200))):
        for t_p in np.r_[-np.inf, F[:, 1]]:
            a = nn & (F[:, 0] >= t_w) & (F[:, 1] > t_p)
            if not (a & ~yy).any():
                best = max(best, (a & yy).sum() / yy.sum())
    assert rec == pytest.approx(best)


def test_probe_function_is_the_former_inline_code():
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(3)
    D_pos, D_hn = rng.normal(size=(40, 12)), rng.normal(size=(90, 12)) + 0.4
    X = np.abs(np.vstack([D_pos, D_hn])).astype(np.float32)
    y = np.r_[np.ones(len(D_pos)), np.zeros(len(D_hn))]
    lr = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
    lr.fit(X, y)
    w, b = ga.fit_slot_probe(D_pos, D_hn)
    assert np.array_equal(w, lr.coef_[0].astype(np.float64)) and b == float(lr.intercept_[0])


def test_pair_features_agree_with_the_screen_one_pair_at_a_time():
    rng = np.random.default_rng(8)
    dim, n = 10, 30
    V = rng.normal(size=(n, dim))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    V[7] = V[3]                                          # one zero-difference pair
    comps = np.linalg.qr(rng.normal(size=(dim, 3)))[0].T
    art = GeoIdentityScreen(rng.normal(size=dim), 0.2, rng.normal(size=dim) * 0.05, comps,
                            0.1, -0.3, 0.7, 1.9)
    ia, ib = np.triu_indices(n, k=1)
    F, zero = rf.pair_features(V, ia, ib, art.probe_w, art.probe_b, art.abtt_mean,
                               art.abtt_components, chunk=17)
    assert zero.sum() == 1 and (ia[zero][0], ib[zero][0]) == (3, 7)
    for k, (a, b) in enumerate(zip(ia, ib)):
        assert tuple(F[k]) == pytest.approx(ga.pool_pair_features(art, V[a], V[b]), abs=1e-12)
        if not zero[k]:
            mw, mp = art.margins_pair(V[a], V[b])
            assert ((F[k, 0] - art.T_w) / art.s_w, (F[k, 1] - art.T_p) / art.s_p) \
                == pytest.approx((mw, mp), abs=1e-12)


def test_committed_artifact_still_loads_with_its_fingerprint():
    if not ga.ARTIFACT_JSON.exists() or not ga.ARTIFACT_JSON.with_suffix(".npz").exists():
        pytest.skip("committed artifact not present")
    art, man = GeoIdentityScreen.load(ga.ARTIFACT_JSON)
    assert art.fingerprint() == man["fingerprint"] == COMMITTED_FINGERPRINT
    assert man["provenance"]["anchors"]["pool_cos_min"] == ga.POOL_COS_MIN == 0.88
    assert man["provenance"]["anchors"]["pool_nli_min"] == ga.POOL_NLI_MIN == 0.90


def test_default_arguments_are_today_s_constants():
    import inspect
    from hnav.stage1 import calibrate_read_policy as crp
    from hnav.stage1 import detector_gap as dg
    assert rf.COS_GRID == tuple(crp.COS_GRID) and rf.NLI_GRID == tuple(crp.NLI_GRID)
    assert rf.TAU_GRID == tuple(dg.GEO_TAU_GRID)
    sig = inspect.signature(refit).parameters
    assert sig["pool_cos_min"].default == ga.POOL_COS_MIN
    assert sig["pool_nli_min"].default == ga.POOL_NLI_MIN
    assert sig["abtt_components"].default == 128 and sig["n_quantiles"].default == 200
    assert sig["probe_frame_cos_min"].default == 0.80
    assert sig["grid"].default == RefitGrid(rf.COS_GRID, rf.NLI_GRID, rf.TAU_GRID)
    assert inspect.signature(ga._pool_pairs).parameters["pool_cos_min"].default == 0.88
    for name in ("vector_transform", "pair_similarity", "whitening", "probe_fitter"):
        assert sig[name].default is None


# ── planted stores ───────────────────────────────────────────────────────────
N_REL, KEYS, N_VAL = 4, 6, 5


def planted(name: str, seed: int, inseparable: bool = False):
    """A store whose vectors are built from its labels.

    Axes: one per relation, one per (relation, value), one per subject; a record
    is normalize(relation + 0.15 subject + 0.15 value). The two versions of a
    key differ on value axes only, a record of another subject differs on
    subject axes, so the absolute difference profile separates them although
    raw cosine does not (a look-alike that shares a value is as close to its
    key as the key's two versions are: 1.0225 / 1.045). With ``inseparable``
    every look-alike shares the old value and has the old version's vector.
    """
    rng = np.random.default_rng(seed)
    recs = []
    for r in range(N_REL):
        for k in range(KEYS):
            vo, vn, vx = rng.choice(N_VAL, size=3, replace=False)
            key = f"{name}-k{r}-{k}"
            share = "old" if inseparable else ("old", "new", "none")[k % 3]
            lv = {"old": vo, "new": vn, "none": vx}[share]
            recs += [
                dict(role="old", key_id=key, rel=r, subj=f"{name}-S{r}-{k}", val=vo),
                dict(role="new", key_id=key, rel=r, subj=f"{name}-S{r}-{k}", val=vn),
                dict(role="lookalike", key_id=key + "-look", rel=r, subj=f"{name}-L{r}-{k}",
                     val=lv, lookalike_of=key, shares=share, twin=key),
                dict(role="unique", key_id=key + "-uniq", rel=r, subj=f"{name}-U{r}-{k}",
                     val=int(rng.integers(N_VAL))),
            ]
    order = rng.permutation(len(recs))
    recs = [recs[i] for i in order]
    pos = {}
    for i, rec in enumerate(recs):
        if rec["role"] in ("old", "new"):
            pos.setdefault(rec["key_id"], []).append(i)
    for i, j in pos.values():                           # old before new
        if recs[i]["role"] == "new":
            recs[i], recs[j] = recs[j], recs[i]
    subjects = sorted({rec["subj"] for rec in recs})
    dim = N_REL + N_REL * N_VAL + len(subjects)
    V = np.zeros((len(recs), dim))
    for i, rec in enumerate(recs):
        V[i, rec["rel"]] = 1.0
        V[i, N_REL + rec["rel"] * N_VAL + rec["val"]] = 0.15
        V[i, N_REL + N_REL * N_VAL + subjects.index(rec["subj"])] = 0.15
    if inseparable:
        old_at = {rec["key_id"]: i for i, rec in enumerate(recs) if rec["role"] == "old"}
        for i, rec in enumerate(recs):
            if rec["role"] == "lookalike":
                V[i] = V[old_at[rec["twin"]]]
    rows = [dict(serial=i, record_id=f"{name}-r{i}", role=rec["role"], key_id=rec["key_id"],
                 relation_id=f"rel{rec['rel']}", subject=rec["subj"],
                 value=f"val{rec['rel']}-{rec['val']}",
                 lookalike_of=rec.get("lookalike_of", ""), shares=rec.get("shares", ""))
            for i, rec in enumerate(recs)]
    return from_rows(name, rows), V


def sign_probe(D_pos, D_neg):
    """Closed-form probe: +1 on the axes some positive edit moves, -1 on the
    axes none does. On a planted store a version pair scores 2 * sqrt(1/2) and
    a pair of two subjects at most 2 * 0.5 - 2 * 0.5 = 0."""
    w = np.where(np.abs(D_pos).max(axis=0) > 1e-9, 1.0, -1.0)
    return w, 0.0


def rubber_stamp(store, pairs):
    """An NLI that passes everything: the screen has to do all the work."""
    return [0.95] * len(pairs)


def planted_fit(inseparable=False, **kw):
    built = [planted(f"p{i}", 100 + i, inseparable) for i in range(2)]
    stores = [s for s, _ in built]
    vectors = {s.name: V for s, V in built}
    kw.setdefault("probe_fitter", sign_probe)
    kw.setdefault("abtt_components", 2)
    kw.setdefault("abtt_min_fit_n", 10)
    return stores, vectors, refit(stores, vectors, rubber_stamp, **kw)


def replay(store, V, screen, cos, tau, nli_value, thr):
    """The gate's grouping written out with the screen's own per-pair scoring:
    screened edges, components, NLI inside components, components again."""
    n = len(store)
    Vn = V / np.linalg.norm(V, axis=1, keepdims=True)
    tw, tp = GeoIdentityScreen.parse_tau(tau)

    def groups(edges):
        label = list(range(n))
        for _ in range(n):
            for i, j in edges:
                label[i] = label[j] = min(label[i], label[j])
        out = {}
        for i, g in enumerate(label):
            out.setdefault(g, []).append(i)
        return [g for g in out.values() if len(g) > 1]

    edges = []
    for i, j in itertools.combinations(range(n), 2):
        mw, mp = screen.margins_pair(Vn[i], Vn[j])
        if float(Vn[i] @ Vn[j]) >= cos and mw >= tw and mp >= tp:
            edges.append((i, j))
    verified = [(i, j) for g in groups(edges) for i, j in itertools.combinations(g, 2)
                if nli_value >= thr]
    deleted = [i for g in groups(verified) for i in sorted(g)[:-1]]
    return verified, deleted


@pytest.mark.parametrize("fitter", ["closed_form", "sklearn"])
def test_planted_separable_stores_give_a_perfect_screen(fitter):
    if fitter == "sklearn":
        pytest.importorskip("sklearn")
    stores, vectors, res = planted_fit(probe_fitter=None if fitter == "sklearn" else sign_probe)
    n_keys = 2 * N_REL * KEYS
    assert res.flags == [] and res.ok
    assert res.anchor["anchor_zero_fp_recall"] == 1.0
    assert res.anchor["n_pool_version_pairs"] == n_keys
    assert res.anchor["n_false_admitted_at_anchor"] == 0
    assert res.anchor["n_admitted_at_anchor"] == n_keys
    # raw cosine alone cannot do it: shared-value look-alike pairs are in the pool
    # at the version pairs' own cosine
    pool = res.anchor["per_store"]["p0"]["by_category"]
    assert pool["lookalike_old_value"] > 0 and pool["lookalike_new_value"] > 0
    m = res.operating_point["metrics"]
    assert (m["tp"], m["fp"], m["n_harmful"]) == (n_keys, 0, 0)
    assert (m["n_deleted"], m["n_superseded"], m["keys_resolved"]) == (n_keys, n_keys, n_keys)
    assert m["pair_recall_pool"] == m["pair_recall_store"] == m["key_recall"] == 1.0
    assert m["pair_precision"] == 1.0
    # the chosen cell, replayed pair by pair with the returned screen
    op = res.operating_point
    for s in stores:
        verified, deleted = replay(s, vectors[s.name], res.screen, op["cos_pair"], op["tau"],
                                   0.95, op["nli_contradiction"])
        assert sorted(verified) == sorted(s.conflicted_keys().values())
        assert sorted(deleted) == sorted(o for o, _ in s.conflicted_keys().values())
        assert op["by_store"][s.name]["n_deleted"] == len(deleted)
    # selection: no feasible cell has more verified pairs; among equals it is the strictest
    key = lambda c: (-c["metrics"]["tp"], -float(c["tau"]), -c["cos_pair"],
                     -c["nli_contradiction"])
    feasible = [c for c in res.cells if c["metrics"]["n_harmful"] == 0]
    assert op is min(feasible, key=key)
    assert len(res.cells) == 3 * 3 * 7
    # the rubber stamp passes only below 0.95: the 0.99 cells verify nothing
    assert all(c["metrics"]["tp"] == 0 for c in res.cells if c["nli_contradiction"] == 0.99)


def test_every_cell_of_the_grid_matches_the_pairwise_replay():
    stores, vectors, res = planted_fit(
        grid=RefitGrid(cos_pair=(0.90, 0.97), nli_contradiction=(0.9,),
                       tau=(-3.0, 0.0, "-1.0:0.1")))
    assert len(res.cells) == 6
    harmed = 0
    for c in res.cells:
        for s in stores:
            verified, deleted = replay(s, vectors[s.name], res.screen, c["cos_pair"],
                                       c["tau"], 0.95, 0.9)
            got = c["by_store"][s.name]
            versions = set(s.conflicted_keys().values())
            assert got["tp"] == sum(p in versions for p in verified)
            assert got["fp"] == len(verified) - got["tp"]
            assert got["n_deleted"] == len(deleted)
            harmful = [i for i in deleted if s.role[i] != "old"]   # every non-old is current
            assert got["n_harmful"] == len(harmful)
            harmed += len(harmful)
    assert harmed > 0                                   # the loose cells do merge keys


def test_planted_inseparable_stores_give_the_flagged_result():
    stores, vectors, res = planted_fit(inseparable=True)
    assert res.operating_point is None and not res.ok
    assert "anchor_recall_zero" in res.flags and "no_point_with_recall" in res.flags
    assert res.anchor["anchor_zero_fp_recall"] == 0.0
    assert res.anchor["n_false_admitted_at_anchor"] == 0
    # a cell either verifies no version pair or erases a key; none does neither
    assert all(c["metrics"]["tp"] == 0 or c["metrics"]["n_harmful"] > 0 for c in res.cells)
    assert any(c["metrics"]["n_harmful"] > 0 for c in res.cells)
    # the screen is still returned and still round-trips
    assert isinstance(res.screen, GeoIdentityScreen)

    _, _, res = planted_fit(inseparable=True, grid=RefitGrid(
        cos_pair=(0.0,), nli_contradiction=(0.5,), tau=(-1e6,)))
    assert res.operating_point is None and "no_zero_harm_point" in res.flags
    (cell,) = res.cells
    # every look-alike twin sits in its key's group: one current record lost per key
    assert cell["metrics"]["n_harmful"] >= 2 * N_REL * KEYS


def test_result_saves_and_reloads_with_the_same_fingerprint(tmp_path):
    _, _, res = planted_fit()
    paths = res.save(tmp_path / "out")
    art, man = GeoIdentityScreen.load(paths["screen"])
    assert art.fingerprint() == res.screen.fingerprint() == man["fingerprint"]
    assert np.array_equal(art.probe_w, res.screen.probe_w)
    assert (art.T_w, art.T_p, art.s_w, art.s_p) == (res.screen.T_w, res.screen.T_p,
                                                    res.screen.s_w, res.screen.s_p)
    op = json.loads(paths["operating_point"].read_text())
    assert op["fingerprint"] == art.fingerprint() and op["flags"] == []
    assert op["operating_point"]["metrics"]["n_harmful"] == 0
    assert op["provenance"]["selection_rule"]["not_searched"] == ["r_min", "ambiguity_mode"]
    assert man["provenance"]["probe"]["frame_cos_min"] == 0.80
    with pytest.raises(RefitError, match="committed artifact"):
        res.save(ga.ARTIFACT_JSON.parent, stem=ga.ARTIFACT_JSON.stem)
    assert GeoIdentityScreen.load(ga.ARTIFACT_JSON)[0].fingerprint() == COMMITTED_FINGERPRINT \
        if ga.ARTIFACT_JSON.exists() else True


def test_abtt_statistics_are_refitted_on_the_stores_records():
    from hnav.core.geometry import ABTTWhitening
    stores, vectors, res = planted_fit()
    stacked = np.vstack([vectors[s.name] / np.linalg.norm(vectors[s.name], axis=1,
                                                         keepdims=True) for s in stores])
    assert np.allclose(res.screen.abtt_mean, stacked.mean(axis=0), atol=1e-12)
    assert res.screen.abtt_components.shape == (2, stacked.shape[1])
    centred = stacked - stacked.mean(axis=0)
    top = np.linalg.svd(centred, compute_uv=False)[:2]
    assert np.linalg.norm(centred @ res.screen.abtt_components.T, axis=0) == pytest.approx(top)
    assert res.provenance["abtt"]["n_fit"] == len(stacked)
    # a whitening passed in is used as it is
    frozen = ABTTWhitening(n_components=1, min_fit_n=5).fit(stacked[:40])
    _, _, res2 = planted_fit(whitening=frozen)
    assert np.array_equal(res2.screen.abtt_mean, frozen.mean)
    assert res2.provenance["abtt"]["source"] == "passed in (not refitted)"
    with pytest.raises(RefitError, match="ABTT refused"):
        planted_fit(abtt_min_fit_n=10_000)


# ── hooks ────────────────────────────────────────────────────────────────────
def test_identity_hooks_change_nothing_but_the_flag():
    _, _, base = planted_fit()
    seen = []

    def same_vectors(V, store):
        seen.append(("v", store.name, V.shape))
        return V

    def cosine(V, store):
        seen.append(("s", store.name, V.shape))
        return V @ V.T
    _, vectors, hooked = planted_fit(vector_transform=same_vectors, pair_similarity=cosine)
    assert hooked.screen.fingerprint() == base.screen.fingerprint()
    assert hooked.operating_point == base.operating_point
    assert hooked.flags == ["alternative_similarity"]
    assert seen == [(k, n, vectors[n].shape) for n in ("p0", "p1") for k in ("v", "s")]
    assert hooked.provenance["hooks"]["pair_similarity"].endswith("cosine")


def test_pair_similarity_replaces_cosine_at_the_floors_and_on_the_grid():
    def shifted(V, store):                               # cosine minus 0.5
        return V @ V.T - 0.5
    with pytest.raises(RefitError, match="needs both"):  # nothing reaches 0.80 any more
        planted_fit(pair_similarity=shifted)
    _, _, base = planted_fit()
    _, _, res = planted_fit(pair_similarity=shifted, pool_cos_min=0.38,
                            probe_frame_cos_min=0.30,
                            grid=RefitGrid(cos_pair=(0.40, 0.42, 0.44)))
    assert res.screen.fingerprint() == base.screen.fingerprint()
    assert res.operating_point["metrics"] == base.operating_point["metrics"]
    assert res.operating_point["cos_pair"] == pytest.approx(
        base.operating_point["cos_pair"] - 0.5)
    with pytest.raises(RefitError, match="symmetric"):
        planted_fit(pair_similarity=lambda V, s: np.triu(V @ V.T))


def test_vector_transform_moves_the_screen_into_the_transformed_space():
    rng = np.random.default_rng(0)
    stores, vectors, base = planted_fit()
    dim = next(iter(vectors.values())).shape[1]
    perm = rng.permutation(dim)                          # a relabelling of the axes
    _, _, res = planted_fit(vector_transform=lambda V, s: V[:, perm])
    assert res.operating_point["metrics"] == base.operating_point["metrics"]
    assert np.array_equal(res.screen.probe_w, base.screen.probe_w[perm])
    s, V = stores[0], vectors["p0"] / np.linalg.norm(vectors["p0"], axis=1, keepdims=True)
    old, new = next(iter(s.conflicted_keys().values()))
    assert res.screen.margins_pair(V[old][perm], V[new][perm]) \
        == pytest.approx(base.screen.margins_pair(V[old], V[new]), abs=1e-9)


# ── inputs ───────────────────────────────────────────────────────────────────
def test_nli_table_gives_the_callable_s_result_and_a_gap_raises():
    stores, vectors, base = planted_fit()

    class Everything(dict):
        def __contains__(self, key):
            return True

        def __getitem__(self, key):
            assert key[0] < key[1]
            return 0.95
    res = refit(stores, vectors, {s.name: Everything() for s in stores},
                probe_fitter=sign_probe, abtt_components=2, abtt_min_fit_n=10)
    assert res.screen.fingerprint() == base.screen.fingerprint()
    assert res.operating_point == base.operating_point
    with pytest.raises(RefitError, match="lacks .* needed pairs"):
        refit(stores, vectors, {s.name: {} for s in stores},
              probe_fitter=sign_probe, abtt_components=2, abtt_min_fit_n=10)
    with pytest.raises(RefitError, match="not a probability"):
        refit(stores, vectors, lambda s, pairs: [1.5] * len(pairs),
              probe_fitter=sign_probe, abtt_components=2, abtt_min_fit_n=10)


def test_nli_decides_when_it_can_tell_the_subjects_apart():
    """With every pair screened in, a verifier that passes only true version
    pairs still gives a harmless point: the NLI leg is really consulted."""
    built = [planted(f"p{i}", 100 + i, inseparable=True) for i in range(2)]
    stores = [s for s, _ in built]
    versions = {s.name: set(s.conflicted_keys().values()) for s in stores}
    asked = []

    def exact(store, pairs):
        asked.extend(pairs)
        return [0.95 if p in versions[store.name] else 0.01 for p in pairs]
    res = refit(stores, {s.name: V for s, V in built}, exact, probe_fitter=sign_probe,
                abtt_components=2, abtt_min_fit_n=10,
                grid=RefitGrid(cos_pair=(0.9,), nli_contradiction=(0.9,), tau=(-1e6,)))
    m = res.operating_point["metrics"]
    assert (m["tp"], m["fp"], m["n_harmful"]) == (2 * N_REL * KEYS, 0, 0)
    assert all(a < b for a, b in asked) and res.provenance["n_nli_pairs_asked"] == len(asked)


def test_bad_inputs_are_refused():
    built = [planted(f"p{i}", 100 + i) for i in range(2)]
    stores = [s for s, _ in built]
    vectors = {s.name: V for s, V in built}
    kw = dict(probe_fitter=sign_probe, abtt_components=2, abtt_min_fit_n=10)
    with pytest.raises(RefitError, match="no vectors for store 'p1'"):
        refit(stores, {"p0": vectors["p0"]}, rubber_stamp, **kw)
    with pytest.raises(RefitError, match="vectors for"):
        refit(stores, {**vectors, "p1": vectors["p1"][:-1]}, rubber_stamp, **kw)
    bad = vectors["p1"].copy()
    bad[3] = 0.0
    with pytest.raises(RefitError, match="zero vector"):
        refit(stores, {**vectors, "p1": bad}, rubber_stamp, **kw)
    with pytest.raises(RefitError, match="names repeat"):
        refit([stores[0], stores[0]], vectors, rubber_stamp, **kw)
    with pytest.raises(RefitError, match="holds 0 pairs"):
        refit(stores, vectors, rubber_stamp, pool_cos_min=0.9999,
              grid=RefitGrid(cos_pair=(0.9999,)), **kw)
    with pytest.raises(ValueError):
        refit(stores, vectors, rubber_stamp, grid=RefitGrid(tau=("nan",)), **kw)


def test_a_cell_that_would_ask_for_too_many_nli_pairs_is_skipped_and_flagged():
    _, _, base = planted_fit()
    _, _, res = planted_fit(max_group_pairs=0)          # any group at all is too many
    assert "cells_skipped_group_too_large" in res.flags
    skipped = [c for c in res.cells if "skipped" in c]
    assert skipped and all("metrics" not in c and "max_group_pairs=0" in c["skipped"]
                           for c in skipped)
    # exactly the cells that formed a group in the unrestricted run
    formed = [(c["cos_pair"], c["tau"], c["nli_contradiction"]) for c in base.cells
              if c["metrics"]["n_pairs_nli"] > 0]
    assert [(c["cos_pair"], c["tau"], c["nli_contradiction"]) for c in skipped] == formed
    assert len(skipped) == len(res.cells)               # here that is every cell
    assert res.operating_point is None
    assert res.flags == ["cells_skipped_group_too_large", "no_cell_scored"]


def test_a_test_store_is_never_fitted_on(tmp_path):
    build_toy(tmp_path / "t", store="test", split="test")
    store = load_store(tmp_path / "t")
    with pytest.raises(RefitError, match="never fitted on a test store"):
        refit([store], {"test": np.eye(len(store))}, rubber_stamp)


# ── smoke: toy generated stores, HashEmbedder, StubNLI ───────────────────────
SMOKE = dict(pool_cos_min=-1.0, probe_frame_cos_min=None, abtt_components=4,
             abtt_min_fit_n=50,
             grid=RefitGrid(cos_pair=(-1.0, 0.0), nli_contradiction=(0.5, 0.9),
                            tau=(-0.5, 0.0, 0.5)))


@pytest.fixture()
def toy_stores(tmp_path):
    for name, seed in (("cal1", 21), ("cal2", 22)):
        build_toy(tmp_path / name, store=name, seed=seed)
    return [load_store(tmp_path / n) for n in ("cal1", "cal2")], tmp_path


def test_smoke_refit_on_toy_generated_stores(toy_stores, tmp_path):
    pytest.importorskip("sklearn")
    stores, _ = toy_stores
    emb = HashEmbedder()
    vectors = {s.name: emb.encode(list(s.texts)) for s in stores}
    nli = rf.nli_from_client(StubNLI())
    res = refit(stores, vectors, nli, **SMOKE)

    dim = emb.dim
    assert res.screen.probe_w.shape == (dim,) and res.screen.abtt_mean.shape == (dim,)
    assert res.screen.abtt_components.shape == (4, dim)
    assert np.allclose(res.screen.abtt_components @ res.screen.abtt_components.T, np.eye(4))
    n_pairs = sum(len(s) * (len(s) - 1) // 2 for s in stores)
    n_versions = sum(len(s.conflicted_keys()) for s in stores)
    assert res.anchor["n_pool_pairs"] == n_pairs          # floor -1: every pair is in the pool
    assert res.anchor["n_pool_version_pairs"] == n_versions
    assert res.provenance["probe"]["n_pos_edits"] == n_versions
    assert res.provenance["probe"]["n_neg_edits"] == sum(
        int(s.pair_table().hard_negative.sum()) for s in stores)
    assert len(res.cells) == 2 * 2 * 3 and all("metrics" in c for c in res.cells)

    # the fitting pairs, scored one at a time by the returned screen
    cw, pr, pos, ok = [], [], [], []
    for s in stores:
        V = vectors[s.name].astype(np.float64)
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        t = s.pair_table()
        vals = nli(s, list(zip(t.ia.tolist(), t.ib.tolist())))
        for a, b, p, v in zip(t.ia, t.ib, t.positive, vals):
            mw, mp = res.screen.margins_pair(V[a], V[b])
            cw.append(mw * res.screen.s_w + res.screen.T_w)
            pr.append(mp * res.screen.s_p + res.screen.T_p)
            pos.append(bool(p)); ok.append(v >= 0.90)
    cw, pr, pos, ok = map(np.array, (cw, pr, pos, ok))
    assert cw.min() - 1e-9 <= res.screen.T_w <= cw.max() + 1e-9      # anchors inside the data
    assert pr.min() - 1e-9 <= res.screen.T_p <= pr.max() + 1e-9
    assert (res.screen.s_w, res.screen.s_p) == pytest.approx((cw.std(ddof=1), pr.std(ddof=1)))
    admitted = ok & (cw >= res.screen.T_w) & (pr >= res.screen.T_p)
    assert not (admitted & ~pos).any()                    # zero false positives at the anchor
    assert (admitted & pos).sum() / pos.sum() == pytest.approx(
        res.anchor["anchor_zero_fp_recall"])
    assert ok[pos].sum() > 0 and ok[~pos].sum() > 0       # the stub passes both kinds

    if res.operating_point is not None:
        assert res.operating_point["metrics"]["n_harmful"] == 0
        assert res.operating_point["metrics"]["tp"] > 0
    else:
        assert {"no_zero_harm_point", "no_point_with_recall"} & set(res.flags)
    paths = res.save(tmp_path / "out", stem="smoke")
    assert GeoIdentityScreen.load(paths["screen"])[0].fingerprint() == res.screen.fingerprint()


def test_smoke_command_line_writes_smoke_named_files(toy_stores, capsys):
    pytest.importorskip("sklearn")
    stores, root = toy_stores
    out = root / "refit"
    code = rf.main(["--stores", str(root / "cal1"), str(root / "cal2"), "--out", str(out),
                    "--smoke-embedder", "--stub-nli", "--pool-cos-min=-1",
                    "--probe-frame-cos-min=-1", "--abtt-components", "4",
                    "--abtt-min-fit-n", "50", "--cos-grid=-1,0", "--nli-grid=0.5,0.9",
                    "--tau-grid=-0.5,0,-0.2:0.4"])
    assert code in (0, 2)
    printed = json.loads(capsys.readouterr().out)
    assert (code == 0) == (printed["operating_point"] is not None)
    art, man = GeoIdentityScreen.load(out / "geo_identity_screen_refit_SMOKE.json")
    assert art.fingerprint() == printed["fingerprint"]
    assert man["provenance"]["smoke"] is True and man["provenance"]["embedder"] == "HashEmbedder"
    op = json.loads((out / "geo_identity_screen_refit_SMOKE_operating_point.json").read_text())
    assert op["provenance"]["grid"]["tau"] == [-0.5, 0.0, "-0.2:0.4"]
    assert [f["name"] for f in op["provenance"]["fit_stores"]] == ["cal1", "cal2"]
    assert len(list(out.glob("nli_table_cal*_*.json"))) == 2
    # a second run reads the verifier's table from disk and gives the same screen
    assert rf.main(["--stores", str(root / "cal1"), str(root / "cal2"), "--out", str(out),
                    "--smoke-embedder", "--stub-nli", "--pool-cos-min=-1",
                    "--probe-frame-cos-min=-1", "--abtt-components", "4",
                    "--abtt-min-fit-n", "50", "--cos-grid=-1,0", "--nli-grid=0.5,0.9",
                    "--tau-grid=-0.5,0,-0.2:0.4"]) == code
    assert json.loads(capsys.readouterr().out)["fingerprint"] == printed["fingerprint"]
    assert rf.main(["--stores", str(root / "missing"), "--out", str(out)]) == 1

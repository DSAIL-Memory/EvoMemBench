"""Synthetic bed — the generator and the evaluation are checked against cases
whose answer is known by construction. The bed is a SIMULATION: these tests
establish that it computes what it says, not that it resembles real
embeddings.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from hnav.geometry_filter import identity_candidates as ic
from hnav.geometry_filter import synthetic_bed as sb

SMALL = sb.BedConfig(dim=64, n_rel_seen=4, n_rel_unseen=2, keys_per_relation=12,
                     uniques_per_relation=4, twins_per_relation=8, value_rank=6,
                     k_frame=3, k_value=6, k_neighbours=4)
# every assumption a subspace method needs holds exactly: frames and values are
# shared by all relations, nothing is idiosyncratic, nothing is noisy
IDEAL = dataclasses.replace(SMALL, frame_relation_specificity=0.0, frame_interaction=0.0,
                            value_relation_specificity=0.0, noise_norm=0.0,
                            common_spread=0.0, unit_normalise=False)


def _stores(cfg, seed=3):
    rng = np.random.default_rng(seed)
    world = sb.World(cfg, rng)
    seen = np.flatnonzero(world.seen)
    return (world, sb.make_store(world, rng, seen, "fit", template=True),
            sb.make_store(world, rng, seen, "fit", twins=True),
            sb.make_store(world, rng, np.arange(world.n_rel), "eval"))


def test_store_counts_follow_the_configuration():
    world, template, dev, ev = _stores(SMALL)
    per_rel = SMALL.keys_per_relation * (2 + SMALL.lookalikes_per_key) + SMALL.uniques_per_relation
    assert len(template["V"]) == len(dev["V"]) == 4 * per_rel
    assert len(ev["V"]) == 6 * per_rel
    t = ev["table"]
    assert (t["category"] == ic.VERSION_DIFF).sum() == 6 * 6      # half of 12 keys, 6 relations
    assert (t["category"] == ic.VERSION_SAME).sum() == 6 * 6
    assert np.isin(t["category"], ic.NEGATIVE_CATEGORIES).sum() == 2 * 6 * 12
    assert (template["table"]["category"] == ic.VERSION_DIFF).sum() == 0
    assert dev["twins"][0].shape == (4 * 8, 64) and template["twins"][0].shape == (0, 64)
    assert set(np.unique(t["relation"][~t["seen"]]).tolist()) == {4, 5}
    assert np.allclose(np.linalg.norm(ev["V"], axis=1), 1.0)
    # a look-alike pair is marked same-value for exactly one of its two pairs, or none
    look = np.isin(t["category"], (ic.LOOK_OLD, ic.LOOK_NEW))
    assert t["pair_shares_value"][look].sum() * 2 == look.sum()
    assert not t["pair_shares_value"][t["category"] == ic.LOOK_NONE].any()


def test_generated_differences_have_the_planted_structure():
    """Without noise: a same-frame version pair differs inside its relation's
    value span only; a frame twin differs inside the span of frame-vector
    differences only; a look-alike pair that shares the value and (by chance)
    the frame differs by two subjects, squared norm 2·subject_norm² on average."""
    world, _, dev, _ = _stores(IDEAL)
    t, V = dev["table"], dev["V"]
    for n in np.flatnonzero(t["category"] == ic.VERSION_SAME)[:10]:
        rel = int(t["relation"][n])
        span = ic.SubspaceRemoval(ic.orthonormal_union(world.value_shared, world.value_rel[rel]))
        d = V[t["ib"][n]] - V[t["ia"][n]]
        assert np.linalg.norm(d) > 0.1
        assert np.linalg.norm(span.apply(d)) < 1e-10
    frame_diffs = (world.frame[:, 1:, :] - world.frame[:, :1, :]).reshape(-1, IDEAL.dim)
    fspan = ic.SubspaceRemoval(ic.top_right_singular(frame_diffs, IDEAL.n_frames))
    A, B = dev["twins"]
    assert fspan.rank == IDEAL.n_frames - 1               # frames shared by all relations
    assert np.abs(fspan.apply(B - A)).max() < 1e-10
    assert np.linalg.norm(B - A, axis=1).min() > 0.1
    same_val = np.isin(t["category"], ic.NEGATIVE_CATEGORIES) & t["pair_shares_value"]
    D = fspan.apply(V[t["ib"][same_val]] - V[t["ia"][same_val]])
    got = float((D ** 2).sum(axis=1).mean())
    assert got == pytest.approx(2.0 * IDEAL.subject_norm ** 2, rel=0.15)


def test_when_every_assumption_holds_frame_and_value_removal_is_exact():
    """The planted truth of the whole pipeline: in the ideal world the
    frame+value-removed cosine of every version pair is exactly 1, on unseen
    relations as well, and no look-alike reaches it."""
    _, template, dev, ev = _stores(IDEAL)
    scorers, info = sb.build_scorers(IDEAL, template, dev, ev)
    assert info["frame_rank"] == 3 and info["value_rank"] == 6
    t = ev["table"]
    pos = np.isin(t["category"], ic.POSITIVE_CATEGORIES)
    s = scorers["frame_value_removed_cos"].score_pairs(ev["V"], t["ia"], t["ib"])
    assert np.allclose(s[pos], 1.0, atol=1e-9)
    assert s[~pos].max() < 0.9
    # value removal alone is exact for same-frame pairs and not for the others
    s2 = scorers["value_complement_cos"].score_pairs(ev["V"], t["ia"], t["ib"])
    assert np.allclose(s2[t["category"] == ic.VERSION_SAME], 1.0, atol=1e-9)
    assert s2[t["category"] == ic.VERSION_DIFF].max() < 1.0 - 1e-3
    # frame removal alone leaves the value change: version pairs are not identical
    s3 = scorers["frame_removed_cos"].score_pairs(ev["V"], t["ia"], t["ib"])
    assert s3[pos].max() < 1.0 - 1e-4


def test_when_values_are_relation_specific_value_removal_cannot_reach_unseen_relations():
    """The opposite planted world: every relation has its own value span. The
    value subspace fitted on seen relations removes nothing of an unseen
    relation's value change beyond chance overlap, so same-frame version pairs
    of unseen relations keep a cosine below 1 while seen ones are exact
    (value rank 6 x 4 seen relations = 24 directions, all fitted)."""
    cfg = dataclasses.replace(IDEAL, value_relation_specificity=1.0, k_value=24)
    _, template, dev, ev = _stores(cfg)
    scorers, info = sb.build_scorers(cfg, template, dev, ev)
    assert info["value_rank"] == 24
    t = ev["table"]
    s = scorers["value_complement_cos"].score_pairs(ev["V"], t["ia"], t["ib"])
    same = t["category"] == ic.VERSION_SAME
    assert np.allclose(s[same & t["seen"]], 1.0, atol=1e-9)
    assert s[same & ~t["seen"]].max() < 1.0 - 1e-3


def test_today_screen_anchor_is_a_zero_false_positive_point_of_its_template_store():
    _, template, _, _ = _stores(SMALL)
    screen = sb.fit_today_screen(template, SMALL)
    t, V = template["table"], template["V"]
    s = np.array([screen.score_pair(V[i], V[j]) for i, j in zip(t["ia"], t["ib"])])
    neg = np.isin(t["category"], ic.NEGATIVE_CATEGORIES)
    assert (s[neg] >= 0).sum() == 0
    assert (s[~neg] >= 0).mean() > 0.5
    assert screen.abtt_components.shape == (max(1, round(0.05 * 64)), 64)


def test_run_once_is_deterministic_and_its_cells_match_an_independent_count():
    a = sb.run_once(SMALL, 5)
    b = sb.run_once(SMALL, 5)
    assert a == b
    assert a["simulation"] is True
    # recompute one cell from scratch
    rng = np.random.default_rng(5)
    world = sb.World(SMALL, rng)
    seen = np.flatnonzero(world.seen)
    sb.make_store(world, rng, seen, "fit", template=True)
    sb.make_store(world, rng, seen, "fit", twins=True)
    ev = sb.make_store(world, rng, np.arange(world.n_rel), "eval")
    t = ev["table"]
    U = ev["V"]
    cos = np.einsum("ij,ij->i", U[t["ia"]], U[t["ib"]])
    pos = cos[(t["category"] == ic.VERSION_DIFF) & ~t["seen"] & (t["kind"] == "person")]
    neg = cos[np.isin(t["category"], ic.NEGATIVE_CATEGORIES) & ~t["seen"] & (t["kind"] == "person")]
    want_auc = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
    cell = a["scorers"]["raw_cos"]["cells"]["diff/unseen/person"]
    assert cell["auroc"] == pytest.approx(want_auc, abs=1e-12)
    assert cell["recall_at_zero_fp"] == pytest.approx(np.mean(pos > neg.max()), abs=1e-12)
    assert cell["n_pos"] == len(pos) and cell["n_neg"] == len(neg)


def test_tables_carry_the_simulation_disclaimer():
    res = sb.sweep(SMALL, seeds=(1, 2), grid=(("frame_norm", (0.4,)),))
    md = sb.tables_markdown(res)
    assert md.count(sb.DISCLAIMER) >= 2
    assert "SIMULATION" in md.splitlines()[0]
    assert res["simulation"] is True and res["default"]["simulation"] is True
    assert len(res["sweep"]) == 1 and res["sweep"][0]["knob"] == "frame_norm"
    assert "| frame_norm = 0.4 |" in md


def test_sparse_value_bases_are_orthonormal_and_leave_coordinates_untouched():
    rng = np.random.default_rng(0)
    B = sb._sparse_orthonormal_rows(rng, 6, 64, 0.75)
    assert np.allclose(B @ B.T, np.eye(6), atol=1e-12)
    assert (np.abs(B).sum(axis=0) > 0).sum() == 16          # (1 - 0.75) * 64 coordinates
    cfg = dataclasses.replace(IDEAL, value_axis_sparsity=0.75)
    world, _, dev, _ = _stores(cfg)
    t = dev["table"]
    n = np.flatnonzero(t["category"] == ic.VERSION_SAME)[0]
    rel = int(t["relation"][n])
    d = dev["V"][t["ib"][n]] - dev["V"][t["ia"][n]]
    untouched = (np.abs(world.value_shared).sum(axis=0) == 0) & \
                (np.abs(world.value_rel[rel]).sum(axis=0) == 0)
    assert untouched.sum() >= 64 - 32 and np.abs(d[untouched]).max() < 1e-12


def test_default_world_is_unchanged_by_the_knob_added_later():
    """value_axis_sparsity = 0 must take the original code path: the first
    run's numbers are reproduced only if the random stream is identical."""
    a = sb.run_once(SMALL, 9)
    b = sb.run_once(dataclasses.replace(SMALL, value_axis_sparsity=0.0), 9)
    assert a == b
    c = sb.run_once(dataclasses.replace(SMALL, value_axis_sparsity=0.5), 9)
    assert c["scorers"]["raw_cos"]["cells"] != a["scorers"]["raw_cos"]["cells"]

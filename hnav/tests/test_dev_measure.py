"""The development measurement (``hnav/stage1/dev_measure.py``).

Three kinds of check:
  * known answers: a planted store whose cosines are a closed form of what two
    records share (subject, value, frame, relation) gives the class scores, the
    visibility counts and the deletions that the form predicts;
  * independent computation: the store-level gate replay against
    ``ReadGate.decide`` itself, the harm account against
    ``construction_labels.deletion_account``, the vectorised screen margins
    against the screen pair by pair;
  * the smoke path end to end on a store made by the generator (hash vectors,
    stub NLI: structure only), its stamp, and the refusals.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
from pathlib import Path

import numpy as np
import pytest

from hnav.core.read_gate import GateThresholds, NLIScores, ReadGate
from hnav.core.supersession import RULES
from hnav.core.types import MemoryRecord
from hnav.geometry_filter.geo_artifact import GeoIdentityScreen
from hnav.stage1 import dev_measure as dm

REPO = Path(__file__).resolve().parents[2]
TOY = REPO / "hnav/tests/fixtures/genset_toy"
BENCHMARK = REPO / "In-Episode-Knowledge/INEP-KNOW/MemoryAgentBench/data/Conflict_Resolution.json"

# squared weights of the planted vectors: cosine = sum of the weights of what is shared
A_SUBJECT, B_VALUE, C_FRAME, D_RELATION = 0.5, 0.1, 0.2, 0.2


class PassAll:
    """An NLI that verifies every pair (the measured blindness to the subject)."""

    def score_pairs(self, pairs):
        return [NLIScores(0.0, 0.0, 1.0) for _ in pairs]


class HashNLI:
    """Deterministic and arbitrary: about half of the pairs pass, the same in
    both directions."""

    def score_pairs(self, pairs):
        out = []
        for p, h in pairs:
            key = "|".join(sorted((p, h)))
            c = 0.95 if hashlib.sha256(key.encode()).digest()[0] % 2 else 0.2
            out.append(NLIScores(0.0, 1.0 - c, c))
        return out


# ── the planted store ────────────────────────────────────────────────────────
def planted():
    """Four conflicted keys (K1, K2 in one frame; K3, K4 in two), two
    look-alikes of K1 and K3 that share the OLD value and come last (one takes
    the key's frame, one has its own), and three unrelated records."""
    recs = []

    def add(subject, value, frame, **kw):
        recs.append({"text": f"{subject} / {value} / {frame}", "serial": 10 * len(recs),
                     "key": kw.pop("key", subject), "value": value, "relation": "r",
                     "seen": True, "value_type": "other", "_s": subject, "_v": value,
                     "_f": frame, **kw})
        return len(recs) - 1

    for k, fc in (("K1", "same"), ("K2", "same"), ("K3", "different"), ("K4", "different")):
        add(k, f"{k}-old", f"{k}-f", frame_condition=fc)
        add(k, f"{k}-new", f"{k}-f" if fc == "same" else f"{k}-g", frame_condition=fc)
    for u in ("U1", "U2", "U3"):
        add(u, f"{u}-v", f"{u}-f")
    l1 = add("L1", "K1-old", "K1-f", lookalike_of="K1", shares="old")     # key frame
    l3 = add("L3", "K3-old", "L3-f", lookalike_of="K3", shares="old")     # own frame
    frame_shared = {(0, l1): True, (1, l1): True, (4, l3): False, (5, l3): False}
    axes: dict = {}

    def axis(name):
        return axes.setdefault(name, len(axes))

    for r in recs:
        r["_axes"] = (axis("s:" + r["_s"]), axis("v:" + r["_v"]), axis("f:" + r["_f"]),
                      axis("relation"))
    V = np.zeros((len(recs), len(axes)))
    for i, r in enumerate(recs):
        for a, w in zip(r["_axes"], (A_SUBJECT, B_VALUE, C_FRAME, D_RELATION)):
            V[i, a] = np.sqrt(w)
    return dm.planted_store("planted", recs, frame_shared), V, recs


def closed_form(a: dict, b: dict) -> float:
    return (A_SUBJECT * (a["_s"] == b["_s"]) + B_VALUE * (a["_v"] == b["_v"])
            + C_FRAME * (a["_f"] == b["_f"]) + D_RELATION)


def test_planted_vectors_have_the_closed_form_cosines():
    store, V, recs = planted()
    assert np.allclose(np.linalg.norm(V, axis=1), 1.0)
    G = V @ V.T
    for i, j in itertools.combinations(range(len(recs)), 2):
        assert G[i, j] == pytest.approx(closed_form(recs[i], recs[j]), abs=1e-12)


def test_classes_come_from_construction_and_their_scores_are_the_closed_form():
    store, V, recs = planted()
    res = dm.measure(store, V, PassAll(), settings=dm.Settings(pool_floor=0.25, cos_pair=0.45))
    assert res["store"]["pair_classes"] == {
        "lookalike_old_value_key_frame": 2, "lookalike_old_value_own_frame": 2,
        "same_relation_other": 13 * 12 // 2 - 8, "version_diff_frame": 2,
        "version_same_frame": 2}
    raw = res["distributions"]["raw"]["all"]
    # same subject + same frame + relation; same subject + relation
    assert (raw["version_same_frame"]["min"], raw["version_same_frame"]["max"]) == \
        pytest.approx((0.9, 0.9))
    assert (raw["version_diff_frame"]["min"], raw["version_diff_frame"]["max"]) == \
        pytest.approx((0.7, 0.7))
    # L1 against K1-old: value + frame + relation = 0.5; against K1-new: frame + relation
    assert (raw["lookalike_old_value_key_frame"]["min"],
            raw["lookalike_old_value_key_frame"]["max"]) == pytest.approx((0.4, 0.5))
    # L3 against K3-old: value + relation = 0.3; against K3-new: relation only
    assert (raw["lookalike_old_value_own_frame"]["min"],
            raw["lookalike_old_value_own_frame"]["max"]) == pytest.approx((0.2, 0.3))
    assert raw["same_relation_other"]["max"] == pytest.approx(0.2)
    # the order the design is meant to produce, and the reworded pairs' place in it
    au = res["distributions"]["raw"]["auroc"]
    assert au["version_same_frame"]["all_lookalikes"] == 1.0
    assert au["version_diff_frame"]["all_lookalikes"] == 1.0
    assert au["version_diff_frame"]["same_relation_other"] == 1.0
    # CSLS and the local margin are computed, finite, and keep the version pairs on top
    for name in ("csls_raw", "margin_raw", "whitened_store"):
        d = res["distributions"][name]["all"]
        assert d["version_same_frame"]["n"] == 2 and np.isfinite(d["version_same_frame"]["min"])
    assert res["distributions"]["margin_raw"]["auroc"]["version_same_frame"][
        "same_relation_other"] == 1.0


def test_visibility_counts_each_stage():
    store, V, _ = planted()
    res = dm.measure(store, V, PassAll(), settings=dm.Settings(pool_floor=0.25, cos_pair=0.45))
    vis = res["visibility"]
    assert vis["version_same_frame"] == {
        "n": 2, "in_pool": 2, "below_pool_floor": 0, "raw_ge_0.88": 2, "raw_ge_0.90": 2,
        "raw_ge_0.94": 0, "n_with_nli": 2, "nli_pass": 2}
    assert vis["version_diff_frame"]["raw_ge_0.88"] == 0          # 0.7: invisible at 0.88
    assert vis["version_diff_frame"]["in_pool"] == 2
    assert vis["lookalike_old_value_own_frame"]["below_pool_floor"] == 1   # the 0.2 pair
    assert vis["same_relation_other"]["in_pool"] == 0
    assert vis["same_relation_other"]["n_with_nli"] == 0          # never put to the NLI
    assert res["pool"]["n_pairs"] == 2 + 2 + 2 + 1                # 0.9, 0.7, 0.5/0.4, 0.3


def test_grid_deletions_on_the_planted_store_are_the_known_ones():
    store, V, _ = planted()
    res = dm.measure(store, V, PassAll(), settings=dm.Settings(pool_floor=0.25, cos_pair=0.45))
    cells = {(c["similarity"], c["screen"], c["point"], c["rule"], c["guard"]): c
             for c in res["cells"]}
    assert len(cells) == len(res["cells"])
    assert {c["screen"] for c in res["cells"]} == {"none"}
    for rule in RULES:
        for point in ("0.80", "0.84", "0.90"):                    # only the 0.9 pairs are edges
            c = cells[("raw", "none", point, rule, "none")]
            assert (c["superseded_deleted"], c["harmful"], c["same_value"]) == (2, 0, 0)
            assert (c["recall_same_frame"], c["recall_diff_frame"]) == (1.0, 0.0)
            assert c["recall"] == 0.5 and c["n_edges"] == 2
        c = cells[("raw", "none", "0.92", rule, "none")]
        assert (c["n_deleted"], c["n_edges"]) == (0, 0)
    # a scaled score at a grid point admits as many pool pairs as raw cosine does there
    for sname in res["similarities"]:
        for point in ("0.80", "0.90", "0.92"):
            assert cells[(sname, "none", point, "component", "none")]["n_edges"] == \
                cells[("raw", "none", point, "component", "none")]["n_edges"]
    # 13 records: the budget of 0.5 pairs per record is the 7th best pool pair = all 7;
    # then L1 (latest, 0.5 to K1-old, 0.4 to K1-new) joins K1 and L3 (0.3) joins K3
    b = cells[("raw", "none", "budget_0.5", "component", "none")]
    assert b["n_edges"] == 7 and b["threshold"] == pytest.approx(0.3)
    assert (b["superseded_deleted"], b["harmful"]) == (4, 2)      # K1-new and K3-new erased
    assert b["harmful_multi_record_key"] == 2 and b["harmful_single_record_key"] == 0
    m = cells[("raw", "none", "budget_0.5", "mutual_nearest", "none")]
    assert (m["superseded_deleted"], m["harmful"]) == (4, 0)
    assert (m["recall_same_frame"], m["recall_diff_frame"]) == (1.0, 1.0)
    # guards never add a deletion
    for (sname, scr, point, rule, guard), c in cells.items():
        if guard != "none":
            assert c["n_deleted"] <= cells[(sname, scr, point, rule, "none")]["n_deleted"]


def test_operating_point_replay_reproduces_key_erasure_and_its_repair():
    """cos_pair 0.45: edges are the version pairs (0.9, 0.7) and L1 - K1-old
    (0.5). L1 is the latest record, so today's rule deletes both versions of K1;
    K1-new is the harmful one. A per-record rule keeps it."""
    store, V, recs = planted()
    res = dm.measure(store, V, PassAll(), settings=dm.Settings(pool_floor=0.25, cos_pair=0.45))
    rules = res["operating_point"]["rules"]
    assert (rules["component"]["superseded_deleted"], rules["component"]["harmful"]) == (4, 1)
    assert rules["component"]["harmful_records"][0]["text"] == recs[1]["text"]
    assert rules["component"]["harmful_records"][0]["records_of_key"] == 2
    for rule in ("nearest_partner", "mutual_nearest", "best_earlier"):
        assert (rules[rule]["superseded_deleted"], rules[rule]["harmful"]) == (4, 0)
    # inside the component the gate also verifies K1-new - L1 (0.4, not a cosine edge):
    # a later partner exists (direct_edge), and once K1-old is matched to K1-new the
    # look-alike's one deletion falls on K1-new (one_to_one)
    assert rules["direct_edge"]["harmful"] == 1
    assert rules["one_to_one"]["harmful"] == 1


# ── independent computations ─────────────────────────────────────────────────
def random_store(seed: int, n: int = 36, dim: int = 12):
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((9, dim))
    V = centres[rng.integers(0, 9, n)] + 0.35 * rng.standard_normal((n, dim))
    serials = rng.permutation(n).tolist()
    recs = [{"text": f"record {seed}-{i}", "serial": int(serials[i]), "key": f"k{i % 20}",
             "value": f"v{i % 7}", "relation": f"r{i % 3}"} for i in range(n)]
    return dm.planted_store(f"random{seed}", recs), V


def random_screen(dim: int, seed: int = 0) -> GeoIdentityScreen:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((dim, 3)))
    return GeoIdentityScreen(rng.standard_normal(dim), 0.1, 0.05 * rng.standard_normal(dim),
                             q.T, T_w=0.2, T_p=0.0, s_w=0.3, s_p=1.0)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("with_screen", [False, True])
def test_gate_replay_is_the_read_gate_on_the_whole_store(seed, with_screen):
    store, V = random_store(seed)
    U = dm.unit_rows(V)
    screen = random_screen(U.shape[1], seed) if with_screen else None
    tau = "-0.5:-0.2"
    recs = [MemoryRecord(id=f"fact:{s}", text=t, vector=U[i], version=s)
            for i, (s, t) in enumerate(zip(store.serials, store.texts))]
    thr = GateThresholds(nmargin=None, H_z=None, r_min=None, cos_pair=0.6,
                         nli_contradiction=0.9, ambiguity_mode="none")
    any_deleted = False
    for rule in RULES:
        gate = ReadGate(HashNLI(), thr, deletion_rule=rule,
                        pair_filter=screen.pair_filter(tau) if screen else None)
        want = {m for g in gate.decide(recs).groups for m in g.stale_ids}

        def passes(ia, ib):
            tw, tp = screen.parse_tau(tau)
            mw, mp = dm.screen_margins(screen, U, ia, ib)
            return (mw >= tw) & (mp >= tp)

        drop = dm.gate_replay(store, U @ U.T, passes if screen else None,
                              dm.PairNLI(HashNLI(), store.texts), 0.6, 0.9, rule)
        assert {f"fact:{store.serials[i]}" for i in drop} == want
        any_deleted = any_deleted or bool(want)
    assert any_deleted or with_screen          # the comparison is not of two empty sets


def test_screen_margins_agree_with_the_screen_pair_by_pair():
    rng = np.random.default_rng(5)
    U = dm.unit_rows(rng.standard_normal((20, 16)))
    U[7] = U[3]                                                   # identical vectors
    screen = random_screen(16, 1)
    ia, ib = np.triu_indices(20, k=1)
    mw, mp = dm.screen_margins(screen, U, ia, ib, chunk=7)
    for t, (i, j) in enumerate(zip(ia, ib)):
        want = screen.margins_pair(U[i], U[j])
        assert mw[t] == pytest.approx(want[0], abs=1e-10)
        assert mp[t] == pytest.approx(want[1], abs=1e-10)
    assert mw[(ia == 3) & (ib == 7)][0] == -np.inf


def test_abtt_refit_removes_the_mean_and_the_top_directions():
    rng = np.random.default_rng(2)
    U = dm.unit_rows(rng.standard_normal((30, 8)) + np.array([3.0] + [0.0] * 7))
    mean, comps, d = dm.fit_abtt(U, 3)
    assert d == 3 and np.allclose(comps @ comps.T, np.eye(3), atol=1e-10)
    assert np.allclose(mean, U.mean(axis=0))
    # the components are the leading eigenvectors of the centred covariance
    w, v = np.linalg.eigh(np.cov((U - mean).T))
    assert np.allclose(np.abs(comps @ v[:, ::-1][:, :3]), np.eye(3), atol=1e-8)
    W = dm.whiten_rows(U, mean, comps)
    assert np.allclose(np.linalg.norm(W, axis=1), 1.0)
    assert np.allclose(W @ comps.T, 0.0, atol=1e-10)
    # a store too small for the asked number of components gets fewer, not an error
    assert dm.fit_abtt(U[:4], 128)[2] == 2
    sims, _ = dm.similarity_matrices(U, screen=None, k=5, abtt_components=3)
    assert np.allclose(sims["whitened_store"], W @ W.T)


def toy_generated(tmp_path, name="dev1", twins=6):
    from hnav.labeling.genset import assemble as asm
    from hnav.labeling.genset.plan import DEV_SEEDS, PlanError, plan, plan_twins
    from hnav.labeling.genset.registry import load_registry
    from hnav.tests import test_genset_assemble as their
    toy = load_registry(TOY)
    seed = DEV_SEEDS[name]
    d = tmp_path / name
    try:
        rw = their.stand_in(plan(toy, "dev", name, seed, size="small"))
        out = asm.assemble(toy, "dev", name, seed, rw, chunker=their.fits,
                           generator=their.GEN, size="small")
        asm.write_outputs(d, out)
        if twins:
            tw = their.twin_stand_in(plan_twins(toy, "dev", name, seed, twins, size="small"))
            asm.write_outputs(d, asm.assemble_twins(toy, "dev", name, seed, twins, tw,
                                                    size="small", generator=their.GEN))
    except (asm.AssembleError, PlanError) as e:
        pytest.skip(f"the generator and the stand-in rewording of its own test disagree: {e}")
    return d


def test_generated_store_classes_and_account_against_the_label_adapter(tmp_path):
    from hnav.geometry_filter import construction_labels as CL
    d = toy_generated(tmp_path)
    store = dm.load_generated(d, TOY)
    labels = CL.load_store(d)
    assert store.kind == "generated" and len(store) == len(labels)
    assert set(store.value_type) <= {"person", "other"}
    # classes: every version pair carries its key's frame condition, every look-alike
    # pair its construction flag, and the counts are the pair files' own
    rows = {r["record_id"]: r for r in store.rows}
    serial = {r["record_id"]: int(r["serial"]) for r in store.rows}
    want: dict = {}
    for p in dm._read_csv(d / "pair_frame_labels.csv"):
        a, b = sorted((serial[p["record_id_a"]], serial[p["record_id_b"]]))
        if p["pair_type"] == "version":
            want[(a, b)] = "version_same_frame" if p["frame_shared"] == "yes" \
                else "version_diff_frame"
        else:
            look = rows[p["record_id_a"]]
            want[(a, b)] = (f"lookalike_{look['shares']}_value_"
                            + ("key_frame" if p["frame_shared"] == "yes" else "own_frame"))
    got = {(int(a), int(b)): c for a, b, c in zip(store.pairs["ia"], store.pairs["ib"],
                                                  store.pairs["cls"])
           if c.startswith(("version", "lookalike"))}
    assert got == want and want
    assert {"version_same_frame", "version_diff_frame"} <= set(want.values())
    # the harm account against construction_labels.deletion_account
    rng = random.Random(4)
    olds_same = [s for s in range(len(store)) if rows[store.rows[s]["record_id"]]["role"] == "old"
                 and store.rows[s]["frame_condition"] == "same"]
    for trial in range(40):
        drop = set(rng.sample(range(len(store)), rng.randint(0, len(store) // 2)))
        mine, theirs = dm.account(store, drop), CL.deletion_account(labels, drop)
        assert (mine["n_deleted"], mine["superseded_deleted"], mine["same_value"],
                mine["harmful"]) == (theirs["n_deleted"], theirs["n_superseded"],
                                     theirs["n_same_value"], theirs["n_harmful"])
        assert mine["deleted_same_frame"] == len(drop & set(olds_same))
        assert mine["n_same_frame"] + mine["n_diff_frame"] == mine["n_superseded_in_store"]
        assert sum(v["superseded_deleted"] for v in mine["by_seen"].values()) == \
            mine["superseded_deleted"]
        assert sum(v["harmful"] for v in mine["by_value_type"].values()) == mine["harmful"]


def test_cut_records_are_reported_apart():
    store, V, recs = planted()
    cut = dm.planted_store("cut", recs, cut=[1])                  # K1-new lost its serial
    a = dm.account(cut, {0, 1, 2})                                # K1 erased, K2-old deleted
    assert (a["superseded_deleted"], a["harmful"], a["n_superseded_in_store"]) == (2, 1, 4)
    assert a["excl_cut"] == {"n_superseded_in_store": 3, "superseded_deleted": 1,
                             "harmful": 0, "recall": pytest.approx(1 / 3)}
    assert dm.account(store, {0, 1, 2})["excl_cut"]["harmful"] == 1


# ── residual cases ───────────────────────────────────────────────────────────
def test_residual_cases_are_scored_one_by_one(tmp_path):
    store, V, recs = planted()
    store.name = "sh_6k"
    U = dm.unit_rows(V)
    path = tmp_path / "combined_replay.json"
    path.write_text(json.dumps({"residual_cases": {"raw_cosine|0.90|mutual_nearest": [
        {"store": "sh_6k", "deleted": recs[0]["text"], "partner": recs[1]["text"],
         "same_value": False, "raw_cosine": 0.9},
        {"store": "sh_6k", "deleted": recs[0]["text"], "partner": recs[11]["text"],
         "same_value": True, "raw_cosine": 0.5},
        {"store": "sh_6k", "deleted": "not in the store.", "partner": recs[1]["text"]},
        {"store": "sh_32k", "deleted": recs[0]["text"], "partner": recs[1]["text"]}]}}))
    out = dm.score_residual_cases(store, U, None, None, dm.PairNLI(PassAll(), store.texts),
                                  cos_pair=0.8, nli_threshold=0.9, path=path)
    e = out["settings"]["raw_cosine|0.90|mutual_nearest"]
    assert (e["n"], e["n_scored"], e["n_surviving"], e["n_stopped_by_cos_pair"]) == (3, 2, 1, 1)
    assert e["max_abs_raw_cosine_difference"] == pytest.approx(0.0, abs=1e-12)
    assert e["cases"][0]["survives_the_real_method"] and e["cases"][1]["stopped_by"] == [
        "cos_pair"]
    assert e["cases"][2]["status"] == "sentence_not_found"
    # with a screen: the pair is stopped exactly when the screen's own margins say so
    screen = random_screen(U.shape[1], 3)
    out = dm.score_residual_cases(store, U, screen, "0.0", dm.PairNLI(PassAll(), store.texts),
                                  cos_pair=0.8, nli_threshold=0.9, path=path)
    c = out["settings"]["raw_cosine|0.90|mutual_nearest"]["cases"][0]
    mw, mp = screen.margins_pair(U[0], U[1])
    assert c["passes_screen"] == (mw >= 0 and mp >= 0)
    assert c["cos_w_margin"] == pytest.approx(mw) and c["probe_margin"] == pytest.approx(mp)


# ── the keep-or-drop table ───────────────────────────────────────────────────
def fake_cell(store, point, harmful, sup, diff, rule="mutual_nearest", n_sup=10, n_diff=4):
    return {"store": store, "similarity": "raw", "screen": "none", "rule": rule,
            "guard": "none", "point": point, "placed": True, "threshold": float(point),
            "n_superseded_in_store": n_sup, "superseded_deleted": sup, "harmful": harmful,
            "same_value": 0, "n_same_frame": n_sup - n_diff,
            "deleted_same_frame": sup - diff, "n_diff_frame": n_diff,
            "deleted_diff_frame": diff, "excl_cut": {"harmful": harmful}}


def fake_result(name, kind, cells, today_sup, today_diff, n_sup=10, n_diff=4):
    today = fake_cell(name, "0.94", 0, today_sup, today_diff, "component", n_sup, n_diff)
    return {"store": {"name": name, "kind": kind}, "cells": cells,
            "operating_point": {"rules": {"component": today}}}


def test_summary_applies_the_three_number_criterion():
    dev = fake_result("dev1", "generated", [
        fake_cell("dev1", "0.84", 1, 9, 4),       # most recall, but one harmful deletion
        fake_cell("dev1", "0.88", 0, 8, 3),       # harmless, reworded recall 3/4 > 1/4
        fake_cell("dev1", "0.94", 0, 6, 1),       # harmless, but no gain on reworded pairs
    ], today_sup=6, today_diff=1)
    cal = fake_result("sh_6k", "benchmark", [
        fake_cell("sh_6k", "0.84", 0, 9, 0, n_diff=0),
        fake_cell("sh_6k", "0.88", 0, 7, 0, n_diff=0),
        fake_cell("sh_6k", "0.94", 0, 6, 0, n_diff=0),
    ], today_sup=7, today_diff=0, n_diff=0)
    s = dm.summarise([dev, cal])
    (row,) = s["table"]
    assert row["keep"] is True and row["points_meeting"] == ["0.88"]
    assert row["shown"]["point"] == "0.88"
    assert (row["shown"]["harm_dev"], row["shown"]["harm_cal"]) == (0, 0)
    assert row["shown"]["recall_cal"] == 0.7 and row["shown"]["recall_reworded"] == 0.75
    by_point = {p["point"]: p for p in s["points"]}
    assert by_point["0.84"]["fails"] == ["harm_dev"]
    assert by_point["0.94"]["fails"] == ["recall_cal_below_today",
                                         "recall_reworded_not_above_today"]
    assert s["today"]["development"]["recall_diff_frame"] == 0.25
    assert s["today"]["calibration"]["recall"] == 0.7
    # recall on the calibration stores one record below today's: dropped
    cal["cells"][1]["superseded_deleted"] = 6
    worse = dm.summarise([dev, cal])["table"][0]
    assert worse["keep"] is False and worse["n_points_meeting"] == 0
    # without the calibration stores nothing can be decided, and a failure is still shown
    alone = dm.summarise([dev])
    assert alone["table"][0]["keep"] is None
    assert {p["point"]: p["meets"] for p in alone["points"]} == {
        "0.84": False, "0.88": None, "0.94": False}
    # the selection rule on the pooled cells: zero harm, then recall
    (chosen,) = dm.selections(dev["cells"])
    assert (chosen["status"], chosen["point"], chosen["fallback"]) == ("zero_harm", "0.88", False)
    (fb,) = dm.selections([fake_cell("dev1", "0.84", 2, 9, 4), fake_cell("dev1", "0.90", 1, 5, 1)])
    assert (fb["status"], fb["point"], fb["fallback"]) == ("no_zero_harm_point", "0.90", True)


# ── refusals and the smoke stamp ─────────────────────────────────────────────
@pytest.mark.parametrize("subset", ["sh_64k", "sh_262k", "mh_6k"])
def test_held_out_subsets_are_refused(subset, tmp_path, capsys):
    with pytest.raises(dm.MeasureError, match="REFUSED"):
        dm.load_benchmark(subset)
    assert dm.main(["--calibration", subset, "--out", str(tmp_path / "o"), "--smoke"]) == 2
    assert "REFUSED" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()
    with pytest.raises(dm.MeasureError, match="REFUSED"):
        dm.load_generated(tmp_path / subset if subset != "mh_6k" else tmp_path / "sh_6k")


def test_a_registered_store_is_refused(tmp_path, capsys):
    from hnav.labeling.genset.export_benchmark_item import REGISTERED_SEEDS
    d = toy_generated(tmp_path, twins=0)
    assert len(dm.load_generated(d, TOY)) > 0
    manifest = json.loads((d / "manifest.json").read_text())
    for seed in REGISTERED_SEEDS:
        (d / "manifest.json").write_text(json.dumps(
            {**manifest, "seed": seed, "registered_commit": "0123abc"}))
        with pytest.raises(dm.MeasureError, match="REFUSED"):
            dm.load_generated(d, TOY)
    # a manifest whose two fields disagree is refused as well
    (d / "manifest.json").write_text(json.dumps({**manifest, "registered_commit": "0123abc"}))
    with pytest.raises(dm.MeasureError, match="REFUSED"):
        dm.load_generated(d, TOY)
    assert dm.main(["--stores", str(d), "--out", str(tmp_path / "o"), "--smoke"]) == 2
    assert "REFUSED" in capsys.readouterr().err and not (tmp_path / "o").exists()
    # and a store edited after assembly
    (d / "manifest.json").write_text(json.dumps(manifest))
    (d / "store.txt").write_text((d / "store.txt").read_text().replace("0. ", "0.  ", 1))
    with pytest.raises(dm.MeasureError):
        dm.load_generated(d, TOY)


def test_smoke_path_end_to_end_and_its_stamp(tmp_path, capsys):
    d = toy_generated(tmp_path)
    out = tmp_path / "out"
    argv = ["--stores", str(d), "--out", str(out), "--smoke", "--registry", str(TOY),
            "--pool-floor", "0.03"]
    if BENCHMARK.is_file():
        argv += ["--calibration", "sh_6k"]
    assert dm.main(argv) == 0, capsys.readouterr().err
    names = sorted(p.name for p in out.rglob("*") if p.is_file())
    assert names and all("_SMOKE" in n for n in names)            # nothing unstamped
    for p in out.rglob("*.md"):
        assert dm.SMOKE_STAMP in p.read_text().splitlines()[2]
    store_json = out / "dev1" / "dev_measure_SMOKE.json"
    payload = json.loads(store_json.read_text())
    assert payload["smoke"] is True and "data" not in payload
    assert payload["campaign_result"] is False and payload["data_class"] == "development"
    with pytest.raises(dm.MeasureError, match="smoke"):
        dm.read_output(store_json)
    res = dm.read_output(store_json, allow_smoke=True)
    n = res["store"]["n_records"]
    # every step left its part
    assert {"distributions", "visibility", "identity_candidates", "cells", "selection",
            "operating_point", "pool", "nli"} <= set(res)
    assert set(res["similarities"]) == {"raw", "whitened", "whitened_store", "csls_raw",
                                        "margin_raw", "csls_whitened", "margin_whitened"}
    assert {"cos_w_margin", "probe_margin", "screen_score"} <= set(res["distributions"])
    n_points = len(dm.RAW_GRID) + len(dm.BUDGETS)
    per_point = len(RULES) + len(dm.GUARD_BASE_RULES) * len(dm.GUARDS)
    assert len(res["cells"]) == 7 * 2 * n_points * per_point
    assert {c["screen"] for c in res["cells"]} == {"none", "committed"}
    assert res["pool"]["n_pairs"] > 0 and res["nli"]["n_pairs_in_table"] > 0
    ic = res["identity_candidates"]
    assert ic["fitted_on"] == {"store": "dev1", "in_sample": True, "n_twin_pairs": 6}
    assert {"raw_cos", "whitened_cos", "geo_score", "local_centered_cos", "local_scaled_cos",
            "value_complement_cos", "frame_removed_cos", "energy_probe"} <= set(ic["scorers"])
    assert set(ic["scorers"]["raw_cos"]["splits"]) == {"seen", "value_type", "frame"}
    # hash vectors of one sentence written twice are the only cosine above 0.94
    assert all(a["n_deleted"] == 0 or n > 0 for a in res["operating_point"]["rules"].values())
    summary = dm.read_output(out / "DEV_MEASURE_SUMMARY_SMOKE.json", allow_smoke=True)
    assert summary["development_stores"] == ["dev1"]
    assert len(summary["table"]) == 7 * 2 * per_point
    if BENCHMARK.is_file():
        cal = dm.read_output(out / "sh_6k" / "dev_measure_SMOKE.json", allow_smoke=True)
        assert cal["store"]["n_records"] == 455 and cal["store"]["n_superseded"] == 160
        assert cal["vector_check"]["agrees_within_1e-3"] is False  # hash vectors: must show
        assert cal["residual_cases"]["status"] == "scored"
        assert cal["residual_cases"]["settings"]["raw_cosine|0.90|mutual_nearest"]["n"] == 7
        assert "identity_candidates" not in cal
        assert summary["calibration_stores"] == ["sh_6k"]
        assert all(r["keep"] is not None for r in summary["table"])
    else:
        assert all(r["keep"] in (None, False) for r in summary["table"])
    # a second run reads the NLI table back instead of scoring again
    assert dm.main(argv) == 0
    again = dm.read_output(store_json, allow_smoke=True)
    assert again["nli"]["n_pairs_scored_this_run"] == 0
    assert again["cells"] == res["cells"]


def test_a_real_output_is_read_and_a_smoke_one_is_not(tmp_path):
    jp, mp = dm.write_output(tmp_path / "x", {"a": 1.0, "b": float("nan")}, "# t\n", False, {})
    assert jp.name == "x.json" and dm.read_output(jp) == {"a": 1.0, "b": None}
    jp, mp = dm.write_output(tmp_path / "x", {"a": 1}, "# t\n", True, {})
    assert jp.name == "x_SMOKE.json" and mp.name == "x_SMOKE.md"
    with pytest.raises(dm.MeasureError):
        dm.read_output(jp)
    # renaming a smoke file does not make it data
    renamed = tmp_path / "y.json"
    renamed.write_text(jp.read_text())
    with pytest.raises(dm.MeasureError):
        dm.read_output(renamed)

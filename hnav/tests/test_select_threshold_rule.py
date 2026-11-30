"""Constructed pair tables whose operating point is known by hand."""
from __future__ import annotations

import numpy as np
import pytest

from hnav.stage1 import select_threshold_rule as st

# key A: a1 (old, Paris) -> a2 (current, Rome)
# key B: b1 (old, Oslo)  -> b2 (current, Bern)
# key C: c1 only (current, Rome)       — a look-alike of a2
# key D: d1 (Lima), d2 (Lima) duplicate, same value
RECORDS = {
    "a1": ("A", 1, "Paris"), "a2": ("A", 5, "Rome"),
    "b1": ("B", 2, "Oslo"), "b2": ("B", 6, "Bern"),
    "c1": ("C", 3, "Rome"),
    "d1": ("D", 4, "Lima"), "d2": ("D", 7, "Lima"),
    "u1": (None, 8, "?"),
}
PAIRS = [
    ("a1", "a2", 0.95),     # true
    ("b1", "b2", 0.87),     # true, low
    ("a2", "c1", 0.91),     # look-alike: joins C to A's group
    ("d1", "d2", 0.99),     # duplicate, not a true pair, harmless
    ("b1", "u1", 0.81),     # keyless record
]


def test_true_pair_definition():
    assert st.is_true_pair("a1", "a2", RECORDS)
    assert not st.is_true_pair("a2", "c1", RECORDS)        # different key
    assert not st.is_true_pair("d1", "d2", RECORDS)        # same value
    assert not st.is_true_pair("b1", "u1", RECORDS)


def test_simulate_by_hand():
    # 0.96: only the duplicate pair; d1 deleted, Lima survives in d2
    s = st.simulate(PAIRS, RECORDS, 0.96)
    assert (s["n_true"], s["n_true_accepted"], s["n_deleted"], s["n_harmful"]) == (2, 0, 1, 0)
    # 0.92: + a1-a2; a1 deleted (superseded) — harmless
    s = st.simulate(PAIRS, RECORDS, 0.92)
    assert (s["n_true_accepted"], s["n_deleted"], s["n_harmful"]) == (1, 2, 0)
    # 0.90: + a2-c1; group {a1, a2, c1} keeps a2 (serial 5) and deletes c1,
    # the only carrier of key C's current value: one harmful deletion
    s = st.simulate(PAIRS, RECORDS, 0.90)
    assert (s["n_true_accepted"], s["n_deleted"], s["n_harmful"], s["n_keys_erased"]) == (1, 3, 1, 1)
    assert s["n_false_accepted"] == 2                      # look-alike + duplicate
    # 0.86: + b1-b2 (harmless); 0.80: + b1-u1 -> {b1, b2, u1} keeps u1
    # (serial 8) and deletes b2, key B's current value: second harmful deletion
    assert st.simulate(PAIRS, RECORDS, 0.86)["n_harmful"] == 1
    s = st.simulate(PAIRS, RECORDS, 0.80)
    assert (s["n_true_accepted"], s["n_harmful"], s["n_keys_erased"]) == (2, 2, 2)


def test_key_erasure_through_a_chain_is_counted():
    # the 64K failure: a look-alike with the HIGHEST serial joins two keys;
    # both keys lose their current value
    recs = {"a1": ("A", 1, "x"), "a2": ("A", 2, "y"),
            "b1": ("B", 3, "x"), "b2": ("B", 4, "z"), "c": ("C", 9, "q")}
    pairs = [("a1", "a2", 0.9), ("b1", "b2", 0.9), ("a2", "c", 0.9), ("b2", "c", 0.9)]
    s = st.simulate(pairs, recs, 0.9)
    assert s["n_deleted"] == 4 and s["n_harmful"] == 2 and s["n_keys_erased"] == 2
    # without the bridge: two clean groups
    assert st.simulate(pairs[:2], recs, 0.9)["n_harmful"] == 0


def test_duplicate_carrier_keeps_the_key_alive():
    recs = {"a1": ("A", 1, "x"), "a2": ("A", 2, "x"), "c": ("C", 9, "q")}
    # a2 deleted by the look-alike link, but a1 still carries "x"
    assert st.simulate([("a2", "c", 0.9)], recs, 0.9)["n_harmful"] == 0
    # both carriers deleted -> both deletions harmful, one key erased
    s = st.simulate([("a2", "c", 0.9), ("a1", "c", 0.9)], recs, 0.9)
    assert s["n_harmful"] == 2 and s["n_keys_erased"] == 1


def test_selection_picks_highest_recall_at_zero_harm():
    out = st.select_operating_point({"sh_6k": (PAIRS, RECORDS)})
    assert out["grid"] == [0.8, 0.82, 0.84, 0.86, 0.88, 0.9, 0.92, 0.94, 0.96]
    harm = {c["threshold"]: c["n_harmful"] for c in out["cells"]}
    assert harm == {0.8: 2, 0.82: 1, 0.84: 1, 0.86: 1, 0.88: 1, 0.9: 1,
                    0.92: 0, 0.94: 0, 0.96: 0}
    assert out["status"] == "zero_harm" and out["fallback"] is False
    # 0.92 and 0.94 both reach recall 1/2 at zero harm: the stricter wins
    assert out["chosen"]["threshold"] == 0.94
    assert out["chosen"]["recall"] == pytest.approx(0.5)


def test_tie_break_and_recall_order():
    recs = {"a1": ("A", 1, "x"), "a2": ("A", 2, "y"),
            "b1": ("B", 3, "x"), "b2": ("B", 4, "z")}
    pairs = [("a1", "a2", 0.93), ("b1", "b2", 0.85)]
    out = st.select_operating_point({"sh_32k": (pairs, recs)})
    # recall 1.0 at 0.80..0.84, 0.5 at 0.86..0.92: highest recall, then stricter
    assert out["chosen"]["threshold"] == 0.84 and out["chosen"]["recall"] == 1.0


def test_fallback_when_every_point_harms():
    # the look-alike link is the strongest pair in the table
    recs = {"a1": ("A", 1, "x"), "a2": ("A", 5, "y"), "c": ("C", 3, "y")}
    pairs = [("a2", "c", 0.99), ("a1", "a2", 0.90)]
    out = st.select_operating_point({"sh_6k": (pairs, recs)})
    assert all(c["n_harmful"] == 1 for c in out["cells"])
    assert out["status"] == "no_zero_harm_point" and out["fallback"] is True
    assert out["chosen"]["threshold"] == 0.96              # least harm, stricter
    assert out["rule"]["fallback_when_every_point_harms"]["flag"] == "no_zero_harm_point"


def test_zero_harm_with_zero_recall_is_a_null_result_not_a_point():
    recs = {"a1": ("A", 1, "x"), "a2": ("A", 5, "y"), "c": ("C", 3, "y")}
    pairs = [("a2", "c", 0.95), ("a1", "a2", 0.90)]
    out = st.select_operating_point({"sh_6k": (pairs, recs)})
    # 0.96 accepts nothing (harmless, recall 0); every lower point harms
    assert out["status"] == "zero_harm_zero_recall" and out["chosen"] is None
    assert out["least_harm"]["threshold"] == 0.96


def test_counts_are_pooled_over_stores_and_stores_do_not_mix():
    recs1 = {"f1": ("A", 1, "x"), "f2": ("A", 2, "y")}
    recs2 = {"f1": ("B", 1, "x"), "f2": ("C", 2, "x")}    # same ids, other store
    out = st.select_operating_point({"sh_6k": ([("f1", "f2", 0.9)], recs1),
                                     "sh_32k": ([("f1", "f2", 0.9)], recs2)},
                                    grid=(0.9,))
    c = out["cells"][0]
    assert c["n_true"] == 1 and c["n_true_accepted"] == 1
    assert c["n_harmful"] == 1                             # store 2 erases key B
    assert c["by_store"]["sh_6k"]["n_harmful"] == 0
    assert out["status"] == "no_zero_harm_point"


def test_refusals():
    with pytest.raises(SystemExit):
        st.select_operating_point({"sh_64k": (PAIRS, RECORDS)})
    with pytest.raises(ValueError):
        st.simulate(PAIRS, RECORDS, float("nan"))
    st.select_operating_point({"dev_reworded_seed7": (PAIRS, RECORDS)})   # allowed


def test_equivalent_grid_admits_the_same_number_of_pairs():
    raw = np.array([0.97, 0.93, 0.91, 0.89, 0.85, 0.83, 0.81])
    scaled = np.array([0.02, 0.30, 0.25, -0.1, 0.11, 0.07, -0.3])
    g = st.equivalent_grid((0.96, 0.90, 0.84, 0.80, 0.99), raw, scaled)
    for t, u in zip((0.96, 0.90, 0.84, 0.80), g):
        assert (scaled >= u).sum() == (raw >= t).sum()
    # raw admits 1, 3, 5, 7 pairs; scaled sorted: .30 .25 .11 .07 .02 -.1 -.3
    assert g[:4] == [0.30, 0.11, 0.02, -0.3]
    assert (scaled >= g[4]).sum() == 0                     # raw 0.99 admits none
    with pytest.raises(ValueError):
        st.equivalent_grid((0.9,), raw, scaled[:3])


def test_default_grid_contains_the_campaign_grid_and_calibrate_is_untouched():
    from hnav.stage1 import calibrate_read_policy as cal
    assert cal.COS_GRID == (0.90, 0.92, 0.94)
    assert set(cal.COS_GRID) <= set(st.DEFAULT_GRID)
    assert st.DEFAULT_GRID[0] == 0.80 and st.DEFAULT_GRID[-1] == 0.96
    assert len(st.DEFAULT_GRID) == 9

"""Keys, strata and harm from a label file (``hnav/stage1/store_labels.py``).

Two kinds of expectation, neither taken from the module under test: a label file
written out by hand here, whose strata and harm classes are stated case by case;
and a toy store in the generator's file format, whose expected values are derived
from the records it was written from (roles and positions), not from the label
file's own columns.
"""
from __future__ import annotations

import pytest

from hnav.stage1 import store_labels as sl
from hnav.tests._genset_store import build_store

HEADER = ",".join(sl.LABEL_COLUMNS)


def line(serial, key, value, role="old", relation="r1", lookalike_of=""):
    return (f"{serial},rec{serial},{role},{key},{relation},yes,Subject {key},{value},"
            f"none,L1,{lookalike_of},,model,no")


# serial  key  value   role
#   0     kA   Oslo    old        superseded by 3
#   1     kB   Rome    unique
#   2     kC   Oslo    lookalike  (of kA; shares the old value)
#   3     kA   Paris   new        current value of kA
#   4     kD   Lima    old        superseded by 6
#   5     kD   Lima    old        the same stale value a second time
#   6     kD   Quito   new        current value of kD
#   7     kE   Bern    new        current value of kE ...
#   8     kE   Bern    new        ... stated twice
HAND = "\n".join([HEADER,
                  line(0, "kA", "Oslo"), line(1, "kB", "Rome", "unique"),
                  line(2, "kC", "Oslo", "lookalike", lookalike_of="kA"),
                  line(3, "kA", "Paris", "new"), line(4, "kD", "Lima"),
                  line(5, "kD", "Lima"), line(6, "kD", "Quito", "new"),
                  line(7, "kE", "Bern", "new"), line(8, "kE", "Bern", "new")]) + "\n"


@pytest.fixture(scope="module")
def hand():
    return sl.parse_labels(HAND)


@pytest.fixture(scope="module")
def toy_rows():
    reworded, out = build_store()
    return sl.parse_labels(out["labels.csv"]), reworded, out


# ── the hand-written file ────────────────────────────────────────────────────
def test_current_values_and_superseded_serials_of_the_hand_file(hand):
    assert sl.current_serial(hand) == {"kA": 3, "kB": 1, "kC": 2, "kD": 6, "kE": 8}
    assert sl.current_value(hand) == {"kA": "Paris", "kB": "Rome", "kC": "Oslo",
                                      "kD": "Quito", "kE": "Bern"}
    assert sl.superseded_serials(hand) == {0, 4, 5}
    # kE states one value twice: two records, no conflict
    assert sl.key_strata(hand) == {"kA": "conflicted", "kB": "unique", "kC": "unique",
                                   "kD": "conflicted", "kE": "unique"}


def test_question_records_of_the_hand_file(hand):
    recs = sl.question_records(["kD", "kB", "kA"], hand)
    assert [(r["index"], r["key"], r["stratum"], r["target_serial"], r["current_value"])
            for r in recs] == [(0, "kD", "conflicted", 6, "Quito"),
                               (1, "kB", "unique", 1, "Rome"),
                               (2, "kA", "conflicted", 3, "Paris")]
    assert recs[0]["superseded_values"] == ["Lima"] and recs[0]["superseded_serials"] == [4, 5]
    assert recs[1]["superseded_values"] == [] and recs[1]["serials"] == [1]
    with pytest.raises(sl.LabelError, match="not in the label file"):
        sl.question_records(["kZ"], hand)
    with pytest.raises(sl.LabelError, match="not questioned by construction"):
        sl.question_records(["kC"], hand)              # a look-alike is never questioned


def test_construction_oracle_on_whole_store_and_on_a_page(hand):
    assert sl.construction_groups(hand) == [[0, 3], [4, 5, 6], [7, 8]]
    assert sl.oracle_suppress_serials(hand) == [0, 4, 5]
    # a page without kA's new version: nothing on the page supersedes serial 0
    page = [0, 1, 2, 4, 5, 6]
    assert sl.construction_groups(hand, page) == [[4, 5, 6]]
    assert sl.oracle_suppress_serials(hand, page) == [4, 5]
    # a page without kD's new version: the two stale copies agree, nothing to delete
    assert sl.oracle_suppress_serials(hand, [0, 3, 4, 5]) == [0]
    with pytest.raises(sl.LabelError, match="not in the label file"):
        sl.oracle_suppress_serials(hand, [0, 99])


@pytest.mark.parametrize("deleted, present, expect", [
    # the intended deletion
    ({0}, None, dict(n_superseded=1, n_harmful=0, n_redundant=0, n_other=0,
                     harmed_keys=[], erased_keys=[], n_superseded_missed=2)),
    # the current value of a conflicted key is deleted: the key keeps only its old value
    ({3}, None, dict(n_superseded=0, n_harmful=1, n_redundant=0, n_other=0,
                     harmed_keys=["kA"], erased_keys=[], n_superseded_missed=3)),
    # key erasure: both versions go
    ({0, 3}, None, dict(n_superseded=1, n_harmful=1, n_redundant=0, n_other=0,
                        harmed_keys=["kA"], erased_keys=["kA"], n_superseded_missed=2)),
    # a look-alike is deleted: its own key is erased; it is not a questioned key
    ({2}, None, dict(n_superseded=0, n_harmful=1, n_redundant=0, n_other=0,
                     harmed_keys=["kC"], harmed_questioned_keys=[], erased_keys=["kC"])),
    # the oracle's deletions: all three stale records, no harm
    ({0, 4, 5}, None, dict(n_superseded=3, n_harmful=0, n_redundant=0, n_other=0,
                           harmed_keys=[], erased_keys=[], n_superseded_missed=0)),
    # one of two carriers of the current value: redundant, the key keeps its value
    ({7}, None, dict(n_superseded=0, n_harmful=0, n_redundant=1, n_other=0,
                     harmed_keys=[], erased_keys=[])),
    # both carriers of the current value: two harmful deletions, one harmed key
    ({7, 8}, None, dict(n_superseded=0, n_harmful=2, n_redundant=0, n_other=0,
                        harmed_keys=["kE"], erased_keys=["kE"])),
    # the page never held kA's current value: deleting the stale record erases the
    # key from the page but cannot take away a value that was not there
    ({0}, [0, 1, 2, 4, 5, 6], dict(n_superseded=0, n_harmful=0, n_redundant=0, n_other=1,
                                    harmed_keys=[], erased_keys=["kA"],
                                    n_superseded_on_page=2)),
    ({1}, None, dict(n_harmful=1, harmed_keys=["kB"], harmed_questioned_keys=["kB"])),
    (set(), None, dict(n_deleted=0, n_harmful=0, n_superseded_missed=3, harmed_keys=[])),
])
def test_harm_classes_case_by_case(hand, deleted, present, expect):
    got = sl.harm(hand, deleted, present)
    assert {k: got[k] for k in expect} == expect
    # every deleted serial is in exactly one class
    assert sorted(s for v in got["serials"].values() for s in v) == sorted(deleted)
    assert got["n_deleted"] == len(deleted) == sum(
        got[k] for k in ("n_superseded", "n_harmful", "n_redundant", "n_other"))


def test_harm_refuses_a_deletion_that_is_not_on_the_page(hand):
    with pytest.raises(sl.LabelError, match="not on the page"):
        sl.harm(hand, {3}, [0, 1, 2])


def test_fact_table_has_the_shape_detector_gap_scores_against(hand):
    t = sl.fact_table(hand, {0: "Subject kA lives in Oslo."})
    assert set(t) == {"by_id", "superseded", "latest", "latest_obj", "members"}
    assert t["superseded"] == {"fact:0", "fact:4", "fact:5"}
    assert t["by_id"]["fact:0"] == (0, "Subject kA lives in Oslo.", ("r1", "kA"), "Oslo")
    assert t["by_id"]["fact:3"] == (3, "", ("r1", "kA"), "Paris")
    assert t["latest"][("r1", "kD")] == 6 and t["latest_obj"][("r1", "kD")] == "Quito"
    assert t["members"][("r1", "kD")] == [(4, "", "Lima"), (5, "", "Lima"), (6, "", "Quito")]
    # the same supersession rule detector_gap.fact_table applies, spelled out again
    for key, rows in t["members"].items():
        for s, _, obj in rows:
            stale = any(s2 > s and o2 != obj for s2, _, o2 in rows)
            assert (f"fact:{s}" in t["superseded"]) is stale


@pytest.mark.parametrize("text, message", [
    (HAND.replace("serial,record_id", "record_id,serial", 1), "columns"),
    (HAND.replace(line(4, "kD", "Lima") + "\n", ""), "serials are not"),
    (HAND.replace(",model,no", ",model,maybe", 1), "expected 'yes' or 'no'"),
    (HAND.replace("rec1,unique", "rec1,author", 1), "role"),
    (HAND.replace("3,rec3", "3,rec0", 1), "record id"),
])
def test_malformed_label_files_are_refused(text, message):
    with pytest.raises(sl.LabelError, match=message):
        sl.parse_labels(text)


# ── the toy generated store ──────────────────────────────────────────────────
def test_rows_agree_with_the_planned_records(toy_rows):
    rows, reworded, _ = toy_rows
    by_pos = {r["position"]: r for r in reworded}
    assert [r.serial for r in rows] == list(range(len(reworded))) == list(range(112))
    for r in rows:
        p = by_pos[r.serial]
        assert (r.record_id, r.role, r.key_id, r.subject, r.value, r.seen) == \
            (p["record_id"], p["role"], p["key_id"], p["subject"], p["value"], p["seen"])
        assert r.lookalike_of == p["lookalike_of"] and r.fact_id == f"fact:{p['position']}"


def test_strata_and_oracle_agree_with_the_roles_of_the_plan(toy_rows):
    rows, reworded, out = toy_rows
    old = {r["key_id"]: r for r in reworded if r["role"] == "old"}
    new = {r["key_id"]: r for r in reworded if r["role"] == "new"}
    uniq = {r["key_id"]: r for r in reworded if r["role"] == "unique"}
    strata = sl.key_strata(rows)
    assert {k for k, s in strata.items() if s == "conflicted"} == set(old) == set(new)
    assert len(old) == 30 and len(strata) == len({r["key_id"] for r in reworded}) == 82
    assert sl.superseded_serials(rows) == {r["position"] for r in old.values()}
    assert sl.oracle_suppress_serials(rows) == sorted(r["position"] for r in old.values())
    assert sl.construction_groups(rows) == sorted(
        sorted([old[k]["position"], new[k]["position"]]) for k in old)

    import json
    questions = [json.loads(q) for q in out["questions.jsonl"].splitlines()]
    recs = sl.question_records([q["key_id"] for q in questions], rows)
    assert len(recs) == 40
    for q, rec in zip(questions, recs):
        if q["key_id"] in new:
            want = ("conflicted", new[q["key_id"]]["position"], new[q["key_id"]]["value"],
                    [old[q["key_id"]]["value"]], new[q["key_id"]]["frame_condition"])
        else:
            u = uniq[q["key_id"]]
            want = ("unique", u["position"], u["value"], [], "none")
        assert (rec["stratum"], rec["target_serial"], rec["current_value"],
                rec["superseded_values"], rec["frame_condition"]) == want
        # ... and with what the assembler wrote into the question file
        assert (rec["stratum"], rec["target_serial"], rec["current_value"]) == \
            (q["stratum"], q["answer_serial"], q["answer"])


def test_oracle_deletions_do_no_harm_and_deleting_a_new_version_does(toy_rows):
    rows, reworded, _ = toy_rows
    olds = sorted(r["position"] for r in reworded if r["role"] == "old")
    clean = sl.harm(rows, sl.oracle_suppress_serials(rows))
    assert (clean["n_deleted"], clean["n_superseded"], clean["n_harmful"],
            clean["n_superseded_missed"]) == (30, 30, 0, 0)
    assert clean["serials"]["superseded"] == olds
    new = next(r for r in reworded if r["role"] == "new")
    look = next(r for r in reworded if r["role"] == "lookalike")
    bad = sl.harm(rows, {new["position"], look["position"]})
    assert bad["n_harmful"] == 2
    assert bad["harmed_keys"] == sorted([new["key_id"], look["key_id"]])
    assert bad["harmed_questioned_keys"] == [new["key_id"]]
    assert bad["erased_keys"] == [look["key_id"]]


def test_the_module_is_offline_tier_and_light():
    import ast
    from pathlib import Path
    tree = ast.parse(Path(sl.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert imported <= {"__future__", "csv", "io", "dataclasses", "pathlib", "typing"}

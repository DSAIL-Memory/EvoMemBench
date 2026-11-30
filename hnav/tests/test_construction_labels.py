"""Construction labels of a generated store: the pair table, the current-version
flag and the harm account, each against an oracle written here from the
reworded records (plain loops over record dicts), and every validation against
a deliberately broken input."""
from __future__ import annotations

import csv
import io
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from hnav.geometry_filter import construction_labels as cl
from hnav.geometry_filter.construction_labels import (CATEGORIES, LabelError, StoreLabels,
                                                      deletion_account, from_rows,
                                                      load_store)
from hnav.labeling.genset.assemble import assemble, write_outputs
from hnav.labeling.genset.plan import plan
from hnav.labeling.genset.registry import load_registry

REPO = Path(__file__).resolve().parents[2]
TOY = REPO / "hnav/tests/fixtures/genset_toy"
SEED = 314


def stand_in(records: list[dict]) -> list[dict]:
    """Rewording without a model (the stand-in of test_genset_assemble)."""
    by_id = {r["record_id"]: r for r in records}
    out = []
    for r in records:
        r = dict(r)
        src = by_id[r["frame_source"]] if r["frame_source"] is not None else r
        frame = src["canonical"] if src["level"] == "L1" \
            else "The register states that " + src["canonical"]
        r["text"] = frame.replace(src["value"], r["value"])
        r["rewording"] = {"attempts": 1, "flagged": False, "model": "stand-in",
                          "prompt_sha": "0" * 8,
                          "source": "copied" if r["frame_source"] is not None else "model"}
        out.append(r)
    return out


def build_toy(directory: Path, store: str = "cal1", seed: int = SEED,
              split: str = "calibration") -> list[dict]:
    toy = load_registry(TOY)
    reworded = stand_in(plan(toy, split, store, seed))
    write_outputs(directory, assemble(
        toy, split, store, seed, reworded, chunker=lambda c, s: (["chunk"], False),
        generator={"commit": "test-commit", "generator_dirty": False}))
    return sorted(reworded, key=lambda r: r["position"])


@pytest.fixture()
def toy(tmp_path):
    records = build_toy(tmp_path / "cal1")
    return load_store(tmp_path / "cal1"), records, tmp_path / "cal1"


def oracle_category(a: dict, b: dict, by_key: dict) -> str:
    if a["key_id"] == b["key_id"]:
        return "version"
    for x, y in ((a, b), (b, a)):
        if x["role"] == "lookalike" and x["lookalike_of"] == y["key_id"]:
            return {"old": "lookalike_old_value", "new": "lookalike_new_value",
                    "none": "lookalike_no_value"}[x["shares"]]
    if a["relation_id"] == b["relation_id"]:
        return "same_relation"
    if a["subject"] == b["subject"]:
        return "same_subject"
    return "unrelated"


# ── the pair table ───────────────────────────────────────────────────────────
def test_every_pair_gets_the_category_an_independent_scan_gives(toy):
    store, records, _ = toy
    t = store.pair_table()
    n = len(records)
    assert len(store) == n and len(t) == n * (n - 1) // 2
    by_key = {}
    got = {(int(a), int(b)): CATEGORIES[c] for a, b, c in zip(t.ia, t.ib, t.category)}
    want = {(i, j): oracle_category(records[i], records[j], by_key)
            for i, j in itertools.combinations(range(n), 2)}
    assert got == want
    counts = Counter(want.values())
    assert t.counts() == {**{c: counts.get(c, 0) for c in CATEGORIES},
                          "same_value": int(t.same_value.sum())}
    assert counts["version"] == sum(r["role"] == "old" for r in records) > 0
    looks = [r for r in records if r["role"] == "lookalike"]
    for share, name in (("old", "lookalike_old_value"), ("new", "lookalike_new_value"),
                        ("none", "lookalike_no_value")):
        assert counts[name] == 2 * sum(r["shares"] == share for r in looks) > 0
    assert counts["same_subject"] > 0 and counts["same_relation"] > 0


def test_positive_and_hard_negative_masks(toy):
    store, records, _ = toy
    t = store.pair_table()
    assert not (t.positive & t.hard_negative).any()
    for a, b, pos, hard in zip(t.ia, t.ib, t.positive, t.hard_negative):
        ra, rb = records[a], records[b]
        assert pos == (ra["key_id"] == rb["key_id"])
        assert hard == (ra["relation_id"] == rb["relation_id"]
                        and ra["subject"] != rb["subject"])


def test_same_value_is_same_relation_same_value_across_keys(toy):
    store, records, _ = toy
    t = store.pair_table()
    want = np.array([records[a]["relation_id"] == records[b]["relation_id"]
                     and records[a]["value"] == records[b]["value"]
                     and records[a]["key_id"] != records[b]["key_id"]
                     for a, b in zip(t.ia, t.ib)])
    assert np.array_equal(t.same_value, want)
    # a look-alike that shares a value is a same-value pair with exactly that version
    shared = t.mask("lookalike_old_value", "lookalike_new_value")
    n_sharing = sum(r["shares"] in ("old", "new") for r in records if r["role"] == "lookalike")
    assert int((shared & t.same_value).sum()) == n_sharing
    assert not (t.positive & t.same_value).any()


def test_current_version_flag_and_conflicted_keys(toy):
    store, records, _ = toy
    assert np.array_equal(store.is_current, [r["role"] != "old" for r in records])
    keys = store.conflicted_keys()
    assert len(keys) == sum(r["role"] == "old" for r in records)
    for k, (old, new) in keys.items():
        assert records[old]["key_id"] == records[new]["key_id"] == k
        assert (records[old]["role"], records[new]["role"]) == ("old", "new") and old < new
    assert store.texts == tuple(r["text"] for r in records)
    assert store.manifest["split"] == "calibration"


# ── harm accounting ──────────────────────────────────────────────────────────
def test_deletion_account_on_the_four_basic_cases(toy):
    store, records, _ = toy
    (k, (old, new)), = list(store.conflicted_keys().items())[:1]
    look = next(s for s, r in enumerate(records) if r["role"] == "lookalike")
    n_keys = len(store.conflicted_keys())

    a = deletion_account(store, [old])
    assert (a["n_deleted"], a["n_superseded"], a["n_harmful"], a["keys_resolved"]) == (1, 1, 0, 1)
    a = deletion_account(store, [new])
    assert (a["n_superseded"], a["n_harmful"], a["keys_resolved"]) == (0, 1, 0)
    assert a["harmful_serials"] == [new] and a["keys_erased"] == [k]
    a = deletion_account(store, [old, new, new])             # repeats count once
    assert (a["n_deleted"], a["n_superseded"], a["n_harmful"], a["keys_resolved"]) == (2, 1, 1, 0)
    a = deletion_account(store, [look])                       # the key-erasure case
    assert a["n_harmful"] == 1 and a["keys_erased"] == [records[look]["key_id"]]
    a = deletion_account(store, [o for o, _ in store.conflicted_keys().values()])
    assert (a["n_deleted"], a["n_harmful"], a["keys_resolved"]) == (n_keys, 0, n_keys)
    assert a["n_conflicted_keys"] == n_keys
    assert deletion_account(store, [])["n_deleted"] == 0
    with pytest.raises(LabelError, match="outside"):
        deletion_account(store, [len(store)])


def test_deletion_account_same_value_duplicate():
    """A key stated three times, A then B then B (not a generated shape, built
    directly): dropping one B is safe while the other survives; dropping both
    leaves the key without its current value."""
    s = StoreLabels(name="dup", record_id=("r0", "r1", "r2"), role=("old", "new", "new"),
                    key_id=("k", "k", "k"), relation_id=("rel",) * 3, subject=("s",) * 3,
                    value=("A", "B", "B"), lookalike_of=(None,) * 3, shares=(None,) * 3)
    a = deletion_account(s, [1])
    assert (a["n_same_value"], a["n_harmful"], a["n_superseded"]) == (1, 0, 0)
    a = deletion_account(s, [0, 1])
    assert (a["n_same_value"], a["n_harmful"], a["n_superseded"]) == (1, 0, 1)
    a = deletion_account(s, [1, 2])
    assert (a["n_same_value"], a["n_harmful"]) == (0, 2) and a["keys_erased"] == ["k"]


# ── validation ───────────────────────────────────────────────────────────────
def label_rows(directory: Path) -> list[dict]:
    return list(csv.DictReader(io.StringIO((directory / "labels.csv").read_text("utf-8"))))


def write_rows(path: Path, rows: list[dict]) -> None:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    path.write_text(buf.getvalue(), encoding="utf-8")


def test_a_store_changed_after_assembly_is_refused(toy):
    _, _, d = toy
    rows = label_rows(d)
    rows[0]["value"] = rows[0]["value"] + "x"
    write_rows(d / "labels.csv", rows)
    with pytest.raises(LabelError, match="does not hash to the manifest"):
        load_store(d)


def test_missing_file_and_missing_column_are_refused(toy):
    _, _, d = toy
    rows = label_rows(d)
    for r in rows:
        del r["shares"]
    write_rows(d / "labels.csv", rows)
    with pytest.raises(LabelError, match="shares"):
        load_store(d, verify_manifest=False)
    (d / "pair_labels.csv").unlink()
    with pytest.raises(LabelError, match="pair_labels.csv is missing"):
        load_store(d)


def test_pair_label_file_must_agree_with_the_record_labels(toy):
    _, _, d = toy
    lines = (d / "pair_labels.csv").read_text("utf-8").splitlines(keepends=True)
    (d / "pair_labels.csv").write_text("".join(lines[:-1]), encoding="utf-8")
    with pytest.raises(LabelError, match="1 rows missing, 0 unexpected"):
        load_store(d, verify_manifest=False)


def test_store_text_must_match_the_labels(toy):
    _, records, d = toy
    text = (d / "store.txt").read_text("utf-8")
    (d / "store.txt").write_text(text.replace(records[3]["subject"], "Nobody"), "utf-8")
    with pytest.raises(LabelError, match="does not contain its subject and value"):
        load_store(d, verify_manifest=False)
    (d / "store.txt").write_text(text.replace("\n3. ", "\n30. ", 1), "utf-8")
    with pytest.raises(LabelError, match="expected '3. <sentence>'"):
        load_store(d, verify_manifest=False)


def mutate(rows, where, **change):
    rows = [dict(r) for r in rows]
    target = next(r for r in rows if all(r[k] == v for k, v in where.items()))
    target.update(change)
    return rows, target


@pytest.mark.parametrize("where,change,match", [
    ({"role": "unique"}, {"role": "mystery"}, "is not one of"),
    ({"role": "new"}, {"role": "unique"}, "a key is one old and one new"),
    ({"role": "unique"}, {"lookalike_of": "k0001"}, "belong to look-alikes"),
    ({"role": "lookalike"}, {"shares": "both"}, "is not one of"),
    ({"role": "lookalike"}, {"lookalike_of": "no-such-key"}, "not a conflicted key"),
    ({"role": "lookalike", "shares": "none"}, {"shares": "old"}, "its value matches 'none'"),
    ({"role": "unique"}, {"value": ""}, "empty value"),
    ({"role": "unique"}, {"serial": "7"}, "serials are not"),
])
def test_inconsistent_record_labels_are_refused(toy, where, change, match):
    _, _, d = toy
    rows, _ = mutate(label_rows(d), where, **change)
    with pytest.raises(LabelError, match=match):
        from_rows("broken", rows)


def test_versions_in_the_wrong_order_or_with_one_value_are_refused(toy):
    _, _, d = toy
    rows = label_rows(d)
    new = next(r for r in rows if r["role"] == "new")
    old = next(r for r in rows if r["role"] == "old" and r["key_id"] == new["key_id"])
    swapped = [dict(r) for r in rows]
    for r in swapped:
        if r["record_id"] == old["record_id"]:
            r["serial"] = new["serial"]
        elif r["record_id"] == new["record_id"]:
            r["serial"] = old["serial"]
    with pytest.raises(LabelError, match="old version does not come first"):
        from_rows("broken", swapped)
    same, _ = mutate(rows, {"record_id": new["record_id"]}, value=old["value"])
    with pytest.raises(LabelError, match="state the same value"):
        from_rows("broken", same)


def test_two_keys_on_one_subject_and_relation_are_refused(toy):
    _, _, d = toy
    rows = label_rows(d)
    a = next(r for r in rows if r["role"] == "unique")
    rows2, _ = mutate(rows, {"role": "other"}, subject=a["subject"],
                      relation_id=a["relation_id"])
    with pytest.raises(LabelError, match="share subject and relation"):
        from_rows("broken", rows2)


def test_untouched_rows_round_trip_through_from_rows(toy):
    store, _, d = toy
    again = from_rows(store.name, label_rows(d), list(store.texts), store.manifest)
    assert again == store
    assert json.loads((d / "manifest.json").read_text())["files"].keys() >= {"labels.csv"}
    assert cl.expected_pair_rows(store) == cl.expected_pair_rows(again)

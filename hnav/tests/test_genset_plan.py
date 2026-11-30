"""Planner of the test-set generator.

``check_store`` is an oracle written from ``paper/PROTOCOL_TESTSET_DESIGN.md``
§2-§4 and §7. It reads the registry's JSON files itself and derives every
expected count and constraint from them, without using the planner's helpers.
It runs on toy stores and, in memory only, on the committed registry with
throwaway seeds: the protocol is not registered, so no record of the real
registry is printed or written, and the registered seeds are never used there.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from hnav.labeling.genset import names as names_mod
from hnav.labeling.genset import plan as plan_mod
from hnav.labeling.genset.plan import (DEV_SEEDS, SplitMixError, TwinsRefused, plan_twins)
from hnav.labeling.genset.plan import (FIELDS, REGISTERED_SEEDS, PlanError,
                                       RegisteredSeedError, allocate, dumps, plan)
from hnav.labeling.genset.registry import DATA_DIR, load_registry

REPO = Path(__file__).resolve().parents[2]
TOY = REPO / "hnav/tests/fixtures/genset_toy"
TOY_STORES = [("test", "test"), ("calibration", "cal1"), ("calibration", "cal2")]
REAL_STORES = [("test", "test")] + [("calibration", f"cal{i}") for i in range(1, 5)]
THROWAWAY = 7700            # real-registry seeds are THROWAWAY + i; never a registered seed


def raw(root: Path) -> dict:
    table = json.loads((root / "relations.json").read_text(encoding="utf-8"))
    pools = {}
    for p in sorted((root / "pools").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        pools[d["kind"]] = d["values"]
    return {"table": table, "pools": pools}


def contains(a: str, b: str) -> bool:
    a, b = a.casefold(), b.casefold()
    return a in b or b in a


def near_half(part: int, whole: int, slack: float = 1.0) -> bool:
    return abs(part - whole / 2) < slack


# ── the oracle ───────────────────────────────────────────────────────────────
def check_store(records: list[dict], root: Path, split: str, store: str,
                composition: tuple | None = None) -> dict:
    data = raw(root)
    comp = data["table"]["composition"]
    cpr, upr, n_other = composition or (comp["conflicted_per_relation"],
                                        comp["unique_per_relation"], comp["others"])
    wanted = ("seen", "unseen") if split == "test" else ("seen", "calibration")
    rels = {r["id"]: r for r in data["table"]["relations"] if r["group"] in wanted}
    n_keys = cpr * len(rels)
    total = 3 * n_keys + upr * len(rels) + n_other

    # shape, ids, positions
    assert len(records) == total
    assert all(tuple(r) == FIELDS for r in records)
    assert [r["position"] for r in records] == list(range(total))
    assert len({r["record_id"] for r in records}) == total
    assert Counter(r["role"] for r in records) == {
        "old": n_keys, "new": n_keys, "lookalike": n_keys,
        "unique": upr * len(rels), "other": n_other}

    # every record
    for r in records:
        rel = rels[r["relation_id"]]
        assert (r["split"], r["store"]) == (split, store)
        assert r["subject_type"] == rel["subject_type"]
        assert r["canonical"] == rel["canonical"].replace("{s}", r["subject"]) \
            .replace("{o}", r["value"])
        assert r["seen"] is (True if split != "test" else rel["group"] == "seen")
        assert r["value"] in data["pools"][rel["pool"]]
        assert r["level"] in ("L1", "L2")
        assert r["questioned"] is (r["role"] in ("old", "new", "unique"))
        if r["role"] not in ("old", "new"):
            assert r["frame_condition"] == "none" and r["frame_source"] is None
        if r["role"] != "lookalike":
            assert r["lookalike_of"] is None and r["shares"] is None
            assert r["lookalike_frame_source"] is None
        else:
            assert r["frame_source"] is None        # its one meaning: a same-frame new version

    # conflicted keys
    versions = defaultdict(dict)
    for r in records:
        if r["role"] in ("old", "new"):
            assert r["role"] not in versions[r["key_id"]]
            versions[r["key_id"]][r["role"]] = r
    assert len(versions) == n_keys
    for key_id, v in versions.items():
        old, new = v["old"], v["new"]
        assert (old["subject"], old["relation_id"]) == (new["subject"], new["relation_id"])
        assert old["position"] < new["position"], "the old version takes the lower position"
        assert not contains(old["value"], new["value"])
        assert old["frame_condition"] == new["frame_condition"] in ("same", "different")
        assert old["frame_source"] is None
        if old["frame_condition"] == "same":
            assert new["frame_source"] == old["record_id"]
            assert old["level"] == new["level"]
        else:
            assert new["frame_source"] is None
            assert {old["level"], new["level"]} == {"L1", "L2"}
    per_rel = Counter(v["old"]["relation_id"] for v in versions.values())
    assert per_rel == {rid: cpr for rid in rels}
    assert Counter(r["relation_id"] for r in records if r["role"] == "unique") \
        == {rid: upr for rid in rels}

    # every key has its own subject; one key id per (subject, relation)
    key_of = {}
    for r in records:
        assert key_of.setdefault(r["key_id"], (r["subject"], r["relation_id"])) \
            == (r["subject"], r["relation_id"])
    assert len(set(key_of.values())) == len(key_of)
    owners = [r["subject"] for r in records if r["role"] in ("old", "unique", "lookalike")]
    assert len(set(owners)) == len(owners) == 2 * n_keys + upr * len(rels)

    # look-alikes
    looks = [r for r in records if r["role"] == "lookalike"]
    assert Counter(r["lookalike_of"] for r in looks) == {k: 1 for k in versions}
    for r in looks:
        v = versions[r["lookalike_of"]]
        assert r["relation_id"] == v["old"]["relation_id"]
        assert r["subject"] != v["old"]["subject"]
        if r["shares"] == "old":
            assert r["value"] == v["old"]["value"]
        elif r["shares"] == "new":
            assert r["value"] == v["new"]["value"]
        else:
            assert r["shares"] == "none"
            assert not contains(r["value"], v["old"]["value"])
            assert not contains(r["value"], v["new"]["value"])
    sharing = [r for r in looks if r["shares"] != "none"]
    assert len(sharing) == n_keys // 2
    assert sum(r["shares"] == "old" for r in sharing) == len(sharing) // 2
    for flag in {r["seen"] for r in looks}:
        mine = [r for r in looks if r["seen"] is flag]
        share = [r for r in mine if r["shares"] != "none"]
        assert near_half(len(share), len(mine))
        assert near_half(sum(r["shares"] == "old" for r in share), len(share))
    for rid in rels:
        share = [r for r in looks if r["relation_id"] == rid and r["shares"] != "none"]
        assert near_half(len(share), cpr, 1.01)
        assert near_half(sum(r["shares"] == "old" for r in share), len(share), 1.01)

    # look-alikes that take the frame of their key: one half, in every cell
    by_id = {r["record_id"]: r for r in records}
    framed = [r for r in looks if r["lookalike_frame_source"] is not None]
    assert len(framed) == n_keys // 2
    for r in framed:
        src, v = by_id[r["lookalike_frame_source"]], versions[r["lookalike_of"]]
        assert src in (v["old"], v["new"]) and src["frame_source"] is None
        assert r["level"] == src["level"]
        if v["old"]["frame_condition"] == "same":
            assert src is v["old"]
        elif r["shares"] != "none":
            assert src is v[r["shares"]]             # the version whose value it states
    for flag in {r["seen"] for r in looks}:
        assert near_half(sum(r["seen"] is flag for r in framed),
                         sum(r["seen"] is flag for r in looks))
    cells = Counter((r["relation_id"], versions[r["lookalike_of"]]["old"]["frame_condition"],
                     r["shares"]) for r in looks)
    framed_cells = Counter((r["relation_id"],
                            versions[r["lookalike_of"]]["old"]["frame_condition"],
                            r["shares"]) for r in framed)
    for cell, n in cells.items():
        assert near_half(framed_cells[cell], n, 1.01), cell
    for rid in rels:
        assert near_half(sum(r["relation_id"] == rid for r in framed), cpr, 1.01)

    # frames and levels
    olds = [v["old"] for v in versions.values()]
    same = [r for r in olds if r["frame_condition"] == "same"]
    diff = [r for r in olds if r["frame_condition"] == "different"]
    assert len(same) == n_keys // 2
    assert sum(r["level"] == "L1" for r in same) == len(same) // 2
    assert sum(r["level"] == "L1" for r in diff) == len(diff) // 2
    for flag in {r["seen"] for r in olds}:
        assert near_half(sum(r["seen"] is flag for r in same),
                         sum(r["seen"] is flag for r in olds))
    for rid in rels:
        s = [r for r in same if r["relation_id"] == rid]
        d = [r for r in diff if r["relation_id"] == rid]
        assert near_half(len(s), cpr, 1.01)
        assert near_half(sum(r["level"] == "L1" for r in s), len(s), 1.01)
        assert near_half(sum(r["level"] == "L1" for r in d), len(d), 1.01)
    for role in ("lookalike", "unique", "other"):
        mine = [r for r in records if r["role"] == role
                and r["lookalike_frame_source"] is None]     # reworded on their own
        assert sum(r["level"] == "L1" for r in mine) == len(mine) // 2

    # other facts
    hosts = {}
    for r in records:
        if r["role"] in ("old", "new", "unique"):
            hosts.setdefault(r["subject"], {"relation": r["relation_id"], "values": []})
            hosts[r["subject"]]["values"].append(r["value"])
    type_relations = Counter(rel["subject_type"] for rel in rels.values())
    others = [r for r in records if r["role"] == "other"]
    assert len({r["subject"] for r in others}) == len(others)
    for r in others:
        host = hosts[r["subject"]]                      # a questioned subject
        assert r["relation_id"] != host["relation"]
        assert rels[r["relation_id"]]["subject_type"] == rels[host["relation"]]["subject_type"]
        assert type_relations[r["subject_type"]] > 1
        assert not any(contains(r["value"], v) for v in host["values"])

    # names against values and against each other
    values = [v.casefold() for vs in data["pools"].values() for v in vs]
    subjects = sorted({r["subject"] for r in records})
    for s in subjects:
        assert not any(v in s.casefold() or s.casefold() in v for v in values), s
    folded = [s.casefold() for s in subjects]
    assert len(set(folded)) == len(folded)
    assert not any(a in b for a in folded for b in folded if a != b)
    return {"relations": rels, "versions": versions, "n_keys": n_keys, "total": total}


# ── toy stores ───────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def toy():
    return load_registry(TOY)


@pytest.mark.parametrize("split,store", TOY_STORES)
@pytest.mark.parametrize("seed", [1, 2, 3, 20261124])
def test_toy_store_meets_every_rule_of_the_design(toy, split, store, seed):
    info = check_store(plan(toy, split, store, seed), TOY, split, store)
    # the toy composition, counted by hand: 6 keys and 2 unique per relation, 12 others
    n_rel = 5 if split == "test" else 4
    assert info["total"] == n_rel * (6 * 3 + 2) + 12


def test_toy_test_store_counts_by_hand(toy):
    records = plan(toy, "test", "test", 5)
    assert len(records) == 112
    looks = [r for r in records if r["role"] == "lookalike"]
    assert Counter(r["shares"] for r in looks) == {"none": 15, "old": 7, "new": 8}
    assert Counter(r["shares"] != "none" for r in looks if r["seen"]) == {True: 6, False: 6}
    assert Counter(r["frame_condition"] for r in records if r["role"] == "old") \
        == {"same": 15, "different": 15}
    # raft has one relation, so no raft carries a second fact
    assert not [r for r in records if r["role"] == "other" and r["subject_type"] == "raft"]
    assert {r["relation_id"] for r in records} == {"ts1", "ts2", "tu1", "tu2", "tu3"}


def test_calibration_store_has_no_unseen_relation_and_is_all_seen(toy):
    records = plan(toy, "calibration", "cal1", 5)
    assert {r["relation_id"] for r in records} == {"ts1", "ts2", "tc1", "tc2"}
    assert all(r["seen"] is True for r in records)


def test_old_takes_the_lower_position_and_positions_are_shuffled(toy):
    records = plan(toy, "test", "test", 9)
    by_id = sorted(records, key=lambda r: r["record_id"])
    assert [r["position"] for r in by_id] != list(range(len(records)))
    pos = {(r["key_id"], r["role"]): r["position"] for r in records}
    gaps = [pos[k, "new"] - pos[k, "old"] for k, role in pos if role == "old"]
    assert min(gaps) > 0 and max(gaps) > 10       # ordered, but not adjacent


def test_closed_set_substring_pair_is_never_one_key(toy):
    seen_pairs = set()
    for seed in range(40):
        for r_old, r_new in _version_pairs(plan(toy, "test", "test", seed), "tu2"):
            seen_pairs.add(frozenset((r_old["value"], r_new["value"])))
    assert frozenset(("B plus", "AB plus")) not in seen_pairs
    assert frozenset(("A plus", "AB plus")) in seen_pairs      # the pool is really in use
    assert len(seen_pairs) == 5                                # all C(4,2) pairs but that one


def _version_pairs(records, relation_id):
    keys = defaultdict(dict)
    for r in records:
        if r["role"] in ("old", "new") and r["relation_id"] == relation_id:
            keys[r["key_id"]][r["role"]] = r
    return [(v["old"], v["new"]) for v in keys.values()]


def test_values_of_a_pool_are_used_about_equally(toy):
    records = plan(toy, "test", "test", 4)
    used = Counter(r["value"] for r in records       # every value that was dealt afresh
                   if r["relation_id"] == "ts2" and r["shares"] in (None, "none"))
    assert len(used) == 5                           # the whole test half of the gemstone pool
    assert max(used.values()) - min(used.values()) <= 2


# ── determinism ──────────────────────────────────────────────────────────────
def test_same_seed_same_bytes_different_seed_different_bytes(toy):
    a = dumps(plan(toy, "test", "test", 11))
    assert a == dumps(plan(load_registry(TOY), "test", "test", 11))
    b = dumps(plan(toy, "test", "test", 12))
    assert a != b
    subjects = lambda text: {json.loads(l)["subject"] for l in text.splitlines()}  # noqa: E731
    assert subjects(a) != subjects(b)


def test_plan_does_not_depend_on_the_interpreter_hash_seed():
    code = ("import hashlib;"
            "from hnav.labeling.genset.registry import load_registry;"
            "from hnav.labeling.genset.plan import plan, dumps;"
            f"r = load_registry({str(TOY)!r});"
            "print(hashlib.sha256(dumps(plan(r, 'calibration', 'cal1', 31)).encode()).hexdigest())")
    digests = set()
    for hash_seed in ("0", "1", "4242"):
        env = dict(os.environ, PYTHONHASHSEED=hash_seed, PYTHONPATH=str(REPO))
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             env=env, cwd=str(REPO), check=True)
        digests.add(out.stdout.strip())
    assert len(digests) == 1
    here = hashlib.sha256(dumps(plan(load_registry(TOY), "calibration", "cal1", 31))
                          .encode()).hexdigest()
    assert digests == {here}


# ── disjointness ─────────────────────────────────────────────────────────────
def test_subjects_are_disjoint_across_stores_even_with_one_seed(toy):
    for seeds in ([5, 5, 5], [1, 2, 3]):
        subjects = [{r["subject"].casefold() for r in plan(toy, split, store, seed)}
                    for (split, store), seed in zip(TOY_STORES, seeds)]
        assert not subjects[0] & subjects[1]
        assert not subjects[0] & subjects[2]
        assert not subjects[1] & subjects[2]


def test_every_name_belongs_to_exactly_one_slot_whatever_its_case(toy):
    slots = Counter()
    for stype in toy.name_parts["schemes"]:
        for name in names_mod.candidates(toy, stype):
            slot = names_mod.slot_of(toy, name)
            assert slot == names_mod.slot_of(toy, name.upper())
            slots[slot] += 1
    # three stores and the development share: four partitions of 768 candidates
    assert set(slots) == {0, 1, 2, 3} and names_mod.dev_slot(toy) == 3
    assert min(slots.values()) > 150


def _values_by_pool(records, data):
    pool_of = {r["id"]: r["pool"] for r in data["table"]["relations"]}
    out = defaultdict(set)
    for r in records:
        out[pool_of[r["relation_id"]]].add(r["value"])
    return out


def test_split_pools_share_no_value_between_test_and_calibration(toy):
    data = raw(TOY)
    split_pools = {r["pool"] for r in data["table"]["relations"] if r["group"] == "seen"}
    assert split_pools == {"fruit", "gemstone"}
    test_values = _values_by_pool(plan(toy, "test", "test", 3), data)
    for store, seed in (("cal1", 3), ("cal2", 8)):
        cal_values = _values_by_pool(plan(toy, "calibration", store, seed), data)
        for kind in split_pools:
            assert test_values[kind] and cal_values[kind]
            assert not test_values[kind] & cal_values[kind]
            # together the two halves are the pool: nothing is left out of both
            assert test_values[kind] | cal_values[kind] <= set(data["pools"][kind])


# ── names ────────────────────────────────────────────────────────────────────
def test_a_name_that_is_a_pool_value_is_never_drawn(tmp_path, toy):
    target = "Unit Zimbo"
    assert target in set(names_mod.candidates(toy, "robot"))
    home = names_mod.slot_of(toy, target)
    home_store = next(s.id for s in toy.stores.values() if s.slot == home)
    drawn = lambda reg: {n for seed in range(12) for n in      # noqa: E731
                         names_mod.NameFactory(reg, home_store, seed).take("robot", 40)}
    assert target in drawn(toy)                      # drawable in the untouched registry

    root = tmp_path / "registry"
    shutil.copytree(TOY, root)
    path = root / "pools/colour.json"
    data = json.loads(path.read_text())
    data["values"].append("unit zimbo")              # same name, other case
    path.write_text(json.dumps(data))
    changed = load_registry(root)
    assert names_mod.slot_of(changed, target) == home
    assert target not in drawn(changed)


def test_a_name_containing_a_value_or_an_earlier_name_is_refused(toy):
    factory = names_mod.NameFactory(toy, "test", 1)
    assert factory.acceptable("Pip Zimbo")
    assert not factory.acceptable("Ruby Zimbo")       # contains the gemstone "ruby"
    assert not factory.acceptable("Awl")              # equals the tool "awl"
    factory._taken.append("pip zimbo")
    assert not factory.acceptable("PIP ZIMBO")
    assert not factory.acceptable("Pip Zimbo the Tall")
    assert not factory.acceptable("Zimbo")
    assert factory.acceptable("Nell Zimbo")


def test_a_scheme_that_runs_dry_stops_the_plan(tmp_path):
    root = tmp_path / "registry"
    shutil.copytree(TOY, root)
    path = root / "name_parts.json"
    data = json.loads(path.read_text())
    data["schemes"]["robot"]["parts"]["word"] = ["Unit"]      # 32 names over three slots
    path.write_text(json.dumps(data))
    with pytest.raises(PlanError, match="ran out of names"):
        plan(load_registry(root), "test", "test", 1)


# ── allocation helper against brute force ────────────────────────────────────
def test_allocate_gives_floor_or_ceiling_of_the_exact_share():
    rng = random.Random(0)
    for _ in range(300):
        sizes = {i: rng.randint(0, 9) for i in range(rng.randint(1, 6))}
        total = sum(sizes.values())
        target = rng.randint(0, total)
        got = allocate(sizes, target, random.Random(rng.random()))
        assert sum(got.values()) == target
        for k, n in sizes.items():
            lo = n * target // total if total else 0
            hi = -(-n * target // total) if total else 0
            assert lo <= got[k] <= hi
            assert 0 <= got[k] <= n
    with pytest.raises(PlanError):
        allocate({"a": 2}, 3, random.Random(0))


# ── other refusals ───────────────────────────────────────────────────────────
def test_store_and_split_must_agree(toy):
    with pytest.raises(PlanError, match="belongs to the calibration split"):
        plan(toy, "test", "cal1", 1)
    with pytest.raises(PlanError, match="unknown store"):
        plan(toy, "test", "cal9", 1)


def test_too_many_other_facts_is_refused(tmp_path):
    root = tmp_path / "registry"
    shutil.copytree(TOY, root)
    path = root / "relations.json"
    data = json.loads(path.read_text())
    data["composition"]["others"] = 33          # the test store has 32 eligible subjects
    path.write_text(json.dumps(data))
    reg = load_registry(root)
    with pytest.raises(PlanError, match="only 32 questioned subjects"):
        plan(reg, "test", "test", 1)
    data["composition"]["others"] = 32
    path.write_text(json.dumps(data))
    check_store(plan(load_registry(root), "test", "test", 1), root, "test", "test")


# ── the registered seeds ─────────────────────────────────────────────────────
def test_registered_seeds_are_the_ones_of_the_design():
    assert REGISTERED_SEEDS == {"test": 2026112601, "cal1": 2026112611, "cal2": 2026112612,
                                "cal3": 2026112613, "cal4": 2026112614}
    design = (REPO / "paper/PROTOCOL_TESTSET_DESIGN.md").read_text(encoding="utf-8")
    assert "2026112601 for the test store, 2026112611 to 2026112614" in " ".join(design.split())


@pytest.mark.parametrize("store,seed", sorted(REGISTERED_SEEDS.items()))
def test_plan_refuses_a_registered_seed_without_the_registration_commit(toy, store, seed):
    split = "test" if store == "test" else "calibration"
    with pytest.raises(RegisteredSeedError, match="registered seed"):
        plan(toy, split, store, seed)
    with pytest.raises(RegisteredSeedError, match="registered seed"):
        plan(toy, "test", "test", seed)


def test_cli_refuses_registered_seed_and_writes_nothing(tmp_path, capsys):
    out = tmp_path / "out"
    code = plan_mod.main(["--registry", str(TOY), "--split", "test", "--store", "test",
                          "--seed", "2026112601", "--out-dir", str(out)])
    assert code == 2
    assert not out.exists()
    assert "refused" in capsys.readouterr().err


def test_registration_commit_opens_only_the_matching_store(tmp_path, toy):
    # Toy registry: these records are not the registered sets.
    commit = "0123abc"
    records = plan(toy, "test", "test", 2026112601, registered_commit=commit)
    check_store(records, TOY, "test", "test")
    plan(toy, "calibration", "cal1", 2026112611, registered_commit=commit)
    with pytest.raises(RegisteredSeedError, match="not the registered seed of store"):
        plan(toy, "calibration", "cal1", 2026112601, registered_commit=commit)
    with pytest.raises(RegisteredSeedError, match="not the registered seed of store"):
        plan(toy, "calibration", "cal2", 2026112611, registered_commit=commit)
    with pytest.raises(RegisteredSeedError, match="not a commit hash"):
        plan(toy, "test", "test", 2026112601, registered_commit="after registration")
    code = plan_mod.main(["--registry", str(TOY), "--split", "test", "--store", "test",
                          "--seed", "2026112601", "--out-dir", str(tmp_path / "o"),
                          "--registered-commit", commit])
    assert code == 0


def test_cli_writes_the_plan_and_prints_counts_only(tmp_path, toy, capsys):
    out = tmp_path / "out"
    code = plan_mod.main(["--registry", str(TOY), "--split", "calibration", "--store", "cal2",
                          "--seed", "77", "--out-dir", str(out)])
    assert code == 0
    records = plan(toy, "calibration", "cal2", 77)
    assert (out / "plan.jsonl").read_text(encoding="utf-8") == dumps(records)
    assert plan_mod.read_jsonl(out / "plan.jsonl") == records
    printed = capsys.readouterr().out
    assert json.loads(printed)["records"] == len(records)
    assert not any(r["subject"] in printed for r in records)


# ── feasibility on the committed registry: in memory, throwaway seeds ────────
@pytest.fixture(scope="module")
def real_stores():
    assert not {THROWAWAY + i for i in range(5)} & set(REGISTERED_SEEDS.values())
    reg = load_registry(DATA_DIR)
    return [plan(reg, split, store, THROWAWAY + i)
            for i, (split, store) in enumerate(REAL_STORES)]


def test_real_registry_supports_the_test_store_of_the_design(real_stores):
    records = real_stores[0]
    info = check_store(records, DATA_DIR, "test", "test")
    # §3 of the design, as numbers
    assert len(records) == 1250
    assert Counter(r["role"] for r in records) == {"old": 300, "new": 300, "lookalike": 300,
                                                   "unique": 100, "other": 250}
    assert len(info["relations"]) == 20
    assert sum(r["questioned"] and r["role"] != "new" for r in records) == 400
    looks = [r for r in records if r["role"] == "lookalike"]
    assert Counter(r["shares"] for r in looks) == {"none": 150, "old": 75, "new": 75}
    for flag in (True, False):
        mine = [r for r in looks if r["seen"] is flag]
        assert len(mine) == 150 and sum(r["shares"] != "none" for r in mine) == 75
        assert sorted(Counter(r["shares"] for r in mine if r["shares"] != "none").values()) \
            == [37, 38]
    olds = [r for r in records if r["role"] == "old"]
    for flag in (True, False):
        assert Counter(r["frame_condition"] for r in olds if r["seen"] is flag) \
            == {"same": 75, "different": 75}
    per_relation = Counter((r["relation_id"], r["frame_condition"]) for r in olds)
    assert set(per_relation.values()) == {7, 8}
    # exact halves among the records reworded on their own; a look-alike that takes a
    # frame has the level of its source, so the store as a whole is only near a half
    own = [r for r in records if r["frame_source"] is None
           and r["lookalike_frame_source"] is None]
    assert len(own) == 1250 - 150 - 150
    assert abs(sum(r["level"] == "L1" for r in own) - len(own) / 2) <= 1
    assert abs(sum(r["level"] == "L1" for r in records) - 625) <= 15
    assert sum(r["lookalike_frame_source"] is not None for r in looks) == 150


def test_real_registry_supports_four_calibration_stores(real_stores):
    pairs = questions = 0
    for (split, store), records in zip(REAL_STORES[1:], real_stores[1:]):
        info = check_store(records, DATA_DIR, split, store)
        assert len(records) == 1250
        assert {r["relation_id"][0] for r in records} == {"s", "c"}
        pairs += info["n_keys"]
        questions += sum(r["role"] in ("old", "unique") for r in records)
    assert (pairs, questions) == (1200, 1600)        # §5: against the minimum of 1,000 and 200


def test_real_stores_share_no_subject_and_split_pools_share_no_value(real_stores):
    subjects = [{r["subject"].casefold() for r in records} for records in real_stores]
    assert all(len(s) == 700 for s in subjects)
    for i in range(5):
        for j in range(i + 1, 5):
            assert not subjects[i] & subjects[j]
    data = raw(DATA_DIR)
    split_pools = {r["pool"] for r in data["table"]["relations"] if r["group"] == "seen"}
    test_values = _values_by_pool(real_stores[0], data)
    for records in real_stores[1:]:
        cal_values = _values_by_pool(records, data)
        for kind in split_pools:
            assert not test_values[kind] & cal_values[kind], kind


def test_real_name_schemes_have_room_for_five_stores(real_stores):
    reg = load_registry(DATA_DIR)
    need = Counter()
    for records in real_stores:
        for stype, n in Counter(r["subject_type"] for r in records
                                if r["role"] in ("old", "unique", "lookalike")).items():
            need[stype] = max(need[stype], n)
    for stype, n in need.items():
        per_slot = names_mod.capacity(reg, stype) / len(reg.stores)
        assert per_slot >= 2 * n, f"{stype}: {per_slot:.0f} names per store for {n} subjects"


def test_canonical_store_is_far_inside_the_nine_chunk_budget_by_a_crude_estimate(real_stores):
    # Not the benchmark's tokenizer (that check lives in assemble and needs tiktoken):
    # a deliberately pessimistic 3 characters per token, on the canonical wording.
    budget = 9 * 4096
    for records in real_stores:
        chars = sum(len(f"{r['position']}. {r['canonical']}\n") for r in records)
        assert chars / 3 < 0.7 * budget
        assert max(len(r["canonical"].split()) for r in records) <= 20


# ── frame condition is not confounded with value type or kind ────────────────
def _olds(records):
    return [r for r in records if r["role"] == "old"]


def test_nested_allocation_keeps_every_level_within_one_of_its_share():
    rng = random.Random(3)
    for _ in range(200):
        cells = {(g, p, i): rng.randint(0, 9) for g in "ab" for p in "xy"
                 for i in range(rng.randint(1, 3))}
        total = sum(cells.values())
        target = rng.randint(0, total)
        got = plan_mod._nested(cells, [lambda c: c[0], lambda c: c[1]], target,
                               random.Random(rng.random()))
        assert sum(got.values()) == target and all(0 <= got[c] <= n for c, n in cells.items())
        if not total:
            continue
        outer = {}
        for g in "ab":
            size = sum(n for c, n in cells.items() if c[0] == g)
            outer[g] = sum(got[c] for c in cells if c[0] == g)
            assert abs(outer[g] - size * target / total) < 1
            for q in "xy":
                sub = sum(n for c, n in cells.items() if c[:2] == (g, q))
                have = sum(got[c] for c in cells if c[:2] == (g, q))
                if size:
                    assert abs(have - sub * outer[g] / size) < 1


def test_person_valued_follows_the_registry_and_else_the_question(toy):
    assert not any(plan_mod.person_valued(toy, r) for r in toy.relations)   # what / which
    real = load_registry(DATA_DIR)
    flags = {r.id: plan_mod.person_valued(real, r) for r in real.relations}
    # independent reading of the committed table: the value type its pool file declares
    declared = {}
    for path in (DATA_DIR / "pools").glob("*.json"):
        d = json.loads(path.read_text(encoding="utf-8"))
        declared[d["kind"]] = d.get("value_type", "")
    assert all(declared.values()), "every committed pool declares a value type"
    assert flags == {r.id: declared[r.pool] == "person" for r in real.relations}
    assert 0 < sum(flags.values()) < len(flags)


def test_frame_condition_is_balanced_inside_person_valued_and_multi_valued_relations(
        real_stores):
    reg = load_registry(DATA_DIR)
    table = {r["id"]: r for r in raw(DATA_DIR)["table"]["relations"]}
    pool_type = {}
    for path in (DATA_DIR / "pools").glob("*.json"):
        d = json.loads(path.read_text(encoding="utf-8"))
        pool_type[d["kind"]] = d.get("value_type", "")
    for records in real_stores:
        olds = _olds(records)
        person = lambda r: pool_type[table[r["relation_id"]]["pool"]] == "person"   # noqa: E731
        multi = lambda r: table[r["relation_id"]]["kind"] == "multi"               # noqa: E731
        assert any(person(r) for r in olds) and any(multi(r) for r in olds)
        for name, pick in (("person", person), ("not person", lambda r: not person(r)),
                           ("multi", multi), ("single", lambda r: not multi(r))):
            mine = [r for r in olds if pick(r)]
            same = sum(r["frame_condition"] == "same" for r in mine)
            # two seen/unseen groups, each within a half of its share
            assert abs(same - len(mine) / 2) <= 1, (name, same, len(mine))
        for flag in {r["seen"] for r in olds}:
            for p_flag in (True, False):
                for m_flag in (True, False):
                    cell = [r for r in olds if r["seen"] is flag and person(r) is p_flag
                            and multi(r) is m_flag]
                    same = sum(r["frame_condition"] == "same" for r in cell)
                    assert abs(same - len(cell) / 2) <= 1, (flag, p_flag, m_flag)
    assert reg.composition.conflicted_per_relation == 15


def test_frame_balance_on_a_registry_built_to_be_awkward(tmp_path):
    # toy relations given person questions and odd key counts: 7 keys per relation
    root = tmp_path / "registry"
    shutil.copytree(TOY, root)
    path = root / "relations.json"
    data = json.loads(path.read_text())
    data["composition"].update(conflicted_per_relation=7, unique_per_relation=1, others=4)
    for rel in data["relations"]:
        if rel["id"] in ("ts2", "tu1", "tu3"):
            rel["question"] = "Who holds " + rel["question"][0].lower() + rel["question"][1:]
    path.write_text(json.dumps(data))
    reg = load_registry(root)
    who = {"ts2", "tu1", "tu3"}
    assert {r.id for r in reg.relations if plan_mod.person_valued(reg, r)} == who | set()
    for seed in range(12):
        olds = _olds(plan(reg, "test", "test", seed))
        assert sum(r["frame_condition"] == "same" for r in olds) == 35 // 2
        for pick in (lambda r: r["relation_id"] in who, lambda r: r["relation_id"] not in who,
                     lambda r: r["relation_id"] == "ts2"):          # ts2 is the multi one
            mine = [r for r in olds if pick(r)]
            assert abs(sum(r["frame_condition"] == "same" for r in mine) - len(mine) / 2) <= 1


# ── the development split ────────────────────────────────────────────────────
def test_development_seeds_cannot_collide_with_the_registered_ones():
    assert DEV_SEEDS == {f"dev{i}": 2026112500 + i for i in range(1, 10)}
    assert not set(DEV_SEEDS.values()) & set(REGISTERED_SEEDS.values())
    assert max(DEV_SEEDS.values()) < min(REGISTERED_SEEDS.values())


@pytest.mark.parametrize("size,composition,total", [("full", (6, 2, 12), 4 * 20 + 12),
                                                    ("small", (2, 1, 4), 4 * 7 + 4)])
def test_toy_development_store_meets_every_rule_of_the_design(toy, size, composition, total):
    for store in ("dev1", "dev4"):
        records = plan(toy, "dev", store, DEV_SEEDS[store], size=size)
        # checked as a calibration-shaped store (relations, value halves, all seen)
        # that calls itself dev
        info = check_store(records, TOY, "dev", store, composition)
        assert info["total"] == total == len(records)
        assert {r["split"] for r in records} == {"dev"}
        assert {r["relation_id"] for r in records} == {"ts1", "ts2", "tc1", "tc2"}
        assert all(r["record_id"].startswith(f"d{store[-1]}-") for r in records)


def test_small_composition_is_the_registry_s_scaled_by_four_fifteenths():
    real = load_registry(DATA_DIR)
    assert plan_mod.composition_for(real, "full") == (15, 5, 250)
    assert plan_mod.composition_for(real, "small") == (4, 1, 250 * 4 // 15)
    records = plan(real, "dev", "dev1", DEV_SEEDS["dev1"], size="small")
    assert len(records) == 20 * (3 * 4 + 1) + 66 == 326


def test_development_values_come_from_the_calibration_halves_only(toy):
    data = raw(TOY)
    dev = _values_by_pool(plan(toy, "dev", "dev2", DEV_SEEDS["dev2"]), data)
    test_values = _values_by_pool(plan(toy, "test", "test", 3), data)
    cal_values = _values_by_pool(plan(toy, "calibration", "cal1", 3), data)
    for kind in ("fruit", "gemstone"):               # the pools both splits use
        assert dev[kind] and not dev[kind] & test_values[kind]
        assert dev[kind] <= cal_values[kind]


def test_no_name_of_the_development_share_can_ever_be_drawn_by_a_registered_store(toy):
    """The mechanism itself, over the whole name space, not over a few sampled plans."""
    dev_names, by_slot = set(), defaultdict(set)
    for stype in toy.name_parts["schemes"]:
        for name in names_mod.candidates(toy, stype):
            slot = names_mod.slot_of(toy, name)
            (dev_names if slot == names_mod.dev_slot(toy) else by_slot[slot]).add(name.casefold())
    assert dev_names and set(by_slot) == {0, 1, 2}
    for store, spec in toy.stores.items():
        for stype in toy.name_parts["schemes"]:
            for seed in (1, 2026112501, 2026112601):
                queue = names_mod.NameFactory(toy, store, seed)._queue(stype)
                assert queue and {n.casefold() for n in queue} <= by_slot[spec.slot]
    for size, subslots in plan_mod.DEV_SIZES.items():
        for stype in toy.name_parts["schemes"]:
            queue = names_mod.NameFactory(toy, "dev1", 2026112501,
                                          dev_subslots=subslots)._queue(stype)
            assert queue and {n.casefold() for n in queue} <= dev_names
            assert {names_mod.dev_subslot(toy, n) for n in queue} <= subslots
    assert not plan_mod.DEV_SIZES["small"] & plan_mod.DEV_SIZES["full"]
    with pytest.raises(Exception, match="store of the registry"):
        names_mod.NameFactory(toy, "test", 1, dev_subslots={0})
    with pytest.raises(Exception, match="unknown store"):
        names_mod.NameFactory(toy, "dev1", 1)


def test_development_subjects_are_disjoint_from_every_registered_store_and_across_sizes():
    real = load_registry(DATA_DIR)
    registered = set()
    for i, (split, store) in enumerate(REAL_STORES):
        registered |= {r["subject"].casefold() for r in plan(real, split, store, THROWAWAY + i)}
    small = {r["subject"].casefold()
             for r in plan(real, "dev", "dev1", DEV_SEEDS["dev1"], size="small")}
    full = {r["subject"].casefold() for r in plan(real, "dev", "dev2", DEV_SEEDS["dev2"])}
    twins = {r["subject"].casefold()
             for r in plan_twins(real, "dev", "dev2", DEV_SEEDS["dev2"], 200)}
    assert len(small) == 180 and len(full) == 700 and len(twins) == 200
    assert not small & registered and not full & registered and not twins & registered
    assert not small & full and not twins & full and not twins & small


def test_development_and_registered_stores_refuse_each_other(toy, tmp_path, capsys):
    dev_seed = DEV_SEEDS["dev1"]
    for split, store, seed, kw, match in [
            ("test", "dev1", 5, {}, "development store"),
            ("calibration", "dev1", dev_seed, {}, "development store"),
            ("test", "test", dev_seed, {}, "development seed"),
            ("calibration", "cal1", dev_seed, {}, "development seed"),
            ("dev", "test", dev_seed, {}, "store of the registry"),
            ("dev", "cal1", dev_seed, {}, "store of the registry"),
            ("dev", "dev1", 5, {}, "not the development seed"),
            ("dev", "dev1", DEV_SEEDS["dev2"], {}, "not the development seed"),
            ("dev", "dev10", dev_seed, {}, "not a development store"),
            ("dev", "dev1", dev_seed, {"registered_commit": "0123abc"}, "never a registered"),
            ("test", "test", 5, {"size": "small"}, "development stores only"),
            ("calibration", "cal1", 5, {"size": "small"}, "development stores only")]:
        with pytest.raises(SplitMixError, match=match):
            plan(toy, split, store, seed, **kw)
    for seed in REGISTERED_SEEDS.values():           # with or without the commit
        with pytest.raises(PlanError):
            plan(toy, "dev", "dev1", seed)
        with pytest.raises(PlanError):
            plan(toy, "dev", "dev1", seed, registered_commit="0123abc")
    with pytest.raises(PlanError, match="unknown split"):
        plan(toy, "development", "dev1", dev_seed)
    with pytest.raises(PlanError, match="unknown size"):
        plan(toy, "dev", "dev1", dev_seed, size="tiny")
    out = tmp_path / "o"
    code = plan_mod.main(["--registry", str(TOY), "--split", "test", "--store", "test",
                          "--seed", str(dev_seed), "--out-dir", str(out)])
    assert code == 2 and not out.exists() and "refused" in capsys.readouterr().err


def test_a_registry_store_with_a_development_prefix_is_refused(tmp_path):
    root = tmp_path / "registry"
    shutil.copytree(TOY, root)
    path = root / "relations.json"
    data = json.loads(path.read_text())
    data["stores"]["cal2"]["record_prefix"] = "d1-"
    path.write_text(json.dumps(data))
    with pytest.raises(PlanError, match="id prefix of the development store"):
        plan(load_registry(root), "dev", "dev1", DEV_SEEDS["dev1"])


# ── frame twins ──────────────────────────────────────────────────────────────
def test_frame_twins_are_the_same_fact_twice_at_two_levels(tmp_path):
    # the toy gnome scheme is too small for a full store and its twins: add first names
    root = tmp_path / "registry"
    shutil.copytree(TOY, root)
    path = root / "name_parts.json"
    data = json.loads(path.read_text())
    data["schemes"]["gnome"]["parts"]["first"] += ["Quill", "Vesper", "Yarrow", "Dunmore",
                                                   "Ember", "Fenwick", "Greta", "Hollis"]
    path.write_text(json.dumps(data))
    toy = load_registry(root)
    seed = DEV_SEEDS["dev3"]
    twins = plan_twins(toy, "dev", "dev3", seed, 10)
    assert len(twins) == 20 and all(tuple(r) == FIELDS for r in twins)
    assert [r["position"] for r in twins] == list(range(20))
    assert len({r["record_id"] for r in twins}) == 20
    pairs = defaultdict(list)
    for r in twins:
        assert (r["role"], r["frame_condition"], r["questioned"]) == ("twin", "different", False)
        assert r["frame_source"] is None and r["lookalike_frame_source"] is None
        pairs[r["key_id"]].append(r)
    assert len(pairs) == 10
    rels = {r["id"]: r for r in raw(TOY)["table"]["relations"]}
    for a, b in pairs.values():
        assert (a["subject"], a["value"], a["canonical"]) == (b["subject"], b["value"],
                                                              b["canonical"])
        assert {a["level"], b["level"]} == {"L1", "L2"}
        assert a["canonical"] == rels[a["relation_id"]]["canonical"] \
            .replace("{s}", a["subject"]).replace("{o}", a["value"])
    assert sum(a["level"] == "L1" for a, _ in pairs.values()) == 5      # order balanced
    per_rel = Counter(a["relation_id"] for a, _ in pairs.values())
    assert set(per_rel) == {"ts1", "ts2", "tc1", "tc2"} and set(per_rel.values()) == {2, 3}
    subjects = [a["subject"] for a, _ in pairs.values()]
    assert len(set(subjects)) == 10                                      # one subject a pair
    store = {r["subject"] for r in plan(toy, "dev", "dev3", seed)}
    assert not set(subjects) & store                                     # never a store subject
    assert plan_mod.dumps(twins) == plan_mod.dumps(plan_twins(toy, "dev", "dev3", seed, 10))
    cal = plan_twins(toy, "calibration", "cal1", 9, 4)
    assert {r["split"] for r in cal} == {"calibration"} and len(cal) == 8
    assert not {r["subject"] for r in cal} & {r["subject"]
                                             for r in plan(toy, "calibration", "cal1", 9)}


def test_frame_twins_are_refused_for_the_test_split(toy, tmp_path, capsys):
    with pytest.raises(TwinsRefused, match="refused for the test split"):
        plan_twins(toy, "test", "test", 5, 4)
    with pytest.raises(TwinsRefused):
        plan_twins(toy, "test", "test", 2026112601, 4, registered_commit="0123abc")
    with pytest.raises(PlanError, match="registered seed"):
        plan_twins(toy, "calibration", "cal1", 2026112611, 4)
    with pytest.raises(PlanError, match="at least 1"):
        plan_twins(toy, "dev", "dev1", DEV_SEEDS["dev1"], 0)
    out = tmp_path / "o"
    code = plan_mod.main(["--registry", str(TOY), "--split", "test", "--store", "test",
                          "--seed", "5", "--twins", "4", "--out-dir", str(out)])
    assert code == 2 and not out.exists() and "refused" in capsys.readouterr().err
    code = plan_mod.main(["--registry", str(TOY), "--split", "dev", "--store", "dev1",
                          "--seed", str(DEV_SEEDS["dev1"]), "--size", "small", "--twins", "4",
                          "--out-dir", str(out)])
    assert code == 0
    assert (out / "twins_plan.jsonl").read_text(encoding="utf-8") == plan_mod.dumps(
        plan_twins(toy, "dev", "dev1", DEV_SEEDS["dev1"], 4, size="small"))
    plan_records = plan_mod.read_jsonl(out / "plan.jsonl")
    assert not any(r["role"] == "twin" for r in plan_records)           # never in a store


# ── values as the scorer sees them ───────────────────────────────────────────
def test_under_the_scorer_rule_no_key_and_no_lookalike_can_be_confused(tmp_path):
    """"The Plum" and "plum!" differ ignoring case, and neither contains the other as
    text, but the substring scorer reads both as "plum". With the registry's scorer
    rule switched on they may never be the two values of one key, nor a look-alike's
    value beside a key value, and a name the scorer reads as a value is not drawn."""
    from hnav.labeling.genset.registry import normalize_answer
    root = tmp_path / "registry"
    shutil.copytree(TOY, root)
    path = root / "pools/grade.json"
    data = json.loads(path.read_text())
    data["values"] = ["The Mauve", "mauve!", "Ochre-", "an ochre", "umber"]
    data.pop("never_pair", None)
    data["closed"] = True
    path.write_text(json.dumps(data))

    def confusable(records):
        keys = defaultdict(dict)
        for r in records:
            if r["relation_id"] == "tu2" and r["role"] in ("old", "new"):
                keys[r["key_id"]][r["role"]] = r["value"]
        looks = [(r["value"], keys[r["lookalike_of"]]) for r in records
                 if r["relation_id"] == "tu2" and r["role"] == "lookalike"
                 and r["shares"] == "none"]
        norm = normalize_answer
        clash = lambda a, b: norm(a) in norm(b) or norm(b) in norm(a)       # noqa: E731
        return sum(clash(v["old"], v["new"]) for v in keys.values()) \
            + sum(clash(lv, v) for lv, key in looks for v in key.values())

    plain = load_registry(root, validate_rules=False)
    assert plain.substring_rule == "casefold"
    assert sum(confusable(plan(plain, "test", "test", seed)) for seed in range(20)) > 0
    table = json.loads((root / "relations.json").read_text())
    table["substring_rule"] = "scorer"
    (root / "relations.json").write_text(json.dumps(table))
    scorer = load_registry(root, validate_rules=False)
    assert scorer.substring_rule == "scorer"
    for seed in range(20):
        assert confusable(plan(scorer, "test", "test", seed)) == 0

    factory = names_mod.NameFactory(scorer, "test", 1)
    assert not factory.acceptable("Umber")                  # equals a value ignoring case
    assert not factory.acceptable("The Mauve, Unit")        # the scorer reads "mauve unit"
    assert names_mod.NameFactory(plain, "test", 1).acceptable("Mauve Unit")
    assert not factory.acceptable("Mauve Unit")             # contains the value "mauve"
    for f in (factory, names_mod.NameFactory(plain, "test", 1)):
        f._taken.append("pip zimbo")
        f._taken_scorer.append("pip zimbo")
    plain_factory = f
    assert plain_factory.acceptable("Pip, Zimbo")           # differs as text
    assert not factory.acceptable("Pip, Zimbo")             # the scorer reads "pip zimbo"
    assert factory.acceptable("Nell Zimbo")

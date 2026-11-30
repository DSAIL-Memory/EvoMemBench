"""Offline deletion-rule replay: ground truth, stand-ins, guards, committed
numbers.

The classification is checked against hand-written answers AND against
``detector_gap.classify_drops`` (the criterion the campaign's void condition 4
uses); the real-store numbers are checked against counts that come from a
different committed file (``conflict_pairs.json``) and a different code path.
"""
from __future__ import annotations

import gzip
import json

import pytest

from hnav.labeling.conflict_analysis import PREFIX_RELS, SUFFIX_RELS, parse
from hnav.stage1 import dev_rule_replay as R

CTX = """Here is a list of facts:
0. Ada Quill was born in the city of London.
1. Ben Rook was born in the city of London.
2. Ada Quill was born in the city of Leeds.
3. The capital of Norland is Arden.
4. The capital of Norland is Brill.
5. The capital of Norland is Arden.
6. Cy Vane is married to Dee Moss.
7. zebra quantum mist over the harbour
8. Ben Rook is married to Eve Hart.
"""


def _store():
    return R.build_store(CTX, parse)


def test_build_store_keys_and_superseded_by_hand():
    st = _store()
    assert st["serials"] == list(range(9))
    assert st["keys"][7] is None and st["objects"][7] is None
    assert st["keys"][0] == st["keys"][2] != st["keys"][1]
    # 0 is superseded by 2; 3 by 4 (a later different value exists even though
    # 5 restores 3's value); 4 by 5; nothing else
    assert st["superseded"] == {0, 3, 4}
    assert len(st["members"]) == 5
    with pytest.raises(ValueError):
        R.build_store("0. Ada Quill was born in the city of London.\n"
                      "0. Ada Quill was born in the city of Leeds.\n", parse)


def test_stand_ins():
    st = _store()
    # same relation, different subject, SAME value: the look-alike
    assert R.passes(st, 0, 1, "same_relation") and not R.passes(st, 0, 1, "oracle")
    assert R.passes(st, 0, 2, "same_relation") and R.passes(st, 0, 2, "oracle")
    # identical sentences do not pass either stand-in
    assert not R.passes(st, 3, 5, "same_relation")
    assert not R.passes(st, 3, 5, "oracle")
    # different relation, same subject
    assert not R.passes(st, 1, 8, "same_relation")
    # an unparsed record passes nothing
    assert not R.passes(st, 7, 0, "same_relation")
    with pytest.raises(ValueError):
        R.passes(st, 0, 1, "nli")


@pytest.mark.parametrize("drop,want", [
    ({0}, {0: "superseded"}),
    ({2}, {2: "harmful"}),                      # newest survivor says London
    ({0, 2}, {0: "harmful", 2: "harmful"}),     # key erased
    ({1}, {1: "harmful"}),                      # single-record key erased
    ({3, 4}, {3: "superseded", 4: "superseded"}),
    ({5}, {5: "harmful"}),                      # newest survivor says Brill
    ({4, 5}, {4: "superseded", 5: "same_value"}),   # 3 still says Arden
    ({7}, {7: "harmful"}),                      # unparsed
    (set(), {}),
])
def test_classify_by_hand(drop, want):
    assert R.classify(_store(), drop) == want


def test_classify_agrees_with_detector_gap_on_every_subset_of_a_store():
    """Exhaustive over all 2^9 deletion sets of the hand-built store, against
    the campaign's own criterion."""
    from hnav.stage1.detector_gap import (blank_metrics, classify_drops,
                                          fact_table)
    st = _store()
    table = fact_table({"context": CTX})
    for mask in range(2 ** 9):
        drop = {i for i in range(9) if mask >> i & 1}
        cls = R.classify(st, drop)
        m = blank_metrics()
        classify_drops(m, [f"fact:{i}" for i in sorted(drop)], table)
        got = {w: sum(v == w for v in cls.values())
               for w in ("superseded", "same_value", "harmful")}
        # both count the unparsed record 7 as harmful when it is deleted
        assert got["superseded"] == m["n_suppressed_superseded"]
        assert got["same_value"] == m["n_suppressed_same_value"]
        assert got["harmful"] == m["n_suppressed_harmful"]


def test_score_totals_split_and_key_erasure_count():
    st = _store()
    s = R.score(st, {0, 2, 4})
    t = s["total"]
    assert (t["n_deleted"], t["superseded_deleted"], t["harmful"],
            t["same_value"]) == (3, 1, 2, 0)
    assert t["n_superseded_in_store"] == 3 and t["recall"] == pytest.approx(1 / 3)
    assert t["keys_harmed"] == 1 and t["keys_erased"] == 1
    assert t["harmful_single_record_key"] == 0
    assert R.score(st, {1, 2})["total"]["harmful_single_record_key"] == 1
    born = s["by_relation"]["| was born in the city of "]
    assert (born["harmful"], born["n_superseded_in_store"]) == (2, 1)
    assert s["by_value_type"]["person_valued"]["n_deleted"] == 0
    assert s["by_value_type"]["other_valued"]["n_deleted"] == 3
    # harmed but not erased: the latest is deleted, an older value survives
    t2 = R.score(st, {2})["total"]
    assert t2["keys_harmed"] == 1 and t2["keys_erased"] == 0
    # a deleted marriage record lands in the person-valued split
    assert R.score(st, {6})["by_value_type"]["person_valued"]["harmful"] == 1


def test_replay_on_the_hand_store_shows_erasure_and_its_repair():
    st = _store()
    # 0-2 same key (0.97); 1-2 look-alike edge to the NEWEST record of Ada's
    # key... 1 is earlier than 2, so the look-alike edge deletes Ben's only
    # record under every rule that looks from 1's side only.
    pairs = [(0, 2, 0.97), (1, 2, 0.90), (0, 1, 0.95), (3, 4, 0.99), (4, 5, 0.99)]
    res = R.replay_store(st, pairs, thresholds=(0.80, 0.96))
    cell = {(c["stand_in"], c["threshold"], c["rule"]): c["total"]
            for c in res["cells"]}
    # same_relation at 0.80: edges 0-2, 1-2, 0-1, 3-4, 4-5 (3-5 is absent)
    comp = cell[("same_relation", 0.80, "component")]
    assert (comp["superseded_deleted"], comp["harmful"]) == (3, 1)   # Ben erased
    near = cell[("same_relation", 0.80, "nearest_partner")]
    # 1's best partner is 0 (0.95, EARLIER) -> Ben's record survives;
    # 3's and 4's best partners tie at 0.99: 3 has only 4 (later) -> deleted;
    # 4 has 3 (earlier) and 5 (later) tied -> NOT deleted (tie rule)
    assert (near["superseded_deleted"], near["harmful"]) == (2, 0)
    # oracle: only same-key different-value edges; no harm under any rule
    for rule in R.RULES:
        o = cell[("oracle", 0.80, rule)]
        assert o["harmful"] == 0 and o["same_value"] == 0
    assert cell[("oracle", 0.80, "component")]["superseded_deleted"] == 3
    # at 0.96 only 0-2, 3-4, 4-5 remain: the stand-ins coincide
    for rule in R.RULES:
        assert cell[("same_relation", 0.96, rule)] == cell[("oracle", 0.96, rule)]
    assert res["n_records"] == 9 and res["n_unparsed"] == 1
    assert res["n_keys_three_or_more"] == 1


def test_only_calibration_stores_are_accepted(tmp_path):
    for bad in ("sh_64k", "sh_262k", "mh_6k", ""):
        with pytest.raises(SystemExit):
            R.require_calibration(bad)
        with pytest.raises(SystemExit):
            R.load_store(bad)
        with pytest.raises(SystemExit):
            R.load_pairs(bad, _store())
        with pytest.raises(SystemExit):
            R.main(["--subsets", bad, "--out-dir", str(tmp_path)])
    assert not list(tmp_path.iterdir())
    assert R.CALIBRATION == ("sh_6k", "sh_32k")
    assert R.THRESHOLDS == (0.80, 0.82, 0.84, 0.86, 0.88, 0.90, 0.92, 0.94, 0.96)


def test_lines_of_other_subsets_are_skipped_without_being_parsed(tmp_path):
    p = tmp_path / "pairs.jsonl.gz"
    good = {"pair_id": "sh_6k:0-2", "subset": "sh_6k", "fact_a_id": "fact:0",
            "fact_b_id": "fact:2", "cosine_similarity": 0.97}
    with gzip.open(p, "wt", encoding="utf-8") as fh:
        fh.write('{"pair_id": "sh_64k:0-1", THIS IS NOT JSON\n')
        fh.write(json.dumps(good) + "\n")
        fh.write('{"pair_id": "sh_32k:0-1", NEITHER IS THIS\n')
    assert R.load_pairs("sh_6k", _store(), p) == [(0, 2, 0.97)]


def test_person_valued_relations_are_real_templates():
    templates = {"|" + m for m in SUFFIX_RELS} | {a + "|" + b for a, b in PREFIX_RELS}
    assert R.PERSON_VALUED <= templates
    assert len(R.PERSON_VALUED) == 13
    assert "| was born in the city of " not in R.PERSON_VALUED


# ── the real calibration stores ──────────────────────────────────────────────
@pytest.fixture(scope="module")
def real():
    out = {}
    for subset in R.CALIBRATION:
        st = R.load_store(subset)
        out[subset] = (st, R.load_pairs(subset, st))
    return out


@pytest.fixture(scope="module")
def tagged():
    """The parser-tagged conflict pairs, from their own committed export."""
    blob = json.loads((R.REPO / "stage0_results/conflict_pairs/"
                       "conflict_pairs.json").read_text(encoding="utf-8"))
    return {s: blob["subsets"][s] for s in R.CALIBRATION}


def test_store_counts_match_the_committed_pair_export(real, tagged):
    for subset in R.CALIBRATION:
        st, pairs = real[subset]
        t = tagged[subset]
        assert len(st["serials"]) == t["n_facts"]
        assert sum(k is None for k in st["keys"]) == t["n_unparsed"]
        # no key of these stores has three records, so superseded records and
        # tagged pairs are in one-to-one correspondence
        assert {st["serials"][i] for i in st["superseded"]} \
            == {p["serial_earlier"] for p in t["pairs"]}
    assert len(real["sh_6k"][1]) == 882 and len(real["sh_32k"][1]) == 16918


def test_stand_ins_agree_with_the_parser_fields_of_the_pair_file(real):
    st, _ = real["sh_6k"]
    n = n_rel = n_orc = 0
    with gzip.open(R.PAIRS, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith('{"pair_id": "sh_6k:'):
                continue
            d = json.loads(line)
            meta = d["parser_metadata"]
            i = st["index"][int(d["fact_a_id"].split(":")[1])]
            j = st["index"][int(d["fact_b_id"].split(":")[1])]
            rel = bool(meta["both_parse"] and meta["same_relation"]
                       and d["fact_a"] != d["fact_b"])
            orc = bool(meta["both_parse"] and meta["same_key"]
                       and not meta["same_object"])
            assert R.passes(st, i, j, "same_relation") == rel
            assert R.passes(st, i, j, "oracle") == orc
            assert orc == d["parser_tagged_conflict"]
            n, n_rel, n_orc = n + 1, n_rel + rel, n_orc + orc
    assert n == 882 and n_orc == 160 and n_rel > n_orc


def test_oracle_cells_have_no_harm_and_match_an_independent_count(real, tagged):
    for subset in R.CALIBRATION:
        st, pairs = real[subset]
        cos = {(st["serials"][i], st["serials"][j]): c for i, j, c in pairs}
        res = R.replay_store(st, pairs, stand_ins=("oracle",))
        for c in res["cells"]:
            t = c["total"]
            want = sum(cos.get((p["serial_earlier"], p["serial_later"]), 0.0)
                       >= c["threshold"] for p in tagged[subset]["pairs"])
            assert t["harmful"] == 0 and t["same_value"] == 0
            assert t["superseded_deleted"] == want == c["n_edges"], \
                (subset, c["threshold"], c["rule"])
            assert c["n_edges_cross_key"] == 0


def test_committed_replay_reproduces_and_respects_the_subset_guarantee():
    committed = json.loads((R.OUT_DIR / "rule_replay.json").read_text(encoding="utf-8"))
    fresh = json.loads(json.dumps(R.run(), sort_keys=True))
    assert fresh == committed
    assert (R.OUT_DIR / "REPLAY_TABLES.md").read_text(encoding="utf-8") \
        == R.format_summary(committed) + "\n"
    assert set(committed["stores"]) == {"sh_6k", "sh_32k"}
    for res in committed["stores"].values():
        by = {(c["stand_in"], c["threshold"], c["rule"]): c for c in res["cells"]}
        assert len(by) == 2 * 9 * len(R.RULES)
        for (si, thr, rule), c in by.items():
            base = by[(si, thr, "component")]
            assert c["total"]["n_deleted"] <= base["total"]["n_deleted"]
            assert c["n_edges"] == base["n_edges"]
            t = c["total"]
            assert t["n_deleted"] == (t["superseded_deleted"] + t["harmful"]
                                      + t["same_value"])
            for part in ("by_value_type", "by_relation"):
                for f in ("n_deleted", "superseded_deleted", "harmful",
                          "same_value", "n_superseded_in_store"):
                    assert sum(b[f] for b in c[part].values()) == t[f]

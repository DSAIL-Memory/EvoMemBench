"""Combined replay (similarity x deletion rule x guard): hand store, agreement
with the two committed replays it imports, selection against a brute-force
reading of the rule, and the committed output."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from hnav.core import pair_isolation as iso
from hnav.core.supersession import RULES, plan_deletions
from hnav.labeling.conflict_analysis import parse
from hnav.stage1 import dev_combined_replay as C
from hnav.stage1 import dev_rule_replay as R
from hnav.stage1 import dev_scaling_analysis as S

CTX = """Here is a list of facts:
0. Ada Quill was born in the city of London.
1. Ben Rook was born in the city of London.
2. Ada Quill was born in the city of Leeds.
3. Cy Vane was born in the city of London.
4. Dee Moss was born in the city of Paris.
5. Ada Quill is married to Eve Hart.
"""
#   0 - 2  the version pair (Ada, born in)          0.95
#   0 - 1  look-alike, same value                   0.90
#   1 - 3  look-alike, same value, both single      0.93
#   1 - 4  look-alike, other value                  0.82
#   0 - 5  same subject, other relation: a witness  0.81
PAIRS = [(0, 2, 0.95), (0, 1, 0.90), (1, 3, 0.93), (1, 4, 0.82), (0, 5, 0.81)]


def _hand():
    return C.assemble(R.build_store(CTX, parse), list(PAIRS))


# ── the hand store ───────────────────────────────────────────────────────────
def test_assemble_scores_and_stand_ins_by_hand():
    d = _hand()
    assert d["n"] == 6 and d["store"]["superseded"] == {0}
    assert d["passes"]["same_relation"].tolist() == [True, True, True, True, False]
    assert d["passes"]["oracle"].tolist() == [True, False, False, False, False]
    assert d["scores"]["raw_cosine"].tolist() == [p[2] for p in PAIRS]
    # CSLS of the version pair by hand, k = 5, floor 0.80: record 0 knows
    # 0.95, 0.90, 0.81 and two missing neighbours at the floor; record 2 knows 0.95
    r0 = (0.95 + 0.90 + 0.81 + 0.80 + 0.80) / 5
    r2 = (0.95 + 4 * 0.80) / 5
    assert d["scores"]["csls"][0] == pytest.approx(2 * 0.95 - r0 - r2)
    # the context table holds EVERY pair, verified or not
    assert d["context"][0] == {2: 0.95, 1: 0.90, 5: 0.81}


def test_edges_carry_the_score_of_the_similarity_and_respect_the_stand_in():
    d = _hand()
    assert C.edges_at(d, "raw_cosine", 0.90, "same_relation") == [
        (0, 2, 0.95), (0, 1, 0.90), (1, 3, 0.93)]
    assert C.edges_at(d, "raw_cosine", 0.80, "oracle") == [(0, 2, 0.95)]
    e = C.edges_at(d, "csls", -9.0, "same_relation")
    assert [x[:2] for x in e] == [(0, 2), (0, 1), (1, 3), (1, 4)]
    assert e[0][2] == pytest.approx(float(d["scores"]["csls"][0]))


def test_hand_store_component_erases_and_per_record_rule_leaves_the_single_key():
    d = _hand()
    edges = C.edges_at(d, "raw_cosine", 0.90, "same_relation")
    comp = C.score_cell(d["store"], plan_deletions(d["store"]["serials"], edges, "component"))
    # one component {0, 1, 2, 3}, latest is 3: records 0, 1, 2 go. Ada's key
    # (0, 2) is erased: 2 harmful deletions; Ben's only record: 1 more
    assert comp["total"]["n_deleted"] == 3 and comp["total"]["harmful"] == 3
    assert comp["total"]["superseded_deleted"] == 0
    assert comp["single_record_keys"] == {"n_in_store": 4, "n_deleted": 1, "harmful": 1}
    assert comp["total"]["harmful_multi_record_key"] == 2
    near = C.score_cell(d["store"],
                        plan_deletions(d["store"]["serials"], edges, "nearest_partner"))
    # 0's nearest is its own newer version (deleted, correctly); 1's nearest
    # is the later look-alike 3: the residual this module is about
    assert near["total"]["superseded_deleted"] == 1 and near["total"]["harmful"] == 1
    assert near["total"]["harmful_single_record_key"] == 1
    assert near["total"]["harmful_multi_record_key"] == 0
    assert "by_relation" in near
    assert "by_relation" not in C.score_cell(d["store"], set(), detail=False)


def test_guards_on_the_hand_store():
    d = _hand()
    edges = C.edges_at(d, "raw_cosine", 0.90, "same_relation")
    base = C.guarded_plan(d, edges, "nearest_partner")
    assert base == {0, 1}
    # gap of (0, 2): record 0's best third record is 1 at 0.90 -> 0.05;
    # gap of (1, 3): record 1's best third record is 0 at 0.90 -> 0.03
    assert C.pair_features(d, 0, 2)["gap1"] == pytest.approx(0.05)
    assert C.pair_features(d, 1, 3)["gap1"] == pytest.approx(0.03)
    assert C.guarded_plan(d, edges, "nearest_partner", "gap1", 0.04) == {0}
    assert C.guarded_plan(d, edges, "nearest_partner", "gap1", 0.06) == set()
    assert C.guarded_plan(d, edges, "nearest_partner", "crowd", 0.04) == {0}
    # 3 has no earlier partner but 1; 2 has none but 0
    assert C.guarded_plan(d, edges, "nearest_partner", "no_closer_earlier", 0.0) == base
    with pytest.raises(ValueError):
        C.guarded_plan(d, edges, "nearest_partner", "no_such_guard", 0.0)
    for g, (_, params) in C.GUARDS.items():
        for p in params:
            assert C.guarded_plan(d, edges, "nearest_partner", g, p) <= base


def test_pooled_and_frontier_by_hand():
    def cell(store, sup, harm, n_sup):
        return {"store": store, "threshold": 0.9, "point": "0.90", "total": {
            "n_superseded_in_store": n_sup, "superseded_deleted": sup, "harmful": harm,
            "same_value": 0, "n_deleted": sup + harm, "harmful_single_record_key": harm,
            "recall": sup / n_sup}}
    p = C.pooled([cell("a", 8, 1, 10), cell("b", 20, 3, 30)], ("a", "b"))
    assert p["n_harmful"] == 4 and p["recall"] == pytest.approx(28 / 40)
    assert p["by_store"]["b"] == {"superseded_deleted": 20, "harmful": 3,
                                  "recall": pytest.approx(2 / 3)}
    assert C.pooled([cell("a", 8, 1, 10)], ("a", "b")) is None
    rows = [{"recall": 0.97, "n_harmful": 9, "point": "0.88"},
            {"recall": 0.91, "n_harmful": 4, "point": "0.90"},
            {"recall": 0.60, "n_harmful": 0, "point": "0.96"}]
    f = C.frontier({"raw_cosine|component": {"cells": rows},
                    "raw_cosine|one_to_one": {"cells": rows}}, {})
    assert [e["config"] for e in f] == ["raw_cosine / component"]
    t = f[0]["targets"]
    assert t["0.95"]["harmful"] == 9 and t["0.9"]["harmful"] == 4
    assert t["0.8"]["harmful"] == 4 and t["0.75"]["point"] == "0.90"


def test_only_calibration_stores():
    assert C.SUBSETS == ("sh_6k", "sh_32k")
    for bad in ("sh_64k", "sh_262k"):
        with pytest.raises(SystemExit):
            C.load(bad)


def test_declared_similarities_and_guards():
    assert C.SIMILARITIES == ("raw_cosine", "csls", "local_margin")
    assert set(C.SIMILARITIES) <= set(S.SCORES)
    assert set(C.GUARD_BASE_RULES) <= set(RULES)
    assert all(len(p) >= 1 for _, p in C.GUARDS.values())


# ── the real stores ──────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def data():
    return {s: C.load(s) for s in C.SUBSETS}


@pytest.fixture(scope="module")
def points(data):
    return C.grids(data)


@pytest.fixture(scope="module")
def res():
    return C.compute()


def test_one_number_of_each_earlier_summary_is_reproduced(data, points):
    chk = C.reproduce_checks(data, points)
    assert chk["ok"]
    assert chk["rule_replay"]["got"]["component"] == [695, 272]
    assert chk["scaling"]["got"] == {"raw_cosine": 390, "csls": 906}


def test_raw_cosine_cells_equal_the_committed_rule_replay(res):
    # a different committed file, written by a different entry point
    committed = json.loads((R.OUT_DIR / "rule_replay.json").read_text(encoding="utf-8"))
    n = 0
    for s in C.SUBSETS:
        for c in committed["stores"][s]["cells"]:
            if c["stand_in"] != "same_relation":
                continue
            mine = C._find(res["cells"], store=s, similarity="raw_cosine",
                           point=f"{c['threshold']:.2f}", rule=c["rule"])
            for f in ("superseded_deleted", "harmful", "same_value", "n_deleted",
                      "harmful_single_record_key", "keys_erased"):
                assert mine["total"][f] == c["total"][f], (s, c["threshold"], c["rule"], f)
            assert mine["n_edges_cross_key"] == c["n_edges_cross_key"]
            assert mine["by_value_type"] == c["by_value_type"]
            n += 1
    assert n == 2 * 9 * len(RULES)


def test_scores_are_the_scaling_analysis_scores(data):
    # the scaling analysis loads the same file through its own loader
    for s in C.SUBSETS:
        own = S.load_pairs(s)
        sc = S.score_pairs(own, data[s]["n"], C.K)
        for name in C.SIMILARITIES:
            assert np.array_equal(np.sort(sc[name]), np.sort(data[s]["scores"][name]))
        assert len(own) == len(data[s]["pairs"])


def test_grid_points_admit_the_same_number_of_pairs_and_budgets_their_budget(data, points):
    for t in C.RAW_GRID:
        lab = f"{t:.2f}"
        n_raw = sum(int((d["scores"]["raw_cosine"] >= t).sum()) for d in data.values())
        for name in ("csls", "local_margin"):
            thr = points[name][lab]
            assert len(set(thr.values())) == 1                 # one pooled threshold
            n = sum(int((d["scores"][name] >= thr[s]).sum()) for s, d in data.items())
            assert n >= n_raw and n - n_raw <= 3               # more only on ties
    for m in C.BUDGETS:
        for s, d in data.items():
            thr = points["raw_cosine"][f"budget_{m}"][s]
            assert int((d["scores"]["raw_cosine"] >= thr).sum()) == math.ceil(m * d["n"])


def test_the_loosest_point_gives_one_component_plan_for_every_similarity(res):
    # at 0.80 every committed pair is an edge and `component` ignores scores
    for s in C.SUBSETS:
        got = {json.dumps(C._find(res["cells"], store=s, similarity=name,
                                  point="0.80", rule="component")["total"], sort_keys=True)
               for name in C.SIMILARITIES}
        assert len(got) == 1


def test_every_rule_deletes_a_subset_and_guards_never_add(res, data, points):
    for c in res["cells"]:
        comp = C._find(res["cells"], store=c["store"], similarity=c["similarity"],
                       point=c["point"], rule="component")
        assert c["total"]["n_deleted"] <= comp["total"]["n_deleted"]
    f = res["guard_cells"]["fields"]
    i_del, i_sup = f.index("n_deleted"), f.index("superseded_deleted")
    for row in res["guard_cells"]["rows"]:
        g = dict(zip(f, row))
        base = C._find(res["cells"], store=g["store"], similarity=g["similarity"],
                       point=g["point"], rule=g["rule"])["total"]
        assert row[i_del] <= base["n_deleted"]
        assert row[i_sup] <= base["superseded_deleted"]
    # and as sets, on one setting
    d = data["sh_6k"]
    edges = C.edges_at(d, "csls", points["csls"]["0.90"]["sh_6k"], "same_relation")
    base = C.guarded_plan(d, edges, "mutual_nearest")
    for g, (_, params) in C.GUARDS.items():
        assert C.guarded_plan(d, edges, "mutual_nearest", g, params[-1]) <= base


def test_oracle_edges_never_harm(data, points):
    for s, d in data.items():
        for name in C.SIMILARITIES:
            edges = C.edges_at(d, name, points[name]["0.88"][s], "oracle")
            for rule in ("component", "nearest_partner", "mutual_nearest"):
                t = C.score_cell(d["store"], plan_deletions(
                    d["store"]["serials"], edges, rule), detail=False)["total"]
                assert t["harmful"] == 0 and t["same_value"] == 0


def test_facts_the_summary_states(res):
    per_record = ("nearest_partner", "nearest_margin", "mutual_nearest")
    for c in res["cells"]:
        assert c["total"]["same_value"] == 0
        if c["rule"] in per_record:
            # the residual: every harmful deletion is the only record of its key
            assert c["total"]["harmful_multi_record_key"] == 0
            assert c["single_record_keys"]["harmful"] == c["total"]["harmful"]
    # no (similarity, rule) has a harmless grid point: the fallback fires everywhere
    assert {v["status"] for v in res["selection"].values()} == {"no_zero_harm_point"}
    assert all(v["fallback"] for v in res["selection"].values())

    def cell(s, name, point, rule):
        t = C._find(res["cells"], store=s, similarity=name, point=point, rule=rule)["total"]
        return t["superseded_deleted"], t["harmful"]
    # numbers quoted in COMBINED_SUMMARY.md
    assert cell("sh_32k", "raw_cosine", "0.90", "component") == (695, 272)
    assert cell("sh_32k", "csls", "0.90", "component") == (736, 343)
    assert cell("sh_32k", "csls", "0.90", "mutual_nearest") == (826, 59)
    assert cell("sh_32k", "raw_cosine", "0.90", "mutual_nearest") == (785, 14)
    assert cell("sh_32k", "csls", "0.92", "mutual_nearest") == (804, 25)
    assert cell("sh_32k", "raw_cosine", "0.88", "mutual_nearest") == (806, 27)
    assert cell("sh_32k", "csls", "0.94", "mutual_nearest") == (661, 4)
    assert cell("sh_32k", "raw_cosine", "0.94", "mutual_nearest") == (637, 6)
    assert cell("sh_6k", "csls", "0.94", "mutual_nearest") == (142, 5)
    assert cell("sh_6k", "raw_cosine", "0.94", "mutual_nearest") == (117, 3)
    def pool(name, point, rule, typ=None):
        cs = [c for c in res["cells"] if (c["similarity"], c["point"], c["rule"])
              == (name, point, rule)]
        part = [c["by_value_type"][typ] if typ else c["total"] for c in cs]
        return (sum(b["superseded_deleted"] for b in part),
                sum(b["harmful"] for b in part))
    assert pool("raw_cosine", "0.90", "component") == (844, 292)
    assert pool("csls", "0.92", "mutual_nearest") == (962, 34)
    assert pool("csls", "0.92", "component") == (950, 81)
    assert pool("raw_cosine", "0.88", "mutual_nearest") == (962, 35)
    assert pool("csls", "0.88", "component") == (694, 939)
    assert pool("csls", "budget_0.5", "mutual_nearest") == (984, 59)
    assert pool("raw_cosine", "0.94", "mutual_nearest", "person_valued") == (95, 1)
    assert pool("csls", "0.94", "mutual_nearest", "person_valued") == (145, 0)
    # mutual_nearest never harms more than component; it trails by one
    # superseded record in exactly two cells
    idx = {(c["store"], c["similarity"], c["point"], c["rule"]): c["total"]
           for c in res["cells"]}
    behind = []
    for (s, name, point, rule), t in idx.items():
        if rule == "mutual_nearest":
            comp = idx[(s, name, point, "component")]
            assert t["harmful"] <= comp["harmful"]
            if t["superseded_deleted"] < comp["superseded_deleted"]:
                behind.append(comp["superseded_deleted"] - t["superseded_deleted"])
    assert behind == [1, 1]
    # the guard rows quoted: k = 5 gap >= 0.05 and the harmless point
    f = res["guard_cells"]["fields"]

    def guard(name, point, rule, g, p):
        rows = [dict(zip(f, r)) for r in res["guard_cells"]["rows"]]
        hit = [r for r in rows if (r["similarity"], r["point"], r["rule"], r["guard"],
                                   r["param"]) == (name, point, rule, g, p)]
        return (sum(r["superseded_deleted"] for r in hit), sum(r["harmful"] for r in hit))
    assert guard("raw_cosine", "0.90", "mutual_nearest", "gap5", 0.05) == (900, 13)
    assert guard("raw_cosine", "0.96", "mutual_nearest", "gap1", 0.05) == (498, 0)
    assert guard("raw_cosine", "0.96", "mutual_nearest", "gap1", 0.04) == (509, 1)
    assert guard("raw_cosine", "0.90", "mutual_nearest", "jaccard_max", 0.9) == (783, 12)
    assert guard("raw_cosine", "0.90", "nearest_partner", "no_closer_earlier", 0.0) == (937, 34)
    assert guard("raw_cosine", "0.90", "mutual_nearest", "no_closer_earlier", 0.0) == (937, 21)
    w = res["witness_test"]["stores"]
    assert sum(w[s]["superseded"]["share_one"] for s in w) == 286
    assert sum(w[s]["harmful"]["share_one"] for s in w) == 7
    rc = res["residual_cases"]["raw_cosine|0.90|mutual_nearest"]
    assert len(rc) == 21 and sum(r["same_value"] for r in rc) == 20
    assert all(r["records_of_key"] == 1 for r in rc)


def test_selection_against_a_brute_force_reading_of_the_rule(res):
    for key, v in res["selection"].items():
        rows = v["cells"]
        assert len(rows) == len(C.RAW_GRID)
        harmless = [r for r in rows if r["n_harmful"] == 0 and r["recall"] > 0]
        if harmless:
            best = max(harmless, key=lambda r: (r["recall"], r["threshold"]))
            assert v["status"] == "zero_harm" and not v["fallback"]
        else:
            best = min(rows, key=lambda r: (r["n_harmful"], -r["threshold"]))
            assert v["fallback"]
        assert v["chosen"]["point"] == best["point"], key


def test_guard_selection_is_consistent_with_its_sweeps(res):
    for key, v in res["guard_selection"].items():
        zero = [x for x in v["per_param"]
                if any(c["n_harmful"] == 0 and c["recall"] > 0 for c in x["cells"])]
        assert v["reaches_zero_harm"] == bool(zero), key
        for x in zero:
            assert x["status"] == "zero_harm"
            assert x["chosen"]["recall"] == max(
                c["recall"] for c in x["cells"] if c["n_harmful"] == 0)
    # the finding: wherever a guard reaches zero harm, recall is far below the
    # unguarded rule's at the 0.90 point (94 %)
    best = max(next(x for x in v["per_param"] if x["param"] == v["best_param"])
               ["chosen"]["recall"]
               for v in res["guard_selection"].values() if v["reaches_zero_harm"])
    assert best < 0.51


def test_frontier_is_monotone_in_the_recall_target(res):
    for e in res["frontier"]:
        harms = [e["targets"][str(t)]["harmful"] if e["targets"][str(t)] else math.inf
                 for t in C.RECALL_TARGETS]                 # targets descend
        assert harms == sorted(harms, reverse=True), e["config"]
        for t in C.RECALL_TARGETS:
            b = e["targets"][str(t)]
            assert b is None or b["recall"] >= t


def test_feature_separation_counts_match_the_cells(res):
    fs = res["feature_separation"][0]
    for s, v in fs["stores"].items():
        t = C._find(res["cells"], store=s, similarity=fs["similarity"],
                    point=fs["point"], rule=fs["rule"])["total"]
        assert (v["n_superseded"], v["n_harmful"]) == (t["superseded_deleted"], t["harmful"])
        for f in C.FEATURES:
            a = v["features"][f]["auroc"]
            assert a is None or 0.0 <= a <= 1.0


def test_committed_output_matches_a_recomputation(res):
    committed = json.loads((C.OUT_DIR / "combined_replay.json").read_text(encoding="utf-8"))
    assert committed == json.loads(json.dumps(res))
    md = (C.OUT_DIR / "COMBINED_TABLES.md").read_text(encoding="utf-8")
    assert md == C.render_tables(res)

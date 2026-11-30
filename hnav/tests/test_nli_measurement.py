"""NLI measurement: selection, label attachment, scoring path and tabulation.

Every count is checked against a recount written here from the raw committed
files, every rate and interval against a value computed by hand or by a
formula restated here, and the tabulation is run on an informative and on a
null synthetic regime. No model is loaded: the scorer is a fake client or the
stub.
"""
from __future__ import annotations

import collections
import csv
import gzip
import json
import math
import pathlib
import random
import shutil
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from hnav.core.read_gate import NLIScores  # noqa: E402
from hnav.labeling import nli_measurement as nm  # noqa: E402

CP = REPO / "stage0_results" / "conflict_pairs"
PRELIM = CP / "nli_preliminary" / "nli_select_pairs.py"


# ── raw inputs, read without the module under test ───────────────────────────

@pytest.fixture(scope="module")
def rows():
    return nm.select()


@pytest.fixture(scope="module")
def gold():
    out = {}
    with gzip.open(CP / "gold_conflict_dataset.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            out[g["pair_id"]] = g
    return out


def _csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _tk(g):
    return frozenset((g["fact_a"], g["fact_b"]))


# ── selection ────────────────────────────────────────────────────────────────

def test_selection_counts(rows):
    assert len(rows) == 2135
    assert len({r["id"] for r in rows}) == 2135
    assert len({frozenset((r["a"], r["b"])) for r in rows}) == 2135       # distinct sentence pairs
    groups = collections.Counter(x for r in rows for x in r["preliminary_groups"])
    assert groups == {"update_yes": 1692, "compatible_values": 26, "human": 89,
                      "neg_diff_subject_same_relation": 150,
                      "neg_same_subject_diff_relation": 120, "neg_both_differ": 123}
    kinds = collections.Counter(r["kind"] for r in rows)
    assert kinds == {"update_conflict": 1692, "compatible_values": 26, "human_only": 24,
                     "neg_diff_subject_same_relation": 150,
                     "neg_same_subject_diff_relation": 120, "neg_both_differ": 123}
    assert sum(kinds.values()) == 2135


def test_selection_is_the_preliminary_script_s_selection(rows, tmp_path):
    """The dated script, run as it was run, yields the same ids and texts in the same order."""
    proc = subprocess.run([sys.executable, "-I", str(PRELIM), str(REPO), str(tmp_path)],
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    theirs = json.loads((tmp_path / "pairs.json").read_text(encoding="utf-8"))
    assert [(r["id"], r["a"], r["b"]) for r in rows] == [(p["id"], p["a"], p["b"]) for p in theirs]
    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    assert [r["preliminary_groups"] for r in rows] == [m["groups"] for m in meta]
    assert [r["pair_id"] for r in rows] == [m["pair_id"] for m in meta]


def test_committed_selection_summary_is_current(rows):
    s = json.loads((nm.OUT / nm.SELECTION_JSON).read_text(encoding="utf-8"))
    assert s["selection_sha256"] == nm.selection_sha256(rows)
    assert s["n_pairs"] == 2135 and s["n_forward_passes"] == 4270
    assert json.loads(json.dumps(nm.selection_summary(rows))) == s
    assert nm.main(["select", "--check"]) == 0


def test_no_score_in_selection_outputs(rows):
    text = (nm.OUT / nm.SELECTION_JSON).read_text() + (nm.OUT / nm.SELECTION_MD).read_text()
    for word in ("contradiction", "entailment", "neutral"):
        assert word not in text
    assert all(set(r) & {"ab", "ba"} == set() for r in rows)


# ── group, strict and valuedness, recounted from the raw files ───────────────

def test_strict_and_group_attachment_against_a_recount(rows, gold):
    labels = _csv(CP / "strict_review" / "strict_by_rule_labels.csv")
    by_text, n_ids = {}, collections.Counter()
    for r in labels:
        t = _tk(gold[r["pair_id"]])
        assert by_text.setdefault(t, (r["group"], r["strict_conflict"])) == (r["group"], r["strict_conflict"])
        n_ids[t] += 1
    upd = [r for r in rows if r["kind"] == "update_conflict"]
    assert len(by_text) == len(upd) == 1692
    for r in upd:
        t = frozenset((r["a"], r["b"]))
        assert (r["relation_group"], r["strict_conflict"]) == by_text[t]
        assert r["n_update_pair_ids"] == n_ids[t]
    assert all(r["strict_conflict"] is None and r["n_update_pair_ids"] == 0
               for r in rows if r["kind"] != "update_conflict")

    cells = collections.Counter((r["relation_group"], r["strict_conflict"]) for r in upd)
    assert cells == {("A", "yes"): 145, ("A", "no"): 29, ("B", "yes"): 293, ("C", "no"): 1218,
                     ("P", "yes"): 3, ("P", "no"): 4}
    # pair ids: the 746 of 2,637 the paper states
    assert sum(r["n_update_pair_ids"] for r in upd) == len(labels) == 2637
    assert sum(r["n_update_pair_ids"] for r in upd if r["strict_conflict"] == "yes") == 746
    # and the committed summary of the rule, which this module did not write
    s = json.loads((CP / "strict_review" / "STRICT_BY_RULE_SUMMARY.json").read_text(encoding="utf-8"))
    assert s["overall"]["sentence_pairs"]["yes"] == 441 == sum(r["strict_conflict"] == "yes" for r in upd)
    assert s["overall"]["pair_ids"]["yes"] == 746


def test_relation_valuedness_against_the_raw_decision_table(rows):
    """single/multi restated from decision_table.csv: A and B are yes, C is no, a filled row wins."""
    table = [r for r in _csv(CP / "strict_review" / "decision_table.csv") if r["group"] != "D"]
    base = {"A": "yes", "B": "yes", "C": "no"}        # D1 = yes, D2 = yes, D3+D4 = no
    want = {}
    for r in table:
        ans = (r["decision"] or "").strip().lower() or base.get(r["group"])
        assert ans in ("yes", "no"), r
        want[r["relation"]] = (r["group"], {"yes": "single", "no": "multi"}[ans])
    assert len(want) == 40
    seen = collections.Counter()
    for r in rows:
        if r["relation"] in want:
            assert (r["relation_group"], r["relation_valued"]) == want[r["relation"]], r["id"]
            seen["in_table"] += 1
        else:
            assert " / " in r["relation"]                    # two different relations, no row
            assert r["relation_group"] is None and r["relation_valued"] is None
            seen["no_row"] += 1
        if r["kind"] == "update_conflict":
            assert r["relation_valued"] == {"yes": "single", "no": "multi"}[r["strict_conflict"]]
    assert seen["in_table"] + seen["no_row"] == 2135 and seen["no_row"] > 200
    same_rel = [r for r in rows if r["kind"] == "neg_diff_subject_same_relation"]
    assert all(r["relation_valued"] in ("single", "multi") for r in same_rel)


def test_human_labels_against_a_recount(rows, gold):
    yes = lambda v: v.strip().lower() == "yes"                                   # noqa: E731
    want = {}
    for key, sheet, field in (("human_pilot/pilot_key.json", "human_pilot/pilot_sheet.filled.csv", "pair_id"),
                              ("disagreement_review/disagreement_key.json",
                               "disagreement_review/disagreement_sheet.filled.csv", "shown_pair_id")):
        k = json.loads((CP / key).read_text(encoding="utf-8"))["rows"]
        s = {r["review_id"]: r for r in _csv(CP / sheet)}
        for rid in sorted(k):                                 # the later sheet overwrites
            want[_tk(gold[k[rid][field]])] = (yes(s[rid]["update_conflict"]), yes(s[rid]["strict_conflict"]),
                                              yes(s[rid]["same_referent"]))
    hum = [r for r in rows if r["human"]]
    assert len(hum) == len(want) == 89
    for r in hum:
        h = r["human"]
        assert (h["update_conflict"], h["strict_conflict"], h["same_referent"]) == want[frozenset((r["a"], r["b"]))]
    assert all(("human" in r["preliminary_groups"]) == bool(r["human"]) for r in rows)
    strata = collections.Counter(next(name for name, pred in nm.HUMAN_STRATA if pred(r["human"])) for r in hum)
    assert sorted(strata.values()) == [12, 17, 24, 36]
    assert [r["human"]["review_ids"] for r in hum if r["human"]["answers_differ"]] == [["P059", "D002"]]


# ── tabulation on synthetic records ──────────────────────────────────────────

def _rec(i, kind="update_conflict", group="A", strict="yes", ab=0.0, ba=0.0, valued=None, human=None,
         n_ids=1, relation="r"):
    def tri(c):
        return {"entailment": (1 - c) / 2, "neutral": (1 - c) / 2, "contradiction": c}
    upd = kind == "update_conflict"
    return {"id": f"s{i:05d}", "pair_id": f"x:{i}", "a": f"a{i}", "b": f"b{i}", "kind": kind,
            "relation": relation, "relation_group": group if upd else None,
            "relation_valued": valued, "strict_conflict": strict if upd else None,
            "n_update_pair_ids": n_ids if upd else 0, "human": human, "ab": tri(ab), "ba": tri(ba)}


def _wilson(k, n, z=1.959963984540054):
    """Restated from the textbook form, not imported."""
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def _row(table, key):
    return next(r for r in table["rows"] if r["key"] == key)


def test_wilson_restatement_matches_known_values():
    lo, hi = _wilson(8, 10)
    assert (round(lo, 4), round(hi, 4)) == (0.4902, 0.9433)
    lo, hi = _wilson(0, 10)
    assert abs(lo) < 1e-12 and round(hi, 4) == 0.2775


def test_tabulation_hand_computed():
    #              ab    ba     both@.9 either@.9 both@.5 either@.5
    scores = [(0.95, 0.99),   # 1       1         1       1
              (0.95, 0.60),   # 0       1         1       1
              (0.60, 0.95),   # 0       1         1       1
              (0.55, 0.55),   # 0       0         1       1
              (0.55, 0.10),   # 0       0         0       1
              (0.10, 0.10),   # 0       0         0       0
              (0.90, 0.90),   # 1       1         1       1   (>= is inclusive)
              (0.92, 0.91),   # 1       1         1       1
              (0.91, 0.20),   # 0       1         0       1
              (0.05, 0.50)]   # 0       0         0       1   (0.5 inclusive)
    recs = [_rec(i, group="A" if i < 4 else "C", strict="yes" if i < 4 else "no", ab=a, ba=b,
                 n_ids=2 if i == 0 else 1) for i, (a, b) in enumerate(scores)]
    recs += [_rec(20, kind="compatible_values", ab=0.99, ba=0.2),
             _rec(21, kind="neg_diff_subject_same_relation", valued="single", ab=0.99, ba=0.99),
             _rec(22, kind="neg_diff_subject_same_relation", valued="multi", ab=0.99, ba=0.99),
             _rec(23, kind="neg_diff_subject_same_relation", valued="multi", ab=0.1, ba=0.99)]
    t = nm.tabulate(recs, 0.90)
    assert [r["key"] for r in t["rules"]] == ["both_at_0.9", "either_at_0.9", "both_at_0.5", "either_at_0.5"]
    assert t["method_rule"] == "both_at_0.9"

    u = _row(t, "update_conflict")
    assert u["n"] == 10
    assert u["k"] == {"both_at_0.9": 3, "either_at_0.9": 6, "both_at_0.5": 6, "either_at_0.5": 9}
    assert u["rate"]["both_at_0.9"] == 0.3
    for key, k in u["k"].items():
        assert u["wilson95"][key] == pytest.approx(_wilson(k, 10), abs=1e-12)
    assert [round(x, 4) for x in u["wilson95"]["both_at_0.9"]] == [0.1078, 0.6032]      # by hand, 3 of 10
    assert u["pair_ids"] == {"n": 11, "k": 4}                # record 0 counts twice

    a, c = _row(t, "update_conflict/group_A"), _row(t, "update_conflict/group_C")
    assert (a["n"], a["k"]["both_at_0.9"], a["k"]["either_at_0.9"]) == (4, 1, 3)
    assert (c["n"], c["k"]["both_at_0.9"], c["k"]["either_at_0.9"]) == (6, 2, 3)
    assert _row(t, "update_conflict/strict_yes")["k"] == a["k"]
    assert _row(t, "update_conflict/strict_no")["k"] == c["k"]
    assert _row(t, "compatible_values")["k"] == {"both_at_0.9": 0, "either_at_0.9": 1,
                                                 "both_at_0.5": 0, "either_at_0.5": 1}
    n = _row(t, "neg_diff_subject_same_relation")
    assert (n["n"], n["k"]["both_at_0.9"], n["k"]["either_at_0.9"]) == (3, 2, 3)
    assert _row(t, "neg_diff_subject_same_relation/relation_single")["k"]["both_at_0.9"] == 1
    assert _row(t, "neg_diff_subject_same_relation/relation_multi")["n"] == 2
    empty = _row(t, "neg_both_differ")
    assert empty["n"] == 0 and empty["rate"]["both_at_0.9"] is None and empty["wilson95"]["both_at_0.9"] is None

    # agreement with the rule-derived strict label, method's rule: verdict yes on records 0, 6, 7
    g = t["agreement_with_rule_strict"]["both_at_0.9"]
    assert (g["nli_yes_label_yes"], g["nli_yes_label_no"], g["nli_no_label_yes"], g["nli_no_label_no"]) == (1, 2, 3, 4)
    assert g["agreement"] == 0.5
    # kappa by hand: po = .5; p(nli yes) = .3, p(label yes) = .4; pe = .12 + .42 = .54
    assert g["cohen_kappa"] == pytest.approx((0.5 - 0.54) / (1 - 0.54), abs=1e-12)


def test_two_directional_rule_and_unrounded_threshold():
    one_way = _rec(0, ab=0.999, ba=0.5)
    assert nm.verdicts(one_way, 0.90) == {"both": False, "either": True}
    assert nm.verdicts(_rec(1, ab=0.5, ba=0.999), 0.90) == {"both": False, "either": True}
    assert nm.verdicts(_rec(2, ab=0.9, ba=0.9), 0.90) == {"both": True, "either": True}

    near = 0.89996
    assert round(near, 4) == 0.9                              # the preliminary run rounded to 4 places
    r = _rec(3, ab=near, ba=0.99)
    assert nm.verdicts(r, 0.90) == {"both": False, "either": True}
    t = nm.tabulate([r, _rec(4, ab=near, ba=near)], 0.90)
    u = _row(t, "update_conflict")
    assert u["k"]["both_at_0.9"] == 0 and u["k"]["either_at_0.9"] == 1 and u["k"]["both_at_0.5"] == 2


def _synthetic(n, score, seed=11):
    rng = random.Random(seed)
    recs = []
    for i in range(n):
        group = rng.choice("ABC")
        strict = "yes" if group == "B" or (group == "A" and rng.random() < 0.8) else "no"
        ab, ba = score(strict, rng)
        human = {"update_conflict": True, "strict_conflict": strict == "yes", "same_referent": True}
        recs.append(_rec(i, group=group, strict=strict, ab=ab, ba=ba, human=human if i % 10 == 0 else None))
    return recs


def test_informative_regime():
    """A scorer that says contradiction exactly on strict pairs separates every row cleanly."""
    recs = _synthetic(3000, lambda strict, rng: (0.99, 0.97) if strict == "yes" else (0.02, 0.01))
    t = nm.tabulate(recs, 0.90)
    assert _row(t, "update_conflict/strict_yes")["rate"]["both_at_0.9"] == 1.0
    assert _row(t, "update_conflict/strict_no")["rate"]["both_at_0.9"] == 0.0
    assert _row(t, "update_conflict/group_B")["rate"]["both_at_0.9"] == 1.0
    assert _row(t, "update_conflict/group_C")["rate"]["both_at_0.9"] == 0.0
    a = [r for r in recs if r["relation_group"] == "A"]
    share = sum(r["strict_conflict"] == "yes" for r in a) / len(a)
    assert 0.7 < share < 0.9
    assert _row(t, "update_conflict/group_A")["rate"]["both_at_0.9"] == pytest.approx(share)
    assert _row(t, "update_conflict/group_A/strict_no")["rate"]["both_at_0.9"] == 0.0
    for key in ("both_at_0.9", "either_at_0.9", "both_at_0.5", "either_at_0.5"):
        g = t["agreement_with_rule_strict"][key]
        assert g["agreement"] == 1.0 and g["cohen_kappa"] == pytest.approx(1.0)
        assert g["nli_yes_label_no"] == g["nli_no_label_yes"] == 0
    h = t["human_labelled"]
    assert h["n"] == 300
    assert h["agreement_with_strict_conflict"]["both_at_0.9"]["cohen_kappa"] == pytest.approx(1.0)
    # one rater constant (every human update_conflict is yes): po equals pe, so kappa is exactly 0
    assert h["agreement_with_update_conflict"]["both_at_0.9"]["cohen_kappa"] == 0.0
    lo_yes = _row(t, "update_conflict/strict_yes")["wilson95"]["both_at_0.9"][0]
    hi_no = _row(t, "update_conflict/strict_no")["wilson95"]["both_at_0.9"][1]
    assert lo_yes > 0.99 > 0.01 > hi_no


def test_null_regime():
    """Scores independent of every label: each row shows the same rate, and kappa is near zero."""
    recs = _synthetic(30000, lambda strict, rng: (rng.random(), rng.random()), seed=5)
    t = nm.tabulate(recs, 0.90)
    expect = {"both_at_0.9": 0.01, "either_at_0.9": 0.19, "both_at_0.5": 0.25, "either_at_0.5": 0.75}
    for key in ("update_conflict", "update_conflict/group_A", "update_conflict/group_B",
                "update_conflict/group_C", "update_conflict/strict_yes", "update_conflict/strict_no"):
        row = _row(t, key)
        assert row["n"] > 5000
        for rule, p in expect.items():
            sd = math.sqrt(p * (1 - p) / row["n"])
            assert abs(row["rate"][rule] - p) < 4.5 * sd, (key, rule, row["rate"][rule])
    for rule in expect:
        assert abs(t["agreement_with_rule_strict"][rule]["cohen_kappa"]) < 0.03
    y, n = _row(t, "update_conflict/strict_yes"), _row(t, "update_conflict/strict_no")
    for rule in expect:                                       # the two intervals overlap
        assert y["wilson95"][rule][0] < n["wilson95"][rule][1]
        assert n["wilson95"][rule][0] < y["wilson95"][rule][1]


# ── scoring path ─────────────────────────────────────────────────────────────

class _Recorder:
    """Fake NLI client: records what it is asked, answers from a table of contradiction scores."""

    def __init__(self, contra):
        self.contra, self.calls = contra, []

    def score_pairs(self, pairs):
        self.calls.append(list(pairs))
        return [NLIScores(entailment=0.0, neutral=1.0 - self.contra[(p, h)], contradiction=self.contra[(p, h)])
                for p, h in pairs]


def _mini_rows():
    return [{"id": "n00000", "pair_id": "x:1", "a": "A1", "b": "B1"},
            {"id": "n00001", "pair_id": "x:2", "a": "A2", "b": "B2"}]


def test_score_rows_direction_order_and_full_precision(tmp_path):
    contra = {("A1", "B1"): 0.89996, ("B1", "A1"): 0.123456789012345678,
              ("A2", "B2"): 0.9000000001, ("B2", "A2"): 1.0 / 3.0}
    client = _Recorder(contra)
    rows = _mini_rows()
    rec = nm.do_score(rows, client, stub=False, out=tmp_path, threshold=0.90,
                      settings={"model_name": nm.NLI_MODEL_DEFAULT, "dtype": "float32",
                                "batch": 16, "max_length": 512}, recheck=0)
    # one call, a→b then b→a per pair: the read gate's order
    assert client.calls == [[("A1", "B1"), ("B1", "A1"), ("A2", "B2"), ("B2", "A2")]]
    back = nm.read_scores(nm.paths(tmp_path, False)["pairs"])
    assert back[0]["ab"]["contradiction"] == 0.89996                    # not 0.9
    assert back[0]["ba"]["contradiction"] == contra[("B1", "A1")]       # bit for bit
    assert back[1]["ba"]["contradiction"] == 1.0 / 3.0
    assert all(s["scorer"] == "model" for s in back)
    assert not any(k in back[0] for k in ("a", "b", "kind", "strict_conflict", "human"))   # no text, no label
    assert rec["is_paper_verifier"] is True and rec["threshold"] == 0.90 and rec["stub"] is False
    assert rec["n_forward_passes"] == 4 and rec["selection_sha256"] == nm.selection_sha256(rows)
    joined = nm.join_scores(rows, back, "model")
    assert [nm.verdicts(j, 0.90)["both"] for j in joined] == [False, False]
    assert [nm.verdicts(j, 0.90)["either"] for j in joined] == [False, True]


def test_non_paper_configuration_is_flagged(tmp_path):
    client = _Recorder(collections.defaultdict(lambda: 0.5))
    rec = nm.do_score(_mini_rows(), client, stub=False, out=tmp_path, threshold=0.90,
                      settings={"model_name": nm.PRELIMINARY_MODEL, "dtype": "float32",
                                "batch": 16, "max_length": 512}, recheck=0)
    assert rec["is_paper_verifier"] is False
    md = nm.render_md(nm.tabulate([_rec(0)], 0.90), rec)
    assert "not the paper's verifier" in md


def test_batch_recheck_reports_a_difference():
    rows = _mini_rows()
    client = _Recorder({("A1", "B1"): 0.95, ("B1", "A1"): 0.95, ("A2", "B2"): 0.2, ("B2", "A2"): 0.2})
    scored = nm.score_rows(rows, client, "model")
    assert nm.batch_recheck(rows, scored, client, 2, 0.90) == {
        "n_pairs": 2, "max_abs_diff_contradiction": 0.0, "verdict_flips_at_threshold": 0,
        "what": "the same pairs scored one input per forward pass, against the batched scores"}
    client.contra[("B1", "A1")] = 0.85                         # unbatched now disagrees
    out = nm.batch_recheck(rows, scored, client, 2, 0.90)
    assert out["max_abs_diff_contradiction"] == pytest.approx(0.10) and out["verdict_flips_at_threshold"] == 1


def test_join_refuses_what_does_not_match():
    rows = _mini_rows()
    scored = nm.score_rows(rows, nm.HashNLI(), "model")
    assert len(nm.join_scores(rows, scored, "model")) == 2
    with pytest.raises(SystemExit, match="unscored"):
        nm.join_scores(rows, scored[:1], "model")
    with pytest.raises(SystemExit, match="scored by"):
        nm.join_scores(rows, scored, "stub")
    with pytest.raises(SystemExit, match="not the selected text"):
        nm.join_scores([dict(rows[0], a="other"), rows[1]], scored, "model")
    with pytest.raises(SystemExit, match="twice"):
        nm.join_scores(rows, scored + scored[:1], "model")


def test_method_threshold_is_the_frozen_operating_point():
    assert nm.method_threshold() == 0.90
    pipeline = json.loads((REPO / "pipelines" / "hnav_geo" / "pipeline.json").read_text())
    assert pipeline["frozen_thresholds_for_reference"]["nli_contradiction"] == 0.90
    assert nm.NLI_MODEL_DEFAULT == "cross-encoder/nli-deberta-v3-large"
    assert nm.NLI_MAX_LENGTH_DEFAULT == 512 and nm.NLI_CONTRA_DEFAULT == 0.5


# ── stub runs and git ────────────────────────────────────────────────────────

def test_stub_scorer_is_deterministic_and_normalised():
    a = nm.HashNLI().score_pairs([("p", "h"), ("h", "p")])
    b = nm.HashNLI().score_pairs([("p", "h"), ("h", "p")])
    assert a == b and a[0] != a[1]
    for s in a:
        assert abs(s.entailment + s.neutral + s.contradiction - 1.0) < 1e-12


def test_stub_run_writes_stub_files_only(tmp_path, rows):
    shutil.copy(nm.OUT / nm.SELECTION_JSON, tmp_path / nm.SELECTION_JSON)
    assert nm.main(["run", "--stub", "--out-dir", str(tmp_path)]) == 0
    written = sorted(p.name for p in tmp_path.iterdir() if p.name != nm.SELECTION_JSON)
    assert written == ["NLI_MEASUREMENT_STUB.json", "NLI_MEASUREMENT_STUB.md",
                       "NLI_RUN_RECORD_STUB.json", "nli_pair_scores_STUB.jsonl"]
    real, stub = nm.paths(tmp_path, False), nm.paths(tmp_path, True)
    assert not set(real.values()) & set(stub.values())
    assert all("_STUB" in p.name for p in stub.values()) and not any("_STUB" in p.name for p in real.values())

    table = json.loads(stub["json"].read_text(encoding="utf-8"))
    assert table["STUB_SCORER"] is True and table["run"]["stub"] is True and table["n_pairs"] == 2135
    assert _row(table, "update_conflict")["n"] == 1692
    assert _row(table, "update_conflict/strict_yes")["n"] == 441
    assert _row(table, "update_conflict/strict_yes")["pair_ids"]["n"] == 746
    assert _row(table, "update_conflict")["pair_ids"]["n"] == 2637
    assert table["human_labelled"]["n"] == 89
    assert sum(r["n"] for r in table["update_conflicts_by_relation"]) == 1692
    md = stub["md"].read_text(encoding="utf-8")
    assert md.startswith("# NLI measurement — STUB RUN, NOT DATA")
    assert nm.PRELIMINARY_MODEL in md and "another model" in md

    # a real tabulation finds nothing to read, and stub scores renamed as real ones are refused
    with pytest.raises(SystemExit, match="is missing"):
        nm.main(["tabulate", "--out-dir", str(tmp_path)])
    shutil.copy(stub["pairs"], real["pairs"])
    rec = json.loads(stub["record"].read_text(encoding="utf-8"))
    real["record"].write_text(json.dumps(dict(rec, stub=False)), encoding="utf-8")
    with pytest.raises(SystemExit, match="scored by 'stub'"):
        nm.main(["tabulate", "--out-dir", str(tmp_path)])
    assert not real["json"].exists() and not real["md"].exists()


def test_real_header_names_the_model_and_the_preliminary_one():
    rec = {"stub": False, "model_name": nm.NLI_MODEL_DEFAULT, "model_revision": "abc123", "dtype": "float32",
           "max_length": 512, "batch": 16, "device": "cuda:0", "device_name": "Some GPU",
           "date_utc": "2026-11-25T00:00:00Z", "is_paper_verifier": True,
           "code_path": "hnav.core.read_gate.CrossEncoderNLI.score_pairs"}
    md = nm.render_md(nm.tabulate([_rec(0, ab=0.95, ba=0.95)], 0.90), rec)
    head = md.split("## ")[0]
    assert "`cross-encoder/nli-deberta-v3-large`" in head and "abc123" in head
    assert "`microsoft/deberta-large-mnli`" in head and "another model" in head
    assert "STUB" not in md and "not the paper's verifier" not in md
    assert "at least 0.9 in both directions" in head


def test_git_ignores_the_per_pair_files_and_nothing_else():
    if shutil.which("git") is None or not (REPO / ".git").exists():
        pytest.skip("not a git checkout")

    def ignored(name):
        return subprocess.run(["git", "check-ignore", "-q", str(nm.OUT / name)], cwd=REPO).returncode == 0

    for stub in (False, True):
        assert ignored(nm.paths(nm.OUT, stub)["pairs"].name)
    for name in ("NLI_MEASUREMENT_STUB.json", "NLI_MEASUREMENT_STUB.md", "NLI_RUN_RECORD_STUB.json"):
        assert ignored(name)
    for name in ("NLI_MEASUREMENT.json", "NLI_MEASUREMENT.md", "NLI_RUN_RECORD.json",
                 nm.SELECTION_JSON, nm.SELECTION_MD, "README.md"):
        assert not ignored(name), name
    tracked = subprocess.run(["git", "ls-files", str(nm.OUT)], cwd=REPO, capture_output=True, text=True).stdout
    assert "nli_pair_scores" not in tracked and "_STUB" not in tracked

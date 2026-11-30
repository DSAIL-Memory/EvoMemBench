"""Strict score (hnav/stage1/strict_score.py).

Expected verdicts are written by hand; the property tests compare the code with an oracle
written here on a different principle (masking instead of span domination). Toy data use
invented subjects; no model is called and no committed result is read except in the last
test, which checks the committed summary against the committed run files.
"""
from __future__ import annotations

import json
import random
import re
import string
from math import comb
from pathlib import Path

import pytest

from hnav.stage1 import strict_score as S

REPO = Path(__file__).resolve().parents[2]


def norm(s):
    """The benchmark's normalisation, rewritten here."""
    s = "".join(ch for ch in s.lower() if ch not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def standard(pred, current):
    return any(norm(c) in norm(pred) for c in current)


# =========================================================================== hand-made cases

CASES = [
    # (prediction, current values, superseded values, standard, strict)
    ("Chile", ["Chile"], ["Norway"], True, True),
    ("Norway", ["Chile"], ["Norway"], False, False),
    ("Norway or Chile", ["Chile"], ["Norway"], True, False),          # the hedge
    ("It was Norway; it is now Chile.", ["Chile"], ["Norway"], True, False),
    ("The CHILE.", ["chile"], ["Norway"], True, True),                # normalisation
    ("", ["Chile"], ["Norway"], False, False),                        # empty answer
    ("   \n", ["Chile"], [], False, False),
    ("I do not know", ["Chile"], ["Norway"], False, False),
    # unique question: no superseded value, strict is the standard score
    ("Chile, formerly Norway", ["Chile"], [], True, True),
    # several reference answers: one match is enough, the others need not appear
    ("USA", ["United States", "USA"], ["Canada"], True, True),
    ("Canada or the USA", ["United States", "USA"], ["Canada"], True, False),
    # several superseded values: any one of them spoils the answer
    ("Chile (not Peru)", ["Chile"], ["Norway", "Peru"], True, False),
    # a superseded value equal to a current one after normalisation is not superseded
    ("Chile", ["Chile"], ["the chile.", "Norway"], True, True),
    # a superseded value that normalises to nothing is ignored
    ("Chile", ["Chile"], ["The", "!!"], True, True),
    # superseded value inside the current one: the longer current occurrence owns it
    ("New York", ["New York"], ["York"], True, True),
    ("New York, not York", ["New York"], ["York"], True, False),
    ("York", ["New York"], ["York"], False, False),
    # current value inside the superseded one: the benchmark accepts the superseded answer
    ("New York", ["York"], ["New York"], True, False),
    ("York", ["York"], ["New York"], True, True),
    ("York, formerly New York", ["York"], ["New York"], True, False),
    ("rugby union", ["rugby"], ["rugby union"], True, False),
    # overlap without containment: both count
    ("San Jose Costa", ["San Jose"], ["Jose Costa"], True, False),
    # the same nested pair, one free and one nested occurrence of the current value
    ("York and York", ["York"], ["New York"], True, True),
]


@pytest.mark.parametrize("pred,cur,sup,want_std,want_strict", CASES)
def test_hand_made_cases(pred, cur, sup, want_std, want_strict):
    d = S.strict_detail(pred, cur, sup)
    assert d["standard"] is want_std is standard(pred, cur)
    assert d["strict"] is want_strict
    assert S.strict_match(pred, cur, sup) is want_strict


def test_detail_fields_tell_the_three_kinds_of_rejection_apart():
    hedge = S.strict_detail("Norway or Chile", ["Chile"], ["Norway"])
    assert hedge["both_values"] and not hedge["superseded_only"]
    assert not hedge["nesting_decided"]
    stale = S.strict_detail("New York", ["York"], ["New York"])
    assert stale["standard"] and stale["superseded_only"] and not stale["both_values"]
    assert not stale["current_counted"] and stale["superseded_counted"]
    assert not stale["nesting_decided"]          # plain containment also rejects it
    owned = S.strict_detail("New York", ["New York"], ["York"])
    assert owned["strict"] and owned["superseded_raw"] and not owned["superseded_counted"]
    assert owned["nesting_decided"]              # plain containment would reject it
    wrong = S.strict_detail("Oslo", ["Chile"], ["Norway"])
    assert not any(wrong.values())


def test_none_prediction_and_nested_answer_lists():
    assert S.strict_match(None, ["Chile"], ["Norway"]) is False
    assert S.strict_match("Chile", [["Chile", "Republic of Chile"]], [["Norway"]]) is True
    assert S.strict_match("Chile", "Chile", "Norway") is True      # bare strings


def test_empty_current_value_follows_the_benchmark():
    # "" is a substring of every answer: the benchmark's scorer says correct, and so do we
    # unless a superseded value is named.
    assert standard("anything", ["The"]) is True
    assert S.strict_detail("anything", ["The"], ["Norway"])["strict"] is True
    assert S.strict_detail("Norway", ["The"], ["Norway"])["strict"] is False


def test_nested_values_lists_both_directions_and_nothing_else():
    assert S.nested_values(["New York"], ["York", "Boston"]) == [
        ("new york", "york", "superseded_in_current")]
    assert S.nested_values(["rugby"], ["rugby union"]) == [
        ("rugby", "rugby union", "current_in_superseded")]
    assert S.nested_values(["Chile"], ["Norway", "the Chile"]) == []


# =========================================================================== properties

def _random_case(rng):
    words = ["al", "be", "albe", "ce", "be ce", "al be", "do", "e"]
    cur = rng.sample(words, rng.randint(1, 2))
    sup = rng.sample(words, rng.randint(0, 3))
    pred = " ".join(rng.choice(words + ["zu", "the"]) for _ in range(rng.randint(0, 5)))
    return pred, cur, sup


def test_property_strict_implies_standard():
    rng = random.Random(20261125)
    n_strict = n_std = 0
    for _ in range(20000):
        pred, cur, sup = _random_case(rng)
        d = S.strict_detail(pred, cur, sup)
        assert d["standard"] is standard(pred, cur)
        if d["strict"]:
            assert d["standard"]
        n_strict += d["strict"]
        n_std += d["standard"]
    # the generator exercises both outcomes, so the implication is not vacuous
    assert 0 < n_strict < n_std < 20000


def test_property_without_superseded_values_strict_equals_standard():
    rng = random.Random(7)
    for _ in range(5000):
        pred, cur, _ = _random_case(rng)
        assert S.strict_match(pred, cur, []) is standard(pred, cur)
        assert S.strict_match(pred, cur, cur) is standard(pred, cur)   # same values: dropped


def test_property_without_nesting_the_rule_is_plain_containment():
    """Values none of which is a substring of another: strict must equal
    'a current value is contained and no superseded value is contained'."""
    rng = random.Random(11)
    words = ["al", "be", "ce", "do", "fu"]              # no word inside another
    seen = set()
    for _ in range(5000):
        cur = rng.sample(words, 1)
        sup = [w for w in rng.sample(words, rng.randint(0, 3)) if w not in cur]
        pred = " ".join(rng.choice(words + ["zu"]) for _ in range(rng.randint(0, 4)))
        want = any(c in pred for c in cur) and not any(s in pred for s in sup)
        assert S.strict_match(pred, cur, sup) is want
        seen.add(want)
    assert seen == {True, False}


def _mask_oracle(pred, cur, sup):
    """Independent statement of the nesting rule for ONE current and ONE superseded value,
    by masking: delete the occurrences of the longer value first, then look for the
    shorter one in what is left."""
    p, c, s = norm(pred), norm(cur), norm(sup)
    if s in c:                                   # superseded inside current
        has_cur = c in p
        rest = p.replace(c, "\0")
        return has_cur and s not in rest
    if c in s:                                   # current inside superseded
        has_sup = s in p
        rest = p.replace(s, "\0")
        return c in rest and not has_sup
    return c in p and s not in p


def test_property_nested_pair_agrees_with_the_masking_oracle():
    rng = random.Random(3)
    pairs = [("new york", "york"), ("york", "new york"), ("rugby", "rugby union"),
             ("al be", "be"), ("ce", "do")]
    fill = ["new", "york", "new york", "rugby", "union", "rugby union", "al", "be",
            "al be", "ce", "do", "or", "not"]
    seen = set()
    for _ in range(20000):
        cur, sup = rng.choice(pairs)
        pred = ", ".join(rng.choice(fill) for _ in range(rng.randint(0, 4)))
        want = _mask_oracle(pred, cur, sup)
        assert S.strict_match(pred, [cur], [sup]) is want, (pred, cur, sup)
        seen.add(want)
    assert seen == {True, False}


# =========================================================================== labels

TOY_CONTEXT = "\n".join([
    "0. The capital of Vellmoor is Oslo.",
    "1. Ardan Kesh plays the position of flanker.",
    "2. The capital of Vellmoor is Santiago.",
    "3. The capital of Tarnholt is York.",
    "4. The capital of Tarnholt is New York.",
    "5. The capital of Quessa is Lima.",
    "6. The capital of Quessa is the lima.",
    "7. The capital of Brindle is Rome.",
    "8. The capital of Brindle is Cairo.",
    "9. The capital of Brindle is Rome.",
    "10. The capital of Brindle is Quito.",
])
TOY_ITEM = {
    "context": TOY_CONTEXT,
    "questions": ["What is the capital of Vellmoor?", "What is the capital of Tarnholt?",
                  "What is the capital of Quessa?", "What is the capital of Brindle?",
                  "Which position does Ardan Kesh play?",
                  "What is the capital of Nowhere?"],
    "answers": [["Santiago"], ["New York"], ["Lima"], ["Rome"], ["flanker"], ["Atlantis"]],
    "metadata": {"qa_pair_ids": ["factconsolidation_sh_6k_no0"]},
}


def test_question_values_other_values_of_the_questioned_key():
    v = S.question_values(TOY_ITEM)
    assert [x["index"] for x in v] == [0, 1, 2, 3, 4, 5]
    assert v[0]["key"] == ["The capital of | is ", "Vellmoor"]
    assert v[0]["current"] == ["Santiago"] and v[0]["superseded"] == ["Oslo"]
    assert v[0]["conflicted"] is True and v[0]["gold_is_latest"] is True
    assert v[0]["nested"] == []
    # nested pair is reported
    assert v[1]["superseded"] == ["York"]
    assert v[1]["nested"] == [["new york", "york", "superseded_in_current"]]
    # "Lima" / "the lima": two strings for the parser (so the key counts as conflicted),
    # one answer under the benchmark's normalisation (so there is no other value)
    assert v[2]["conflicted"] is True and v[2]["superseded"] == []
    # the reference answer is not the latest serial: every other value is listed once
    assert v[3]["current"] == ["Rome"] and v[3]["superseded"] == ["Cairo", "Quito"]
    assert v[3]["target_serial"] == 9 and v[3]["gold_is_latest"] is False
    # a question with no key in the store has nothing to be strict about
    assert v[4]["key"][1] == "Ardan Kesh" and v[4]["conflicted"] is False
    assert v[4]["superseded"] == []
    assert v[5]["key"] is None and v[5]["superseded"] == [] and v[5]["conflicted"] is False


def test_load_question_values_refuses_sh_262k(tmp_path):
    p = tmp_path / "d.json"
    p.write_text(json.dumps([TOY_ITEM]))
    assert list(S.load_question_values(p, ["sh_6k"])) == ["sh_6k"]
    with pytest.raises(ValueError, match="not allowed"):
        S.load_question_values(p, ["sh_262k"])


# =========================================================================== statistics

def test_mcnemar_exact_against_the_binomial_written_out():
    assert S.mcnemar_exact_p(0, 0) == 1.0
    assert S.mcnemar_exact_p(1, 0) == 1.0                    # 2 * 1/2
    assert S.mcnemar_exact_p(0, 5) == pytest.approx(2 / 32)
    assert S.mcnemar_exact_p(5, 0) == pytest.approx(2 / 32)
    assert S.mcnemar_exact_p(1, 5) == pytest.approx(2 * (1 + 6) / 64)
    assert S.mcnemar_exact_p(3, 3) == 1.0
    for b, c in [(2, 9), (1, 13), (4, 11)]:
        want = min(1.0, 2 * sum(comb(b + c, i) for i in range(min(b, c) + 1)) / 2 ** (b + c))
        assert S.mcnemar_exact_p(b, c) == pytest.approx(want)
    assert S.paired([True, True, False, False], [True, False, True, True]) == {
        "n": 4, "b_native_only": 1, "c_arm_only": 2, "net": 1, "p_exact": 1.0}


# =========================================================================== re-scoring

def _run_file(tmp_path, outputs, *, name="detector_gap_sh_6k.json", lie=None):
    """A committed-run file for TOY_ITEM questions 0..4; `outputs[qi] = (native, method)`.
    The recorded flags, counts and paired cells are computed here with the oracle."""
    truths = TOY_ITEM["answers"]
    strata = ["conflicted", "conflicted", "conflicted", "conflicted", "unique"]
    keys = [["The capital of | is ", s] for s in ("Vellmoor", "Tarnholt", "Quessa", "Brindle")]
    keys.append(S.question_values(TOY_ITEM)[4]["key"])
    pq = []
    for qi, (nat, met) in enumerate(outputs):
        pq.append({"index": qi, "stratum": strata[qi], "key": keys[qi],
                   "truths": [t.lower() for t in truths[qi]],
                   "arms": {"native": {"output": nat, "correct": standard(nat, truths[qi])},
                            "detector_suppress": {"output": met,
                                                  "correct": standard(met, truths[qi])}}})

    def block(rows):
        nat = [r["arms"]["native"]["correct"] for r in rows]
        met = [r["arms"]["detector_suppress"]["correct"] for r in rows]
        b = sum(x and not y for x, y in zip(nat, met))
        c = sum(y and not x for x, y in zip(nat, met))
        p = 1.0 if b + c == 0 else min(
            1.0, 2 * sum(comb(b + c, i) for i in range(min(b, c) + 1)) / 2 ** (b + c))
        return {"arms": {"native": {"n": len(rows), "correct": sum(nat)},
                         "detector_suppress": {"n": len(rows), "correct": sum(met)}},
                "paired_vs_native": {"detector_suppress": {
                    "n": len(rows), "b_native_only": b, "c_arm_only": c, "net": c - b,
                    "p_exact": p}}}
    res = {"subset": "sh_6k", "per_question": pq, **block(pq),
           "by_stratum": {s: block([r for r in pq if r["stratum"] == s])
                          for s in ("conflicted", "unique")}}
    if lie:
        lie(res)
    path = tmp_path / name
    path.write_text(json.dumps({"harness": {"llm_model": "toy/model", "max_tokens": 10},
                                "results": [res]}))
    return path


OUTPUTS = [("Oslo", "Oslo or Santiago"),         # method hedges: standard right, strict wrong
           ("New York", "New York"),             # nested, owned by the current value
           ("Lima", "Lima"),                     # no other value under the normalisation
           ("Rome, earlier Cairo", "Rome"),      # native hedges
           ("flanker", "flanker")]               # unique


def test_rescore_run_file_counts_written_by_hand(tmp_path):
    r = S.rescore_run_file(_run_file(tmp_path, OUTPUTS), S.question_values(TOY_ITEM))
    assert r["reproduction"] == {"exact": True, "mismatches": []}
    assert r["model"] == "toy/model" and r["n_questions"] == 5
    conf, uniq, al = r["cells"]["conflicted"], r["cells"]["unique"], r["cells"]["all"]
    # conflicted: native std 3/4 (all but "Oslo"), strict 2/4 (the hedge on q3 goes);
    # method std 4/4, strict 3/4 (the hedge on q0 goes)
    assert conf["n"] == 4
    n, m = conf["arms"]["native"], conf["arms"]["detector_suppress"]
    assert (n["standard_correct"], n["strict_correct"], n["both_values"]) == (3, 2, 1)
    assert (m["standard_correct"], m["strict_correct"], m["both_values"]) == (4, 3, 1)
    assert (n["committed_correct"], n["committed_n"]) == (3, 4)
    assert n["nesting_decided"] == 1 and m["nesting_decided"] == 1     # "New York"/"York"
    pv = conf["paired_vs_native"]
    assert (pv["standard"]["b_native_only"], pv["standard"]["c_arm_only"]) == (0, 1)
    # strict: q0 wrong/wrong, q1 and q2 right/right, q3 wrong/right
    assert (pv["strict"]["b_native_only"], pv["strict"]["c_arm_only"]) == (0, 1)
    assert pv["sign_changed"] is False and pv["significance"] == "unchanged"
    assert uniq["arms"]["native"]["strict_correct"] == uniq["arms"]["native"][
        "standard_correct"] == 1
    assert al["arms"]["detector_suppress"]["strict_correct"] == 4
    listed = {(a["index"], a["arm"]) for a in r["answers_scored_differently"]}
    assert listed == {(0, "detector_suppress"), (3, "native"),
                      (1, "native"), (1, "detector_suppress")}


def test_rescore_reports_a_sign_change(tmp_path):
    # standard: method gains q0; strict: method's q0 is a hedge and it loses q3
    outputs = [("Oslo", "Oslo or Santiago"), ("York", "York"), ("Lima", "Lima"),
               ("Rome", "Rome or Quito"), ("flanker", "flanker")]
    r = S.rescore_run_file(_run_file(tmp_path, outputs), S.question_values(TOY_ITEM))
    pv = r["cells"]["conflicted"]["paired_vs_native"]
    assert pv["standard"]["net"] == 1 and pv["strict"]["net"] == -1
    assert pv["sign_changed"] is True


def test_rescore_records_a_file_that_disagrees_with_its_own_answers(tmp_path):
    def lie(res):
        res["per_question"][0]["arms"]["native"]["correct"] = True      # "Oslo" is wrong
        res["by_stratum"]["conflicted"]["arms"]["native"]["correct"] = 4
        res["per_question"][4]["stratum"] = "conflicted"
    r = S.rescore_run_file(_run_file(tmp_path, OUTPUTS, lie=lie),
                           S.question_values(TOY_ITEM))
    assert r["reproduction"]["exact"] is False
    what = {m["what"] for m in r["reproduction"]["mismatches"]}
    assert {"correct[native]", "count[conflicted][native]", "stratum"} <= what


def test_campaign_skips_void_directories_and_lists_them(tmp_path):
    pipes = tmp_path / "pipelines"
    good = pipes / "hnav_geo" / "results" / "toy_model_2026"
    void = pipes / "hnav_geo" / "results" / "toy_model_VOID_x"
    marked = pipes / "hnav_raw" / "results" / "toy_model_2027"
    for d in (good, void, marked):
        d.mkdir(parents=True)
        _run_file(d, OUTPUTS)
    (marked / "VOID.md").write_text("void")
    (pipes / "_shared").mkdir()
    data = tmp_path / "d.json"
    data.write_text(json.dumps([TOY_ITEM]))
    payload = S.rescore_campaign(pipes, data, subsets=("sh_6k",))
    assert payload["void_directories_not_scored"] == [
        "hnav_geo/results/toy_model_VOID_x", "hnav_raw/results/toy_model_2027"]
    assert payload["n_runs"] == 1 and payload["runs"][0]["run"] == "toy_model_2026"
    assert payload["reproduction_exact_everywhere"] is True
    lab = payload["labels"]["sh_6k"]
    assert (lab["n_questions"], lab["n_conflicted"], lab["n_unmapped"]) == (6, 4, 1)
    assert lab["n_conflicted_without_superseded_value"] == 1
    assert lab["n_gold_not_latest"] == 1 and lab["n_nested_values"] == 1
    assert payload["n_answers_with_both_values"] == 2
    assert payload["n_answers_superseded_only"] == 0
    text = S.format_summary(payload)
    assert "toy_model_VOID_x" in text and "| toy/model | sh_6k | conflicted | 3/4 | 3/4 | 2/4 |" in text


# =========================================================================== committed summary

def test_committed_summary_is_what_the_committed_runs_give():
    """The summary in stage0_results/strict_score/ is recomputed from the run files and
    compared field by field, so it cannot drift from them unnoticed."""
    path = REPO / "stage0_results/strict_score/strict_score_summary.json"
    if not path.exists():
        pytest.skip("summary not generated yet")
    committed = json.loads(path.read_text(encoding="utf-8"))
    fresh = json.loads(json.dumps(S.rescore_campaign()))
    assert committed == fresh
    assert committed["reproduction_exact_everywhere"] is True
    # two cells quoted in the audit of the manuscript, read straight from the run files
    geo = {(r["model"], r["subset"]): r for r in committed["runs"]
           if r["pipeline"] == "hnav_geo"}
    assert geo[("Qwen/Qwen3-4B-Instruct-2507", "sh_6k")]["cells"]["conflicted"]["arms"][
        "native"]["committed_correct"] == 4
    assert geo[("microsoft/Phi-4-mini-instruct", "sh_6k")]["cells"]["conflicted"]["arms"][
        "native"]["committed_correct"] == 14

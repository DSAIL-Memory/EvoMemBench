"""Decision table for strict_conflict — rows, evidence and grouping against hand-computed values."""
from __future__ import annotations

import csv
import json
import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from hnav.labeling import audit_human_review as hr  # noqa: E402
from hnav.labeling import audit_strict_review as sr  # noqa: E402
from hnav.labeling import strict_decision_table as dt  # noqa: E402

BORN, CAPITAL, CITIZEN = "| was born in the city of ", "The capital of | is ", "| is a citizen of "
HEAD, PM = "The name of the current head of the | government is ", None   # None: unparsed sentence


def _pair(pid, text, rel_a, rel_b=None):
    rel_b = rel_a if rel_b is None else rel_b
    return {"pair_id": pid, "subset": pid.split(":")[0], "fact_a": f"{text} is alpha.",
            "fact_b": f"{text} is beta.",
            "parser": {"fact_a_parsed": {"relation": rel_a} if rel_a else None,
                       "fact_b_parsed": {"relation": rel_b} if rel_b else None}}


@pytest.fixture()
def world(tmp_path):
    gold = [
        _pair("sh_6k:b1", "Born one", BORN), _pair("sh_32k:b1", "Born one", BORN),   # one text, two ids
        _pair("sh_6k:b2", "Born two", BORN),
        _pair("sh_6k:c1", "Capital one", CAPITAL),
        _pair("sh_6k:z1", "Citizen one", CITIZEN), _pair("sh_6k:z2", "Citizen two", CITIZEN),
        _pair("sh_6k:z3", "Citizen three", CITIZEN),      # model: no update conflict, never counted
        {**_pair("sh_6k:p1", "Office one", HEAD),          # second sentence does not parse
         "parser": {"fact_a_parsed": {"relation": HEAD}, "fact_b_parsed": PM}},
        _pair("sh_6k:h1", "Human only", CAPITAL),         # no model label; the annotator's row only
    ]
    # pair_id -> (update, strict) under the first guideline
    model = {"sh_6k:b1": ("yes", "yes"), "sh_32k:b1": ("yes", "yes"), "sh_6k:b2": ("yes", "yes"),
             "sh_6k:c1": ("yes", "yes"), "sh_6k:z1": ("yes", "no"), "sh_6k:z2": ("yes", "no"),
             "sh_6k:z3": ("no", "no"), "sh_6k:p1": ("yes", "yes")}
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "gold.jsonl").write_text("\n".join(json.dumps(g) for g in gold) + "\n", encoding="utf-8")
    with open(tmp_path / "model.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["review_id", "pair_id", "update_conflict", "strict_conflict"])
        for i, (pid, (u, s)) in enumerate(model.items()):
            w.writerow([f"a{i}", pid, u, s])
    by_id = {g["pair_id"]: g for g in gold}

    def six(name, rows):                                   # (review_id, pair_id, update, strict)
        out = []
        for rid, pid, upd, strict in rows:
            r = {"review_id": rid, "subset": "x", "fact_a": by_id[pid]["fact_a"],
                 "fact_b": by_id[pid]["fact_b"], "notes": ""}
            r.update({c: "yes" for c in hr.LABEL_COLS[:3]})
            r["values_incompatible"] = r["update_conflict"] = "yes" if upd else "no"
            r["strict_conflict"] = "yes" if strict else "no"
            out.append(r)
        hr.write_sheet(tmp_path / name, out)

    # seed: capital text (no model label) yes; citizen one no; citizen two: not an update conflict
    six("pilot.csv", [("P000", "sh_6k:h1", True, True), ("P001", "sh_6k:z1", True, False),
                      ("P002", "sh_6k:z2", False, False)])
    (tmp_path / "pilot_key.json").write_text(json.dumps({"rows": {
        "P000": {"pair_id": "sh_6k:h1"}, "P001": {"pair_id": "sh_6k:z1"},
        "P002": {"pair_id": "sh_6k:z2"}}}), encoding="utf-8")
    # review: citizen one again, yes this time
    six("review.csv", [("D000", "sh_6k:z1", True, True)])
    (tmp_path / "review_key.json").write_text(json.dumps({"rows": {
        "D000": {"shown_pair_id": "sh_6k:z1"}}}), encoding="utf-8")
    # strict sheet: S000 is the annotator's own (born: yes); S012 is not and must be ignored
    sr.write_sheet(tmp_path / "strict.csv", [
        {"review_id": "S000", "subset": "x", "fact_a": "a", "fact_b": "b", "strict_conflict": "yes"},
        {"review_id": "S012", "subset": "x", "fact_a": "a", "fact_b": "b", "strict_conflict": "yes"}])
    (tmp_path / "strict_key.json").write_text(json.dumps({"rows": {
        "S000": {"shown_pair_id": "sh_6k:b2"}, "S012": {"shown_pair_id": "sh_6k:c1"}}}),
        encoding="utf-8")

    def build(sub="out"):
        out = tmp_path / sub
        assert dt.main(["build", "--gold", str(tmp_path / "gold.jsonl"),
                        "--model-labels", str(tmp_path / "model.csv"),
                        "--pilot-key", str(tmp_path / "pilot_key.json"),
                        "--pilot-sheet", str(tmp_path / "pilot.csv"),
                        "--review-key", str(tmp_path / "review_key.json"),
                        "--review-sheet", str(tmp_path / "review.csv"),
                        "--strict-key", str(tmp_path / "strict_key.json"),
                        "--strict-sheet", str(tmp_path / "strict.csv"),
                        "--out-dir", str(out)]) == 0
        with open(out / "decision_table.csv", newline="", encoding="utf-8") as f:
            return out, {r["relation"]: r for r in csv.DictReader(f)}
    return build


def test_rows_counts_and_evidence(world):
    out, rows = world()
    decisions = [k for k, r in rows.items() if r["group"] == "D"]
    assert [k[:2] for k in decisions] == ["D1", "D2", "D3", "D4", "D5", "D6"]   # they head the file
    assert all(rows[k]["pair_ids"] == "" for k in decisions)
    assert {k for k, r in rows.items() if r["group"] != "D"} == {
        "was born in the city of", "The capital of | is", "is a citizen of",
        "The name of the current head of the | government is / unparsed"}
    born = rows["was born in the city of"]
    assert (born["group"], born["pair_ids"], born["sentence_pairs"]) == ("A", "3", "2")
    assert born["model_first_guideline"] == "yes"
    assert (born["own_answers_yes"], born["own_answers_no"], born["own_answer_ids"]) == ("1", "0", "S000+")

    cap = rows["The capital of | is"]                  # S012 ignored; the seed row has no model label
    assert (cap["group"], cap["pair_ids"], cap["sentence_pairs"]) == ("B", "1", "1")
    assert (cap["own_answers_yes"], cap["own_answers_no"], cap["own_answer_ids"]) == ("1", "0", "P000+")

    cit = rows["is a citizen of"]                      # z3 is not an update conflict; P002 said no update
    assert (cit["group"], cit["pair_ids"], cit["sentence_pairs"]) == ("C", "2", "2")
    assert cit["model_first_guideline"] == "no"
    assert (cit["own_answers_yes"], cit["own_answers_no"]) == ("1", "1")
    assert cit["own_answer_ids"] == "D000+ P001-"

    para = rows["The name of the current head of the | government is / unparsed"]
    assert (para["group"], para["pair_ids"]) == ("P", "1")
    assert all(r["decision"] == "" and r["reason"] == "" for r in rows.values())


def test_view_groups_rows_and_lists_the_decisions(world):
    out, rows = world()
    md = (out / "DECISION_TABLE.md").read_text(encoding="utf-8")
    assert md.index("## Group A") < md.index("## Group B") < md.index("## Group C") < md.index("## Group P")
    for d in ("| D1 |", "| D2 |", "| D3 |", "| D4 |", "| D5 |", "| D6 |"):
        assert d in md
    assert "| was born in the city of | 3 | 2 | yes | 1 yes, 0 no: S000+ | |" in md
    assert "| **total** | 3 | 2 |" in md
    assert "S012" not in md


def test_every_real_relation_has_a_group_and_an_unknown_one_stops_the_build(world, tmp_path):
    assert set(dt.RELATION_GROUP.values()) == {"A", "B", "C"}
    assert len(dt.RELATION_GROUP) == 38                 # the 37 templates and "unparsed"
    assert dt.group_of("x / y") == "P" and dt.group_of("never seen") == "?"
    gold = [_pair("sh_6k:n1", "New rel", "| is something new ")]
    (tmp_path / "g.jsonl").write_text(json.dumps(gold[0]) + "\n", encoding="utf-8")
    (tmp_path / "m.csv").write_text("review_id,pair_id,update_conflict,strict_conflict\n"
                                    "a0,sh_6k:n1,yes,no\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="without a group"):
        dt.main(["build", "--gold", str(tmp_path / "g.jsonl"), "--model-labels", str(tmp_path / "m.csv"),
                 "--pilot-key", "none", "--pilot-sheet", "none", "--review-key", "none",
                 "--review-sheet", "none", "--strict-key", "none", "--strict-sheet", "none",
                 "--out-dir", str(tmp_path / "o")])


# ── apply ────────────────────────────────────────────────────────────────────
#
# A second small world, with a relation of every group and both kinds of
# paraphrase row: one whose two wordings fall in the same group (both B) and one
# whose wordings fall in A and C. The expected labels come from ``_oracle``
# below, which is written from the rule as the docstring states it and uses its
# own relation -> group table, not the module's.

LANG, WRITTEN, MARRIED = "The original language of | is ", "| was written in the language of ", "| is married to "
R_BORN, R_LANG, R_CAP, R_MAR = "was born in the city of", "The original language of | is", \
    "The capital of | is", "is married to"
R_CIT, R_WRI = "is a citizen of", "was written in the language of"
R_PB = "The name of the current head of the | government is / unparsed"
R_PAC = "The original language of | is / was written in the language of"

# pair_id -> (text, template a, template b, relation, model update, model strict)
APPLY_SPEC = {
    "sh_6k:a1": ("Born one", BORN, BORN, R_BORN, "yes", "yes"),
    "sh_32k:a1": ("Born one", BORN, BORN, R_BORN, "yes", "yes"),      # same text, second pair id
    "sh_6k:a2": ("Born two", BORN, BORN, R_BORN, "yes", "no"),
    "sh_6k:l1": ("Lang one", LANG, LANG, R_LANG, "yes", "no"),
    "sh_6k:c1": ("Capital one", CAPITAL, CAPITAL, R_CAP, "yes", "yes"),
    "sh_6k:c2": ("Capital two", CAPITAL, CAPITAL, R_CAP, "yes", "yes"),
    "sh_6k:m1": ("Married one", MARRIED, MARRIED, R_MAR, "yes", "yes"),
    "sh_6k:z1": ("Citizen one", CITIZEN, CITIZEN, R_CIT, "yes", "no"),
    "sh_6k:z2": ("Citizen two", CITIZEN, CITIZEN, R_CIT, "yes", "yes"),
    "sh_64k:z2": ("Citizen two", CITIZEN, CITIZEN, R_CIT, "yes", "no"),
    "sh_6k:w1": ("Written one", WRITTEN, WRITTEN, R_WRI, "yes", "no"),
    "sh_6k:p1": ("Office one", HEAD, None, R_PB, "yes", "yes"),
    "sh_6k:q1": ("Mixed one", LANG, WRITTEN, R_PAC, "yes", "yes"),
    "sh_6k:q2": ("Mixed two", WRITTEN, LANG, R_PAC, "yes", "no"),
    "sh_6k:x1": ("Citizen three", CITIZEN, CITIZEN, R_CIT, "no", "no"),   # not an update conflict
    "sh_6k:n1": ("Capital three", CAPITAL, CAPITAL, R_CAP, None, None),   # no model label
}
COVERED = {p: v for p, v in APPLY_SPEC.items() if v[4] == "yes"}
ORACLE_GROUP = {R_BORN: "A", R_LANG: "A", R_CAP: "B", R_MAR: "B", "unparsed": "B",
                "The name of the current head of the | government is": "B", R_CIT: "C", R_WRI: "C"}
ORACLE_SIDES = {R_PB: ("The name of the current head of the | government is", "unparsed"),
                R_PAC: (R_LANG, R_WRI)}
BASE = {"D1": "yes", "D2": "yes", "D3": "confirm", "D4": "no", "D5": "", "D6": ""}


def _oracle(ans: dict, rows: dict) -> dict:
    """relation -> (label, rule). ``rows`` maps a relation to its (decision, reason) cells."""
    def group(g):
        if g == "A":
            return ans["D1"], "D1"
        if g == "C":
            return ("pending", "D3+D4=yes") if ans["D4"] == "yes" else ("no", "D3+D4=no")
        if ans["D2"] == "yes":
            return "yes", "D2"
        if ans["D4"] == "no":
            return "no", "D2"
        return ("pending", "D2=no+D6=yes") if ans["D6"] == "yes" else ("no", "D2=no+D6=no")

    def plain(rel):
        base, cell = group(ORACLE_GROUP[rel]), rows.get(rel, ("", ""))[0]
        return (cell, "override") if cell and cell != base[0] else base

    out = {rel: plain(rel) for rel in ORACLE_GROUP}
    for rel, (x, y) in ORACLE_SIDES.items():
        cell = rows.get(rel, ("", ""))[0]
        if out[x][0] == out[y][0]:
            via = out[x][1] if out[x][1] == out[y][1] else f"{out[x][1]}|{out[y][1]}"
            out[rel] = (cell, "override") if cell and cell != out[x][0] else (out[x][0], f"P->{via}")
        else:
            assert cell, f"the oracle needs an explicit answer for {rel}"
            out[rel] = (cell, "P:explicit")
    return out


@pytest.fixture()
def applied(tmp_path):
    gold = []
    for pid, (text, ta, tb, _, _, _) in APPLY_SPEC.items():
        g = _pair(pid, text, ta)
        g["parser"]["fact_b_parsed"] = {"relation": tb} if tb else None
        gold.append(g)
    (tmp_path / "gold.jsonl").write_text("\n".join(json.dumps(g) for g in gold) + "\n", encoding="utf-8")
    with open(tmp_path / "model.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["review_id", "pair_id", "update_conflict", "strict_conflict"])
        for i, (pid, v) in enumerate(APPLY_SPEC.items()):
            if v[4] is not None:
                w.writerow([f"a{i}", pid, v[4], v[5]])
    inputs = ["--gold", str(tmp_path / "gold.jsonl"), "--model-labels", str(tmp_path / "model.csv")]
    assert dt.main(["build", *inputs, "--pilot-key", "none", "--pilot-sheet", "none",
                    "--review-key", "none", "--review-sheet", "none", "--strict-key", "none",
                    "--strict-sheet", "none", "--out-dir", str(tmp_path / "table")]) == 0
    with open(tmp_path / "table" / "decision_table.csv", newline="", encoding="utf-8") as f:
        empty = list(csv.DictReader(f))

    def run(ans, rows=None, name="filled.csv", out="out", dry_run=False, edit=None):
        """Fill a copy of the built table, apply it; returns (out dir, labels by pair id, summary)."""
        rows, table = rows or {}, [dict(r) for r in empty]
        for r in table:
            if r["group"] == "D":
                r["decision"] = ans.get(r["relation"][:2], "")
            elif r["relation"] in rows:
                r["decision"], r["reason"] = rows[r["relation"]]
        if edit:
            table = edit(table)
        with open(tmp_path / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=dt.COLS)
            w.writeheader()
            w.writerows(table)
        o = tmp_path / out
        assert dt.main(["apply", "--table", str(tmp_path / name), *inputs, "--out-dir", str(o)]
                       + (["--dry-run"] if dry_run else [])) == 0
        if dry_run:
            return o, None, None
        with open(o / "strict_by_rule_labels.csv", newline="", encoding="utf-8") as f:
            labels = {r["pair_id"]: r for r in csv.DictReader(f)}
        return o, labels, json.loads((o / "STRICT_BY_RULE_SUMMARY.json").read_text(encoding="utf-8"))
    return run


def _expect(ans, rows):
    by_rel = _oracle(ans, rows)
    return {pid: {"pair_id": pid, "relation": v[3], "group": "P" if v[3] in ORACLE_SIDES
                  else ORACLE_GROUP[v[3]], "strict_conflict": by_rel[v[3]][0], "rule": by_rel[v[3]][1]}
            for pid, v in COVERED.items()}


def _tally(labels: dict, unit: str) -> dict:
    """Counts and shares over pair ids, or over distinct texts, straight from the spec."""
    seen = {}
    for pid, r in labels.items():
        seen[pid if unit == "pair_ids" else APPLY_SPEC[pid][0]] = r["strict_conflict"]
    n = len(seen)
    out = {"n": n}
    for o in ("yes", "no", "pending"):
        out[o] = sum(v == o for v in seen.values())
    for o in ("yes", "no", "pending"):
        out[f"share_{o}"] = out[o] / n
    return out


def test_apply_a_complete_table_against_the_oracle(applied):
    rows = {R_PAC: ("no", "")}                       # A is yes, C is no: the row has to say
    out, labels, s = applied(BASE, rows)
    assert labels == _expect(BASE, rows)
    assert set(labels) == set(COVERED) and "sh_6k:x1" not in labels and "sh_6k:n1" not in labels
    # a few read off the rule by hand
    assert (labels["sh_32k:a1"]["strict_conflict"], labels["sh_32k:a1"]["rule"]) == ("yes", "D1")
    assert (labels["sh_6k:m1"]["strict_conflict"], labels["sh_6k:m1"]["rule"]) == ("yes", "D2")
    assert (labels["sh_6k:z1"]["strict_conflict"], labels["sh_6k:z1"]["rule"]) == ("no", "D3+D4=no")
    assert (labels["sh_6k:p1"]["strict_conflict"], labels["sh_6k:p1"]["rule"]) == ("yes", "P->D2")
    assert (labels["sh_6k:q1"]["strict_conflict"], labels["sh_6k:q1"]["rule"]) == ("no", "P:explicit")

    # 14 pair ids over 12 texts: A 4/3, B 3/3, C 4/3, P 3/3
    assert (s["overall"]["pair_ids"]["n"], s["overall"]["sentence_pairs"]["n"]) == (14, 12)
    for unit in ("pair_ids", "sentence_pairs"):
        want = _tally(labels, unit)
        got = dict(s["overall"][unit])
        assert got.pop("share_yes_if_every_pending_is_yes") == pytest.approx((want["yes"] + want["pending"]) / want["n"])
        assert got == pytest.approx(want)
        for g in "ABCP":
            assert s["by_group"][g][unit] == pytest.approx(
                _tally({p: r for p, r in labels.items() if r["group"] == g}, unit))
    assert s["overall"]["pair_ids"]["yes"] == 8 and s["overall"]["sentence_pairs"]["yes"] == 7
    assert s["overall"]["pair_ids"]["share_yes"] == pytest.approx(8 / 14)
    assert s["by_group"]["A"]["pair_ids"]["n"] == 4 and s["by_group"]["A"]["sentence_pairs"]["n"] == 3

    # against the model: a2 and l1 (model no, rule yes), z2 (model yes, rule no), q1 (model yes, rule no)
    differ = {p for p, r in labels.items() if (r["strict_conflict"] == "yes") != (COVERED[p][5] == "yes")}
    assert differ == {"sh_6k:a2", "sh_6k:l1", "sh_6k:z2", "sh_6k:q1"}
    v = s["vs_model_first_guideline"]
    assert v["overall"] == {"compared": 14, "differ": 4, "pending_not_compared": 0}
    assert {g: x["differ"] for g, x in v["by_group"].items()} == {"A": 2, "B": 0, "C": 1, "P": 1}
    assert {r: x["differ"] for r, x in v["by_relation"].items() if x["differ"]} == {
        R_BORN: 1, R_LANG: 1, R_CIT: 1, R_PAC: 1}
    assert v["by_relation"][R_BORN] == {"compared": 3, "differ": 1, "pending_not_compared": 0}

    assert s["decisions"] == BASE and s["pending_scope"] is None and s["table"] == "filled.csv"
    assert [(o["relation"], o["rule"]) for o in s["overrides"]] == [(R_PAC, "P:explicit")]
    assert sorted(p.name for p in out.iterdir()) == [
        "STRICT_BY_RULE_SUMMARY.json", "STRICT_BY_RULE_SUMMARY.md", "strict_by_rule_labels.csv",
        "strict_by_rule_pending.csv"]
    assert (out / "strict_by_rule_pending.csv").read_text(encoding="utf-8").strip() == \
        "pair_id,relation,group,rule,scope"
    md = (out / "STRICT_BY_RULE_SUMMARY.md").read_text(encoding="utf-8")
    assert "| A | 4 | 4 | 0 | 0 | 100.0 % | 0.0 % | 0.0 % |" in md
    assert "Strict share of update conflicts: 8 of 14 pair ids (57.1 %), 7 of 12 sentence pairs (58.3 %)." in md
    assert "| **all** | | | 14 | 4 | 0 |" in md

    dry, _, _ = applied(BASE, rows, out="dry", dry_run=True)
    assert not dry.exists()
    # D3 may also be confirmed with "yes"; D1 = no turns group A, and nothing else
    _, other, _ = applied({**BASE, "D1": "no", "D3": "YES "}, {}, out="o2")   # A no, C no: derivable now
    assert other == _expect({**BASE, "D1": "no"}, {})
    assert other["sh_6k:a1"]["strict_conflict"] == "no" and other["sh_6k:q1"]["rule"] == "P->D1|D3+D4=no"


def _set(relation_prefix, **cells):
    def edit(table):
        hit = [r for r in table if r["relation"].startswith(relation_prefix)]
        assert len(hit) == 1
        hit[0].update(cells)
        return table
    return edit


OK_ROWS = {R_PAC: ("no", "")}
REFUSALS = [
    ({**BASE, "D1": ""}, OK_ROWS, None, r"decisions still missing: D1\)(.|\n)*D1 \(line 2\): no decision yet"),
    ({**BASE, "D1": "maybe"}, OK_ROWS, None, r"D1 \(line 2\): 'maybe' is not yes or no"),
    ({**BASE, "D2": "evet"}, OK_ROWS, None, r"D2 \(line 3\): 'evet' is not yes or no"),
    ({**BASE, "D3": ""}, OK_ROWS, None, r"D3 \(line 4\): no decision yet, expected confirm or yes"),
    ({**BASE, "D3": "no"}, OK_ROWS, None, r"D3 \(line 4\): not confirmed"),
    ({**BASE, "D3": "ok"}, OK_ROWS, None, r"D3 \(line 4\): 'ok' is not confirm or yes"),
    ({**BASE, "D4": ""}, OK_ROWS, None, r"decisions still missing: D4\)"),
    ({**BASE, "D4": "yes"}, OK_ROWS, None, r"D5 \(line 6\): no decision yet, expected period or any"),
    ({**BASE, "D4": "yes", "D5": "sometimes"}, OK_ROWS, None, r"D5 \(line 6\): 'sometimes' is not period or any"),
    ({**BASE, "D5": "any"}, OK_ROWS, None, r"D5 \(line 6\): 'any' given, but D5 is asked only when D4 is yes"),
    ({**BASE, "D2": "no", "D4": "yes", "D5": "any"}, OK_ROWS, None, r"D6 \(line 7\): no decision yet, expected yes or no"),
    ({**BASE, "D2": "no", "D4": "yes", "D5": "any", "D6": "both"}, OK_ROWS, None, r"D6 \(line 7\): 'both' is not"),
    ({**BASE, "D6": "yes"}, OK_ROWS, None, r"D6 \(line 7\): 'yes' given, but D6 is asked only when D2 is no and D4 is yes"),
    ({**BASE, "D2": "no", "D6": "no"}, {}, None, r"D6 \(line 7\): 'no' given"),      # D4 is no
    (BASE, {**OK_ROWS, R_CIT: ("pending", "why")}, None, r"\(is a citizen of\): 'pending' is not yes or no"),
    (BASE, {**OK_ROWS, R_CAP: ("", "two capitals exist")}, None, r"\(The capital of \| is\): a reason without a decision"),
    (BASE, {}, None, r"\(The original language of \| is / was written in the language of\): the two wordings "
                     r"do not resolve to one answer \(The original language of \| is: yes by D1; was written "
                     r"in the language of: no by D3\+D4=no\)"),
    (BASE, OK_ROWS, _set("is a citizen of", pair_ids="5"), r"the table counts 5 pair ids / 2 sentence pairs, the inputs give 3 / 2"),
    (BASE, OK_ROWS, lambda t: [r for r in t if r["relation"] != R_MAR], r"is married to: 1 update-conflict pair ids but no row"),
    (BASE, OK_ROWS, lambda t: [r for r in t if not r["relation"].startswith("D4")], r"D4: the row is missing"),
    (BASE, OK_ROWS, _set("is married to", group="C"), r"\(is married to\): group 'C' in the table, 'B' in RELATION_GROUP"),
]


@pytest.mark.parametrize("ans,rows,edit,match", REFUSALS)
def test_apply_refuses_an_incomplete_or_inconsistent_table(applied, tmp_path, ans, rows, edit, match):
    with pytest.raises(SystemExit, match=match):
        applied(ans, rows, edit=edit)
    assert not (tmp_path / "out").exists()            # a refused table writes nothing


def test_apply_lists_every_problem_at_once(applied):
    with pytest.raises(SystemExit) as e:
        applied({**BASE, "D1": "", "D2": "perhaps", "D4": ""}, {})
    msg = str(e.value)
    assert "decisions still missing: D1, D4)" in msg and "D2 (line 3): 'perhaps'" in msg


def test_an_override_needs_a_reason_and_a_repeated_answer_does_not(applied):
    with pytest.raises(SystemExit, match=r"\(is married to\): 'no' overrides the group's 'yes' \(D2\) and needs a reason"):
        applied(BASE, {**OK_ROWS, R_MAR: ("no", "")})
    rows = {**OK_ROWS, R_MAR: ("no", "polygamy is legal in some states"),
            R_CAP: ("yes", ""),                       # repeats D2: not an override, no reason needed
            R_CIT: ("yes", "treated as single-valued here")}
    _, labels, s = applied(BASE, rows)
    assert labels == _expect(BASE, rows)
    assert (labels["sh_6k:m1"]["strict_conflict"], labels["sh_6k:m1"]["rule"]) == ("no", "override")
    assert (labels["sh_6k:c1"]["strict_conflict"], labels["sh_6k:c1"]["rule"]) == ("yes", "D2")
    assert {labels[p]["rule"] for p in ("sh_6k:z1", "sh_6k:z2", "sh_64k:z2")} == {"override"}
    assert labels["sh_6k:w1"]["rule"] == "D3+D4=no"   # the other relation of group C is untouched
    assert {o["relation"]: (o["decision"], o["reason"]) for o in s["overrides"]} == {
        R_MAR: ("no", "polygamy is legal in some states"), R_CIT: ("yes", "treated as single-valued here"),
        R_PAC: ("no", "")}

    # a paraphrase row follows its two relations *after* their overrides
    def with_unparsed(table):                        # a relation row with no pair of its own
        return table + [{"relation": "unparsed", "group": "B", "pair_ids": "0", "sentence_pairs": "0",
                         "decision": "no", "reason": "titles are not offices here"}]
    with pytest.raises(SystemExit, match=r"unparsed: no by override\); write yes or no on this row"):
        applied(BASE, OK_ROWS, edit=with_unparsed)
    _, labels, _ = applied(BASE, {**OK_ROWS, R_PB: ("yes", "")}, edit=with_unparsed, out="o4")
    assert (labels["sh_6k:p1"]["strict_conflict"], labels["sh_6k:p1"]["rule"]) == ("yes", "P:explicit")
    # an explicit answer against a derivable one is an override
    with pytest.raises(SystemExit, match=r"government is / unparsed\): 'no' overrides the group's 'yes' \(P->D2\)"):
        applied(BASE, {**OK_ROWS, R_PB: ("no", "")})
    rows = {**OK_ROWS, R_PB: ("no", "the second sentence names another office")}
    _, labels, _ = applied(BASE, rows, out="o3")
    assert labels == _expect(BASE, rows) and labels["sh_6k:p1"]["rule"] == "override"


def test_d4_yes_leaves_group_c_pending_for_a_later_pass(applied):
    ans = {**BASE, "D4": "yes", "D5": "period"}
    rows = {R_PAC: ("yes", "")}                       # A yes against C pending: not derivable
    out, labels, s = applied(ans, rows)
    assert labels == _expect(ans, rows)
    pending = {p for p, r in labels.items() if r["strict_conflict"] == "pending"}
    assert pending == {"sh_6k:z1", "sh_6k:z2", "sh_64k:z2", "sh_6k:w1"}
    assert {labels[p]["rule"] for p in pending} == {"D3+D4=yes"}
    with open(out / "strict_by_rule_pending.csv", newline="", encoding="utf-8") as f:
        listed = list(csv.DictReader(f))
    assert {r["pair_id"] for r in listed} == pending and {r["scope"] for r in listed} == {"period"}
    assert s["pending_scope"] == "period"
    assert s["by_group"]["C"]["pair_ids"] == pytest.approx(
        {"n": 4, "yes": 0, "no": 0, "pending": 4, "share_yes": 0.0, "share_no": 0.0, "share_pending": 1.0})
    assert s["by_group"]["C"]["sentence_pairs"]["pending"] == 3
    assert s["overall"]["pair_ids"]["share_yes"] == pytest.approx(10 / 14)
    assert s["overall"]["pair_ids"]["share_yes_if_every_pending_is_yes"] == pytest.approx(1.0)
    v = s["vs_model_first_guideline"]
    assert v["by_group"]["C"] == {"compared": 0, "differ": 0, "pending_not_compared": 4}
    assert v["overall"] == {"compared": 10, "differ": 3, "pending_not_compared": 4}   # a2, l1, q2
    assert "pending a per-pair pass (scope: `period`)" in (out / "STRICT_BY_RULE_SUMMARY.md").read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="do not resolve to one answer"):
        applied(ans, {})

    # D2 = no: D6 decides whether group B waits for the same pass
    for d6, want in (("yes", ("pending", "D2=no+D6=yes")), ("no", ("no", "D2=no+D6=no"))):
        a = {**ans, "D2": "no", "D5": "any", "D6": d6}
        _, labels, s = applied(a, rows, out=f"d6{d6}")
        assert labels == _expect(a, rows)
        assert {(labels[p]["strict_conflict"], labels[p]["rule"]) for p in ("sh_6k:c1", "sh_6k:c2", "sh_6k:m1")} == {want}
        assert labels["sh_6k:p1"]["rule"] == f"P->{want[1]}" and labels["sh_6k:p1"]["strict_conflict"] == want[0]
        assert s["pending_scope"] == "any"
    # D2 = no with D4 = no: group B is plainly no
    a = {**BASE, "D2": "no"}
    _, labels, _ = applied(a, OK_ROWS, out="b_no")
    assert labels == _expect(a, OK_ROWS)
    assert (labels["sh_6k:c1"]["strict_conflict"], labels["sh_6k:c1"]["rule"]) == ("no", "D2")


def test_an_empty_table_is_refused_and_names_the_missing_decisions(applied, tmp_path):
    with pytest.raises(SystemExit, match=r"decisions still missing: D1, D2, D3, D4\)"):
        applied({}, {})                              # the table exactly as ``build`` wrote it
    with pytest.raises(SystemExit, match="decisions still missing"):
        applied({}, {}, dry_run=True)
    assert not (tmp_path / "out").exists()


def test_a_rule_row_that_is_not_asked_may_carry_a_reason_but_no_decision(applied):
    def note(table):
        for r in table:
            if r["relation"][:2] in ("D5", "D6"):
                r["reason"] = "not applicable: D4 is no"
        return table
    _, labels, s = applied(BASE, OK_ROWS, edit=note)
    assert labels == _expect(BASE, OK_ROWS) and s["decisions"]["D5"] == s["decisions"]["D6"] == ""


def test_build_does_not_empty_a_filled_table_without_force(applied, tmp_path):
    table = tmp_path / "table" / "decision_table.csv"
    argv = ["build", "--gold", str(tmp_path / "gold.jsonl"), "--model-labels", str(tmp_path / "model.csv"),
            "--pilot-key", "none", "--pilot-sheet", "none", "--review-key", "none",
            "--review-sheet", "none", "--strict-key", "none", "--strict-sheet", "none",
            "--out-dir", str(tmp_path / "table")]
    empty = table.read_bytes()
    assert dt.main(argv) == 0 and table.read_bytes() == empty      # an unfilled table is rebuilt freely
    for cells in ({"decision": "yes"}, {"reason": "not applicable"}):
        with open(table, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        rows[5].update(cells)                                       # the D6 row, line 7
        with open(table, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=dt.COLS)
            w.writeheader()
            w.writerows(rows)
        filled = table.read_bytes()
        with pytest.raises(SystemExit, match=r"already carries 1 filled decision or reason cells \(line 7 \(D6"):
            dt.main(argv)
        assert table.read_bytes() == filled
        assert dt.main(argv + ["--force"]) == 0 and table.read_bytes() == empty


def test_the_committed_table_covers_the_counted_pairs_and_applies_once_filled(tmp_path):
    """Totals are recounted here from the gold file and the model's labels, not taken from the tool."""
    import gzip
    with open(dt.TABLE, newline="", encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    with open(dt.MODEL_LABELS, newline="", encoding="utf-8") as f:
        update = {r["pair_id"] for r in csv.DictReader(f) if r["update_conflict"].strip().lower() == "yes"}
    texts = set()
    with gzip.open(dt.GOLD, "rt", encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            if g["pair_id"] in update:
                texts.add(frozenset((g["fact_a"], g["fact_b"])))
                update.discard(g["pair_id"])
    assert not update                                  # every labelled pair id is in the gold file
    relation_rows = [r for r in table if r["group"] != "D"]
    assert (sum(int(r["pair_ids"]) for r in relation_rows), len(texts)) == (2637, 1692)
    assert sum(int(r["sentence_pairs"]) for r in relation_rows) == 1692
    if not any(r["decision"].strip() for r in table):
        pytest.skip("the committed decision table is not filled yet")
    assert dt.main(["apply", "--out-dir", str(tmp_path / "real")]) == 0     # written to tmp, not the repo
    with open(tmp_path / "real" / "strict_by_rule_labels.csv", newline="", encoding="utf-8") as f:
        labels = list(csv.DictReader(f))
    assert len(labels) == len({r["pair_id"] for r in labels}) == 2637
    assert {r["strict_conflict"] for r in labels} <= {"yes", "no", "pending"}
    s = json.loads((tmp_path / "real" / "STRICT_BY_RULE_SUMMARY.json").read_text(encoding="utf-8"))
    assert s["overall"]["sentence_pairs"]["n"] == 1692
    assert {g: s["by_group"][g]["pair_ids"]["n"] for g in "ABCP"} == {
        g: sum(int(r["pair_ids"]) for r in relation_rows if r["group"] == g) for g in "ABCP"}

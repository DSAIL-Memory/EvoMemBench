"""Two-annotator validation — sample, page and scoring against hand-computed values.

Everything is synthetic and written into ``tmp_path``.
"""
from __future__ import annotations

import csv
import json
import pathlib
import re
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from hnav.labeling import audit_human_pilot as pilot  # noqa: E402
from hnav.labeling import audit_validation as av  # noqa: E402
from hnav.labeling.agreement_stats import wilson  # noqa: E402

GOLD_YES = {"core", "update_only_fork"}
JUDGE_YES = {"core", "discovered_unverified"}

# pair_id, tier, text, model update, in_eval_set, cosine
SPEC = [
    ("sh_6k:c0", "core", "Core 0", True, True, 0.97), ("sh_6k:c1", "core", "Core 1", True, True, 0.97),
    ("sh_6k:c2", "core", "Core 2", True, True, 0.97), ("sh_6k:c3", "core", "Core 3", True, True, 0.97),
    ("sh_6k:c4", "core", "Core 4", False, True, 0.97),             # model differs: a disputed row
    ("sh_6k:c5", "core", "Core 5", True, True, 0.97),              # same text under another tier:
    ("sh_32k:c5", "update_only_fork", "Core 5", True, True, 0.97),  # not eligible anywhere
    ("sh_6k:n0", "negative", "Neg 0", False, True, 0.95), ("sh_6k:n1", "negative", "Neg 1", False, True, 0.96),
    ("sh_6k:n2", "negative", "Neg 2", False, True, 0.90),          # below the cosine floor
    ("sh_6k:n3", "negative", "Neg 3", False, False, 0.97),         # outside the evaluation set
    ("sh_6k:n4", "negative", "Neg 4", False, True, 0.95),          # labelled in the pilot
    ("sh_6k:f0", "update_only_fork", "Fork 0", True, True, 0.96),
    ("sh_6k:f1", "update_only_fork", "Fork 1", True, True, 0.96),
    ("sh_6k:f2", "update_only_fork", "Fork 2", False, True, 0.96),  # disputed
    ("sh_6k:q0", "discovered_unverified", "Quar 0", False, False, 0.93),
    ("sh_6k:q1", "discovered_unverified", "Quar 1", True, False, 0.93),   # disputed
]
DISPUTED = {"D000": "sh_6k:c4", "D001": "sh_6k:f2", "D002": "sh_6k:q1"}
STAGE4 = {"D000": "no", "D001": "no", "D002": "yes"}               # with the model on all three
EXTRA = [{"id": "new:1", "fact_a": "Tessa Brand lives in Ardel.", "fact_b": "Tessa Brand lives in Morn.",
          "constructed_update": True, "constructed_strict": True},
         {"id": "new:2", "fact_a": "Tessa Brand lives in Ardel.", "fact_b": "Ole Venn lives in Ardel.",
          "constructed_update": False, "constructed_strict": False}]
RUBRIC = "Approved instructions.\n"


@pytest.fixture()
def world(tmp_path):
    gold = [{"pair_id": pid, "subset": pid.split(":")[0], "tier": tier, "in_eval_set": ev,
             "gold_update": tier in GOLD_YES, "gold_strict": tier == "core", "cosine_similarity": cos,
             "fact_a": f"{text} has value <alpha>.", "fact_b": f"{text} has value beta.",
             "judge": {"update_conflict": tier in JUDGE_YES, "strict_conflict": tier == "core"},
             "parser": {"same_key": tier in GOLD_YES}}
            for pid, tier, text, _, ev, cos in SPEC]
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "gold.jsonl").write_text("\n".join(json.dumps(g) for g in gold) + "\n", encoding="utf-8")
    with open(tmp_path / "model.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["review_id", "pair_id", "update_conflict", "strict_conflict"])
        for i, (pid, tier, _, upd, _, _) in enumerate(SPEC):
            w.writerow([f"a{i}", pid, "yes" if upd else "no", "yes" if upd and tier == "core" else "no"])
    (tmp_path / "pilot_key.json").write_text(json.dumps({"rows": {"P000": {"pair_id": "sh_6k:n4"}}}),
                                             encoding="utf-8")
    (tmp_path / "review_key.json").write_text(json.dumps({"rows": {
        rid: {"shown_pair_id": pid, "pairs": [{"pair_id": pid}]} for rid, pid in DISPUTED.items()}}),
        encoding="utf-8")
    with open(tmp_path / "review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["review_id", "update_conflict"])
        w.writerows(STAGE4.items())
    (tmp_path / "extra.jsonl").write_text("\n".join(json.dumps(x) for x in EXTRA) + "\n", encoding="utf-8")
    (tmp_path / "rubric.md").write_text(RUBRIC, encoding="utf-8")

    def run(argv, out, kw):
        argv += ["--rubric-en", str(tmp_path / "rubric.md"), "--rubric-tr", str(tmp_path / "rubric.md"),
                 "--out-dir", str(out)]
        for k, v in kw.items():
            argv += [f"--{k.replace('_', '-')}"] + ([] if v is True else [str(v)])
        assert av.main(argv) == 0
        return out

    def build(sub="out", **kw):
        """The main part."""
        return run(["build", "--gold", str(tmp_path / "gold.jsonl"), "--model-labels", str(tmp_path / "model.csv"),
                    "--pilot-key", str(tmp_path / "pilot_key.json"),
                    "--review-key", str(tmp_path / "review_key.json"),
                    "--review-sheet", str(tmp_path / "review.csv")], tmp_path / sub, kw)

    def build_test_set(sub="out", pairs="extra.jsonl", **kw):
        return run(["build-test-set", "--pairs", str(tmp_path / pairs)], tmp_path / sub, kw)

    build.test_set = build_test_set
    return build


def _key(out, name="validation_key.json") -> dict:
    return json.loads((out / name).read_text(encoding="utf-8"))


TS = {"key": "validation_testset_key.json", "sheet": "validation_testset_sheet.csv"}


# ── selection ────────────────────────────────────────────────────────────────

def test_strata_take_only_clean_unseen_agreement_pairs(world):
    key = _key(world())
    assert key["strata"] == {
        "disputed": {"eligible": 3, "requested": 3, "drawn": 3},
        "core": {"eligible": 4, "requested": 40, "drawn": 4},          # c4 disputed, c5 mixed tier
        "lookalike": {"eligible": 2, "requested": 40, "drawn": 2},     # n2 cosine, n3 eval set, n4 seen
        "update_only": {"eligible": 2, "requested": 15, "drawn": 2},   # f2 disputed
        "quarantined": {"eligible": 1, "requested": 15, "drawn": 1}}   # q1 disputed
    rows = key["rows"]
    assert key["part"] == "main"
    assert key["n_rows"] == 12 and sorted(rows) == [f"V{i:03d}" for i in range(12)]
    shown = {v["shown_pair_id"]: v for v in rows.values()}
    assert {p for p, v in shown.items() if v["stratum"] == "core"} == {f"sh_6k:c{i}" for i in range(4)}
    assert {p for p, v in shown.items() if v["stratum"] == "lookalike"} == {"sh_6k:n0", "sh_6k:n1"}
    assert {p for p, v in shown.items() if v["stratum"] == "disputed"} == set(DISPUTED.values())
    assert shown["sh_6k:c4"]["stage4"] == {"review_id": "D000", "update_conflict": False}
    assert shown["sh_6k:q1"]["sources"] == {
        "gold_update": False, "gold_strict": False, "judge_update": True, "judge_strict": False,
        "parser_same_key": False, "model_update": True, "model_strict_first_guideline": False}
    assert "sh_6k:c5" not in shown and "sh_32k:c5" not in shown and "sh_6k:n4" not in shown


def test_quotas_seed_and_dry_run(world, tmp_path):
    assert _key(world("a")) == _key(world("b"))
    picks = {tuple(sorted(v["shown_pair_id"] for v in _key(world(f"s{s}", seed=s))["rows"].values()))
             for s in range(4)}
    assert len(picks) == 1                                  # every stratum is taken whole here
    orders = {tuple(_key(world(f"o{s}", seed=s))["rows"][f"V{i:03d}"]["shown_pair_id"] for i in range(12))
              for s in range(4)}
    assert len(orders) > 1
    out = world("dry", dry_run=True)
    assert not out.exists()
    gold = [json.loads(l) for l in (tmp_path / "gold.jsonl").read_text(encoding="utf-8").splitlines()]
    model = av.read_model(tmp_path / "model.csv")
    rows, drawn = av.select(gold, model, {}, set(), quotas={"core": 2, "lookalike": 1})
    # with no stage 4 key c4 is still out: the model differs from the released label on it
    assert drawn["core"] == {"eligible": 4, "requested": 2, "drawn": 2}
    assert drawn["lookalike"] == {"eligible": 3, "requested": 1, "drawn": 1}   # n4 is unseen now
    assert drawn["update_only"]["drawn"] == 0 and len(rows) == 3


def test_a_later_round_repeats_no_pair_and_can_drop_the_disputed_ones(world, tmp_path):
    first = world("r1", quota="core=2")
    k1 = _key(first)
    shown1 = {v["shown_pair_id"] for v in k1["rows"].values()}
    core1 = {v["shown_pair_id"] for v in k1["rows"].values() if v["stratum"] == "core"}
    assert len(core1) == 2 and k1["strata"]["core"] == {"eligible": 4, "requested": 2, "drawn": 2}

    second = world("r2", seed=7, exclude_key=first / "validation_key.json", no_disputed=True)
    k2 = _key(second)
    shown2 = {v["shown_pair_id"] for v in k2["rows"].values()}
    assert not shown1 & shown2                              # nothing shown before comes back
    assert "disputed" not in {v["stratum"] for v in k2["rows"].values()}
    assert k2["strata"]["disputed"] == {"eligible": 0, "requested": 0, "drawn": 0}
    # the two core pairs left over, and nothing else: every other stratum was exhausted in round 1
    assert {v["shown_pair_id"] for v in k2["rows"].values()} == {f"sh_6k:c{i}" for i in range(4)} - core1
    assert set(DISPUTED.values()).isdisjoint(shown2)        # disputed pairs do not leak into a stratum
    assert k2["build_id"] != k1["build_id"]

    with pytest.raises(SystemExit):
        world("bad", quota="nonsense=3")


# ── page ─────────────────────────────────────────────────────────────────────

def test_page_asks_two_questions_and_records_time(world):
    out = world(lang="tr")
    key = _key(out)
    with open(out / "validation_sheet.csv", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["review_id", "subset", "fact_a", "fact_b", "update_conflict",
                                     "strict_conflict", "notes", "seconds", "answered_at"]
        assert {r["review_id"] for r in reader} == set(key["rows"])
    page = (out / "validation_label.html").read_text(encoding="utf-8")
    data = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>',
                                page, re.S).group(1))
    assert data["label_cols"] == ["update_conflict", "strict_conflict"] and data["sheet_cols"] == av.COLS
    assert data["build_id"] == key["build_id"] and data["lang"] == "tr"
    assert all(set(r) == {"review_id", "subset", "fact_a", "fact_b"} for r in data["rows"])
    assert set(data["i18n"]["en"]["short"]) == set(data["i18n"]["tr"]["short"]) == set(av.LABELS)
    assert data["i18n"]["en"]["rubric"] == RUBRIC
    for lang, word in (("en", "Unsure"), ("tr", "Emin değilim")):
        assert data["i18n"][lang]["unsure"] == word
        assert word.lower() in data["i18n"][lang]["sub"].lower()
        assert word.lower() in data["i18n"][lang]["short"]["strict_conflict"].lower()
    assert "yes/no/unsure" in data["i18n"]["tr"]["sub"]
    for piece in ('["unsure", "u", L().unsure]', 'a[c] === "unsure"; });',
                  'if (o[0] === "unsure") { a.strict_conflict = "unsure"; }',
                  'else if (a[c] === "unsure") { delete a.strict_conflict; }',
                  'if (c === "strict_conflict" && a.update_conflict === "unsure") { b.disabled = true; }'):
        assert piece in page
    assert "unsure" not in pilot.PAGE_TEMPLATE            # the pilot page keeps its two answers
    for piece in ("function tick()", "stamp(r.review_id);", 'c === "seconds"', 'c === "answered_at"',
                  "function go(i) { tick();", '"validation_sheet.filled.csv"', "visibilitychange"):
        assert piece in page
    assert "tick()" not in pilot.PAGE_TEMPLATE and "__STEM__" not in page
    sheet_text = (out / "validation_sheet.csv").read_text(encoding="utf-8")
    blind = page.replace(json.dumps(data["i18n"], ensure_ascii=False).replace("<", "\\u003c"), "")
    for leak in ("sh_6k:", "sh_32k:", "update_only", "quarantined", "lookalike", "disputed",
                 "gold_update", "model_update", "judge", "D000", "constructed"):
        assert leak not in blind and leak not in sheet_text


def test_a_draft_rubric_or_a_drifted_template_stops_the_build(world, tmp_path, monkeypatch):
    (tmp_path / "rubric.md").write_text("DRAFT instructions.\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="still contains 'DRAFT'"):
        world("draft")
    (tmp_path / "rubric.md").write_text("Same attribute [R1] to confirm.\n", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"still contains '\[R'"):
        world("open")
    monkeypatch.setattr(av, "PAGE_TEMPLATE", pilot.PAGE_TEMPLATE.replace("function go(i)", "function goto(i)"))
    with pytest.raises(SystemExit, match="no longer contains exactly one"):
        av.page_template()


# ── scoring ──────────────────────────────────────────────────────────────────

def _fill(out, name, update_of, strict_of, seconds=lambda p: 10.0, done=lambda p: "2026-12-01T10:00:00Z",
          key="validation_key.json", sheet="validation_sheet.csv"):
    key = _key(out, key)["rows"]
    with open(out / sheet, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        k = key[r["review_id"]]
        r["update_conflict"] = _cell(update_of(k))
        r["strict_conflict"] = _cell(strict_of(k))
        r["seconds"] = "" if seconds(k["shown_pair_id"]) is None else seconds(k["shown_pair_id"])
        r["answered_at"] = done(k["shown_pair_id"])
    av.write_sheet(out / name, rows)
    return out / name


def _cell(v):
    return "unsure" if v is None else "yes" if v else "no"


def _truth(k):
    s = k["sources"]
    return s["constructed_update"] if "constructed_update" in s else s["gold_update"]


def _kappa(x, y):
    n = len(x)
    po = sum(a == b for a, b in zip(x, y)) / n
    pe = (sum(x) / n) * (sum(y) / n) + (1 - sum(x) / n) * (1 - sum(y) / n)
    return (po - pe) / (1 - pe)


def test_score_matches_hand_computed_values(world):
    """Both parts scored together: 12 main rows and the 2 test-set rows."""
    out = world()
    world.test_set()
    key = {**_key(out)["rows"], **_key(out, TS["key"])["rows"]}
    assert len(key) == 14
    rid = {v["shown_pair_id"]: r for r, v in key.items()}
    # A: the agreed label everywhere except c0 and n0; with the model on all three disputed rows
    a_flip = {"sh_6k:c0", "sh_6k:n0"}
    a_upd = lambda k: (k["sources"]["model_update"] if k["stratum"] == "disputed"
                       else _truth(k) != (k["shown_pair_id"] in a_flip))
    # B: the agreed label except c0; with the model on c4 and f2, with the released label on q1
    b_upd = lambda k: ((k["sources"]["gold_update"] if k["shown_pair_id"] == "sh_6k:q1"
                        else k["sources"]["model_update"]) if k["stratum"] == "disputed"
                       else _truth(k) != (k["shown_pair_id"] == "sh_6k:c0"))
    a = _fill(out, "a.csv", a_upd, lambda k: a_upd(k) and k["stratum"] == "core",
              seconds=lambda p: 2.0 if p == "sh_6k:c1" else None if p == "sh_6k:c2" else 10.0,
              done=lambda p: "" if p == "sh_6k:c3" else "2026-12-01T10:00:00Z")
    b = _fill(out, "b.csv", b_upd, lambda k: k["shown_pair_id"] == "sh_6k:n0")   # strict without update
    ta = _fill(out, "ta.csv", a_upd, lambda k: False, **TS)
    tb = _fill(out, "tb.csv", b_upd, lambda k: False, **TS)
    assert av.main(["score", "--key", str(out / "validation_key.json"), "--sheet-a", str(a),
                    "--sheet-b", str(b), "--test-key", str(out / TS["key"]), "--test-sheet-a", str(ta),
                    "--test-sheet-b", str(tb), "--out-json", str(out / "S.json"),
                    "--out-md", str(out / "S.md")]) == 0
    rep = json.loads((out / "S.json").read_text(encoding="utf-8"))
    assert (rep["n_rows"], rep["annotators"]) == (14, 2)
    assert rep["scored"] == "both" and "build_id" not in rep
    assert rep["parts"] == {"main": {"build_id": _key(out)["build_id"], "n_rows": 12},
                            "test_set": {"build_id": _key(out, TS["key"])["build_id"], "n_rows": 2}}
    assert rep["by_stratum_n"]["test_set"] == 2 and rep["human_human"]["test_set"]["update_conflict"]["n"] == 2
    A, B = rep["annotator"]["A"], rep["annotator"]["B"]

    # agreement strata: 4 core + 2 lookalike + 2 update-only + 1 quarantined = 9 rows
    assert A["agreement_strata"]["contradicts_agreed_label"] == sorted([rid["sh_6k:c0"], rid["sh_6k:n0"]])
    assert A["agreement_strata"]["error_rate"]["wilson95"] == pytest.approx(list(wilson(2, 9)))
    assert B["agreement_strata"]["contradicts_agreed_label"] == [rid["sh_6k:c0"]]
    assert rep["both_annotators"]["agreement_strata_both_contradict"]["review_ids"] == [rid["sh_6k:c0"]]
    assert rep["both_annotators"]["agreement_strata_both_contradict"]["error_rate"]["n"] == 9

    full = {"n": 3, "n_used": 3, "n_excluded_unsure": 0}
    assert A["disputed"] == {**full, "sides_with_released_label": 0, "sides_with_model": 3}
    assert B["disputed"] == {**full, "sides_with_released_label": 1, "sides_with_model": 2}
    assert rep["both_annotators"]["disputed"] == {**full, "annotators_agree": 2,
                                                  "sides_with_released_label": 0, "sides_with_model": 2}

    # A against the released label: 9 agreement rows minus 2, plus 0 of 3 disputed = 7 of 12
    src = A["against_sources"]
    assert (src["update_conflict vs gold_update"]["n"], src["update_conflict vs gold_update"]["k"]) == (12, 7)
    assert (src["update_conflict vs model_update"]["n"], src["update_conflict vs model_update"]["k"]) == (12, 10)
    assert (src["update_conflict vs constructed_update"]["n"],
            src["update_conflict vs constructed_update"]["k"]) == (2, 2)
    assert B["strict_without_update"] == [rid["sh_6k:n0"]] and A["strict_without_update"] == []

    ids = sorted(key)
    sa, sb = {**av.read_sheet(a), **av.read_sheet(ta)}, {**av.read_sheet(b), **av.read_sheet(tb)}
    x, y = [sa[r]["update_conflict"] for r in ids], [sb[r]["update_conflict"] for r in ids]
    assert sum(u != v for u, v in zip(x, y)) == 2          # n0 and q1
    hh = rep["human_human"]["all"]["update_conflict"]
    assert hh["agreement"] == pytest.approx(12 / 14) and hh["kappa"] == pytest.approx(_kappa(x, y))
    assert rep["human_human"]["disputed"]["update_conflict"]["agreement"] == pytest.approx(2 / 3)

    t = A["timing"]                                         # 13 timed rows: twelve at 10 s, one at 2 s
    assert (t["rows_with_time"], t["median_seconds"], t["rows_under_3_seconds"]) == (13, 10.0, 1)
    assert t["total_minutes"] == pytest.approx(round(122 / 60, 1))
    assert t["rows_without_completion_time"] == 1
    md = (out / "S.md").read_text(encoding="utf-8")
    assert "| all | update_conflict | 14 | 14 | 0 |" in md and "## Annotator B" in md
    assert "- parts scored: main (12 pairs, build " in md and "; test set (2 pairs, build " in md

    # no unsure answer anywhere: every figure rests on all of its rows, as before the third answer
    assert rep["unsure"]["review_ids"] == []
    for c in av.LABELS:
        assert rep["human_label"][c]["none_because_unsure"] == []
        for name in "AB":
            u = rep["unsure"]["by_field"][c]["by_annotator"][name]
            assert u["n"] == 0 and set(u["by_stratum"].values()) == {0} and u["review_ids"] == []
        for group, n in [("all", 14)] + list(rep["by_stratum_n"].items()):
            h = rep["human_human"][group][c]
            assert (h["n"], h["n_used"], h["n_excluded_unsure"]) == (n, n, 0)
            assert h["unsure"] == {"A_only": 0, "B_only": 0, "both": 0}
    xs, ys = [sa[r]["strict_conflict"] for r in ids], [sb[r]["strict_conflict"] for r in ids]
    assert rep["human_human"]["all"]["strict_conflict"]["kappa"] == pytest.approx(_kappa(xs, ys))
    assert all(s["n_excluded_unsure"] == 0 for a in (A, B) for s in a["against_sources"].values())
    assert (A["update_unsure"], A["strict_unsure"], B["update_unsure"], B["strict_unsure"]) == (0, 0, 0, 0)
    assert A["agreement_strata"]["n"] == A["agreement_strata"]["n_used"] == 9


def test_one_sheet_scores_alone_and_bad_sheets_are_rejected(world):
    out = world()
    key = _key(out)["rows"]
    a = _fill(out, "a.csv", _truth, lambda k: False)
    rep = av.score_sheets(key, av.read_sheet(a))
    assert rep["annotators"] == 1 and "human_human" not in rep and rep["n_rows"] == 12
    with pytest.raises(SystemExit, match="expected yes/no"):
        av.read_sheet(out / "validation_sheet.csv")
    bad = _fill(out, "bad.csv", _truth, lambda k: False, seconds=lambda p: "soon")
    with pytest.raises(SystemExit, match="not a number"):
        av.read_sheet(bad)
    sheet = av.read_sheet(a)
    sheet["X1"] = sheet.pop("V000")
    with pytest.raises(SystemExit, match="review_ids differ"):
        av.score_sheets(key, sheet)


# ── the third answer ─────────────────────────────────────────────────────────

def test_reader_takes_unsure_and_nothing_else(world):
    out = world()
    ok = _fill(out, "u.csv", lambda k: None if k["stratum"] == "core" else _truth(k),
               lambda k: None if k["stratum"] in ("core", "lookalike") else False)
    sheet = av.read_sheet(ok)
    key = _key(out)["rows"]
    assert {key[r]["stratum"] for r, v in sheet.items() if v["update_conflict"] is None} == {"core"}
    assert {key[r]["stratum"] for r, v in sheet.items() if v["strict_conflict"] is None} == {"core", "lookalike"}
    assert all(v["update_conflict"] in (True, False) for r, v in sheet.items() if key[r]["stratum"] != "core")
    text = ok.read_text(encoding="utf-8")
    for bad in ("maybe", "", "n/a", "unsure?", "emin değilim"):
        (out / "bad.csv").write_text(text.replace(",unsure,unsure,", f",unsure,{bad},", 1), encoding="utf-8")
        with pytest.raises(SystemExit, match=r"strict_conflict: expected yes/no/unsure"):
            av.read_sheet(out / "bad.csv")
    # strict_conflict is not asked of a pair whose update_conflict is unsure
    for given in ("yes", "no"):
        (out / "bad.csv").write_text(text.replace(",unsure,unsure,", f",unsure,{given},", 1), encoding="utf-8")
        with pytest.raises(SystemExit, match="update_conflict is unsure, so strict_conflict is not asked"):
            av.read_sheet(out / "bad.csv")
    (out / "caps.csv").write_text(text.replace(",unsure,unsure,", ", Unsure ,UNSURE,", 1), encoding="utf-8")
    assert av.read_sheet(out / "caps.csv") == sheet


def _raw(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {r["review_id"]: r for r in csv.DictReader(f)}


def test_unsure_rows_leave_every_figure_and_are_counted(world):
    out = world()                              # 3 disputed, 4 core, 2 lookalike, 2 update-only, 1 quarantined
    key = _key(out)["rows"]
    rid = {v["shown_pair_id"]: r for r, v in key.items()}
    model_or_truth = lambda k: k["sources"]["model_update"] if k["stratum"] == "disputed" else _truth(k)
    # A: unsure about update on c0 and n0 (strict is then not asked), about strict alone on c1
    a_upd = lambda k: None if k["shown_pair_id"] in ("sh_6k:c0", "sh_6k:n0") else model_or_truth(k)
    a_str = lambda k: (None if a_upd(k) is None or k["shown_pair_id"] == "sh_6k:c1"
                       else a_upd(k) and k["stratum"] == "core")
    # B: unsure about update on n0 and f0; says no on c2 against every source
    b_upd = lambda k: (None if k["shown_pair_id"] in ("sh_6k:n0", "sh_6k:f0")
                       else False if k["shown_pair_id"] == "sh_6k:c2" else model_or_truth(k))
    b_str = lambda k: None if b_upd(k) is None else bool(b_upd(k)) and k["shown_pair_id"] != "sh_6k:c3"
    a, b = _fill(out, "a.csv", a_upd, a_str), _fill(out, "b.csv", b_upd, b_str)
    assert av.main(["score", "--key", str(out / "validation_key.json"), "--sheet-a", str(a),
                    "--sheet-b", str(b), "--out-json", str(out / "S.json"),
                    "--out-md", str(out / "S.md")]) == 0
    rep = json.loads((out / "S.json").read_text(encoding="utf-8"))

    # the independent computation: read the two files as text, drop a row if either cell is "unsure"
    ra, rb = _raw(a), _raw(b)
    for c, n_left in (("update_conflict", 9), ("strict_conflict", 8)):
        for group in ["all"] + sorted(set(v["stratum"] for v in key.values())):
            rows = [r for r in sorted(key) if group in ("all", key[r]["stratum"])]
            kept = [r for r in rows if "unsure" not in (ra[r][c], rb[r][c])]
            x, y = [ra[r][c] == "yes" for r in kept], [rb[r][c] == "yes" for r in kept]
            h = rep["human_human"][group][c]
            assert (h["n"], h["n_used"], h["n_excluded_unsure"]) == (len(rows), len(kept), len(rows) - len(kept))
            assert sum(h["table_A_B"].values()) == len(kept)
            if kept:
                assert h["agreement"] == pytest.approx(sum(u == v for u, v in zip(x, y)) / len(kept))
            px, py = (sum(x) / len(x), sum(y) / len(y)) if kept else (0, 0)
            if len(kept) >= 2 and px * py + (1 - px) * (1 - py) < 1:
                assert h["kappa"] == pytest.approx(_kappa(x, y))
            else:
                assert h["kappa"] is None
            if group == "all":
                assert len(kept) == n_left and h["kappa"] is not None
    # read off by hand: update loses c0 (A), n0 (both), f0 (B); of the 9 left only c2 differs
    hu = rep["human_human"]["all"]["update_conflict"]
    assert hu["unsure"] == {"A_only": 1, "B_only": 1, "both": 1}
    assert hu["agreement"] == pytest.approx(8 / 9)
    assert hu["table_A_B"] == {"TT": 4, "TF": 1, "FT": 0, "FF": 4}
    assert hu["kappa"] == pytest.approx((8 / 9 - (5 / 9 * 4 / 9 + 4 / 9 * 5 / 9)) / (1 - (5 / 9 * 4 / 9 + 4 / 9 * 5 / 9)))
    assert rep["human_human"]["all"]["strict_conflict"]["unsure"] == {"A_only": 2, "B_only": 1, "both": 1}

    u = rep["unsure"]
    assert u["review_ids"] == sorted(rid[p] for p in ("sh_6k:c0", "sh_6k:c1", "sh_6k:n0", "sh_6k:f0"))
    zero = {"core": 0, "disputed": 0, "lookalike": 0, "quarantined": 0, "update_only": 0}
    per = u["by_field"]["update_conflict"]["by_annotator"]
    assert (per["A"]["n"], per["A"]["by_stratum"]) == (2, {**zero, "core": 1, "lookalike": 1})
    assert (per["B"]["n"], per["B"]["by_stratum"]) == (2, {**zero, "lookalike": 1, "update_only": 1})
    assert per["A"]["review_ids"] == sorted([rid["sh_6k:c0"], rid["sh_6k:n0"]])
    assert u["by_field"]["update_conflict"]["review_ids"] == sorted(rid[p] for p in ("sh_6k:c0", "sh_6k:n0", "sh_6k:f0"))
    per = u["by_field"]["strict_conflict"]["by_annotator"]
    assert (per["A"]["n"], per["A"]["by_stratum"], per["A"]["of_which_update_unsure"]) == (
        3, {**zero, "core": 2, "lookalike": 1}, 2)
    assert (per["B"]["n"], per["B"]["by_stratum"], per["B"]["of_which_update_unsure"]) == (
        2, {**zero, "lookalike": 1, "update_only": 1}, 2)

    # a human label exists only where both answered yes/no
    hl = rep["human_label"]
    assert hl["update_conflict"]["none_because_unsure"] == sorted(rid[p] for p in ("sh_6k:c0", "sh_6k:n0", "sh_6k:f0"))
    assert hl["strict_conflict"]["none_because_unsure"] == u["review_ids"]
    assert hl["update_conflict"]["by_stratum"]["all"] == {"n": 12, "n_used": 9, "n_excluded_unsure": 3, "both_agree": 8}
    assert hl["update_conflict"]["by_stratum"]["lookalike"] == {"n": 2, "n_used": 1, "n_excluded_unsure": 1, "both_agree": 1}
    assert hl["strict_conflict"]["by_stratum"]["core"] == {"n": 4, "n_used": 2, "n_excluded_unsure": 2, "both_agree": 0}

    # each annotator against the machine sources and the agreed label: own yes/no answers only
    A, B = rep["annotator"]["A"], rep["annotator"]["B"]
    g = A["against_sources"]["update_conflict vs gold_update"]       # 7 agreement rows right, 0 of 3 disputed
    assert (g["n"], g["k"], g["n_excluded_unsure"]) == (10, 7, 2)
    g = A["against_sources"]["strict_conflict vs gold_strict"]       # wrong only on c4: core, A says no
    assert (g["n"], g["k"], g["n_excluded_unsure"]) == (9, 8, 3)
    g = B["against_sources"]["update_conflict vs model_update"]      # everything but c2
    assert (g["n"], g["k"], g["n_excluded_unsure"]) == (10, 9, 2)
    assert A["agreement_strata"] == {"n": 9, "n_used": 7, "n_excluded_unsure": 2, "contradicts_agreed_label": [],
                                     "error_rate": {"n": 7, "k": 0, "rate": 0.0, "wilson95": pytest.approx(list(wilson(0, 7)))}}
    assert B["agreement_strata"]["contradicts_agreed_label"] == [rid["sh_6k:c2"]]
    assert B["agreement_strata"]["error_rate"]["n"] == 7
    assert (A["update_unsure"], A["strict_unsure"], A["update_yes"], A["strict_yes"]) == (2, 3, 6, 2)   # yes: c1 c2 c3, f0 f1, q1
    both = rep["both_annotators"]["agreement_strata_both_contradict"]
    assert (both["n"], both["n_used"], both["n_excluded_unsure"], both["review_ids"]) == (9, 6, 3, [])
    assert A["disputed"] == {"n": 3, "n_used": 3, "n_excluded_unsure": 0,
                             "sides_with_released_label": 0, "sides_with_model": 3}

    md = (out / "S.md").read_text(encoding="utf-8")
    assert "| all | update_conflict | 12 | 9 | 3 |" in md and "| all | strict_conflict | 12 | 8 | 4 |" in md
    assert "| A | strict_conflict | 3 | 2 | 0 | 1 | 0 | 0 |" in md       # core, disputed, lookalike, ...
    assert "Human label on update_conflict: possible on 9 of 12 pairs (3 have none" in md
    assert f"({len(u['review_ids'])}): {', '.join(u['review_ids'])}." in md
    assert "| update_conflict vs gold_update | 10 | 7 |" in md

    # one sheet alone: unsure counted, nothing claimed about a human label
    solo = av.score_sheets(key, av.read_sheet(a))
    assert "human_label" not in solo and solo["unsure"]["review_ids"] == sorted(
        rid[p] for p in ("sh_6k:c0", "sh_6k:c1", "sh_6k:n0"))
    # an unsure answer on a disputed row leaves that row out of the count of sides
    c = _fill(out, "c.csv", lambda k: None if k["shown_pair_id"] == "sh_6k:q1" else model_or_truth(k),
              lambda k: None if k["shown_pair_id"] == "sh_6k:q1" else False)
    r3 = av.score_sheets(key, av.read_sheet(c), av.read_sheet(b))
    assert r3["annotator"]["A"]["disputed"] == {"n": 3, "n_used": 2, "n_excluded_unsure": 1,
                                                "sides_with_released_label": 0, "sides_with_model": 2}
    assert r3["both_annotators"]["disputed"] == {"n": 3, "n_used": 2, "n_excluded_unsure": 1, "annotators_agree": 2,
                                                 "sides_with_released_label": 0, "sides_with_model": 2}


# ── the test set has a sheet of its own ──────────────────────────────────────

MAIN_FILES = ("validation_key.json", "validation_sheet.csv", "validation_label.html")
TS_FILES = ("validation_testset_key.json", "validation_testset_sheet.csv", "validation_testset_label.html")


def test_the_main_part_is_untouched_by_a_test_set_build(world, tmp_path):
    out = world()
    before = {n: (out / n).read_bytes() for n in MAIN_FILES}
    assert sorted(p.name for p in out.iterdir()) == sorted(MAIN_FILES)
    a = _fill(out, "a.csv", _truth, lambda k: False)             # filled before the test set exists
    argv = ["score", "--key", str(out / "validation_key.json"), "--sheet-a", str(a)]
    assert av.main(argv + ["--out-json", str(out / "S1.json"), "--out-md", str(out / "S1.md")]) == 0

    assert world.test_set(lang="tr") == out
    assert {n: (out / n).read_bytes() for n in MAIN_FILES} == before
    assert sorted(p.name for p in out.iterdir() if p.name in MAIN_FILES + TS_FILES) == sorted(MAIN_FILES + TS_FILES)
    world()                                                        # and a rebuild gives the same bytes again
    assert {n: (out / n).read_bytes() for n in MAIN_FILES} == before
    # the sheet filled against the main key scores exactly as it did
    assert av.main(argv + ["--out-json", str(out / "S2.json"), "--out-md", str(out / "S2.md")]) == 0
    assert (out / "S2.json").read_bytes() == (out / "S1.json").read_bytes()
    assert (out / "S2.md").read_bytes() == (out / "S1.md").read_bytes()
    rep = json.loads((out / "S2.json").read_text(encoding="utf-8"))
    assert rep["scored"] == "main" and rep["build_id"] == _key(out)["build_id"] and rep["n_rows"] == 12

    key = _key(out, TS["key"])
    assert key["part"] == "test_set" and key["n_rows"] == 2 and sorted(key["rows"]) == ["T000", "T001"]
    assert key["strata"] == {"test_set": {"eligible": 2, "requested": 2, "drawn": 2}}
    assert key["build_id"] != _key(out)["build_id"]
    shown = {v["shown_pair_id"]: v for v in key["rows"].values()}
    assert shown["new:1"] == {"stratum": "test_set", "shown_pair_id": "new:1", "pair_ids": ["new:1"],
                              "sources": {"constructed_update": True, "constructed_strict": True},
                              "stage4": None}
    with open(out / TS["sheet"], newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == av.COLS
        rows = list(reader)
    assert {r["review_id"] for r in rows} == {"T000", "T001"}
    assert {r["fact_a"] for r in rows} == {"Tessa Brand lives in Ardel."}
    page = (out / "validation_testset_label.html").read_text(encoding="utf-8")
    data = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>',
                                page, re.S).group(1))
    main_page = (out / "validation_label.html").read_text(encoding="utf-8")
    main_data = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>',
                                     main_page, re.S).group(1))
    assert data["build_id"] == key["build_id"] and data["lang"] == "tr"
    assert [r["review_id"] for r in data["rows"]] == ["T000", "T001"]
    assert data["label_cols"] == av.LABELS and data["sheet_cols"] == av.COLS
    assert data["i18n"] == main_data["i18n"]                      # same rubric, questions, answers, languages
    assert '"validation_testset_sheet.filled.csv"' in page and '"validation_sheet.filled.csv"' not in page
    assert page.replace("validation_testset_sheet", "validation_sheet").replace(
        json.dumps(data, ensure_ascii=False).replace("<", "\\u003c"), "") == main_page.replace(
        json.dumps(main_data, ensure_ascii=False).replace("<", "\\u003c"), "")   # same page code, timing included
    blind = page.replace(json.dumps(data["i18n"], ensure_ascii=False).replace("<", "\\u003c"), "")
    for leak in ("new:1", "new:2", "constructed", "test_set"):
        assert leak not in blind and leak not in (out / TS["sheet"]).read_text(encoding="utf-8")


def test_test_set_build_checks_its_input_and_the_rubric(world, tmp_path):
    out = world.test_set("dry", dry_run=True)
    assert not out.exists()
    orders = {tuple(_key(world.test_set(f"t{s}", seed=s), TS["key"])["rows"]["T000"]["shown_pair_id"]
                    for _ in range(1)) for s in range(8)}
    assert len(orders) == 2                                        # the order depends on the seed alone
    assert _key(world.test_set("r1"), TS["key"]) == _key(world.test_set("r2"), TS["key"])
    bad = {"dup_id": [EXTRA[0], {**EXTRA[1], "id": "new:1"}],
           "dup_text": [EXTRA[0], {**EXTRA[0], "id": "new:9"}],
           "no_label": [{k: v for k, v in EXTRA[0].items() if k != "constructed_update"}],
           "word_label": [{**EXTRA[0], "constructed_update": "yes"}],
           "no_text": [{**EXTRA[0], "fact_b": " "}]}
    for name, match in (("dup_id", "occurs twice"), ("dup_text", "occurs twice"),
                        ("no_label", "'constructed_update' must be true or false"),
                        ("word_label", "'constructed_update' must be true or false"),
                        ("no_text", "'fact_b' is missing or empty")):
        (tmp_path / f"{name}.jsonl").write_text("\n".join(json.dumps(x) for x in bad[name]) + "\n", encoding="utf-8")
        with pytest.raises(SystemExit, match=match):
            world.test_set(name, pairs=f"{name}.jsonl")
        assert not (tmp_path / name).exists()
    (tmp_path / "rubric.md").write_text("DRAFT instructions.\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="still contains 'DRAFT'"):
        world.test_set("draft")
    with pytest.raises(SystemExit):                                # the merged build is gone
        av.main(["build", "--extra", str(tmp_path / "extra.jsonl"), "--dry-run"])


def test_test_set_part_scores_alone_and_parts_do_not_mix(world, tmp_path, monkeypatch):
    out = world()
    world.test_set()
    key = _key(out, TS["key"])["rows"]
    rid = {v["shown_pair_id"]: r for r, v in key.items()}
    # A follows the construction; B calls both pairs an update conflict and is unsure about strict on new:2
    ta = _fill(out, "ta.csv", _truth, lambda k: k["sources"]["constructed_strict"], **TS)
    tb = _fill(out, "tb.csv", lambda k: True, lambda k: None if k["shown_pair_id"] == "new:2" else True, **TS)
    monkeypatch.setattr(av, "OUT", tmp_path / "defaults")          # default summary names, kept out of the repo
    (tmp_path / "defaults").mkdir()
    assert av.main(["score", "--test-key", str(out / TS["key"]), "--test-sheet-a", str(ta),
                    "--test-sheet-b", str(tb)]) == 0
    assert sorted(p.name for p in (tmp_path / "defaults").iterdir()) == [
        "VALIDATION_TESTSET_SUMMARY.json", "VALIDATION_TESTSET_SUMMARY.md"]
    rep = json.loads((tmp_path / "defaults" / "VALIDATION_TESTSET_SUMMARY.json").read_text(encoding="utf-8"))
    assert rep["scored"] == "test_set" and rep["build_id"] == _key(out, TS["key"])["build_id"]
    assert (rep["n_rows"], rep["by_stratum_n"]) == (2, {"test_set": 2})
    A, B = rep["annotator"]["A"], rep["annotator"]["B"]
    assert A["against_sources"] == {
        "update_conflict vs constructed_update": {"n": 2, "k": 2, "rate": 1.0, "n_excluded_unsure": 0,
                                                  "wilson95": pytest.approx(list(wilson(2, 2)))},
        "strict_conflict vs constructed_strict": {"n": 2, "k": 2, "rate": 1.0, "n_excluded_unsure": 0,
                                                  "wilson95": pytest.approx(list(wilson(2, 2)))}}
    g = B["against_sources"]["update_conflict vs constructed_update"]
    assert (g["n"], g["k"]) == (2, 1)
    g = B["against_sources"]["strict_conflict vs constructed_strict"]
    assert (g["n"], g["k"], g["n_excluded_unsure"]) == (1, 1, 1)
    # no agreement or disputed stratum here: empty denominators, no rate
    assert A["agreement_strata"]["error_rate"] == {"n": 0, "k": 0, "rate": None, "wilson95": None}
    assert A["disputed"]["n"] == 0
    hu = rep["human_human"]["all"]["update_conflict"]
    assert (hu["n_used"], hu["agreement"], hu["kappa"]) == (2, 0.5, 0.0)   # B constant: chance agreement is 0.5 too
    assert rep["human_human"]["all"]["strict_conflict"]["n_used"] == 1
    assert rep["unsure"]["review_ids"] == [rid["new:2"]]

    # the default names of the other two cases
    a = _fill(out, "a.csv", _truth, lambda k: False)
    b = _fill(out, "b.csv", _truth, lambda k: False)
    main = ["--key", str(out / "validation_key.json"), "--sheet-a", str(a), "--sheet-b", str(b)]
    test = ["--test-key", str(out / TS["key"]), "--test-sheet-a", str(ta), "--test-sheet-b", str(tb)]
    assert av.main(["score", *main]) == 0 and av.main(["score", *main, *test]) == 0
    assert sorted(p.name for p in (tmp_path / "defaults").iterdir()) == sorted(
        f"VALIDATION{mid}_SUMMARY.{ext}" for mid in ("", "_TESTSET", "_COMBINED") for ext in ("json", "md"))
    both = json.loads((tmp_path / "defaults" / "VALIDATION_COMBINED_SUMMARY.json").read_text(encoding="utf-8"))
    alone = json.loads((tmp_path / "defaults" / "VALIDATION_SUMMARY.json").read_text(encoding="utf-8"))
    # per stratum the combined report repeats each part's own figures
    assert both["human_human"]["test_set"] == rep["human_human"]["test_set"]
    for stratum in ("core", "disputed", "lookalike", "quarantined", "update_only"):
        assert both["human_human"][stratum] == alone["human_human"][stratum]
    # overall, against the four files read as text: 14 rows, A and B differ on new:2 only
    cells = {}
    for who, paths in (("A", (a, ta)), ("B", (b, tb))):
        for path in paths:
            for r, row in _raw(path).items():
                cells.setdefault(r, {})[who] = row
    assert len(cells) == 14
    for c in av.LABELS:
        kept = [r for r in sorted(cells) if "unsure" not in (cells[r]["A"][c], cells[r]["B"][c])]
        x, y = [cells[r]["A"][c] == "yes" for r in kept], [cells[r]["B"][c] == "yes" for r in kept]
        h = both["human_human"]["all"][c]
        assert (h["n"], h["n_used"]) == (14, len(kept))
        assert h["agreement"] == pytest.approx(sum(u == v for u, v in zip(x, y)) / len(kept))
        assert h["kappa"] == pytest.approx(_kappa(x, y))
    assert both["human_human"]["all"]["update_conflict"]["n_used"] == 14
    assert both["human_human"]["all"]["update_conflict"]["agreement"] == pytest.approx(13 / 14)
    assert both["human_human"]["all"]["strict_conflict"]["n_used"] == 13
    assert both["annotator"]["A"]["agreement_strata"]["n"] == alone["annotator"]["A"]["agreement_strata"]["n"] == 9

    # what must not pass
    o = ["--out-json", str(out / "x.json"), "--out-md", str(out / "x.md")]
    with pytest.raises(SystemExit, match="do not have the same annotators"):
        av.main(["score", *main, "--test-key", str(out / TS["key"]), "--test-sheet-a", str(ta), *o])
    with pytest.raises(SystemExit, match="test set part, sheet A: review_ids differ"):
        av.main(["score", "--test-key", str(out / TS["key"]), "--test-sheet-a", str(a), *o])
    with pytest.raises(SystemExit, match="main part, sheet A: review_ids differ"):
        av.main(["score", "--key", str(out / "validation_key.json"), "--sheet-a", str(ta), *o])
    with pytest.raises(SystemExit, match="is the key of the test set part, not of the main part"):
        av.main(["score", "--key", str(out / TS["key"]), "--sheet-a", str(ta), *o])
    with pytest.raises(SystemExit, match="a second sheet without a first"):
        av.main(["score", "--sheet-b", str(b), *o])
    with pytest.raises(SystemExit, match="score needs --sheet-a"):
        av.main(["score", *o])
    assert not (out / "x.json").exists()

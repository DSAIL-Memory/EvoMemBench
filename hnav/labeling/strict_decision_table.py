#!/usr/bin/env python3
"""Decision table for ``strict_conflict``: stage 0 of the annotation protocol.  [offline]

``strict_conflict`` is decided by rule, not by labelling pairs one at a time:
the authors say, relation by relation, whether the relation holds one value at
a time, and whether two values of a multi-valued relation that exclude each
other count as a strict conflict. This script prepares the table they fill.

    python hnav/labeling/strict_decision_table.py build [--force]
    python hnav/labeling/strict_decision_table.py apply [--table <filled.csv>] [--dry-run]

``build`` writes ``decision_table.csv`` (one row per relation, an empty
``decision`` column) and ``DECISION_TABLE.md`` (the same rows grouped by the
argument that would make a relation single-valued, with the evidence beside
each). The evidence is: how many update-conflict pairs the relation has, what
the model annotator answered under the first guideline's table, and the
annotator's own earlier answers.

The relations are grouped so that one argument gets one answer. The audit of
23 November found the same argument ("more than one is conceivable") answered
both ways across relations; deciding by group prevents that. A group decision
can be overridden for a single relation, with a reason.

``build`` writes every ``decision`` empty, so it refuses to replace a table in
which a ``decision`` or ``reason`` cell is filled unless ``--force`` is given.

``apply`` turns the filled table into a ``strict_conflict`` label for every
pair id the table covers (the pairs the model annotator calls an update
conflict, enumerated by the same function ``build`` counts with). It refuses a
table that is incomplete or inconsistent and names every offending row. It
judges no pair: a label is ``yes``, ``no`` or ``pending``, each with the rule
that produced it.

    D1          yes/no. Group A gets that answer (rule ``D1``).
    D2          yes/no. If yes, group B is ``yes`` (rule ``D2``).
    D3          must be confirmed (``confirm`` or ``yes``); anything else stops
                the run, because group C would then have no rule.
    D4          yes/no. If no, group C is ``no`` (rule ``D3+D4=no``). If yes,
                group C is ``pending`` (rule ``D3+D4=yes``): those pairs wait for
                a per-pair pass that is not done here.
    D5          ``period`` or ``any``; required when D4 is yes, must be empty
                otherwise (a D5 or D6 row that is not asked may still carry a
                reason, such as "not applicable"). Which pairs fall under ``period`` cannot be told from
                the relation, so all of group C is pending whatever D5 says; the
                answer is carried into the pending list as the scope of the pass.
    D6          yes/no; required when D2 is no and D4 is yes, must be empty
                otherwise (with D2 yes group B is already ``yes``; with D4 no
                there is no per-pair rule to extend). If yes, group B is
                ``pending`` (rule ``D2=no+D6=yes``); if no, ``no``
                (rule ``D2=no+D6=no``). With D2 no and D4 no group B is ``no``
                (rule ``D2``).
    relation    an empty ``decision`` follows the group. A ``decision`` must be
    rows        yes/no. One that differs from what the group gives is an override
                and needs a reason (rule ``override``); one that repeats the
                group's answer changes nothing. A reason without a decision is
                rejected.
    group P     a row ``x / y`` follows the two relations it paraphrases, each
                resolved with its own row's override. If both give the same
                label the row takes it (rule ``P->`` and the rule behind it). If
                they differ, or a side is not a known relation, nothing can be
                derived and the row must carry an explicit yes/no (rule
                ``P:explicit``). An explicit answer against a derivable one is an
                override like any other.

The labels go to ``strict_by_rule_labels.csv``, the pending pairs to
``strict_by_rule_pending.csv``, the counts to ``STRICT_BY_RULE_SUMMARY.{json,md}``.
Neither the model's labels nor the gold dataset are touched.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from collections import Counter

REPO = pathlib.Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hnav.labeling.audit_compare_laya import read_jsonl  # noqa: E402
from hnav.labeling.audit_disagreement_review import text_key  # noqa: E402
from hnav.labeling.audit_human_review import read_sheet  # noqa: E402
from hnav.labeling.audit_strict_review import (  # noqa: E402
    LABEL, PILOT_KEY, PILOT_SHEET, REVIEW_KEY, REVIEW_SHEET, read_model, read_strict_sheet,
    relation_of)

DIR = REPO / "stage0_results" / "conflict_pairs"
GOLD = DIR / "gold_conflict_dataset.jsonl.gz"
MODEL_LABELS = DIR / "model_annotation" / "MODEL_LABELS.csv"
STRICT_KEY = DIR / "strict_review" / "strict_key.json"
STRICT_SHEET = DIR / "strict_review" / "strict_sheet.filled.csv"
OUT = DIR / "strict_review"
TABLE = OUT / "decision_table.csv"
VIEW = OUT / "DECISION_TABLE.md"

# Rows of the 23 November strict sheet that the annotator labelled himself
# (his statement of that day). The other 91 rows were filled by a language
# model and are evidence of nothing.
OWN_STRICT_ROWS = [f"S{i:03d}" for i in range(12)]

COLS = ["relation", "group", "pair_ids", "sentence_pairs", "model_first_guideline",
        "own_answers_yes", "own_answers_no", "own_answer_ids", "decision", "reason"]

GROUPS = {
    "A": ("One by definition",
          "The relation names a single event or a single origin: nothing can be born, die or be "
          "founded in two places, and \"original\" picks one. If yes, two different values "
          "cannot both be true."),
    "B": ("One holder or one seat at a time",
          "An office, a seat or a status that is normally held by one value at a time, although "
          "a second one is conceivable (co-chief executives, two capitals, dual headquarters, "
          "polygamy, a country on two continents). The whole group needs one answer to the "
          "question: does \"conceivable\" make it multi-valued?"),
    "C": ("Several values are normal",
          "A person has several languages, citizenships, employers, children; a work has several "
          "authors or performers. Two different values can both be true, so the relation alone "
          "never makes a strict conflict. Decision D4 says what happens when the two particular "
          "values exclude each other."),
    "P": ("Two wordings of one relation",
          "The two sentences use different templates for the same attribute. They follow the "
          "decision of the relation they paraphrase; the only question is whether the two "
          "wordings are the same relation at all, which rubric v2 settles."),
}

RELATION_GROUP = {
    "was born in the city of": "A",
    "died in the city of": "A",
    "was founded in the city of": "A",
    "was created in the country of": "A",
    "The original language of | is": "A",
    "The origianl broadcaster of | is": "A",
    "The name of the current head of state in | is": "B",
    "The name of the current head of the | government is": "B",
    "The Governor of | is": "B",
    "The chief executive officer of | is": "B",
    "The chairperson of | is": "B",
    "The head coach of | is": "B",
    "The director of | is": "B",
    "The capital of | is": "B",
    "The headquarters of | is located in the city of": "B",
    "is married to": "B",
    "is located in the continent of": "B",
    "unparsed": "B",                       # office titles: Prime Minister, President, Attorney General
    "is a citizen of": "C",
    "speaks the language of": "C",
    "is associated with the sport of": "C",
    "plays the position of": "C",
    "is affiliated with the religion of": "C",
    "The type of music that | plays is": "C",
    "works in the field of": "C",
    "is famous for": "C",
    "is employed by": "C",
    "The univeristy where | was educated is": "C",
    "worked in the city of": "C",
    "'s child is": "C",
    "The author of | is": "C",
    "was performed by": "C",
    "was created by": "C",
    "was founded by": "C",
    "was developed by": "C",
    "The company that produced | is": "C",
    "The official language of | is": "C",
    "was written in the language of": "C",
}


# The six rule decisions. They head the CSV as rows of group "D", so that the
# filled file carries the whole rule.
DECISIONS = [
    ("D1", "Group A (one by definition): strict conflict?"),
    ("D2", "Group B (one holder or seat at a time): strict conflict, although a second holder is "
           "conceivable? One answer for the group."),
    ("D3", "Group C (several values are normal): the relation alone is never a strict conflict. "
           "Confirm."),
    ("D4", "In group C, are two values that exclude each other a strict conflict (for example "
           "citizenship of two states that never existed in the same period)? If yes, these "
           "pairs need a per-pair pass; if no, every group C pair is `no`."),
    ("D5", "If D4 is yes: does it apply only when the two values never existed in the same "
           "period (answer `period`), or also to values that exclude each other for another "
           "reason, such as two religions or two sports positions (answer `any`)?"),
    ("D6", "If D2 is no: does D4 then also apply to group B (two spouses who never lived at the "
           "same time)?"),
]

DISPLAY = {"unparsed": "office titles the parser does not read (Prime Minister of, President "
                       "of, Attorney General)"}


def group_of(relation: str) -> str:
    if " / " in relation:
        return "P"
    return RELATION_GROUP.get(relation, "?")


def _yn(b) -> str:
    return "" if b is None else ("yes" if b else "no")


# ── evidence ─────────────────────────────────────────────────────────────────

def own_answers(gold_by_id: dict[str, dict], sources: list[tuple[dict, dict, str]],
                strict_key: dict | None, strict_sheet: dict | None,
                own_rows: list[str]) -> dict[frozenset, list[tuple[str, bool]]]:
    """The annotator's own ``strict_conflict`` answers per sentence pair, in the order given.

    ``sources`` are six-field sheets as (key rows, filled sheet, pair-id field);
    only rows he called an update conflict count. From the strict sheet only
    ``own_rows`` are read.
    """
    out: dict[frozenset, list[tuple[str, bool]]] = {}
    for key_rows, sheet, field in sources:
        for rid in sorted(key_rows):
            if sheet[rid]["update_conflict"]:
                t = text_key(gold_by_id[key_rows[rid][field]])
                out.setdefault(t, []).append((rid, sheet[rid][LABEL]))
    if strict_key and strict_sheet:
        for rid in own_rows:
            if rid in strict_key and rid in strict_sheet:
                t = text_key(gold_by_id[strict_key[rid]["shown_pair_id"]])
                out.setdefault(t, []).append((rid, strict_sheet[rid][LABEL]))
    return out


def sentence_pairs(gold: list[dict], model: dict[str, dict]) -> list[tuple[frozenset, str, list[str]]]:
    """Every distinct sentence pair: (text, relation, pair ids the model calls an update conflict).

    The one enumeration behind both the table's counts and the labels ``apply`` writes.
    """
    by_text: dict[frozenset, list[dict]] = {}
    for g in gold:
        by_text.setdefault(text_key(g), []).append(g)
    out = []
    for t, copies in by_text.items():
        copies = sorted(copies, key=lambda g: g["pair_id"])
        out.append((t, relation_of(copies[0]),
                    [g["pair_id"] for g in copies
                     if g["pair_id"] in model and model[g["pair_id"]]["update"]]))
    return out


def build_rows(gold: list[dict], model: dict[str, dict],
               own: dict[frozenset, list[tuple[str, bool]]]) -> list[dict]:
    """One row per relation that occurs among update conflicts or among the annotator's answers."""
    acc: dict[str, dict] = {}
    for t, rel, ids in sentence_pairs(gold, model):
        if not ids and t not in own:
            continue
        a = acc.setdefault(rel, {"pair_ids": 0, "sentence_pairs": 0, "model": Counter(),
                                 "yes": 0, "no": 0, "ids": []})
        if ids:
            a["pair_ids"] += len(ids)
            a["sentence_pairs"] += 1
            a["model"].update(_yn(model[p]["strict"]) for p in ids)
        for rid, ans in own.get(t, []):
            a["yes" if ans else "no"] += 1
            a["ids"].append(f"{rid}{'+' if ans else '-'}")

    rows = []
    for rel, a in acc.items():
        m = a["model"]
        first = "" if not m else ("yes" if not m["no"] else "no" if not m["yes"]
                                  else f"mixed ({m['yes']} yes, {m['no']} no)")
        rows.append({"relation": rel, "group": group_of(rel), "pair_ids": a["pair_ids"],
                     "sentence_pairs": a["sentence_pairs"], "model_first_guideline": first,
                     "own_answers_yes": a["yes"], "own_answers_no": a["no"],
                     "own_answer_ids": " ".join(sorted(a["ids"])), "decision": "", "reason": ""})
    rows.sort(key=lambda r: ("ABCP?".index(r["group"]), -r["pair_ids"], r["relation"]))
    return rows


# ── output ───────────────────────────────────────────────────────────────────

def render_md(rows: list[dict]) -> str:
    L = ["# Decision table for `strict_conflict` — to be filled by both authors", ""]
    L.append("`strict_conflict` means: the two sentences cannot both be true of the entity at the "
             "same time. It is asked only of pairs that are already update conflicts (same "
             "entity, same attribute, two different values, neither containing the other).")
    L.append("")
    L.append("Fill the `decision` column of `decision_table.csv` with `yes` or `no`. A group "
             "decision covers every relation of the group; to make an exception, write the other "
             "answer on that relation's row with a reason. Counts are update-conflict pairs under "
             "the model annotator's labels. \"First guideline\" is what the model answered under "
             "the table of 22 November, which is not final. \"Own answers\" are the "
             "annotators' earlier answers: `P` rows from the seed sheet (filled by the "
             "co-author) and `D` rows from the disagreement review (filled by the first "
             "author), both under the ambiguous first rubric, and `S` rows from the strict "
             "sheet; `+` is yes, `-` is no.")
    L.append("")
    L.append("## Decisions")
    L.append("")
    L.append("The first six rows of the CSV are these decisions; the relation rows follow.")
    L.append("")
    L.append("| | Decision | Answer |")
    L.append("| --- | --- | --- |")
    for code, text in DECISIONS:
        L.append(f"| {code} | {text} | |")
    L.append("")
    for g, (title, why) in GROUPS.items():
        sel = [r for r in rows if r["group"] == g]
        if not sel:
            continue
        L.append(f"## Group {g}: {title}")
        L.append("")
        L.append(why)
        L.append("")
        L.append("| relation | pair ids | sentence pairs | first guideline | own answers | decision |")
        L.append("| --- | ---: | ---: | --- | --- | --- |")
        for r in sel:
            own = f"{r['own_answers_yes']} yes, {r['own_answers_no']} no: {r['own_answer_ids']}" \
                if r["own_answer_ids"] else "—"
            name = DISPLAY.get(r["relation"], r["relation"]).replace("|", "…")
            L.append(f"| {name} | {r['pair_ids']} | {r['sentence_pairs']} | "
                     f"{r['model_first_guideline'] or '—'} | {own} | |")
        L.append(f"| **total** | {sum(r['pair_ids'] for r in sel)} | "
                 f"{sum(r['sentence_pairs'] for r in sel)} | | | |")
        L.append("")
    stray = [r["relation"] for r in rows if r["group"] == "?"]
    if stray:
        L.append(f"Relations without a group (assign one in `RELATION_GROUP`): {stray}")
        L.append("")
    return "\n".join(L)


def filled_cells(path: pathlib.Path) -> list[str]:
    """Rows of an existing table whose ``decision`` or ``reason`` is filled, as 'line N (name)'."""
    with open(path, newline="", encoding="utf-8") as f:
        return [f"line {i} ({(r.get('relation') or '')[:40]})"
                for i, r in enumerate(csv.DictReader(f), start=2)
                if (r.get("decision") or "").strip() or (r.get("reason") or "").strip()]


def build(args) -> int:
    target = pathlib.Path(args.out_dir) / TABLE.name
    if target.exists() and not args.force:
        filled = filled_cells(target)
        if filled:
            raise SystemExit(f"{target} already carries {len(filled)} filled decision or reason "
                             f"cells ({', '.join(filled[:3])}{', ...' if len(filled) > 3 else ''}); "
                             f"build would empty them. Nothing written; pass --force to replace it")
    gold = list(read_jsonl(pathlib.Path(args.gold)))
    gold_by_id = {g["pair_id"]: g for g in gold}
    model = read_model(pathlib.Path(args.model_labels))
    sources = []
    for key_path, sheet_path, field in ((args.pilot_key, args.pilot_sheet, "pair_id"),
                                        (args.review_key, args.review_sheet, "shown_pair_id")):
        kp, sp = pathlib.Path(key_path), pathlib.Path(sheet_path)
        if kp.exists() and sp.exists():
            sources.append((json.loads(kp.read_text(encoding="utf-8"))["rows"], read_sheet(sp), field))
    sk, ss = pathlib.Path(args.strict_key), pathlib.Path(args.strict_sheet)
    strict_key = json.loads(sk.read_text(encoding="utf-8"))["rows"] if sk.exists() else None
    strict_sheet = read_strict_sheet(ss) if ss.exists() else None
    rows = build_rows(gold, model, own_answers(gold_by_id, sources, strict_key, strict_sheet,
                                               OWN_STRICT_ROWS))
    stray = [r["relation"] for r in rows if r["group"] == "?"]
    if stray:
        raise SystemExit(f"relations without a group: {stray}; add them to RELATION_GROUP")
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / TABLE.name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows({"relation": f"{code}: {text}", "group": "D"} for code, text in DECISIONS)
        w.writerows(rows)
    (out / VIEW.name).write_text(render_md(rows), encoding="utf-8")
    by = Counter(r["group"] for r in rows)
    print(f"decision table: {len(rows)} relations {dict(by)}; "
          f"{sum(r['pair_ids'] for r in rows)} update-conflict pair ids, "
          f"{sum(r['sentence_pairs'] for r in rows)} sentence pairs")
    print(f"wrote {out / TABLE.name}, {out / VIEW.name}")
    return 0

# ── apply ────────────────────────────────────────────────────────────────────

LABELS_NAME = "strict_by_rule_labels.csv"
PENDING_NAME = "strict_by_rule_pending.csv"
SUMMARY_JSON = "STRICT_BY_RULE_SUMMARY.json"
SUMMARY_MD = "STRICT_BY_RULE_SUMMARY.md"
LABEL_COLS = ["pair_id", "relation", "group", LABEL, "rule"]
PENDING_COLS = ["pair_id", "relation", "group", "rule", "scope"]
CODES = [code for code, _ in DECISIONS]
OUTCOMES = ("yes", "no", "pending")


def read_table(path: pathlib.Path) -> tuple[dict[str, dict], dict[str, dict], list[str]]:
    """Decision rows by code, relation rows by relation, and what is wrong with the file's shape.

    Every row carries ``line`` (its line in the file) and has ``decision``
    lower-cased and stripped, ``reason`` stripped.
    """
    errors: list[str] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in COLS if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"{path}: missing columns {missing}")
        decisions: dict[str, dict] = {}
        relations: dict[str, dict] = {}
        for i, r in enumerate(reader, start=2):
            row = dict(r, line=i, decision=(r.get("decision") or "").strip().lower(),
                       reason=(r.get("reason") or "").strip())
            group, name = (r.get("group") or "").strip(), (r.get("relation") or "").strip()
            if group == "D":
                code = name.split(":")[0].strip()
                if code not in CODES or code in decisions:
                    errors.append(f"line {i}: unknown or repeated decision row {name[:40]!r}")
                decisions[code] = row
            else:
                if name in relations:
                    errors.append(f"line {i}: relation {name!r} appears twice")
                relations[name] = row
    for code in CODES:
        if code not in decisions:
            errors.append(f"{code}: the row is missing from the table")
    return decisions, relations, errors


def check_decisions(decisions: dict[str, dict]) -> tuple[dict[str, str], list[str]]:
    """The six answers and every reason they cannot be applied as they stand."""
    d = {c: decisions[c]["decision"] if c in decisions else "" for c in CODES}
    at = {c: f"{c} (line {decisions[c]['line']})" if c in decisions else c for c in CODES}
    errors = []

    def need(code: str, allowed: tuple[str, ...]) -> bool:
        if d[code] == "":
            errors.append(f"{at[code]}: no decision yet, expected {' or '.join(allowed)}")
        elif d[code] not in allowed:
            errors.append(f"{at[code]}: {d[code]!r} is not {' or '.join(allowed)}")
        return d[code] in allowed

    def must_be_empty(code: str, why: str) -> None:
        if d[code] != "":
            errors.append(f"{at[code]}: {d[code]!r} given, but {why}; leave it empty")

    need("D1", ("yes", "no"))
    d2 = need("D2", ("yes", "no"))
    if d["D3"] == "no":
        errors.append(f"{at['D3']}: not confirmed ('no'); group C then has no rule and the table "
                      f"cannot be applied")
    else:
        need("D3", ("confirm", "yes"))
    d4 = need("D4", ("yes", "no"))
    if d4:
        if d["D4"] == "yes":
            need("D5", ("period", "any"))
        else:
            must_be_empty("D5", "D5 is asked only when D4 is yes")
    if d2 and d4:
        if d["D2"] == "no" and d["D4"] == "yes":
            need("D6", ("yes", "no"))
        else:
            must_be_empty("D6", "D6 is asked only when D2 is no and D4 is yes")
    return d, errors


def group_rules(d: dict[str, str]) -> dict[str, tuple[str, str]]:
    """Group -> (label, rule) from six valid answers."""
    if d["D2"] == "yes" or d["D4"] == "no":
        b = (d["D2"], "D2")
    else:
        b = ("pending", "D2=no+D6=yes") if d["D6"] == "yes" else ("no", "D2=no+D6=no")
    c = ("pending", "D3+D4=yes") if d["D4"] == "yes" else ("no", "D3+D4=no")
    return {"A": (d["D1"], "D1"), "B": b, "C": c}


def resolve_relation(rel: str, relations: dict[str, dict], rules: dict[str, tuple[str, str]],
                     errors: list[str]) -> tuple[str, str] | None:
    """(label, rule) of one relation; None, with an entry in ``errors``, if its row cannot be applied."""
    row = relations.get(rel)
    dec, reason = (row["decision"], row["reason"]) if row else ("", "")
    at = f"line {row['line']} ({rel})" if row else rel

    def err(msg: str) -> None:
        if f"{at}: {msg}" not in errors:
            errors.append(f"{at}: {msg}")

    if dec not in ("", "yes", "no"):
        err(f"{dec!r} is not yes or no")
        return None
    group = group_of(rel)
    if group in rules:
        base = rules[group]
    elif group == "P":
        parts = rel.split(" / ")
        sides = [resolve_relation(p, relations, rules, errors) if p in RELATION_GROUP else None
                 for p in parts]
        if len(parts) == 2 and None not in sides and sides[0][0] == sides[1][0]:
            via = sides[0][1] if sides[0][1] == sides[1][1] else f"{sides[0][1]}|{sides[1][1]}"
            base = (sides[0][0], f"P->{via}")
        elif dec:
            return dec, "P:explicit"
        else:
            how = "; ".join(f"{p}: {s[0]} by {s[1]}" if s else f"{p}: not resolved"
                            for p, s in zip(parts, sides))
            err(f"the two wordings do not resolve to one answer ({how}); write yes or no on this row")
            return None
    else:
        err("relation without a group; add it to RELATION_GROUP")
        return None
    if dec == "":
        if reason:
            err("a reason without a decision; write yes or no, or clear the reason")
            return None
        return base
    if dec == base[0]:
        return base
    if not reason:
        err(f"{dec!r} overrides the group's {base[0]!r} ({base[1]}) and needs a reason")
        return None
    return dec, "override"


def resolve_table(decisions: dict[str, dict], relations: dict[str, dict], shape_errors: list[str],
                  covered: dict[str, tuple[int, int]]) -> tuple[dict[str, str], dict[str, tuple[str, str]]]:
    """The six answers and (label, rule) per relation, or SystemExit listing every problem.

    ``covered`` maps a relation to its (pair ids, sentence pairs) under the
    inputs; a table whose counts differ was built from other inputs.
    """
    d, errors = check_decisions(decisions)
    missing = [e for e in errors if "no decision yet" in e]
    errors = list(shape_errors) + errors
    for rel, (n_ids, n_texts) in covered.items():
        row = relations.get(rel)
        if row is None:
            errors.append(f"{rel}: {n_ids} update-conflict pair ids but no row in the table; rebuild it")
        elif ((row.get("pair_ids") or "").strip(), (row.get("sentence_pairs") or "").strip()) \
                != (str(n_ids), str(n_texts)):
            errors.append(f"line {row['line']} ({rel}): the table counts {row.get('pair_ids')} pair ids / "
                          f"{row.get('sentence_pairs')} sentence pairs, the inputs give {n_ids} / "
                          f"{n_texts}; the table was built from other inputs")
    for rel, row in relations.items():
        if (row.get("group") or "").strip() != group_of(rel):
            errors.append(f"line {row['line']} ({rel}): group {row.get('group')!r} in the table, "
                          f"{group_of(rel)!r} in RELATION_GROUP")
    resolved = {}
    if not any(e for e in errors if e.split(" ")[0].split(":")[0] in CODES):
        rules = group_rules(d)
        for rel in list(relations) + [r for r in covered if r not in relations]:
            out = resolve_relation(rel, relations, rules, errors)
            if out is not None:
                resolved[rel] = out
    if errors:
        head = "the decision table cannot be applied"
        if missing:
            head += " (decisions still missing: " + ", ".join(e.split(" ")[0] for e in missing) + ")"
        raise SystemExit(head + ":\n  " + "\n  ".join(errors))
    return d, resolved


def _counts(labels: list[str]) -> dict:
    c, n = Counter(labels), len(labels)
    out: dict = {"n": n}
    for o in OUTCOMES:
        out[o] = c[o]
    for o in OUTCOMES:
        out[f"share_{o}"] = (c[o] / n) if n else None
    return out


def apply_table(d: dict[str, str], resolved: dict[str, tuple[str, str]], relations: dict[str, dict],
                pairs: list[tuple[frozenset, str, list[str]]],
                model: dict[str, dict]) -> tuple[list[dict], dict]:
    """One label row per covered pair id, and the summary."""
    order = "ABCP"
    rows, per_text = [], []
    for _, rel, ids in pairs:
        if not ids:
            continue
        label, rule = resolved[rel]
        per_text.append((group_of(rel), rel, label))
        rows += [{"pair_id": p, "relation": rel, "group": group_of(rel), LABEL: label, "rule": rule}
                 for p in ids]
    rows.sort(key=lambda r: (order.index(r["group"]), r["relation"], r["pair_id"]))

    def versus(sel: list[dict]) -> dict:
        cmp_ = [r for r in sel if r[LABEL] != "pending"]
        return {"compared": len(cmp_),
                "differ": sum((r[LABEL] == "yes") != model[r["pair_id"]]["strict"] for r in cmp_),
                "pending_not_compared": len(sel) - len(cmp_)}

    groups = [g for g in order if any(r["group"] == g for r in rows)]
    rels = sorted({(order.index(r["group"]), r["relation"]) for r in rows})
    overall = {"pair_ids": _counts([r[LABEL] for r in rows]),
               "sentence_pairs": _counts([t[2] for t in per_text])}
    for unit in overall.values():
        unit["share_yes_if_every_pending_is_yes"] = \
            ((unit["yes"] + unit["pending"]) / unit["n"]) if unit["n"] else None
    summary = {
        "what": "strict_conflict by rule from the authors' decision table, for the pairs the model "
                "annotator calls an update conflict. Not the model's labels and not gold_strict.",
        "decisions": d,
        "pending_scope": d["D5"] or None,
        "overrides": [{"relation": rel, "group": group_of(rel), "decision": resolved[rel][0],
                       "rule": resolved[rel][1], "reason": relations[rel]["reason"]}
                      for rel in relations if resolved[rel][1] in ("override", "P:explicit")],
        "overall": overall,
        "by_group": {g: {"pair_ids": _counts([r[LABEL] for r in rows if r["group"] == g]),
                         "sentence_pairs": _counts([t[2] for t in per_text if t[0] == g])}
                     for g in groups},
        "by_relation": [{"relation": rel, "group": order[gi], "label": resolved[rel][0],
                         "rule": resolved[rel][1],
                         "pair_ids": sum(r["relation"] == rel for r in rows),
                         "sentence_pairs": sum(t[1] == rel for t in per_text)}
                        for gi, rel in rels],
        "vs_model_first_guideline": {
            "what": "pair ids whose label by rule differs from the model's strict_conflict under the "
                    "first guideline; pending labels are not compared",
            "overall": versus(rows),
            "by_group": {g: versus([r for r in rows if r["group"] == g]) for g in groups},
            "by_relation": {rel: versus([r for r in rows if r["relation"] == rel]) for _, rel in rels}},
    }
    return rows, summary


def _pct(x) -> str:
    return "—" if x is None else f"{100 * x:.1f} %"


def render_apply_md(s: dict) -> str:
    L = ["# `strict_conflict` by rule — summary", ""]
    L.append("Labels from the authors' decision table, for the pairs the model annotator calls an "
             "update conflict. They are not the model's labels and not `gold_strict`; no pair was "
             "judged to produce them.")
    L.append("")
    L.append("Decisions: " + ", ".join(f"{c} = {v or '—'}" for c, v in s["decisions"].items()) + ".")
    L.append("")
    for o in s["overrides"]:
        L.append(f"- {o['rule']}: {o['relation'].replace('|', '…')} (group {o['group']}) = "
                 f"{o['decision']}. Reason: {o['reason'] or '—'}")
    if s["overrides"]:
        L.append("")
    for unit, title in (("pair_ids", "pair ids"), ("sentence_pairs", "distinct sentence pairs")):
        L.append(f"## By group, in {title}")
        L.append("")
        L.append("| group | n | yes | no | pending | share yes | share no | share pending |")
        L.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for g, v in list(s["by_group"].items()) + [("**all**", s["overall"])]:
            u = v[unit]
            L.append(f"| {g} | {u['n']} | {u['yes']} | {u['no']} | {u['pending']} | "
                     f"{_pct(u['share_yes'])} | {_pct(u['share_no'])} | {_pct(u['share_pending'])} |")
        L.append("")
    p, t = s["overall"]["pair_ids"], s["overall"]["sentence_pairs"]
    L.append(f"Strict share of update conflicts: {p['yes']} of {p['n']} pair ids "
             f"({_pct(p['share_yes'])}), {t['yes']} of {t['n']} sentence pairs ({_pct(t['share_yes'])}).")
    if p["pending"]:
        L.append(f"{p['pending']} pair ids ({t['pending']} sentence pairs) are pending a per-pair pass "
                 f"(scope: `{s['pending_scope']}`); if every one of them were a strict conflict the "
                 f"share would be {_pct(p['share_yes_if_every_pending_is_yes'])} of pair ids. They "
                 f"are listed in `{PENDING_NAME}`.")
    L.append("")
    L.append("## Against the model's first-guideline `strict_conflict`")
    L.append("")
    L.append("In pair ids. Pending labels are not compared.")
    L.append("")
    L.append("| rows | label | rule | compared | differ | pending |")
    L.append("| --- | --- | --- | ---: | ---: | ---: |")
    v = s["vs_model_first_guideline"]
    for g, x in v["by_group"].items():
        L.append(f"| group {g} | | | {x['compared']} | {x['differ']} | {x['pending_not_compared']} |")
    x = v["overall"]
    L.append(f"| **all** | | | {x['compared']} | {x['differ']} | {x['pending_not_compared']} |")
    for r in s["by_relation"]:
        x = v["by_relation"][r["relation"]]
        L.append(f"| {r['group']}: {r['relation'].replace('|', '…')} | {r['label']} | {r['rule'].replace('|', ' / ')} | "
                 f"{x['compared']} | {x['differ']} | {x['pending_not_compared']} |")
    L.append("")
    return "\n".join(L)


def apply(args) -> int:
    table = pathlib.Path(args.table)
    decisions, relations, shape_errors = read_table(table)
    gold = list(read_jsonl(pathlib.Path(args.gold)))
    model = read_model(pathlib.Path(args.model_labels))
    pairs = sentence_pairs(gold, model)
    covered: dict[str, tuple[int, int]] = {}
    for _, rel, ids in pairs:
        if ids:
            n, t = covered.get(rel, (0, 0))
            covered[rel] = (n + len(ids), t + 1)
    d, resolved = resolve_table(decisions, relations, shape_errors, covered)
    rows, summary = apply_table(d, resolved, relations, pairs, model)
    summary["table"] = table.name
    p, t, v = summary["overall"]["pair_ids"], summary["overall"]["sentence_pairs"], \
        summary["vs_model_first_guideline"]["overall"]
    print(f"strict_conflict by rule: {p['n']} pair ids / {t['n']} sentence pairs; "
          f"yes {p['yes']}, no {p['no']}, pending {p['pending']} (pair ids); "
          f"{v['differ']} of {v['compared']} differ from the model's first-guideline label")
    if args.dry_run:
        print("dry run: nothing written")
        return 0
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / LABELS_NAME, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LABEL_COLS)
        w.writeheader()
        w.writerows(rows)
    with open(out / PENDING_NAME, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PENDING_COLS)
        w.writeheader()
        w.writerows({"pair_id": r["pair_id"], "relation": r["relation"], "group": r["group"],
                     "rule": r["rule"], "scope": d["D5"]} for r in rows if r[LABEL] == "pending")
    (out / SUMMARY_JSON).write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / SUMMARY_MD).write_text(render_apply_md(summary), encoding="utf-8")
    print(f"wrote {out / LABELS_NAME}, {out / PENDING_NAME}, {out / SUMMARY_MD}, {out / SUMMARY_JSON}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--gold", default=str(GOLD))
    b.add_argument("--model-labels", default=str(MODEL_LABELS))
    b.add_argument("--pilot-key", default=str(PILOT_KEY))
    b.add_argument("--pilot-sheet", default=str(PILOT_SHEET))
    b.add_argument("--review-key", default=str(REVIEW_KEY))
    b.add_argument("--review-sheet", default=str(REVIEW_SHEET))
    b.add_argument("--strict-key", default=str(STRICT_KEY))
    b.add_argument("--strict-sheet", default=str(STRICT_SHEET))
    b.add_argument("--out-dir", default=str(OUT))
    b.add_argument("--force", action="store_true",
                   help="replace a table in which decisions or reasons are already filled")
    b.set_defaults(func=build)
    a = sub.add_parser("apply")
    a.add_argument("--table", default=str(TABLE), help="the filled decision table")
    a.add_argument("--gold", default=str(GOLD))
    a.add_argument("--model-labels", default=str(MODEL_LABELS))
    a.add_argument("--out-dir", default=str(OUT))
    a.add_argument("--dry-run", action="store_true", help="check the table, print the counts, write nothing")
    a.set_defaults(func=apply)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

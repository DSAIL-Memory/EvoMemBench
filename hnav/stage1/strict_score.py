"""Strict score: the current value, and not the superseded one.  [offline]

The benchmark's scorer (`substring_exact_match`, transcribed in
`hnav/labeling/counterfactual.py`) counts an answer as correct when a reference answer is a
substring of it after normalisation. An answer that names both the superseded and the
current value of the questioned key ("Norway or Chile") is therefore correct. The strict
score reported beside it does not count such an answer:

    strict  =  the answer contains a current value
               and contains no other value of the questioned key.

Both tests use the benchmark's normalisation and the benchmark's character-level substring
containment, so the two scores differ only in the second clause.

The rule, exactly (`strict_detail`):

1.  Every value is normalised with `normalize_answer`. A value that normalises to the empty
    string is dropped from the superseded list (it would be "contained" in every answer). A
    superseded value whose normal form equals that of a current value is dropped as well:
    it is the same answer, not a different one.
2.  Every occurrence of every value in the normalised answer is located as a character
    span, overlapping occurrences included.
3.  Nested values. When one value is a substring of another ("York" / "New York"),
    containment alone proves nothing: "New York" contains "York". An occurrence is
    DOMINATED when its span lies inside a strictly longer occurrence of a value of the
    other class; a dominated occurrence is read as part of the longer value and does not
    count. So with current "New York" and superseded "York", the answer "New York" is
    strict-correct; with current "York" and superseded "New York", the answer "New York"
    is strict-wrong although the benchmark's scorer accepts it, and "York" is strict-correct.
    Occurrences that overlap without one containing the other both count.
4.  strict = at least one current occurrence that is not dominated, and no superseded
    occurrence that is not dominated.

Consequences, each pinned by a test: strict implies the standard score; with no superseded
value (a unique question) strict equals the standard score; an empty answer is wrong; with
several reference answers one undominated match is enough.

"Superseded" here means every value of the questioned key other than the reference answer
(`question_values`). On the three subsets used the reference answer is the highest serial of
its key, so these are exactly the superseded values; where it is not, the later values are
still other values of the key, and the count is reported (`n_gold_not_latest`).

Known limit, stated rather than patched: containment is character-level, as in the
benchmark, so a short superseded value can be found inside an unrelated word of a long
answer. Every answer the rule rejects is listed with its text in the output of `rescore`,
so that the count can be read by eye.

Second entry point, `rescore`: re-scores the per-question answers already committed under
`pipelines/*/results/*/detector_gap_<subset>.json` (no model is called, nothing is fitted)
and writes `stage0_results/strict_score/`:

    python3 hnav/stage1/strict_score.py rescore

Standard library only.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from math import comb
from pathlib import Path
from typing import Iterable, Sequence

REPO = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):  # run as a script
    sys.path.insert(0, str(REPO))

from hnav.labeling.conflict_analysis import parse as parse_fact  # noqa: E402
from hnav.labeling.counterfactual import (map_questions_to_keys,  # noqa: E402
                                          normalize_answer, substring_exact_match)

__all__ = ["strict_match", "strict_detail", "question_values", "nested_values",
           "mcnemar_exact_p", "rescore_run_file", "rescore_campaign", "format_summary"]

DATA = REPO / "In-Episode-Knowledge/INEP-KNOW/MemoryAgentBench/data/Conflict_Resolution.json"
PIPELINES = REPO / "pipelines"
OUT_DIR = REPO / "stage0_results/strict_score"
SUBSETS = ("sh_6k", "sh_32k", "sh_64k")          # never sh_262k (user decision 2026-08-24)
ARMS = ("native", "detector_suppress")
STRATA = ("conflicted", "unique")
ALPHA = 0.05
MAIN_PIPELINE = "hnav_geo"


# --------------------------------------------------------------------------- the scorer

def _flatten(values) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        return [values]
    flat: list[str] = []
    for v in values:
        flat.extend(str(x) for x in v) if isinstance(v, (list, tuple)) else flat.append(str(v))
    return flat


def _spans(needle: str, hay: str) -> list[tuple[int, int]]:
    """Every occurrence of `needle` in `hay` as (start, end), overlapping ones included."""
    out, i = [], hay.find(needle)
    while i != -1:
        out.append((i, i + len(needle)))
        i = hay.find(needle, i + 1)
    return out


def _dominated(span: tuple[int, int], others: Iterable[tuple[int, int]]) -> bool:
    a, b = span
    return any(c <= a and b <= d and (d - c) > (b - a) for c, d in others)


def strict_detail(prediction: str | None, current_values, superseded_values) -> dict:
    """The strict score with everything it was decided from.

    standard             the benchmark's score (some current value is a substring)
    strict               rule 4 of the module docstring
    current_counted      a current occurrence that is not dominated exists
    superseded_raw       some superseded value is a substring (no nesting rule)
    superseded_counted   a superseded occurrence that is not dominated exists
    both_values          current_counted and superseded_counted: the answer names both
    superseded_only      standard, but the only occurrences of a current value lie inside
                         a longer superseded value: the answer names the superseded value
                         alone and the benchmark's scorer accepts it
    nesting_decided      the nesting rule changed the verdict against plain containment,
                         i.e. strict != (standard and not superseded_raw)
    """
    pred = normalize_answer(prediction or "")
    cur = [normalize_answer(v) for v in _flatten(current_values)]
    cur_set = set(cur)
    sup = sorted({n for n in (normalize_answer(v) for v in _flatten(superseded_values))
                  if n and n not in cur_set})
    standard = any(c in pred for c in cur)
    # An empty current value is "contained" in every answer under the benchmark's scorer;
    # it has no span and cannot be dominated.
    empty_current = any(c == "" for c in cur)
    cur_spans = [s for c in sorted(cur_set) if c for s in _spans(c, pred)]
    sup_spans = [s for v in sup for s in _spans(v, pred)]
    current_counted = empty_current or any(not _dominated(s, sup_spans) for s in cur_spans)
    superseded_counted = any(not _dominated(s, cur_spans) for s in sup_spans)
    strict = current_counted and not superseded_counted
    return {"standard": standard, "strict": strict, "current_counted": current_counted,
            "superseded_raw": bool(sup_spans), "superseded_counted": superseded_counted,
            "both_values": current_counted and superseded_counted,
            "superseded_only": standard and not current_counted,
            "nesting_decided": strict != (standard and not sup_spans)}


def strict_match(prediction: str | None, current_values, superseded_values) -> bool:
    """True only if the answer contains a current value and no superseded value of the
    questioned key, under the benchmark's normalisation (module docstring, rules 1-4)."""
    return strict_detail(prediction, current_values, superseded_values)["strict"]


def nested_values(current_values, superseded_values) -> list[tuple[str, str, str]]:
    """Pairs (current, superseded, relation) in which one normal form is a substring of
    the other: relation is 'superseded_in_current' or 'current_in_superseded'. These are
    the questions on which plain containment cannot tell the two values apart."""
    cur = sorted({normalize_answer(v) for v in _flatten(current_values)} - {""})
    sup = sorted({normalize_answer(v) for v in _flatten(superseded_values)} - {""} - set(cur))
    out = []
    for c in cur:
        for s in sup:
            if s in c:
                out.append((c, s, "superseded_in_current"))
            elif c in s:
                out.append((c, s, "current_in_superseded"))
    return out


# --------------------------------------------------------------------------- labels

def question_values(item: dict) -> list[dict]:
    """Per question of a dataset item: the key it turns on, the reference answers, and the
    other values of that key in the store (the superseded values).

    The question-to-key mapping is `map_questions_to_keys` (the rule of `gold_rule.py`) and
    the fact parser is the validated one; neither is re-implemented here. A value counts as
    "other" when its normal form differs from every reference answer's.
    """
    objects: dict[tuple, list[tuple[int, str]]] = defaultdict(list)
    for num, txt in re.findall(r"^\s*(\d+)\.\s+(.*)$", item.get("context", ""), re.M):
        p = parse_fact(txt)
        if p:
            objects[(p[0], p[1])].append((int(num), p[2]))
    answers = item.get("answers", [])
    out = []
    for rec in map_questions_to_keys(item):
        truths = _flatten(answers[rec["index"]])
        truth_norm = {normalize_answer(t) for t in truths}
        members = sorted(objects.get(tuple(rec["key"]), [])) if rec["key"] else []
        seen, superseded = set(), []
        for _, obj in members:
            n = normalize_answer(obj)
            if n not in truth_norm and n not in seen:
                seen.add(n)
                superseded.append(obj)
        out.append({
            "index": rec["index"], "key": list(rec["key"]) if rec["key"] else None,
            "current": truths, "superseded": superseded,
            "target_serial": rec["target_serial"], "conflicted": bool(rec["conflicted"]),
            # by value under the benchmark's normalisation: the member with the highest
            # serial states a reference answer
            "gold_is_latest": (normalize_answer(members[-1][1]) in truth_norm)
            if members else None,
            "nested": [list(x) for x in nested_values(truths, superseded)]})
    return out


def _subset_of(item: dict) -> str:
    return item["metadata"]["qa_pair_ids"][0].rsplit("_no", 1)[0] \
        .replace("factconsolidation_", "")


def load_question_values(data_path: Path | str = DATA, subsets=SUBSETS) -> dict[str, list]:
    bad = [s for s in subsets if s not in SUBSETS]
    if bad:
        raise ValueError(f"subsets {bad} are not allowed; allowed: {list(SUBSETS)}")
    data = json.loads(Path(data_path).read_text(encoding="utf-8"))
    return {_subset_of(i): question_values(i) for i in data if _subset_of(i) in subsets}


# --------------------------------------------------------------------------- statistics

def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact binomial p on the discordant pairs (the form of
    `stale_suppression_probe.mcnemar_exact_p`, which produced the committed p values)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def paired(native: Sequence[bool], arm: Sequence[bool]) -> dict:
    b = sum(1 for x, y in zip(native, arm) if x and not y)
    c = sum(1 for x, y in zip(native, arm) if y and not x)
    return {"n": len(native), "b_native_only": b, "c_arm_only": c, "net": c - b,
            "p_exact": mcnemar_exact_p(b, c)}


def _sign(x: int) -> int:
    return (x > 0) - (x < 0)


# --------------------------------------------------------------------------- re-scoring

class RescoreError(RuntimeError):
    """A committed run file does not read the way this module assumes."""


def rescore_run_file(path: Path | str, values: list[dict], arms=ARMS) -> dict:
    """Re-score one committed `detector_gap_<subset>.json`.

    `values` is `question_values` of the same subset. Every step that reads the file is
    checked against what the file itself records: the key and stratum of each question, the
    `correct` flag of each answer (recomputed from the answer text with the benchmark's
    scorer), the per-stratum counts and the paired cells with their p value. A disagreement
    is recorded under `reproduction`, never repaired.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    blocks = payload.get("results", [])
    if len(blocks) != 1:
        raise RescoreError(f"{path}: {len(blocks)} result blocks, expected 1")
    res = blocks[0]
    subset = res["subset"]
    by_index = {v["index"]: v for v in values}
    rows, both_list, mismatches = [], [], []
    for q in res["per_question"]:
        v = by_index.get(q["index"])
        if v is None:
            raise RescoreError(f"{path}: question {q['index']} is not in the dataset")
        label_stratum = "conflicted" if v["conflicted"] else "unique"
        if q["stratum"] != label_stratum:
            mismatches.append({"index": q["index"], "what": "stratum",
                               "committed": q["stratum"], "recomputed": label_stratum})
        if q.get("key") is not None and v["key"] != list(q["key"]):
            mismatches.append({"index": q["index"], "what": "key",
                               "committed": q["key"], "recomputed": v["key"]})
        if sorted(normalize_answer(t) for t in q["truths"]) != \
                sorted(normalize_answer(t) for t in v["current"]):
            mismatches.append({"index": q["index"], "what": "truths",
                               "committed": q["truths"], "recomputed": v["current"]})
        row = {"index": q["index"], "stratum": q["stratum"], "nested": bool(v["nested"]),
               "arms": {}}
        for arm in arms:
            a = q["arms"][arm]
            d = strict_detail(a["output"], v["current"], v["superseded"])
            std = bool(substring_exact_match(a["output"], q["truths"]))
            if std != bool(a["correct"]) or std != d["standard"]:
                mismatches.append({"index": q["index"], "what": f"correct[{arm}]",
                                   "committed": a["correct"], "recomputed": std})
            row["arms"][arm] = d
            if d["standard"] != d["strict"] or d["nesting_decided"]:
                both_list.append({"index": q["index"], "arm": arm, "stratum": q["stratum"],
                                  "output": a["output"], "current": v["current"],
                                  "superseded": v["superseded"], "standard": d["standard"],
                                  "strict": d["strict"], "both_values": d["both_values"],
                                  "superseded_only": d["superseded_only"],
                                  "nesting_decided": d["nesting_decided"]})
        rows.append(row)

    cells = {}
    for stratum in ("all",) + STRATA:
        qs = [r for r in rows if stratum == "all" or r["stratum"] == stratum]
        committed = res if stratum == "all" else res.get("by_stratum", {}).get(stratum)
        cell = {"n": len(qs), "arms": {}}
        for arm in arms:
            k_std = sum(r["arms"][arm]["standard"] for r in qs)
            k_strict = sum(r["arms"][arm]["strict"] for r in qs)
            c_arm = (committed or {}).get("arms", {}).get(arm)
            cell["arms"][arm] = {
                "standard_correct": k_std, "strict_correct": k_strict,
                "both_values": sum(r["arms"][arm]["both_values"] for r in qs),
                "superseded_only": sum(r["arms"][arm]["superseded_only"] for r in qs),
                "nesting_decided": sum(r["arms"][arm]["nesting_decided"] for r in qs),
                "committed_n": c_arm["n"] if c_arm else None,
                "committed_correct": c_arm["correct"] if c_arm else None}
            if c_arm and (c_arm["n"] != len(qs) or c_arm["correct"] != k_std):
                mismatches.append({"index": None, "what": f"count[{stratum}][{arm}]",
                                   "committed": [c_arm["correct"], c_arm["n"]],
                                   "recomputed": [k_std, len(qs)]})
        if set(arms) >= {"native", "detector_suppress"}:
            p_std = paired([r["arms"]["native"]["standard"] for r in qs],
                           [r["arms"]["detector_suppress"]["standard"] for r in qs])
            p_strict = paired([r["arms"]["native"]["strict"] for r in qs],
                              [r["arms"]["detector_suppress"]["strict"] for r in qs])
            c_pair = (committed or {}).get("paired_vs_native", {}).get("detector_suppress")
            if c_pair:
                same = (c_pair["b_native_only"] == p_std["b_native_only"]
                        and c_pair["c_arm_only"] == p_std["c_arm_only"]
                        and abs(c_pair["p_exact"] - p_std["p_exact"])
                        <= 1e-12 * max(1.0, c_pair["p_exact"]))
                if not same:
                    mismatches.append({"index": None, "what": f"paired[{stratum}]",
                                       "committed": c_pair, "recomputed": p_std})
            sig_std, sig_strict = p_std["p_exact"] < ALPHA, p_strict["p_exact"] < ALPHA
            cell["paired_vs_native"] = {
                "standard": p_std, "strict": p_strict,
                "committed_standard": c_pair,
                "sign_changed": _sign(p_std["net"]) != _sign(p_strict["net"]),
                "significant_standard": sig_std, "significant_strict": sig_strict,
                "significance": ("unchanged" if sig_std == sig_strict
                                 else "lost" if sig_std else "gained")}
        cells[stratum] = cell
    return {"subset": subset, "file": str(Path(path).resolve().relative_to(REPO))
            if REPO in Path(path).resolve().parents else str(path),
            "model": payload.get("harness", {}).get("llm_model"),
            "max_tokens": payload.get("harness", {}).get("max_tokens"),
            "n_questions": len(rows), "cells": cells,
            "answers_scored_differently": both_list,
            "reproduction": {"exact": not mismatches, "mismatches": mismatches}}


def _is_void(run_dir: Path) -> bool:
    return "VOID" in run_dir.name or (run_dir / "VOID.md").exists()


def rescore_campaign(pipelines_dir: Path | str = PIPELINES, data_path: Path | str = DATA,
                     subsets=SUBSETS) -> dict:
    """Every committed run directory under `pipelines/*/results/`. Directories marked VOID
    are listed and not scored."""
    values = load_question_values(data_path, subsets)
    labels = {}
    for s in subsets:
        vs = values[s]
        conf = [v for v in vs if v["conflicted"]]
        labels[s] = {
            "n_questions": len(vs), "n_conflicted": len(conf),
            "n_unique": len(vs) - len(conf),
            "n_unmapped": sum(v["key"] is None for v in vs),
            "n_conflicted_without_superseded_value": sum(not v["superseded"] for v in conf),
            "n_unique_with_superseded_value": sum(bool(v["superseded"]) for v in vs
                                                  if not v["conflicted"]),
            "n_gold_not_latest": sum(v["gold_is_latest"] is False for v in conf),
            "n_several_reference_answers": sum(len(v["current"]) > 1 for v in vs),
            "n_nested_values": sum(bool(v["nested"]) for v in vs),
            "nested_values": [{"index": v["index"], "pairs": v["nested"]}
                              for v in vs if v["nested"]]}
    runs, void = [], []
    for pipe in sorted(p for p in Path(pipelines_dir).iterdir()
                       if (p / "results").is_dir()):
        for run_dir in sorted(d for d in (pipe / "results").iterdir() if d.is_dir()):
            rel = f"{pipe.name}/results/{run_dir.name}"
            if _is_void(run_dir):
                void.append(rel)
                continue
            for s in subsets:
                f = run_dir / f"detector_gap_{s}.json"
                if not f.exists():
                    continue
                r = rescore_run_file(f, values[s])
                r.update(pipeline=pipe.name, run=run_dir.name)
                runs.append(r)
    comparisons = [(r, st) for r in runs for st in ("all",) + STRATA]
    return {
        "what": "standard (benchmark) and strict score of the committed per-question "
                "answers; no model call, nothing fitted",
        "scorer": "hnav.stage1.strict_score.strict_detail",
        "standard_scorer": "hnav.labeling.counterfactual.substring_exact_match",
        "arms": list(ARMS), "alpha": ALPHA,
        "test": "exact two-sided McNemar (binomial on the discordant pairs)",
        "labels": labels, "void_directories_not_scored": void,
        "n_runs": len(runs),
        "reproduction_exact_everywhere": all(r["reproduction"]["exact"] for r in runs),
        "n_comparisons": len(comparisons),
        "n_sign_changed": sum(r["cells"][st]["paired_vs_native"]["sign_changed"]
                              for r, st in comparisons),
        "n_significance_lost": sum(r["cells"][st]["paired_vs_native"]["significance"]
                                   == "lost" for r, st in comparisons),
        "n_significance_gained": sum(r["cells"][st]["paired_vs_native"]["significance"]
                                     == "gained" for r, st in comparisons),
        "n_answers_with_both_values": sum(
            r["cells"]["all"]["arms"][a]["both_values"] for r in runs for a in ARMS),
        "n_answers_superseded_only": sum(
            r["cells"]["all"]["arms"][a]["superseded_only"] for r in runs for a in ARMS),
        "n_answers_nesting_decided": sum(
            r["cells"]["all"]["arms"][a]["nesting_decided"] for r in runs for a in ARMS),
        "pooled_across_subsets": False, "runs": runs}


# --------------------------------------------------------------------------- summary text

def _p(x: float) -> str:
    return f"{x:.3g}"


def format_summary(payload: dict) -> str:
    L = ["# Strict score of the committed campaign", "",
         "Produced by `python3 hnav/stage1/strict_score.py rescore` from the per-question "
         "answers committed under `pipelines/*/results/*/detector_gap_<subset>.json`. No "
         "model was called and nothing was fitted; re-scoring committed sh_64k answers is "
         "reporting. Numbers are per subset, never pooled.", "",
         "**Standard** is the benchmark's scorer (a reference answer is a substring of the "
         "normalised answer). **Strict** additionally requires that no other value of the "
         "questioned key is in the answer; when one value is a substring of the other, an "
         "occurrence inside a longer occurrence of the other class does not count (rule in "
         "the docstring of `hnav/stage1/strict_score.py`).", "",
         "## Result", ""]
    L += [f"- Runs scored: {payload['n_runs']} (run directory x subset). Comparisons "
          f"native vs `detector_suppress`: {payload['n_comparisons']} (each run on all "
          "questions, the conflicted stratum and the unique stratum).",
          f"- Standard score reproduced exactly from the committed records in every cell: "
          f"**{'yes' if payload['reproduction_exact_everywhere'] else 'NO'}** (answer "
          "flags, per-stratum counts, discordant cells and exact p).",
          f"- Answers that contain both a current and another value of the key: "
          f"**{payload['n_answers_with_both_values']}** over all runs and both arms.",
          f"- Answers the benchmark's scorer accepts although they name only the other "
          f"value, the current one being a substring of it: "
          f"**{payload['n_answers_superseded_only']}** (the same question in several "
          "runs; listed below).",
          f"- Answers on which the nesting rule gives a verdict other than plain "
          f"containment would: **{payload['n_answers_nesting_decided']}**.",
          f"- Comparisons whose sign changes under the strict score: "
          f"**{payload['n_sign_changed']}**; that lose significance at "
          f"{payload['alpha']}: **{payload['n_significance_lost']}**; that gain it: "
          f"**{payload['n_significance_gained']}**.", ""]
    L += ["The local answering models are cut at 10 generated tokens, which leaves little "
          "room to name two values; the figures above say nothing about a model that is "
          "not cut (the hosted reference model), for which `hosted_reference.py score` "
          "reports the same strict score.", "",
          "## Labels", "",
          "| subset | questions | conflicted | unique | unmapped | conflicted without "
          "another value | reference not the latest serial | several reference answers | "
          "nested values |", "|---|---|---|---|---|---|---|---|---|"]
    for s, lab in payload["labels"].items():
        L.append(f"| {s} | {lab['n_questions']} | {lab['n_conflicted']} | {lab['n_unique']} "
                 f"| {lab['n_unmapped']} | {lab['n_conflicted_without_superseded_value']} | "
                 f"{lab['n_gold_not_latest']} | {lab['n_several_reference_answers']} | "
                 f"{lab['n_nested_values']} |")
    L += ["", "\"Nested values\": questions on which a current value and another value of "
          "the key are substrings of one another after normalisation, so that plain "
          "containment cannot separate them:", ""]
    any_nested = False
    for s, lab in payload["labels"].items():
        for n in lab["nested_values"]:
            any_nested = True
            for c, sup, rel in n["pairs"]:
                L.append(f"- {s} question {n['index']}: current `{c}`, other `{sup}` "
                         f"({rel})")
    if not any_nested:
        L.append("- none")
    L.append("")

    def table(runs, title):
        out = [f"## {title}", "",
               "k/n correct. `committed` is the count recorded in the run file; `std` is "
               "recomputed here from the answer text. `rejected` = answers the standard score accepts and the strict score "
               "does not (native + method). p is exact McNemar, native vs the method.", "",
               "| model | subset | stratum | native committed | native std | native strict "
               "| method committed | method std | method strict | rejected | b/c std | p std "
               "| b/c strict | p strict | change |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in runs:
            for st in STRATA + ("all",):
                c = r["cells"][st]
                n, m = c["arms"]["native"], c["arms"]["detector_suppress"]
                pv = c["paired_vs_native"]
                change = []
                if pv["sign_changed"]:
                    change.append("sign")
                if pv["significance"] != "unchanged":
                    change.append(f"significance {pv['significance']}")
                out.append(
                    f"| {r['model']} | {r['subset']} | {st} | "
                    f"{n['committed_correct']}/{n['committed_n']} | "
                    f"{n['standard_correct']}/{c['n']} | {n['strict_correct']}/{c['n']} | "
                    f"{m['committed_correct']}/{m['committed_n']} | "
                    f"{m['standard_correct']}/{c['n']} | {m['strict_correct']}/{c['n']} | "
                    f"{n['standard_correct'] - n['strict_correct']}+"
                    f"{m['standard_correct'] - m['strict_correct']} | "
                    f"{pv['standard']['b_native_only']}/{pv['standard']['c_arm_only']} | "
                    f"{_p(pv['standard']['p_exact'])} | "
                    f"{pv['strict']['b_native_only']}/{pv['strict']['c_arm_only']} | "
                    f"{_p(pv['strict']['p_exact'])} | {', '.join(change) or '-'} |")
        return out + [""]

    main = [r for r in payload["runs"] if r["pipeline"] == MAIN_PIPELINE]
    L += table(main, f"`{MAIN_PIPELINE}`: the thesis comparison")
    for pipe in sorted({r["pipeline"] for r in payload["runs"]} - {MAIN_PIPELINE}):
        L += table([r for r in payload["runs"] if r["pipeline"] == pipe],
                   f"`{pipe}` (reference measurement, outside the thesis comparison)")

    L += ["## Answers the strict rule treats differently", ""]
    rows = [(r, a) for r in payload["runs"] for a in r["answers_scored_differently"]]
    if not rows:
        L.append("None.")
    else:
        L += ["| pipeline | model | subset | question | arm | answer | current | other "
              "values | standard | strict | kind |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r, a in rows:
            L.append(f"| {r['pipeline']} | {r['model']} | {r['subset']} | {a['index']} | "
                     f"{a['arm']} | `{a['output']!r}` | {a['current']} | {a['superseded']} "
                     f"| {a['standard']} | {a['strict']} | "
                     f"{'both values' if a['both_values'] else 'other value only' if a['superseded_only'] else 'nesting'} |")
    L += ["", "## Directories marked VOID (listed, not scored)", ""]
    L += [f"- `pipelines/{v}`" for v in payload["void_directories_not_scored"]] or ["- none"]
    L += ["", "## Reproduction check", ""]
    bad = [r for r in payload["runs"] if not r["reproduction"]["exact"]]
    if not bad:
        L.append("Every recomputed standard figure equals the committed one (the "
                 "`committed` and `std` columns above, and the committed discordant "
                 "cells and p values).")
    for r in bad:
        for m in r["reproduction"]["mismatches"]:
            L.append(f"- `{r['file']}` {m['what']} question {m['index']}: committed "
                     f"{m['committed']}, recomputed {m['recomputed']}")
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("rescore", help="re-score the committed campaign (no model call)")
    r.add_argument("--out-dir", default=str(OUT_DIR))
    args = p.parse_args(argv)
    payload = rescore_campaign()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "strict_score_summary.json").write_text(
        json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    text = format_summary(payload)
    (out / "STRICT_SCORE_SUMMARY.md").write_text(text, encoding="utf-8")
    print(text.split("## Labels")[0])
    return 0 if payload["reproduction_exact_everywhere"] else 1


if __name__ == "__main__":
    sys.exit(main())

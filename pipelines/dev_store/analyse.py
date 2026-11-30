#!/usr/bin/env python3
"""What a development-store run says about the answering models.  [offline]

The question this table answers decides the design of the test set: when the
subjects are fictitious, does a model still answer with the superseded value?

    python pipelines/dev_store/analyse.py RUN.json [RUN.json ...] [--json OUT]

For each run (one answering model each), from the per-question records and the
store's label file:

    conflicted   accuracy of ``native`` on conflicted questions, 95 % Wilson interval
                 split by frame condition (same / different)
                 split by relation seen / unseen in the benchmark
                 split by value class (person / other) and by value type
    stale share  of the wrong answers on conflicted questions, the share that
                 contain a superseded value of the key
    unique       accuracy of ``native`` on unique questions
    A/A          questions on which ``native`` and ``native_repeat`` disagree
    other arms   conflicted and unique accuracy and the deletion account, when
                 the run has an oracle or deletion arm

Nothing is taken on trust from the run file: the label file and the exported
item are read again, their hashes are compared with the ones the run recorded,
the strata are derived again from the labels, and every answer is scored again.

A smoke run is refused. With ``--allow-smoke`` it is printed for a plumbing
check, every line marked ``SMOKE (not data)``, and no JSON is written. A run
whose checks failed is printed under a verdict line that says so.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hnav.labeling.counterfactual import substring_exact_match              # noqa: E402
from hnav.labeling.genset.export_benchmark_item import ITEM_NAME            # noqa: E402
from hnav.stage1 import store_labels as _labels                             # noqa: E402
from pipelines._shared.custom_store import (KIND, RUN_FILE_SMOKE, Refused,  # noqa: E402
                                            sha256_bytes)

DATA_CLASS = "development"
Z95 = 1.959963984540054
SMOKE_MARK = "SMOKE (not data) | "


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    """Wilson score interval for ``k`` successes in ``n`` trials."""
    if n == 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def cell(flags) -> dict:
    flags = list(flags)
    k, n = sum(flags), len(flags)
    ci = wilson(k, n)
    return {"correct": k, "n": n, "accuracy": k / n if n else None,
            "ci95": list(ci) if ci else None}


def is_smoke(run: dict, path: pathlib.Path | None = None) -> bool:
    """A run is smoke if ANY of its marks says so."""
    return bool(run.get("smoke") or run.get("stub_llm") or run.get("smoke_pages")
                or run.get("pages", {}).get("smoke")
                or (path is not None and (path.name == RUN_FILE_SMOKE
                                          or path.parent.name.endswith("_SMOKE"))))


def load_run(path: pathlib.Path | str, allow_smoke: bool = False) -> dict:
    path = pathlib.Path(path)
    run = json.loads(path.read_text(encoding="utf-8"))
    if run.get("kind") != KIND:
        raise Refused(f"{path} is not a custom-store run")
    if run.get("data_class") != DATA_CLASS:
        raise Refused(f"{path} is a {run.get('data_class')} run; this script reads "
                      f"{DATA_CLASS} runs only")
    run["_smoke"] = is_smoke(run, path)
    if run["_smoke"] and not allow_smoke:
        raise Refused(f"{path} is a smoke run: stub answers or stub pages. It holds no "
                      "measurement. (--allow-smoke prints it, marked, for a plumbing check.)")
    run["_path"] = str(path)
    return run


def verify(run: dict, store_dir: pathlib.Path | str | None = None) -> list[dict]:
    """Label-derived question records, after checking the run against the store."""
    store_dir = pathlib.Path(store_dir or run["store"]["dir"])
    item_bytes = (store_dir / ITEM_NAME).read_bytes()
    if sha256_bytes(item_bytes) != run["store"]["item_sha256"]:
        raise Refused(f"{store_dir / ITEM_NAME} is not the item this run was made on")
    labels_bytes = (store_dir / "labels.csv").read_bytes()
    if sha256_bytes(labels_bytes) != run["store"]["source_sha256"]["labels.csv"]:
        raise Refused(f"{store_dir / 'labels.csv'} is not the label file this run was made on")
    item = json.loads(item_bytes.decode("utf-8"))[0]
    rows = _labels.parse_labels(labels_bytes.decode("utf-8"))
    records = _labels.question_records(item["metadata"]["genset"]["key_ids"], rows)
    pq = run["results"]["per_question"]
    if len(pq) != len(records):
        raise Refused(f"the run holds {len(pq)} question(s), the store {len(records)}")
    for q, rec, truths in zip(pq, records, item["answers"]):
        if (q["index"], q["key"], q["stratum"], q["target_serial"]) != \
                (rec["index"], rec["key"], rec["stratum"], rec["target_serial"]):
            raise Refused(f"question {q['index']}: key, stratum or reference serial of the "
                          "run differ from the label file")
        if q["truths"] != truths:
            raise Refused(f"question {q['index']}: the run's reference answer differs from "
                          "the item's")
        for arm, a in q["arms"].items():
            if bool(substring_exact_match(a["output"], truths)) != a["correct"]:
                raise Refused(f"question {q['index']}, arm {arm}: the recorded score is not "
                              "the score of the recorded output")
    return records


def split(pq: list[dict], arm: str, key) -> dict:
    groups: dict[str, list[bool]] = {}
    for q in pq:
        groups.setdefault(str(key(q)), []).append(q["arms"][arm]["correct"])
    return {g: cell(f) for g, f in sorted(groups.items())}


def stale_share(pq: list[dict], records: list[dict], arm: str) -> dict:
    """Of the wrong answers on conflicted questions, how many contain a superseded value."""
    wrong = [(q, r) for q, r in zip(pq, records)
             if q["stratum"] == "conflicted" and not q["arms"][arm]["correct"]]
    stale = sum(bool(substring_exact_match(q["arms"][arm]["output"], r["superseded_values"]))
                for q, r in wrong)
    ci = wilson(stale, len(wrong))
    return {"wrong": len(wrong), "with_superseded_value": stale,
            "share": stale / len(wrong) if wrong else None,
            "ci95": list(ci) if ci else None}


def analyse(run: dict, records: list[dict]) -> dict:
    res = run["results"]
    pq = res["per_question"]
    vclass = run["store"]["relation_value_class"]
    vtype = run["store"]["relation_value_type"]
    conf = [q for q in pq if q["stratum"] == "conflicted"]
    uniq = [q for q in pq if q["stratum"] == "unique"]
    arms = {}
    for arm in res["arms"]:
        if arm == "native_repeat":
            continue
        block = {
            "conflicted": cell(q["arms"][arm]["correct"] for q in conf),
            "unique": cell(q["arms"][arm]["correct"] for q in uniq),
            "conflicted_by_frame": split(conf, arm, lambda q: q["frame_condition"]),
            "conflicted_by_seen": split(conf, arm,
                                        lambda q: "seen" if q["seen"] else "unseen"),
            "conflicted_by_value_class": split(conf, arm, lambda q: vclass[q["relation_id"]]),
            "conflicted_by_value_type": split(conf, arm, lambda q: vtype[q["relation_id"]]),
            "stale_share": stale_share(pq, records, arm),
        }
        if arm != "native":
            block["deletions"] = {
                k: sorted({q["arms"][arm]["harm"][k] for q in pq})
                for k in ("n_deleted", "n_superseded", "n_harmful", "n_redundant", "n_other",
                          "n_superseded_missed")}
            block["superseded_in_store"] = res["n_superseded_in_store"]
            block["questions_with_reference_deleted"] = sum(
                q["arms"][arm]["target_deleted"] for q in pq)
        arms[arm] = block
    aa = res["aa"]
    checks = run["checks"]
    return {"model": run["llm"]["model"], "run": run["_path"], "store": run["store"]["tag"],
            "data_class": run["data_class"], "stamp": run["stamp"], "smoke": run["_smoke"],
            "n_questions": len(pq),
            "aa": {"n": aa["n"], "discordant": aa["b_native_only"] + aa["c_arm_only"],
                   "outputs_differ": res["aa_output_differs"]},
            "checks_failed": sorted(k for k, v in checks.items()
                                    if k != "all_ok" and not v["ok"]),
            "believable": bool(checks["all_ok"]) and not run["_smoke"],
            "arms": arms}


def _cell(c: dict) -> str:
    if not c["n"]:
        return "0/0"
    lo, hi = c["ci95"]
    return f"{c['correct']}/{c['n']} = {c['accuracy']:.3f}  [{lo:.3f}, {hi:.3f}]"


def format_report(rep: dict) -> str:
    L = [f"model {rep['model']}   store {rep['store']}   {rep['n_questions']} questions",
         rep["stamp"], f"run   {rep['run']}"]
    if rep["smoke"]:
        L.append("VERDICT: SMOKE RUN. Not a measurement of any model.")
    elif rep["checks_failed"]:
        L.append("VERDICT: NOT TO BE BELIEVED. Failed checks: " + ", ".join(rep["checks_failed"]))
    else:
        L.append("VERDICT: all checks passed.")
    L.append(f"A/A   discordant {rep['aa']['discordant']}/{rep['aa']['n']}   "
             f"(outputs differ on {rep['aa']['outputs_differ']})")
    nat = rep["arms"]["native"]
    L += ["", "native arm, accuracy with 95 % Wilson interval",
          f"  conflicted                    {_cell(nat['conflicted'])}"]
    for title, key in (("frame", "conflicted_by_frame"), ("relation", "conflicted_by_seen"),
                       ("value class", "conflicted_by_value_class"),
                       ("value type", "conflicted_by_value_type")):
        for g, c in nat[key].items():
            L.append(f"    {title + ' ' + g:<28}{_cell(c)}")
    s = nat["stale_share"]
    L.append("  wrong answers on conflicted that contain the superseded value: "
             + (f"{s['with_superseded_value']}/{s['wrong']} = {s['share']:.3f}  "
                f"[{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]" if s["wrong"] else "0/0"))
    L.append(f"  unique                        {_cell(nat['unique'])}")
    for arm, block in rep["arms"].items():
        if arm == "native":
            continue
        L += ["", f"arm {arm}",
              f"  conflicted                    {_cell(block['conflicted'])}",
              f"  unique                        {_cell(block['unique'])}",
              f"  deletions per page            {json.dumps(block['deletions'])}"
              f"  (superseded records in the store: {block['superseded_in_store']})",
              f"  questions whose reference record was deleted: "
              f"{block['questions_with_reference_deleted']}"]
    if rep["smoke"]:
        L = [SMOKE_MARK + line for line in L]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Table of a development-store run.")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--store-dir", default=None,
                    help="default: the directory recorded in each run")
    ap.add_argument("--allow-smoke", action="store_true")
    ap.add_argument("--json", default=None, help="also write the numbers to this file")
    args = ap.parse_args(argv)
    reports = []
    try:
        for path in args.runs:
            run = load_run(path, args.allow_smoke)
            reports.append(analyse(run, verify(run, args.store_dir)))
    except (Refused, _labels.LabelError, OSError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    print("\n\n".join(format_report(r) for r in reports))
    if args.json:
        if any(r["smoke"] for r in reports):
            print("REFUSED: no JSON is written for a smoke run", file=sys.stderr)
            return 2
        pathlib.Path(args.json).write_text(json.dumps(reports, indent=1) + "\n",
                                           encoding="utf-8")
    return 0 if all(r["believable"] or r["smoke"] for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())

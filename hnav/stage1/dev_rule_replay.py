"""Offline replay of the deletion rules on the two calibration stores.

Development measurement of 25 November 2026 (v2 candidates; nothing here is a
result of the paper). It asks one question: if the final step of the read gate
decided deletions per record (``hnav/core/supersession.py``) instead of per
connected component, how many superseded records would still be deleted and
how many keys would lose their current value?

OFFLINE TIER. Reads the fact list of a store and the parser's keys; never
reads a question or an answer. Only ``sh_6k`` and ``sh_32k`` are accepted:
``sh_64k`` is the confirmatory split and lines of other subsets in the pair
file are skipped by their id prefix without being parsed.

What the replay is, and is not
------------------------------
* Records: every fact of the store (``Conflict_Resolution.json``, the
  ``context`` field only), keyed by the validated parser
  (``conflict_analysis.parse``).
* Scored pairs: ``stage0_results/conflict_pairs/audit_candidates_cos080.jsonl.gz``,
  ALL pairs of the store at raw cosine >= 0.80 under the campaign embeddings
  (Qwen3-Embedding-4B float32 L8192). The similarity is RAW COSINE. No
  whitened cosine, slot-probe score or screen score is committed per pair, so
  the method's own screen is not replayed; the raw-cosine threshold stands in
  for it.
* Verification stand-ins (no NLI score is committed for these pairs;
  ``stage0_results/conflict_pairs/nli_preliminary/README.md`` says why):
    ``same_relation``  every pair of two different sentences in the same
                       relation template passes. This is the measured
                       blindness of the NLI check to subject identity (447 of
                       453 cross-key adversaries pass, ``GEO_PREREG.md``),
                       taken to its limit; it is harsher than the real check.
    ``oracle``         a pair passes only if it has the same key and different
                       values. The ceiling: verification with perfect identity.
    ``nli``            not available; recorded as such in the output.
* Graph scope: one graph over the WHOLE store. The method builds its graph on
  the retrieved pool of one question, a subset of the store, so the store
  graph has at least the edges any pool has. Counts here are per store, not
  per question, and are not comparable with ``n_suppressed_*`` of a run.

Ground truth (text only): a record is *superseded* when a later record of the
same key has a different value. A deletion is *harmful* when, for the key of
the deleted record, the newest surviving record no longer carries the key's
current value, or no record survives (same criterion as
``detector_gap.classify_drops``, reimplemented here and compared in the
tests). Every other deletion of a non-superseded record is *same-value*.

    python3 hnav/stage1/dev_rule_replay.py            # writes the committed files
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hnav.core.supersession import DEFAULT_MARGIN, RULES, plan_deletions  # noqa: E402

DATASET = REPO / ("In-Episode-Knowledge/INEP-KNOW/MemoryAgentBench/data/"
                  "Conflict_Resolution.json")
PAIRS = REPO / "stage0_results/conflict_pairs/audit_candidates_cos080.jsonl.gz"
OUT_DIR = REPO / "stage0_results/dev_method/rule_replay"

CALIBRATION = ("sh_6k", "sh_32k")
THRESHOLDS = tuple(round(0.80 + 0.02 * k, 2) for k in range(9))   # 0.80 .. 0.96
STAND_INS = ("same_relation", "oracle")
FACT_RE_LINE = re.compile(r"^\s*(\d+)\.\s+(.*)$", re.M)

# Relations whose VALUE is a person. Fixed by reading the 39 templates of
# conflict_analysis.py, before any replay number existed. "was performed by",
# "was created by" and "was developed by" take people, bands and companies and
# are counted as not person-valued.
PERSON_VALUED = frozenset({
    "The name of the current head of the | government is ",
    "The name of the current head of state in | is ",
    "The chief executive officer of | is ",
    "The chairperson of | is ",
    "The head coach of | is ",
    "The Governor of | is ",
    "The director of | is ",
    "The author of | is ",
    "The mother of | is ",
    "The father of | is ",
    "| is married to ",
    "|'s child is ",
    "| was founded by ",
})


def require_calibration(subset: str) -> None:
    if subset not in CALIBRATION:
        raise SystemExit(f" REFUSED: {subset!r} is not a calibration store "
                         f"{CALIBRATION}; the replay is development-only.")


# ── store ────────────────────────────────────────────────────────────────────
def build_store(context: str, parse) -> dict:
    """Records of one store from its raw fact list.

    ``serials``    serial of record i (store order)
    ``keys``       (relation, subject) or None when the fact does not parse
    ``objects``    value or None
    ``superseded`` indices with a later same-key record of a different value
    """
    serials, texts, keys, objects = [], [], [], []
    for num, txt in FACT_RE_LINE.findall(context):
        p = parse(txt)
        serials.append(int(num))
        texts.append(txt)
        keys.append((p[0], p[1]) if p else None)
        objects.append(p[2] if p else None)
    if len(set(serials)) != len(serials):
        raise ValueError("duplicate serial in the store")
    members: dict[tuple, list[int]] = {}
    for i, k in enumerate(keys):
        if k is not None:
            members.setdefault(k, []).append(i)
    for rows in members.values():
        rows.sort(key=serials.__getitem__)
    superseded = set()
    for rows in members.values():
        for a, i in enumerate(rows):
            if any(objects[j] != objects[i] for j in rows[a + 1:]):
                superseded.add(i)
    return {"serials": serials, "texts": texts, "keys": keys,
            "objects": objects, "members": members, "superseded": superseded,
            "index": {s: i for i, s in enumerate(serials)}}


def load_store(subset: str, dataset: Path = DATASET) -> dict:
    require_calibration(subset)
    from hnav.labeling.conflict_analysis import parse   # validated; never rewritten
    want = f"factconsolidation_{subset}"
    for item in json.loads(dataset.read_text(encoding="utf-8")):
        name = item["metadata"]["qa_pair_ids"][0].rsplit("_no", 1)[0]
        if name == want:
            return build_store(item["context"], parse)   # context only
    raise SystemExit(f" store {want!r} not found in {dataset}")


def load_pairs(subset: str, store: dict, path: Path = PAIRS) -> list[tuple[int, int, float]]:
    """``(i, j, raw cosine)`` for every committed pair of the store. Lines of
    other subsets are skipped on their id prefix, unparsed."""
    require_calibration(subset)
    prefix = f'{{"pair_id": "{subset}:'
    out = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith(prefix):
                continue
            d = json.loads(line)
            i = store["index"][int(d["fact_a_id"].split(":")[1])]
            j = store["index"][int(d["fact_b_id"].split(":")[1])]
            out.append((i, j, float(d["cosine_similarity"])))
    return out


# ── verification stand-ins ───────────────────────────────────────────────────
def passes(store: dict, i: int, j: int, stand_in: str) -> bool:
    ki, kj = store["keys"][i], store["keys"][j]
    if ki is None or kj is None:
        return False
    if stand_in == "same_relation":
        return ki[0] == kj[0] and store["texts"][i] != store["texts"][j]
    if stand_in == "oracle":
        return ki == kj and store["objects"][i] != store["objects"][j]
    raise ValueError(f"stand_in={stand_in!r} not in {STAND_INS}")


# ── scoring ──────────────────────────────────────────────────────────────────
def classify(store: dict, drop: set[int]) -> dict[int, str]:
    """index -> 'superseded' | 'same_value' | 'harmful' for every deletion."""
    out: dict[int, str] = {}
    per_key: dict[tuple, list[int]] = {}
    for i in drop:
        if store["keys"][i] is None:
            out[i] = "harmful"              # unparsed: no defensible reasoning
        else:
            per_key.setdefault(store["keys"][i], []).append(i)
    for key, dropped in per_key.items():
        rows = store["members"][key]
        survivors = [i for i in rows if i not in drop]
        current = store["objects"][rows[-1]]
        if not survivors or store["objects"][survivors[-1]] != current:
            for i in dropped:
                out[i] = "harmful"
        else:
            for i in dropped:
                out[i] = ("superseded" if i in store["superseded"]
                          else "same_value")
    return out


def _blank() -> dict:
    return {"n_superseded_in_store": 0, "n_deleted": 0, "superseded_deleted": 0,
            "harmful": 0, "same_value": 0}


def score(store: dict, drop: set[int]) -> dict:
    """Totals, plus the same split by relation and by value type."""
    cls = classify(store, drop)
    total = _blank()
    by_rel: dict[str, dict] = {}
    by_type = {"person_valued": _blank(), "other_valued": _blank()}

    def cells(i):
        rel = store["keys"][i][0] if store["keys"][i] else "(unparsed)"
        typ = "person_valued" if rel in PERSON_VALUED else "other_valued"
        return total, by_rel.setdefault(rel, _blank()), by_type[typ]

    for i in store["superseded"]:
        for c in cells(i):
            c["n_superseded_in_store"] += 1
    field = {"superseded": "superseded_deleted", "harmful": "harmful",
             "same_value": "same_value"}
    for i, what in cls.items():
        for c in cells(i):
            c["n_deleted"] += 1
            c[field[what]] += 1

    harmed = {store["keys"][i] for i, w in cls.items()
              if w == "harmful" and store["keys"][i] is not None}
    erased = {k for k in harmed
              if all(i in drop for i in store["members"][k])}
    for c in [total, *by_rel.values(), *by_type.values()]:
        n = c["n_superseded_in_store"]
        c["recall"] = (c["superseded_deleted"] / n) if n else None
    total["keys_harmed"] = len(harmed)
    # harmful deletions of a record that is the ONLY record of its key: no
    # graph rule can tell these from a true two-version key by its own edges
    total["harmful_single_record_key"] = sum(
        1 for i, w in cls.items() if w == "harmful"
        and store["keys"][i] is not None
        and len(store["members"][store["keys"][i]]) == 1)
    total["keys_erased"] = len(erased)
    return {"total": total, "by_value_type": by_type,
            "by_relation": {r: by_rel[r] for r in sorted(by_rel)}}


def replay_store(store: dict, pairs, thresholds=THRESHOLDS, rules=RULES,
                 stand_ins=STAND_INS, margin: float = DEFAULT_MARGIN) -> dict:
    cells = []
    for stand_in in stand_ins:
        ok = [(i, j, c) for i, j, c in pairs if passes(store, i, j, stand_in)]
        for thr in thresholds:
            edges = [e for e in ok if e[2] >= thr]
            n_cross = sum(store["keys"][i] != store["keys"][j] for i, j, _ in edges)
            for rule in rules:
                drop = plan_deletions(store["serials"], edges, rule, margin=margin)
                cells.append({"stand_in": stand_in, "threshold": thr,
                              "rule": rule, "n_edges": len(edges),
                              "n_edges_cross_key": n_cross,
                              **score(store, drop)})
    n_keys = len(store["members"])
    return {"n_records": len(store["serials"]),
            "n_unparsed": sum(k is None for k in store["keys"]),
            "n_keys": n_keys,
            "n_keys_multi_record": sum(len(v) > 1 for v in store["members"].values()),
            "n_keys_three_or_more": sum(len(v) > 2 for v in store["members"].values()),
            "n_superseded": len(store["superseded"]),
            "n_pairs_cos080": len(pairs),
            "cells": cells}


# ── report ───────────────────────────────────────────────────────────────────
def _cell(res, stand_in, thr, rule):
    for c in res["cells"]:
        if (c["stand_in"], c["threshold"], c["rule"]) == (stand_in, thr, rule):
            return c
    raise KeyError((stand_in, thr, rule))


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}"


STAND_IN_TITLE = {
    "same_relation": "stand-in `same_relation` (every same-relation pair of "
                     "different sentences passes; harsher than the NLI check)",
    "oracle": "stand-in `oracle` (same key, different value; the ceiling)",
}


def format_summary(payload: dict) -> str:
    L = ["# Deletion-rule replay on the calibration stores (development)",
         "",
         "Written by `hnav/stage1/dev_rule_replay.py` on 25 November 2026 from "
         "committed data only. Development measurement for the v2 candidates; "
         "not a result of the paper. Stores: sh_6k and sh_32k (calibration). "
         "sh_64k was not read.",
         "",
         "**How to read every number below.** Similarity is RAW cosine "
         "(Qwen3-Embedding-4B, `audit_candidates_cos080.jsonl.gz`); no whitened "
         "or screen score is committed per pair, so the method's own screen is "
         "not replayed. The graph is built over the whole store, not over the "
         "retrieved pool of a question. No NLI score is committed for these "
         "pairs, so stand-in (a) is absent; each table names the stand-in it "
         "used. Keys and values come from the validated template parser.",
         "",
         "Cell format in the main tables: **superseded records deleted / "
         "harmful deletions / same-value deletions**. Recall = superseded "
         "deleted over all superseded records of the store (records with a "
         "later record of the same key and a different value). Harmful = the "
         "key of the deleted record is left without its current value.",
         ""]
    rules = payload["rules"]
    for subset in [x for x in CALIBRATION if x in payload["stores"]]:
        res = payload["stores"][subset]
        L += [f"## {subset}",
              "",
              f"{res['n_records']} records ({res['n_unparsed']} unparsed), "
              f"{res['n_keys']} keys, {res['n_keys_multi_record']} with more "
              f"than one record, {res['n_keys_three_or_more']} with three or "
              f"more; {res['n_superseded']} superseded records; "
              f"{res['n_pairs_cos080']} pairs at raw cosine >= 0.80.",
              ""]
        for stand_in in payload["stand_ins"]:
            L += [f"### {subset}, {STAND_IN_TITLE[stand_in]}", "",
                  "| cos >= | edges (cross-key) | " + " | ".join(rules) + " |",
                  "| --- | ---: | " + " | ".join("---:" for _ in rules) + " |"]
            for thr in payload["thresholds"]:
                c0 = _cell(res, stand_in, thr, rules[0])
                row = [f"{thr:.2f}", f"{c0['n_edges']} ({c0['n_edges_cross_key']})"]
                for rule in rules:
                    t = _cell(res, stand_in, thr, rule)["total"]
                    row.append(f"{t['superseded_deleted']} / {t['harmful']} / "
                               f"{t['same_value']}")
                L.append("| " + " | ".join(row) + " |")
            L += ["", f"Recall (%) of the same cells, {subset}, `{stand_in}`:", "",
                  "| cos >= | " + " | ".join(rules) + " |",
                  "| --- | " + " | ".join("---:" for _ in rules) + " |"]
            for thr in payload["thresholds"]:
                L.append("| " + " | ".join(
                    [f"{thr:.2f}"] + [_pct(_cell(res, stand_in, thr, r)["total"]["recall"])
                                      for r in rules]) + " |")
            L.append("")
        L += [f"### {subset}, keys harmed (keys erased) under `same_relation`", "",
              "A key is harmed when it is left without its current value, "
              "erased when no record of it survives.", "",
              "| cos >= | " + " | ".join(rules) + " |",
              "| --- | " + " | ".join("---:" for _ in rules) + " |"]
        for thr in payload["thresholds"]:
            row = [f"{thr:.2f}"]
            for rule in rules:
                t = _cell(res, "same_relation", thr, rule)["total"]
                row.append(f"{t['keys_harmed']} ({t['keys_erased']})")
            L.append("| " + " | ".join(row) + " |")
        L += ["", f"### {subset}, by value type under `same_relation`", "",
              "Person-valued: the 13 relations listed in `PERSON_VALUED` of "
              "the script. Cell: superseded deleted of superseded in store "
              "(recall %) / harmful.", "",
              "| cos >= | value type | " + " | ".join(rules) + " |",
              "| --- | --- | " + " | ".join("---:" for _ in rules) + " |"]
        for thr in payload["thresholds"]:
            for typ in ("person_valued", "other_valued"):
                row = [f"{thr:.2f}", typ.replace("_", "-")]
                for rule in rules:
                    b = _cell(res, "same_relation", thr, rule)["by_value_type"][typ]
                    row.append(f"{b['superseded_deleted']}/{b['n_superseded_in_store']}"
                               f" ({_pct(b['recall'])}) / {b['harmful']}")
                L.append("| " + " | ".join(row) + " |")
        L.append("")
        thr = payload["relation_table_threshold"]
        L += [f"### {subset}, by relation at cos >= {thr:.2f} under `same_relation`",
              "",
              f"The threshold {thr:.2f} is the middle of the grid, shown as an "
              "example; every threshold is in `rule_replay.json`. Cell: "
              "superseded deleted / harmful / same-value; `sup.` is the number "
              "of superseded records of the relation in the store; (P) marks a "
              "person-valued relation.", "",
              "| relation | sup. | " + " | ".join(rules) + " |",
              "| --- | ---: | " + " | ".join("---:" for _ in rules) + " |"]
        rels = sorted({r for rule in rules for r in
                       _cell(res, "same_relation", thr, rule)["by_relation"]})
        for rel in rels:
            first = None
            row = []
            for rule in rules:
                b = _cell(res, "same_relation", thr, rule)["by_relation"].get(rel)
                b = b or _blank()
                first = first if first is not None else b["n_superseded_in_store"]
                row.append(f"{b['superseded_deleted']} / {b['harmful']} / "
                           f"{b['same_value']}")
            mark = " (P)" if rel in PERSON_VALUED else ""
            L.append(f"| `{rel.strip()}`{mark} | {first} | " + " | ".join(row) + " |")
        L.append("")
    return "\n".join(L)


def run(subsets=CALIBRATION) -> dict:
    stores = {}
    for subset in subsets:
        store = load_store(subset)
        stores[subset] = replay_store(store, load_pairs(subset, store))
    return {
        "what": "development replay of deletion rules on calibration stores; "
                "not a result of the paper",
        "producer": "hnav/stage1/dev_rule_replay.py",
        "date": "2026-11-25",
        "similarity": "raw cosine, Qwen3-Embedding-4B float32 L8192, "
                      "audit_candidates_cos080.jsonl.gz",
        "graph_scope": "whole store (the method builds its graph per "
                       "retrieved pool)",
        "inputs": {"pairs_sha256": hashlib.sha256(PAIRS.read_bytes()).hexdigest(),
                   "dataset_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest()},
        "stand_ins": list(STAND_INS),
        "stand_in_nli": "not available: no NLI score is committed for these pairs",
        "rules": list(RULES),
        "nearest_margin": DEFAULT_MARGIN,
        "thresholds": list(THRESHOLDS),
        "relation_table_threshold": 0.88,
        "person_valued_relations": sorted(PERSON_VALUED),
        "stores": stores,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--subsets", nargs="+", default=list(CALIBRATION))
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)
    for s in args.subsets:
        require_calibration(s)
    payload = run(tuple(args.subsets))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "rule_replay.json").write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    tables = format_summary(payload)
    (args.out_dir / "REPLAY_TABLES.md").write_text(tables + "\n", encoding="utf-8")
    print(f" wrote {args.out_dir / 'rule_replay.json'} and REPLAY_TABLES.md")


if __name__ == "__main__":
    main()

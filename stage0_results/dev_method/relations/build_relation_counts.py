"""Core conflict pairs of the benchmark per relation.  [offline, stdlib only]

Reads the committed gold conflict dataset and the strict-conflict decision
table; changes neither. Writes ``benchmark_relation_counts.csv`` and
``benchmark_relation_counts_summary.json`` beside this file. The table is the
source of the relation choice in ``paper/PROTOCOL_TESTSET_DESIGN.md`` section 1
(person-valued share, which relations are kept and which replace the dropped
ones). It counts pairs per relation; it reads no model output and no score.

``value_type`` is a hand classification of what the relation's value is in the
benchmark: ``person`` when the value is normally a person (for "was performed
by", "was created by" and "was founded by" occasionally a group), ``other``
otherwise. ``group`` and ``kind`` come from the decision table (A and B are
single, C is multi).

    python3 stage0_results/dev_method/relations/build_relation_counts.py
"""
from __future__ import annotations

import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
GOLD = REPO / "stage0_results/conflict_pairs/gold_conflict_dataset.jsonl.gz"
DECISIONS = REPO / "stage0_results/conflict_pairs/strict_review/decision_table.csv"
SUBSETS = ("sh_6k", "sh_32k", "sh_64k")

PERSON_VALUED = {
    "The author of | is", "was founded by", "was created by", "is married to",
    "was performed by", "The chief executive officer of | is", "The chairperson of | is",
    "The name of the current head of the | government is",
    "The name of the current head of state in | is", "The director of | is",
    "'s child is", "The head coach of | is", "The Governor of | is",
}


def phrase(parser_relation: str) -> str:
    """Parser relation ('| was born in the city of ') -> decision-table wording."""
    rel = parser_relation.strip()
    return rel[1:].strip() if rel.startswith("|") else rel


def main() -> None:
    groups = {}
    with open(DECISIONS, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["group"] in ("A", "B", "C"):
                for part in row["relation"].split(" / "):
                    groups[part.strip()] = row["group"]

    core = defaultdict(Counter)
    update_by_group = Counter()
    n_core = n_update = 0
    with gzip.open(GOLD, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["tier"] not in ("core", "update_only_fork"):
                continue
            a, b = r["parser"]["fact_a_parsed"], r["parser"]["fact_b_parsed"]
            assert a["relation"] == b["relation"], r["pair_id"]
            rel = phrase(a["relation"])
            assert r["gold_update"] is True
            n_update += 1
            update_by_group[groups[rel]] += 1
            if r["tier"] == "core":
                n_core += 1
                core[rel][r["subset"]] += 1

    assert PERSON_VALUED <= set(core), sorted(PERSON_VALUED - set(core))
    rows = []
    for rel, by in core.items():
        total = sum(by.values())
        rows.append({
            "relation": rel,
            "core_pairs": total,
            **{s: by.get(s, 0) for s in SUBSETS},
            "calibration_pairs": by.get("sh_6k", 0) + by.get("sh_32k", 0),
            "value_type": "person" if rel in PERSON_VALUED else "other",
            "group": groups[rel],
            "kind": "multi" if groups[rel] == "C" else "single",
        })
    rows.sort(key=lambda r: (-r["core_pairs"], r["relation"]))
    with open(HERE / "benchmark_relation_counts.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    person = sum(r["core_pairs"] for r in rows if r["value_type"] == "person")
    person_cal = sum(r["calibration_pairs"] for r in rows if r["value_type"] == "person")
    cal = sum(r["calibration_pairs"] for r in rows)
    multi_core = sum(r["core_pairs"] for r in rows if r["kind"] == "multi")
    summary = {
        "source": "stage0_results/conflict_pairs/gold_conflict_dataset.jsonl.gz",
        "relations_with_core_pairs": len(rows),
        "core_pairs": n_core,
        "core_pairs_person_valued": person,
        "core_share_person_valued": round(person / n_core, 4),
        "calibration_core_pairs": cal,
        "calibration_core_pairs_person_valued": person_cal,
        "calibration_core_share_person_valued": round(person_cal / cal, 4),
        "core_pairs_multi_valued": multi_core,
        "core_share_multi_valued": round(multi_core / n_core, 4),
        "update_conflicts": n_update,
        "update_conflicts_note": "tiers core + update_only_fork, i.e. every pair with gold_update",
        "update_conflicts_multi_valued": update_by_group["C"],
        "update_share_multi_valued": round(update_by_group["C"] / n_update, 4),
        "update_conflicts_by_group": dict(sorted(update_by_group.items())),
    }
    (HERE / "benchmark_relation_counts_summary.json").write_text(
        json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

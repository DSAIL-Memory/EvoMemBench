"""A toy generated store on disk, for the tests of the custom-store run path.

The run path depends on the FILES a store consists of (``store.txt``,
``questions.jsonl``, ``labels.csv``, ``manifest.json``; the contract of
``paper/PROTOCOL_TESTSET_DESIGN.md`` §7 and §8), not on how the generator makes
them. So the store used by most tests is written here, directly in that format,
from the toy registry's relations and pools: 30 conflicted keys (half in one
frame, half in two), 10 unique keys, 30 look-alikes and 12 other facts, 112
records, the composition of the toy registry. The tests then hold their
expectations against ``build_store()``'s record list, which is independent of
the code under test. One test in ``test_genset_export_item.py`` goes through the
generator itself (planner, stand-in rewording, assembler).

The chunker is a stand-in too (``joiner``): the laptop the tests run on has
neither nltk nor tiktoken, and what the code under test must cope with is the
SHAPE of the benchmark's chunks: sentences joined by single spaces, a budget per
chunk, and now and then a serial left at the end of the chunk before its
sentence.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import random
from pathlib import Path

from hnav.labeling.counterfactual import normalize_answer
from hnav.labeling.genset import export_benchmark_item as exp
from hnav.labeling.genset.registry import compatible, load_registry

REPO = Path(__file__).resolve().parents[2]
TOY = REPO / "hnav/tests/fixtures/genset_toy"
SEED = 314
PER_CHUNK = 13            # 1 header + 112 records = 113 lines -> 9 chunks
HEADER = "Here is a list of facts:"
LABEL_COLUMNS = ("serial", "record_id", "role", "key_id", "relation_id", "seen", "subject",
                 "value", "frame_condition", "level", "lookalike_of", "shares",
                 "rewording_source", "flagged")
FIRST = ("Alba", "Bruno", "Cleo", "Dario", "Edda", "Falk", "Gerda", "Hugo", "Ilse", "Jorn",
         "Karla", "Ludo")
LAST = ("Tamsin", "Urquhart", "Vellacott", "Wintour", "Yarrow", "Zennor", "Quillfeather",
        "Penhale", "Oxenford", "Nancarrow")
L2_FRAME = "The register states that "


def joiner(per: int = PER_CHUNK, dangling: bool = False):
    """A chunker with the benchmark's output shape: ``per`` lines per chunk, joined
    by spaces. With ``dangling`` the serial of each chunk's first record is left
    at the end of the chunk before it, as punkt and the token budget can do."""
    def chunk(context: str, chunk_size: int):
        lines = [ln for ln in context.split("\n") if ln]
        groups = [lines[i:i + per] for i in range(0, len(lines), per)]
        if dangling:
            for a, b in zip(groups, groups[1:]):
                serial, rest = b[0].split(". ", 1)
                a.append(serial + ".")
                b[0] = rest
        return [" ".join(g) for g in groups], False
    return chunk


def fallback_chunker(context: str, chunk_size: int):
    return [context], True


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_store() -> tuple[list[dict], dict[str, str]]:
    """``(records in serial order, {file name: text})`` of the toy store."""
    reg = load_registry(TOY)
    rels = reg.relations_for("test")
    names = iter(f"{a} {b}" for b in LAST for a in FIRST)
    records: list[dict] = []
    n_key = 0

    def sentence(rel, subject, value, level):
        s = rel.sentence(subject, value)
        return s if level == "L1" else L2_FRAME + s

    def add(role, rel, subject, value, level, key_id=None, frame="none", lookalike_of=None,
            shares=None):
        nonlocal n_key
        if key_id is None:
            n_key += 1
            key_id = f"k{n_key:04d}"
        records.append({
            "record_id": f"t{len(records) + 1:04d}", "role": role, "key_id": key_id,
            "relation_id": rel.id, "seen": reg.seen_flag(rel, "test"), "subject": subject,
            "value": value, "frame_condition": frame, "level": level,
            "lookalike_of": lookalike_of, "shares": shares,
            "questioned": role in ("old", "new", "unique"),
            "text": sentence(rel, subject, value, level)})
        return records[-1]

    def apart(a, b):
        """Two values the scorer can tell apart: after ITS normalisation (which drops
        articles, so that "A plus" becomes "plus") neither lies inside the other."""
        na, nb = normalize_answer(a), normalize_answer(b)
        return bool(na and nb) and na not in nb and nb not in na and compatible(a, b)

    def pair_of(values, j):
        for shift in range(len(values)):
            old = values[(j + shift) % len(values)]
            for step in range(1, len(values)):
                new = values[(j + shift + step) % len(values)]
                if apart(old, new):
                    return old, new
        raise AssertionError("the toy pool has no pair the scorer can tell apart")

    conflicted = []
    for rel in rels:
        values = reg.pool_values(rel.pool, "test")
        for j in range(6):                               # 6 conflicted keys per relation
            subject = next(names)
            old_v, new_v = pair_of(values, j)
            same = j % 2 == 0
            old_level = "L1" if j % 4 < 2 else "L2"
            new_level = old_level if same else ("L2" if old_level == "L1" else "L1")
            frame = "same" if same else "different"
            old = add("old", rel, subject, old_v, old_level, frame=frame)
            new = add("new", rel, subject, new_v, new_level, key_id=old["key_id"], frame=frame)
            conflicted.append((rel, old, new, values))
        for j in range(2):                               # 2 unique keys per relation
            add("unique", rel, next(names), values[(3 * j + 1) % len(values)], "L1")
    for n, (rel, old, new, values) in enumerate(conflicted):
        shares = ("old", "new", "none", "none")[n % 4]
        if shares == "none":
            value = next(v for v in values if v not in (old["value"], new["value"]))
        else:
            value = (old if shares == "old" else new)["value"]
        add("lookalike", rel, next(names), value, "L1" if n % 2 else "L2",
            lookalike_of=old["key_id"], shares=shares)
    for n in range(12):                                  # a second fact about a questioned subject
        rel, old, new, _ = conflicted[2 * n]
        other = next(r for r in rels if r.id != rel.id)
        taken = (old["value"], new["value"])
        value = next(v for v in reg.pool_values(other.pool, "test")
                     if all(compatible(v, t) and v != t for t in taken))
        add("other", other, old["subject"], value, "L1")

    order = list(range(len(records)))
    random.Random(SEED).shuffle(order)
    for position, i in enumerate(order):
        records[i]["position"] = position
    for _, old, new, _ in conflicted:                    # the old version takes the lower serial
        if old["position"] > new["position"]:
            old["position"], new["position"] = new["position"], old["position"]
    records.sort(key=lambda r: r["position"])

    store = HEADER + "\n" + "".join(f"{r['position']}. {r['text']}\n" for r in records)
    top: dict[str, dict] = {}
    serials: dict[str, list[int]] = {}
    for r in records:
        if r["questioned"]:
            serials.setdefault(r["key_id"], []).append(r["position"])
            top[r["key_id"]] = r                         # serial order: the last one wins
    questions = []
    for n, key_id in enumerate(sorted(top), start=1):
        r = top[key_id]
        questions.append({
            "question_id": f"test-q{n:04d}", "key_id": key_id, "relation_id": r["relation_id"],
            "seen": r["seen"], "stratum": "unique" if r["role"] == "unique" else "conflicted",
            "frame_condition": r["frame_condition"],
            "question": reg.relation(r["relation_id"]).ask(r["subject"]),
            "answer": r["value"], "answer_serial": r["position"],
            "serials": sorted(serials[key_id])})
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(LABEL_COLUMNS)
    for r in records:
        w.writerow([r["position"], r["record_id"], r["role"], r["key_id"], r["relation_id"],
                    "yes" if r["seen"] else "no", r["subject"], r["value"],
                    r["frame_condition"], r["level"], r["lookalike_of"] or "",
                    r["shares"] or "", "model", "no"])
    files = {"store.txt": store,
             "questions.jsonl": "".join(json.dumps(q, ensure_ascii=False) + "\n"
                                        for q in questions),
             "labels.csv": buf.getvalue()}
    files["manifest.json"] = json.dumps({
        "store": "test", "split": "test", "seed": SEED, "registered_commit": None,
        "registry_sha256": reg.sha256,
        "files": {name: _sha(text) for name, text in files.items()},
        "counts": {"records": len(records), "questions": len(questions)}}, indent=1) + "\n"
    return records, files


def write_store(directory: Path, chunker=None, export: bool = True) -> dict:
    """Write the toy store into ``directory``; returns its records by serial."""
    records, files = build_store()
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (directory / name).write_text(text, encoding="utf-8", newline="")
    if export:
        item = exp.export(directory, TOY, chunker=chunker or joiner())
        (directory / exp.ITEM_NAME).write_text(exp.dumps(item), encoding="utf-8", newline="")
    return {r["position"]: r for r in records}

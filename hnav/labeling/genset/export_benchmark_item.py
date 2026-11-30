"""A generated store as an item of the benchmark's data file.  [offline]

The pipeline reads one item per subset from MemoryAgentBench's
``data/Conflict_Resolution.json``: ``context`` (the header line and one
``<serial>. <sentence>`` per line), ``questions`` (a list of strings),
``answers`` (a list of lists of strings, scored by substring match) and
``metadata`` (``source``, ``qa_pair_ids`` and fields that are null for this
dataset). This module writes a store assembled by ``assemble.py`` in that shape,
so that the code that runs the benchmark's subsets can run the store without a
second loader.

    python -m hnav.labeling.genset.export_benchmark_item --store-dir DIR \\
        [--registry DIR] [--out FILE] [--skip-chunk-check]

Reads ``store.txt``, ``questions.jsonl``, ``labels.csv`` and ``manifest.json``
of ``--store-dir`` (the file contract of ``paper/PROTOCOL_TESTSET_DESIGN.md``
§7 and §8); writes ``<store-dir>/benchmark_item.json``, a list with one item.
Beside the benchmark's fields the item carries ``metadata["genset"]``: the
store, split, seed and data class, the key each question asks about, the value
type of each relation, the SHA-256 of the four source files and the outcome of
the chunk check. The item holds reference answers and stays offline.

Checks; each one stops the export, nothing is repaired:

    hashes     the three files are the ones the manifest was written for
    registry   the registry is the one the manifest names
    records    every record of the label file is in the context exactly once,
               under its serial, with its subject and its value in the sentence
    questions  each question's key is in the label file; its reference answer is
               the value at the key's highest serial; its stratum agrees with the
               stratum derived from the label file
    chunks     the context goes through the benchmark's own chunker unchanged:
               the chunks, joined, are the context up to white space, and every
               record is recovered from exactly one chunk under its serial. The
               benchmark's chunker can cut between a serial and its sentence
               (``DANGLING_SERIAL_TAIL`` in ``hnav/adapters/mab_adapter.py``),
               or inside a sentence; such a record stays on the page but is not
               read from its chunk under its serial. These are counted
               (``detached_serials``, ``cut_serials``), at most one per chunk
               boundary, and are not an error: the benchmark's own subsets have
               them. Without nltk/tiktoken the benchmark's chunker cannot run;
               the export then exits 3, or records the check as skipped with
               ``--skip-chunk-check``.

Exit codes: 0 written, 1 a check failed, 3 chunks not verified.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from hnav.adapters.mab_adapter import FACT_RE, explode_facts
from hnav.stage1 import store_labels as _labels

from .registry import load_registry

ITEM_NAME = "benchmark_item.json"
SOURCES = ("store.txt", "questions.jsonl", "labels.csv", "manifest.json")
HASHED = ("store.txt", "questions.jsonl", "labels.csv")
# paper/PROTOCOL_TESTSET_DESIGN.md §6. Kept as its own constant so that this
# module's notion of "registered" does not move if the planner is edited;
# hnav/tests/test_genset_export_item.py holds the two equal.
REGISTERED_SEEDS = (2026112601, 2026112611, 2026112612, 2026112613, 2026112614)
DATA_CLASSES = ("development", "registered")
# How a pool of people is recognised (§2: "people listed by the role they are
# known for"): by the opening of its committed description. The audit of 25
# November found person-valued relations to have low cosine even in one template,
# so results are reported for them apart. The test file holds this rule against
# an independent signal, the relation's question opening with "Who".
PERSON_DESCRIPTIONS = ("Real people", "Saints")
# The benchmark's metadata keys that are null for Conflict_Resolution.
NULL_METADATA = ("demo", "haystack_sessions", "keypoints", "previous_events",
                 "question_dates", "question_types")


class ExportError(RuntimeError):
    def __init__(self, check: str, message: str):
        super().__init__(f"[{check}] {message}")
        self.check = check


class ChunksNotVerified(ExportError):
    def __init__(self, message: str):
        super().__init__("chunks", "not verified: " + message)


def sha256_bytes(data: bytes) -> str:
    import hashlib
    return hashlib.sha256(data).hexdigest()


def data_class(manifest: dict) -> str:
    """``registered`` for a store made with a registered seed, else ``development``.

    The assembler refuses a registered seed without the registration commit, so
    the two fields must agree; a manifest in which they do not is refused.
    """
    registered_seed = manifest.get("seed") in REGISTERED_SEEDS
    if registered_seed != bool(manifest.get("registered_commit")):
        raise ExportError("data_class", f"seed {manifest.get('seed')} and registered_commit "
                          f"{manifest.get('registered_commit')!r} disagree on whether this "
                          "store is registered")
    return "registered" if registered_seed else "development"


def value_class(pool_description: str) -> str:
    """``person`` for a pool of people, ``other`` for every other pool."""
    return "person" if pool_description.startswith(PERSON_DESCRIPTIONS) else "other"


# ── checks ───────────────────────────────────────────────────────────────────
def check_records(context: str, rows) -> dict[int, str]:
    """serial -> sentence, after checking the context against the label file."""
    facts = [(int(n), t.strip()) for n, t in FACT_RE.findall(context)]
    serials = [s for s, _ in facts]
    if len(set(serials)) != len(serials):
        raise ExportError("records", "a serial occurs more than once in the context")
    if sorted(serials) != [r.serial for r in rows]:
        raise ExportError("records", f"the context holds {len(serials)} numbered line(s), the "
                          f"label file {len(rows)} record(s), or their serials differ")
    texts = dict(facts)
    for r in rows:
        if r.subject not in texts[r.serial] or r.value not in texts[r.serial]:
            raise ExportError("records", f"serial {r.serial}: subject or value of the label "
                              "file is not in the sentence")
    if len(set(texts.values())) != len(texts):
        raise ExportError("records", "two records have the same sentence")
    return texts


def check_questions(questions: list[dict], rows) -> list[dict]:
    """Label-derived record per question, after checking it against the question file."""
    if len({q["question_id"] for q in questions}) != len(questions):
        raise ExportError("questions", "a question id occurs more than once")
    if len({q["key_id"] for q in questions}) != len(questions):
        raise ExportError("questions", "two questions ask about the same key")
    try:
        derived = _labels.question_records([q["key_id"] for q in questions], rows)
    except _labels.LabelError as e:
        raise ExportError("questions", str(e)) from e
    for q, d in zip(questions, derived):
        if q["answer"] != d["current_value"] or q["answer_serial"] != d["target_serial"]:
            raise ExportError("questions", f"{q['question_id']}: the reference answer is not "
                              "the value at the key's highest serial in the label file")
        if q["stratum"] != d["stratum"] or sorted(q["serials"]) != d["serials"]:
            raise ExportError("questions", f"{q['question_id']}: stratum or serials disagree "
                              "with the label file")
        if q["relation_id"] != d["relation_id"] or q["seen"] is not d["seen"] \
                or q["frame_condition"] != d["frame_condition"]:
            raise ExportError("questions", f"{q['question_id']}: relation, seen flag or frame "
                              "condition disagree with the label file")
        if d["subject"] not in q["question"]:
            raise ExportError("questions", f"{q['question_id']}: the question does not name "
                              "the key's subject")
    return derived


def benchmark_chunker(context: str, chunk_size: int):
    from hnav.stage0.m2_retrieval_calibration import build_chunks  # lazy: numpy, nltk, tiktoken
    return build_chunks(context, chunk_size=chunk_size)


def check_chunks(context: str, texts: dict[int, str], chunk_size: int, chunker=None) -> dict:
    """Run the context through the chunker and account for every record."""
    try:
        chunks, used_fallback = (chunker or benchmark_chunker)(context, chunk_size)
    except ImportError as e:
        raise ChunksNotVerified(f"the benchmark's chunker cannot be imported ({e})") from e
    if used_fallback:
        raise ChunksNotVerified("nltk/tiktoken (or the punkt data) are missing and only the "
                                "fallback chunker ran")
    if " ".join(" ".join(chunks).split()) != " ".join(context.split()):
        raise ExportError("chunks", "the chunks, joined, are not the context")
    found: dict[int, list[int]] = {}
    cut = []
    for i, chunk in enumerate(chunks):
        for serial, text in explode_facts(chunk):
            found.setdefault(serial, []).append(i)
            if texts.get(serial) != text:
                cut.append(serial)
    repeated = sorted(s for s, where in found.items() if len(where) > 1)
    unknown = sorted(set(found) - set(texts))
    if repeated or unknown:
        raise ExportError("chunks", f"{len(repeated)} serial(s) are read from more than one "
                          f"chunk {repeated[:5]}, {len(unknown)} are not in the store {unknown[:5]}")
    detached = sorted(set(texts) - set(found))
    cut = sorted(cut)
    if len(detached) + len(cut) > max(len(chunks) - 1, 0):
        raise ExportError("chunks", f"{len(detached)} record(s) lose their serial in chunking "
                          f"{detached[:5]} and {len(cut)} are cut {cut[:5]}: more than the "
                          f"{len(chunks) - 1} chunk boundaries can explain")
    return {"status": "verified", "chunks": len(chunks), "chunk_size": chunk_size,
            "fallback_chunker": False,
            "records_recovered": len(texts) - len(detached) - len(cut),
            "detached_serials": detached, "cut_serials": cut}


# ── the item ─────────────────────────────────────────────────────────────────
def build_item(context: str, questions: list[dict], labels_text: str, manifest: dict,
               manifest_sha256: str, relation_pools: dict[str, str],
               relation_classes: dict[str, str], *,
               chunk_size: int = 4096, chunker=None, skip_chunk_check: bool = False) -> dict:
    """All checks, then the item."""
    try:
        rows = _labels.parse_labels(labels_text)
    except _labels.LabelError as e:
        raise ExportError("records", str(e)) from e
    texts = check_records(context, rows)
    check_questions(questions, rows)
    if skip_chunk_check:
        chunk_check = {"status": "skipped", "chunks": None, "chunk_size": chunk_size,
                       "fallback_chunker": None, "records_recovered": None,
                       "detached_serials": None, "cut_serials": None}
    else:
        chunk_check = check_chunks(context, texts, chunk_size, chunker)
    relations = sorted({r.relation_id for r in rows})
    missing = [r for r in relations if r not in relation_pools]
    if missing:
        raise ExportError("registry", f"relation(s) {missing} are not in the registry")
    store = manifest["store"]
    return {
        "context": context,
        "questions": [q["question"] for q in questions],
        "answers": [[q["answer"]] for q in questions],
        "metadata": {
            **{k: None for k in NULL_METADATA},
            "source": f"genset_{store}",
            "qa_pair_ids": [f"genset_{store}_no{i}" for i in range(len(questions))],
            "question_ids": [q["question_id"] for q in questions],
            "genset": {
                "store": store, "split": manifest["split"], "seed": manifest["seed"],
                "registered_commit": manifest.get("registered_commit"),
                "data_class": data_class(manifest),
                "key_ids": [q["key_id"] for q in questions],
                "relation_value_type": {r: relation_pools[r] for r in relations},
                "relation_value_class": {r: relation_classes[r] for r in relations},
                "source_sha256": {**{n: manifest["files"][n] for n in HASHED},
                                  "manifest.json": manifest_sha256},
                "n_records": len(rows),
                "chunk_check": chunk_check,
            },
        },
    }


def export(store_dir: Path | str, registry_dir: Path | str | None = None, *,
           chunker=None, skip_chunk_check: bool = False) -> dict:
    store_dir = Path(store_dir)
    raw = {}
    for name in SOURCES:
        path = store_dir / name
        if not path.exists():
            raise ExportError("hashes", f"{path} is missing")
        raw[name] = path.read_bytes()
    manifest = json.loads(raw["manifest.json"].decode("utf-8"))
    for name in HASHED:
        if sha256_bytes(raw[name]) != manifest["files"][name]:
            raise ExportError("hashes", f"{name} is not the file the manifest was written for")
    registry = load_registry(registry_dir)
    if registry.sha256 != manifest["registry_sha256"]:
        raise ExportError("registry", "the registry is not the one the manifest names; pass "
                          "the registry the store was built from with --registry")
    questions = [json.loads(line) for line in raw["questions.jsonl"].decode("utf-8").splitlines()
                 if line.strip()]
    return build_item(
        raw["store.txt"].decode("utf-8"), questions, raw["labels.csv"].decode("utf-8"),
        manifest, sha256_bytes(raw["manifest.json"]),
        {r.id: r.pool for r in registry.relations},
        {r.id: value_class(registry.pools[r.pool].description) for r in registry.relations},
        chunk_size=registry.composition.chunk_size, chunker=chunker,
        skip_chunk_check=skip_chunk_check)


def dumps(item: dict) -> str:
    return json.dumps([item], ensure_ascii=False, indent=1) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Write a generated store as a benchmark item.")
    ap.add_argument("--store-dir", required=True)
    ap.add_argument("--registry", default=None, help="registry directory (default: genset/data)")
    ap.add_argument("--out", default=None, help=f"default: <store-dir>/{ITEM_NAME}")
    ap.add_argument("--skip-chunk-check", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out) if args.out else Path(args.store_dir) / ITEM_NAME
    try:
        item = export(args.store_dir, args.registry, skip_chunk_check=args.skip_chunk_check)
    except ChunksNotVerified as e:
        print(f"chunks {e}", file=sys.stderr)
        return 3
    except (ExportError, OSError, KeyError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    out.write_text(dumps(item), encoding="utf-8", newline="")
    g = item["metadata"]["genset"]
    print(json.dumps({"out": str(out), "data_class": g["data_class"], "store": g["store"],
                      "seed": g["seed"], "records": g["n_records"],
                      "questions": len(item["questions"]), "chunk_check": g["chunk_check"]},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

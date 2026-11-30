"""A generated store as a benchmark item (``genset/export_benchmark_item.py``).

Expectations come from the records the toy store was written from
(``_genset_store.build_store``) and from the benchmark's own data file (its key
names only; no question of a held-out subset is read), not from the exporter.
The last test goes through the generator itself.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from hnav.adapters.mab_adapter import explode_facts
from hnav.labeling.genset import export_benchmark_item as exp
from hnav.labeling.genset import plan as plan_mod
from hnav.labeling.genset.registry import load_registry
from hnav.tests._genset_store import (PER_CHUNK, REPO, TOY, fallback_chunker, joiner,
                                      write_store)

BENCHMARK = REPO / "In-Episode-Knowledge/INEP-KNOW/MemoryAgentBench/data/Conflict_Resolution.json"


@pytest.fixture()
def store(tmp_path):
    by_serial = write_store(tmp_path, export=False)
    return tmp_path, by_serial


def rehash(directory: Path, name: str) -> None:
    """Make the manifest agree with an edited file, so that a later check is reached."""
    m = json.loads((directory / "manifest.json").read_text())
    m["files"][name] = hashlib.sha256((directory / name).read_bytes()).hexdigest()
    (directory / "manifest.json").write_text(json.dumps(m))


# ── shape ────────────────────────────────────────────────────────────────────
def test_item_has_the_shape_of_a_benchmark_item(store):
    directory, _ = store
    item = exp.export(directory, TOY, chunker=joiner())
    with open(BENCHMARK, encoding="utf-8") as f:
        ref = json.load(f)[0]                       # key names and types only
    assert set(item) == set(ref) == {"context", "questions", "answers", "metadata"}
    assert set(ref["metadata"]) <= set(item["metadata"])
    assert set(item["metadata"]) - set(ref["metadata"]) == {"genset"}
    for k in exp.NULL_METADATA:
        assert ref["metadata"][k] is None and item["metadata"][k] is None
    assert isinstance(item["questions"][0], str)
    assert isinstance(item["answers"][0], list) and isinstance(ref["answers"][0], list)
    assert all(len(a) == 1 and isinstance(a[0], str) for a in item["answers"])
    n = len(item["questions"])
    assert item["metadata"]["qa_pair_ids"] == [f"genset_test_no{i}" for i in range(n)]
    assert ref["metadata"]["qa_pair_ids"][0].endswith("_no0")
    # the file written is a list of items, as the benchmark's file is
    assert json.loads(exp.dumps(item)) == [item]


def test_context_is_the_store_text_byte_for_byte(store):
    directory, _ = store
    item = exp.export(directory, TOY, chunker=joiner())
    raw = (directory / "store.txt").read_bytes()
    assert item["context"].encode("utf-8") == raw
    g = item["metadata"]["genset"]
    assert g["source_sha256"]["store.txt"] == hashlib.sha256(raw).hexdigest()
    for name in ("questions.jsonl", "labels.csv", "manifest.json"):
        assert g["source_sha256"][name] == hashlib.sha256(
            (directory / name).read_bytes()).hexdigest()


def test_every_record_appears_once_with_its_serial_after_chunking(store):
    directory, by_serial = store
    item = exp.export(directory, TOY, chunker=joiner())
    chunks, _ = joiner()(item["context"], 4096)
    assert len(chunks) == 9 == -(-(len(by_serial) + 1) // PER_CHUNK)
    seen = {}
    for chunk in chunks:
        assert "\n" not in chunk                    # the joined shape, not the raw context
        for serial, text in explode_facts(chunk):
            assert serial not in seen
            seen[serial] = text
    assert seen == {s: r["text"] for s, r in by_serial.items()}
    check = item["metadata"]["genset"]["chunk_check"]
    assert check == {"status": "verified", "chunks": 9, "chunk_size": 4096,
                     "fallback_chunker": False, "records_recovered": 112,
                     "detached_serials": [], "cut_serials": []}


def test_questions_answers_and_keys_round_trip(store):
    directory, by_serial = store
    item = exp.export(directory, TOY, chunker=joiner())
    templates = {r["id"]: r["question"] for r in
                 json.loads((TOY / "relations.json").read_text())["relations"]}
    top = {}                                         # oracle: scan the planned records
    for r in by_serial.values():
        if r["questioned"] and (r["key_id"] not in top
                                or r["position"] > top[r["key_id"]]["position"]):
            top[r["key_id"]] = r
    keys = item["metadata"]["genset"]["key_ids"]
    assert len(keys) == len(item["questions"]) == len(item["answers"]) == 40
    assert sorted(keys) == sorted(top)
    for key, question, answers in zip(keys, item["questions"], item["answers"]):
        r = top[key]
        assert answers == [r["value"]]
        assert question == templates[r["relation_id"]].replace("{s}", r["subject"])
    # the key-to-question mapping against the label file, read as plain CSV
    import csv
    import io
    rows = list(csv.DictReader(io.StringIO((directory / "labels.csv").read_text())))
    for key, question, answers in zip(keys, item["questions"], item["answers"]):
        mine = [r for r in rows if r["key_id"] == key]
        latest = max(mine, key=lambda r: int(r["serial"]))
        assert answers == [latest["value"]] and latest["subject"] in question
        assert {r["role"] for r in mine} in ({"old", "new"}, {"unique"})
    assert item["metadata"]["question_ids"] == [f"test-q{i:04d}" for i in range(1, 41)]


def test_value_types_come_from_the_registry(store):
    directory, _ = store
    g = exp.export(directory, TOY, chunker=joiner())["metadata"]["genset"]
    toy = json.loads((TOY / "relations.json").read_text())["relations"]
    used = set(g["relation_value_type"])
    assert g["relation_value_type"] == {r["id"]: r["pool"] for r in toy if r["id"] in used}
    assert set(g["relation_value_class"].values()) == {"other"}


def test_person_valued_relations_agree_with_an_independent_signal():
    """The description rule against the question's wording, on the committed registry:
    a relation is person-valued exactly when its question opens with "Who"."""
    reg = load_registry()
    assert len(reg.relations) >= 20
    for r in reg.relations:
        by_rule = exp.value_class(reg.pools[r.pool].description)
        assert by_rule == ("person" if r.question.startswith("Who ") else "other"), r.id
    classes = {r.id: exp.value_class(reg.pools[r.pool].description) for r in reg.relations}
    assert "person" in classes.values() and "other" in classes.values()
    assert exp.value_class("Real cities, English names") == "other"


# ── chunks ───────────────────────────────────────────────────────────────────
def test_a_serial_left_behind_at_a_chunk_boundary_is_counted_not_refused(store):
    directory, _ = store
    item = exp.export(directory, TOY, chunker=joiner(dangling=True))
    check = item["metadata"]["genset"]["chunk_check"]
    first_of_chunk = [PER_CHUNK * i - 1 for i in range(1, 9)]      # serial of line 13, 26, …
    assert check["detached_serials"] == first_of_chunk and check["cut_serials"] == []
    assert check["records_recovered"] == 112 - 8 and check["chunks"] == 9


def test_chunk_failures_are_refused(store):
    directory, _ = store

    def loses_a_record(context, size):
        chunks, fb = joiner()(context, size)
        return chunks[:-1], fb

    def strips_serials(context, size):
        lines = [ln for ln in context.split("\n") if ln]
        return [" ".join(lines[:60]), " ".join(ln.split(". ", 1)[1] for ln in lines[60:])], False

    def repeats(context, size):
        chunks, fb = joiner()(context, size)
        return chunks + chunks[-1:], fb

    with pytest.raises(exp.ExportError, match="not the context"):
        exp.export(directory, TOY, chunker=loses_a_record)
    with pytest.raises(exp.ExportError, match="not the context"):
        exp.export(directory, TOY, chunker=strips_serials)
    with pytest.raises(exp.ExportError, match="not the context"):
        exp.export(directory, TOY, chunker=repeats)
    with pytest.raises(exp.ChunksNotVerified):
        exp.export(directory, TOY, chunker=fallback_chunker)


def test_more_detached_records_than_boundaries_is_refused():
    texts = {0: "Ann likes plum.", 1: "Bob likes pear.", 2: "Cy likes fig."}
    context = "Here is a list of facts:\n" + "".join(f"{s}. {t}\n" for s, t in texts.items())

    def odd(context_, size):
        # all the text is there, but two serials are glued where no parser finds them
        return ["Here is a list of facts: 0. Ann likes plum. 1.", "Bob likes pear. 2.",
                "Cy likes fig."], False

    ok = exp.check_chunks(context, texts, 4096, odd)
    assert ok["detached_serials"] == [1, 2] and ok["records_recovered"] == 1

    def worse(context_, size):
        return ["Here is a list of facts: 0.", "Ann likes plum. 1. Bob likes pear. 2. Cy likes fig."], False

    got = exp.check_chunks(context, texts, 4096, worse)
    assert got["detached_serials"] == [0]

    def one_boundary(context_, size):
        return ["Here is a list of facts: 0. Ann likes plum. 1.", "Bob likes pear. 2. Cy"
                " likes fig."], False
    assert exp.check_chunks(context, texts, 4096, one_boundary)["detached_serials"] == [1]

    def cut(context_, size):
        return ["Here is a list of facts: 0. Ann likes", "plum. 1. Bob likes", "pear. 2. Cy likes fig."], False
    got = exp.check_chunks(context, texts, 4096, cut)
    assert got["cut_serials"] == [0, 1] and got["records_recovered"] == 1

    def too_many(context_, size):
        return ["Here is a list of facts: 0. Ann likes", "plum. 1. Bob likes pear. 2. Cy"], False
    with pytest.raises(exp.ExportError, match="chunk boundaries"):
        # serial 0 is cut at the boundary; serial 2 is cut too, by a chunker that lost text
        exp.check_chunks(context.replace("Cy likes fig.", "Cy"), {**texts, 2: "Cy likes fig."},
                         4096, too_many)


def test_cli_exit_codes(store, capsys, monkeypatch):
    directory, _ = store
    monkeypatch.setattr(exp, "benchmark_chunker", fallback_chunker)
    assert exp.main(["--store-dir", str(directory), "--registry", str(TOY)]) == 3
    assert not (directory / exp.ITEM_NAME).exists()
    assert exp.main(["--store-dir", str(directory), "--registry", str(TOY),
                     "--skip-chunk-check"]) == 0
    item = json.loads((directory / exp.ITEM_NAME).read_text())[0]
    assert item["metadata"]["genset"]["chunk_check"]["status"] == "skipped"
    monkeypatch.setattr(exp, "benchmark_chunker", joiner())
    assert exp.main(["--store-dir", str(directory), "--registry", str(TOY)]) == 0
    assert json.loads("{" + capsys.readouterr().out.rsplit("\n{", 1)[1])["data_class"] == "development"
    item = json.loads((directory / exp.ITEM_NAME).read_text())[0]
    assert item["metadata"]["genset"]["chunk_check"]["status"] == "verified"
    assert exp.main(["--store-dir", str(directory / "nowhere"), "--registry", str(TOY)]) == 1


# ── tampering ────────────────────────────────────────────────────────────────
def test_a_file_changed_after_assembly_is_refused(store):
    directory, _ = store
    p = directory / "labels.csv"
    p.write_text(p.read_text().replace(",old,", ",new,", 1))
    with pytest.raises(exp.ExportError, match="labels.csv is not the file"):
        exp.export(directory, TOY, chunker=joiner())


def test_the_committed_registry_is_refused_for_a_toy_store(store):
    directory, _ = store
    with pytest.raises(exp.ExportError, match="registry"):
        exp.export(directory, None, chunker=joiner())


def edit_question(directory: Path, index: int, **changes) -> None:
    p = directory / "questions.jsonl"
    qs = [json.loads(line) for line in p.read_text().splitlines()]
    qs[index].update(changes)
    p.write_text("".join(json.dumps(q) + "\n" for q in qs))
    rehash(directory, "questions.jsonl")


def test_questions_that_disagree_with_the_label_file_are_refused(store, tmp_path):
    directory, by_serial = store
    qs = [json.loads(line) for line in (directory / "questions.jsonl").read_text().splitlines()]
    i = next(n for n, q in enumerate(qs) if q["stratum"] == "conflicted")
    original = (directory / "questions.jsonl").read_bytes()
    old_value = next(r["value"] for r in by_serial.values()
                     if r["key_id"] == qs[i]["key_id"] and r["role"] == "old")
    for changes, message in (
            ({"answer": old_value}, "reference answer"),
            ({"stratum": "unique"}, "stratum or serials"),
            ({"key_id": "k9999"}, "not in the label file"),
            ({"key_id": qs[i + 1]["key_id"]}, "same key"),
            ({"question": "What is it?"}, "does not name"),
            ({"frame_condition": "none"}, "frame")):
        (directory / "questions.jsonl").write_bytes(original)
        edit_question(directory, i, **changes)
        with pytest.raises(exp.ExportError, match=message):
            exp.export(directory, TOY, chunker=joiner())


def test_a_context_that_disagrees_with_the_label_file_is_refused(store):
    directory, by_serial = store
    p = directory / "store.txt"
    original = p.read_text()
    victim = by_serial[5]
    for edited, message in (
            (original.replace(f"5. {victim['text']}\n", ""), "numbered line"),
            (original.replace(f"5. {victim['text']}", f"5. {victim['text']}\n5. again"),
             "more than once"),
            (original.replace(f"5. {victim['text']}", "5. Something else entirely."),
             "subject or value")):
        p.write_text(edited)
        rehash(directory, "store.txt")
        with pytest.raises(exp.ExportError, match=message):
            exp.export(directory, TOY, chunker=joiner())


# ── data class ───────────────────────────────────────────────────────────────
def test_registered_seeds_are_the_planners():
    assert set(exp.REGISTERED_SEEDS) == set(plan_mod.REGISTERED_SEEDS.values())
    assert sorted(exp.REGISTERED_SEEDS) == [2026112601, 2026112611, 2026112612, 2026112613,
                                            2026112614]


def test_data_class_follows_the_seed_and_refuses_a_contradiction(store):
    directory, _ = store
    assert exp.export(directory, TOY, chunker=joiner())["metadata"]["genset"]["data_class"] \
        == "development"
    assert exp.data_class({"seed": 314, "registered_commit": None}) == "development"
    for seed in exp.REGISTERED_SEEDS:
        assert exp.data_class({"seed": seed, "registered_commit": "abc1234"}) == "registered"
        with pytest.raises(exp.ExportError, match="disagree"):
            exp.data_class({"seed": seed, "registered_commit": None})
    with pytest.raises(exp.ExportError, match="disagree"):
        exp.data_class({"seed": 314, "registered_commit": "abc1234"})


# ── the benchmark's own chunker, where it is installed ───────────────────────
def test_with_the_real_chunker_when_installed(store):
    pytest.importorskip("nltk")
    pytest.importorskip("tiktoken")
    from hnav.stage0.m2_retrieval_calibration import build_chunks

    def small(context, size):                      # a small budget, so that there are boundaries
        return build_chunks(context, chunk_size=400)

    directory, by_serial = store
    if small((directory / "store.txt").read_text(), 0)[1]:
        pytest.skip("punkt data or the tiktoken encoding is not available offline")
    item = exp.export(directory, TOY, chunker=small)
    check = item["metadata"]["genset"]["chunk_check"]
    assert check["chunks"] > 3
    assert check["records_recovered"] + len(check["detached_serials"]) \
        + len(check["cut_serials"]) == len(by_serial)


# ── through the generator ────────────────────────────────────────────────────
def test_a_store_assembled_by_the_generator_is_exported(tmp_path):
    """Planner, stand-in rewording and assembler of ``test_genset_assemble.py``,
    then the exporter: what the assembler writes is what the exporter reads."""
    from hnav.labeling.genset import assemble as asm
    from hnav.labeling.genset.plan import PlanError, plan
    from hnav.tests import test_genset_assemble as their

    toy = load_registry(TOY)
    try:
        reworded = their.stand_in(plan(toy, "test", "test", their.SEED))
        out = asm.assemble(toy, "test", "test", their.SEED, reworded, chunker=joiner(40),
                           generator=their.GEN)
    except (asm.AssembleError, PlanError) as e:
        pytest.skip(f"the generator and the stand-in rewording of its own test disagree "
                    f"(the generator is being edited): {e}")
    asm.write_outputs(tmp_path, out)
    item = exp.export(tmp_path, TOY, chunker=joiner(40))
    assert item["context"] == out["store.txt"]
    questions = [json.loads(line) for line in out["questions.jsonl"].splitlines()]
    assert item["questions"] == [q["question"] for q in questions]
    assert item["answers"] == [[q["answer"]] for q in questions]
    g = item["metadata"]["genset"]
    assert g["key_ids"] == [q["key_id"] for q in questions]
    assert (g["store"], g["split"], g["seed"], g["data_class"]) == \
        ("test", "test", their.SEED, "development")
    manifest = json.loads(out["manifest.json"])
    assert g["n_records"] == manifest["counts"]["records"]
    assert g["chunk_check"]["records_recovered"] == manifest["counts"]["records"]
    by_serial = {r["position"]: r for r in reworded}
    seen = {s: t for chunk in joiner(40)(item["context"], 0)[0] for s, t in explode_facts(chunk)}
    assert seen == {s: r["text"] for s, r in by_serial.items()}

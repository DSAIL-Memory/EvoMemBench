"""Assembly of a store: round trip on a toy store, and every integrity check
against a deliberately broken input.

The rewording step is replaced by a stand-in that calls no model: a record of
level L1 keeps its canonical sentence, a record of level L2 gets a fixed second
frame, and the new version of a same-frame key copies its old version with the
value replaced. Expected questions, labels, pair labels and hashes are
recomputed here from the reworded records and the registry's JSON, not taken
from the assembler.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import importlib.util
import io
import json
from collections import Counter
from pathlib import Path

import pytest

from hnav.adapters.mab_adapter import FACT_RE
from hnav.labeling.genset import assemble as asm
from hnav.labeling.genset import manifest as manifest_mod
from hnav.labeling.genset.assemble import AssembleError, ChunkNotVerified, assemble
from hnav.labeling.genset import filters
from hnav.labeling.genset.plan import (DEV_SEEDS, SplitMixError, TwinsRefused, dumps, plan,
                                       plan_twins)
from hnav.labeling.genset.registry import load_registry

REPO = Path(__file__).resolve().parents[2]
TOY = REPO / "hnav/tests/fixtures/genset_toy"
BENCHMARK = REPO / "In-Episode-Knowledge/INEP-KNOW/MemoryAgentBench/data/Conflict_Resolution.json"
SEED = 314
GEN = {"commit": "test-commit", "generator_dirty": False}


def stand_in(records: list[dict]) -> list[dict]:
    """A rewording without a model, in the shape of ``reworded.jsonl`` (§7)."""
    by_id = {r["record_id"]: r for r in records}
    out = []
    for r in records:
        r = dict(r)
        if r["frame_source"] is not None:
            src = by_id[r["frame_source"]]
            frame = src["canonical"] if src["level"] == "L1" \
                else "The register states that " + src["canonical"]
            r["text"] = frame.replace(src["value"], r["value"])
            source = "copied"
        elif r["lookalike_frame_source"] is not None:
            src = by_id[r["lookalike_frame_source"]]
            frame = src["canonical"] if src["level"] == "L1" \
                else "The register states that " + src["canonical"]
            r["text"] = frame.replace(src["subject"], "\0").replace(src["value"], "\1") \
                .replace("\0", r["subject"]).replace("\1", r["value"])
            source = "copied"
        else:
            r["text"] = r["canonical"] if r["level"] == "L1" \
                else "The register states that " + r["canonical"]
            source = "model"
        r["rewording"] = {"attempts": 1, "flagged": False, "model": "stand-in",
                          "prompt_sha": "0" * 8, "source": source}
        out.append(r)
    return out


def fits(context, chunk_size):
    return ["chunk"] * 3, False


@pytest.fixture(scope="module")
def toy():
    return load_registry(TOY)


@pytest.fixture()
def reworded(toy):
    return stand_in(plan(toy, "test", "test", SEED))


def build(toy, reworded, **kw):
    kw.setdefault("chunker", fits)
    kw.setdefault("generator", GEN)
    return assemble(toy, "test", "test", SEED, reworded, **kw)


def rows(text: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(text)))


# ── round trip ───────────────────────────────────────────────────────────────
def test_store_text_is_in_the_benchmark_context_format(toy, reworded):
    store = build(toy, reworded)["store.txt"]
    with open(BENCHMARK, encoding="utf-8") as f:
        context = json.load(f)[0]["context"]          # the context only; no question is read
    header = context.split("\n", 1)[0]
    lines = store.split("\n")
    assert lines[0] == header == "Here is a list of facts:"
    assert store.endswith("\n") and context.endswith("\n") and not store.endswith("\n\n")
    assert FACT_RE.findall(context)[0][0] == "0"       # the benchmark numbers from 0
    facts = FACT_RE.findall(store)
    assert [int(n) for n, _ in facts] == list(range(len(reworded)))
    by_position = {r["position"]: r["text"] for r in reworded}
    assert [t for _, t in facts] == [by_position[i] for i in range(len(reworded))]
    assert len(lines) == len(reworded) + 2             # header, records, final newline
    # same line shape as the benchmark: "<serial>. <sentence>"
    assert lines[1] == f"0. {by_position[0]}"


def test_questions_carry_the_value_at_the_highest_serial(toy, reworded):
    out = build(toy, reworded)
    got = [json.loads(line) for line in out["questions.jsonl"].splitlines()]
    templates = {r["id"]: r["question"] for r in
                 json.loads((TOY / "relations.json").read_text())["relations"]}
    expected = {}
    for r in reworded:                                   # oracle: scan the store in order
        if r["questioned"]:
            best = expected.get(r["key_id"])
            if best is None or r["position"] > best["position"]:
                expected[r["key_id"]] = r
    assert len(got) == len(expected) == 40               # 30 conflicted + 10 unique keys
    assert len({q["question_id"] for q in got}) == 40
    assert Counter(q["stratum"] for q in got) == {"conflicted": 30, "unique": 10}
    for q in got:
        r = expected[q["key_id"]]
        assert q["answer"] == r["value"] and q["answer_serial"] == r["position"]
        assert q["question"] == templates[r["relation_id"]].replace("{s}", r["subject"])
        assert q["relation_id"] == r["relation_id"] and q["seen"] is r["seen"]
        assert r["value"] not in q["question"]
        if q["stratum"] == "conflicted":
            assert r["role"] == "new" and len(q["serials"]) == 2
            assert q["answer_serial"] == max(q["serials"])
            assert q["frame_condition"] in ("same", "different")
        else:
            assert r["role"] == "unique" and q["serials"] == [r["position"]]


def test_label_file_has_one_row_per_record(toy, reworded):
    got = rows(build(toy, reworded)["labels.csv"])
    assert len(got) == len(reworded) == 112
    by_serial = {r["position"]: r for r in reworded}
    assert [int(g["serial"]) for g in got] == list(range(112))
    for g in got:
        r = by_serial[int(g["serial"])]
        assert g == {
            "serial": str(r["position"]), "record_id": r["record_id"], "role": r["role"],
            "key_id": r["key_id"], "relation_id": r["relation_id"],
            "seen": "yes" if r["seen"] else "no", "subject": r["subject"], "value": r["value"],
            "frame_condition": r["frame_condition"], "level": r["level"],
            "lookalike_of": r["lookalike_of"] or "", "shares": r["shares"] or "",
            "rewording_source": r["rewording"]["source"],
            "flagged": "yes" if r["rewording"]["flagged"] else "no"}


def test_pair_labels_follow_the_decision_table_rule(toy, reworded):
    got = rows(build(toy, reworded)["pair_labels.csv"])
    kinds = {r["id"]: r["kind"] for r in
             json.loads((TOY / "relations.json").read_text())["relations"]}
    serial = {r["record_id"]: r["position"] for r in reworded}
    role = {r["record_id"]: r for r in reworded}
    versions = [g for g in got if g["pair_type"] == "version"]
    looks = [g for g in got if g["pair_type"] != "version"]
    assert len(versions) == 30 and len(looks) == 60
    for g in versions:
        a, b = role[g["record_id_a"]], role[g["record_id_b"]]
        assert (a["role"], b["role"]) == ("old", "new") and a["key_id"] == b["key_id"] == g["key_id"]
        assert g["update_conflict"] == "yes"
        assert g["strict_conflict"] == ("yes" if kinds[a["relation_id"]] == "single" else "no")
    assert Counter(g["strict_conflict"] for g in versions) == {"yes": 24, "no": 6}  # ts2 is multi
    for g in looks:
        a, b = role[g["record_id_a"]], role[g["record_id_b"]]
        assert a["role"] == "lookalike" and a["lookalike_of"] == b["key_id"] == g["key_id"]
        assert g["pair_type"] == f"lookalike_{b['role']}"
        assert (g["update_conflict"], g["strict_conflict"]) == ("no", "no")
    assert Counter(g["record_id_a"] for g in looks) == \
        {r["record_id"]: 2 for r in reworded if r["role"] == "lookalike"}
    for g in got:
        assert int(g["serial_a"]) == serial[g["record_id_a"]]
        assert int(g["serial_b"]) == serial[g["record_id_b"]]


def test_manifest_hashes_seeds_counts_and_flags(toy, reworded):
    for r in [r for r in reworded if r["frame_source"] is None][:3]:
        r["rewording"].update(flagged=True, source="fallback", attempts=3)
    flagged = 3
    out = build(toy, reworded)
    m = json.loads(out["manifest.json"])
    assert m["files"] == {name: hashlib.sha256(out[name].encode("utf-8")).hexdigest()
                          for name in ("store.txt", "questions.jsonl", "labels.csv",
                                       "pair_labels.csv", "frame_labels.csv",
                                       "pair_frame_labels.csv")}
    assert (m["store"], m["split"], m["seed"], m["size"]) == ("test", "test", SEED, "full")
    assert m["generator"]["commit"] == "test-commit"
    assert m["registry_sha256"] == toy.sha256
    assert (m["pool_split_seed"], m["name_seed"]) == (41, 43)
    assert m["counts"]["records"] == 112 and m["counts"]["questions"] == 40
    assert m["counts"]["roles"] == {"lookalike": 30, "new": 30, "old": 30, "other": 12,
                                    "unique": 10}
    assert (m["counts"]["version_pairs"], m["counts"]["lookalike_pairs"]) == (30, 60)
    assert m["counts"]["strict_conflict_pairs"] == 24
    assert m["counts"]["flagged"] == flagged
    assert m["counts"]["rewording_sources"] == dict(Counter(
        r["rewording"]["source"] for r in reworded))
    assert m["rewording"]["models"] == ["stand-in"]
    assert m["chunk_check"] == {
        "status": "verified", "chunks": 3, "max_chunks": 9, "chunk_size": 4096,
        "fallback_chunker": False, "chunker": "injected", "max_words": filters.MAX_WORDS,
        "serials_cut_from_their_record": [],
        "longest_record_words": max(len(r["text"].split()) for r in reworded)}
    assert m["rewording"]["efforts"] == ["None"]           # the stand-in records none


def test_assembly_is_deterministic_and_ignores_the_input_order(toy, reworded):
    a = build(toy, reworded)
    b = build(toy, list(reversed(copy.deepcopy(reworded))))
    assert a == b


def test_cli_round_trip_writes_files_whose_hashes_match_the_manifest(tmp_path, toy, reworded):
    out = tmp_path / "store"
    out.mkdir()
    (out / "reworded.jsonl").write_text(dumps(reworded), encoding="utf-8")
    (out / "rewording_log.jsonl").write_text('{"call": 1}\n', encoding="utf-8")
    args = ["--registry", str(TOY), "--split", "test", "--store", "test", "--seed", str(SEED),
            "--out-dir", str(out)]
    code = asm.main(args + ["--skip-chunk-check"])
    assert code == 0
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in m["files"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    assert set(m["files"]) == {"store.txt", "questions.jsonl", "labels.csv", "pair_labels.csv",
                               "frame_labels.csv", "pair_frame_labels.csv"}
    assert m["inputs"] == {
        "reworded_sha256": hashlib.sha256((out / "reworded.jsonl").read_bytes()).hexdigest(),
        "rewording_log_sha256":
            hashlib.sha256((out / "rewording_log.jsonl").read_bytes()).hexdigest()}
    assert m["chunk_check"]["status"] == "skipped"       # the skip is on record
    assert (out / "store.txt").read_text(encoding="utf-8") == build(toy, reworded)["store.txt"]
    assert m["generator"]["commit"] != "test-commit" and "python" in m["generator"]


# ── the chunk budget ─────────────────────────────────────────────────────────
def test_store_over_the_chunk_budget_fails_and_nothing_is_trimmed(toy, reworded):
    with pytest.raises(AssembleError, match="takes 10 chunks") as e:
        build(toy, reworded, chunker=lambda context, size: (["c"] * 10, False))
    assert e.value.check == "chunks"
    assert json.loads(build(toy, reworded, chunker=lambda c, s: (["c"] * 9, False))
                      ["manifest.json"])["chunk_check"]["chunks"] == 9


def test_fallback_chunker_never_counts_as_verified(toy, reworded):
    with pytest.raises(ChunkNotVerified, match="not verified"):
        build(toy, reworded, chunker=lambda context, size: (["c"], True))

    def unavailable(context, size):
        raise ImportError("No module named 'numpy'")
    with pytest.raises(ChunkNotVerified, match="not verified"):
        build(toy, reworded, chunker=unavailable)


def test_chunker_is_called_with_the_store_text_and_the_registry_budget(toy, reworded):
    seen = {}

    def spy(context, size):
        seen.update(context=context, size=size)
        return ["c"], False
    out = build(toy, reworded, chunker=spy)
    assert seen == {"context": out["store.txt"], "size": 4096}


def test_skipping_the_chunk_check_is_recorded(toy, reworded):
    def must_not_run(context, size):
        raise AssertionError("the chunker ran although the check was skipped")
    m = json.loads(build(toy, reworded, chunker=must_not_run, skip_chunk_check=True)
                   ["manifest.json"])
    assert m["chunk_check"]["status"] == "skipped" and m["chunk_check"]["chunks"] is None


HAVE_TOKENIZERS = all(importlib.util.find_spec(m) for m in ("nltk", "tiktoken"))


@pytest.mark.skipif(HAVE_TOKENIZERS, reason="nltk and tiktoken are installed here")
def test_without_the_benchmark_tokenizers_the_cli_exits_non_zero(tmp_path, reworded, capsys):
    out = tmp_path / "store"
    out.mkdir()
    (out / "reworded.jsonl").write_text(dumps(reworded), encoding="utf-8")
    code = asm.main(["--registry", str(TOY), "--split", "test", "--store", "test",
                     "--seed", str(SEED), "--out-dir", str(out)])
    assert code == 3
    assert "not verified" in capsys.readouterr().err
    assert sorted(p.name for p in out.iterdir()) == ["reworded.jsonl"]   # nothing was written


@pytest.mark.skipif(not HAVE_TOKENIZERS, reason="needs nltk and tiktoken")
def test_with_the_benchmark_tokenizers_a_toy_store_is_one_chunk(toy, reworded):
    m = json.loads(assemble(toy, "test", "test", SEED, reworded, generator=GEN)["manifest.json"])
    assert m["chunk_check"]["status"] == "verified" and m["chunk_check"]["chunks"] == 1


# ── integrity checks, each with a broken input ───────────────────────────────
def first(reworded, **where):
    return next(r for r in reworded if all(r[k] == v for k, v in where.items()))


def expect(toy, reworded, check, match):
    with pytest.raises(AssembleError, match=match) as e:
        build(toy, reworded)
    assert e.value.check == check


def test_untouched_stand_in_passes(toy, reworded):
    build(toy, reworded)


def test_missing_record_fails(toy, reworded):
    expect(toy, reworded[:-1], "plan", "1 planned record")


def test_repeated_record_fails(toy, reworded):
    expect(toy, reworded + [copy.deepcopy(reworded[0])], "plan", "1 repeated")


def test_record_that_is_not_in_the_plan_fails(toy, reworded):
    reworded[0]["record_id"] = "t9999"
    expect(toy, reworded, "plan", "1 not in the plan")


@pytest.mark.parametrize("field,value", [("value", "kumquat"), ("subject", "Pip Nobody"),
                                         ("position", 0), ("level", "L3"), ("seen", None),
                                         ("frame_condition", "none"), ("role", "unique")])
def test_altered_plan_field_fails(toy, reworded, field, value):
    target = first(reworded, role="new")
    assert target[field] != value
    target[field] = value
    expect(toy, reworded, "plan", "differ from the plan")


def test_plan_of_another_seed_fails(toy, reworded):
    with pytest.raises(AssembleError) as e:
        assemble(toy, "test", "test", SEED + 1, reworded, chunker=fits, generator=GEN)
    assert e.value.check == "plan"


def test_extra_or_missing_field_fails(toy, reworded):
    extra = copy.deepcopy(reworded)
    extra[0]["note"] = "edited by hand"
    expect(toy, extra, "plan", "fields differ from the contract")
    del reworded[0]["rewording"]
    expect(toy, reworded, "plan", "fields differ from the contract")


def test_malformed_rewording_object_fails(toy, reworded):
    bad = copy.deepcopy(reworded)
    bad[0]["rewording"]["source"] = "hand"
    expect(toy, bad, "plan", "malformed rewording")
    bad = copy.deepcopy(reworded)
    del bad[0]["rewording"]["flagged"]
    expect(toy, bad, "plan", "malformed rewording")
    first(reworded, role="unique")["rewording"]["source"] = "copied"
    expect(toy, reworded, "plan", "source 'copied'")


def test_subject_not_verbatim_fails(toy, reworded):
    r = first(reworded, role="unique")
    r["text"] = r["text"].replace(r["subject"], r["subject"].upper())
    expect(toy, reworded, "text", "subject is not verbatim")


def test_value_not_verbatim_fails(toy, reworded):
    r = first(reworded, role="lookalike")
    r["text"] = r["text"].replace(r["value"], r["value"][:-1])
    expect(toy, reworded, "text", "value is not verbatim")


@pytest.mark.parametrize("change", [lambda t: t + "\nIt is known.", lambda t: " " + t,
                                    lambda t: ""])
def test_text_that_is_not_one_clean_line_fails(toy, reworded, change):
    r = first(reworded, role="other")
    r["text"] = change(r["text"])
    expect(toy, reworded, "text", "empty, padded or spans several lines")


def test_same_frame_key_with_two_sentences_fails(toy, reworded):
    r = first(reworded, role="new", frame_condition="same")
    r["text"] = "Indeed, " + r["text"]
    expect(toy, reworded, "frames", "differ in more than the value")


def test_different_frame_key_with_one_sentence_fails(toy, reworded):
    new = first(reworded, role="new", frame_condition="different")
    old = first(reworded, role="old", key_id=new["key_id"])
    new["text"] = old["text"].replace(old["value"], new["value"])
    expect(toy, reworded, "frames", "same sentence once subject and value are masked")


def test_sentence_that_names_the_other_version_s_value_fails(toy, reworded):
    new = first(reworded, role="new", frame_condition="different")
    old = first(reworded, role="old", key_id=new["key_id"])
    new["text"] = new["text"][:-1] + f", not {old['value']}."
    expect(toy, reworded, "frames", "contains the other version's value")


def test_key_whose_values_contain_one_another_fails(reworded):
    asm.check_key_values(reworded)
    new = first(reworded, role="new")
    old = first(reworded, role="old", key_id=new["key_id"])
    new["value"] = "wild " + old["value"].upper()         # substring, ignoring case
    with pytest.raises(AssembleError, match="substring of the other") as e:
        asm.check_key_values(reworded)
    assert e.value.check == "key_values"


def test_reference_answer_must_be_the_value_at_the_higher_serial(reworded):
    asm.check_answers(reworded)
    swapped = copy.deepcopy(reworded)
    new = first(swapped, role="new")
    old = first(swapped, role="old", key_id=new["key_id"])
    old["position"], new["position"] = new["position"], old["position"]
    with pytest.raises(AssembleError, match="old version does not come first") as e:
        asm.check_answers(swapped)
    assert e.value.check == "answers"
    # the oracle agrees: scanning that store, the last value seen for the key is the old one
    last = max((r for r in swapped if r["key_id"] == new["key_id"]),
               key=lambda r: r["position"])
    assert last["value"] == old["value"] != new["value"]

    gap = copy.deepcopy(reworded)
    max(gap, key=lambda r: r["position"])["position"] += 5
    with pytest.raises(AssembleError, match="serials are not"):
        asm.check_answers(gap)


def test_registered_seed_is_refused_by_assemble_too(tmp_path, toy, reworded, capsys):
    out = tmp_path / "store"
    out.mkdir()
    (out / "reworded.jsonl").write_text(dumps(reworded), encoding="utf-8")
    code = asm.main(["--registry", str(TOY), "--split", "test", "--store", "test",
                     "--seed", "2026112601", "--out-dir", str(out), "--skip-chunk-check"])
    assert code == 2 and "refused" in capsys.readouterr().err
    assert sorted(p.name for p in out.iterdir()) == ["reworded.jsonl"]


def test_cli_reports_an_integrity_failure_and_writes_nothing(tmp_path, reworded, capsys):
    out = tmp_path / "store"
    out.mkdir()
    (out / "reworded.jsonl").write_text(dumps(reworded[1:]), encoding="utf-8")
    code = asm.main(["--registry", str(TOY), "--split", "test", "--store", "test",
                     "--seed", str(SEED), "--out-dir", str(out), "--skip-chunk-check"])
    assert code == 1 and "[plan]" in capsys.readouterr().err
    assert sorted(p.name for p in out.iterdir()) == ["reworded.jsonl"]


# ── combined manifest ────────────────────────────────────────────────────────
def test_combined_manifest_sums_the_stores_and_refuses_mixed_generators(toy):
    manifests = []
    for split, store, seed in (("test", "test", 1), ("calibration", "cal1", 2),
                               ("calibration", "cal2", 3)):
        out = assemble(toy, split, store, seed, stand_in(plan(toy, split, store, seed)),
                       chunker=fits, generator=GEN)
        manifests.append(json.loads(out["manifest.json"]))
    combined = manifest_mod.combine(manifests)
    assert sorted(combined["stores"]) == ["cal1", "cal2", "test"]
    assert combined["totals"] == {"records": 112 + 92 + 92, "questions": 40 + 32 + 32,
                                  "version_pairs": 30 + 24 + 24, "flagged": 0}
    assert combined["stores"]["cal1"]["files"] == manifests[1]["files"]
    with pytest.raises(ValueError, match="appears twice"):
        manifest_mod.combine(manifests + [manifests[0]])
    other = copy.deepcopy(manifests[1])
    other["generator"]["commit"] = "another-commit"
    with pytest.raises(ValueError, match="disagree on generator"):
        manifest_mod.combine([manifests[0], other])


# ── frames: look-alikes that take a frame, and what the store reports ────────
def _mask(r):                              # the test's own masking, not the generator's
    return r["text"].replace(r["subject"], "<S>").replace(r["value"], "<O>").casefold()


def test_the_two_label_files_other_code_reads_keep_their_columns(toy, reworded):
    out = build(toy, reworded)
    assert out["labels.csv"].splitlines()[0] == (
        "serial,record_id,role,key_id,relation_id,seen,subject,value,frame_condition,level,"
        "lookalike_of,shares,rewording_source,flagged")
    assert out["pair_labels.csv"].splitlines()[0] == (
        "pair_type,key_id,relation_id,seen,record_id_a,serial_a,record_id_b,serial_b,"
        "update_conflict,strict_conflict")


def test_frame_labels_name_the_source_and_group_equal_frames(toy, reworded):
    out = build(toy, reworded)
    got = rows(out["frame_labels.csv"])
    labels = rows(out["labels.csv"])
    assert [(g["serial"], g["record_id"]) for g in got] == \
        [(l["serial"], l["record_id"]) for l in labels]
    by_id = {r["record_id"]: r for r in reworded}
    for g in got:
        r = by_id[g["record_id"]]
        assert g["split"] == "test"
        assert g["frame_source"] == (r["frame_source"] or "")
        assert g["lookalike_frame_source"] == (r["lookalike_frame_source"] or "")
    # masked_frame is an id: equal iff relation and masked sentence are equal
    ids = {g["record_id"]: g["masked_frame"] for g in got}
    for a in reworded:
        for b in reworded:
            same = (a["relation_id"], _mask(a)) == (b["relation_id"], _mask(b))
            assert (ids[a["record_id"]] == ids[b["record_id"]]) is same
    assert sum(bool(g["lookalike_frame_source"]) for g in got) == 15       # half of 30


def test_pair_frame_labels_built_and_measured(toy, reworded):
    out = build(toy, reworded)
    pairs, frames = rows(out["pair_labels.csv"]), rows(out["pair_frame_labels.csv"])
    assert [(p["pair_type"], p["key_id"], p["record_id_a"], p["record_id_b"]) for p in pairs] \
        == [(f["pair_type"], f["key_id"], f["record_id_a"], f["record_id_b"]) for f in frames]
    by_id = {r["record_id"]: r for r in reworded}
    n_shared = 0
    for f in frames:
        a, b = by_id[f["record_id_a"]], by_id[f["record_id_b"]]
        assert f["same_masked_frame"] == ("yes" if _mask(a) == _mask(b) else "no")
        if f["pair_type"] == "version":
            assert f["shares_value"] == "no"
            assert f["frame_shared"] == ("yes" if a["frame_condition"] == "same" else "no")
            assert f["frame_shared"] == f["same_masked_frame"]
        else:
            assert f["shares_value"] == ("yes" if a["value"] == b["value"] else "no")
            assert (f["shares_value"] == "yes") is (a["shares"] == b["role"])
            src = a["lookalike_frame_source"]
            built = src is not None and (src == b["record_id"] or b["frame_condition"] == "same")
            assert f["frame_shared"] == ("yes" if built else "no")
            if built:
                assert f["same_masked_frame"] == "yes"
                n_shared += 1
    # 15 framed look-alikes: one pair each for a different-frame key, two for a same-frame key
    framed = [r for r in reworded if r["lookalike_frame_source"]]
    same_key = sum(by_id[r["lookalike_frame_source"]]["frame_condition"] == "same" for r in framed)
    assert n_shared == len(framed) + same_key and 0 < same_key < len(framed)
    m = json.loads(out["manifest.json"])
    assert m["counts"]["lookalikes_frame_shared"] == 15
    assert m["counts"]["lookalike_pairs_frame_shared"] == n_shared
    assert m["counts"]["lookalike_pairs_same_masked_frame"] == sum(
        f["same_masked_frame"] == "yes" for f in frames if f["pair_type"] != "version")
    assert m["lookalike_frame_share"] == "1/2"


def test_manifest_counts_distinct_masked_frames_per_relation(toy, reworded):
    # give three records of one relation a wording of their own: 2 stand-in frames + 3
    mine = [r for r in reworded if r["relation_id"] == "tu3"
            and r["role"] in ("unique", "lookalike")
            and r["lookalike_frame_source"] is None][:3]
    assert len(mine) == 3
    for i, r in enumerate(mine):
        r["text"] = f"Entry {'i' * (i + 1)} holds that " + r["canonical"]
    m = json.loads(build(toy, reworded)["manifest.json"])
    expected = {}
    for r in reworded:
        expected.setdefault(r["relation_id"], Counter())[_mask(r)] += 1
    assert m["frames"]["per_relation"] == {
        rid: {"records": sum(c.values()), "distinct_masked_frames": len(c),
              "largest_frame_records": max(c.values())} for rid, c in sorted(expected.items())}
    assert m["frames"]["per_relation"]["tu3"]["distinct_masked_frames"] == 5
    assert m["frames"]["per_relation"]["ts1"]["distinct_masked_frames"] == 2
    assert m["frames"]["distinct_masked_frames"] == 2 * 4 + 5


def test_lookalike_that_does_not_have_its_source_s_frame_fails(toy, reworded):
    r = first(reworded, role="lookalike", shares="none")
    while r["lookalike_frame_source"] is None:
        r = next(x for x in reworded if x["role"] == "lookalike"
                 and x["lookalike_frame_source"] is not None)
    r["text"] = "It is on file that " + r["canonical"]
    expect(toy, reworded, "frames", "does not have the frame of")


def test_lookalike_frame_source_must_be_a_version_of_its_key(toy, reworded):
    # the plan check catches a changed field first; the frame check is called directly
    records = copy.deepcopy(reworded)
    look = next(x for x in records if x["lookalike_frame_source"] is not None)
    other = next(x for x in records if x["role"] == "old" and x["key_id"] != look["lookalike_of"])
    look["lookalike_frame_source"] = other["record_id"]
    with pytest.raises(AssembleError, match="not a version of the key"):
        asm.check_frames(records)
    expect(toy, records, "plan", "differ from the plan")


def test_a_rewording_object_with_and_without_effort_is_accepted(toy, reworded):
    for r in reworded[:5]:
        r["rewording"]["effort"] = "high"
    m = json.loads(build(toy, reworded)["manifest.json"])
    assert m["rewording"]["efforts"] == ["None", "high"]
    reworded[0]["rewording"]["temperature"] = 1.0
    expect(toy, reworded, "plan", "malformed rewording object")


# ── development stores and frame twins ───────────────────────────────────────
def test_a_development_store_is_assembled_with_its_size_and_refused_elsewhere(toy):
    seed = DEV_SEEDS["dev1"]
    small = stand_in(plan(toy, "dev", "dev1", seed, size="small"))
    out = assemble(toy, "dev", "dev1", seed, small, chunker=fits, generator=GEN, size="small")
    m = json.loads(out["manifest.json"])
    assert (m["store"], m["split"], m["seed"], m["size"]) == ("dev1", "dev", seed, "small")
    assert m["registered_commit"] is None and m["counts"]["records"] == len(small) == 32
    assert {g["split"] for g in rows(out["frame_labels.csv"])} == {"dev"}
    # the size is part of the plan: the same records are not the full-size store
    with pytest.raises(AssembleError) as e:
        assemble(toy, "dev", "dev1", seed, small, chunker=fits, generator=GEN)
    assert e.value.check == "plan"
    for split, store, kw in (("test", "dev1", {}), ("calibration", "dev1", {}),
                             ("dev", "test", {}), ("dev", "dev1", {"registered_commit": "0123abc"}),
                             ("test", "test", {"size": "small"})):
        with pytest.raises(SplitMixError):
            assemble(toy, split, store, seed if split == "dev" else 5, small, chunker=fits,
                     generator=GEN, **{"size": "small", **kw} if split == "dev" else kw)
    registered = json.loads(build(toy, stand_in(plan(toy, "test", "test", SEED)))["manifest.json"])
    with pytest.raises(ValueError, match="cannot share a manifest"):
        manifest_mod.combine([registered, m])
    full = stand_in(plan(toy, "dev", "dev2", DEV_SEEDS["dev2"]))
    m2 = json.loads(assemble(toy, "dev", "dev2", DEV_SEEDS["dev2"], full, chunker=fits,
                             generator=GEN)["manifest.json"])
    assert sorted(manifest_mod.combine([m, m2])["stores"]) == ["dev1", "dev2"]


def twin_stand_in(records):
    out = []
    for r in records:
        r = dict(r)
        r["text"] = r["canonical"][:-1] + " indeed." if r["level"] == "L1" \
            else "The register states that " + r["canonical"]
        r["rewording"] = {"attempts": 1, "effort": "high", "flagged": False,
                          "model": "stand-in", "prompt_sha": "0" * 8, "source": "model"}
        out.append(r)
    return out


def test_frame_twins_are_written_to_their_own_files(toy, tmp_path, capsys):
    seed = DEV_SEEDS["dev1"]
    twins = twin_stand_in(plan_twins(toy, "dev", "dev1", seed, 6, size="small"))
    out = asm.assemble_twins(toy, "dev", "dev1", seed, 6, list(reversed(twins)), size="small",
                             generator=GEN)
    assert sorted(out) == ["twins.jsonl", "twins_manifest.json", "twins_texts.json"]
    lines = [json.loads(x) for x in out["twins.jsonl"].splitlines()]
    texts = json.loads(out["twins_texts.json"])
    assert len(lines) == 6 and len(texts["a"]) == len(texts["b"]) == 6     # aligned lists
    by_id = {r["record_id"]: r for r in twins}
    for i, x in enumerate(lines):
        a, b = by_id[x["record_id_a"]], by_id[x["record_id_b"]]
        assert (a["level"], b["level"]) == ("L1", "L2") and a["key_id"] == b["key_id"]
        assert (texts["a"][i], texts["b"][i]) == (a["text"], b["text"]) == (x["text_a"], x["text_b"])
        assert (a["subject"], a["value"]) == (b["subject"], b["value"]) == (x["subject"], x["value"])
        assert x["subject"] in x["text_a"] and x["subject"] in x["text_b"]
        assert x["value"] in x["text_a"] and x["value"] in x["text_b"]
        assert _mask(a) != _mask(b)
    m = json.loads(out["twins_manifest.json"])
    assert m["kind"] == "frame_twins" and m["counts"]["pairs"] == 6
    assert m["files"] == {n: hashlib.sha256(out[n].encode("utf-8")).hexdigest()
                          for n in ("twins.jsonl", "twins_texts.json")}
    assert m["rewording"]["efforts"] == ["high"]
    with pytest.raises(ValueError, match="not a store manifest"):
        manifest_mod.combine([m])

    # two wordings that are one frame are not twins
    broken = copy.deepcopy(twins)
    pair = [r for r in broken if r["key_id"] == broken[0]["key_id"]]
    pair[1]["text"] = pair[0]["text"]
    with pytest.raises(AssembleError, match="one sentence once subject and value are masked"):
        asm.assemble_twins(toy, "dev", "dev1", seed, 6, broken, size="small", generator=GEN)
    with pytest.raises(AssembleError, match="planned record"):          # another N
        asm.assemble_twins(toy, "dev", "dev1", seed, 5, twins, size="small", generator=GEN)

    # refused for the test split, in the function and on the command line
    with pytest.raises(TwinsRefused):
        asm.assemble_twins(toy, "test", "test", 5, 6, twins, generator=GEN)
    d = tmp_path / "t"
    d.mkdir()
    (d / "twins_reworded.jsonl").write_text(dumps(twins), encoding="utf-8")
    base = ["--registry", str(TOY), "--twins", "6", "--out-dir", str(d)]
    assert asm.main(base + ["--split", "test", "--store", "test", "--seed", "5"]) == 2
    assert sorted(x.name for x in d.iterdir()) == ["twins_reworded.jsonl"]
    assert asm.main(base + ["--split", "dev", "--store", "dev1", "--seed", str(seed),
                            "--size", "small"]) == 0
    assert sorted(x.name for x in d.iterdir()) == [
        "twins.jsonl", "twins_manifest.json", "twins_reworded.jsonl", "twins_texts.json"]
    assert (d / "twins_texts.json").read_text(encoding="utf-8") == out["twins_texts.json"]
    capsys.readouterr()


def test_twins_never_enter_a_store(toy):
    seed = DEV_SEEDS["dev1"]
    store = stand_in(plan(toy, "dev", "dev1", seed, size="small"))
    twins = twin_stand_in(plan_twins(toy, "dev", "dev1", seed, 4, size="small"))
    with pytest.raises(AssembleError, match="not in the plan"):
        assemble(toy, "dev", "dev1", seed, store + twins, chunker=fits, generator=GEN,
                 size="small")
    text = assemble(toy, "dev", "dev1", seed, store, chunker=fits, generator=GEN,
                    size="small")["store.txt"]
    assert not any(t["subject"] in text for t in twins)


# ── the word limit against the real chunk budget ─────────────────────────────
@pytest.mark.skipif(not HAVE_TOKENIZERS, reason="needs nltk and tiktoken")
def test_a_full_store_with_every_record_at_the_word_limit_fits_nine_chunks():
    """filters.MAX_WORDS is set from this: a store planned from the committed registry,
    every sentence padded to exactly MAX_WORDS words, under the benchmark's chunker."""
    from hnav.labeling.genset.registry import DATA_DIR
    real = load_registry(DATA_DIR)
    filler = "the of is in that which by was has been as known to be recorded named".split()

    def pad(sentence, n):
        words = sentence.rstrip(".").split()
        i = 0
        while len(words) < n:
            words.insert(len(words) - 1, filler[i % len(filler)])
            i += 1
        return " ".join(words) + "."

    def chunks(records, n):
        context = asm.HEADER + "\n" + "".join(
            f"{r['position']}. {pad(r['canonical'], n)}\n" for r in records)
        got, fallback = asm.benchmark_chunker(context, real.composition.chunk_size)
        assert fallback is False
        return len(got)

    for split, store, seed, kw in (("test", "test", 7700, {}), ("calibration", "cal1", 7701, {}),
                                   ("dev", "dev2", DEV_SEEDS["dev2"], {})):
        records = plan(real, split, store, seed, **kw)
        assert len(records) == 1250
        assert max(len(r["canonical"].split()) for r in records) <= filters.MAX_WORDS
        assert chunks(records, filters.MAX_WORDS) <= real.composition.max_chunks == 9
        assert chunks(records, 30) > 9          # the limit of 24 November did not fit


# ── serials the chunker cuts from their record ───────────────────────────────
def test_serials_left_at_the_end_of_a_chunk_are_listed_with_their_roles(toy, reworded):
    """The benchmark's chunker can end a chunk with the next record's serial ("... 41."),
    whose sentence then opens the next chunk without a number. Assembly lists them."""
    by_position = {r["position"]: r for r in reworded}

    def cutting(context, size):
        lines = [ln for ln in context.split("\n") if ln]
        groups = [lines[:40], lines[40:80], lines[80:]]
        for a, b in ((groups[0], groups[1]), (groups[1], groups[2])):
            serial, rest = b[0].split(". ", 1)
            a.append(serial + ".")
            b[0] = rest
        return [" ".join(g) for g in groups], False

    m = json.loads(build(toy, reworded, chunker=cutting)["manifest.json"])
    cut = m["chunk_check"]["serials_cut_from_their_record"]
    # 1 header + 39 records in the first group: the first cut serial is 39, then 79
    assert [c["serial"] for c in cut] == [39, 79]
    for c in cut:
        r = by_position[c["serial"]]
        assert c == {"serial": r["position"], "record_id": r["record_id"], "role": r["role"],
                     "key_id": r["key_id"], "questioned": r["questioned"],
                     "chunk": 0 if c["serial"] == 39 else 1}
    # a chunk that merely ends in a number inside a sentence is not a cut serial
    assert asm.cut_serials(["0. A is 5. 1.", "B is 6. 2. C is 7."]) == [(1, 0)]
    assert asm.cut_serials(["0. A is b.", "1. C is d."]) == []
    assert asm.cut_serials(["0. A is b. 1. C is d.", "2. E is f."]) == []


@pytest.mark.skipif(not HAVE_TOKENIZERS, reason="needs nltk and tiktoken")
def test_the_real_chunker_cuts_serials_and_assembly_reports_them():
    from hnav.labeling.genset.registry import DATA_DIR
    real = load_registry(DATA_DIR)
    seed = DEV_SEEDS["dev2"]
    records = stand_in(plan(real, "dev", "dev2", seed))
    m = json.loads(assemble(real, "dev", "dev2", seed, records, generator=GEN)["manifest.json"])
    check = m["chunk_check"]
    assert check["status"] == "verified" and check["chunker"] == "benchmark"
    assert 1 < check["chunks"] <= 9
    cut = check["serials_cut_from_their_record"]
    assert len(cut) <= check["chunks"] - 1
    by_position = {r["position"]: r for r in records}
    assert all(c["role"] == by_position[c["serial"]]["role"] for c in cut)

"""Assembly of one store from its reworded records.  [offline]

Design: ``paper/PROTOCOL_TESTSET_DESIGN.md`` §3, §6 and §7. No language model is
called here. The plan is not read from disk: it is planned again from the
registry and the seed, and ``reworded.jsonl`` has to agree with it field by
field, so a record that was dropped, repeated or altered between the steps, or a
generator that changed after planning, stops the assembly.

    python -m hnav.labeling.genset.assemble --registry DIR --split test --store test \\
        --seed N --out-dir DIR [--reworded FILE] [--rewording-log FILE] \\
        [--skip-chunk-check] [--registered-commit HASH]
    python -m hnav.labeling.genset.assemble --split dev --store dev1 --seed 2026112501 \
        --size small --out-dir DIR
    python -m hnav.labeling.genset.assemble --split dev --store dev1 --seed 2026112501 \
        --size small --twins 60 --out-dir DIR      # the frame twins, not the store

``--registry`` defaults to the committed ``genset/data``; ``--reworded`` to
``<out-dir>/reworded.jsonl`` and ``--rewording-log`` to
``<out-dir>/rewording_log.jsonl`` when that file exists. Written to ``--out-dir``:

    store.txt         the context, in the benchmark's format: the header line
                      "Here is a list of facts:" and one "<serial>. <sentence>" per line
    questions.jsonl   one question per questioned key with its reference answer
    labels.csv        one row per record (serial, ids, role, relation, seen, subject,
                      value, frame condition, level, look-alike target, shares,
                      rewording source and flag)
    pair_labels.csv   constructed pair labels: a key's two versions are an update
                      conflict, and a strict conflict iff the relation is of the single
                      kind; a look-alike against each version of its key is neither
    frame_labels.csv  (added 25 November; the two files above keep their columns,
                      because their readers pin them) one row per record, same order
                      as labels.csv: serial, record_id, split, frame_source,
                      lookalike_frame_source, and masked_frame, a 12-hex id of the
                      sentence with subject and value masked, equal for two records
                      of a relation iff their masked frames are equal
    pair_frame_labels.csv  one row per row of pair_labels.csv, same order: pair_type,
                      key_id, record_id_a, record_id_b, shares_value (the two records
                      state one value), frame_shared (by construction: same-frame
                      versions, or a look-alike that took this version's frame) and
                      same_masked_frame (measured on the sentences; also true when
                      two independent rewordings happen to coincide)
    manifest.json     SHA-256 of the six files, seeds, size, generator commit, counts,
                      number of flagged records, rewording models and efforts, the
                      number of distinct masked frames per relation, outcome of the
                      chunk check

With ``--twins N`` the command assembles the frame twins of a calibration or
development store instead (refused for the test split): it reads
``<out-dir>/twins_reworded.jsonl`` (the rewording of ``twins_plan.jsonl``) and writes
``twins.jsonl`` (one pair per line), ``twins_texts.json`` (``{"a": [...], "b": [...]}``,
two aligned lists: ``a[i]`` and ``b[i]`` state the same fact about the same subject
in two frames, ``a`` the L1 wording and ``b`` the L2 one) and ``twins_manifest.json``.
Twins are never part of ``store.txt``.

Everything but ``store.txt`` holds reference answers or labels and stays offline.

Integrity checks; each one fails the assembly, nothing is repaired or trimmed:

    plan         every planned record is present exactly once and unaltered
    text         one line per record, with subject and value verbatim
    frames       a same-frame key states both versions in one sentence that differs
                 in the value only; a different-frame key does not; a look-alike with
                 ``lookalike_frame_source`` has that version's sentence once subject
                 and value are masked
    key_values   within a key neither value is a substring of the other (ignoring case,
                 and as the scorer sees them when the registry says so)
    answers      for a conflicted key the reference answer is the value at the higher
                 serial, and that is the new version
    chunks       the store fits the registry's chunk budget (nine chunks of 4,096
                 tokens) under the benchmark's own chunker (``chunk_text_into_sentences``,
                 punkt and the gpt-4o-mini encoding; used whenever nltk, tiktoken and
                 the punkt data are there, and the manifest then says
                 ``"fallback_chunker": false``). Without them the benchmark's chunker
                 cannot run; the check then reports "not verified"
                 and the command exits 3. The check also lists, as
                 ``serials_cut_from_their_record``, every record whose serial the
                 chunker left at the end of the chunk before it (see ``cut_serials``);
                 that is reported, not repaired. ``--skip-chunk-check`` assembles anyway and
                 the manifest records that the check was skipped.

Exit codes: 0 assembled, 1 integrity failure, 2 registered seed refused, 3 chunk
budget not verified.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import platform
import re
import sys
from collections import Counter
from pathlib import Path

from . import filters
from . import manifest as _manifest
from .plan import (FIELDS, LOOKALIKE_FRAME_SHARE, SIZES, SPLITS, PlanError,
                   RegisteredSeedError, SplitMixError, TwinsRefused, plan, plan_twins,
                   read_jsonl)
from .registry import Registry, RegistryError, compatible, load_registry

HEADER = "Here is a list of facts:"
REWORDING_FIELDS = ("attempts", "flagged", "model", "prompt_sha", "source")
REWORDING_OPTIONAL = ("effort",)        # added 25 November; absent means not recorded
REWORDING_SOURCES = ("model", "copied", "fallback")
LABEL_COLUMNS = ("serial", "record_id", "role", "key_id", "relation_id", "seen", "subject",
                 "value", "frame_condition", "level", "lookalike_of", "shares",
                 "rewording_source", "flagged")
PAIR_COLUMNS = ("pair_type", "key_id", "relation_id", "seen", "record_id_a", "serial_a",
                "record_id_b", "serial_b", "update_conflict", "strict_conflict")
# Added 25 November 2026 as files of their own: labels.csv and pair_labels.csv are read
# by code that pins their columns.
FRAME_COLUMNS = ("serial", "record_id", "split", "frame_source", "lookalike_frame_source",
                 "masked_frame")
PAIR_FRAME_COLUMNS = ("pair_type", "key_id", "record_id_a", "record_id_b", "shares_value",
                      "frame_shared", "same_masked_frame")
TWIN_OUTPUTS = ("twins.jsonl", "twins_texts.json")
OUTPUTS = ("store.txt", "questions.jsonl", "labels.csv", "pair_labels.csv",
           "frame_labels.csv", "pair_frame_labels.csv")


class AssembleError(RuntimeError):
    """An integrity check failed. ``check`` names it."""

    def __init__(self, check: str, message: str):
        super().__init__(f"[{check}] {message}")
        self.check = check


class ChunkNotVerified(AssembleError):
    """The benchmark's own chunker could not run, so the budget is unknown."""

    def __init__(self, message: str):
        super().__init__("chunks", "not verified: " + message)


# ── checks ───────────────────────────────────────────────────────────────────
def check_plan(reworded: list[dict], planned: list[dict]) -> None:
    ids = Counter(r.get("record_id") for r in reworded)
    want = {p["record_id"] for p in planned}
    repeated = sorted(i for i, n in ids.items() if n > 1)
    missing = sorted(want - set(ids))
    extra = sorted(str(i) for i in set(ids) - want)
    if repeated or missing or extra:
        raise AssembleError("plan", f"{len(missing)} planned record(s) missing "
                            f"{missing[:5]}, {len(repeated)} repeated {repeated[:5]}, "
                            f"{len(extra)} not in the plan {extra[:5]}")
    by_id = {p["record_id"]: p for p in planned}
    for r in reworded:
        p = by_id[r["record_id"]]
        if set(r) != set(FIELDS) | {"text", "rewording"}:
            raise AssembleError("plan", f"{r['record_id']}: fields differ from the contract: "
                                f"{sorted(set(r) ^ (set(FIELDS) | {'text', 'rewording'}))}")
        changed = [f for f in FIELDS if r[f] != p[f]]
        if changed:
            raise AssembleError("plan", f"{r['record_id']}: {changed} differ from the plan")
        rw = r["rewording"]
        if not isinstance(rw, dict) or not set(REWORDING_FIELDS) <= set(rw) \
                or not set(rw) <= set(REWORDING_FIELDS) | set(REWORDING_OPTIONAL) \
                or rw["source"] not in REWORDING_SOURCES or not isinstance(rw["flagged"], bool):
            raise AssembleError("plan", f"{r['record_id']}: malformed rewording object")
        # A look-alike that takes its key's frame is a copy when the rewording step made
        # it; its frame is checked on the sentence itself (check_frames), not on this tag.
        if r["lookalike_frame_source"] is None \
                and (rw["source"] == "copied") != (r["frame_source"] is not None):
            raise AssembleError("plan", f"{r['record_id']}: source 'copied' belongs to the new "
                                "version of a same-frame key and to a look-alike that takes "
                                "its key's frame, and to nothing else")


def check_text(records: list[dict]) -> None:
    for r in records:
        t = r["text"]
        if not isinstance(t, str) or not t or t != t.strip() or "\n" in t or "\r" in t:
            raise AssembleError("text", f"{r['record_id']}: the sentence is empty, padded or "
                                "spans several lines")
        if r["subject"] not in t:
            raise AssembleError("text", f"{r['record_id']}: subject is not verbatim in the sentence")
        if r["value"] not in t:
            raise AssembleError("text", f"{r['record_id']}: value is not verbatim in the sentence")


def _masked(r: dict) -> str:
    return r["text"].replace(r["subject"], "").replace(r["value"], "")


def _versions(records: list[dict]) -> dict[str, dict[str, dict]]:
    keys: dict[str, dict[str, dict]] = {}
    for r in records:
        if r["role"] in ("old", "new"):
            if r["role"] in keys.setdefault(r["key_id"], {}):
                raise AssembleError("plan", f"key {r['key_id']} has two {r['role']} versions")
            keys[r["key_id"]][r["role"]] = r
    for key_id, v in keys.items():
        if set(v) != {"old", "new"}:
            raise AssembleError("plan", f"key {key_id} lacks a version")
    return keys


def check_frames(records: list[dict]) -> None:
    for key_id, v in _versions(records).items():
        old, new = v["old"], v["new"]
        if old["value"] in new["text"] \
                or new["value"] in old["text"]:
            raise AssembleError("frames", f"key {key_id}: a version's sentence contains the "
                                "other version's value")
        same = _masked(old) == _masked(new)
        if old["frame_condition"] == "same" and not same:
            raise AssembleError("frames", f"key {key_id}: same-frame versions differ in more "
                                "than the value")
        if old["frame_condition"] == "different" and same:
            raise AssembleError("frames", f"key {key_id}: different-frame versions are the "
                                "same sentence once subject and value are masked")
    by_id = {r["record_id"]: r for r in records}
    for r in records:
        src_id = r["lookalike_frame_source"]
        if src_id is None:
            continue
        src = by_id.get(src_id)
        if r["role"] != "lookalike" or src is None or src["role"] not in ("old", "new") \
                or src["key_id"] != r["lookalike_of"]:
            raise AssembleError("frames", f"{r['record_id']}: lookalike_frame_source is not "
                                "a version of the key the look-alike belongs to")
        if _masked(r) != _masked(src):
            raise AssembleError("frames", f"{r['record_id']}: the look-alike does not have "
                                f"the frame of {src_id} once subject and value are masked")


def check_key_values(records: list[dict], registry: Registry | None = None) -> None:
    for key_id, v in _versions(records).items():
        old, new = v["old"]["value"], v["new"]["value"]
        ok = compatible(old, new) and (registry is None or registry.may_pair(
            registry.relation(v["old"]["relation_id"]).pool, old, new))
        if not ok:
            raise AssembleError("key_values", f"key {key_id}: one value is a substring of the "
                                "other; substring scoring could not tell them apart")


def reference_answers(records: list[dict]) -> dict[str, dict]:
    """key_id -> the record at the key's highest serial, over the questioned keys."""
    top: dict[str, dict] = {}
    for r in records:
        if r["questioned"] and (r["key_id"] not in top
                                or r["position"] > top[r["key_id"]]["position"]):
            top[r["key_id"]] = r
    return top


def check_answers(records: list[dict]) -> None:
    if sorted(r["position"] for r in records) != list(range(len(records))):
        raise AssembleError("answers", "serials are not 0..N-1 without gaps or repeats")
    top = reference_answers(records)
    for key_id, v in _versions(records).items():
        if not v["old"]["position"] < v["new"]["position"]:
            raise AssembleError("answers", f"key {key_id}: the old version does not come first")
        if top[key_id] is not v["new"] or top[key_id]["value"] != v["new"]["value"]:
            raise AssembleError("answers", f"key {key_id}: the reference answer is not the "
                                "value at the higher serial")


def benchmark_chunker(context: str, chunk_size: int) -> tuple[list[str], bool]:
    """``build_chunks`` of M2: the benchmark's chunker, or a fallback it reports.

    The benchmark's chunker calls ``nltk.download("punkt")`` on every use. When the
    punkt data is already on this machine that call is replaced by a no-op for the
    duration, so the check needs no network; the sentence splitting is unchanged.
    """
    from hnav.stage0.m2_retrieval_calibration import build_chunks  # lazy: numpy, nltk, tiktoken
    try:
        import nltk
        nltk.data.find("tokenizers/punkt")
    except (ImportError, LookupError):
        return build_chunks(context, chunk_size=chunk_size)
    download = nltk.download
    nltk.download = lambda *a, **k: True
    try:
        return build_chunks(context, chunk_size=chunk_size)
    finally:
        nltk.download = download


def cut_serials(chunks: list[str]) -> list[tuple[int, int]]:
    """``(serial, chunk index)`` for every serial the chunker left at the end of a chunk
    while its sentence opens the next one.

    punkt reads "<sentence>. 307." as the end of a sentence, so when the token budget
    runs out exactly there the number stays behind and record 307 reaches the page
    without it (``hnav/adapters/mab_adapter.py`` describes the same on sh_6k). Such a
    record cannot be addressed by its serial.
    """
    out = []
    for i, (chunk, following) in enumerate(zip(chunks, chunks[1:])):
        m = re.search(r"(?:^|\s)(\d+)\.$", chunk)
        if m and not re.match(r"\d+\.\s", following):
            out.append((int(m.group(1)), i))
    return out


def check_chunks(context: str, max_chunks: int, chunk_size: int, chunker=None) -> dict:
    try:
        chunks, used_fallback = (chunker or benchmark_chunker)(context, chunk_size)
    except ImportError as e:
        raise ChunkNotVerified(f"the benchmark's chunker cannot be imported ({e})") from e
    if used_fallback:
        raise ChunkNotVerified("nltk/tiktoken (or the punkt data) are missing and only the "
                               "fallback chunker ran; rerun where they are installed, or pass "
                               "--skip-chunk-check to assemble with the check recorded as skipped")
    if len(chunks) > max_chunks:
        raise AssembleError("chunks", f"the store takes {len(chunks)} chunks of {chunk_size} "
                            f"tokens; the budget is {max_chunks}. Nothing is trimmed.")
    return {"status": "verified", "chunks": len(chunks), "max_chunks": max_chunks,
            "chunk_size": chunk_size, "fallback_chunker": False,
            "chunker": "benchmark" if chunker is None else "injected",
            "serials_cut_from_their_record": cut_serials(chunks)}


# ── outputs ──────────────────────────────────────────────────────────────────
def store_text(records: list[dict]) -> str:
    return HEADER + "\n" + "".join(f"{r['position']}. {r['text']}\n" for r in records)


def _csv(columns, rows) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(columns)
    w.writerows(rows)
    return buf.getvalue()


def _yn(flag: bool) -> str:
    return "yes" if flag else "no"


def questions(registry: Registry, records: list[dict], store: str) -> list[dict]:
    top = reference_answers(records)
    serials: dict[str, list[int]] = {}
    for r in records:
        if r["questioned"]:
            serials.setdefault(r["key_id"], []).append(r["position"])
    out = []
    for n, key_id in enumerate(sorted(top), start=1):
        r = top[key_id]
        out.append({
            "question_id": f"{store}-q{n:04d}", "key_id": key_id,
            "relation_id": r["relation_id"], "seen": r["seen"],
            "stratum": "unique" if r["role"] == "unique" else "conflicted",
            "frame_condition": r["frame_condition"],
            "question": registry.relation(r["relation_id"]).ask(r["subject"]),
            "answer": r["value"], "answer_serial": r["position"],
            "serials": sorted(serials[key_id]),
        })
    return out


def frame_of(r: dict) -> str:
    """The masked frame of a record's sentence (subject and value masked, case folded)."""
    return filters.masked_frame(r["text"], r["subject"], r["value"])


def frame_id(r: dict) -> str:
    return _manifest.sha256_text(r["relation_id"] + "\n" + frame_of(r))[:12]


def label_rows(records: list[dict]) -> list[list]:
    return [[r["position"], r["record_id"], r["role"], r["key_id"], r["relation_id"],
             _yn(r["seen"]), r["subject"], r["value"], r["frame_condition"], r["level"],
             r["lookalike_of"] or "", r["shares"] or "", r["rewording"]["source"],
             _yn(r["rewording"]["flagged"])] for r in records]


def frame_rows(records: list[dict]) -> list[list]:
    return [[r["position"], r["record_id"], r["split"], r["frame_source"] or "",
             r["lookalike_frame_source"] or "", frame_id(r)] for r in records]


def frame_report(records: list[dict]) -> dict:
    """Per relation: records, distinct masked frames, and the size of the largest one."""
    per: dict[str, Counter] = {}
    for r in records:
        per.setdefault(r["relation_id"], Counter())[frame_of(r)] += 1
    return {rid: {"records": sum(c.values()), "distinct_masked_frames": len(c),
                  "largest_frame_records": max(c.values())}
            for rid, c in sorted(per.items())}


def pair_rows(registry: Registry, records: list[dict]) -> list[list]:
    return [row for row, _ in _pair_rows(registry, records)]


def pair_frame_rows(registry: Registry, records: list[dict]) -> list[list]:
    return [[row[0], row[1], row[4], row[6], *extra]
            for row, extra in _pair_rows(registry, records)]


def _pair_rows(registry: Registry, records: list[dict]) -> list[tuple[list, list]]:
    """``(row of pair_labels.csv, [shares_value, frame_shared, same_masked_frame])``."""
    keys = _versions(records)
    rows = []
    for key_id in sorted(keys):
        old, new = keys[key_id]["old"], keys[key_id]["new"]
        strict = registry.relation(old["relation_id"]).kind == "single"
        rows.append((["version", key_id, old["relation_id"], _yn(old["seen"]),
                      old["record_id"], old["position"], new["record_id"], new["position"],
                      "yes", _yn(strict)],
                     ["no", _yn(old["frame_condition"] == "same"),
                      _yn(frame_of(old) == frame_of(new))]))
    for r in records:
        if r["role"] != "lookalike":
            continue
        if r["lookalike_of"] not in keys:
            raise AssembleError("plan", f"{r['record_id']}: look-alike of an unknown key")
        for role in ("old", "new"):
            v = keys[r["lookalike_of"]][role]
            shared = r["lookalike_frame_source"] is not None and (
                r["lookalike_frame_source"] == v["record_id"]
                or v["frame_condition"] == "same")
            measured = frame_of(r) == frame_of(v)
            if shared and not measured:
                raise AssembleError("frames", f"{r['record_id']}: built to share the frame "
                                    f"of {v['record_id']} but the masked sentences differ")
            rows.append(([f"lookalike_{role}", r["lookalike_of"], r["relation_id"],
                          _yn(r["seen"]), r["record_id"], r["position"], v["record_id"],
                          v["position"], "no", "no"],
                         [_yn(r["value"] == v["value"]), _yn(shared), _yn(measured)]))
    return rows


def assemble(registry: Registry, split: str, store: str, seed: int, reworded: list[dict], *,
             registered_commit: str | None = None, skip_chunk_check: bool = False,
             chunker=None, generator: dict | None = None, inputs: dict | None = None,
             size: str = "full") -> dict:
    """All checks, then ``{file name: text}`` for the seven files of one store."""
    planned = plan(registry, split, store, seed, registered_commit, size)
    check_plan(reworded, planned)
    records = sorted(reworded, key=lambda r: r["position"])
    check_text(records)
    check_frames(records)
    check_key_values(records, registry)
    check_answers(records)
    context = store_text(records)
    comp = registry.composition
    if skip_chunk_check:
        chunk_check = {"status": "skipped", "chunks": None, "max_chunks": comp.max_chunks,
                       "chunk_size": comp.chunk_size, "fallback_chunker": None,
                       "chunker": None}
    else:
        chunk_check = check_chunks(context, comp.max_chunks, comp.chunk_size, chunker)

    qs = questions(registry, records, store)
    pairs = pair_rows(registry, records)
    pair_frames = pair_frame_rows(registry, records)
    out = {
        "store.txt": context,
        "questions.jsonl": "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs),
        "labels.csv": _csv(LABEL_COLUMNS, label_rows(records)),
        "pair_labels.csv": _csv(PAIR_COLUMNS, pairs),
        "frame_labels.csv": _csv(FRAME_COLUMNS, frame_rows(records)),
        "pair_frame_labels.csv": _csv(PAIR_FRAME_COLUMNS, pair_frames),
    }
    roles = Counter(r["role"] for r in records)
    gen = dict(generator if generator is not None else _manifest.generator_commit())
    gen.setdefault("python", platform.python_version())
    looks = [r for r in records if r["role"] == "lookalike"]
    look_pairs = [p for p in pair_frames if p[0] != "version"]
    if chunk_check.get("serials_cut_from_their_record") is not None:
        by_position = {r["position"]: r for r in records}
        chunk_check["serials_cut_from_their_record"] = [
            {"serial": s, "record_id": by_position[s]["record_id"],
             "role": by_position[s]["role"], "key_id": by_position[s]["key_id"],
             "questioned": by_position[s]["questioned"], "chunk": c}
            for s, c in chunk_check["serials_cut_from_their_record"] if s in by_position]
    chunk_check["max_words"] = filters.MAX_WORDS
    chunk_check["longest_record_words"] = max(len(r["text"].split()) for r in records)
    out["manifest.json"] = _manifest.dumps({
        "store": store, "split": split, "seed": seed, "size": size,
        "registered_commit": registered_commit,
        "registry_sha256": registry.sha256,
        "pool_split_seed": registry.pool_split_seed, "name_seed": registry.name_seed,
        "generator": gen,
        "files": {name: _manifest.sha256_text(out[name]) for name in OUTPUTS},
        "inputs": inputs or {},
        "counts": {
            "records": len(records), "roles": dict(sorted(roles.items())),
            "questions": len(qs),
            "questions_conflicted": sum(q["stratum"] == "conflicted" for q in qs),
            "questions_unique": sum(q["stratum"] == "unique" for q in qs),
            "version_pairs": sum(p[0] == "version" for p in pairs),
            "strict_conflict_pairs": sum(p[0] == "version" and p[-1] == "yes" for p in pairs),
            "lookalike_pairs": sum(p[0] != "version" for p in pairs),
            "flagged": sum(r["rewording"]["flagged"] for r in records),
            "rewording_sources": dict(sorted(Counter(
                r["rewording"]["source"] for r in records).items())),
            "lookalikes_frame_shared": sum(
                r["lookalike_frame_source"] is not None for r in looks),
            "lookalike_pairs_frame_shared": sum(p[-2] == "yes" for p in look_pairs),
            "lookalike_pairs_same_masked_frame": sum(p[-1] == "yes" for p in look_pairs),
            "version_pairs_same_masked_frame": sum(
                p[0] == "version" and p[-1] == "yes" for p in pair_frames),
        },
        "lookalike_frame_share": "%d/%d" % LOOKALIKE_FRAME_SHARE,
        "frames": {
            "per_relation": frame_report(records),
            "distinct_masked_frames": sum(
                v["distinct_masked_frames"] for v in frame_report(records).values()),
        },
        "rewording": {
            "models": sorted({str(r["rewording"]["model"]) for r in records}),
            "prompt_shas": sorted({str(r["rewording"]["prompt_sha"]) for r in records}),
            "efforts": sorted({str(r["rewording"].get("effort")) for r in records
                               if r["rewording"]["source"] == "model"}),
        },
        "chunk_check": chunk_check,
    })
    return out


def assemble_twins(registry: Registry, split: str, store: str, seed: int, n_pairs: int,
                   reworded: list[dict], *, registered_commit: str | None = None,
                   size: str = "full", generator: dict | None = None,
                   inputs: dict | None = None) -> dict:
    """The frame twins of one calibration or development store, as their own files.

    ``reworded`` is the rewording of ``plan_twins(...)``; it has to agree with that
    plan field by field. Every pair must be two sentences with the same subject and
    value whose masked frames differ. Nothing here goes into a store.
    """
    planned = plan_twins(registry, split, store, seed, n_pairs, registered_commit, size)
    check_plan(reworded, planned)
    records = sorted(reworded, key=lambda r: r["position"])
    check_text(records)
    pairs: dict[str, dict[str, dict]] = {}
    for r in records:
        if r["level"] in pairs.setdefault(r["key_id"], {}):
            raise AssembleError("plan", f"twin pair {r['key_id']} has two {r['level']} records")
        pairs[r["key_id"]][r["level"]] = r
    lines, a_texts, b_texts = [], [], []
    for key_id in sorted(pairs):
        a, b = pairs[key_id]["L1"], pairs[key_id]["L2"]
        if (a["subject"], a["value"], a["relation_id"]) != \
                (b["subject"], b["value"], b["relation_id"]):
            raise AssembleError("plan", f"twin pair {key_id}: the two records state "
                                "different facts")
        if frame_of(a) == frame_of(b):
            raise AssembleError("frames", f"twin pair {key_id}: the two wordings are one "
                                "sentence once subject and value are masked")
        lines.append({"pair_id": key_id, "split": split, "store": store,
                      "relation_id": a["relation_id"], "seen": a["seen"],
                      "subject": a["subject"], "value": a["value"],
                      "record_id_a": a["record_id"], "record_id_b": b["record_id"],
                      "level_a": "L1", "level_b": "L2",
                      "text_a": a["text"], "text_b": b["text"],
                      "flagged": bool(a["rewording"]["flagged"] or b["rewording"]["flagged"])})
        a_texts.append(a["text"])
        b_texts.append(b["text"])
    out = {
        "twins.jsonl": "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines),
        "twins_texts.json": json.dumps({"a": a_texts, "b": b_texts}, ensure_ascii=False,
                                       indent=1) + "\n",
    }
    gen = dict(generator if generator is not None else _manifest.generator_commit())
    gen.setdefault("python", platform.python_version())
    out["twins_manifest.json"] = _manifest.dumps({
        "store": store, "split": split, "seed": seed, "size": size, "kind": "frame_twins",
        "registered_commit": registered_commit, "registry_sha256": registry.sha256,
        "generator": gen,
        "files": {name: _manifest.sha256_text(out[name]) for name in TWIN_OUTPUTS},
        "inputs": inputs or {},
        "counts": {"pairs": len(lines), "records": len(records),
                   "flagged": sum(r["rewording"]["flagged"] for r in records),
                   "per_relation": dict(sorted(Counter(
                       x["relation_id"] for x in lines).items()))},
        "rewording": {
            "models": sorted({str(r["rewording"]["model"]) for r in records}),
            "prompt_shas": sorted({str(r["rewording"]["prompt_sha"]) for r in records}),
            "efforts": sorted({str(r["rewording"].get("effort")) for r in records}),
        },
    })
    return out


def write_outputs(out_dir: Path | str, outputs: dict) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in outputs.items():
        (out_dir / name).write_text(text, encoding="utf-8", newline="")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Assemble one store from reworded.jsonl.")
    ap.add_argument("--registry", default=None, help="registry directory (default: genset/data)")
    ap.add_argument("--split", required=True, choices=SPLITS)
    ap.add_argument("--store", required=True)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--size", default="full", choices=SIZES,
                    help="development stores only; must be the size the plan was made with")
    ap.add_argument("--twins", type=int, default=0, metavar="N",
                    help="assemble the N frame-twin pairs instead of the store "
                         "(calibration and dev splits only)")
    ap.add_argument("--reworded", default=None,
                    help="default: <out-dir>/reworded.jsonl (twins_reworded.jsonl with --twins)")
    ap.add_argument("--rewording-log", default=None,
                    help="hashed into the manifest; default: <out-dir>/rewording_log.jsonl "
                         "(twins_rewording_log.jsonl with --twins) if present")
    ap.add_argument("--skip-chunk-check", action="store_true")
    ap.add_argument("--registered-commit", default=None)
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    stem = "twins_" if args.twins else ""
    reworded_path = Path(args.reworded) if args.reworded else out_dir / f"{stem}reworded.jsonl"
    log_path = Path(args.rewording_log) if args.rewording_log \
        else out_dir / f"{stem}rewording_log.jsonl"
    try:
        registry = load_registry(args.registry)
        inputs = {"reworded_sha256": _manifest.sha256_file(reworded_path),
                  "rewording_log_sha256":
                      _manifest.sha256_file(log_path) if log_path.exists() else None}
        if args.twins:
            outputs = assemble_twins(registry, args.split, args.store, args.seed, args.twins,
                                     read_jsonl(reworded_path),
                                     registered_commit=args.registered_commit,
                                     size=args.size, inputs=inputs)
        else:
            outputs = assemble(registry, args.split, args.store, args.seed,
                               read_jsonl(reworded_path),
                               registered_commit=args.registered_commit,
                               skip_chunk_check=args.skip_chunk_check, inputs=inputs,
                               size=args.size)
    except (RegisteredSeedError, SplitMixError, TwinsRefused) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    except ChunkNotVerified as e:
        print(f"chunk budget {e}", file=sys.stderr)
        return 3
    except (AssembleError, PlanError, RegistryError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    write_outputs(out_dir, outputs)
    name = "twins_manifest.json" if args.twins else "manifest.json"
    manifest = json.loads(outputs[name])
    print(json.dumps({"out_dir": str(out_dir), "files": manifest["files"],
                      "counts": manifest["counts"],
                      **({} if args.twins else {"chunk_check": manifest["chunk_check"]})},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

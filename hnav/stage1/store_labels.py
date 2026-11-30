"""Keys, strata and harm from a generated store's label file.  [offline]

For the benchmark's subsets, the key of a record is read off its sentence by the
template parser (``hnav/labeling/conflict_analysis.py::parse``): strata come from
``question_strata.classify_questions``, the ground truth of a deletion from
``detector_gap.fact_table``. A generated store (``hnav/labeling/genset``,
``paper/PROTOCOL_TESTSET_DESIGN.md`` §7) is reworded, so no parser applies to it;
its keys were fixed when the store was constructed and are written to
``labels.csv``. This module is the adapter: the same quantities, taken from the
label file and from nothing else.

It is in the offline tier because the label file states which value is current.
Nothing under ``hnav/core/`` or ``hnav/adapters/`` may import it.

Record-level functions, all pure, all on a list of :class:`LabelRow`:

    read_labels             labels.csv -> rows, with the structural checks
    members                 key_id -> its rows in serial order
    current_serial/value    the row at the key's highest serial, and its value
    superseded_serials      rows for which a later row of the same key carries a
                            different value (the benchmark's own rule)
    key_strata              key_id -> "conflicted" | "unique"
    question_records        one record per question: stratum, target serial,
                            current and superseded values, frame condition, seen
    construction_groups     the construction-key oracle: same-key groups on a page
    oracle_suppress_serials what a perfect detector deletes on that page
    harm                    which deletions leave a key without its current value
    fact_table              the dictionary shape of ``detector_gap.fact_table``

A page is given as the collection of serials present on it; ``None`` means the
whole store (a store of nine chunks is retrieved whole at ``top_k`` 10).
"""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

LABEL_COLUMNS = ("serial", "record_id", "role", "key_id", "relation_id", "seen", "subject",
                 "value", "frame_condition", "level", "lookalike_of", "shares",
                 "rewording_source", "flagged")
ROLES = ("old", "new", "unique", "lookalike", "other")
QUESTIONED_ROLES = ("old", "new", "unique")
STRATA = ("conflicted", "unique")


class LabelError(ValueError):
    """The label file is not what the file contract says it is."""


@dataclass(frozen=True)
class LabelRow:
    serial: int
    record_id: str
    role: str
    key_id: str
    relation_id: str
    seen: bool
    subject: str
    value: str
    frame_condition: str
    level: str
    lookalike_of: str | None
    shares: str | None
    rewording_source: str
    flagged: bool

    @property
    def fact_id(self) -> str:
        return f"fact:{self.serial}"


def _flag(text: str, column: str, line: int) -> bool:
    if text not in ("yes", "no"):
        raise LabelError(f"line {line}: {column} is {text!r}, expected 'yes' or 'no'")
    return text == "yes"


def parse_labels(text: str) -> list[LabelRow]:
    """Rows of a ``labels.csv`` given as text, in serial order.

    Refuses a file whose columns are not the contract's, whose serials are not
    ``0..N-1`` exactly once each, or in which a record id repeats.
    """
    reader = csv.DictReader(io.StringIO(text))
    if tuple(reader.fieldnames or ()) != LABEL_COLUMNS:
        raise LabelError(f"columns are {reader.fieldnames}, expected {list(LABEL_COLUMNS)}")
    rows = []
    for n, r in enumerate(reader, start=2):
        if r["role"] not in ROLES:
            raise LabelError(f"line {n}: role {r['role']!r} is not one of {ROLES}")
        try:
            serial = int(r["serial"])
        except ValueError:
            raise LabelError(f"line {n}: serial {r['serial']!r} is not an integer") from None
        rows.append(LabelRow(
            serial=serial, record_id=r["record_id"], role=r["role"], key_id=r["key_id"],
            relation_id=r["relation_id"], seen=_flag(r["seen"], "seen", n),
            subject=r["subject"], value=r["value"], frame_condition=r["frame_condition"],
            level=r["level"], lookalike_of=r["lookalike_of"] or None,
            shares=r["shares"] or None, rewording_source=r["rewording_source"],
            flagged=_flag(r["flagged"], "flagged", n)))
    rows.sort(key=lambda r: r.serial)
    if [r.serial for r in rows] != list(range(len(rows))):
        raise LabelError("serials are not 0..N-1 without gaps or repeats")
    if len({r.record_id for r in rows}) != len(rows):
        raise LabelError("a record id occurs more than once")
    return rows


def read_labels(path: Path | str) -> list[LabelRow]:
    return parse_labels(Path(path).read_text(encoding="utf-8"))


# ── keys ─────────────────────────────────────────────────────────────────────
def members(rows: Sequence[LabelRow]) -> dict[str, list[LabelRow]]:
    out: dict[str, list[LabelRow]] = {}
    for r in sorted(rows, key=lambda r: r.serial):
        out.setdefault(r.key_id, []).append(r)
    return out


def current_serial(rows: Sequence[LabelRow]) -> dict[str, int]:
    """key_id -> the highest serial carrying that key."""
    return {k: m[-1].serial for k, m in members(rows).items()}


def current_value(rows: Sequence[LabelRow]) -> dict[str, str]:
    """key_id -> the value at the key's highest serial."""
    return {k: m[-1].value for k, m in members(rows).items()}


def superseded_serials(rows: Sequence[LabelRow]) -> set[int]:
    """Serials for which a LATER row of the same key carries a DIFFERENT value."""
    out = set()
    for m in members(rows).values():
        for i, r in enumerate(m):
            if any(later.value != r.value for later in m[i + 1:]):
                out.add(r.serial)
    return out


def key_strata(rows: Sequence[LabelRow]) -> dict[str, str]:
    """key_id -> ``conflicted`` when the key carries two different values,
    ``unique`` otherwise. Every key of the store gets a stratum, questioned or not."""
    return {k: "conflicted" if len({r.value for r in m}) > 1 else "unique"
            for k, m in members(rows).items()}


# ── questions ────────────────────────────────────────────────────────────────
def question_records(question_keys: Sequence[str], rows: Sequence[LabelRow]) -> list[dict]:
    """One record per question, in question order, from its key and the labels.

    ``question_keys[i]`` is the ``key_id`` question ``i`` asks about. The fields
    named as in ``question_strata.classify_questions`` mean the same thing here:
    ``stratum``, ``key``, ``target_serial`` (the serial holding the reference
    answer). ``superseded_values`` are the values the key carried before its
    current one, which is what a model that answers with the old value returns.
    """
    by_key = members(rows)
    strata = key_strata(rows)
    out = []
    for i, key_id in enumerate(question_keys):
        if key_id not in by_key:
            raise LabelError(f"question {i}: key {key_id!r} is not in the label file")
        m = by_key[key_id]
        top = m[-1]
        if any(r.role not in QUESTIONED_ROLES for r in m):
            raise LabelError(f"question {i}: key {key_id!r} holds a record that is not "
                             "questioned by construction")
        stale = [r for r in m if r.value != top.value]
        out.append({
            "index": i, "key": key_id, "stratum": strata[key_id],
            "target_serial": top.serial, "current_value": top.value,
            "serials": [r.serial for r in m],
            "superseded_serials": [r.serial for r in stale],
            "superseded_values": sorted({r.value for r in stale}),
            "relation_id": top.relation_id, "seen": top.seen,
            "frame_condition": top.frame_condition,
            "levels": [r.level for r in m], "subject": top.subject,
            "flagged": any(r.flagged for r in m),
        })
    return out


# ── the construction-key oracle and harm ─────────────────────────────────────
def _present(rows: Sequence[LabelRow], present: Iterable[int] | None) -> list[LabelRow]:
    if present is None:
        return sorted(rows, key=lambda r: r.serial)
    want = set(present)
    unknown = want - {r.serial for r in rows}
    if unknown:
        raise LabelError(f"{len(unknown)} serial(s) on the page are not in the label file, "
                         f"first={min(unknown)}")
    return [r for r in sorted(rows, key=lambda r: r.serial) if r.serial in want]


def construction_groups(rows: Sequence[LabelRow],
                        present: Iterable[int] | None = None) -> list[list[int]]:
    """Same-key groups of two or more records on the page, as sorted serials.

    This is the grouping a detector with perfect knowledge of the keys would
    produce. Groups are ordered by their lowest serial.
    """
    groups = [[r.serial for r in m] for m in members(_present(rows, present)).values()
              if len(m) > 1]
    return sorted(groups)


def oracle_suppress_serials(rows: Sequence[LabelRow],
                            present: Iterable[int] | None = None) -> list[int]:
    """What the construction-key oracle deletes: every record on the page that a
    later record of the same key ON THE PAGE supersedes with a different value."""
    return sorted(superseded_serials(_present(rows, present)))


def harm(rows: Sequence[LabelRow], deleted: Iterable[int],
         present: Iterable[int] | None = None) -> dict:
    """Account for a set of deletions on a page.

    A deletion is **harmful** when it leaves a key without its current value: the
    record carried the value at the key's highest serial in the store, and after
    all deletions no record on the page carries that value for that key. A key
    of which every record on the page is deleted is **erased**; an erased key
    whose current value was on the page is harmed as well.

    Every deleted serial falls in exactly one class:

        superseded   a later record of the same key on the page carries a
                     different value and survives or not: the intended deletion
        harmful      as defined above
        redundant    carried the current value, and another record of the key
                     still carries it on the page
        other        anything else (a stale record deleted although no later
                     version is on the page)
    """
    page = _present(rows, present)
    on_page = {r.serial for r in page}
    deleted = set(deleted)
    absent = deleted - on_page
    if absent:
        raise LabelError(f"{len(absent)} deleted serial(s) are not on the page, "
                         f"first={min(absent)}")
    current = current_value(rows)
    stale_on_page = superseded_serials(page)
    classes = {"superseded": [], "harmful": [], "redundant": [], "other": []}
    harmed, erased = [], []
    for key_id, m in members(page).items():
        gone = [r for r in m if r.serial in deleted]
        if not gone:
            continue
        kept = [r for r in m if r.serial not in deleted]
        had_current = any(r.value == current[key_id] for r in m)
        keeps_current = any(r.value == current[key_id] for r in kept)
        if not kept:
            erased.append(key_id)
        if had_current and not keeps_current:
            harmed.append(key_id)
        for r in gone:
            if r.value == current[key_id]:
                classes["redundant" if keeps_current else "harmful"].append(r.serial)
            elif r.serial in stale_on_page:
                classes["superseded"].append(r.serial)
            else:
                classes["other"].append(r.serial)
    roles = {r.key_id: r.role for r in rows}
    return {
        "n_deleted": len(deleted),
        "n_superseded": len(classes["superseded"]),
        "n_harmful": len(classes["harmful"]),
        "n_redundant": len(classes["redundant"]),
        "n_other": len(classes["other"]),
        "serials": {k: sorted(v) for k, v in classes.items()},
        "harmed_keys": sorted(harmed),
        "harmed_questioned_keys": sorted(k for k in harmed if roles[k] in QUESTIONED_ROLES),
        "erased_keys": sorted(erased),
        "n_superseded_on_page": len(stale_on_page),
        "n_superseded_missed": len(stale_on_page - deleted),
    }


# ── the shape detector_gap scores against ────────────────────────────────────
def fact_table(rows: Sequence[LabelRow], texts: dict[int, str] | None = None) -> dict:
    """The dictionary of ``detector_gap.fact_table``, with construction keys.

    ``by_id``       fact id -> ``(serial, text, key, value)``; the key is the
                    one-element-free tuple ``(relation_id, key_id)`` so that it
                    is hashable and never equal to a parser key
    ``superseded``  fact ids a later record of the same key supersedes
    ``latest``      key -> highest serial; ``latest_obj`` key -> its value
    ``members``     key -> ``[(serial, text, value)]`` in serial order

    ``texts`` maps a serial to its sentence (from the store text); without it the
    text field is the empty string.
    """
    texts = texts or {}
    by_id, latest, latest_obj, mem = {}, {}, {}, {}
    for key_id, m in members(rows).items():
        key = (m[0].relation_id, key_id)
        latest[key], latest_obj[key] = m[-1].serial, m[-1].value
        mem[key] = [(r.serial, texts.get(r.serial, ""), r.value) for r in m]
        for r in m:
            by_id[r.fact_id] = (r.serial, texts.get(r.serial, ""), key, r.value)
    return {"by_id": by_id,
            "superseded": {f"fact:{s}" for s in superseded_serials(rows)},
            "latest": latest, "latest_obj": latest_obj, "members": mem}

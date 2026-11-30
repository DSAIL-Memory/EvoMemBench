"""Construction labels of a generated store, as the tables a fit needs.  [offline]

The committed fitter (``geo_artifact.main``) takes its labels from the
benchmark's template parser and from the audited gold conflict dataset
(``same_key``, ``same_object``, ``is_hard_negative``). A store made by
``hnav/labeling/genset`` has neither: its sentences are reworded and no parser
reads them. It carries construction labels instead (``labels.csv``,
``pair_labels.csv``; contract in ``paper/PROTOCOL_TESTSET_DESIGN.md`` §7). This
module turns those labels into

    * a pair table over every unordered pair of records of one store, with one
      category per pair (:data:`CATEGORIES`) and a same-value flag;
    * per record: its key and whether it states the key's current value;
    * the harm account of a set of deletions (:func:`deletion_account`): a
      deletion is harmful when it leaves a key without its current value.

Nothing here reads a sentence to decide a label; the text is only checked to
contain the labelled subject and value. The generator package is not imported
(its files are read as files), so a change of its code cannot move a label
silently: an unexpected column value, a key without both versions, a look-alike
whose ``shares`` disagrees with its value, or a ``pair_labels.csv`` that differs
from what ``labels.csv`` implies all raise :class:`LabelError`.

Mapping to the committed fitter's fields (the interpretation the protocol has
to state for condition C3):

    same_key and not same_object   ->  category "version": the two versions of
                                       one key (always different values)
    is_hard_negative               ->  same relation, different subject: the
                                       three look-alike categories and
                                       "same_relation" (:data:`HARD_NEGATIVE`)
    same_object                    ->  ``same_value``: same relation and same
                                       value string, different key
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import pathlib
import re
from dataclasses import dataclass, field

import numpy as np

ROLES = ("old", "new", "unique", "lookalike", "other")
SHARES = ("old", "new", "none")
REQUIRED_LABEL_COLUMNS = ("serial", "record_id", "role", "key_id", "relation_id",
                          "subject", "value", "lookalike_of", "shares")
REQUIRED_PAIR_COLUMNS = ("pair_type", "key_id", "record_id_a", "serial_a",
                         "record_id_b", "serial_b", "update_conflict")
HEADER = "Here is a list of facts:"
_LINE_RE = re.compile(r"^(\d+)\. (.+)$")

# Pair categories, in the order of their integer codes.
CATEGORIES = (
    "version",              # 0  two versions of one key: THE positive
    "lookalike_old_value",  # 1  look-alike vs a version of its key, shares the old value
    "lookalike_new_value",  # 2  look-alike vs a version of its key, shares the new value
    "lookalike_no_value",   # 3  look-alike vs a version of its key, shares neither
    "same_relation",        # 4  same relation, different subject, not 1-3
    "same_subject",         # 5  same subject, different relation
    "unrelated",            # 6  different relation, different subject
)
CODE = {name: i for i, name in enumerate(CATEGORIES)}
HARD_NEGATIVE = ("lookalike_old_value", "lookalike_new_value",
                 "lookalike_no_value", "same_relation")


class LabelError(ValueError):
    """The label files of a store are inconsistent or not in the contract."""


@dataclass(frozen=True)
class PairTable:
    """Every unordered pair (a < b, by serial) of one store's records."""

    ia: np.ndarray            # serial of the earlier record
    ib: np.ndarray            # serial of the later record
    category: np.ndarray      # int8 codes into CATEGORIES
    same_value: np.ndarray    # same relation, same value, different key

    def __len__(self) -> int:
        return int(self.ia.shape[0])

    def mask(self, *names: str) -> np.ndarray:
        return np.isin(self.category, [CODE[n] for n in names])

    @property
    def positive(self) -> np.ndarray:
        return self.category == CODE["version"]

    @property
    def hard_negative(self) -> np.ndarray:
        return self.mask(*HARD_NEGATIVE)

    def counts(self) -> dict[str, int]:
        c = np.bincount(self.category, minlength=len(CATEGORIES))
        out = {name: int(c[i]) for i, name in enumerate(CATEGORIES)}
        out["same_value"] = int(self.same_value.sum())
        return out


@dataclass(frozen=True)
class StoreLabels:
    """One store's records in serial order (row index == serial)."""

    name: str
    record_id: tuple
    role: tuple
    key_id: tuple
    relation_id: tuple
    subject: tuple
    value: tuple
    lookalike_of: tuple       # key_id or None
    shares: tuple             # "old" / "new" / "none" or None
    texts: tuple | None = None
    manifest: dict | None = None
    extra: dict = field(default_factory=dict, compare=False)

    def __len__(self) -> int:
        return len(self.record_id)

    # ── records ──────────────────────────────────────────────────────────────
    @property
    def key_code(self) -> np.ndarray:
        return _codes(self.key_id)

    @property
    def is_current(self) -> np.ndarray:
        """True where the record is its key's highest serial. In a generated
        store that is every record except the old versions."""
        last: dict[str, int] = {}
        for s, k in enumerate(self.key_id):
            last[k] = s
        return np.array([last[k] == s for s, k in enumerate(self.key_id)], dtype=bool)

    def conflicted_keys(self) -> dict[str, tuple[int, int]]:
        """key_id -> (serial of the old version, serial of the new version)."""
        old = {k: s for s, (k, r) in enumerate(zip(self.key_id, self.role)) if r == "old"}
        new = {k: s for s, (k, r) in enumerate(zip(self.key_id, self.role)) if r == "new"}
        return {k: (old[k], new[k]) for k in sorted(old)}

    # ── pairs ────────────────────────────────────────────────────────────────
    def pair_table(self) -> PairTable:
        n = len(self)
        ia, ib = np.triu_indices(n, k=1)
        key = self.key_code
        rel = _codes(self.relation_id)
        subj = _codes(self.subject)
        val = _codes(self.value)
        key_index = {k: c for k, c in zip(self.key_id, key)}
        la = np.array([-1 if t is None else key_index[t] for t in self.lookalike_of])
        share = np.array([-1 if s is None else SHARES.index(s) for s in self.shares])

        same_key = key[ia] == key[ib]
        same_rel = rel[ia] == rel[ib]
        same_subj = subj[ia] == subj[ib]
        a_looks = la[ia] == key[ib]            # a is a look-alike of b's key
        b_looks = la[ib] == key[ia]
        look_share = np.where(a_looks, share[ia], np.where(b_looks, share[ib], -1))

        cat = np.full(ia.shape[0], CODE["unrelated"], dtype=np.int8)
        cat[same_subj & ~same_rel] = CODE["same_subject"]
        cat[same_rel & ~same_subj] = CODE["same_relation"]
        for s, name in enumerate(("lookalike_old_value", "lookalike_new_value",
                                  "lookalike_no_value")):
            cat[(a_looks | b_looks) & (look_share == s)] = CODE[name]
        cat[same_key] = CODE["version"]
        if np.any(same_rel & same_subj & ~same_key):
            raise LabelError(f"{self.name}: two keys share subject and relation")
        same_value = same_rel & (val[ia] == val[ib]) & ~same_key
        return PairTable(ia=ia, ib=ib, category=cat, same_value=same_value)


def _codes(values) -> np.ndarray:
    index: dict = {}
    return np.array([index.setdefault(v, len(index)) for v in values], dtype=np.int64)


# ── construction and validation ──────────────────────────────────────────────
def from_rows(name: str, rows: list[dict], texts: list[str] | None = None,
              manifest: dict | None = None) -> StoreLabels:
    """Build and validate a store from label rows (dicts with the columns of
    ``labels.csv``; ``serial`` may be int or str; empty string means None for
    ``lookalike_of`` and ``shares``)."""
    if not rows:
        raise LabelError(f"{name}: no records")
    for col in REQUIRED_LABEL_COLUMNS:
        missing = [i for i, r in enumerate(rows) if col not in r]
        if missing:
            raise LabelError(f"{name}: column {col!r} missing from the label rows")
    try:
        rows = sorted(rows, key=lambda r: int(r["serial"]))
        serials = [int(r["serial"]) for r in rows]
    except (TypeError, ValueError) as e:
        raise LabelError(f"{name}: a serial is not an integer ({e})") from e
    if serials != list(range(len(rows))):
        raise LabelError(f"{name}: serials are not 0..N-1 without gaps or repeats")
    none = lambda v: None if v in ("", None) else v
    store = StoreLabels(
        name=name,
        record_id=tuple(r["record_id"] for r in rows),
        role=tuple(r["role"] for r in rows),
        key_id=tuple(r["key_id"] for r in rows),
        relation_id=tuple(r["relation_id"] for r in rows),
        subject=tuple(r["subject"] for r in rows),
        value=tuple(r["value"] for r in rows),
        lookalike_of=tuple(none(r["lookalike_of"]) for r in rows),
        shares=tuple(none(r["shares"]) for r in rows),
        texts=None if texts is None else tuple(texts),
        manifest=manifest,
        extra={c: tuple(r[c] for r in rows) for c in rows[0]
               if c not in REQUIRED_LABEL_COLUMNS and all(c in r for r in rows)},
    )
    validate(store)
    return store


def validate(store: StoreLabels) -> None:
    """Every structural fact the pair table and the harm account rely on."""
    name, n = store.name, len(store)

    def fail(msg: str):
        raise LabelError(f"{name}: {msg}")

    if len(set(store.record_id)) != n:
        fail("record ids repeat")
    for s in range(n):
        if store.role[s] not in ROLES:
            fail(f"serial {s}: role {store.role[s]!r} is not one of {ROLES}")
        for col in ("key_id", "relation_id", "subject", "value"):
            if not getattr(store, col)[s]:
                fail(f"serial {s}: empty {col}")
        looks = store.role[s] == "lookalike"
        if looks != (store.lookalike_of[s] is not None) or looks != (store.shares[s] is not None):
            fail(f"serial {s}: lookalike_of and shares belong to look-alikes and to "
                 "nothing else")
        if looks and store.shares[s] not in SHARES:
            fail(f"serial {s}: shares {store.shares[s]!r} is not one of {SHARES}")

    members: dict[str, list[int]] = {}
    for s, k in enumerate(store.key_id):
        members.setdefault(k, []).append(s)
    key_of_slot: dict[tuple, str] = {}
    versions: dict[str, tuple[int, int]] = {}
    for k, ss in members.items():
        roles = sorted(store.role[s] for s in ss)
        if roles == ["new", "old"]:
            old, new = sorted(ss, key=lambda s: store.role[s] != "old")
            if not old < new:
                fail(f"key {k}: the old version does not come first")
            if store.value[old] == store.value[new]:
                fail(f"key {k}: both versions state the same value")
            versions[k] = (old, new)
        elif len(ss) != 1 or roles[0] in ("old", "new"):
            fail(f"key {k}: roles {roles}; a key is one old and one new version, or "
                 "a single record of another role")
        for col in ("relation_id", "subject"):
            if len({getattr(store, col)[s] for s in ss}) != 1:
                fail(f"key {k}: its records disagree on {col}")
        slot = (store.subject[ss[0]], store.relation_id[ss[0]])
        if key_of_slot.setdefault(slot, k) != k:
            fail(f"keys {key_of_slot[slot]} and {k} share subject and relation")

    for s in range(n):
        if store.role[s] != "lookalike":
            continue
        target = store.lookalike_of[s]
        if target not in versions:
            fail(f"serial {s}: look-alike of {target!r}, which is not a conflicted key")
        old, new = versions[target]
        if store.relation_id[s] != store.relation_id[old]:
            fail(f"serial {s}: a look-alike has another relation than its key")
        if store.subject[s] == store.subject[old]:
            fail(f"serial {s}: a look-alike has the subject of its key")
        is_old = store.value[s] == store.value[old]
        is_new = store.value[s] == store.value[new]
        want = "old" if is_old else "new" if is_new else "none"
        if store.shares[s] != want:
            fail(f"serial {s}: shares={store.shares[s]!r} but its value matches "
                 f"{want!r} of key {target}")

    if store.texts is not None:
        if len(store.texts) != n:
            fail(f"{len(store.texts)} sentences for {n} records")
        for s, t in enumerate(store.texts):
            if store.subject[s] not in t or store.value[s] not in t:
                fail(f"serial {s}: the sentence does not contain its subject and value")


def expected_pair_rows(store: StoreLabels) -> set[tuple]:
    """(pair_type, key_id, serial_a, serial_b, update_conflict) rows that
    ``pair_labels.csv`` must hold, derived from the record labels alone."""
    rows = set()
    versions = store.conflicted_keys()
    for k, (old, new) in versions.items():
        rows.add(("version", k, old, new, "yes"))
    for s, target in enumerate(store.lookalike_of):
        if target is not None:
            old, new = versions[target]
            rows.add(("lookalike_old", target, s, old, "no"))
            rows.add(("lookalike_new", target, s, new, "no"))
    return rows


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_csv(path: pathlib.Path, required: tuple) -> list[dict]:
    rows = list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))
    if not rows:
        raise LabelError(f"{path}: no rows")
    missing = [c for c in required if c not in rows[0]]
    if missing:
        raise LabelError(f"{path}: columns {missing} are missing; the label adapter "
                         "needs them (contract: PROTOCOL_TESTSET_DESIGN.md §7)")
    return rows


def parse_store_text(text: str) -> list[str]:
    lines = text.split("\n")
    if lines[0] != HEADER or lines[-1] != "":
        raise LabelError("store.txt does not start with the header line or does not "
                         "end with a newline")
    out = []
    for i, line in enumerate(lines[1:-1]):
        m = _LINE_RE.match(line)
        if not m or int(m.group(1)) != i:
            raise LabelError(f"store.txt line {i + 2}: expected '{i}. <sentence>'")
        out.append(m.group(2))
    return out


def load_store(store_dir, name: str | None = None, *,
               verify_manifest: bool = True) -> StoreLabels:
    """Read ``labels.csv``, ``pair_labels.csv``, ``store.txt`` and
    ``manifest.json`` of one assembled store and validate them against each
    other. With ``verify_manifest`` the three files must hash to the manifest's
    entries (a store edited after assembly is refused)."""
    d = pathlib.Path(store_dir)
    for f in ("labels.csv", "pair_labels.csv", "store.txt", "manifest.json"):
        if not (d / f).is_file():
            raise LabelError(f"{d}: {f} is missing")
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    if verify_manifest:
        for f in ("labels.csv", "pair_labels.csv", "store.txt"):
            want = (manifest.get("files") or {}).get(f)
            if want != _sha256(d / f):
                raise LabelError(f"{d}: {f} does not hash to the manifest's entry; "
                                 "the store was changed after assembly")
    texts = parse_store_text((d / "store.txt").read_text(encoding="utf-8"))
    rows = _read_csv(d / "labels.csv", REQUIRED_LABEL_COLUMNS)
    store = from_rows(name or manifest.get("store") or d.name, rows, texts, manifest)

    got = set()
    for r in _read_csv(d / "pair_labels.csv", REQUIRED_PAIR_COLUMNS):
        for side in ("a", "b"):
            s = int(r[f"serial_{side}"])
            if not 0 <= s < len(store) or store.record_id[s] != r[f"record_id_{side}"]:
                raise LabelError(f"{d}: pair_labels.csv names record "
                                 f"{r[f'record_id_{side}']} at serial {s}; labels.csv "
                                 "disagrees")
        got.add((r["pair_type"], r["key_id"], int(r["serial_a"]), int(r["serial_b"]),
                 r["update_conflict"]))
    want = expected_pair_rows(store)
    if got != want:
        raise LabelError(f"{d}: pair_labels.csv differs from what labels.csv implies "
                         f"({len(want - got)} rows missing, {len(got - want)} unexpected)")
    return store


# ── harm accounting ──────────────────────────────────────────────────────────
def deletion_account(store: StoreLabels, deleted) -> dict:
    """Classify a set of deleted serials, by the campaign's deletion criterion.

    For each key the current value is the value at its highest serial.

        superseded   the record states a value that is not the key's current one
        same_value   the record states the current value and another surviving
                     record of the key still states it
        harmful      the record states the current value and no surviving record
                     of the key does: the key is left without its current value

    ``keys_resolved`` counts conflicted keys whose old version is deleted while
    the new one survives (the outcome the method exists for); ``keys_erased``
    counts keys with at least one harmful deletion.
    """
    deleted = sorted({int(s) for s in deleted})
    n = len(store)
    if deleted and not (0 <= deleted[0] and deleted[-1] < n):
        raise LabelError(f"{store.name}: a deleted serial is outside 0..{n - 1}")
    gone = set(deleted)
    members: dict[str, list[int]] = {}
    for s, k in enumerate(store.key_id):
        members.setdefault(k, []).append(s)
    superseded, same_value, harmful = [], [], []
    for s in deleted:
        ss = members[store.key_id[s]]
        current = store.value[max(ss)]
        if store.value[s] != current:
            superseded.append(s)
        elif any(t not in gone and store.value[t] == current for t in ss):
            same_value.append(s)
        else:
            harmful.append(s)
    versions = store.conflicted_keys()
    resolved = [k for k, (old, new) in versions.items() if old in gone and new not in gone]
    return {
        "n_deleted": len(deleted),
        "n_superseded": len(superseded),
        "n_same_value": len(same_value),
        "n_harmful": len(harmful),
        "harmful_serials": harmful,
        "keys_erased": sorted({store.key_id[s] for s in harmful}),
        "n_conflicted_keys": len(versions),
        "keys_resolved": len(resolved),
    }

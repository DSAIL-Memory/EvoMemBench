"""Relation table, value pools and name parts of the generator.  [offline]

Design: ``paper/PROTOCOL_TESTSET_DESIGN.md`` §1, §2 and §7. A *registry* is a
directory with this layout (the committed one is ``genset/data/``; tests use a
toy one under ``hnav/tests/fixtures/genset_toy/``):

    relations.json     relation table, stores, composition, the two fixed seeds
    name_parts.json    one naming scheme per subject type
    pools/<kind>.json  one value pool per value kind

Nothing here draws by the store seed. Two seeds are fixed *inside* the registry
because every store has to agree on them:

* ``pool_split_seed`` splits each pool that both splits use into a test half
  and a calibration half. If the store seed did this, the test store and a
  calibration store would split the same pool differently and share values.
* ``name_seed`` salts the hash that assigns every possible subject name to one
  store slot (see ``names.py``), which is what makes the subjects of different
  stores disjoint without one store having to read another's plan.

Pool rules (``validate``; every one is tested with a deliberate violation):

* no duplicates ignoring case, inside a pool or across pools;
* no entry is a substring of another entry of the same pool, ignoring case --
  the scorer is substring match, so "York" beside "New York" would let the
  superseded value score as the current one. The only exception is a pair
  listed in the pool's ``never_pair`` (closed sets such as blood types, where
  "B positive" lies inside "AB positive" and neither can be dropped); the
  planner never puts such a pair into one key and ``assemble`` checks it again;
* no entry is on the pool's ``excluded`` list (known aliases and containers:
  "football" beside "association football", a denomination beside its religion);
* no digit and no full stop in a value (the rewording filter refuses digits and
  asks for one sentence);
* at least ``pool_min.seen`` entries when a seen relation uses the pool and
  ``pool_min.other`` otherwise; pools marked ``closed`` are as large as they are.

``relations.json`` may set ``"substring_rule": "scorer"`` (the committed registry
does; a registry without the key keeps the rules above unchanged). The substring
and duplicate rules are then applied to the values as the scorer sees them
(``normalize_answer``: lower case, punctuation removed, the articles a/an/the
removed), no ``never_pair`` exception is allowed, and no value of one pool may
equal a value of another after normalisation. "A positive" becomes "positive"
under the scorer and so lies inside every other positive blood type; the plain
rule does not see that.

    python -m hnav.labeling.genset.registry [--registry DIR]   # validate, print sizes
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import string
import sys
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"

GROUPS = ("seen", "unseen", "calibration")
SPLITS = ("test", "calibration")
KINDS = ("single", "multi")


class RegistryError(ValueError):
    """The registry breaks one of its rules. The message lists every breach."""


@dataclass(frozen=True)
class Relation:
    id: str
    group: str          # seen | unseen | calibration
    canonical: str      # with {s} and {o}
    subject_type: str
    pool: str
    kind: str           # single | multi
    question: str       # with {s}

    def sentence(self, subject: str, value: str) -> str:
        return self.canonical.replace("{s}", subject).replace("{o}", value)

    def ask(self, subject: str) -> str:
        return self.question.replace("{s}", subject)


@dataclass(frozen=True)
class Pool:
    kind: str
    values: tuple[str, ...]
    closed: bool
    never_pair: frozenset      # of frozenset({a.casefold(), b.casefold()})
    excluded: dict             # value -> reason
    description: str
    value_type: str = ""       # "person", "place", "organisation", "category"; "" if not given


@dataclass(frozen=True)
class StoreSpec:
    id: str
    split: str
    slot: int
    record_prefix: str
    key_prefix: str


@dataclass(frozen=True)
class Composition:
    conflicted_per_relation: int
    unique_per_relation: int
    others: int
    max_chunks: int
    chunk_size: int


def compatible(a: str, b: str) -> bool:
    """True when neither value contains the other, ignoring case (so also a != b)."""
    x, y = a.casefold(), b.casefold()
    return x not in y and y not in x


SUBSTRING_RULES = ("casefold", "scorer")


def normalize_answer(text: str) -> str:
    """The scorer's normalisation: lower case, punctuation removed, a/an/the removed.

    A transcription of ``hnav/labeling/counterfactual.py::normalize_answer`` (itself
    a transcription of the benchmark's evaluator). Copied because importing that
    module loads the benchmark file; ``test_genset_registry.py`` compares the two.
    """
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def scorer_compatible(a: str, b: str) -> bool:
    """True when neither value contains the other as the scorer sees them.

    The scorer counts an answer as correct when the normalised reference is a
    substring of the normalised answer, so two values that fail this test cannot
    be told apart by it in at least one direction.
    """
    x, y = normalize_answer(a), normalize_answer(b)
    return bool(x) and bool(y) and x not in y and y not in x


@dataclass(frozen=True)
class Registry:
    root: Path
    relations: tuple[Relation, ...]
    pools: dict
    name_parts: dict
    stores: dict
    composition: Composition
    pool_split_seed: int
    name_seed: int
    pool_min_seen: int
    pool_min_other: int
    sha256: str
    substring_rule: str = "casefold"   # or "scorer": rules on the scorer's normalised values

    # ── relations ────────────────────────────────────────────────────────────
    def relation(self, rel_id: str) -> Relation:
        for r in self.relations:
            if r.id == rel_id:
                return r
        raise KeyError(rel_id)

    def relations_for(self, split: str) -> tuple[Relation, ...]:
        """Test store: seen + unseen. Calibration stores: seen + calibration-only."""
        if split not in SPLITS:
            raise RegistryError(f"unknown split {split!r}")
        other = "unseen" if split == "test" else "calibration"
        return tuple(r for r in self.relations if r.group in ("seen", other))

    def seen_flag(self, relation: Relation, split: str) -> bool:
        """``seen`` of a record: every calibration relation is seen by the refit."""
        return True if split == "calibration" else relation.group == "seen"

    # ── pools ────────────────────────────────────────────────────────────────
    def pool_is_split(self, kind: str) -> bool:
        """A pool is split when relations of both splits draw from it."""
        used = {s for s in SPLITS for r in self.relations_for(s) if r.pool == kind}
        return len(used) == 2

    def pool_halves(self, kind: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """``(test half, calibration half)``; fixed by ``pool_split_seed`` alone."""
        values = list(self.pools[kind].values)
        random.Random(f"{self.pool_split_seed}|pool|{kind}").shuffle(values)
        cut = (len(values) + 1) // 2
        return tuple(values[:cut]), tuple(values[cut:])

    def pool_values(self, kind: str, split: str) -> tuple[str, ...]:
        """The values a store of ``split`` may draw from this pool."""
        if split not in SPLITS:
            raise RegistryError(f"unknown split {split!r}")
        if not self.pool_is_split(kind):
            return self.pools[kind].values
        test, cal = self.pool_halves(kind)
        return test if split == "test" else cal

    def may_pair(self, kind: str, a: str, b: str) -> bool:
        """May ``a`` and ``b`` be the two values of one key?"""
        if self.substring_rule == "scorer":
            return compatible(a, b) and scorer_compatible(a, b)
        return compatible(a, b)

    def person_valued(self, relation: Relation) -> bool:
        """True when the relation's pool is declared as a pool of people."""
        return self.pools[relation.pool].value_type == "person"

    def all_values(self) -> list[str]:
        return [v for p in self.pools.values() for v in p.values]


# ── loading ──────────────────────────────────────────────────────────────────
def _read(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise RegistryError(f"missing registry file {path}") from e


def registry_files(root: Path) -> list[Path]:
    """The files that make up a registry (and its hash), in a fixed order."""
    root = Path(root)
    return [root / "relations.json", root / "name_parts.json",
            *sorted((root / "pools").glob("*.json"))]


def load_registry(root: Path | str | None = None, validate_rules: bool = True) -> Registry:
    root = Path(root) if root is not None else DATA_DIR
    table = _read(root / "relations.json")
    name_parts = _read(root / "name_parts.json")

    relations = tuple(Relation(id=r["id"], group=r["group"], canonical=r["canonical"],
                               subject_type=r["subject_type"], pool=r["pool"],
                               kind=r["kind"], question=r["question"])
                      for r in table["relations"])
    pools = {}
    for path in sorted((root / "pools").glob("*.json")):
        raw = _read(path)
        kind = raw["kind"]
        if kind in pools:
            raise RegistryError(f"two pool files declare the kind {kind!r}")
        pools[kind] = Pool(
            kind=kind, values=tuple(raw["values"]), closed=bool(raw.get("closed", False)),
            never_pair=frozenset(frozenset(v.casefold() for v in pair)
                                 for pair in raw.get("never_pair", [])),
            excluded=dict(raw.get("excluded", {})),
            description=raw.get("description", ""),
            value_type=raw.get("value_type", ""))
    stores = {sid: StoreSpec(id=sid, split=s["split"], slot=int(s["slot"]),
                             record_prefix=s["record_prefix"], key_prefix=s["key_prefix"])
              for sid, s in table["stores"].items()}
    comp = table["composition"]
    h = hashlib.sha256()
    for path in registry_files(root):
        h.update(path.relative_to(root).as_posix().encode() + b"\0")
        h.update(path.read_bytes() + b"\0")
    reg = Registry(
        root=root, relations=relations, pools=pools, name_parts=name_parts, stores=stores,
        composition=Composition(
            conflicted_per_relation=int(comp["conflicted_per_relation"]),
            unique_per_relation=int(comp["unique_per_relation"]),
            others=int(comp["others"]), max_chunks=int(comp["max_chunks"]),
            chunk_size=int(comp["chunk_size"])),
        pool_split_seed=int(table["pool_split_seed"]), name_seed=int(table["name_seed"]),
        pool_min_seen=int(table["pool_min"]["seen"]),
        pool_min_other=int(table["pool_min"]["other"]),
        sha256=h.hexdigest(),
        substring_rule=table.get("substring_rule", "casefold"))
    if validate_rules:
        problems = validate(reg)
        if problems:
            raise RegistryError(f"{len(problems)} problem(s) in registry {root}:\n  "
                                + "\n  ".join(problems))
    return reg


# ── validation ───────────────────────────────────────────────────────────────
def _slots(template: str) -> list[str]:
    return [name for _, name, _, _ in string.Formatter().parse(template) if name is not None]


def _bad_text(v) -> str | None:
    if not isinstance(v, str) or not v:
        return "is not a non-empty string"
    if v != v.strip() or "\n" in v or "  " in v:
        return "has stray whitespace"
    if any(ch.isdigit() for ch in v):
        return "contains a digit"
    if "." in v:
        return "contains a full stop"
    if "{" in v or "}" in v:
        return "contains a brace"
    return None


def validate_pool(pool: Pool) -> list[str]:
    """Rule breaches inside one pool."""
    out = []
    k = pool.kind
    seen: dict[str, str] = {}
    for v in pool.values:
        bad = _bad_text(v)
        if bad:
            out.append(f"pool {k}: value {v!r} {bad}")
            continue
        cf = v.casefold()
        if cf in seen:
            out.append(f"pool {k}: duplicate {v!r} / {seen[cf]!r} (ignoring case)")
        seen.setdefault(cf, v)
    excluded = {e.casefold(): why for e, why in pool.excluded.items()}
    for cf, v in seen.items():
        if cf in excluded:
            out.append(f"pool {k}: {v!r} is excluded as an alias or container ({excluded[cf]})")
    items = sorted(seen.items())
    listed = set()
    for i, (a_cf, a) in enumerate(items):
        for b_cf, b in items[i + 1:]:
            if a_cf in b_cf or b_cf in a_cf:
                pair = frozenset((a_cf, b_cf))
                if pair in pool.never_pair:
                    listed.add(pair)
                else:
                    out.append(f"pool {k}: {a!r} and {b!r}: one is a substring of the other")
    for pair in pool.never_pair - listed:
        out.append(f"pool {k}: never_pair entry {sorted(pair)} is not a substring pair "
                   "of the pool")
    if pool.never_pair and not pool.closed:
        out.append(f"pool {k}: never_pair is allowed in closed pools only")
    return out


def validate_pool_scorer(pool: Pool) -> list[str]:
    """Breaches inside one pool under the scorer's normalisation (``substring_rule: scorer``)."""
    out = []
    k = pool.kind
    if pool.never_pair:
        out.append(f"pool {k}: never_pair is not allowed under the scorer substring rule")
    norm = []
    for v in pool.values:
        if not isinstance(v, str):
            continue
        n = normalize_answer(v)
        if not n:
            out.append(f"pool {k}: value {v!r} is empty after the scorer's normalisation")
        else:
            norm.append((n, v))
    norm.sort()
    for i, (a_n, a) in enumerate(norm):
        for b_n, b in norm[i + 1:]:
            if a.casefold() == b.casefold():
                continue                      # reported as a duplicate by validate_pool
            if a_n == b_n:
                out.append(f"pool {k}: {a!r} and {b!r} are the same value for the scorer "
                           f"({a_n!r})")
            elif a_n in b_n or b_n in a_n:
                out.append(f"pool {k}: {a!r} and {b!r}: one is a substring of the other "
                           f"for the scorer ({a_n!r} / {b_n!r})")
    return out


def validate(reg: Registry) -> list[str]:
    """Every breach of the registry rules, as text; empty when the registry is sound."""
    out: list[str] = []
    if reg.substring_rule not in SUBSTRING_RULES:
        out.append(f"unknown substring_rule {reg.substring_rule!r}")
    scorer = reg.substring_rule == "scorer"
    ids = [r.id for r in reg.relations]
    for rid in sorted({i for i in ids if ids.count(i) > 1}):
        out.append(f"relation id {rid} appears more than once")
    canon = [r.canonical for r in reg.relations]
    for c in sorted({c for c in canon if canon.count(c) > 1}):
        out.append(f"canonical sentence used by two relations: {c!r}")
    for r in reg.relations:
        if r.group not in GROUPS:
            out.append(f"{r.id}: unknown group {r.group!r}")
        if r.kind not in KINDS:
            out.append(f"{r.id}: unknown kind {r.kind!r}")
        if r.group == "unseen" and r.kind != "single":
            out.append(f"{r.id}: an unseen relation must be of the single kind")
        if sorted(_slots(r.canonical)) != ["o", "s"] or not r.canonical.endswith("."):
            out.append(f"{r.id}: canonical sentence needs one {{s}}, one {{o}} and a final stop")
        if _slots(r.question) != ["s"] or not r.question.endswith("?"):
            out.append(f"{r.id}: question needs exactly one {{s}} and a question mark")
        if r.pool not in reg.pools:
            out.append(f"{r.id}: no pool {r.pool!r}")
        if r.subject_type not in reg.name_parts.get("schemes", {}):
            out.append(f"{r.id}: no naming scheme for subject type {r.subject_type!r}")
    for g in ("seen",):
        if not any(r.group == g for r in reg.relations):
            out.append("the registry has no seen relation")

    # pools
    where: dict[str, str] = {}
    where_norm: dict[str, tuple[str, str]] = {}
    for kind, pool in sorted(reg.pools.items()):
        out.extend(validate_pool(pool))
        if scorer:
            out.extend(validate_pool_scorer(pool))
        for v in pool.values:
            if isinstance(v, str):
                cf = v.casefold()
                if cf in where and where[cf] != kind:
                    out.append(f"value {v!r} is in two pools: {where[cf]} and {kind}")
                elif scorer:
                    n = normalize_answer(v)
                    if n in where_norm and where_norm[n][0] != kind:
                        out.append(f"value {v!r} of pool {kind} and {where_norm[n][1]!r} of pool "
                                   f"{where_norm[n][0]} are the same value for the scorer")
                    where_norm.setdefault(n, (kind, v))
                where.setdefault(cf, kind)
        users = [r for r in reg.relations if r.pool == kind]
        if not users:
            out.append(f"pool {kind}: no relation uses it")
            continue
        need = reg.pool_min_seen if any(r.group == "seen" for r in users) else reg.pool_min_other
        if not pool.closed and len(pool.values) < need:
            out.append(f"pool {kind}: {len(pool.values)} entries, at least {need} required")
        for split in SPLITS:
            if any(r.pool == kind for r in reg.relations_for(split)) \
                    and len(reg.pool_values(kind, split)) < 3:
                out.append(f"pool {kind}: fewer than three values for the {split} split")

    # stores
    slots = [s.slot for s in reg.stores.values()]
    if sorted(slots) != list(range(len(slots))):
        out.append(f"store slots must be 0..{len(slots) - 1} without repeats, got {sorted(slots)}")
    for attr in ("record_prefix", "key_prefix"):
        vals = [getattr(s, attr) for s in reg.stores.values()]
        if len(set(vals)) != len(vals):
            out.append(f"stores share a {attr}")
    for s in reg.stores.values():
        if s.split not in SPLITS:
            out.append(f"store {s.id}: unknown split {s.split!r}")

    # name parts
    shared = reg.name_parts.get("shared", {})
    for name, parts in sorted(shared.items()):
        out.extend(_validate_parts(f"shared list {name}", parts))
    for stype, scheme in sorted(reg.name_parts.get("schemes", {}).items()):
        pattern = scheme.get("pattern", "")
        slots_ = _slots(pattern)
        if not slots_ or len(set(slots_)) != len(slots_):
            out.append(f"scheme {stype}: pattern needs distinct slots, got {pattern!r}")
        for slot in slots_:
            src = scheme.get("parts", {}).get(slot)
            if isinstance(src, str) and src.startswith("@"):
                if src[1:] not in shared:
                    out.append(f"scheme {stype}: slot {slot} points at missing list {src}")
            elif isinstance(src, list):
                out.extend(_validate_parts(f"scheme {stype}, slot {slot}", src))
            else:
                out.append(f"scheme {stype}: slot {slot} has no part list")
    return out


def _validate_parts(label: str, parts) -> list[str]:
    out = []
    if not isinstance(parts, list) or not parts:
        return [f"{label}: empty"]
    seen = set()
    for p in parts:
        bad = _bad_text(p)
        if bad:
            out.append(f"{label}: part {p!r} {bad}")
            continue
        if p.casefold() in seen:
            out.append(f"{label}: duplicate part {p!r}")
        seen.add(p.casefold())
    return out


# ── CLI ──────────────────────────────────────────────────────────────────────
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--registry", default=None, help="registry directory (default: genset/data)")
    args = ap.parse_args(argv)
    try:
        reg = load_registry(args.registry)
    except RegistryError as e:
        print(e, file=sys.stderr)
        return 1
    print(f"registry {reg.root}  sha256 {reg.sha256}")
    print(f"relations: " + ", ".join(
        f"{g} {sum(r.group == g for r in reg.relations)}" for g in GROUPS))
    if any(p.value_type for p in reg.pools.values()):
        test = reg.relations_for("test")
        print(f"person-valued relations in the test store: "
              f"{sum(reg.person_valued(r) for r in test)} of {len(test)}")
    for kind, pool in sorted(reg.pools.items()):
        users = ",".join(r.id for r in reg.relations if r.pool == kind)
        mode = "split" if reg.pool_is_split(kind) else "whole"
        print(f"  pool {kind:<16} {len(pool.values):>3} {mode:<5} "
              f"{'closed ' if pool.closed else ''}{users}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

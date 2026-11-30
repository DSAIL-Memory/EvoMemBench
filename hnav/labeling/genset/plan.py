"""The plan of one store: every record in canonical wording, nothing reworded.  [offline]

Design: ``paper/PROTOCOL_TESTSET_DESIGN.md`` §3, §4 and §7. No language model is
called here; the plan is a pure function of the registry, the store and the seed.

    python -m hnav.labeling.genset.plan --registry DIR --split test --store test \\
        --seed N --out-dir DIR [--registered-commit HASH]
    python -m hnav.labeling.genset.plan --split calibration --store cal1 --seed N --out-dir DIR
    python -m hnav.labeling.genset.plan --split dev --store dev1 --seed 2026112501 \
        --size small --twins 60 --out-dir DIR

``--registry`` defaults to the committed ``genset/data``. The command writes
``<out-dir>/plan.jsonl`` (one record per line, in store order) and prints counts
only. The registered seeds (``REGISTERED_SEEDS``) are refused unless
``--registered-commit`` names the commit at which the protocol was registered:
no record of the real sets may exist before that day.

Development split (``--split dev``). Development stores are data the method may
be developed on; they are not part of the registered design and are kept apart
from it by mechanism, not by care:

* stores ``dev1`` .. ``dev9`` with the seeds 2026112501 .. 2026112509
  (``DEV_SEEDS``), one fixed seed per store. A development seed or store is
  refused in the test and calibration splits, a registered seed, a registry
  store or ``--registered-commit`` is refused in the development split;
* subjects come from the development share of the name space (``names.py``),
  which no store of the registry ever draws from;
* relations and values are those of the calibration split (seen relations and
  calibration-only relations, calibration halves of the pools), so no relation
  that only the test store has and no value of a test half appears in
  development data. Every record is ``seen``;
* ``--size full`` uses the registry's composition, ``--size small`` scales it by
  4/15 (4 conflicted keys and 1 unique key per relation for the registered
  15 / 5), which gives a store of about 300 records for 20 relations.

Frame twins (``--twins N``; calibration and development splits only, refused for
the test split). ``<out-dir>/twins_plan.jsonl`` holds N pairs of records with
role ``twin``: the same canonical fact twice (same subject, same value), one
record at level L1 and one at L2, marked as a different-frame key so that the
rewording step gives them two independent rewordings whose masked frames differ.
Their subjects are fresh names of the store's own name partition, drawn after
the store's subjects, so a twin never repeats a subject of its store. Twins are
never placed in a store; ``assemble.assemble_twins`` writes them to their own
files. They let a refit estimate what changes when only the wording changes.

What a store holds, for R relations and the registry's composition
(15 / 5 / 250 in the design, so 1,250 records for R = 20):

* ``conflicted_per_relation`` keys per relation, two versions each (``old``, ``new``);
* one look-alike per conflicted key: same relation, a fresh subject. Half of
  them share a value with the key, half of those its old value and half its new
  one. The halves are exact over the store and as even as whole numbers allow
  within the seen and the unseen relations and within each relation;
* ``LOOKALIKE_FRAME_SHARE`` (one half) of the look-alikes take the frame of the
  key they belong to: their ``lookalike_frame_source`` names a version of that
  key, and the rewording step copies that version's sentence and replaces the
  subject (and the value, when it differs) by code. (``frame_source`` keeps its
  one meaning, the old version of a same-frame key on that key's new version,
  and stays null on every look-alike.) Without them a same-frame key's two
  versions are one sentence while its look-alike is always another sentence, and
  token overlap alone would tell a version pair from a look-alike pair. The
  source is the old version of a same-frame key (the new one is itself a copy,
  so both have that frame); for a different-frame key it is the version whose
  value the look-alike shares, or one of the two drawn by seed when it shares
  none. The share is exact over the store and as even as whole numbers allow
  within seen/unseen, within each relation and within each cell of
  (relation, frame condition of the key, value shared). A look-alike without
  ``lookalike_frame_source`` is reworded independently, as before;
* ``unique_per_relation`` questioned keys with a single version;
* ``others`` further facts: a second fact about a questioned subject under
  another relation of its subject type. Subject types with one relation get none.

Wording (§4): half of the conflicted keys are same-frame, half different-frame.
The half is exact over the store and as even as whole numbers allow, nested in
this order: within the seen and the unseen relations, inside them within the
person-valued and the other relations (``person_valued``), inside those within
the single-valued and the multi-valued relations, and last within each
relation. Frame condition is therefore not confounded with the value type or
the kind of a relation. A same-frame key has one level for both versions and its
new version carries ``frame_source``; a different-frame key has one version of
each level, and which one is L1 is balanced. Every other record draws L1 or L2,
balanced per role; a look-alike that copies a frame has the level of its source.

Values: the two values of a key never contain one another (``registry.may_pair``),
a look-alike that shares nothing takes a value compatible with both, and an
"other" fact takes a value compatible with every value of its subject's
questioned key. Values are dealt from seeded shuffles of the pool half, so every
value of a pool is used about equally often.

Positions: a seeded random order of all records; of a key's two positions the
old version takes the lower.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from .names import NameFactory, NameSupplyError
from .registry import Registry, RegistryError, StoreSpec, load_registry

REGISTERED_SEEDS = {"test": 2026112601, "cal1": 2026112611, "cal2": 2026112612,
                    "cal3": 2026112613, "cal4": 2026112614}

FIELDS = ("record_id", "split", "store", "position", "role", "key_id", "relation_id",
          "seen", "subject", "subject_type", "value", "canonical", "frame_condition",
          "level", "frame_source", "lookalike_of", "shares", "questioned",
          "lookalike_frame_source")
LEVELS = ("L1", "L2")

SPLITS = ("test", "calibration", "dev")
DEV_SPLIT = "dev"
# Development stores: one fixed seed per store, outside the registered range
# (2026112601, 2026112611..14) and never accepted by a registered split.
DEV_SEEDS = {f"dev{i}": 2026112500 + i for i in range(1, 10)}
# size -> the sub-slots of the development name share the store draws from
DEV_SIZES = {"small": frozenset({0}), "full": frozenset({1, 2, 3})}
DEV_SMALL_SCALE = (4, 15)          # small composition = registry composition x 4/15
SIZES = ("full", "small")
# Share of the look-alikes that take the frame of the key they belong to.
LOOKALIKE_FRAME_SHARE = (1, 2)
TWIN_ROLE = "twin"


class PlanError(RuntimeError):
    """The store asked for cannot be planned from this registry."""


class RegisteredSeedError(PlanError):
    """A registered seed was used without the registration commit."""


class SplitMixError(PlanError):
    """Development data was asked for where registered data is expected, or the
    other way round (store, seed, size or registration commit of the wrong kind)."""


class TwinsRefused(PlanError):
    """Frame twins were asked for the test split."""


def guard_seed(seed: int, store: str, registered_commit: str | None) -> None:
    """Refuse the registered seeds until the protocol is registered."""
    if seed not in REGISTERED_SEEDS.values():
        return
    if not registered_commit:
        raise RegisteredSeedError(
            f"seed {seed} is a registered seed; it may be used only after registration, "
            "with --registered-commit <hash of the registration commit>")
    if not re.fullmatch(r"[0-9a-f]{7,40}", registered_commit):
        raise RegisteredSeedError(f"--registered-commit {registered_commit!r} is not a commit hash")
    if REGISTERED_SEEDS.get(store) != seed:
        raise RegisteredSeedError(f"seed {seed} is not the registered seed of store {store!r}")


def guard_split(registry: Registry, split: str, store: str, seed: int,
                registered_commit: str | None, size: str) -> None:
    """Keep development stores and registered stores apart, in both directions."""
    if split not in SPLITS:
        raise PlanError(f"unknown split {split!r}; the splits are {SPLITS}")
    if size not in SIZES:
        raise PlanError(f"unknown size {size!r}; the sizes are {SIZES}")
    if split == DEV_SPLIT:
        if registered_commit:
            raise SplitMixError("a development store is never a registered store; "
                                "--registered-commit is refused in the dev split")
        if store in registry.stores:
            raise SplitMixError(f"store {store!r} is a store of the registry "
                                f"({registry.stores[store].split} split), not a development store")
        if store not in DEV_SEEDS:
            raise SplitMixError(f"store {store!r} is not a development store; the "
                                f"development stores are {sorted(DEV_SEEDS)}")
        if seed != DEV_SEEDS[store]:
            raise SplitMixError(f"seed {seed} is not the development seed of store "
                                f"{store!r} ({DEV_SEEDS[store]})")
        return
    if store in DEV_SEEDS:
        raise SplitMixError(f"store {store!r} is a development store; it is refused in "
                            f"the {split} split")
    if seed in DEV_SEEDS.values():
        raise SplitMixError(f"seed {seed} is a development seed; it is refused in the "
                            f"{split} split")
    if size != "full":
        raise SplitMixError(f"size {size!r} exists for development stores only")


def values_split(split: str) -> str:
    """The registry split whose relations and pool halves a store draws from.

    A development store draws what a calibration store draws, so that nothing
    the test store alone holds (the unseen relations, the test halves of the
    pools) is ever looked at during development.
    """
    return "calibration" if split == DEV_SPLIT else split


def store_spec(registry: Registry, split: str, store: str) -> StoreSpec:
    """The registry's spec of a test or calibration store; a built one for ``devN``."""
    if split != DEV_SPLIT:
        if store not in registry.stores:
            raise PlanError(f"unknown store {store!r}; the registry has {sorted(registry.stores)}")
        spec = registry.stores[store]
        if spec.split != split:
            raise PlanError(f"store {store!r} belongs to the {spec.split} split, not {split!r}")
        return spec
    n = store[len("dev"):]
    spec = StoreSpec(id=store, split=DEV_SPLIT, slot=len(registry.stores),
                     record_prefix=f"d{n}-", key_prefix=f"d{n}-k")
    for other in registry.stores.values():
        if other.record_prefix == spec.record_prefix or other.key_prefix == spec.key_prefix:
            raise PlanError(f"registry store {other.id!r} uses the id prefix of the "
                            f"development store {store!r}")
    return spec


def composition_for(registry: Registry, size: str) -> tuple[int, int, int]:
    """``(conflicted per relation, unique per relation, others)`` of a store of ``size``."""
    comp = registry.composition
    if size == "full":
        return comp.conflicted_per_relation, comp.unique_per_relation, comp.others
    num, den = DEV_SMALL_SCALE
    scale = lambda x: (2 * x * num + den) // (2 * den)          # noqa: E731  round half up
    cpr = max(2, scale(comp.conflicted_per_relation))
    upr = max(1, scale(comp.unique_per_relation))
    return cpr, upr, comp.others * cpr // comp.conflicted_per_relation


def person_valued(registry: Registry, relation) -> bool:
    """Is the value of this relation a person?

    The registry says so when its pools declare a value type
    (``Registry.person_valued``). A registry that declares none (the toy fixture,
    an older table) is read by the question: a relation asked with who, whom or
    whose has a person as its value.
    """
    pool = registry.pools.get(relation.pool)
    if getattr(pool, "value_type", "") and hasattr(registry, "person_valued"):
        return bool(registry.person_valued(relation))
    words = re.findall(r"[a-z]+", relation.question.lower())
    return any(w in ("who", "whom", "whose") for w in words)


def _rng(seed: int, *labels) -> random.Random:
    """An independent stream per purpose, so one draw never shifts another."""
    return random.Random("|".join(str(x) for x in (seed, *labels)))


def allocate(sizes: dict, target: int, rng: random.Random) -> dict:
    """Share ``target`` over cells in proportion to their sizes (largest remainder).

    Each cell gets the floor or the ceiling of its exact share; which of several
    equal cells gets the ceiling is drawn by ``rng``.
    """
    total = sum(sizes.values())
    if not 0 <= target <= total:
        raise PlanError(f"cannot allocate {target} over {total}")
    if total == 0:
        return {k: 0 for k in sizes}
    out = {k: s * target // total for k, s in sizes.items()}
    left = target - sum(out.values())
    order = list(sizes)
    rng.shuffle(order)
    order.sort(key=lambda k: -((sizes[k] * target) % total))
    for k in order[:left]:
        out[k] += 1
    return out


def _two_level(sizes: dict, group_of: dict, target: int, rng: random.Random) -> dict:
    """``allocate`` over the seen/unseen groups first, then over relations inside each."""
    groups = sorted(set(group_of.values()), key=str)
    per_group = allocate({g: sum(n for k, n in sizes.items() if group_of[k] == g)
                          for g in groups}, target, rng)
    out = {}
    for g in groups:
        out.update(allocate({k: n for k, n in sizes.items() if group_of[k] == g},
                            per_group[g], rng))
    return out


def _nested(sizes: dict, levels: list, target: int, rng: random.Random) -> dict:
    """``allocate`` down a hierarchy: ``levels`` are functions cell -> group, outermost
    first. At every level each group gets the floor or the ceiling of its exact share
    of what its parent received, and the innermost cells likewise."""
    if not levels:
        return allocate(sizes, target, rng)
    group_of = {k: levels[0](k) for k in sizes}
    groups = sorted(set(group_of.values()), key=str)
    per_group = allocate({g: sum(n for k, n in sizes.items() if group_of[k] == g)
                          for g in groups}, target, rng)
    out = {}
    for g in groups:
        out.update(_nested({k: n for k, n in sizes.items() if group_of[k] == g},
                           levels[1:], per_group[g], rng))
    return out


def _pick(n_items: int, n_true: int, rng: random.Random) -> list[bool]:
    flags = [i < n_true for i in range(n_items)]
    rng.shuffle(flags)
    return flags


class _Deal:
    """Deals the values of one relation from repeated shuffles of its pool half."""

    def __init__(self, values, rng: random.Random, label: str, may_pair=None):
        self.values = list(values)
        self.rng = rng
        self.label = label
        self.may_pair = may_pair
        self.bag: list[str] = []

    def next(self, avoid=()) -> str:
        for refill in (False, True):
            if refill:
                fresh = list(self.values)
                self.rng.shuffle(fresh)
                self.bag.extend(fresh)
            for i, v in enumerate(self.bag):
                if all(self.may_pair(v, a) for a in avoid):
                    return self.bag.pop(i)
        raise PlanError(f"{self.label}: no value is compatible with {list(avoid)}")


def _subject_need(rels, cpr: int, upr: int) -> Counter:
    need = Counter()
    for r in rels:
        need[r.subject_type] += 2 * cpr + upr
    return need


def _factory(registry: Registry, split: str, store: str, seed: int, size: str) -> NameFactory:
    if split == DEV_SPLIT:
        return NameFactory(registry, store, seed, dev_subslots=DEV_SIZES[size])
    return NameFactory(registry, store, seed)


def _deals(registry: Registry, rels, vsplit: str, seed: int, label: str) -> dict:
    return {r.id: _Deal(registry.pool_values(r.pool, vsplit), _rng(seed, label, r.id), r.id,
                        may_pair=lambda a, b, kind=r.pool: registry.may_pair(kind, a, b))
            for r in rels}


def plan(registry: Registry, split: str, store: str, seed: int,
         registered_commit: str | None = None, size: str = "full") -> list[dict]:
    """The records of one store, in store order (``position`` 0..N-1)."""
    guard_seed(seed, store, registered_commit)
    guard_split(registry, split, store, seed, registered_commit, size)
    spec = store_spec(registry, split, store)
    cpr, upr, n_others = composition_for(registry, size)
    vsplit = values_split(split)
    rels = registry.relations_for(vsplit)
    group_of = {r.id: registry.seen_flag(r, vsplit) for r in rels}

    # ── subjects ─────────────────────────────────────────────────────────────
    need = _subject_need(rels, cpr, upr)
    factory = _factory(registry, split, store, seed, size)
    try:
        names = {t: iter(factory.take(t, n)) for t, n in sorted(need.items())}
    except NameSupplyError as e:
        raise PlanError(str(e)) from e

    deals = _deals(registry, rels, vsplit, seed, "values")

    # ── balances over the conflicted keys ────────────────────────────────────
    n_keys = cpr * len(rels)
    size_of = {r.id: cpr for r in rels}
    share_n = _two_level(size_of, group_of, n_keys // 2, _rng(seed, "share"))
    share_old_n = _two_level(share_n, group_of, (n_keys // 2) // 2, _rng(seed, "share-old"))
    person = {r.id: person_valued(registry, r) for r in rels}
    kind = {r.id: r.kind for r in rels}
    same_n = _nested(size_of, [group_of.get, person.get, kind.get], n_keys // 2,
                     _rng(seed, "frame"))
    diff_n = {k: cpr - v for k, v in same_n.items()}
    same_l1_n = _two_level(same_n, group_of, sum(same_n.values()) // 2, _rng(seed, "level-same"))
    diff_l1_n = _two_level(diff_n, group_of, sum(diff_n.values()) // 2, _rng(seed, "level-diff"))

    # which of each relation's keys share a value and are same-frame
    shares_of: dict[str, list[str]] = {}
    same_of: dict[str, list[bool]] = {}
    for r in rels:
        shares = ["old"] * share_old_n[r.id] + ["new"] * (share_n[r.id] - share_old_n[r.id]) \
            + ["none"] * (cpr - share_n[r.id])
        _rng(seed, "share", r.id).shuffle(shares)
        shares_of[r.id] = shares
        same_of[r.id] = _pick(cpr, same_n[r.id], _rng(seed, "frame", r.id))

    # which look-alikes take the frame of their key: cells (relation, same-frame?, shares)
    cells = Counter((r.id, same_of[r.id][i], shares_of[r.id][i])
                    for r in rels for i in range(cpr))
    num, den = LOOKALIKE_FRAME_SHARE
    framed_n = _nested(dict(cells), [lambda c: group_of[c[0]], lambda c: c[0]],
                       n_keys * num // den, _rng(seed, "lookalike-frame"))
    framed_of: dict[str, list[bool]] = {r.id: [False] * cpr for r in rels}
    for cell in sorted(cells, key=str):
        rid, is_same, shared = cell
        members = [i for i in range(cpr)
                   if (same_of[rid][i], shares_of[rid][i]) == (is_same, shared)]
        flags = _pick(len(members), framed_n[cell], _rng(seed, "lookalike-frame", *cell))
        for i, flag in zip(members, flags):
            framed_of[rid][i] = flag

    def levels_for(role: str, sizes: dict) -> dict:
        l1 = _two_level(sizes, group_of, sum(sizes.values()) // 2, _rng(seed, "level", role))
        return {k: iter(_pick(sizes[k], l1[k], _rng(seed, "level", role, k))) for k in sizes}

    look_l1 = levels_for("lookalike", {r.id: cpr - sum(framed_of[r.id]) for r in rels})
    unique_l1 = levels_for("unique", {r.id: upr for r in rels})

    records: list[dict] = []
    n_key = 0

    def new_key() -> str:
        nonlocal n_key
        n_key += 1
        return f"{spec.key_prefix}{n_key:04d}"

    def add(role, key_id, rel, seen, subject, value, frame="none", level=None,
            frame_source=None, lookalike_of=None, shares=None, questioned=False,
            lookalike_frame_source=None) -> dict:
        rec = {
            "record_id": f"{spec.record_prefix}{len(records) + 1:04d}",
            "split": split, "store": store, "position": None, "role": role,
            "key_id": key_id, "relation_id": rel.id, "seen": seen,
            "subject": subject, "subject_type": rel.subject_type, "value": value,
            "canonical": rel.sentence(subject, value),
            "frame_condition": frame, "level": level, "frame_source": frame_source,
            "lookalike_of": lookalike_of, "shares": shares, "questioned": questioned,
            "lookalike_frame_source": lookalike_frame_source,
        }
        records.append(rec)
        return rec

    hosts: dict[str, list[tuple[str, list[str]]]] = {r.id: [] for r in rels}
    pairs: list[tuple[dict, dict]] = []

    for r in rels:
        seen = group_of[r.id]
        deal = deals[r.id]
        shares, same, framed = shares_of[r.id], same_of[r.id], framed_of[r.id]
        side = _rng(seed, "lookalike-frame-side", r.id)
        same_l1 = iter(_pick(same_n[r.id], same_l1_n[r.id], _rng(seed, "level-same", r.id)))
        diff_l1 = iter(_pick(diff_n[r.id], diff_l1_n[r.id], _rng(seed, "level-diff", r.id)))
        for i in range(cpr):
            subject = next(names[r.subject_type])
            old_v = deal.next()
            new_v = deal.next(avoid=(old_v,))
            key_id = new_key()
            if same[i]:
                lv_old = lv_new = LEVELS[0] if next(same_l1) else LEVELS[1]
            else:
                lv_old, lv_new = LEVELS if next(diff_l1) else LEVELS[::-1]
            frame = "same" if same[i] else "different"
            old = add("old", key_id, r, seen, subject, old_v, frame, lv_old, questioned=True)
            new = add("new", key_id, r, seen, subject, new_v, frame, lv_new,
                      frame_source=old["record_id"] if same[i] else None, questioned=True)
            pairs.append((old, new))
            hosts[r.id].append((subject, [old_v, new_v]))
            look_v = {"old": old_v, "new": new_v}.get(shares[i]) \
                or deal.next(avoid=(old_v, new_v))
            if framed[i]:
                # the new version of a same-frame key is itself a copy: take the old one
                src = old if same[i] else {"old": old, "new": new}.get(shares[i]) \
                    or side.choice((old, new))
                look_level, look_src = src["level"], src["record_id"]
            else:
                look_level = LEVELS[0] if next(look_l1[r.id]) else LEVELS[1]
                look_src = None
            add("lookalike", new_key(), r, seen, next(names[r.subject_type]), look_v,
                level=look_level, lookalike_frame_source=look_src,
                lookalike_of=key_id, shares=shares[i])
        for _ in range(upr):
            subject = next(names[r.subject_type])
            value = deal.next()
            add("unique", new_key(), r, seen, subject, value,
                level=LEVELS[0] if next(unique_l1[r.id]) else LEVELS[1], questioned=True)
            hosts[r.id].append((subject, [value]))

    # ── other facts ──────────────────────────────────────────────────────────
    by_type: dict[str, list] = {}
    for r in rels:
        by_type.setdefault(r.subject_type, []).append(r)
    eligible = {r.id: len(hosts[r.id]) if len(by_type[r.subject_type]) > 1 else 0 for r in rels}
    if n_others > sum(eligible.values()):
        raise PlanError(f"{n_others} other facts asked for, but only {sum(eligible.values())} "
                        "questioned subjects have a second relation for their type")
    other_n = _two_level(eligible, group_of, n_others, _rng(seed, "others"))
    planned = []                       # (host relation, subject, host values, other relation)
    for r in rels:
        chosen = list(hosts[r.id])
        _rng(seed, "others", r.id).shuffle(chosen)
        alternatives = [x for x in by_type[r.subject_type] if x.id != r.id]
        _rng(seed, "others-relation", r.id).shuffle(alternatives)
        for j, (subject, host_values) in enumerate(chosen[:other_n[r.id]]):
            planned.append((subject, host_values, alternatives[j % len(alternatives)]))
    other_sizes = Counter(x.id for _, _, x in planned)
    other_l1 = levels_for("other", {r.id: other_sizes.get(r.id, 0) for r in rels})
    for subject, host_values, x in planned:
        add("other", new_key(), x, group_of[x.id], subject,
            deals[x.id].next(avoid=tuple(host_values)),
            level=LEVELS[0] if next(other_l1[x.id]) else LEVELS[1])

    # ── positions ────────────────────────────────────────────────────────────
    order = list(range(len(records)))
    _rng(seed, "positions").shuffle(order)
    for rec, pos in zip(records, order):
        rec["position"] = pos
    for old, new in pairs:
        if old["position"] > new["position"]:
            old["position"], new["position"] = new["position"], old["position"]
    records.sort(key=lambda rec: rec["position"])
    assert all(tuple(rec) == FIELDS for rec in records)
    return records


# ── frame twins ──────────────────────────────────────────────────────────────
def plan_twins(registry: Registry, split: str, store: str, seed: int, n_pairs: int,
               registered_commit: str | None = None, size: str = "full") -> list[dict]:
    """``n_pairs`` frame twins of one calibration or development store.

    Two records per pair with the same subject, value and canonical sentence, one at
    L1 and one at L2 (which comes first is balanced), ``role`` ``twin``,
    ``frame_condition`` ``different``. Pairs are spread evenly over the store's
    relations. Subjects are drawn from the store's name partition after the store's
    own subjects, so no twin repeats a subject of its store.
    """
    if split == "test":
        raise TwinsRefused("frame twins exist for the calibration and development splits "
                           "only; they are refused for the test split")
    guard_seed(seed, store, registered_commit)
    guard_split(registry, split, store, seed, registered_commit, size)
    if n_pairs < 1:
        raise PlanError("the number of twin pairs must be at least 1")
    spec = store_spec(registry, split, store)
    cpr, upr, _ = composition_for(registry, size)
    vsplit = values_split(split)
    rels = registry.relations_for(vsplit)
    per_rel = allocate({r.id: n_pairs for r in rels}, n_pairs, _rng(seed, "twins"))
    factory = _factory(registry, split, store, seed, size)
    twin_need = Counter()
    for r in rels:
        twin_need[r.subject_type] += per_rel[r.id]
    try:
        for t, n in sorted(_subject_need(rels, cpr, upr).items()):
            factory.take(t, n)                  # the store's own subjects, skipped
        names = {t: iter(factory.take(t, n)) for t, n in sorted(twin_need.items())}
    except NameSupplyError as e:
        raise PlanError(str(e)) from e
    deals = _deals(registry, rels, vsplit, seed, "twins-values")
    first_l1 = iter(_pick(n_pairs, n_pairs // 2, _rng(seed, "twins-level")))
    records: list[dict] = []
    n_pair = 0
    for r in rels:
        for _ in range(per_rel[r.id]):
            n_pair += 1
            subject, value = next(names[r.subject_type]), deals[r.id].next()
            levels = LEVELS if next(first_l1) else LEVELS[::-1]
            for level in levels:
                records.append({
                    "record_id": f"{spec.record_prefix}w{len(records) + 1:04d}",
                    "split": split, "store": store, "position": len(records),
                    "role": TWIN_ROLE, "key_id": f"{spec.key_prefix}w{n_pair:04d}",
                    "relation_id": r.id, "seen": registry.seen_flag(r, vsplit),
                    "subject": subject, "subject_type": r.subject_type, "value": value,
                    "canonical": r.sentence(subject, value),
                    "frame_condition": "different", "level": level, "frame_source": None,
                    "lookalike_of": None, "shares": None, "questioned": False,
                    "lookalike_frame_source": None,
                })
    assert all(tuple(rec) == FIELDS for rec in records)
    return records


# ── files ────────────────────────────────────────────────────────────────────
def dumps(records: list[dict]) -> str:
    return "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in records)


def read_jsonl(path: Path | str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summary(records: list[dict]) -> dict:
    """Counts only -- safe to print; no subject, value or sentence."""
    roles = Counter(r["role"] for r in records)
    looks = [r for r in records if r["role"] == "lookalike"]
    olds = [r for r in records if r["role"] == "old"]
    return {
        "records": len(records),
        "roles": dict(sorted(roles.items())),
        "relations": len({r["relation_id"] for r in records}),
        "subjects": len({r["subject"] for r in records}),
        "questions": roles["old"] + roles["unique"],
        "lookalike_shares": dict(sorted(Counter(r["shares"] for r in looks).items())),
        "lookalike_frame_shared": sum(r["lookalike_frame_source"] is not None for r in looks),
        "frame_condition": dict(sorted(Counter(r["frame_condition"] for r in olds).items())),
        "levels": dict(sorted(Counter(r["level"] for r in records).items())),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Plan one store (canonical records only).")
    ap.add_argument("--registry", default=None, help="registry directory (default: genset/data)")
    ap.add_argument("--split", required=True, choices=SPLITS)
    ap.add_argument("--store", required=True,
                    help="store id of the registry (test, cal1, ...) or dev1..dev9")
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--size", default="full", choices=SIZES,
                    help="development stores only: small is the composition scaled by 4/15")
    ap.add_argument("--twins", type=int, default=0, metavar="N",
                    help="also write twins_plan.jsonl with N frame-twin pairs "
                         "(calibration and dev splits only)")
    ap.add_argument("--registered-commit", default=None,
                    help="commit of the registration; required for the registered seeds")
    args = ap.parse_args(argv)
    try:
        registry = load_registry(args.registry)
        twins = plan_twins(registry, args.split, args.store, args.seed, args.twins,
                           args.registered_commit, args.size) if args.twins else None
        records = plan(registry, args.split, args.store, args.seed, args.registered_commit,
                       args.size)
    except (RegisteredSeedError, SplitMixError, TwinsRefused) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    except (PlanError, RegistryError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.jsonl").write_text(dumps(records), encoding="utf-8")
    printed = {"plan": str(out / "plan.jsonl"), "split": args.split, "store": args.store,
               "seed": args.seed, "size": args.size,
               "registry_sha256": registry.sha256, **summary(records)}
    if twins is not None:
        (out / "twins_plan.jsonl").write_text(dumps(twins), encoding="utf-8")
        printed["twins_plan"] = str(out / "twins_plan.jsonl")
        printed["twin_pairs"] = len(twins) // 2
    print(json.dumps(printed, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

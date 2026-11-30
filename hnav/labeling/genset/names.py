"""Fictitious subject names, composed by seeded code.  [offline]

Design: ``paper/PROTOCOL_TESTSET_DESIGN.md`` §2. No language model writes a name.
Each subject type has one scheme in the registry's ``name_parts.json``: a pattern
such as ``"{first} {stem}{end}"`` and a list of parts per slot (a list, or
``"@name"`` for one of the shared lists).

Disjointness across stores is by construction, not by bookkeeping: every name the
schemes can produce is assigned to exactly one partition by a salted SHA-256 of
its case-folded text (``slot_of``), and a store only ever draws from its own
partition. Two stores can therefore never share a subject, whatever their seeds,
and no store has to read another store's plan.

The partitions are the store slots of the registry (0 .. S-1, one per test or
calibration store) and one more, the **development share** (``dev_slot`` = S). No
store of the registry ever draws a name of the development share, and a
development store draws nothing else, so building development stores, however
many and with whatever seed, cannot use up or collide with a name a registered
store will draw. The development share is cut once more by a second salted hash
into ``DEV_SUBSLOTS`` equal sub-slots (``dev_subslot``); a development store
draws from the sub-slots of its size (see ``plan.DEV_SIZES``), so a small and a
full-size development store are disjoint from each other as well. Two
development stores of the same size draw from the same sub-slots and may share
subjects.

Inside a store the candidates of its slot are shuffled by the store seed and
taken in order. A candidate is rejected when, ignoring case,

* it equals, contains or lies inside a value of any pool (the design asks for
  "equals"; containment is refused as well because the scorer is substring
  match and an answer that merely repeats the subject must not score), or
* it equals, contains or lies inside a name already taken in this store.

When the registry sets ``"substring_rule": "scorer"`` both comparisons are made a
second time on the strings as the substring scorer sees them (lower case,
punctuation and the articles a/an/the removed).
"""
from __future__ import annotations

import hashlib
import itertools
import random
import string

from .registry import Registry, RegistryError


class NameSupplyError(RuntimeError):
    """The schemes cannot supply the names asked for."""


def _slot_lists(registry: Registry, subject_type: str) -> tuple[str, list[list[str]], list[str]]:
    scheme = registry.name_parts["schemes"].get(subject_type)
    if scheme is None:
        raise RegistryError(f"no naming scheme for subject type {subject_type!r}")
    pattern = scheme["pattern"]
    slots = [n for _, n, _, _ in string.Formatter().parse(pattern) if n is not None]
    lists = []
    for slot in slots:
        src = scheme["parts"][slot]
        lists.append(list(registry.name_parts["shared"][src[1:]]) if isinstance(src, str)
                     else list(src))
    return pattern, lists, slots


def candidates(registry: Registry, subject_type: str):
    """Every name the scheme of ``subject_type`` can produce, in list order."""
    pattern, lists, slots = _slot_lists(registry, subject_type)
    for combo in itertools.product(*lists):
        yield pattern.format(**dict(zip(slots, combo)))


def capacity(registry: Registry, subject_type: str) -> int:
    _, lists, _ = _slot_lists(registry, subject_type)
    n = 1
    for parts in lists:
        n *= len(parts)
    return n


DEV_SUBSLOTS = 4


def dev_slot(registry: Registry) -> int:
    """The partition reserved for development stores: one past the registry's slots."""
    return len(registry.stores)


def slot_of(registry: Registry, name: str) -> int:
    """The one partition a name belongs to; depends on the name's text only.

    0 .. S-1 are the store slots of the registry, S is the development share.
    """
    digest = hashlib.sha256(f"{registry.name_seed}|{name.casefold()}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (len(registry.stores) + 1)


def dev_subslot(registry: Registry, name: str) -> int:
    """The sub-slot of a name inside the development share (an independent hash)."""
    digest = hashlib.sha256(
        f"{registry.name_seed}|dev|{name.casefold()}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % DEV_SUBSLOTS


class NameFactory:
    """Draws the subject names of one store."""

    def __init__(self, registry: Registry, store: str, seed: int,
                 dev_subslots=None):
        """A store of the registry draws from its slot. A development store is not in
        the registry: it passes ``dev_subslots`` (a set of sub-slot numbers) and draws
        from those sub-slots of the development share only."""
        if dev_subslots is None:
            if store not in registry.stores:
                raise RegistryError(f"unknown store {store!r}")
            self.slot = registry.stores[store].slot
            self.dev_subslots = None
        else:
            if store in registry.stores:
                raise RegistryError(f"store {store!r} is a store of the registry; it cannot "
                                    "draw from the development share")
            self.dev_subslots = frozenset(dev_subslots)
            if not self.dev_subslots or not self.dev_subslots <= set(range(DEV_SUBSLOTS)):
                raise RegistryError(f"development sub-slots {sorted(self.dev_subslots)} are "
                                    f"not a non-empty subset of 0..{DEV_SUBSLOTS - 1}")
            self.slot = dev_slot(registry)
        self.registry = registry
        self.store = store
        self.seed = seed
        self._values = sorted({v.casefold() for v in registry.all_values()})
        self._taken: list[str] = []          # case-folded, in order of drawing
        # Under the registry's "scorer" substring rule names are also compared with
        # values and with each other after the scorer's normalisation.
        self._normalize = None
        if getattr(registry, "substring_rule", "casefold") == "scorer":
            from .registry import normalize_answer
            self._normalize = normalize_answer
        self._scorer_values = sorted({self._normalize(v) for v in registry.all_values()}
                                     - {""}) if self._normalize else []
        self._taken_scorer: list[str] = []
        self._queues: dict[str, list[str]] = {}

    def _queue(self, subject_type: str) -> list[str]:
        if subject_type not in self._queues:
            seen, mine = set(), []
            for name in candidates(self.registry, subject_type):
                cf = name.casefold()
                if cf in seen:
                    continue
                seen.add(cf)
                if slot_of(self.registry, name) == self.slot and (
                        self.dev_subslots is None
                        or dev_subslot(self.registry, name) in self.dev_subslots):
                    mine.append(name)
            random.Random(f"{self.seed}|names|{subject_type}").shuffle(mine)
            mine.reverse()                   # pop() from the end, in shuffled order
            self._queues[subject_type] = mine
        return self._queues[subject_type]

    def acceptable(self, name: str) -> bool:
        cf = name.casefold()
        if any(v in cf or cf in v for v in self._values):
            return False
        if self._normalize is not None:
            # the registry's scorer rule: compare as the substring scorer sees them
            n = self._normalize(name)
            if not n or any(v in n or n in v for v in self._scorer_values):
                return False
            if any(t in n or n in t for t in self._taken_scorer):
                return False
        return not any(t in cf or cf in t for t in self._taken)

    def take(self, subject_type: str, n: int) -> list[str]:
        """``n`` fresh names of one type; raises when the scheme runs dry."""
        queue = self._queue(subject_type)
        out = []
        while len(out) < n:
            if not queue:
                raise NameSupplyError(
                    f"store {self.store}: scheme {subject_type!r} ran out of names "
                    f"({len(out)} of {n} drawn); add parts to name_parts.json")
            name = queue.pop()
            if self.acceptable(name):
                self._taken.append(name.casefold())
                if self._normalize is not None:
                    self._taken_scorer.append(self._normalize(name))
                out.append(name)
        return out

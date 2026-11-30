"""Deletion rules over a graph of verified pairs.  [v2 candidate, 2026-11-25]

The read gate verifies PAIRS of records; what is deleted from the page is then
decided from the graph those pairs form. Today's rule (``component``) takes
connected components and keeps only the latest record of each. Its failure is
structural: one verified edge between records of two different subjects joins
two keys into one component, and every record of one key is deleted ("key
erasure"; all 8 harmful deletions of the sh_64k run were of this kind,
``stage0_results/geometry_filter/E2E3_REPORT.md``).

This module holds the alternatives, as pure functions of

    serials   one recency key per record (``None`` = unknown), any mutually
              comparable values;
    edges     ``(i, j, score)``: a verified pair of record indices and a
              similarity, higher = closer.

Nothing here knows what a record is: no text, no vector, no benchmark. numpy is
not needed.

Vocabulary used below. A *partner* of ``i`` is any record sharing an edge with
``i``. ``j`` is *later* than ``i`` when both serials are known and
``serials[j] > serials[i]``; an unknown or equal serial is never later and never
earlier. ``best(i)`` is the set of partners of ``i`` at ``i``'s maximum score
(a set, because scores can tie).

Rules
-----
``component``
    All but the latest of each connected component. A component whose latest is
    unknown (any ``None`` serial) or tied at the maximum deletes nothing. This
    is exactly what ``ReadGate._finalize`` + ``read_policy.suppress_ids`` do.
``direct_edge``
    ``i`` is deleted only if it has a later partner. Removes transitive
    deletions (``a - b - X`` no longer lets ``X`` delete ``a``), nothing else.
``nearest_partner``
    ``i`` is deleted only if its best-scoring partner is later. TIE RULE: when
    several partners share the best score, EVERY one of them must be later; a
    tie that includes an earlier or unknown-serial partner deletes nothing.
    Idea: the newest version's closest partner is its own older version, not a
    record about another subject, so a cross-key edge cannot delete it.
``nearest_margin``
    ``nearest_partner`` with a margin: every partner whose score is within
    ``margin`` of the best must be later. ``margin=0`` is ``nearest_partner``.
    The default 0.02 is one step of the replay grid, not a fitted value.
``mutual_nearest``
    ``i`` is deleted only if ``nearest_partner`` would delete it AND some
    ``j`` in ``best(i)`` has ``i`` in ``best(j)``.
``best_earlier``
    A record supersedes at most one record: ``i`` is deleted only if some later
    partner ``j`` has ``i`` as its best-scoring EARLIER partner (ties: all tied
    earlier partners of ``j`` count). A newer record of another subject that
    has an older version of its own spends its one deletion on that version.
``one_to_one``
    A record supersedes at most one record and is superseded by at most one:
    greedy maximum matching of (earlier, later) pairs in descending score.
    Order of consideration is ``(-score, earlier index, later index)``, so the
    result does not depend on the order of ``edges``.
``nearest_component``
    Keep only the edges that are the best edge of at least one endpoint
    (``j in best(i)`` or ``i in best(j)``), then apply ``component`` to what
    is left. Keeps the full recall of ``component`` on a key with many
    versions; cuts a cross-key edge whenever both of its endpoints have a
    closer partner.

Guarantee. Every rule other than ``component`` is intersected with
``component``'s plan, so for ANY input

    plan_deletions(s, e, rule)  is a subset of  plan_deletions(s, e, "component").

In particular the unique latest record of a component is never deleted by any
rule, and where ``component`` refuses to act (latest unknown or tied) every
rule refuses. With all serials known and distinct the intersection changes
nothing for the per-record rules; it only matters for missing and tied serials.

What no rule here can do: when the ONLY verified edge of a record is to a later
record of another subject, and that later record has no closer partner of its
own, the graph is indistinguishable from a true two-version key. That deletion
is a verification error and has to be stopped at verification.
"""
from __future__ import annotations

from typing import Any, Iterable, Sequence

__all__ = ["RULES", "DEFAULT_MARGIN", "plan_deletions", "components"]

RULES = ("component", "direct_edge", "nearest_partner", "nearest_margin",
         "mutual_nearest", "best_earlier", "one_to_one", "nearest_component")

DEFAULT_MARGIN = 0.02


def components(n: int, pairs: Iterable[tuple[int, int]]) -> list[list[int]]:
    """Connected components of size >= 2, members ascending, ordered by their
    smallest member. Same contract as ``read_gate._components``."""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    by_root: dict[int, list[int]] = {}
    for i in range(n):
        by_root.setdefault(find(i), []).append(i)
    return [sorted(m) for _, m in sorted(by_root.items()) if len(m) >= 2]


def _clean(n: int, edges) -> dict[tuple[int, int], float]:
    """Unordered pair -> score. A repeated pair keeps its highest score."""
    out: dict[tuple[int, int], float] = {}
    for e in edges:
        i, j, score = int(e[0]), int(e[1]), float(e[2])
        if not (0 <= i < n and 0 <= j < n):
            raise ValueError(f"edge ({i}, {j}) outside 0..{n - 1}")
        if i == j:
            raise ValueError(f"self-edge on record {i}")
        if score != score:
            raise ValueError(f"edge ({i}, {j}) has a NaN score")
        key = (i, j) if i < j else (j, i)
        if key not in out or score > out[key]:
            out[key] = score
    return out


def _component_plan(serials: Sequence[Any], pairs) -> set[int]:
    drop: set[int] = set()
    for members in components(len(serials), pairs):
        vals = [serials[i] for i in members]
        if any(v is None for v in vals):
            continue
        mx = max(vals)
        if vals.count(mx) > 1:
            continue
        drop.update(m for m, v in zip(members, vals) if v != mx)
    return drop


def plan_deletions(serials: Sequence[Any], edges: Iterable[tuple[int, int, float]],
                   rule: str = "component", *,
                   margin: float = DEFAULT_MARGIN) -> set[int]:
    """Indices of the records to delete under ``rule`` (see module docstring).

    ``margin`` is read by ``nearest_margin`` only and must be >= 0.
    """
    if rule not in RULES:
        raise ValueError(f"rule={rule!r} not in {RULES}")
    if margin < 0:
        raise ValueError("margin must be >= 0")
    serials = list(serials)
    n = len(serials)
    score = _clean(n, edges)
    base = _component_plan(serials, score)
    if rule == "component":
        return base

    nbrs: dict[int, dict[int, float]] = {}
    for (i, j), s in score.items():
        nbrs.setdefault(i, {})[j] = s
        nbrs.setdefault(j, {})[i] = s

    def later(j: int, i: int) -> bool:
        return (serials[i] is not None and serials[j] is not None
                and serials[j] > serials[i])

    def within(i: int, slack: float) -> list[int]:
        top = max(nbrs[i].values())
        return [j for j, s in nbrs[i].items() if s >= top - slack]

    best = {i: within(i, 0.0) for i in nbrs}

    def nearest(i: int, slack: float = 0.0) -> bool:
        return all(later(j, i) for j in within(i, slack))

    if rule == "direct_edge":
        drop = {i for i in nbrs if any(later(j, i) for j in nbrs[i])}
    elif rule == "nearest_partner":
        drop = {i for i in nbrs if nearest(i)}
    elif rule == "nearest_margin":
        drop = {i for i in nbrs if nearest(i, margin)}
    elif rule == "mutual_nearest":
        drop = {i for i in nbrs
                if nearest(i) and any(i in best[j] for j in best[i])}
    elif rule == "best_earlier":
        drop = set()
        for j in nbrs:
            earlier = {i: s for i, s in nbrs[j].items() if later(j, i)}
            if earlier:
                top = max(earlier.values())
                drop.update(i for i, s in earlier.items() if s == top)
    elif rule == "one_to_one":
        cand = []
        for (i, j), s in score.items():
            if later(j, i):
                cand.append((-s, i, j))
            elif later(i, j):
                cand.append((-s, j, i))
        drop, used = set(), set()
        for _, old, new in sorted(cand):
            if old not in drop and new not in used:
                drop.add(old)
                used.add(new)
    else:  # nearest_component
        kept = [(i, j) for (i, j) in score if j in best[i] or i in best[j]]
        drop = _component_plan(serials, kept)
    return drop & base

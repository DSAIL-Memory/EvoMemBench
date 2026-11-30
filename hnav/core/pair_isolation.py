"""Is a record's partner its own newer version, or somebody else's record?
[v2 candidate, 2026-11-25]

The per-record deletion rules of ``supersession.py`` leave one failure: a
record that is the ONLY record of its key is deleted because a later record
about another subject resembles it and passes verification. On the edges of
that one record the case looks like a true two-version key. The functions here
look one step further out: at the OTHER neighbours of the two records.

Everything is a pure function of a neighbour table

    nbrs[i] = {j: score}       symmetric, higher = closer, no self entry

built by :func:`neighbour_table` from ``(i, j, score)`` triples, plus (for two
functions) one recency key per record. No text, no vector, no label, no
benchmark; numpy is not needed. The table may hold every similarity the store
knows (the "context" graph) or only the verified pairs; the caller chooses and
says which.

Notation. For a pair (i, j): ``s = nbrs[i][j]``; ``others(x)`` are the scores
of x's neighbours other than the partner, in descending order.

The ``floor`` option. ``floor=f`` declares that every similarity missing from
the table is at most f and is counted AS f (the convention of
``local_scaling.py``): a record with fewer than k other neighbours has the
missing ones filled with f. With ``floor=None`` only the listed neighbours are
used, and a record with no other neighbour at all gives ``+inf`` (nothing is
known to compete with the partner).

Pair measures (all symmetric in i and j unless stated)
------------------------------------------------------
``runner_up_gap``       min over x in (i, j) of  s - mean(top-k of others(x)).
                        k = 1 is the gap to the best third record.
``runner_up_ratio``     min over x of  (s - base) / (mean(top-k others(x)) - base),
                        ``base`` a declared zero point of the scale (the floor
                        of the table); > 1 means the partner stands above the
                        runners-up.
``crowd_count``         max over x of  #{c in others(x) : score(x, c) >= s - band}:
                        how many third records are about as near as the
                        partner. 0 = the pair is isolated.
``shared_neighbours``   (common, only_i, only_j): sizes of N(i) & N(j),
                        N(i) - N(j), N(j) - N(i), partner excluded; optional
                        ``k`` restricts each N to the k nearest (ties at the
                        k-th score included), optional ``min_score`` to the
                        neighbours at or above a score.
``neighbour_jaccard``   common / (common + only_i + only_j); 0.0 when neither
                        record has another neighbour.
``profile_gap``         mean over the common neighbours c of
                        |score(i, c) - score(j, c)|; ``None`` without a common
                        neighbour.
``closer_earlier_partner``  (directed, needs serials) True when the later
                        record j has an EARLIER partner other than i that
                        scores strictly above s: j already has a better
                        candidate for "my older version" than i.

Guard
-----
:func:`guard_deletions` takes a deletion plan and keeps a deletion only when
the record's *deleting partner* satisfies a predicate. The deleting partner
of i is its best-scoring later partner in the verified table (TIE RULE: when
several later partners share that score, every one of them must satisfy the
predicate). The result is always a subset of the plan it was given.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Mapping, Sequence

__all__ = [
    "neighbour_table", "runner_up_gap", "runner_up_ratio", "crowd_count",
    "shared_neighbours", "neighbour_jaccard", "profile_gap",
    "closer_earlier_partner", "deleting_partners", "guard_deletions",
]

Table = Mapping[int, Mapping[int, float]]


def neighbour_table(n: int, edges: Iterable[tuple[int, int, float]]
                    ) -> dict[int, dict[int, float]]:
    """``{i: {j: score}}`` for every record with at least one edge. A repeated
    pair keeps its highest score (as ``supersession._clean``)."""
    out: dict[int, dict[int, float]] = {}
    for e in edges:
        i, j, s = int(e[0]), int(e[1]), float(e[2])
        if not (0 <= i < n and 0 <= j < n):
            raise ValueError(f"edge ({i}, {j}) outside 0..{n - 1}")
        if i == j:
            raise ValueError(f"self-edge on record {i}")
        if s != s:
            raise ValueError(f"edge ({i}, {j}) has a NaN score")
        if j not in out.get(i, {}) or s > out[i][j]:
            out.setdefault(i, {})[j] = s
            out.setdefault(j, {})[i] = s
    return out


def _pair_score(nbrs: Table, i: int, j: int) -> float:
    try:
        return nbrs[i][j]
    except KeyError:
        raise KeyError(f"({i}, {j}) is not a pair of the table") from None


def _others(nbrs: Table, x: int, partner: int) -> list[float]:
    return sorted((s for c, s in nbrs.get(x, {}).items() if c != partner),
                  reverse=True)


def _check_k(k: int) -> int:
    if int(k) != k or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    return int(k)


def _runner_up_mean(nbrs: Table, x: int, partner: int, k: int,
                    floor: float | None) -> float | None:
    """Mean of the k best other neighbours of x; missing ones are the floor.
    ``None`` when nothing is known (no other neighbour and no floor)."""
    top = _others(nbrs, x, partner)[:k]
    if floor is None:
        return sum(top) / len(top) if top else None
    if top and top[-1] < floor:
        raise ValueError("a listed similarity lies below the floor")
    return (sum(top) + (k - len(top)) * float(floor)) / k


def runner_up_gap(nbrs: Table, i: int, j: int, k: int = 1,
                  floor: float | None = None, s: float | None = None) -> float:
    """min over x in (i, j) of  s - mean(top-k of others(x)).

    ``s`` defaults to the table's score of the pair; pass it when the pair is
    scored elsewhere and the table is only the context. ``+inf`` when neither
    record has another neighbour and no floor is declared."""
    k = _check_k(k)
    s = _pair_score(nbrs, i, j) if s is None else float(s)
    gaps = []
    for x, p in ((i, j), (j, i)):
        m = _runner_up_mean(nbrs, x, p, k, floor)
        gaps.append(math.inf if m is None else s - m)
    return min(gaps)


def runner_up_ratio(nbrs: Table, i: int, j: int, k: int = 1, *, base: float,
                    s: float | None = None) -> float:
    """min over x of  (s - base) / (mean(top-k others(x)) - base).

    ``base`` is the zero point of the scale and is also the value of a missing
    neighbour (so it plays the role of ``floor``). ``+inf`` when the runners-up
    of both records sit at the base."""
    k = _check_k(k)
    s = _pair_score(nbrs, i, j) if s is None else float(s)
    ratios = []
    for x, p in ((i, j), (j, i)):
        m = _runner_up_mean(nbrs, x, p, k, base)
        ratios.append(math.inf if m <= base else (s - base) / (m - base))
    return min(ratios)


def crowd_count(nbrs: Table, i: int, j: int, band: float,
                s: float | None = None) -> int:
    """max over x in (i, j) of the number of x's other neighbours whose score
    is at least ``s - band``. ``band`` >= 0; 0 counts only third records that
    tie or beat the partner."""
    if band < 0:
        raise ValueError("band must be >= 0")
    s = _pair_score(nbrs, i, j) if s is None else float(s)
    return max(sum(1 for v in _others(nbrs, x, p) if v >= s - band)
               for x, p in ((i, j), (j, i)))


def _neighbour_set(nbrs: Table, x: int, partner: int, k: int | None,
                   min_score: float | None) -> set[int]:
    items = [(c, s) for c, s in nbrs.get(x, {}).items() if c != partner
             and (min_score is None or s >= min_score)]
    if k is not None and len(items) > _check_k(k):
        kth = sorted((s for _, s in items), reverse=True)[k - 1]
        items = [(c, s) for c, s in items if s >= kth]
    return {c for c, _ in items}


def shared_neighbours(nbrs: Table, i: int, j: int, k: int | None = None,
                      min_score: float | None = None) -> tuple[int, int, int]:
    """``(common, only_i, only_j)``, the partner excluded from both sets."""
    a = _neighbour_set(nbrs, i, j, k, min_score)
    b = _neighbour_set(nbrs, j, i, k, min_score)
    return len(a & b), len(a - b), len(b - a)


def neighbour_jaccard(nbrs: Table, i: int, j: int, k: int | None = None,
                      min_score: float | None = None) -> float:
    """common / union of the two neighbour sets; 0.0 when the union is empty."""
    c, a, b = shared_neighbours(nbrs, i, j, k, min_score)
    return c / (c + a + b) if (c + a + b) else 0.0


def profile_gap(nbrs: Table, i: int, j: int) -> float | None:
    """Mean of |score(i, c) - score(j, c)| over the common neighbours c."""
    common = (set(nbrs.get(i, {})) & set(nbrs.get(j, {}))) - {i, j}
    if not common:
        return None
    return sum(abs(nbrs[i][c] - nbrs[j][c]) for c in common) / len(common)


def _later(serials: Sequence[Any], j: int, i: int) -> bool:
    return (serials[i] is not None and serials[j] is not None
            and serials[j] > serials[i])


def closer_earlier_partner(nbrs: Table, serials: Sequence[Any], i: int, j: int,
                           slack: float = 0.0) -> bool:
    """True when j has an earlier partner c != i with
    ``score(j, c) > score(i, j) + slack``. Directed: j is the later record of
    the pair, the one that would delete i. ``slack`` >= 0."""
    if slack < 0:
        raise ValueError("slack must be >= 0")
    s = _pair_score(nbrs, i, j)
    return any(c != i and _later(serials, j, c) and v > s + slack
               for c, v in nbrs[j].items())


def deleting_partners(nbrs: Table, serials: Sequence[Any], i: int) -> list[int]:
    """The later partners of i at i's best later score, ascending; empty when
    i has no later partner."""
    later = {j: s for j, s in nbrs.get(i, {}).items() if _later(serials, j, i)}
    if not later:
        return []
    top = max(later.values())
    return sorted(j for j, s in later.items() if s == top)


def guard_deletions(serials: Sequence[Any], verified: Table, drop: Iterable[int],
                    keep_if: Callable[[int, int], bool]) -> set[int]:
    """The members i of ``drop`` for which ``keep_if(i, j)`` holds for EVERY
    deleting partner j of i in the ``verified`` table. A record of ``drop``
    without a later partner there (it was deleted transitively) is spared.
    Always a subset of ``drop``."""
    out = set()
    for i in drop:
        partners = deleting_partners(verified, serials, i)
        if partners and all(keep_if(i, j) for j in partners):
            out.add(i)
    return out

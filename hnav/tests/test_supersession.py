"""Deletion rules over verified-pair graphs, against hand-built answers.

Three kinds of check, in the repo's standard:

* hand-built graphs whose correct plan is written out by hand, including the
  two shapes of key erasure and the shape NO rule can repair;
* an independent dense-matrix reimplementation of the per-record rules, compared
  with the module on random graphs (with ties and unknown serials);
* ``component`` compared with what the read gate does today
  (``_components`` + ``ReadGate._finalize`` + ``read_policy.suppress_ids``).
"""
from __future__ import annotations

import random

import pytest

from hnav.core import read_gate as rg
from hnav.core.read_policy import suppress_ids
from hnav.core.supersession import (DEFAULT_MARGIN, RULES, components,
                                    plan_deletions)
from hnav.core.types import MemoryRecord

PER_RECORD = tuple(r for r in RULES if r != "component")


def plans(serials, edges, **kw):
    return {r: plan_deletions(serials, edges, r, **kw) for r in RULES}


# ── the key-erasure shapes ───────────────────────────────────────────────────
# Key A: a1 (serial 1), a2 (serial 5, A's current value).
# Key B: b1 (serial 2), X  (serial 9, B's current value).
A1, A2, B1, X = 0, 1, 2, 3
SER = [1, 5, 2, 9]


def test_cross_edge_at_the_newest_record_erases_the_key_under_component():
    """The look-alike X is verified against A's CURRENT record a2."""
    edges = [(A1, A2, 0.97), (B1, X, 0.96), (A2, X, 0.90)]
    p = plans(SER, edges)
    assert p["component"] == {A1, A2, B1}            # key A has no record left
    # direct_edge does NOT repair this shape: a2 has a later partner (X).
    assert p["direct_edge"] == {A1, A2, B1}
    for rule in ("nearest_partner", "nearest_margin", "mutual_nearest",
                 "best_earlier", "one_to_one", "nearest_component"):
        assert p[rule] == {A1, B1}, rule             # a2 survives, recall intact


def test_cross_edge_at_the_older_record_is_repaired_by_every_per_record_rule():
    """X is verified against a1 only: component reaches a2 transitively."""
    edges = [(A1, A2, 0.97), (B1, X, 0.96), (A1, X, 0.90)]
    p = plans(SER, edges)
    assert p["component"] == {A1, A2, B1}
    for rule in PER_RECORD:
        assert p[rule] == {A1, B1}, rule


def test_single_record_key_joined_to_a_later_lookalike():
    """A has ONE record a (serial 3); its only verified partner is X of key B.
    Rules that look only from a's side still delete it; rules in which X may
    supersede only its own closest earlier record do not."""
    a, b1, x = 0, 1, 2
    ser = [3, 1, 9]
    edges = [(a, x, 0.91), (b1, x, 0.96)]
    p = plans(ser, edges)
    for rule in ("component", "direct_edge", "nearest_partner",
                 "nearest_margin", "nearest_component"):
        assert p[rule] == {a, b1}, rule              # key A erased
    for rule in ("mutual_nearest", "best_earlier", "one_to_one"):
        assert p[rule] == {b1}, rule


def test_a_lone_cross_key_edge_is_beyond_every_rule():
    """Two records, one edge, the later one about another subject. The graph is
    identical to a true two-version key, so every rule deletes the earlier
    record. This is a verification error; the test pins the limit down."""
    for rule in RULES:
        assert plan_deletions([3, 9], [(0, 1, 0.91)], rule) == {0}, rule


# ── keys with three versions: where per-record rules lose recall ─────────────
def test_three_versions_farthest_pair_closest():
    ser = [1, 2, 3]
    edges = [(0, 1, 0.95), (1, 2, 0.96), (0, 2, 0.97)]
    p = plans(ser, edges)
    assert p["component"] == p["direct_edge"] == {0, 1}
    assert p["nearest_partner"] == {0, 1}     # both have best partner 2
    assert p["nearest_component"] == {0, 1}
    assert p["mutual_nearest"] == {0}         # best(2) is 0, not 1
    assert p["best_earlier"] == {0}           # 2 spends its deletion on 0
    assert p["one_to_one"] == {0}


def test_three_versions_adjacent_pairs_closest():
    ser = [1, 2, 3]
    edges = [(0, 1, 0.97), (1, 2, 0.96), (0, 2, 0.90)]
    p = plans(ser, edges)
    assert p["component"] == p["direct_edge"] == {0, 1}
    assert p["nearest_partner"] == {0}        # 1's best partner is the EARLIER 0
    assert p["nearest_margin"] == {0}
    assert p["mutual_nearest"] == {0}
    assert p["best_earlier"] == {0, 1}        # 2 -> 1, 1 -> 0
    assert p["one_to_one"] == {0, 1}
    assert p["nearest_component"] == {0, 1}


# ── tie rules, margin, unknown serials ───────────────────────────────────────
def test_nearest_partner_tie_needs_every_tied_partner_to_be_later():
    # record 1 (serial 5) has two partners at the same score: 0 earlier, 2 later
    ser = [1, 5, 9]
    edges = [(0, 1, 0.9), (1, 2, 0.9)]
    assert plan_deletions(ser, edges, "direct_edge") == {0, 1}
    assert plan_deletions(ser, edges, "nearest_partner") == {0}
    # both tied partners later -> deleted
    assert plan_deletions([1, 5, 9], [(0, 1, 0.9), (0, 2, 0.9)],
                          "nearest_partner") == {0}
    # a tied partner of unknown serial: the whole component refuses
    assert plan_deletions([1, None, 9], [(0, 1, 0.9), (0, 2, 0.9)],
                          "nearest_partner") == set()


def test_margin_is_inclusive_and_zero_margin_is_nearest_partner():
    # record 1: later partner 2 at 0.95, earlier partner 0 at 0.93
    ser = [1, 5, 9]
    edges = [(0, 1, 0.93), (1, 2, 0.95)]
    assert plan_deletions(ser, edges, "nearest_partner") == {0, 1}
    assert plan_deletions(ser, edges, "nearest_margin", margin=0.0) == {0, 1}
    assert plan_deletions(ser, edges, "nearest_margin", margin=0.01) == {0, 1}
    assert plan_deletions(ser, edges, "nearest_margin", margin=0.25) == {0}
    # 0.5 and 0.25 are exact in binary: the boundary itself is inside the margin
    edges = [(0, 1, 0.5), (1, 2, 0.75)]
    assert plan_deletions(ser, edges, "nearest_margin", margin=0.25) == {0}
    assert plan_deletions(ser, edges, "nearest_margin", margin=0.125) == {0, 1}
    assert DEFAULT_MARGIN == 0.02
    with pytest.raises(ValueError):
        plan_deletions(ser, edges, "nearest_margin", margin=-0.1)


def test_unknown_or_tied_latest_deletes_nothing_under_any_rule():
    edges = [(0, 1, 0.9), (1, 2, 0.8)]
    for rule in RULES:
        assert plan_deletions([1, None, 3], edges, rule) == set(), rule
        assert plan_deletions([1, 3, 3], edges, rule) == set(), rule
    # the unknown serial only blocks its own component
    edges2 = edges + [(3, 4, 0.9)]
    for rule in RULES:
        assert plan_deletions([1, None, 3, 7, 8], edges2, rule) == {3}, rule


def test_one_to_one_on_a_star_deletes_exactly_the_closest_earlier_record():
    # centre 0 is the latest; k earlier records at distinct scores
    ser = [100, 1, 2, 3, 4]
    edges = [(0, 1, 0.81), (0, 2, 0.84), (0, 3, 0.83), (0, 4, 0.82)]
    assert plan_deletions(ser, edges, "one_to_one") == {2}
    assert plan_deletions(ser, edges, "best_earlier") == {2}
    assert plan_deletions(ser, edges, "component") == {1, 2, 3, 4}
    # reversed star: centre is the EARLIEST; it is superseded once, deleted once
    ser = [0, 1, 2, 3, 4]
    assert plan_deletions(ser, edges, "one_to_one") == {0}
    assert plan_deletions(ser, edges, "component") == {0, 1, 2, 3}


def test_input_hygiene():
    ser = [1, 2, 3]
    edges = [(0, 1, 0.9), (1, 2, 0.8)]
    for rule in RULES:
        base = plan_deletions(ser, edges, rule)
        assert plan_deletions(ser, list(reversed(edges)), rule) == base
        assert plan_deletions(ser, [(j, i, s) for i, j, s in edges], rule) == base
        # a repeated pair keeps its highest score
        assert plan_deletions(ser, edges + [(0, 1, 0.1)], rule) == base
        assert plan_deletions(ser, [], rule) == set()
        assert plan_deletions([], [], rule) == set()
    with pytest.raises(ValueError):
        plan_deletions(ser, edges, "no_such_rule")
    with pytest.raises(ValueError):
        plan_deletions(ser, [(0, 3, 0.9)])
    with pytest.raises(ValueError):
        plan_deletions(ser, [(1, 1, 0.9)])
    with pytest.raises(ValueError):
        plan_deletions(ser, [(0, 1, float("nan"))])
    assert RULES[0] == "component" and len(set(RULES)) == len(RULES)


# ── random graphs ────────────────────────────────────────────────────────────
def _random_graph(rng: random.Random, kind: str):
    n = rng.randint(2, 14)
    if kind == "distinct":
        ser = rng.sample(range(100), n)
    elif kind == "ties":
        ser = [rng.randint(0, 4) for _ in range(n)]
    else:
        ser = [None if rng.random() < 0.15 else rng.randint(0, 30) for _ in range(n)]
    p = rng.choice([0.1, 0.25, 0.5])
    levels = [0.80, 0.85, 0.90, 0.95] if rng.random() < 0.5 else None
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                s = rng.choice(levels) if levels else rng.uniform(0.8, 1.0)
                edges.append((i, j, s))
    rng.shuffle(edges)
    return ser, edges


def _graphs(n_graphs=400):
    rng = random.Random(20261125)
    for k in range(n_graphs):
        yield _random_graph(rng, ("distinct", "ties", "none")[k % 3])


def test_every_rule_is_a_subset_of_component_and_spares_each_latest():
    seen_strict = {r: 0 for r in PER_RECORD}
    for ser, edges in _graphs():
        p = plans(ser, edges)
        for rule in PER_RECORD:
            assert p[rule] <= p["component"], (rule, ser, edges)
            seen_strict[rule] += p[rule] < p["component"]
        for members in components(len(ser), [(i, j) for i, j, _ in edges]):
            vals = [ser[i] for i in members]
            if None in vals or vals.count(max(vals)) > 1:
                assert not (set(members) & p["component"])
            else:
                latest = members[vals.index(max(vals))]
                assert all(latest not in p[r] for r in RULES)
                assert set(members) - {latest} <= p["component"]
    # the subset is strict somewhere for every rule, or the test proves nothing
    assert all(v > 0 for v in seen_strict.values()), seen_strict


def test_orderings_between_rules():
    for ser, edges in _graphs():
        p = plans(ser, edges)
        assert p["nearest_margin"] <= p["nearest_partner"] <= p["direct_edge"]
        assert p["mutual_nearest"] <= p["nearest_partner"]
        assert p["one_to_one"] <= p["direct_edge"]
        assert p["best_earlier"] <= p["direct_edge"]
        assert plan_deletions(ser, edges, "nearest_margin", margin=0.0) \
            == p["nearest_partner"]
        assert plan_deletions(ser, edges, "nearest_margin", margin=10.0) \
            <= p["nearest_margin"]


def _dense_reference(ser, edges, rule):
    """Independent reimplementation on a dense score matrix (no shared code
    with the module beyond the component plan it is intersected with)."""
    n = len(ser)
    m = [[None] * n for _ in range(n)]
    for i, j, s in edges:
        if m[i][j] is None or s > m[i][j]:
            m[i][j] = m[j][i] = s

    def lt(i, j):                       # i strictly earlier than j
        return ser[i] is not None and ser[j] is not None and ser[i] < ser[j]

    out = set()
    for i in range(n):
        row = [(m[i][j], j) for j in range(n) if m[i][j] is not None]
        if not row:
            continue
        top = max(s for s, _ in row)
        tied = [j for s, j in row if s == top]
        if rule == "direct_edge":
            hit = any(lt(i, j) for _, j in row)
        elif rule == "nearest_partner":
            hit = all(lt(i, j) for j in tied)
        elif rule == "mutual_nearest":
            def best_of(j):
                rj = [m[j][k] for k in range(n) if m[j][k] is not None]
                return [k for k in range(n) if m[j][k] == max(rj)]
            hit = all(lt(i, j) for j in tied) and any(i in best_of(j) for j in tied)
        elif rule == "best_earlier":
            hit = False
            for _, j in row:
                if lt(i, j):
                    es = [m[j][k] for k in range(n)
                          if m[j][k] is not None and lt(k, j)]
                    hit = hit or m[j][i] == max(es)
        else:
            raise AssertionError(rule)
        if hit:
            out.add(i)
    return out & plan_deletions(ser, edges, "component")


@pytest.mark.parametrize("rule", ["direct_edge", "nearest_partner",
                                  "mutual_nearest", "best_earlier"])
def test_per_record_rules_match_a_dense_reference(rule):
    n_nonempty = 0
    for ser, edges in _graphs():
        got = plan_deletions(ser, edges, rule)
        assert got == _dense_reference(ser, edges, rule), (rule, ser, edges)
        n_nonempty += bool(got)
    assert n_nonempty > 50


def test_one_to_one_is_a_matching_and_is_maximal():
    """Every deleted record can be paired with its own distinct later partner,
    and no (earlier, later) edge is left with both ends unused."""
    for ser, edges in _graphs():
        if None in ser or len(set(ser)) != len(ser):
            continue                    # keep the intersection out of the way
        drop = plan_deletions(ser, edges, "one_to_one")
        pairs = sorted(((-s, min((i, j), key=ser.__getitem__),
                         max((i, j), key=ser.__getitem__)) for i, j, s in edges))
        used_new, got = set(), set()
        for _, old, new in pairs:       # replay the greedy order by hand
            if old not in got and new not in used_new:
                got.add(old)
                used_new.add(new)
        assert drop == got
        assert len(used_new) == len(drop)
        for _, old, new in pairs:
            assert old in drop or new in used_new


def test_component_equals_the_read_gate_of_today():
    """``component`` against the gate's own grouping and the policy's own
    suppression list, on random graphs with ties and unknown serials."""
    n_acted = 0
    for ser, edges in _graphs():
        recs = [MemoryRecord(id=f"r{i}", text=f"t{i}", version=s)
                for i, s in enumerate(ser)]
        loo = {i: 0.0 for i in range(len(recs))}
        dec = rg.GateDecision(ambiguous=True)
        for g in rg._components(len(recs), [(i, j) for i, j, _ in edges]):
            dec.groups.append(rg.ReadGate._finalize(g, recs, loo,
                                                    lambda r: r.version))
        want = {int(x[1:]) for x in suppress_ids(dec)}
        assert plan_deletions(ser, edges, "component") == want
        assert plan_deletions(ser, edges) == want          # default rule
        n_acted += bool(want)
    assert n_acted > 100
    assert components(5, [(3, 4), (0, 2)]) == rg._components(5, [(3, 4), (0, 2)]) \
        == [[0, 2], [3, 4]]

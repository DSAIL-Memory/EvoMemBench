#!/usr/bin/env python3
"""Operating-point selection on a declared threshold grid.  [v2 candidate]

OFFLINE TIER. Reads labels (key, serial, value of every record), so it may
never be imported from ``hnav/core`` or ``hnav/adapters``. It sits beside
``calibrate_read_policy.py`` and changes nothing in it.

The criterion is the campaign's (``detector_gap.SELECTION_RULE``, used by
every frozen operating point; the protocol states it as "highest pool recall
at zero harmful deletions"):

    require    n_harmful == 0 on calibration
    maximise   recall of true version pairs among the candidate pairs
    tie-break  the higher (stricter) threshold, as ``calibrate_read_policy``
               and ``detector_gap`` both do for ``cos_pair``

What is new here:

* the grid is declared and wide (default 0.80 to 0.96 in steps of 0.02, where
  the campaign grid was 0.90 / 0.92 / 0.94), and :func:`equivalent_grid` maps
  it into the units of a scaled score without looking at a label;
* the case the existing rule leaves undefined gets a stated, flagged answer.

Status values returned by :func:`select`:

``zero_harm``              a grid point with no harmful deletion and recall
                           above 0 exists; the rule above chose among them.
``zero_harm_zero_recall``  the only harmless points accept no true pair (a
                           threshold above every pair is trivially harmless).
                           Reported as a null result, never as an operating
                           point; the least-harm point is given beside it.
``no_zero_harm_point``     every grid point makes a harmful deletion.
                           PROPOSED fallback (the authors decide): the point
                           of least harm, ties to the stricter threshold,
                           returned with ``fallback: true``.

Deletion model (the method's own: ``read_gate.decide`` final groups). Pairs
with ``score >= threshold`` are edges; each connected component keeps its
highest serial and deletes the rest. A key's current value is the value of
its highest-serial record. A deleted record is HARMFUL when it carries its
key's current value and no surviving record of that key does: the deletion
leaves the key without its current value. Deleting a superseded version, or a
duplicate whose value survives elsewhere, is harmless.

This module scores a pair table. It does not know where the scores came from:
tonight they are store-level screen scores without probe or NLI
(``dev_scaling_analysis.py``); with real vectors the caller passes the pairs
that survived the full screen.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Hashable, Iterable, Mapping, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hnav.stage1.calibrate_read_policy import CALIBRATION  # noqa: E402
from hnav.stage1.calibrate_read_policy import COS_GRID as CAMPAIGN_COS_GRID  # noqa: E402

DEFAULT_GRID = tuple(round(0.80 + 0.02 * i, 2) for i in range(9))   # 0.80 … 0.96
assert set(CAMPAIGN_COS_GRID) <= set(DEFAULT_GRID)   # the old grid is a subset

SELECTION_RULE = {
    "require": ["n_harmful == 0", "recall > 0"],
    "maximise": "recall (true version pairs accepted / true version pairs in the table)",
    "tie_break": ["higher threshold (stricter)"],
    "fallback_when_every_point_harms": {
        "proposed": "least n_harmful, ties to the higher threshold",
        "flag": "no_zero_harm_point",
        "decided_by": "the authors, before registration",
    },
    "split": "calibration only: " + " + ".join(CALIBRATION),
}

Record = tuple  # (key, serial, value); key None = a record without a key


def _key_of(rid: Hashable, rec: Record) -> Hashable:
    """A record without a key is its own key: nothing supersedes it."""
    return ("__nokey__", rid) if rec[0] is None else rec[0]


def is_true_pair(a: Hashable, b: Hashable, records: Mapping[Hashable, Record]) -> bool:
    """Same key, different value: one of the two supersedes the other."""
    ra, rb = records[a], records[b]
    return ra[0] is not None and ra[0] == rb[0] and ra[2] != rb[2]


def _components(nodes: Iterable[Hashable], edges: Iterable[tuple]) -> list[list]:
    parent = {n: n for n in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    groups: dict = {}
    for n in parent:
        groups.setdefault(find(n), []).append(n)
    return list(groups.values())


def simulate(pairs: Sequence[tuple], records: Mapping[Hashable, Record],
             threshold: float) -> dict:
    """One store at one threshold. ``pairs`` are ``(id_a, id_b, score)``;
    ``records`` maps every id to ``(key, serial, value)``."""
    if math.isnan(float(threshold)):
        raise ValueError("threshold is NaN: it would silently reject every pair")
    n_true = n_true_acc = 0
    edges = []
    for a, b, s in pairs:
        true = is_true_pair(a, b, records)
        n_true += true
        if s >= threshold:
            edges.append((a, b))
            n_true_acc += true
    touched = {x for e in edges for x in e}
    deleted = set()
    for g in _components(touched, edges):
        keep = max(g, key=lambda r: (records[r][1], str(r)))
        deleted.update(r for r in g if r != keep)

    current, carriers = {}, {}
    for rid, rec in records.items():
        k = _key_of(rid, rec)
        if k not in current or rec[1] > current[k][0]:
            current[k] = (rec[1], rec[2])
    for rid, rec in records.items():
        k = _key_of(rid, rec)
        if rec[2] == current[k][1]:
            carriers.setdefault(k, []).append(rid)
    erased = sorted((k for k, c in carriers.items() if all(r in deleted for r in c)),
                    key=str)
    n_harmful = sum(len(carriers[k]) for k in erased)
    return {"threshold": float(threshold), "n_pairs": len(pairs),
            "n_true": n_true, "n_true_accepted": n_true_acc,
            "n_accepted": len(edges), "n_false_accepted": len(edges) - n_true_acc,
            "n_deleted": len(deleted), "n_harmful": n_harmful,
            "n_keys_erased": len(erased)}


_SUMMED = ("n_pairs", "n_true", "n_true_accepted", "n_accepted",
           "n_false_accepted", "n_deleted", "n_harmful", "n_keys_erased")


def evaluate_grid(stores: Mapping[str, tuple], grid: Sequence[float] = DEFAULT_GRID
                  ) -> list[dict]:
    """``stores`` maps a store name to ``(pairs, records)``. Counts are summed
    over stores (the campaign pools its calibration subsets the same way);
    the per-store figures stay in ``by_store``. Stores never share a
    component: ids are scoped to their store."""
    cells = []
    for t in grid:
        by = {name: simulate(p, r, t) for name, (p, r) in stores.items()}
        cell = {"threshold": float(t)}
        for f in _SUMMED:
            cell[f] = sum(v[f] for v in by.values())
        cell["recall"] = (cell["n_true_accepted"] / cell["n_true"]
                          if cell["n_true"] else None)
        for v in by.values():
            v["recall"] = v["n_true_accepted"] / v["n_true"] if v["n_true"] else None
        cell["by_store"] = by
        cells.append(cell)
    return cells


def select(cells: Sequence[dict]) -> dict:
    """Apply :data:`SELECTION_RULE` to evaluated cells."""
    scored = [c for c in cells if c["recall"] is not None]
    if not scored:
        return {"status": "no_true_pairs", "chosen": None, "fallback": False,
                "least_harm": None, "rule": SELECTION_RULE}
    least = sorted(scored, key=lambda c: (c["n_harmful"], -c["threshold"]))[0]
    harmless = [c for c in scored if c["n_harmful"] == 0]
    good = sorted((c for c in harmless if c["recall"] > 0),
                  key=lambda c: (-c["recall"], -c["threshold"]))
    if good:
        return {"status": "zero_harm", "chosen": good[0], "fallback": False,
                "least_harm": least, "rule": SELECTION_RULE}
    if harmless:
        return {"status": "zero_harm_zero_recall", "chosen": None,
                "fallback": False, "least_harm": least, "rule": SELECTION_RULE}
    return {"status": "no_zero_harm_point", "chosen": least, "fallback": True,
            "least_harm": least, "rule": SELECTION_RULE}


def select_operating_point(stores: Mapping[str, tuple],
                           grid: Sequence[float] = DEFAULT_GRID) -> dict:
    """Evaluate the grid and select. Refuses a store outside the calibration
    split unless its name marks it as a development store (``dev_`` prefix)."""
    bad = [n for n in stores if n not in CALIBRATION and not n.startswith("dev_")]
    if bad:
        raise SystemExit(f" REFUSED: {bad} is not a calibration or development "
                         f"store; thresholds are fitted on {CALIBRATION} only.")
    cells = evaluate_grid(stores, grid)
    out = select(cells)
    out["grid"] = [float(t) for t in grid]
    out["cells"] = cells
    return out


def equivalent_grid(raw_grid: Sequence[float], raw_scores, scaled_scores) -> list[float]:
    """The declared raw-cosine grid restated in the units of a scaled score,
    without labels: grid point t becomes the scaled score that admits the
    same NUMBER of pairs as ``raw >= t`` does (the n-th best scaled score,
    n = #{raw >= t}). Both arrays are scores of the same unlabeled pair
    population. A raw point that admits no pair maps to just above the best
    scaled score. Duplicate values are kept so the grid keeps its length."""
    raw = np.asarray(raw_scores, dtype=np.float64)
    sc = np.sort(np.asarray(scaled_scores, dtype=np.float64))[::-1]
    if len(raw) != len(sc) or not len(sc):
        raise ValueError("raw and scaled scores must be the same non-empty population")
    out = []
    for t in raw_grid:
        n = int((raw >= t).sum())
        out.append(float(np.nextafter(sc[0], np.inf)) if n == 0 else float(sc[n - 1]))
    return out

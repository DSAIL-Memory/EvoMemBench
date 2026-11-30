#!/usr/bin/env python3
"""Deletion rules and store-relative similarities replayed TOGETHER, and
guards against the harm that is left.

Development measurement of the night of 24-25 November 2026 (v2 candidates; nothing here is
a result of the paper).

OFFLINE TIER, DEVELOPMENT DATA ONLY (``sh_6k`` + ``sh_32k``). No model, no
vectors, no network. All data come through the two existing replays, by
import: the stores, the committed pairs at raw cosine >= 0.80, the
verification stand-ins and the scoring from ``dev_rule_replay``; the floored
scaled scores from ``dev_scaling_analysis``; the grid mapping and the selection
rule from ``select_threshold_rule``. :func:`reproduce_checks` recomputes one
published number of each summary before anything else is written.

Part 1, the combined grid. For each calibration store, each similarity
(``SIMILARITIES``), each rule of ``supersession.RULES`` and each grid point:
an edge is a committed pair that passes the stand-in and whose score in that
similarity is at or above the threshold; the rule ranks partners by the same
score. Grid points are the raw-cosine grid 0.80 .. 0.96 restated in the
score's own units (``select_threshold_rule.equivalent_grid``, pooled over the
two stores as in the scaling analysis), plus two label-free per-store points
(``BUDGETS``: the threshold that admits m pairs per record).

Part 2, guards. A deletion planned by a per-record rule is kept only if the
pair (deleted record, its deleting partner) passes one extra condition
computed by ``hnav/core/pair_isolation.py`` from the store's own similarities
(the CONTEXT table: every committed pair of the store, raw cosine, whatever
its relation; no label, no parser field). Each guard has one parameter.

Selection. ``select_threshold_rule.select_operating_point`` simulates only the
component rule, so the same criterion (``select_threshold_rule.select``:
zero harmful deletions, then highest recall, ties to the stricter threshold,
flagged fallback to least harm) is applied to this replay's own cells, pooled
over the two stores. Recall here is superseded RECORDS deleted over superseded
records in the stores.

    python3 hnav/stage1/dev_combined_replay.py     # writes the committed files
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hnav.core import pair_isolation as iso  # noqa: E402
from hnav.core.local_scaling import threshold_pair_budget  # noqa: E402
from hnav.core.supersession import RULES, plan_deletions  # noqa: E402
from hnav.stage1 import dev_rule_replay as R  # noqa: E402
from hnav.stage1 import dev_scaling_analysis as S  # noqa: E402
from hnav.stage1 import select_threshold_rule as sel  # noqa: E402

OUT_DIR = REPO / "stage0_results" / "dev_method" / "combined"

SUBSETS = R.CALIBRATION
# raw cosine, and the two scaled scores the scaling summary kept ("the z-score
# and the mutual rank are worse than both and are not worth carrying further")
SIMILARITIES = ("raw_cosine", "csls", "local_margin")
K = S.K_PRIMARY
FLOOR = S.FLOOR
RAW_GRID = tuple(sel.DEFAULT_GRID)
BUDGETS = (0.5, 0.25)                      # pairs per record, as in the scaling analysis
MAIN_STAND_IN = "same_relation"
GUARD_BASE_RULES = ("nearest_partner", "mutual_nearest")

# Guards: name -> (what is required of the pair, parameter grid). Grids were
# written down before the sweep was run; the first value of each is the
# weakest setting. Features are in RAW cosine on the context table.
GUARDS = {
    "gap1": ("runner_up_gap(k=1, floor) >= p: the partner beats the best third "
             "record of either side by p",
             (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10)),
    "gap5": ("runner_up_gap(k=5, floor) >= p: the partner beats the mean of the "
             "next five by p",
             (0.0, 0.02, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12)),
    "ratio1": ("runner_up_ratio(k=1, base=floor) >= p",
               (1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0)),
    "crowd": ("crowd_count(band=p) == 0: no third record within p of the partner",
              (0.0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08)),
    "jaccard_max": ("neighbour_jaccard <= p: the two records do NOT share "
                    "their other neighbours",
                    (0.9, 0.75, 0.5, 0.25, 0.0)),
    "jaccard_min": ("neighbour_jaccard >= p: the two records share their "
                    "other neighbours",
                    (0.1, 0.25, 0.5, 0.75, 1.0)),
    "common_max": ("number of common neighbours <= p",
                   (8, 4, 2, 1, 0)),
    "no_closer_earlier": ("the partner has no earlier VERIFIED partner scoring "
                          "more than p above this pair (in the similarity used)",
                          (0.0,)),
    "gap1_and_crowd": ("gap1 >= p AND crowd_count(band=0.04) == 0",
                       (0.0, 0.02, 0.04, 0.06)),
}
GUARD_FIELDS = ("n_superseded_in_store", "n_deleted", "superseded_deleted",
                "harmful", "same_value", "recall", "harmful_single_record_key",
                "harmful_multi_record_key")
RECALL_TARGETS = (0.95, 0.90, 0.80, 0.75)
# the split by relation is written for these points only (file size); totals
# and the split by value type are written for every point
RELATION_POINTS = ("0.90", "0.94", "budget_0.5")
GUARD_ROW_FIELDS = ("store", "similarity", "point", "rule", "guard", "param",
                    "n_deleted", "superseded_deleted", "harmful",
                    "harmful_single_record_key")
FEATURES = ("raw_cosine", "gap1", "gap5", "ratio1", "crowd_0.02", "crowd_0.04",
            "jaccard", "jaccard_top5", "common", "profile_gap")


# ── data ─────────────────────────────────────────────────────────────────────
def load(subset: str) -> dict:
    """One calibration store: records and stand-ins from the rule replay,
    floored scores from the scaling analysis, context table for the guards."""
    R.require_calibration(subset)
    store = R.load_store(subset)
    pairs = R.load_pairs(subset, store)
    return assemble(store, pairs)


def assemble(store: dict, pairs: list[tuple[int, int, float]]) -> dict:
    n = len(store["serials"])
    as_dicts = [{"a": i, "b": j, "cos": c} for i, j, c in pairs]
    scores = S.score_pairs(as_dicts, n, K) if pairs else {
        name: np.empty(0) for name in S.SCORES}
    return {
        "store": store, "pairs": pairs, "n": n,
        "scores": {name: scores[name] for name in SIMILARITIES},
        "passes": {st: np.array([R.passes(store, i, j, st) for i, j, _ in pairs],
                                dtype=bool) for st in R.STAND_INS},
        "context": iso.neighbour_table(n, pairs),          # raw cosine, all pairs
        "_features": {},
    }


def grids(data: dict) -> dict:
    """similarity -> {point label: {store: threshold}}. The raw grid restated
    per similarity on the POOLED pair population (one threshold for both
    stores), and the per-store budget thresholds."""
    raw_pool = np.concatenate([data[s]["scores"]["raw_cosine"] for s in data])
    out = {}
    for name in SIMILARITIES:
        pool = np.concatenate([data[s]["scores"][name] for s in data])
        grid = (list(RAW_GRID) if name == "raw_cosine"
                else sel.equivalent_grid(RAW_GRID, raw_pool, pool))
        points = {f"{t:.2f}": {s: float(g) for s in data}
                  for t, g in zip(RAW_GRID, grid)}
        for m in BUDGETS:
            points[f"budget_{m}"] = {
                s: threshold_pair_budget(data[s]["scores"][name], data[s]["n"], m)
                for s in data}
        out[name] = points
    return out


def edges_at(d: dict, similarity: str, threshold: float, stand_in: str
             ) -> list[tuple[int, int, float]]:
    sc = d["scores"][similarity]
    keep = d["passes"][stand_in] & (sc >= threshold)
    return [(d["pairs"][x][0], d["pairs"][x][1], float(sc[x]))
            for x in np.flatnonzero(keep)]


# ── scoring ──────────────────────────────────────────────────────────────────
def score_cell(store: dict, drop: set[int], detail: bool = True) -> dict:
    """``dev_rule_replay.score`` plus the split of the deletions by whether
    the deleted record is the only record of its key."""
    out = R.score(store, drop)
    cls = R.classify(store, drop)
    single = [i for i in drop if store["keys"][i] is not None
              and len(store["members"][store["keys"][i]]) == 1]
    out["single_record_keys"] = {
        "n_in_store": sum(len(v) == 1 for v in store["members"].values()),
        "n_deleted": len(single),
        "harmful": sum(cls[i] == "harmful" for i in single),
    }
    out["total"]["harmful_multi_record_key"] = (
        out["total"]["harmful"] - out["total"]["harmful_single_record_key"])
    if not detail:
        out.pop("by_relation")
    return out


# ── guards ───────────────────────────────────────────────────────────────────
def pair_features(d: dict, i: int, j: int) -> dict:
    """Raw-cosine isolation features of a pair on the store's context table.
    Cached per store: they do not depend on threshold, rule or similarity."""
    key = (i, j) if i < j else (j, i)
    f = d["_features"].get(key)
    if f is None:
        ctx = d["context"]
        common, only_i, only_j = iso.shared_neighbours(ctx, i, j)
        pg = iso.profile_gap(ctx, i, j)
        f = d["_features"][key] = {
            "raw_cosine": ctx[i][j],
            "gap1": iso.runner_up_gap(ctx, i, j, 1, FLOOR),
            "gap5": iso.runner_up_gap(ctx, i, j, 5, FLOOR),
            "ratio1": iso.runner_up_ratio(ctx, i, j, 1, base=FLOOR),
            "crowd_0.02": iso.crowd_count(ctx, i, j, 0.02),
            "crowd_0.04": iso.crowd_count(ctx, i, j, 0.04),
            "jaccard": iso.neighbour_jaccard(ctx, i, j),
            "jaccard_top5": iso.neighbour_jaccard(ctx, i, j, 5),
            "common": common,
            "profile_gap": pg,
        }
    return f


def guard_predicate(d: dict, name: str, p: float, verified: dict):
    """``keep_if(i, j)`` for guard ``name`` at parameter ``p``."""
    ctx, serials = d["context"], d["store"]["serials"]
    feat = lambda i, j: pair_features(d, i, j)                      # noqa: E731
    if name == "gap1":
        return lambda i, j: feat(i, j)["gap1"] >= p
    if name == "gap5":
        return lambda i, j: feat(i, j)["gap5"] >= p
    if name == "ratio1":
        return lambda i, j: feat(i, j)["ratio1"] >= p
    if name == "crowd":
        return lambda i, j: iso.crowd_count(ctx, i, j, p) == 0
    if name == "jaccard_max":
        return lambda i, j: feat(i, j)["jaccard"] <= p
    if name == "jaccard_min":
        return lambda i, j: feat(i, j)["jaccard"] >= p
    if name == "common_max":
        return lambda i, j: feat(i, j)["common"] <= p
    if name == "no_closer_earlier":
        return lambda i, j: not iso.closer_earlier_partner(verified, serials, i, j, p)
    if name == "gap1_and_crowd":
        return lambda i, j: (feat(i, j)["gap1"] >= p
                             and feat(i, j)["crowd_0.04"] == 0)
    raise ValueError(f"guard {name!r} not in {tuple(GUARDS)}")


def guarded_plan(d: dict, edges, rule: str, guard: str | None = None,
                 p: float | None = None) -> set[int]:
    serials = d["store"]["serials"]
    drop = plan_deletions(serials, edges, rule)
    if guard is None:
        return drop
    verified = iso.neighbour_table(d["n"], edges)
    return iso.guard_deletions(serials, verified, drop,
                               guard_predicate(d, guard, p, verified))


# ── the two parts ────────────────────────────────────────────────────────────
def combined_grid(data: dict, points: dict) -> list[dict]:
    cells = []
    for name in SIMILARITIES:
        for label, thr in points[name].items():
            for s, d in data.items():
                base = {"store": s, "similarity": name, "point": label,
                        "threshold": thr[s]}
                oracle = edges_at(d, name, thr[s], "oracle")
                ceiling = score_cell(
                    d["store"], plan_deletions(d["store"]["serials"], oracle, "component"),
                    detail=False)["total"]["superseded_deleted"]
                edges = edges_at(d, name, thr[s], MAIN_STAND_IN)
                n_cross = sum(d["store"]["keys"][i] != d["store"]["keys"][j]
                              for i, j, _ in edges)
                for rule in RULES:
                    drop = plan_deletions(d["store"]["serials"], edges, rule)
                    cells.append({**base, "rule": rule, "n_edges": len(edges),
                                  "n_edges_cross_key": n_cross,
                                  "oracle_ceiling": ceiling,
                                  **score_cell(d["store"], drop,
                                               detail=label in RELATION_POINTS)})
    return cells


def guard_grid(data: dict, points: dict) -> list[dict]:
    cells = []
    for name in SIMILARITIES:
        for label, thr in points[name].items():
            for s, d in data.items():
                edges = edges_at(d, name, thr[s], MAIN_STAND_IN)
                for rule in GUARD_BASE_RULES:
                    for guard, (_, params) in GUARDS.items():
                        for p in params:
                            drop = guarded_plan(d, edges, rule, guard, p)
                            total = score_cell(d["store"], drop, detail=False)["total"]
                            cells.append({"store": s, "similarity": name,
                                          "point": label, "threshold": thr[s],
                                          "rule": rule, "guard": guard, "param": p,
                                          "total": {f: total[f] for f in GUARD_FIELDS}})
    return cells


def pooled(cells: list[dict], stores) -> dict | None:
    """Counts of one grid point summed over the stores, in the shape
    ``select_threshold_rule.select`` reads."""
    by = {c["store"]: c for c in cells}
    if set(by) != set(stores):
        return None
    tot = {f: sum(by[s]["total"][f] for s in by) for f in
           ("n_superseded_in_store", "superseded_deleted", "harmful",
            "same_value", "n_deleted", "harmful_single_record_key")}
    n = tot["n_superseded_in_store"]
    return {"threshold": by[next(iter(by))]["threshold"],
            "point": by[next(iter(by))]["point"],
            "n_harmful": tot["harmful"],
            "recall": tot["superseded_deleted"] / n if n else None,
            **tot,
            "by_store": {s: {"superseded_deleted": by[s]["total"]["superseded_deleted"],
                             "harmful": by[s]["total"]["harmful"],
                             "recall": by[s]["total"]["recall"]} for s in by}}


def _grid_point(c: dict) -> bool:
    return not c["point"].startswith("budget")


def _strip(sel_out: dict) -> dict:
    return {"status": sel_out["status"], "fallback": sel_out["fallback"],
            "chosen": sel_out["chosen"], "least_harm": sel_out["least_harm"]}


def selections(cells: list[dict], stores) -> dict:
    """``select_threshold_rule.select`` per (similarity, rule) on the pooled
    cells of the nine grid points (the budget points are per-store thresholds
    and are not candidates of a pooled grid)."""
    out = {}
    for name in SIMILARITIES:
        for rule in RULES:
            rows = []
            for label in (f"{t:.2f}" for t in RAW_GRID):
                rows.append(pooled([c for c in cells if c["similarity"] == name
                                    and c["rule"] == rule and c["point"] == label],
                                   stores))
            out[f"{name}|{rule}"] = {**_strip(sel.select(rows)), "cells": rows}
    return out


def guard_selections(cells: list[dict], stores) -> dict:
    """Per (similarity, base rule, guard, parameter): the selection over the
    nine grid points. Per (similarity, base rule, guard): the parameter whose
    selected point has the highest recall among those with zero harm (ties to
    the weaker parameter, i.e. the earlier one in the declared grid)."""
    index: dict[tuple, list[dict]] = {}
    for c in cells:
        if _grid_point(c):
            index.setdefault((c["similarity"], c["rule"], c["guard"], c["param"],
                              c["point"]), []).append(c)
    out = {}
    for name in SIMILARITIES:
        for rule in GUARD_BASE_RULES:
            for guard, (_, params) in GUARDS.items():
                per_param = []
                for p in params:
                    rows = [pooled(index[(name, rule, guard, p, f"{t:.2f}")], stores)
                            for t in RAW_GRID]
                    chosen = _strip(sel.select(rows))
                    per_param.append({"param": p, **chosen, "cells": [
                        {k: c[k] for k in ("point", "recall", "n_harmful",
                                           "superseded_deleted")} for c in rows]})
                zero = [x for x in per_param if x["status"] == "zero_harm"]
                best = (max(zero, key=lambda x: x["chosen"]["recall"]) if zero
                        else min(per_param, key=lambda x: x["least_harm"]["n_harmful"]))
                out[f"{name}|{rule}|{guard}"] = {
                    "best_param": best["param"], "reaches_zero_harm": bool(zero),
                    "per_param": per_param}
    return out


def feature_separation(data: dict, points: dict, similarity: str = "raw_cosine",
                       point: str = "0.90", rule: str = "nearest_partner") -> dict:
    """How each pair feature separates the two kinds of deletion a per-record
    rule makes at one grid point: (superseded record, its deleting partner)
    against (harmfully deleted record, its deleting partner). AUROC is
    P(feature of a superseded deletion > feature of a harmful one)."""
    out = {}
    for s, d in data.items():
        edges = edges_at(d, similarity, points[similarity][point][s], MAIN_STAND_IN)
        drop = plan_deletions(d["store"]["serials"], edges, rule)
        cls = R.classify(d["store"], drop)
        verified = iso.neighbour_table(d["n"], edges)
        rows = {"superseded": [], "harmful": []}
        for i, w in cls.items():
            if w in rows:
                j = iso.deleting_partners(verified, d["store"]["serials"], i)[0]
                rows[w].append(pair_features(d, i, j))
        res = {"n_superseded": len(rows["superseded"]), "n_harmful": len(rows["harmful"]),
               "features": {}}
        for f in FEATURES:
            a = np.array([r[f] for r in rows["superseded"] if r[f] is not None], float)
            b = np.array([r[f] for r in rows["harmful"] if r[f] is not None], float)
            a, b = (np.where(np.isinf(x), 1e9, x) for x in (a, b))
            res["features"][f] = {
                "auroc": S.auroc(a, b),
                "median_superseded": float(np.median(a)) if len(a) else None,
                "median_harmful": float(np.median(b)) if len(b) else None,
                "n_defined": [int(len(a)), int(len(b))]}
        out[s] = res
    return {"similarity": similarity, "point": point, "rule": rule, "stores": out}


def residual_cases(data: dict, points: dict, similarity: str, point: str,
                   rule: str, guard: str | None = None, p: float | None = None
                   ) -> list[dict]:
    """The harmful deletions that are left at one setting, as sentences."""
    out = []
    for s, d in data.items():
        st = d["store"]
        edges = edges_at(d, similarity, points[similarity][point][s], MAIN_STAND_IN)
        drop = guarded_plan(d, edges, rule, guard, p)
        verified = iso.neighbour_table(d["n"], edges)
        for i, w in sorted(R.classify(st, drop).items()):
            if w != "harmful":
                continue
            j = iso.deleting_partners(verified, st["serials"], i)[0]
            f = pair_features(d, i, j)
            out.append({"store": s, "deleted": st["texts"][i], "partner": st["texts"][j],
                        "same_value": st["objects"][i] == st["objects"][j],
                        "records_of_key": len(st["members"][st["keys"][i]]),
                        "raw_cosine": f["raw_cosine"], "gap1": f["gap1"],
                        "other_neighbours": [len(d["context"][i]) - 1,
                                             len(d["context"][j]) - 1]})
    return out


def frontier(res_selection: dict, res_guard_selection: dict) -> list[dict]:
    """Least pooled harm at each recall target, per configuration, over the
    nine grid points (and over the guard's parameter grid). This is the
    comparison at EQUAL recall that single grid points do not give."""
    configs: dict[str, list[tuple]] = {}
    for key, v in res_selection.items():
        name, rule = key.split("|")
        if rule in ("component", "nearest_partner", "mutual_nearest"):
            configs[f"{name} / {rule}"] = [
                (c["recall"], c["n_harmful"], c["point"], None) for c in v["cells"]]
    for key, v in res_guard_selection.items():
        name, rule, guard = key.split("|")
        if rule == "mutual_nearest":
            configs[f"{name} / {rule} + {guard}"] = [
                (c["recall"], c["n_harmful"], c["point"], x["param"])
                for x in v["per_param"] for c in x["cells"]]
    out = []
    for label, rows in configs.items():
        entry = {"config": label, "targets": {}}
        for t in RECALL_TARGETS:
            ok = [r for r in rows if r[0] >= t]
            if ok:
                best = min(ok, key=lambda r: (r[1], -r[0]))
                entry["targets"][str(t)] = {"harmful": best[1], "recall": best[0],
                                            "point": best[2], "param": best[3]}
            else:
                entry["targets"][str(t)] = None
        out.append(entry)
    return out


def witness_test(data: dict, points: dict, point: str = "0.90",
                 rule: str = "mutual_nearest") -> dict:
    """A measured idea that did not work, kept so the negative result is
    reproducible. WITNESS of a record: a context neighbour (raw cosine >=
    floor) that FAILS verification with it, e.g. another relation of the same
    subject. If two records are versions of one key they should share
    witnesses; a look-alike of another subject should not. Counted for the
    deletions of one setting: how many pairs have any witness at all, how
    many share at least one, how many have witnesses on both sides and share
    none."""
    out = {}
    for s, d in data.items():
        st = d["store"]
        wit = iso.neighbour_table(d["n"], [p for p, ok in zip(
            d["pairs"], d["passes"][MAIN_STAND_IN]) if not ok])
        edges = edges_at(d, "raw_cosine", points["raw_cosine"][point][s], MAIN_STAND_IN)
        verified = iso.neighbour_table(d["n"], edges)
        cls = R.classify(st, plan_deletions(st["serials"], edges, rule))
        res = {"records_with_a_witness": len(wit), "n_records": d["n"]}
        for kind in ("superseded", "harmful"):
            n = any_w = shared = both_none = 0
            for i, w in cls.items():
                if w != kind:
                    continue
                j = iso.deleting_partners(verified, st["serials"], i)[0]
                c, a, b = iso.shared_neighbours(wit, i, j)
                n += 1
                any_w += (c + a + b) > 0
                shared += c > 0
                both_none += (c == 0 and a > 0 and b > 0)
            res[kind] = {"n": n, "any_witness": any_w, "share_one": shared,
                         "both_have_none_shared": both_none}
        out[s] = res
    return {"point": point, "rule": rule, "stores": out}


# ── reproduction of one number of each earlier summary ───────────────────────
def reproduce_checks(data: dict, points: dict) -> dict:
    """REPLAY_SUMMARY.md: sh_32k, raw cosine >= 0.90, ``same_relation``:
    component 695 / 272, nearest_partner 788 / 38, mutual_nearest 785 / 14.
    SCALING_SUMMARY.md: the store-level screen-only selection at the 0.88 grid
    point makes 390 harmful deletions with raw cosine and 906 with CSLS
    (pooled, ``select_operating_point`` unchanged)."""
    got_rule = {}
    d = data["sh_32k"]
    edges = edges_at(d, "raw_cosine", 0.90, MAIN_STAND_IN)
    for rule in ("component", "nearest_partner", "mutual_nearest"):
        t = score_cell(d["store"], plan_deletions(d["store"]["serials"], edges, rule),
                       detail=False)["total"]
        got_rule[rule] = [t["superseded_deleted"], t["harmful"]]
    want_rule = {"component": [695, 272], "nearest_partner": [788, 38],
                 "mutual_nearest": [785, 14]}

    got_scale = {}
    for name in ("raw_cosine", "csls"):
        tables = {}
        for s, dd in data.items():
            st = dd["store"]
            recs = {i: ((None, st["serials"][i], st["texts"][i]) if st["keys"][i] is None
                        else (st["keys"][i], st["serials"][i], st["objects"][i]))
                    for i in range(dd["n"])}
            tables[s] = ([(i, j, float(v)) for (i, j, _), v
                          in zip(dd["pairs"], dd["scores"][name])], recs)
        thr = points[name]["0.88"]
        assert len(set(thr.values())) == 1
        cell = sel.select_operating_point(tables, [next(iter(thr.values()))])["cells"][0]
        got_scale[name] = cell["n_harmful"]
    want_scale = {"raw_cosine": 390, "csls": 906}
    ok = got_rule == want_rule and got_scale == want_scale
    return {"ok": ok,
            "rule_replay": {"want": want_rule, "got": got_rule},
            "scaling": {"want": want_scale, "got": got_scale}}


# ── run ──────────────────────────────────────────────────────────────────────
def compute(subsets=SUBSETS) -> dict:
    data = {s: load(s) for s in subsets}
    points = grids(data)
    checks = reproduce_checks(data, points)
    if not checks["ok"]:
        raise SystemExit(f" the earlier summaries are not reproduced: {checks}")
    cells = combined_grid(data, points)
    gcells = guard_grid(data, points)
    selection = selections(cells, subsets)
    guard_selection = guard_selections(gcells, subsets)
    return {
        "what": "development replay of deletion rules x store-relative "
                "similarities x isolation guards on the calibration stores; "
                "not a result of the paper",
        "producer": "hnav/stage1/dev_combined_replay.py",
        "stand_in": MAIN_STAND_IN + " (every pair of two different sentences of "
                    "one relation template passes verification); the ceiling "
                    "uses the oracle stand-in",
        "graph_scope": "whole store; the method builds its graph per retrieved pool",
        "similarities": list(SIMILARITIES), "k": K, "floor": FLOOR,
        "rules": list(RULES), "raw_grid": list(RAW_GRID), "budgets": list(BUDGETS),
        "guards": {g: {"condition": c, "params": list(p)} for g, (c, p) in GUARDS.items()},
        "guard_base_rules": list(GUARD_BASE_RULES),
        "person_valued_relations": sorted(R.PERSON_VALUED),
        "stores": {s: {"n_records": d["n"], "n_pairs": len(d["pairs"]),
                       "n_superseded": len(d["store"]["superseded"]),
                       "n_single_record_keys": sum(
                           len(v) == 1 for v in d["store"]["members"].values())}
                   for s, d in data.items()},
        "thresholds": points,
        "reproduction": checks,
        "cells": cells,
        "selection": selection,
        "guard_cells": {"fields": list(GUARD_ROW_FIELDS), "rows": [
            [c[f] if f in c else c["total"][f] for f in GUARD_ROW_FIELDS]
            for c in gcells]},
        "guard_selection": guard_selection,
        "frontier": frontier(selection, guard_selection),
        "recall_targets": list(RECALL_TARGETS),
        "witness_test": witness_test(data, points),
        "feature_separation": [
            feature_separation(data, points, "raw_cosine", "0.90", "nearest_partner"),
            feature_separation(data, points, "raw_cosine", "0.84", "nearest_partner"),
            feature_separation(data, points, "csls", "0.90", "nearest_partner")],
        "residual_cases": {
            "raw_cosine|0.90|mutual_nearest": residual_cases(
                data, points, "raw_cosine", "0.90", "mutual_nearest"),
            "raw_cosine|0.94|mutual_nearest": residual_cases(
                data, points, "raw_cosine", "0.94", "mutual_nearest"),
            "csls|0.90|mutual_nearest": residual_cases(
                data, points, "csls", "0.90", "mutual_nearest"),
        },
    }


# ── tables ───────────────────────────────────────────────────────────────────
def _find(cells, **kw):
    for c in cells:
        if all(c.get(k) == v for k, v in kw.items()):
            return c
    raise KeyError(kw)


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}"


def _num(x) -> str:
    if isinstance(x, float) and math.isinf(x):
        return "inf"
    return f"{x:.4f}" if isinstance(x, float) else str(x)


def render_tables(res: dict) -> str:
    cells, rules, pts = res["cells"], res["rules"], res["thresholds"]
    labels = list(pts["raw_cosine"])
    L = ["# Combined replay: similarity x deletion rule x guard (development)", "",
         "Written by `hnav/stage1/dev_combined_replay.py` from committed data only. "
         "Stores sh_6k and sh_32k (calibration); sh_64k was not read. Stand-in: "
         f"{res['stand_in']}. Graph over the whole store. Scaled scores are the "
         f"floored variant (floor {res['floor']}, k = {res['k']}). Person-valued = "
         "the 13 relations of `dev_rule_replay.PERSON_VALUED`.", "",
         "Grid points are named by the raw-cosine threshold; for a scaled score "
         "the point is the threshold that admits the same number of pairs "
         "(pooled over the two stores). `budget_m` is the per-store threshold "
         "that admits m pairs per record.", ""]
    L += ["## Thresholds in each score's own units", "",
          "| point | " + " | ".join(
              f"{n} {s}" for n in res["similarities"] for s in res["stores"]) + " |",
          "| --- | " + " | ".join("---:" for _ in range(
              len(res["similarities"]) * len(res["stores"]))) + " |"]
    for lab in labels:
        L.append(f"| {lab} | " + " | ".join(
            f"{pts[n][lab][s]:.4f}" for n in res["similarities"] for s in res["stores"]) + " |")
    L.append("")

    for s in res["stores"]:
        for name in res["similarities"]:
            L += [f"## {s}, {name}: superseded deleted / harmful / same-value", "",
                  f"{res['stores'][s]['n_superseded']} superseded records in the store.",
                  "",
                  "| point | cross-key edges | ceiling | " + " | ".join(rules) + " |",
                  "| --- | ---: | ---: | " + " | ".join("---:" for _ in rules) + " |"]
            for lab in labels:
                row = []
                for rule in rules:
                    c = _find(cells, store=s, similarity=name, point=lab, rule=rule)
                    t = c["total"]
                    row.append(f"{t['superseded_deleted']} / {t['harmful']} / {t['same_value']}")
                L.append(f"| {lab} | {c['n_edges_cross_key']} | {c['oracle_ceiling']} | "
                         + " | ".join(row) + " |")
            L += ["", f"### {s}, {name}: harmful deletions on single-record keys / on "
                      "keys with more records", "",
                  "| point | " + " | ".join(rules) + " |",
                  "| --- | " + " | ".join("---:" for _ in rules) + " |"]
            for lab in labels:
                row = []
                for rule in rules:
                    t = _find(cells, store=s, similarity=name, point=lab, rule=rule)["total"]
                    row.append(f"{t['harmful_single_record_key']} / "
                               f"{t['harmful_multi_record_key']}")
                L.append(f"| {lab} | " + " | ".join(row) + " |")
            L += ["", f"### {s}, {name}: by value type (superseded deleted of "
                      "superseded in store / harmful)", "",
                  "| point | value type | " + " | ".join(rules) + " |",
                  "| --- | --- | " + " | ".join("---:" for _ in rules) + " |"]
            for lab in labels:
                for typ in ("person_valued", "other_valued"):
                    row = []
                    for rule in rules:
                        b = _find(cells, store=s, similarity=name, point=lab,
                                  rule=rule)["by_value_type"][typ]
                        row.append(f"{b['superseded_deleted']}/{b['n_superseded_in_store']}"
                                   f" / {b['harmful']}")
                    L.append(f"| {lab} | {typ.replace('_', '-')} | " + " | ".join(row) + " |")
            L.append("")

    short = ("component", "nearest_partner", "mutual_nearest")
    for s in res["stores"]:
        L += [f"## {s}, by relation at the 0.90 point: superseded deleted / harmful",
              "", "`sup.` = superseded records of the relation; (P) = person-valued.",
              "",
              "| relation | sup. | " + " | ".join(
                  f"{n} {r}" for n in res["similarities"] for r in short) + " |",
              "| --- | ---: | " + " | ".join("---:" for _ in range(
                  len(res["similarities"]) * len(short))) + " |"]
        rels = sorted({r for c in cells if c["store"] == s and c["point"] == "0.90"
                       for r in c["by_relation"]})
        for rel in rels:
            row, sup = [], 0
            for name in res["similarities"]:
                for rule in short:
                    b = _find(cells, store=s, similarity=name, point="0.90",
                              rule=rule)["by_relation"].get(rel) or R._blank()
                    sup = max(sup, b["n_superseded_in_store"])
                    row.append(f"{b['superseded_deleted']} / {b['harmful']}")
            mark = " (P)" if rel in R.PERSON_VALUED else ""
            L.append(f"| `{rel.strip()}`{mark} | {sup} | " + " | ".join(row) + " |")
        L.append("")

    L += ["## Selection per (similarity, rule), pooled over the two stores", "",
          "`select_threshold_rule.select` on the nine grid points: zero harmful "
          "deletions, then highest recall, ties to the stricter threshold; "
          "when every point harms, the flagged fallback (least harm).", "",
          "| similarity | rule | status | fallback | point | threshold | recall % | "
          "harmful | sh_6k sup / harm | sh_32k sup / harm |",
          "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for key, v in res["selection"].items():
        name, rule = key.split("|")
        c = v["chosen"] or v["least_harm"]
        bs = c["by_store"]
        L.append(f"| {name} | {rule} | {v['status']} | {'yes' if v['fallback'] else 'no'} | "
                 f"{c['point']} | {c['threshold']:.4f} | {_pct(c['recall'])} | "
                 f"{c['n_harmful']} | " + " | ".join(
                     f"{bs[s]['superseded_deleted']} / {bs[s]['harmful']}"
                     for s in res["stores"]) + " |")
    L.append("")

    L += ["## Least harm at equal recall (pooled over the two stores)", "",
          "For each configuration, the grid point (and guard parameter) with the "
          "fewest harmful deletions among those whose pooled recall reaches the "
          "target. Cell: harmful deletions (recall %, point, parameter). `-` = "
          "the target is not reached.", "",
          "| configuration | " + " | ".join(
              f"recall >= {100 * t:.0f} %" for t in res["recall_targets"]) + " |",
          "| --- | " + " | ".join("---:" for _ in res["recall_targets"]) + " |"]
    for e in res["frontier"]:
        row = []
        for t in res["recall_targets"]:
            b = e["targets"][str(t)]
            row.append("-" if b is None else
                       f"{b['harmful']} ({_pct(b['recall'])}, {b['point']}"
                       + ("" if b["param"] is None else f", p={b['param']}") + ")")
        L.append(f"| {e['config']} | " + " | ".join(row) + " |")
    L.append("")

    wt = res["witness_test"]
    L += ["## Witness test (an idea that did not separate)", "",
          "Witness of a record: a neighbour at raw cosine >= 0.80 that fails "
          f"verification with it. Deletions of raw cosine, point {wt['point']}, "
          f"{wt['rule']}.", "",
          "| store | records with a witness | kind | deletions | any witness | "
          "share at least one | both have witnesses, none shared |",
          "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    for s, v in wt["stores"].items():
        for kind in ("superseded", "harmful"):
            k = v[kind]
            L.append(f"| {s} | {v['records_with_a_witness']} of {v['n_records']} | "
                     f"{kind} | {k['n']} | {k['any_witness']} | {k['share_one']} | "
                     f"{k['both_have_none_shared']} |")
    L.append("")

    L += ["## Guards: what each one requires", ""]
    for g, v in res["guards"].items():
        L.append(f"- `{g}`: {v['condition']}; parameters {v['params']}")
    L += ["", "## How each pair feature separates superseded from harmful deletions", "",
          "AUROC = P(feature of a superseded deletion > feature of a harmful one); "
          "0.5 = no information, below 0.5 = harmful deletions have the larger value.",
          ""]
    for fs in res["feature_separation"]:
        L += [f"### {fs['similarity']}, point {fs['point']}, {fs['rule']}", "",
              "| feature | " + " | ".join(
                  f"{s} AUROC | {s} median sup. | {s} median harmful"
                  for s in fs["stores"]) + " |",
              "| --- | " + " | ".join("---: | ---: | ---:" for _ in fs["stores"]) + " |"]
        for f in FEATURES:
            L.append(f"| {f} | " + " | ".join(
                f"{_num(v['features'][f]['auroc'])} | "
                f"{_num(v['features'][f]['median_superseded'])} | "
                f"{_num(v['features'][f]['median_harmful'])}"
                for v in fs["stores"].values()) + " |")
        L += ["", "Deletions compared: " + ", ".join(
            f"{s} {v['n_superseded']} superseded and {v['n_harmful']} harmful"
            for s, v in fs["stores"].items()) + ".", ""]

    L += ["## Guard selection, pooled over the two stores", "",
          "For each (similarity, base rule, guard): the parameter whose selected "
          "grid point has the highest recall at zero harmful deletions, or, when "
          "no parameter reaches zero, the one with the least harm.", "",
          "| similarity | base rule | guard | zero harm reached | param | point | "
          "recall % | harmful | sh_6k sup / harm | sh_32k sup / harm |",
          "| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    for key, v in res["guard_selection"].items():
        name, rule, guard = key.split("|")
        best = next(x for x in v["per_param"] if x["param"] == v["best_param"])
        c = best["chosen"] or best["least_harm"]
        L.append(f"| {name} | {rule} | {guard} | "
                 f"{'yes' if v['reaches_zero_harm'] else 'no'} | {best['param']} | "
                 f"{c['point']} | {_pct(c['recall'])} | {c['n_harmful']} | "
                 + " | ".join(f"{c['by_store'][s]['superseded_deleted']} / "
                              f"{c['by_store'][s]['harmful']}" for s in res["stores"]) + " |")
    L.append("")

    L += ["## Guard sweeps (pooled): superseded deleted / harmful at each grid point",
          "", "One row per parameter; this is the fragility of each guard.", ""]
    for key, v in res["guard_selection"].items():
        name, rule, guard = key.split("|")
        if len(v["per_param"]) == 1 and guard != "no_closer_earlier":
            continue
        L += [f"### {name}, {rule}, guard `{guard}`", "",
              "| param | " + " | ".join(f"{t:.2f}" for t in res["raw_grid"]) + " |",
              "| ---: | " + " | ".join("---:" for _ in res["raw_grid"]) + " |"]
        base = res["selection"][f"{name}|{rule}"]["cells"]
        L.append("| (no guard) | " + " | ".join(
            f"{c['superseded_deleted']} / {c['n_harmful']}" for c in base) + " |")
        for x in v["per_param"]:
            L.append(f"| {x['param']} | " + " | ".join(
                f"{c['superseded_deleted']} / {c['n_harmful']}" for c in x["cells"]) + " |")
        L.append("")

    L += ["## Harmful deletions that are left (no guard)", "",
          "Listed for raw cosine; the list for CSLS at the 0.90 point ("
          f"{len(res['residual_cases'].get('csls|0.90|mutual_nearest', []))} "
          "deletions) is in `combined_replay.json` under `residual_cases`.", ""]
    for key, rows in res["residual_cases"].items():
        if not key.startswith("raw_cosine"):
            continue
        L += [f"### {key.replace('|', ', ')}: {len(rows)}", ""]
        for r in rows:
            L.append(f"- {r['store']}: \"{r['deleted']}\" deleted by \"{r['partner']}\" "
                     f"(raw cosine {r['raw_cosine']:.3f}, gap to best third record "
                     f"{_num(r['gap1'])}, same value: {'yes' if r['same_value'] else 'no'}, "
                     f"records of the key: {r['records_of_key']}, other known "
                     f"neighbours: {r['other_neighbours'][0]} and {r['other_neighbours'][1]})")
        L.append("")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)
    res = compute()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "combined_replay.json").write_text(
        json.dumps(res, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    (args.out_dir / "COMBINED_TABLES.md").write_text(render_tables(res), encoding="utf-8")
    print(f" wrote {args.out_dir / 'combined_replay.json'} and COMBINED_TABLES.md")
    print(f" reproduction of the earlier summaries: {res['reproduction']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

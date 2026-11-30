"""Refit of the GEO identity screen on stores that have no template parser.  [offline]

Condition C3 of ``paper/PROTOCOL_GENERALISATION.md`` refits "ABTT statistics,
probe, anchors, scales and operating point, on the calibration split, by the
existing procedure". The existing procedure (``geo_artifact.main`` and
``detector_gap --select``) reads the benchmark's parser and the audited gold
dataset, which generated stores do not have. This module runs the same
arithmetic (imported from ``geo_artifact``, not copied) on the construction
labels of generated stores (``construction_labels``).

    result = refit(stores, vectors, nli_pass)       # -> RefitResult
    result.screen             GeoIdentityScreen (same class, same file format)
    result.operating_point    dict, or None with the reason in result.flags

Command line (GPU machine; embeds the stores and runs the verifier itself):

    python -m hnav.geometry_filter.refit_from_labels \\
        --stores DIR [DIR ...] --out DIR [--smoke-embedder] [--stub-nli]

What "the existing procedure" means here: every point where the committed
procedure could not be carried over literally is listed below, because the
protocol has to state each one.

 I1  Positives. Committed: gold-update pairs of the audited dataset (probe) and
     ``same_key and not same_object`` pool pairs (anchors). Here: the two
     versions of one key, by construction label (category "version").
 I2  Probe negatives. Committed: verified non-conflicts with the same relation
     template and a different subject (``is_hard_negative``). Here: every pair
     of records of one store with the same relation and different subjects,
     look-alikes included (``construction_labels.HARD_NEGATIVE``). No judge
     verified them; they are non-conflicts by construction.
 I3  Probe frame. The audited dataset only holds pairs at raw cosine >= 0.80,
     so the committed probe never saw a pair below it. Here the same floor is
     applied to positives and negatives (``probe_frame_cos_min``, default 0.80;
     None removes it).
 I4  Pool. Committed: unique pairs of the questions' retrieval pools at raw
     cosine >= 0.88. No retrieval run exists for a generated store at fit time,
     so here the pool is EVERY pair of records of one store at raw cosine >=
     ``pool_cos_min``. It is a superset of any question's pool, so the zero
     false-positive anchor is at least as strict.
 I5  ABTT. Committed: mean and top 128 directions of the 2,765 calibration
     facts. Here: mean and top ``abtt_components`` directions of all records
     of all fit stores, stacked. No label is read. A fitted whitening may be
     passed instead (``whitening=``), which gives a refit with frozen ABTT.
 I6  NLI. Committed: bidirectional contradiction read from the prepass table,
     a missing pair counting as 0. Here ``nli_pass`` is asked for every pair it
     is needed for; a table that lacks a pair raises instead of counting 0.
 I7  Operating point. Committed: ``detector_gap --select`` replays the read
     gate on each question's page, over cos_pair x r_min x ambiguity mode x NLI
     threshold x tau, requires zero harmful deletions and maximises pool
     recall. Here the gate's grouping is replayed on the WHOLE store instead of
     per question: edges are pairs with similarity >= cos_pair that pass the
     screen at tau; every pair inside a connected component is put to the NLI;
     the components of the verified pairs are the groups; every member of a
     group but its highest serial is deleted. A store-level group contains
     every page-level group, so harm counted here is an upper bound on harm on
     any page. The ``r_min`` and ambiguity axes need chunk-level retrieval
     signals and are not searched; they keep the committed values at
     deployment. The requirement (zero harmful deletions), the objective and
     the tie-break order (stricter tau, higher cosine, higher NLI threshold)
     are the committed ones. The objective is the number of verified version
     pairs, which orders cells exactly as pool recall does (the denominator
     does not depend on the cell).
 I8  No usable point. The committed rule returns nothing when no cell has zero
     harmful deletions. Here the result is returned with
     ``operating_point=None`` and a flag: "no_zero_harm_point" when every cell
     harms, "no_point_with_recall" when the only harmless cells verify no
     version pair (a cell that deletes nothing is not an operating point; the
     committed rule would have returned it). The screen itself carries
     "anchor_recall_zero" when no version pair lies above the false pairs, and
     "anchor_without_false_pairs" when T_p is -inf. No fallback is applied
     here; choosing one is a separate, declared rule.
 I9  Size guard. On a page of some fifty records a group cannot be large; on a
     whole store a loose cell can join hundreds of records, and the NLI is
     asked for every pair inside a group. A cell that would ask for more than
     ``max_group_pairs`` pairs in one store is not scored: it carries
     "skipped", cannot be selected, and the result carries
     "cells_skipped_group_too_large" ("no_cell_scored" if that was every cell).

Hooks for alternative similarities (candidates of the method; nothing is
imported from them):

    vector_transform(V, store) -> V'      applied to each store's unit vectors
        before anything is fitted; rows are re-normalised. The fitted screen
        then lives in the transformed space: the same transform has to be
        applied to both vectors of a pair before ``score_pair`` at inference.
    pair_similarity(V, store) -> S        an (n, n) symmetric matrix, higher is
        more similar, that REPLACES raw cosine wherever a floor or the cos_pair
        axis is applied (probe frame, pool floor, grid). The screen's own
        features (whitened cosine, probe) are still computed from the vectors.
        Floors and the grid are then in the units of S and have to be passed
        accordingly; the gate has to use the same similarity at inference.

Both are recorded by name in the provenance, and the result carries the flag
"alternative_similarity" so that such a screen is never mistaken for a refit
of the committed method.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

import numpy as np

from .construction_labels import CATEGORIES, StoreLabels, deletion_account, load_store
from .geo_artifact import (ARTIFACT_JSON, POOL_COS_MIN, POOL_NLI_MIN,
                           GeoIdentityScreen, anchors_and_scales, fit_slot_probe)

# Today's grid: the cosine and NLI axes of ``calibrate_read_policy`` and the
# tau axis of ``detector_gap`` (a test pins these against their sources).
COS_GRID = (0.90, 0.92, 0.94)
NLI_GRID = (0.5, 0.9, 0.99)
TAU_GRID = (-0.75, -0.50, -0.25, -0.10, 0.0, 0.10, 0.25)
PROBE_FRAME_COS_MIN = 0.80       # selection frame of the audited dataset
ABTT_COMPONENTS = 128
ABTT_MIN_FIT_N = 200
MAX_GROUP_PAIRS = 250_000        # NLI pairs one cell may ask for in one store

_EPS = 1e-12


class RefitError(ValueError):
    """The inputs cannot be fitted on (wrong shapes, no positives, ...)."""


@dataclass(frozen=True)
class RefitGrid:
    cos_pair: tuple = COS_GRID
    nli_contradiction: tuple = NLI_GRID
    tau: tuple = TAU_GRID          # floats, or 'tw:tp' rectangle strings

    def to_dict(self) -> dict:
        return {"cos_pair": list(self.cos_pair),
                "nli_contradiction": list(self.nli_contradiction),
                "tau": list(self.tau)}


@dataclass
class RefitResult:
    screen: GeoIdentityScreen
    anchor: dict
    operating_point: dict | None
    cells: list
    flags: list
    provenance: dict
    whitening: object = field(default=None, repr=False)

    @property
    def ok(self) -> bool:
        return self.operating_point is not None

    def save(self, out_dir, stem: str = "geo_identity_screen_refit") -> dict:
        """Write ``<stem>.json`` + ``.npz`` (the screen, in the committed
        format) and ``<stem>_operating_point.json``. Never the committed files."""
        out_dir = pathlib.Path(out_dir)
        screen_json = out_dir / f"{stem}.json"
        if screen_json.resolve() == ARTIFACT_JSON.resolve():
            raise RefitError("refusing to overwrite the committed artifact "
                             f"{ARTIFACT_JSON.name}; choose another stem or directory")
        out_dir.mkdir(parents=True, exist_ok=True)
        self.screen.save(screen_json, {**self.provenance, "anchor": self.anchor,
                                       "flags": list(self.flags)})
        loaded, _ = GeoIdentityScreen.load(screen_json)
        assert loaded.fingerprint() == self.screen.fingerprint()
        op_json = out_dir / f"{stem}_operating_point.json"
        op_json.write_text(json.dumps({
            "artifact": screen_json.name,
            "fingerprint": self.screen.fingerprint(),
            "flags": list(self.flags),
            "operating_point": self.operating_point,
            "anchor": self.anchor,
            "cells": self.cells,
            "provenance": self.provenance,
        }, indent=1), encoding="utf-8")
        return {"screen": screen_json, "operating_point": op_json}


# ── NLI access ───────────────────────────────────────────────────────────────
class _NLI:
    """Uniform, cached access to ``nli_pass``: the bidirectional contradiction
    (the smaller of the two directions) of a pair of records of one store."""

    def __init__(self, nli_pass) -> None:
        self._src = nli_pass
        self._cache: dict[str, dict[tuple[int, int], float]] = {}
        self.n_asked = 0

    def __call__(self, store: StoreLabels, pairs: Sequence[tuple[int, int]]) -> np.ndarray:
        cache = self._cache.setdefault(store.name, {})
        pairs = [(int(a), int(b)) if a < b else (int(b), int(a)) for a, b in pairs]
        todo = sorted({p for p in pairs if p not in cache})
        if todo:
            self.n_asked += len(todo)
            if callable(self._src):
                got = list(self._src(store, todo))
                if len(got) != len(todo):
                    raise RefitError(f"{store.name}: nli_pass returned {len(got)} values "
                                     f"for {len(todo)} pairs")
            else:
                table = self._src.get(store.name)
                if table is None:
                    raise RefitError(f"nli_pass has no table for store {store.name!r}")
                missing = [p for p in todo if p not in table]
                if missing:
                    raise RefitError(
                        f"{store.name}: the NLI table lacks {len(missing)} needed pairs "
                        f"(first: {missing[:3]}); a missing pair is not scored as 0 here")
                got = [table[p] for p in todo]
            for p, v in zip(todo, got):
                v = float(v)
                if not 0.0 <= v <= 1.0:
                    raise RefitError(f"{store.name}: NLI value {v!r} for {p} is not a "
                                     "probability")
                cache[p] = v
        return np.array([cache[p] for p in pairs], dtype=np.float64)

    def table(self, name: str) -> dict:
        return dict(self._cache.get(name, {}))


def nli_from_client(client) -> Callable:
    """Wrap an ``NLIClient`` (``hnav.core.read_gate``: ``score_pairs`` over
    directed (premise, hypothesis) pairs) as an ``nli_pass`` callable. Both
    directions are scored and the smaller contradiction is kept, as the gate
    requires both to pass."""
    def _nli(store: StoreLabels, pairs):
        if store.texts is None:
            raise RefitError(f"{store.name}: the store has no sentences to verify")
        directed = []
        for a, b in pairs:
            directed.append((store.texts[a], store.texts[b]))
            directed.append((store.texts[b], store.texts[a]))
        scores = client.score_pairs(directed) if directed else []
        return [min(scores[2 * k].contradiction, scores[2 * k + 1].contradiction)
                for k in range(len(pairs))]
    return _nli


# ── geometry ─────────────────────────────────────────────────────────────────
def _unit_rows(V, what: str) -> np.ndarray:
    V = np.asarray(V, dtype=np.float64)
    if V.ndim != 2 or not np.isfinite(V).all():
        raise RefitError(f"{what}: vectors must be a finite 2-D array")
    norms = np.linalg.norm(V, axis=1, keepdims=True)
    if (norms < _EPS).any():
        raise RefitError(f"{what}: a record has a zero vector")
    return V / norms


def _whiten_rows(V: np.ndarray, mean: np.ndarray, comps: np.ndarray) -> np.ndarray:
    """Row-wise ``GeoIdentityScreen._whiten``."""
    C = V - mean
    C = C - (C @ comps.T) @ comps
    return C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), _EPS)


def _unit_diffs(V, ia, ib) -> tuple[np.ndarray, np.ndarray]:
    D = V[ib] - V[ia]
    n = np.linalg.norm(D, axis=1)
    return D / np.maximum(n, _EPS)[:, None], n


def pair_features(V: np.ndarray, ia, ib, probe_w, probe_b, mean, comps,
                  chunk: int = 20_000) -> tuple[np.ndarray, np.ndarray]:
    """((n, 2) array of (whitened cosine, probe), zero-difference mask) — the
    vectorised form of ``geo_artifact.pool_pair_features``."""
    W = _whiten_rows(V, mean, comps)
    F = np.empty((len(ia), 2), dtype=np.float64)
    zero = np.zeros(len(ia), dtype=bool)
    for lo in range(0, len(ia), chunk):
        a, b = ia[lo:lo + chunk], ib[lo:lo + chunk]
        dh, n = _unit_diffs(V, a, b)
        F[lo:lo + chunk, 0] = np.einsum("ij,ij->i", W[a], W[b])
        F[lo:lo + chunk, 1] = np.abs(dh) @ probe_w + probe_b
        zero[lo:lo + chunk] = n < _EPS
    return F, zero


def _tau_rank(tau) -> float:
    tw, tp = GeoIdentityScreen.parse_tau(tau)
    return tw + tp if isinstance(tau, str) and ":" in tau else tw


def _name(fn) -> str | None:
    if fn is None:
        return None
    return getattr(fn, "__qualname__", None) or type(fn).__name__


# ── the refit ────────────────────────────────────────────────────────────────
def refit(stores: Sequence[StoreLabels], vectors: Mapping[str, np.ndarray], nli_pass,
          grid: RefitGrid = RefitGrid(), *,
          pool_cos_min: float = POOL_COS_MIN,
          pool_nli_min: float = POOL_NLI_MIN,
          probe_frame_cos_min: float | None = PROBE_FRAME_COS_MIN,
          abtt_components: int = ABTT_COMPONENTS,
          abtt_min_fit_n: int = ABTT_MIN_FIT_N,
          whitening=None,
          n_quantiles: int = 200,
          probe_max_negatives: int | None = None,
          probe_seed: int = 20260824,
          probe_fitter: Callable | None = None,
          vector_transform: Callable | None = None,
          pair_similarity: Callable | None = None,
          max_group_pairs: int = MAX_GROUP_PAIRS) -> RefitResult:
    """Fit a :class:`GeoIdentityScreen` and choose an operating point on
    generated stores. See the module docstring for every interpretation.

    stores      validated :class:`StoreLabels`; a store whose manifest says
                split "test" is refused.
    vectors     store name -> (n_records, dim) array, row == serial.
    nli_pass    callable ``(store, [(serial_a, serial_b), ...]) -> values`` or
                ``{store name: {(serial_a, serial_b): value}}`` with a < b; the
                value is the bidirectional contradiction probability.
    grid        the cos_pair x NLI threshold x tau cells of the selection.
    probe_fitter  ``(D_pos, D_neg) -> (w, b)``; default is the committed
                ``geo_artifact.fit_slot_probe`` (scikit-learn).
    probe_max_negatives  seeded subsample of the probe's negatives when the
                full set does not fit in memory; None (default) uses all.
    """
    from hnav.core.geometry import ABTTWhitening
    from hnav.core.read_gate import _components

    stores = list(stores)
    if not stores:
        raise RefitError("no stores to fit on")
    names = [s.name for s in stores]
    if len(set(names)) != len(names):
        raise RefitError(f"store names repeat: {names}")
    if not (grid.cos_pair and grid.nli_contradiction and grid.tau):
        raise RefitError("an axis of the grid is empty")
    for t in grid.tau:
        GeoIdentityScreen.parse_tau(t)
    flags: list[str] = []
    if vector_transform is not None or pair_similarity is not None:
        flags.append("alternative_similarity")

    # ── per store: vectors, similarity, pair table ──────────────────────────
    prep = []
    for s in stores:
        if (s.manifest or {}).get("split") == "test":
            raise RefitError(f"{s.name}: the manifest says split 'test'; the screen is "
                             "never fitted on a test store")
        if s.name not in vectors:
            raise RefitError(f"no vectors for store {s.name!r}")
        V = _unit_rows(vectors[s.name], s.name)
        if V.shape[0] != len(s):
            raise RefitError(f"{s.name}: {V.shape[0]} vectors for {len(s)} records")
        if vector_transform is not None:
            V = _unit_rows(vector_transform(V, s), f"{s.name} (after vector_transform)")
            if V.shape[0] != len(s):
                raise RefitError(f"{s.name}: vector_transform changed the number of rows")
        table = s.pair_table()
        if pair_similarity is not None:
            S = np.asarray(pair_similarity(V, s), dtype=np.float64)
            if S.shape != (len(s), len(s)) or not np.isfinite(S).all() \
                    or not np.allclose(S, S.T):
                raise RefitError(f"{s.name}: pair_similarity must return a finite "
                                 "symmetric (n, n) matrix")
            sim = S[table.ia, table.ib]
        else:
            sim = (V @ V.T)[table.ia, table.ib]
        prep.append({"store": s, "V": V, "table": table, "sim": sim})
    dims = {p["V"].shape[1] for p in prep}
    if len(dims) != 1:
        raise RefitError(f"stores disagree on the vector dimension: {sorted(dims)}")

    # ── ABTT statistics (I5) ─────────────────────────────────────────────────
    if whitening is None:
        wh = ABTTWhitening(n_components=abtt_components, min_fit_n=abtt_min_fit_n)
        wh.fit(np.vstack([p["V"] for p in prep]))
        if not wh.fitted:
            raise RefitError(
                f"ABTT refused to fit on {wh.n_fit} records (min_fit_n={abtt_min_fit_n})")
        abtt_source = "refit on the fit stores' records"
    else:
        wh = whitening
        if not getattr(wh, "fitted", False):
            raise RefitError("the whitening passed in is not fitted")
        abtt_source = "passed in (not refitted)"
    mean, comps = np.asarray(wh.mean), np.asarray(wh.components)

    # ── slot probe (I1-I3) ───────────────────────────────────────────────────
    D_pos, D_neg, n_zero_diff = [], [], 0
    for p in prep:
        t, sim = p["table"], p["sim"]
        frame = np.ones(len(t), dtype=bool) if probe_frame_cos_min is None \
            else sim >= probe_frame_cos_min
        for mask, sink in ((t.positive & frame, D_pos), (t.hard_negative & frame, D_neg)):
            dh, n = _unit_diffs(p["V"], t.ia[mask], t.ib[mask])
            n_zero_diff += int((n < _EPS).sum())
            sink.append(dh[n >= _EPS])
    D_pos, D_neg = np.vstack(D_pos), np.vstack(D_neg)
    if not len(D_pos) or not len(D_neg):
        raise RefitError(f"the probe has {len(D_pos)} positive and {len(D_neg)} negative "
                         f"edits inside the frame (cos >= {probe_frame_cos_min}); it "
                         "needs both")
    n_neg_all = len(D_neg)
    if probe_max_negatives is not None and n_neg_all > probe_max_negatives:
        keep = np.sort(np.random.default_rng(probe_seed).choice(
            n_neg_all, size=probe_max_negatives, replace=False))
        D_neg = D_neg[keep]
        flags.append("probe_negatives_subsampled")
    probe_w, probe_b = (probe_fitter or fit_slot_probe)(D_pos, D_neg)
    probe_w = np.asarray(probe_w, dtype=np.float64)
    probe_b = float(probe_b)
    if probe_w.shape != (next(iter(dims)),) or not np.isfinite(probe_w).all():
        raise RefitError("the probe fitter returned weights of the wrong shape")

    # ── features of every candidate pair, NLI on the pool (I4, I6) ──────────
    nli = _NLI(nli_pass)
    floor = min(float(pool_cos_min), float(min(grid.cos_pair)))
    F_pool, y_pool, n_pool = [], [], []
    per_store_pool = {}
    for p in prep:
        t = p["table"]
        cand = np.flatnonzero(p["sim"] >= floor)
        F, zero = pair_features(p["V"], t.ia[cand], t.ib[cand], probe_w, probe_b,
                                mean, comps)
        p.update(cand=cand, F=F, zero=zero, c_sim=p["sim"][cand],
                 c_ia=t.ia[cand], c_ib=t.ib[cand], c_pos=t.positive[cand])
        in_pool = p["c_sim"] >= pool_cos_min
        vals = nli(p["store"], list(zip(p["c_ia"][in_pool], p["c_ib"][in_pool])))
        p.update(in_pool=in_pool, pool_nli=vals)
        F_pool.append(F[in_pool]); y_pool.append(p["c_pos"][in_pool]); n_pool.append(vals)
        cats = np.bincount(t.category[cand][in_pool], minlength=len(CATEGORIES))
        per_store_pool[p["store"].name] = {
            "n_pool_pairs": int(in_pool.sum()),
            "by_category": {c: int(cats[i]) for i, c in enumerate(CATEGORIES)},
            "n_nli_passing": int((vals >= pool_nli_min).sum()),
            "n_version_pairs_in_store": int(t.positive.sum()),
        }
    F_pool = np.vstack(F_pool)
    yy = np.concatenate(y_pool)
    nn = np.concatenate(n_pool) >= pool_nli_min
    if len(F_pool) < 2 or not yy.any():
        raise RefitError(f"the pool (similarity >= {pool_cos_min}) holds {len(F_pool)} "
                         f"pairs, {int(yy.sum())} of them version pairs; anchors cannot "
                         "be set")

    # ── anchors and scales: the committed arithmetic ────────────────────────
    T_w, T_p, s_w, s_p, anchor_recall = anchors_and_scales(F_pool, yy, nn, n_quantiles)
    if not (s_w > 0 and s_p > 0):
        raise RefitError(f"a feature has no spread over the pool (s_w={s_w}, s_p={s_p})")
    if anchor_recall <= 0.0:
        flags.append("anchor_recall_zero")
    if not np.isfinite(T_p):
        flags.append("anchor_without_false_pairs")
    screen = GeoIdentityScreen(probe_w, probe_b, mean, comps, T_w, T_p, s_w, s_p)
    at_anchor = nn & (F_pool[:, 0] >= T_w) & (F_pool[:, 1] > T_p)
    anchor = {
        "T_w": T_w, "T_p": T_p, "s_w": s_w, "s_p": s_p,
        "pool_cos_min": pool_cos_min, "pool_nli_min": pool_nli_min,
        "n_quantiles": n_quantiles,
        "n_pool_pairs": int(len(F_pool)), "n_pool_version_pairs": int(yy.sum()),
        "n_pool_nli_passing": int(nn.sum()),
        "anchor_zero_fp_recall": anchor_recall,
        "n_admitted_at_anchor": int(at_anchor.sum()),
        "n_false_admitted_at_anchor": int((at_anchor & ~yy).sum()),
        "per_store": per_store_pool,
    }

    # ── operating point: store-level replay of the gate's grouping (I7) ─────
    for p in prep:
        mw = (p["F"][:, 0] - T_w) / s_w
        mp = (p["F"][:, 1] - T_p) / s_p
        mw[p["zero"]] = -np.inf            # identical vectors: no edit
        mp[p["zero"]] = -np.inf
        p.update(mw=mw, mp=mp,
                 versions={(int(a), int(b)) for a, b in
                           zip(p["c_ia"][p["c_pos"]], p["c_ib"][p["c_pos"]])})
    cells = []
    for cos in grid.cos_pair:
        for tau in grid.tau:
            tw, tp = GeoIdentityScreen.parse_tau(tau)
            tentative = []
            for p in prep:
                e = (p["c_sim"] >= cos) & (p["mw"] >= tw) & (p["mp"] >= tp)
                comps_ = _components(len(p["store"]),
                                     list(zip(p["c_ia"][e].tolist(), p["c_ib"][e].tolist())))
                within = [(g[a], g[b]) for g in comps_
                          for a in range(len(g)) for b in range(a + 1, len(g))]
                tentative.append((int(e.sum()), within))
            for thr in grid.nli_contradiction:
                cell = {"cos_pair": float(cos), "tau": tau,
                        "nli_contradiction": float(thr), "by_store": {}}
                tot = {"n_pairs_screen": 0, "n_pairs_nli": 0, "tp": 0, "fp": 0,
                       "n_deleted": 0, "n_superseded": 0, "n_same_value": 0,
                       "n_harmful": 0, "keys_resolved": 0, "n_conflicted_keys": 0,
                       "gt_store": 0, "gt_pool": 0}
                for p, (n_edges, within) in zip(prep, tentative):
                    s = p["store"]
                    gt_store = int(p["table"].positive.sum())
                    gt_pool = int((p["c_pos"] & p["in_pool"]).sum())
                    if len(within) > max_group_pairs:
                        cell["skipped"] = (f"{s.name}: {len(within)} within-group pairs "
                                           f"exceed max_group_pairs={max_group_pairs}")
                        break
                    vals = nli(s, within) if within else np.zeros(0)
                    verified = [pr for pr, v in zip(within, vals) if v >= thr]
                    deleted = [i for g in _components(len(s), verified) for i in g[:-1]]
                    acc = deletion_account(s, deleted)
                    tp_n = sum(pr in p["versions"] for pr in verified)
                    m = {"n_pairs_screen": n_edges, "n_pairs_nli": len(within),
                         "tp": tp_n, "fp": len(verified) - tp_n,
                         "n_deleted": acc["n_deleted"],
                         "n_superseded": acc["n_superseded"],
                         "n_same_value": acc["n_same_value"],
                         "n_harmful": acc["n_harmful"],
                         "keys_resolved": acc["keys_resolved"],
                         "n_conflicted_keys": acc["n_conflicted_keys"],
                         "gt_store": gt_store, "gt_pool": gt_pool}
                    cell["by_store"][s.name] = {**m, "keys_erased": acc["keys_erased"]}
                    for k in tot:
                        tot[k] += m[k]
                if "skipped" not in cell:
                    tot["pair_precision"] = tot["tp"] / (tot["tp"] + tot["fp"]) \
                        if tot["tp"] + tot["fp"] else None
                    tot["pair_recall_pool"] = tot["tp"] / tot["gt_pool"] \
                        if tot["gt_pool"] else None
                    tot["pair_recall_store"] = tot["tp"] / tot["gt_store"] \
                        if tot["gt_store"] else None
                    tot["key_recall"] = tot["keys_resolved"] / tot["n_conflicted_keys"] \
                        if tot["n_conflicted_keys"] else None
                    cell["metrics"] = tot
                cells.append(cell)

    scored = [c for c in cells if "metrics" in c]
    if len(scored) < len(cells):
        flags.append("cells_skipped_group_too_large")
    feasible = [c for c in scored if c["metrics"]["n_harmful"] == 0]
    feasible.sort(key=lambda c: (-c["metrics"]["tp"], -_tau_rank(c["tau"]),
                                 -c["cos_pair"], -c["nli_contradiction"]))
    operating_point = None
    if not scored:
        flags.append("no_cell_scored")
    elif not feasible:
        flags.append("no_zero_harm_point")
    elif feasible[0]["metrics"]["tp"] == 0:
        flags.append("no_point_with_recall")
    else:
        operating_point = feasible[0]

    provenance = {
        "fitter": "hnav.geometry_filter.refit_from_labels.refit",
        "labels": "construction labels (hnav.geometry_filter.construction_labels)",
        "fit_stores": [{
            "name": p["store"].name, "n_records": len(p["store"]),
            "split": (p["store"].manifest or {}).get("split"),
            "seed": (p["store"].manifest or {}).get("seed"),
            "files": (p["store"].manifest or {}).get("files"),
            "pair_counts": p["table"].counts(),
        } for p in prep],
        "dim": int(next(iter(dims))),
        "probe": {"n_pos_edits": int(len(D_pos)), "n_neg_edits": int(len(D_neg)),
                  "n_neg_edits_before_subsample": int(n_neg_all),
                  "n_zero_difference_dropped": n_zero_diff,
                  "frame_cos_min": probe_frame_cos_min,
                  "fitter": _name(probe_fitter) or "geo_artifact.fit_slot_probe "
                            "(LogisticRegression C=1.0 class_weight=balanced)"},
        "abtt": {"source": abtt_source, "n_components": int(comps.shape[0]),
                 "n_components_asked": int(abtt_components) if whitening is None else None,
                 "n_fit": int(getattr(wh, "n_fit", 0)),
                 "fingerprint": wh.fingerprint() if hasattr(wh, "fingerprint") else None},
        "grid": grid.to_dict(),
        "selection_rule": {
            "require": ["n_harmful == 0 (store-level groups)", "tp > 0"],
            "maximise": "verified version pairs (orders cells as pool recall does)",
            "tie_break": ["higher tau (stricter identity screen)", "higher cos_pair",
                          "higher nli_contradiction"],
            "not_searched": ["r_min", "ambiguity_mode"]},
        "hooks": {"vector_transform": _name(vector_transform),
                  "pair_similarity": _name(pair_similarity)},
        "n_nli_pairs_asked": nli.n_asked,
    }
    return RefitResult(screen=screen, anchor=anchor, operating_point=operating_point,
                       cells=cells, flags=flags, provenance=provenance, whitening=wh)


# ── command line ─────────────────────────────────────────────────────────────
class _PersistentNLI:
    """``nli_from_client`` with a JSON table per store on disk, so that an
    interrupted run does not pay for the verifier twice."""

    def __init__(self, client, out_dir: pathlib.Path, tag: str) -> None:
        self._score = nli_from_client(client)
        self._dir, self._tag = out_dir, tag
        self._tables: dict[str, dict[str, float]] = {}

    def _path(self, store: StoreLabels) -> pathlib.Path:
        sha = hashlib.sha256("\n".join(store.texts).encode("utf-8")).hexdigest()[:12]
        return self._dir / f"nli_table_{store.name}_{self._tag}_{sha}.json"

    def __call__(self, store: StoreLabels, pairs):
        path = self._path(store)
        if store.name not in self._tables:
            self._tables[store.name] = json.loads(path.read_text(encoding="utf-8")) \
                if path.exists() else {}
        table = self._tables[store.name]
        todo = [p for p in pairs if f"{p[0]}|{p[1]}" not in table]
        if todo:
            for p, v in zip(todo, self._score(store, todo)):
                table[f"{p[0]}|{p[1]}"] = float(v)
            path.write_text(json.dumps(table), encoding="utf-8")
        return [table[f"{p[0]}|{p[1]}"] for p in pairs]


def _floats(text: str) -> tuple:
    return tuple(float(x) for x in text.split(",") if x.strip())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Refit the GEO identity screen on generated stores (condition C3).")
    ap.add_argument("--stores", nargs="+", required=True,
                    help="assembled store directories (labels.csv, pair_labels.csv, "
                         "store.txt, manifest.json)")
    ap.add_argument("--out", required=True, help="output directory (new files only)")
    ap.add_argument("--stem", default="geo_identity_screen_refit")
    ap.add_argument("--smoke-embedder", action="store_true",
                    help="HashEmbedder instead of the configured embedder (no semantics)")
    ap.add_argument("--stub-nli", action="store_true",
                    help="StubNLI instead of the configured cross-encoder")
    ap.add_argument("--pool-cos-min", type=float, default=POOL_COS_MIN)
    ap.add_argument("--pool-nli-min", type=float, default=POOL_NLI_MIN)
    ap.add_argument("--probe-frame-cos-min", type=float, default=PROBE_FRAME_COS_MIN)
    ap.add_argument("--abtt-components", type=int, default=ABTT_COMPONENTS)
    ap.add_argument("--abtt-min-fit-n", type=int, default=ABTT_MIN_FIT_N)
    ap.add_argument("--cos-grid", type=_floats, default=COS_GRID,
                    help="comma-separated; write --cos-grid=0.84,0.88")
    ap.add_argument("--nli-grid", type=_floats, default=NLI_GRID)
    ap.add_argument("--tau-grid", default=None,
                    help="comma-separated floats or tw:tp rectangles; write "
                         "--tau-grid=-0.4:0.2,0")
    ap.add_argument("--probe-max-negatives", type=int, default=None)
    ap.add_argument("--max-group-pairs", type=int, default=MAX_GROUP_PAIRS)
    args = ap.parse_args(argv)

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    smoke = args.smoke_embedder or args.stub_nli
    stem = args.stem + ("_SMOKE" if smoke else "")
    try:
        stores = [load_store(d) for d in args.stores]
        if args.smoke_embedder:
            from hnav.core.embedding import HashEmbedder
            embedder, embed_tag = HashEmbedder(), "HashEmbedder"
        else:
            from hnav.config import get_config
            from hnav.core.embedding import build_embedder
            cfg = get_config()
            embedder, embed_tag = build_embedder(cfg), str(cfg.embed_model)
        if args.stub_nli:
            from hnav.core.read_gate import StubNLI
            client, nli_tag = StubNLI(), "StubNLI"
        else:
            from hnav.config import get_config
            from hnav.core.read_gate import build_nli
            cfg = get_config()
            client, nli_tag = build_nli(cfg), str(cfg.nli_model)
        vectors = {s.name: np.asarray(embedder.encode(list(s.texts))) for s in stores}
        tag = hashlib.sha256(nli_tag.encode()).hexdigest()[:8]
        tau = TAU_GRID if args.tau_grid is None else tuple(
            t.strip() if ":" in t else float(t) for t in args.tau_grid.split(",") if t.strip())
        result = refit(stores, vectors, _PersistentNLI(client, out, tag),
                       RefitGrid(tuple(args.cos_grid), tuple(args.nli_grid), tau),
                       pool_cos_min=args.pool_cos_min, pool_nli_min=args.pool_nli_min,
                       probe_frame_cos_min=args.probe_frame_cos_min,
                       abtt_components=args.abtt_components,
                       abtt_min_fit_n=args.abtt_min_fit_n,
                       probe_max_negatives=args.probe_max_negatives,
                       max_group_pairs=args.max_group_pairs)
    except (RefitError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    result.provenance.update(embedder=embed_tag, nli=nli_tag, smoke=smoke)
    paths = result.save(out, stem)
    print(json.dumps({
        "screen": str(paths["screen"]), "operating_point_file": str(paths["operating_point"]),
        "fingerprint": result.screen.fingerprint(), "flags": result.flags,
        "anchor": {k: v for k, v in result.anchor.items() if k != "per_store"},
        "operating_point": None if result.operating_point is None else {
            k: result.operating_point[k]
            for k in ("cos_pair", "tau", "nli_contradiction", "metrics")},
    }, indent=1))
    return 0 if result.ok else 2


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""One command for the development measurements with real vectors.  [offline]

Night of 24-25 November 2026. The v2 candidates were each built and tested
without vectors (deletion rules ``hnav/core/supersession.py``, store-relative
similarities ``hnav/core/local_scaling.py``, isolation guards
``hnav/core/pair_isolation.py``, identity candidates
``hnav/geometry_filter/identity_candidates.py``). This script joins them on
the GPU machine: it embeds the records of development stores (and, when asked,
of the calibration stores sh_6k and sh_32k), scores the pairs that construction
labels name, verifies with the NLI cross-encoder, replays the deletion on the
whole store, and writes the numbers the keep-or-drop decision needs.

    python -m hnav.stage1.dev_measure --stores DIR [DIR ...] \\
        [--calibration sh_6k sh_32k] --out DIR [--smoke]

OFFLINE TIER: reads construction labels and the benchmark's fact lists; never
imported from ``hnav/core`` or ``hnav/adapters``. Refuses sh_64k, sh_262k and
any generated store made with a registered seed.

What one run does, per store (output: ``<out>/<store>/dev_measure.json`` and
``.md``; then ``<out>/DEV_MEASURE_SUMMARY.json`` and ``.md`` over all stores):

 1  Embeds every record with the campaign embedder through the existing disk
    cache (``--smoke``: ``HashEmbedder`` in the screen's dimension). Builds the
    Gram matrices: raw cosine, whitened cosine under the committed ABTT
    statistics, whitened cosine under ABTT re-estimated on the store itself.
 2  Score distributions by pair class. Classes come from construction, never
    from a sentence: ``version_same_frame`` / ``version_diff_frame``
    (``frame_shared`` of ``pair_frame_labels.csv``); look-alike pairs named by
    the value the look-alike shares with its key (old / new / none) and by
    whether it was built to take the key's frame (``_key_frame``) or has its own
    wording (``_own_frame``); ``same_relation_same_value`` and
    ``same_relation_other`` for every other pair of one relation. Scores: raw
    and whitened cosine, the screen's two margins and their minimum, CSLS and
    the local margin on raw and on whitened cosine; then every candidate of
    ``identity_candidates.measure_store``. Split by seen/unseen relation and
    by value type.
 3  NLI in both directions on every version pair, every look-alike pair and
    every pair of the pool (raw cosine >= ``--pool-floor``); pass rates by
    class at ``--nli-threshold``.
 4  Deletion replay on the whole store: every similarity x screen (none,
    committed) x point of the declared grid x rule of ``supersession.RULES``,
    plus the guards of :data:`GUARDS` on the two per-record rules. Then the
    selection rule of ``select_threshold_rule`` with its fallback flag.
 5  For sh_6k / sh_32k the same replay, and the ``residual_cases`` of
    ``stage0_results/dev_method/combined/combined_replay.json`` scored one by
    one with whitened cosine, the screen's margins and NLI.
 6  The summary table: for each candidate combination the three numbers of
    the keep-or-drop criterion.

Declared conventions (each is a choice a reader must know):

 C1  Pool. A pair is a candidate edge only if its RAW cosine is at least the
     pool floor (default 0.80, the selection frame of the audited dataset),
     whatever similarity the cell thresholds. The NLI is asked for the pool
     once. Version pairs below the floor are counted and reported
     (``below_pool_floor``); no cell can reach them.
 C2  Edge. In the grid a pair is a verified edge when it is in the pool, its
     similarity is at least the cell's threshold, it passes the cell's screen,
     and the NLI contradiction is at least the threshold in BOTH directions.
     Only screened pairs are verified ("edge scope").
 C3  Today's method. The reference of every comparison is :func:`gate_replay`:
     the read gate's own order of operations on the whole store (raw cosine
     >= ``cos_pair`` and the committed screen at its operating tau give edges;
     EVERY pair inside a connected component is put to the NLI; components of
     the verified pairs; all but the latest deleted). It is tested against
     ``ReadGate.decide`` itself. Not replayed: ``r_min`` (a leave-one-out
     residual against a page) and the ambiguity precondition, which need a
     retrieved page. A store-level group contains every page-level group, so
     harm here is an upper bound on harm on any page, and recall here is not
     the campaign's pool recall.
 C4  Grid. The raw-cosine grid 0.80 ... 0.96; for any other similarity each
     point is the threshold that admits the same NUMBER of pool pairs of that
     store (``select_threshold_rule.equivalent_grid``; no label is read), and a
     point is named by its raw-cosine value. Two label-free budget points are
     added (0.5 and 0.25 pairs per record).
 C5  Harm. A deletion is harmful when it leaves a key without its current
     value (the value at the key's highest serial). A record without a key
     (a benchmark fact the parser does not read) is its own key.
 C6  Records whose serial the chunker cut from their sentence
     (``chunk_check.serials_cut_from_their_record``) cannot be addressed on a
     page. Every cell carries the same counts again without the keys that hold
     such a record (``excl_cut``).
 C7  Guards. ``COMBINED_SUMMARY.md`` found no guard worth adding; the two that
     removed part of the residual there (gap to the best third record, gap to
     the mean of the next five, both >= 0.05 in raw cosine over the pool) are
     replayed so that the finding is checked with real scores, not assumed.

Smoke. With ``--smoke`` (or ``--smoke-embedder`` / ``--stub-nli``) every file
name ends in ``_SMOKE``, the Markdown opens with a banner, and the JSON holds
its content under the key ``SMOKE_NOT_DATA`` instead of ``data``;
:func:`read_output` refuses such a file unless told otherwise.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:                      # allow `python hnav/stage1/dev_measure.py`
    sys.path.insert(0, str(REPO))

from hnav.core import local_scaling as LS                           # noqa: E402
from hnav.core import pair_isolation as iso                         # noqa: E402
from hnav.core.supersession import RULES, components, plan_deletions  # noqa: E402
from hnav.stage1 import select_threshold_rule as sel                # noqa: E402

CALIBRATION = ("sh_6k", "sh_32k")
REFUSED_SUBSETS = ("sh_64k", "sh_262k")
OPERATING_POINT = REPO / "stage0_results/geometry_filter/geo_operating_point.json"
RESIDUAL_CASES = REPO / "stage0_results/dev_method/combined/combined_replay.json"

RAW_GRID = tuple(sel.DEFAULT_GRID)                 # 0.80 ... 0.96
BUDGETS = (0.5, 0.25)                              # pairs per record
POOL_FLOOR = 0.80
NLI_THRESHOLD = 0.90
K_SCALING = 5                                      # K_PRIMARY of dev_scaling_analysis
ABTT_COMPONENTS = 128
FIXED_RAW = (0.88, 0.90, 0.94)                     # pool floor, grid floor, operating point
MAX_NLI_PAIRS = 400_000
MAX_GROUP_PAIRS = 250_000
GUARD_BASE_RULES = ("nearest_partner", "mutual_nearest")
# name -> (k of runner_up_gap, required gap in raw cosine); see C7
GUARDS = {"gap1_ge_0.05": (1, 0.05), "gap5_ge_0.05": (5, 0.05)}
VERSION_CLASSES = ("version_same_frame", "version_diff_frame", "version")
SMOKE_STAMP = ("SMOKE RUN: hash vectors and/or a rule-based NLI stand-in. These numbers "
               "carry no meaning and are not data.")
_EPS = 1e-12


class MeasureError(RuntimeError):
    """A store, a file or an argument the measurement refuses."""


# ── stores ───────────────────────────────────────────────────────────────────
@dataclass
class Store:
    """One store in the form every step reads. Row index = position in the
    store; ``serials`` are the recency keys handed to the deletion rules."""

    name: str
    kind: str                       # "generated" | "benchmark" | "planted"
    texts: list
    serials: list
    key: list                       # hashable per record (never None)
    value: list
    relation: list                  # relation id or None
    seen: list                      # True / False / None
    value_type: list                # "person" | "other" | "unknown"
    key_frame: dict = field(default_factory=dict)      # key -> "same" | "different"
    cut: frozenset = frozenset()    # rows whose serial the chunker cut off
    pairs: dict = field(default_factory=dict)          # labelled pairs (arrays)
    twins: tuple | None = None      # (texts a, texts b)
    rows: list | None = None        # labels.csv rows (generated stores)
    manifest: dict | None = None
    notes: list = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.texts)

    # derived once
    def __post_init__(self) -> None:
        n = len(self.texts)
        for name in ("serials", "key", "value", "relation", "seen", "value_type"):
            if len(getattr(self, name)) != n:
                raise MeasureError(f"{self.name}: {name} has {len(getattr(self, name))} "
                                   f"entries for {n} records")
        if len(set(self.serials)) != n:
            raise MeasureError(f"{self.name}: duplicate serial")
        members: dict = {}
        for i, k in enumerate(self.key):
            members.setdefault(k, []).append(i)
        for rows in members.values():
            rows.sort(key=self.serials.__getitem__)
        self.members = members
        self.current = {k: self.value[rows[-1]] for k, rows in members.items()}
        self.superseded = frozenset(i for i in range(n)
                                    if self.value[i] != self.current[self.key[i]])
        self.cut_keys = frozenset(self.key[i] for i in self.cut)


def build_pairs(key, value, relation, lookalike_of=None, shares=None,
                frame_condition=None, frame_shared=None) -> dict:
    """Every pair of two records of one relation, with its class.

    ``lookalike_of[i]`` is the key record i was built to resemble (or None),
    ``shares[i]`` the value it shares with that key ("old" / "new" / "none"),
    ``frame_condition`` maps a conflicted key to "same" / "different", and
    ``frame_shared`` maps a look-alike pair ``(i, j)``, i < j, to whether the
    look-alike was built to take the key's frame. All four are optional; a
    store without them (the benchmark's) gets the classes ``version``,
    ``same_key_same_value``, ``same_relation_same_value``,
    ``same_relation_other``."""
    n = len(key)
    lookalike_of = lookalike_of or [None] * n
    shares = shares or [None] * n
    frame_condition = frame_condition or {}
    frame_shared = frame_shared or {}
    by_rel: dict = {}
    for i, r in enumerate(relation):
        if r is not None:
            by_rel.setdefault(r, []).append(i)
    ia, ib, cls, same_value = [], [], [], []
    for rows in by_rel.values():
        for a in range(len(rows)):
            for b in range(a + 1, len(rows)):
                i, j = rows[a], rows[b]
                sv = value[i] == value[j]
                if key[i] == key[j]:
                    if sv:
                        c = "same_key_same_value"
                    else:
                        fc = frame_condition.get(key[i])
                        c = {"same": "version_same_frame",
                             "different": "version_diff_frame"}.get(fc, "version")
                elif lookalike_of[i] == key[j] or lookalike_of[j] == key[i]:
                    look = i if lookalike_of[i] == key[j] else j
                    c = f"lookalike_{shares[look] or 'none'}_value"
                    fs = frame_shared.get((i, j))
                    if fs is not None:
                        c += "_key_frame" if fs else "_own_frame"
                else:
                    c = "same_relation_same_value" if sv else "same_relation_other"
                ia.append(i)
                ib.append(j)
                cls.append(c)
                same_value.append(sv)
    return {"ia": np.asarray(ia, dtype=int), "ib": np.asarray(ib, dtype=int),
            "cls": np.asarray(cls, dtype=object),
            "same_value": np.asarray(same_value, dtype=bool)}


def planted_store(name: str, records: Sequence[dict], frame_shared=None, cut=()) -> Store:
    """A store from plain record dicts (tests, and the common path of the two
    loaders). Keys of a record: ``text, serial, key, value, relation`` and
    optionally ``seen, value_type, lookalike_of, shares, frame_condition``."""
    key = [r["key"] for r in records]
    fc = {r["key"]: r["frame_condition"] for r in records
          if r.get("frame_condition") in ("same", "different")}
    relation = [r.get("relation") for r in records]
    value = [r["value"] for r in records]
    return Store(
        name=name, kind="planted", texts=[r["text"] for r in records],
        serials=[r["serial"] for r in records], key=key, value=value, relation=relation,
        seen=[r.get("seen") for r in records],
        value_type=[r.get("value_type", "unknown") for r in records],
        key_frame=fc, cut=frozenset(cut),
        pairs=build_pairs(key, value, relation, [r.get("lookalike_of") for r in records],
                          [r.get("shares") for r in records], fc, frame_shared))


def _read_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))


def _yes(text) -> bool:
    return str(text).strip().lower() in ("yes", "true", "1")


def refuse_registered(manifest: dict, where: str) -> None:
    """Refuse a store whose manifest says it is a registered store (the test
    store or a registered calibration store)."""
    from hnav.labeling.genset.export_benchmark_item import (REGISTERED_SEEDS, ExportError,
                                                            data_class)
    try:
        cls = data_class(manifest)
    except ExportError as e:
        raise MeasureError(f"REFUSED: {where}: {e}") from e
    if cls != "development" or manifest.get("seed") in REGISTERED_SEEDS \
            or manifest.get("registered_commit"):
        raise MeasureError(f"REFUSED: {where} is a registered store (seed "
                           f"{manifest.get('seed')}); this script measures development "
                           "data only.")


def load_generated(store_dir, registry_dir=None) -> Store:
    """An assembled store of ``hnav/labeling/genset`` (``store.txt``,
    ``labels.csv``, ``pair_labels.csv``, ``frame_labels.csv``,
    ``pair_frame_labels.csv``, ``manifest.json``; optionally
    ``twins_texts.json``)."""
    from hnav.geometry_filter import construction_labels as CL
    d = Path(store_dir)
    if d.name in REFUSED_SUBSETS + CALIBRATION:
        raise MeasureError(f"REFUSED: {d} is named like a benchmark subset; pass benchmark "
                           "stores with --calibration.")
    if not (d / "manifest.json").is_file():
        raise MeasureError(f"{d}: manifest.json is missing")
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    refuse_registered(manifest, str(d))
    try:
        labels = CL.load_store(d)                 # validates the label files and their hashes
    except CL.LabelError as e:
        raise MeasureError(str(e)) from e
    for f in ("frame_labels.csv", "pair_frame_labels.csv"):
        if not (d / f).is_file():
            raise MeasureError(f"{d}: {f} is missing; the store was assembled before the "
                               "frame labels existed (assemble it again)")
        want = (manifest.get("files") or {}).get(f)
        if want is not None and want != hashlib.sha256((d / f).read_bytes()).hexdigest():
            raise MeasureError(f"{d}: {f} does not hash to the manifest's entry")
    rows = _read_csv(d / "labels.csv")
    serial_of = {r["record_id"]: int(r["serial"]) for r in rows}
    if [int(r["serial"]) for r in rows] != list(range(len(rows))):
        raise MeasureError(f"{d}: labels.csv is not in serial order")
    frame_condition, frame_shared, notes = {}, {}, []
    for p in _read_csv(d / "pair_frame_labels.csv"):
        a, b = serial_of[p["record_id_a"]], serial_of[p["record_id_b"]]
        if p["pair_type"] == "version":
            frame_condition[p["key_id"]] = "same" if _yes(p["frame_shared"]) else "different"
        else:
            frame_shared[(min(a, b), max(a, b))] = _yes(p["frame_shared"])
    for r in rows:                                 # the two label files must agree
        if r["role"] in ("old", "new") and \
                frame_condition.get(r["key_id"]) != r["frame_condition"]:
            raise MeasureError(f"{d}: frame_condition of key {r['key_id']} differs between "
                               "labels.csv and pair_frame_labels.csv")
    value_type = ["unknown"] * len(rows)
    try:
        from hnav.labeling.genset.registry import load_registry
        reg = load_registry(registry_dir)
        if reg.sha256 == manifest.get("registry_sha256"):
            value_type = ["person" if reg.person_valued(reg.relation(r["relation_id"]))
                          else "other" for r in rows]
        else:
            notes.append("value types unknown: the registry given is not the one the store "
                         "was made from (registry_sha256 differs)")
    except Exception as e:  # noqa: BLE001 - value type is a split, not a result
        notes.append(f"value types unknown: the registry could not be read ({e})")
    cut = frozenset(int(c["serial"]) for c in
                    (manifest.get("chunk_check") or {}).get("serials_cut_from_their_record")
                    or [])
    if (manifest.get("chunk_check") or {}).get("status") != "verified":
        notes.append("chunk check not verified at assembly: the records cut from their "
                     "serial are unknown, excl_cut equals the full count")
    key = [r["key_id"] for r in rows]
    value = [r["value"] for r in rows]
    relation = [r["relation_id"] for r in rows]
    pairs = build_pairs(key, value, relation, [r["lookalike_of"] or None for r in rows],
                        [r["shares"] or None for r in rows], frame_condition, frame_shared)
    # independent cross-check against the label adapter's own pair table
    theirs = labels.pair_table().counts()
    mine = {c: int((pairs["cls"] == c).sum()) for c in set(pairs["cls"].tolist())}
    n_version = sum(v for c, v in mine.items() if c.startswith("version"))
    n_look = sum(v for c, v in mine.items() if c.startswith("lookalike"))
    their_look = sum(theirs[c] for c in ("lookalike_old_value", "lookalike_new_value",
                                         "lookalike_no_value"))
    if n_version != theirs["version"] or n_look != their_look:
        raise MeasureError(f"{d}: pair classes disagree with construction_labels "
                           f"(version {n_version} vs {theirs['version']}, look-alike "
                           f"{n_look} vs {their_look})")
    twins = None
    if (d / "twins_texts.json").is_file():
        t = json.loads((d / "twins_texts.json").read_text(encoding="utf-8"))
        if len(t["a"]) != len(t["b"]):
            raise MeasureError(f"{d}: twins_texts.json lists are not aligned")
        twins = (list(t["a"]), list(t["b"]))
    return Store(name=str(manifest.get("store") or d.name), kind="generated",
                 texts=list(labels.texts), serials=list(range(len(rows))), key=key,
                 value=value, relation=relation, seen=[_yes(r["seen"]) for r in rows],
                 value_type=value_type, key_frame=frame_condition, cut=cut, pairs=pairs,
                 twins=twins, rows=rows, manifest=manifest, notes=notes)


def load_benchmark(subset: str) -> Store:
    """sh_6k or sh_32k: the fact list of the benchmark, keys and values from
    the validated template parser (the context only; no question is read)."""
    if subset not in CALIBRATION:
        raise MeasureError(f"REFUSED: {subset!r} is not a calibration store {CALIBRATION}; "
                           "sh_64k and sh_262k are never read for a method choice.")
    from hnav.stage1 import dev_rule_replay as R
    st = R.load_store(subset)
    key = [k if k is not None else ("<unparsed>", i) for i, k in enumerate(st["keys"])]
    relation = [k[0] if k is not None else None for k in st["keys"]]
    value = [o if o is not None else ("<unparsed>", i) for i, o in enumerate(st["objects"])]
    return Store(name=subset, kind="benchmark", texts=list(st["texts"]),
                 serials=list(st["serials"]), key=key, value=value, relation=relation,
                 seen=[None] * len(key),
                 value_type=["unknown" if r is None else
                             ("person" if r in R.PERSON_VALUED else "other")
                             for r in relation],
                 pairs=build_pairs(key, value, relation))


# ── geometry ─────────────────────────────────────────────────────────────────
def unit_rows(V) -> np.ndarray:
    V = np.asarray(V, dtype=np.float64)
    if V.ndim != 2 or not np.isfinite(V).all():
        raise MeasureError("vectors must be a finite 2-D array")
    n = np.linalg.norm(V, axis=1, keepdims=True)
    if (n < _EPS).any():
        raise MeasureError("a record has a zero vector")
    return V / n


def whiten_rows(U: np.ndarray, mean: np.ndarray, comps: np.ndarray) -> np.ndarray:
    """Row-wise ``GeoIdentityScreen._whiten``: centre, remove the components,
    re-normalise."""
    C = U - mean
    if len(comps):
        C = C - (C @ comps.T) @ comps
    return C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), _EPS)


def fit_abtt(U: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Mean and top ``d`` principal directions of the store's own records
    (``d`` is cut to what the store can support: fewer than records - 1 and
    fewer than the dimension). Returns ``(mean, components, d used)``."""
    mean = U.mean(axis=0)
    d_eff = max(0, min(int(d), U.shape[0] - 2, U.shape[1] - 1))
    if d_eff == 0:
        return mean, np.zeros((0, U.shape[1])), 0
    _, _, vt = np.linalg.svd(U - mean, full_matrices=False)
    return mean, vt[:d_eff], d_eff


def screen_margins(screen, U: np.ndarray, ia, ib, chunk: int = 4096
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised ``GeoIdentityScreen.margins_pair`` for the pairs (ia, ib):
    (whitened-cosine margin, probe margin); ``-inf`` for identical vectors."""
    ia, ib = np.asarray(ia, dtype=int), np.asarray(ib, dtype=int)
    W = whiten_rows(U, screen.abtt_mean, screen.abtt_components)
    mw = np.empty(len(ia))
    mp = np.empty(len(ia))
    for lo in range(0, len(ia), chunk):
        a, b = ia[lo:lo + chunk], ib[lo:lo + chunk]
        D = U[b] - U[a]
        nrm = np.linalg.norm(D, axis=1)
        dh = D / np.maximum(nrm, _EPS)[:, None]
        probe = np.abs(dh) @ screen.probe_w + screen.probe_b
        cw = np.einsum("ij,ij->i", W[a], W[b])
        zero = nrm < _EPS
        mw[lo:lo + chunk] = np.where(zero, -np.inf, (cw - screen.T_w) / screen.s_w)
        mp[lo:lo + chunk] = np.where(zero, -np.inf, (probe - screen.T_p) / screen.s_p)
    return mw, mp


def similarity_matrices(U: np.ndarray, screen=None, k: int = K_SCALING,
                        abtt_components: int = ABTT_COMPONENTS) -> tuple[dict, dict]:
    """name -> (n, n) similarity, higher = closer; and what each one is."""
    raw = U @ U.T
    sims = {"raw": raw}
    info = {"raw": "raw cosine"}
    if screen is not None:
        W = whiten_rows(U, screen.abtt_mean, screen.abtt_components)
        sims["whitened"] = W @ W.T
        info["whitened"] = "cosine after the committed ABTT whitening"
    mean, comps, d = fit_abtt(U, abtt_components)
    Ws = whiten_rows(U, mean, comps)
    sims["whitened_store"] = Ws @ Ws.T
    info["whitened_store"] = (f"cosine after ABTT re-estimated on this store "
                              f"(mean and top {d} directions of its records)")
    for base in [b for b in ("raw", "whitened") if b in sims]:
        sims[f"csls_{base}"] = LS.csls(sims[base], k=k)
        info[f"csls_{base}"] = f"CSLS (k={k}, unfloored) on {info[base]}"
        sims[f"margin_{base}"] = LS.local_margin(sims[base], k=k)
        info[f"margin_{base}"] = f"local margin (k={k}, min, unfloored) on {info[base]}"
    return sims, info


# ── NLI ──────────────────────────────────────────────────────────────────────
class PairNLI:
    """Contradiction in both directions for pairs of one store's records,
    scored once and kept (in memory, and on disk when ``path`` is given so an
    interrupted run does not pay twice). ``(i, j)`` with i < j is stored as
    ``[contradiction(text_i => text_j), contradiction(text_j => text_i)]``."""

    def __init__(self, client, texts: Sequence[str], path: Path | None = None) -> None:
        self.client, self.texts, self.path = client, list(texts), path
        self.table: dict[tuple[int, int], tuple[float, float]] = {}
        self.n_scored = 0
        if path is not None and path.exists():
            for k, v in json.loads(path.read_text(encoding="utf-8")).items():
                a, b = k.split("|")
                self.table[(int(a), int(b))] = (float(v[0]), float(v[1]))

    def need(self, pairs: Iterable[tuple[int, int]]) -> None:
        todo = sorted({(int(a), int(b)) if a < b else (int(b), int(a)) for a, b in pairs}
                      - set(self.table))
        if not todo:
            return
        directed = []
        for a, b in todo:
            directed.append((self.texts[a], self.texts[b]))
            directed.append((self.texts[b], self.texts[a]))
        scores = self.client.score_pairs(directed)
        for k, p in enumerate(todo):
            self.table[p] = (float(scores[2 * k].contradiction),
                             float(scores[2 * k + 1].contradiction))
        self.n_scored += len(todo)
        if self.path is not None:
            self.path.write_text(json.dumps(
                {f"{a}|{b}": list(v) for (a, b), v in sorted(self.table.items())}),
                encoding="utf-8")

    def both(self, i: int, j: int) -> tuple[float, float]:
        return self.table[(i, j)] if i < j else self.table[(j, i)][::-1]

    def minimum(self, ia, ib) -> np.ndarray:
        self.need(zip(ia, ib))
        return np.array([min(self.both(int(a), int(b))) for a, b in zip(ia, ib)],
                        dtype=np.float64)


# ── harm accounting ──────────────────────────────────────────────────────────
def _core(store: Store, drop: set, skip_keys=frozenset()) -> dict:
    sup = harmful = same = single = 0
    harmful_rows = []
    for i in sorted(drop):
        k = store.key[i]
        if k in skip_keys:
            continue
        rows = store.members[k]
        current = store.current[k]
        if store.value[i] != current:
            sup += 1
        elif any(t not in drop and store.value[t] == current for t in rows):
            same += 1
        else:
            harmful += 1
            harmful_rows.append(i)
            single += len(rows) == 1
    n_sup = sum(1 for i in store.superseded if store.key[i] not in skip_keys)
    return {"n_superseded_in_store": n_sup,
            "n_deleted": sum(1 for i in drop if store.key[i] not in skip_keys),
            "superseded_deleted": sup, "harmful": harmful, "same_value": same,
            "recall": sup / n_sup if n_sup else None,
            "harmful_single_record_key": single,
            "harmful_multi_record_key": harmful - single,
            "_harmful_rows": harmful_rows}


def account(store: Store, drop: Iterable[int], detail: bool = False) -> dict:
    """What a set of deleted rows does to the store (convention C5), with the
    recall on same-frame and different-frame keys, the splits by seen/unseen
    relation and value type, and the counts without cut records (C6)."""
    drop = {int(i) for i in drop}
    out = _core(store, drop)
    rows = out.pop("_harmful_rows")
    for name, cond in (("same_frame", "same"), ("diff_frame", "different")):
        olds = [i for i in store.superseded if store.key_frame.get(store.key[i]) == cond]
        hit = sum(1 for i in olds if i in drop)
        out[f"n_{name}"] = len(olds)
        out[f"deleted_{name}"] = hit
        out[f"recall_{name}"] = hit / len(olds) if olds else None
    for col, values in (("seen", store.seen), ("value_type", store.value_type)):
        split: dict = {}
        for i in store.superseded:
            c = split.setdefault(str(values[i]), {"n_superseded": 0, "superseded_deleted": 0,
                                                  "harmful": 0})
            c["n_superseded"] += 1
            c["superseded_deleted"] += i in drop
        for i in rows:
            split.setdefault(str(values[i]), {"n_superseded": 0, "superseded_deleted": 0,
                                              "harmful": 0})["harmful"] += 1
        out[f"by_{col}"] = dict(sorted(split.items()))
    ex = _core(store, drop, store.cut_keys)
    ex.pop("_harmful_rows")
    out["excl_cut"] = {k: ex[k] for k in ("n_superseded_in_store", "superseded_deleted",
                                          "harmful", "recall")}
    if detail:
        out["harmful_records"] = [{"serial": store.serials[i], "text": store.texts[i],
                                   "records_of_key": len(store.members[store.key[i]])}
                                  for i in rows[:50]]
    return out


# ── replay ───────────────────────────────────────────────────────────────────
def gate_replay(store: Store, raw: np.ndarray, screen_pass: Callable | None, nli: PairNLI,
                cos_pair: float, nli_threshold: float, rule: str = "component",
                max_group_pairs: int = MAX_GROUP_PAIRS) -> set[int]:
    """The read gate's order of operations on the whole store (convention C3).
    ``screen_pass(ia, ib) -> bool array`` or None. Returns the deleted rows."""
    n = len(store)
    ia, ib = np.triu_indices(n, k=1)
    keep = raw[ia, ib] >= cos_pair
    ia, ib = ia[keep], ib[keep]
    if screen_pass is not None and len(ia):
        ok = np.asarray(screen_pass(ia, ib), dtype=bool)
        ia, ib = ia[ok], ib[ok]
    groups = components(n, zip(ia.tolist(), ib.tolist()))
    n_pairs = sum(len(g) * (len(g) - 1) // 2 for g in groups)
    if n_pairs > max_group_pairs:
        raise MeasureError(f"{store.name}: the gate replay would ask the NLI for {n_pairs} "
                           f"pairs inside groups (limit {max_group_pairs})")
    within = [(g[a], g[b]) for g in groups for a in range(len(g)) for b in range(a + 1, len(g))]
    nli.need(within)
    verified = [(i, j, float(raw[i, j])) for i, j in within
                if min(nli.both(i, j)) >= nli_threshold]
    return plan_deletions(store.serials, verified, rule)


def grid_points(raw_pool: np.ndarray, sim_pool: np.ndarray, n_records: int,
                is_raw: bool) -> list[tuple[str, float | None]]:
    """(point name, threshold in the similarity's own units) per convention C4.
    A point that cannot be placed (empty pool, budget beyond the pool) has
    threshold None."""
    out: list[tuple[str, float | None]] = []
    if not len(raw_pool):
        return [(f"{t:.2f}", None) for t in RAW_GRID] + [(f"budget_{m}", None) for m in BUDGETS]
    eq = list(RAW_GRID) if is_raw else sel.equivalent_grid(RAW_GRID, raw_pool, sim_pool)
    out += [(f"{t:.2f}", float(v)) for t, v in zip(RAW_GRID, eq)]
    for m in BUDGETS:
        try:
            out.append((f"budget_{m}", LS.threshold_pair_budget(sim_pool, n_records, m)))
        except ValueError:
            out.append((f"budget_{m}", None))      # the budget reaches below the pool floor
    return out


def replay_grid(store: Store, sims: dict, pool: tuple, screens: dict, nli_min: np.ndarray,
                nli_threshold: float, pool_floor: float, rules=RULES, guards=GUARDS) -> list:
    """Every cell of similarity x screen x point x rule (+ guards), convention
    C2. ``pool`` = (pi, pj) rows of the pool pairs; ``screens`` name -> bool
    array over the pool (``"none"`` -> all True); ``nli_min`` over the pool."""
    pi, pj = pool
    raw_pool = sims["raw"][pi, pj]
    nli_ok = nli_min >= nli_threshold
    context = iso.neighbour_table(len(store), zip(pi.tolist(), pj.tolist(),
                                                  raw_pool.tolist()))
    cells = []
    for sname, S in sims.items():
        sp = S[pi, pj]
        for point, thr in grid_points(raw_pool, sp, len(store), sname == "raw"):
            for scr, ok in screens.items():
                if thr is None:
                    edges = []
                else:
                    m = (sp >= thr) & ok & nli_ok
                    edges = list(zip(pi[m].tolist(), pj[m].tolist(), sp[m].tolist()))
                verified = iso.neighbour_table(len(store), edges)
                base = {"store": store.name, "similarity": sname, "screen": scr,
                        "point": point, "threshold": thr, "n_edges": len(edges),
                        "placed": thr is not None}
                plans = {}
                for rule in rules:
                    plans[rule] = plan_deletions(store.serials, edges, rule)
                    cells.append({**base, "rule": rule, "guard": "none",
                                  **account(store, plans[rule])})
                for rule in (r for r in GUARD_BASE_RULES if r in plans):
                    for gname, (k, gap) in guards.items():
                        keep_if = (lambda i, j, k=k, gap=gap: iso.runner_up_gap(
                            context, i, j, k=k, floor=pool_floor) >= gap)
                        drop = iso.guard_deletions(store.serials, verified, plans[rule],
                                                   keep_if)
                        cells.append({**base, "rule": rule, "guard": gname,
                                      **account(store, drop)})
    return cells


COMBO = ("similarity", "screen", "rule", "guard")


def pool_cells(cells: Iterable[dict]) -> dict:
    """Cells of several stores summed per (combination, point)."""
    out: dict = {}
    for c in cells:
        k = tuple(c[f] for f in COMBO) + (c["point"],)
        p = out.setdefault(k, {**{f: c[f] for f in COMBO}, "point": c["point"],
                               "stores": [], "placed": True, "n_superseded_in_store": 0,
                               "superseded_deleted": 0, "harmful": 0, "same_value": 0,
                               "n_same_frame": 0, "deleted_same_frame": 0,
                               "n_diff_frame": 0, "deleted_diff_frame": 0,
                               "harmful_excl_cut": 0})
        p["stores"].append(c["store"])
        p["placed"] = p["placed"] and c["placed"]
        for f in ("n_superseded_in_store", "superseded_deleted", "harmful", "same_value",
                  "n_same_frame", "deleted_same_frame", "n_diff_frame", "deleted_diff_frame"):
            p[f] += c[f]
        p["harmful_excl_cut"] += c["excl_cut"]["harmful"]
    for p in out.values():
        for name, num, den in (("recall", "superseded_deleted", "n_superseded_in_store"),
                               ("recall_same_frame", "deleted_same_frame", "n_same_frame"),
                               ("recall_diff_frame", "deleted_diff_frame", "n_diff_frame")):
            p[name] = p[num] / p[den] if p[den] else None
    return out


def _point_value(point: str) -> float | None:
    try:
        return float(point)
    except ValueError:
        return None                                # a budget point


def selections(cells: Iterable[dict]) -> list[dict]:
    """``select_threshold_rule.select`` (zero harmful deletions, then highest
    recall, ties to the stricter point, flagged fallback to least harm) per
    combination, on the cells pooled over the stores given. Budget points and
    points that could not be placed are not candidates."""
    by_combo: dict = {}
    for k, p in pool_cells(cells).items():
        t = _point_value(p["point"])
        if t is None or not p["placed"]:
            continue
        by_combo.setdefault(k[:-1], []).append(
            {"threshold": t, "recall": p["recall"], "n_harmful": p["harmful"], **p})
    out = []
    for combo, cs in sorted(by_combo.items()):
        s = sel.select(cs)
        ch = s["chosen"]
        out.append({**dict(zip(COMBO, combo)), "status": s["status"],
                    "fallback": s["fallback"],
                    "point": None if ch is None else ch["point"],
                    "recall": None if ch is None else ch["recall"],
                    "harmful": None if ch is None else ch["harmful"]})
    return out


# ── step 2: distributions ────────────────────────────────────────────────────
def describe(x) -> dict:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    q = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"n": int(len(x)), "mean": float(x.mean()), "min": float(x.min()),
            "q05": float(q[0]), "q25": float(q[1]), "median": float(q[2]),
            "q75": float(q[3]), "q95": float(q[4]), "max": float(x.max())}


def auroc(pos, neg) -> float | None:
    """P(pos > neg) + 0.5 P(tie); None when a side is empty."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return None
    ns = np.sort(neg)
    lo = np.searchsorted(ns, pos, side="left")
    hi = np.searchsorted(ns, pos, side="right")
    return float((lo + (hi - lo) / 2.0).sum() / (len(pos) * len(neg)))


def class_distributions(store: Store, scores: dict) -> dict:
    """Per score: its distribution in every pair class, overall and inside
    each level of seen/unseen and value type; and the AUROC of each version
    class against each other class and against all look-alike pairs."""
    P = store.pairs
    cls = P["cls"]
    names = sorted(set(cls.tolist()))
    pos = [c for c in VERSION_CLASSES if c in names]
    look = np.array([c.startswith("lookalike") for c in cls], dtype=bool)
    splits = {"seen": np.array([str(store.seen[i]) for i in P["ia"]], dtype=object),
              "value_type": np.array([str(store.value_type[i]) for i in P["ia"]],
                                     dtype=object)}
    out = {}
    for sname, s in scores.items():
        s = np.asarray(s, dtype=np.float64)
        entry = {"all": {c: describe(s[cls == c]) for c in names}}
        for col, vals in splits.items():
            entry[f"by_{col}"] = {lv: {c: describe(s[(cls == c) & (vals == lv)])
                                       for c in names}
                                  for lv in sorted(set(vals.tolist()))}
        sep = {}
        for p in pos:
            row = {c: auroc(s[cls == p], s[cls == c]) for c in names if c not in pos}
            row["all_lookalikes"] = auroc(s[cls == p], s[look])
            row["all_lookalikes_same_value"] = auroc(s[cls == p], s[look & P["same_value"]])
            sep[p] = row
        entry["auroc"] = sep
        out[sname] = entry
    return out


def visibility(store: Store, raw: np.ndarray, screen_ok, nli_pair_min: dict,
               cos_pair: float, pool_floor: float, nli_threshold: float) -> dict:
    """Per class: how many of its pairs each stage of the method lets through.
    ``screen_ok`` is a bool array over the labelled pairs or None;
    ``nli_pair_min`` maps the labelled pairs that have an NLI score to the
    smaller of the two directions."""
    P = store.pairs
    out = {}
    for c in sorted(set(P["cls"].tolist())):
        m = P["cls"] == c
        r = raw[m]
        idx = np.flatnonzero(m)
        nli = np.array([nli_pair_min.get((int(P["ia"][t]), int(P["ib"][t])), np.nan)
                        for t in idx])
        has = np.isfinite(nli)
        row = {"n": int(m.sum()), "in_pool": int((r >= pool_floor).sum()),
               "below_pool_floor": int((r < pool_floor).sum()),
               **{f"raw_ge_{t:.2f}": int((r >= t).sum()) for t in FIXED_RAW},
               "n_with_nli": int(has.sum()),
               "nli_pass": int((nli[has] >= nli_threshold).sum())}
        if screen_ok is not None:
            so = screen_ok[m]
            row["screen_pass"] = int(so.sum())
            row["cos_pair_and_screen"] = int(((r >= cos_pair) & so).sum())
            row["cos_pair_screen_and_nli"] = int(
                ((r >= cos_pair) & so & has & (np.nan_to_num(nli, nan=-1.0)
                                               >= nli_threshold)).sum())
        out[c] = row
    return out


# ── step 5: residual cases ───────────────────────────────────────────────────
def score_residual_cases(store: Store, U: np.ndarray, screen, tau, nli: PairNLI,
                         cos_pair: float, nli_threshold: float,
                         path: Path = RESIDUAL_CASES) -> dict:
    """The pairs behind the harmful deletions the combined replay left
    (``residual_cases``), each scored with the real screen and the NLI."""
    if not path.is_file():
        return {"status": "file_missing", "path": str(path)}
    lists = json.loads(path.read_text(encoding="utf-8")).get("residual_cases", {})
    index: dict = {}
    for i, t in enumerate(store.texts):
        index.setdefault(t, i)
    tw, tp = screen.parse_tau(tau) if screen is not None else (None, None)
    out: dict = {"status": "scored", "settings": {}}
    for setting, cases in lists.items():
        rows = []
        for c in cases:
            if c["store"] != store.name:
                continue
            if c["deleted"] not in index or c["partner"] not in index:
                rows.append({"deleted": c["deleted"], "partner": c["partner"],
                             "status": "sentence_not_found"})
                continue
            i, j = index[c["deleted"]], index[c["partner"]]
            raw = float(U[i] @ U[j])
            row = {"deleted": c["deleted"], "partner": c["partner"],
                   "same_value": c.get("same_value"),
                   "raw_cosine": raw, "raw_cosine_committed": c.get("raw_cosine"),
                   "passes_cos_pair": raw >= cos_pair}
            if screen is not None:
                mw, mp = screen_margins(screen, U, [i], [j])
                Wp = whiten_rows(U[[i, j]], screen.abtt_mean, screen.abtt_components)
                row.update(whitened_cosine=float(Wp[0] @ Wp[1]),
                           cos_w_margin=float(mw[0]), probe_margin=float(mp[0]),
                           passes_screen=bool(mw[0] >= tw and mp[0] >= tp))
            nli.need([(i, j)])
            ab, ba = nli.both(i, j)
            row.update(nli_deleted_to_partner=ab, nli_partner_to_deleted=ba,
                       passes_nli=min(ab, ba) >= nli_threshold)
            stops = [name for name, key in (("cos_pair", "passes_cos_pair"),
                                            ("screen", "passes_screen"),
                                            ("nli", "passes_nli"))
                     if key in row and not row[key]]
            row["stopped_by"] = stops
            row["survives_the_real_method"] = not stops
            rows.append(row)
        scored = [r for r in rows if "stopped_by" in r]
        out["settings"][setting] = {
            "n": len(rows), "n_scored": len(scored),
            "n_stopped_by_screen": sum("screen" in r["stopped_by"] for r in scored),
            "n_stopped_by_nli": sum("nli" in r["stopped_by"] for r in scored),
            "n_stopped_by_cos_pair": sum("cos_pair" in r["stopped_by"] for r in scored),
            "n_surviving": sum(r["survives_the_real_method"] for r in scored),
            "max_abs_raw_cosine_difference": max(
                (abs(r["raw_cosine"] - r["raw_cosine_committed"]) for r in scored
                 if r.get("raw_cosine_committed") is not None), default=None),
            "cases": rows}
    return out


def vector_check(store: Store, U: np.ndarray) -> dict:
    """Do these vectors reproduce the committed raw cosines of the campaign
    (``audit_candidates_cos080.jsonl.gz``)? A difference means another
    embedder, dtype or truncation length, and every number of the run is then
    on other vectors than the paper's."""
    from hnav.stage1 import dev_rule_replay as R
    index = {s: i for i, s in enumerate(store.serials)}
    pairs = R.load_pairs(store.name, {"index": index})
    if not pairs:
        return {"n_pairs": 0}
    ia = np.array([p[0] for p in pairs])
    ib = np.array([p[1] for p in pairs])
    diff = np.abs(np.einsum("ij,ij->i", U[ia], U[ib]) - np.array([p[2] for p in pairs]))
    return {"n_pairs": len(pairs), "max_abs_difference": float(diff.max()),
            "mean_abs_difference": float(diff.mean()),
            "agrees_within_1e-3": bool(diff.max() <= 1e-3)}


# ── one store ────────────────────────────────────────────────────────────────
@dataclass
class Settings:
    cos_pair: float = 0.94
    tau: Any = "-0.4:0.2"
    nli_threshold: float = NLI_THRESHOLD
    pool_floor: float = POOL_FLOOR
    k: int = K_SCALING
    abtt_components: int = ABTT_COMPONENTS
    max_nli_pairs: int = MAX_NLI_PAIRS
    screen_name: str = "committed"
    rules: tuple = RULES

    def to_dict(self) -> dict:
        return {**self.__dict__, "rules": list(self.rules), "raw_grid": list(RAW_GRID),
                "budgets": list(BUDGETS), "guards": {k: list(v) for k, v in GUARDS.items()},
                "guard_base_rules": list(GUARD_BASE_RULES)}


def measure(store: Store, V, nli_client, screen=None, settings: Settings | None = None,
            nli_path: Path | None = None, fit: tuple | None = None, twins_vectors=None,
            identity: bool = True, residual_path: Path = RESIDUAL_CASES) -> dict:
    """Steps 1 (matrices) to 5 for one store. ``V`` holds one vector per
    record; ``fit`` = (fit Store, its vectors) for the labelled identity
    candidates; ``twins_vectors`` = (A, B) frame-twin vectors of the fit store."""
    cfg = settings or Settings()
    U = unit_rows(V)
    n = len(store)
    if U.shape[0] != n:
        raise MeasureError(f"{store.name}: {U.shape[0]} vectors for {n} records")
    sims, sim_info = similarity_matrices(U, screen, cfg.k, cfg.abtt_components)
    raw = sims["raw"]
    P = store.pairs
    tw = tp = None
    if screen is not None:
        tw, tp = screen.parse_tau(cfg.tau)

    def screen_pass(ia, ib):
        mw, mp = screen_margins(screen, U, ia, ib)
        return (mw >= tw) & (mp >= tp)

    # pool (C1) and the NLI on it
    ti, tj = np.triu_indices(n, k=1)
    in_pool = raw[ti, tj] >= cfg.pool_floor
    pi, pj = ti[in_pool], tj[in_pool]
    labelled = [(int(a), int(b)) for a, b, c in zip(P["ia"], P["ib"], P["cls"])
                if c.startswith(("version", "lookalike"))]
    n_ask = len(pi) + len(labelled)
    if n_ask > cfg.max_nli_pairs:
        raise MeasureError(f"{store.name}: {len(pi)} pool pairs at raw cosine >= "
                           f"{cfg.pool_floor} plus {len(labelled)} labelled pairs exceed "
                           f"--max-nli-pairs {cfg.max_nli_pairs}; raise the floor or the "
                           "limit")
    nli = PairNLI(nli_client, store.texts, nli_path)
    nli.need(labelled)
    nli_pool = nli.minimum(pi, pj)

    # step 2: scores of the labelled pairs
    la, lb = P["ia"], P["ib"]
    scores = {name: S[la, lb] for name, S in sims.items()}
    screen_ok_lab = None
    if screen is not None and len(la):
        mw, mp = screen_margins(screen, U, la, lb)
        scores.update(cos_w_margin=mw, probe_margin=mp, screen_score=np.minimum(mw, mp))
        screen_ok_lab = (mw >= tw) & (mp >= tp)
    elif screen is not None:
        screen_ok_lab = np.zeros(0, dtype=bool)
    have = {(int(a), int(b)): min(nli.both(int(a), int(b)))
            for a, b in zip(la, lb) if (int(a), int(b)) in nli.table}
    out: dict = {
        "store": {"name": store.name, "kind": store.kind, "n_records": n,
                  "n_superseded": len(store.superseded),
                  "n_keys": len(store.members),
                  "n_single_record_keys": sum(len(m) == 1 for m in store.members.values()),
                  "n_cut_records": len(store.cut), "notes": list(store.notes),
                  "pair_classes": {c: int((P["cls"] == c).sum())
                                   for c in sorted(set(P["cls"].tolist()))},
                  "manifest": None if store.manifest is None else {
                      k: store.manifest.get(k) for k in ("store", "split", "seed", "size",
                                                         "registry_sha256", "rewording")}},
        "similarities": sim_info,
        "pool": {"floor": cfg.pool_floor, "n_pairs": int(len(pi)),
                 "pairs_per_record": len(pi) / n if n else None},
        "distributions": class_distributions(store, scores),
        "visibility": visibility(store, raw[la, lb], screen_ok_lab, have, cfg.cos_pair,
                                 cfg.pool_floor, cfg.nli_threshold),
    }

    # every candidate of identity_candidates.measure_store
    if identity and store.kind == "generated" and store.rows is not None:
        out["identity_candidates"] = identity_block(store, U, screen, fit, twins_vectors)

    # step 4: replay
    screens = {"none": np.ones(len(pi), dtype=bool)}
    if screen is not None:
        screens[cfg.screen_name] = screen_pass(pi, pj) if len(pi) else np.zeros(0, bool)
    cells = replay_grid(store, sims, (pi, pj), screens, nli_pool, cfg.nli_threshold,
                        cfg.pool_floor, cfg.rules)
    out["cells"] = cells
    out["selection"] = selections(cells)
    today = {}
    for rule in cfg.rules:
        drop = gate_replay(store, raw, screen_pass if screen is not None else None, nli,
                           cfg.cos_pair, cfg.nli_threshold, rule)
        today[rule] = account(store, drop, detail=True)
    out["operating_point"] = {
        "what": "gate_replay (convention C3) at the operating point, one entry per "
                "deletion rule; 'component' is today's method",
        "cos_pair": cfg.cos_pair, "tau": cfg.tau if screen is not None else None,
        "screen": cfg.screen_name if screen is not None else "none",
        "nli_threshold": cfg.nli_threshold, "rules": today}

    # step 5
    if store.kind == "benchmark":
        out["vector_check"] = vector_check(store, U)
        out["residual_cases"] = score_residual_cases(store, U, screen, cfg.tau, nli,
                                                     cfg.cos_pair, cfg.nli_threshold,
                                                     residual_path)
    out["nli"] = {"n_pairs_scored_this_run": nli.n_scored, "n_pairs_in_table": len(nli.table),
                  "threshold": cfg.nli_threshold}
    return out


def identity_block(store: Store, U, screen, fit: tuple | None, twins_vectors) -> dict:
    """``identity_candidates.measure_store`` on the store's version and
    look-alike pairs, split by seen/unseen, value type and construction frame."""
    from hnav.geometry_filter import identity_candidates as IC
    table = IC.pair_table_from_labels(store.rows)
    P = store.pairs
    cls_of = {(int(a), int(b)): c for a, b, c in zip(P["ia"], P["ib"], P["cls"])}
    ia, ib = table["ia"], table["ib"]
    table["value_type"] = np.array([store.value_type[int(i)] for i in ia], dtype=object)
    table["frame"] = np.array(
        ["shared" if cls_of[(min(int(a), int(b)), max(int(a), int(b)))].endswith(
            ("_key_frame", "_same_frame")) else "not_shared" for a, b in zip(ia, ib)],
        dtype=object)
    kw: dict = {}
    fitted_on = None
    if fit is not None:
        fstore, fV = fit
        kw.update(V_fit=unit_rows(fV), table_fit=IC.pair_table_from_labels(fstore.rows),
                  twins=twins_vectors)
        fitted_on = {"store": fstore.name, "in_sample": fstore.name == store.name,
                     "n_twin_pairs": 0 if twins_vectors is None else len(twins_vectors[0])}
    res = IC.measure_store(U, table, geo_screen=screen,
                           split_by=("seen", "value_type", "frame"), **kw)
    res["fitted_on"] = fitted_on
    return res


# ── summary (step 6) ─────────────────────────────────────────────────────────
def summarise(results: Sequence[dict]) -> dict:
    """The keep-or-drop table over all stores of the run.

    Development stores are the generated ones; calibration stores are sh_6k
    and sh_32k. For every combination (similarity, screen, rule, guard) and
    every grid point:

        harm_dev, harm_cal        harmful deletions, summed over the stores
        recall_cal                superseded records deleted on sh_6k + sh_32k
        recall_reworded           old records of different-frame keys deleted on
                                  the development stores

    against the same numbers of today's method (``operating_point.rules
    .component``). A point MEETS the criterion when harm_dev == 0, harm_cal ==
    0, recall_cal >= today's and recall_reworded > today's. A group of stores
    that was not given leaves the criterion undecided (``meets`` is None)."""
    dev = [r for r in results if r["store"]["kind"] != "benchmark"]
    cal = [r for r in results if r["store"]["kind"] == "benchmark"]

    def today(group) -> dict | None:
        if not group:
            return None
        rows = [r["operating_point"]["rules"]["component"] for r in group]
        t = {f: sum(x[f] for x in rows) for f in (
            "n_superseded_in_store", "superseded_deleted", "harmful", "same_value",
            "n_same_frame", "deleted_same_frame", "n_diff_frame", "deleted_diff_frame")}
        t["harmful_excl_cut"] = sum(x["excl_cut"]["harmful"] for x in rows)
        for name, num, den in (("recall", "superseded_deleted", "n_superseded_in_store"),
                               ("recall_same_frame", "deleted_same_frame", "n_same_frame"),
                               ("recall_diff_frame", "deleted_diff_frame", "n_diff_frame")):
            t[name] = t[num] / t[den] if t[den] else None
        return t

    t_dev, t_cal = today(dev), today(cal)
    p_dev = pool_cells(c for r in dev for c in r["cells"])
    p_cal = pool_cells(c for r in cal for c in r["cells"])
    rows = []
    for k in sorted(set(p_dev) | set(p_cal)):
        d, c = p_dev.get(k), p_cal.get(k)
        if (d is not None and not d["placed"]) or (c is not None and not c["placed"]):
            continue
        row = {**dict(zip(COMBO + ("point",), k)),
               "harm_dev": None if d is None else d["harmful"],
               "harm_dev_excl_cut": None if d is None else d["harmful_excl_cut"],
               "harm_cal": None if c is None else c["harmful"],
               "recall_cal": None if c is None else c["recall"],
               "recall_dev": None if d is None else d["recall"],
               "recall_same_frame": None if d is None else d["recall_same_frame"],
               "recall_reworded": None if d is None else d["recall_diff_frame"]}
        fails = []
        undecided = d is None or c is None or d["recall_diff_frame"] is None \
            or c["recall"] is None
        if d is not None and d["harmful"] > 0:
            fails.append("harm_dev")
        if c is not None and c["harmful"] > 0:
            fails.append("harm_cal")
        if c is not None and c["recall"] is not None and c["recall"] < t_cal["recall"]:
            fails.append("recall_cal_below_today")
        if d is not None and d["recall_diff_frame"] is not None and \
                not d["recall_diff_frame"] > (t_dev["recall_diff_frame"] or 0.0):
            fails.append("recall_reworded_not_above_today")
        row["fails"] = fails
        row["meets"] = False if fails else (None if undecided else True)
        rows.append(row)
    by_combo: dict = {}
    for r in rows:
        by_combo.setdefault(tuple(r[f] for f in COMBO), []).append(r)
    table = []
    for combo, rs in sorted(by_combo.items()):
        ok = [r for r in rs if r["meets"]]

        def rank(r):
            return (-(r["recall_reworded"] or 0.0), -(r["recall_cal"] or 0.0),
                    -(_point_value(r["point"]) or 0.0))
        if ok:
            best, basis = sorted(ok, key=rank)[0], "best point that meets the criterion"
        else:
            best = sorted(rs, key=lambda r: (len(r["fails"]),
                                             (r["harm_dev"] or 0) + (r["harm_cal"] or 0),
                                             rank(r)))[0]
            basis = "no point meets the criterion; the point with the fewest failures"
        table.append({**dict(zip(COMBO, combo)), "keep": bool(ok) if ok else
                      (None if any(r["meets"] is None for r in rs) else False),
                      "n_points_meeting": len(ok),
                      "points_meeting": [r["point"] for r in ok], "basis": basis,
                      "shown": best})
    return {
        "criterion": {
            "harm_dev": "== 0 (generated development stores)",
            "harm_cal": "== 0 (sh_6k + sh_32k)",
            "recall_cal": ">= today's method on sh_6k + sh_32k",
            "recall_reworded": "> today's method on different-frame keys of the "
                               "development stores"},
        "development_stores": [r["store"]["name"] for r in dev],
        "calibration_stores": [r["store"]["name"] for r in cal],
        "today": {"development": t_dev, "calibration": t_cal},
        "selection": {"development": selections(c for r in dev for c in r["cells"]),
                      "calibration": selections(c for r in cal for c in r["cells"]),
                      "all": selections(c for r in results for c in r["cells"])},
        "table": table, "points": rows}


# ── rendering ────────────────────────────────────────────────────────────────
def _f(x, nd: int = 3) -> str:
    if x is None:
        return "-"
    if isinstance(x, float) and not math.isfinite(x):
        return "-"
    return f"{x:.{nd}f}"


def _pct(x) -> str:
    return "-" if x is None else f"{100 * x:.1f} %"


def _banner(smoke: bool) -> str:
    return f"> **{SMOKE_STAMP}**\n\n" if smoke else ""


def render_store(res: dict, smoke: bool, cfg: dict) -> str:
    s = res["store"]
    L = [f"# Development measurement: {s['name']}" + (" (SMOKE)" if smoke else ""), "",
         _banner(smoke) +
         "Development data. Not a result of the paper. Produced by "
         "`hnav/stage1/dev_measure.py`; conventions C1 to C7 are in its docstring; every "
         "number is in the JSON beside this file.", "",
         f"Store: {s['kind']}, {s['n_records']} records, {s['n_superseded']} superseded, "
         f"{s['n_keys']} keys ({s['n_single_record_keys']} with one record), "
         f"{s['n_cut_records']} records cut from their serial. Pool: "
         f"{res['pool']['n_pairs']} pairs at raw cosine >= {res['pool']['floor']}."]
    for note in s["notes"]:
        L.append(f"Note: {note}.")
    if "vector_check" in res and res["vector_check"].get("n_pairs"):
        v = res["vector_check"]
        L += ["", f"Vectors against the committed raw cosines of the campaign "
              f"({v['n_pairs']} pairs): largest difference {v['max_abs_difference']:.2e}"
              + ("." if v["agrees_within_1e-3"] else
                 " — **these are not the campaign's vectors**.")]
    L += ["", "## Are the pairs visible? (count of each class that passes each stage)", ""]
    vis = res["visibility"]
    has_screen = any("screen_pass" in r for r in vis.values())
    head = ["class", "n", "below pool floor"] + [f"raw >= {t:.2f}" for t in FIXED_RAW] \
        + (["screen", "cos_pair + screen", "cos_pair + screen + NLI"] if has_screen else []) \
        + ["NLI pass / scored"]
    L += ["| " + " | ".join(head) + " |", "| --- |" + " ---: |" * (len(head) - 1)]
    for c, r in vis.items():
        row = [c, r["n"], r["below_pool_floor"]] + [r[f"raw_ge_{t:.2f}"] for t in FIXED_RAW] \
            + ([r["screen_pass"], r["cos_pair_and_screen"], r["cos_pair_screen_and_nli"]]
               if has_screen else []) + [f"{r['nli_pass']} / {r['n_with_nli']}"]
        L.append("| " + " | ".join(str(x) for x in row) + " |")
    L += ["", "## Scores by pair class (median; 5th to 95th percentile)", ""]
    dist = res["distributions"]
    names = list(dist)
    classes = sorted({c for d in dist.values() for c in d["all"]})
    L += ["| class | " + " | ".join(names) + " |", "| --- |" + " ---: |" * len(names)]
    for c in classes:
        cells = []
        for nme in names:
            d = dist[nme]["all"].get(c, {"n": 0})
            cells.append("-" if not d["n"] else
                         f"{_f(d['median'])} ({_f(d['q05'])} to {_f(d['q95'])})")
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    for col in ("seen", "value_type"):
        levels = sorted({lv for d in dist.values() for lv in d[f"by_{col}"]})
        if len(levels) < 2:
            continue
        L += ["", f"Median by {col} (version classes only):", "",
              f"| class | {col} | " + " | ".join(names) + " |",
              "| --- | --- |" + " ---: |" * len(names)]
        for c in [c for c in classes if c.startswith("version")]:
            for lv in levels:
                L.append(f"| {c} | {lv} | " + " | ".join(
                    _f(dist[nme][f"by_{col}"][lv].get(c, {}).get("median"))
                    for nme in names) + " |")
    L += ["", "AUROC of each version class against the other classes:", ""]
    for p in [c for c in VERSION_CLASSES if c in classes]:
        negs = list(dist[names[0]]["auroc"][p])
        L += [f"**{p}**", "", "| score | " + " | ".join(negs) + " |",
              "| --- |" + " ---: |" * len(negs)]
        for nme in names:
            L.append(f"| {nme} | " + " | ".join(_f(dist[nme]["auroc"][p][g])
                                                for g in negs) + " |")
        L.append("")
    if "identity_candidates" in res:
        ic = res["identity_candidates"]
        fo = ic.get("fitted_on")
        L += ["## Identity candidates (`identity_candidates.measure_store`)", "",
              "Labelled candidates fitted on: " + (
                  "nothing (label-free candidates only)" if not fo else
                  f"{fo['store']}" + (" (**the store itself: in-sample**)" if fo["in_sample"]
                                      else "") + f", {fo['n_twin_pairs']} frame-twin pairs")
              + ".", "",
              "| scorer | AUROC same-frame versions vs look-alikes | different-frame versions "
              "vs look-alikes | different-frame vs look-alike pairs stating one value | "
              "recall at zero false positives (different-frame) |",
              "| --- | ---: | ---: | ---: | ---: |"]
        for nme, e in ic["scorers"].items():
            sep = e["all"]["separation"]
            a = sep.get("version_same_frame", {}).get("vs_all_lookalikes", {})
            b = sep.get("version_diff_frame", {}).get("vs_all_lookalikes", {})
            c2 = sep.get("version_diff_frame", {}).get("vs_lookalike_pairs_same_value", {})
            L.append(f"| {nme} | {_f(a.get('auroc'))} | {_f(b.get('auroc'))} | "
                     f"{_f(c2.get('auroc'))} | {_f(b.get('recall_at_zero_fp'))} |")
        L.append("")
    op = res["operating_point"]
    L += ["## Operating point, replayed on the whole store (convention C3)", "",
          f"cos_pair {op['cos_pair']}, screen {op['screen']} at tau {op['tau']}, NLI "
          f"{op['nli_threshold']}. `component` is today's method.", "",
          "| rule | superseded deleted | harmful | same value | recall | same-frame recall | "
          "different-frame recall | harmful without cut records |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for rule, a in op["rules"].items():
        L.append(f"| {rule} | {a['superseded_deleted']} / {a['n_superseded_in_store']} | "
                 f"{a['harmful']} | {a['same_value']} | {_pct(a['recall'])} | "
                 f"{_pct(a['recall_same_frame'])} | {_pct(a['recall_diff_frame'])} | "
                 f"{a['excl_cut']['harmful']} |")
    harmed = op["rules"]["component"].get("harmful_records") or []
    if harmed:
        L += ["", "Harmful deletions of today's method here:", ""]
        L += [f"- {h['serial']}. {h['text']} (records of its key: {h['records_of_key']})"
              for h in harmed]
    L += ["", "## Deletion replay on the grid (convention C2)", "",
          "Cell: superseded deleted / harmful (different-frame recall). Guard: none.", ""]
    cells = res["cells"]
    points = [f"{t:.2f}" for t in RAW_GRID] + [f"budget_{m}" for m in BUDGETS]
    show_rules = [r for r in ("component", "nearest_partner", "mutual_nearest")
                  if r in cfg["rules"]]
    idx = {(c["similarity"], c["screen"], c["point"], c["rule"], c["guard"]): c
           for c in cells}
    for scr in sorted({c["screen"] for c in cells}):
        for rule in show_rules:
            sims = list(res["similarities"])
            L += [f"Screen `{scr}`, rule `{rule}`:", "",
                  "| point | " + " | ".join(sims) + " |", "| --- |" + " ---: |" * len(sims)]
            for p in points:
                row = []
                for sname in sims:
                    c = idx[(sname, scr, p, rule, "none")]
                    row.append("not placed" if not c["placed"] else
                               f"{c['superseded_deleted']} / {c['harmful']}"
                               + (f" ({_pct(c['recall_diff_frame'])})"
                                  if c["n_diff_frame"] else ""))
                L.append(f"| {p} | " + " | ".join(row) + " |")
            L.append("")
    L += ["Guards (rule `mutual_nearest`, similarity `raw`; superseded deleted / harmful):",
          "", "| screen | point | none | " + " | ".join(GUARDS) + " |",
          "| --- | --- |" + " ---: |" * (1 + len(GUARDS))]
    if "mutual_nearest" in cfg["rules"]:
        for scr in sorted({c["screen"] for c in cells}):
            for p in points:
                row = [idx[("raw", scr, p, "mutual_nearest", g)] for g in ("none", *GUARDS)]
                L.append(f"| {scr} | {p} | " + " | ".join(
                    f"{c['superseded_deleted']} / {c['harmful']}" for c in row) + " |")
    L += ["", "## Selection (zero harmful deletions, then recall; flagged fallback)", "",
          "| similarity | screen | rule | guard | status | fallback | point | recall | "
          "harmful |", "| --- | --- | --- | --- | --- | --- | --- | ---: | ---: |"]
    for r in res["selection"]:
        if r["rule"] in show_rules:
            L.append(f"| {r['similarity']} | {r['screen']} | {r['rule']} | {r['guard']} | "
                     f"{r['status']} | {'yes' if r['fallback'] else 'no'} | {r['point']} | "
                     f"{_pct(r['recall'])} | {r['harmful']} |")
    rc = res.get("residual_cases")
    if rc and rc.get("status") == "scored":
        L += ["", "## Residual cases of the combined replay, under the real screen and NLI",
              "", "| setting | pairs | stopped by cos_pair | by the screen | by NLI | "
              "survive the real method |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for setting, e in rc["settings"].items():
            L.append(f"| {setting.replace('|', ' / ')} | {e['n_scored']} | "
                     f"{e['n_stopped_by_cos_pair']} | "
                     f"{e['n_stopped_by_screen']} | {e['n_stopped_by_nli']} | "
                     f"{e['n_surviving']} |")
        for setting, e in rc["settings"].items():
            alive = [c for c in e["cases"] if c.get("survives_the_real_method")]
            if alive:
                L += ["", f"Surviving pairs, {setting.replace('|', ' / ')}:", ""]
                L += [f"- {c['deleted']} / {c['partner']} (raw {_f(c['raw_cosine'])}, "
                      f"whitened {_f(c.get('whitened_cosine'))}, probe margin "
                      f"{_f(c.get('probe_margin'))})" for c in alive]
    return "\n".join(L) + "\n"


def render_summary(summary: dict, smoke: bool) -> str:
    t = summary["today"]
    L = ["# Development measurement: keep-or-drop table" + (" (SMOKE)" if smoke else ""), "",
         _banner(smoke) +
         "Development data. Not a result of the paper. Produced by "
         "`hnav/stage1/dev_measure.py`.", "",
         f"Development stores: {', '.join(summary['development_stores']) or 'none given'}. "
         f"Calibration stores: {', '.join(summary['calibration_stores']) or 'none given'}.",
         "", "Criterion: " + "; ".join(f"{k} {v}" for k, v in summary["criterion"].items())
         + ".", "", "Today's method (operating point, `component`, convention C3):", "",
         "| stores | superseded deleted | harmful | recall | same-frame recall | "
         "different-frame recall |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, x in (("development", t["development"]), ("calibration", t["calibration"])):
        if x is None:
            L.append(f"| {name} | not given | - | - | - | - |")
        else:
            L.append(f"| {name} | {x['superseded_deleted']} / {x['n_superseded_in_store']} | "
                     f"{x['harmful']} | {_pct(x['recall'])} | {_pct(x['recall_same_frame'])} "
                     f"| {_pct(x['recall_diff_frame'])} |")
    L += ["", "## Candidate combinations", "",
          "One row per combination, at its best point that meets the criterion, or, when "
          "none does, at the point with the fewest failures. `keep`: yes, no, or undecided "
          "(a group of stores was not given). All points are in the JSON (`points`).", "",
          "| keep | similarity | screen | rule | guard | point | harmful dev (without cut) | "
          "harmful sh_6k+sh_32k | recall sh_6k+sh_32k | recall reworded | same-frame recall "
          "| points meeting | fails |",
          "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | "
          "--- |"]
    order = {True: 0, None: 1, False: 2}
    for r in sorted(summary["table"], key=lambda r: (
            order[r["keep"]], -(r["shown"]["recall_reworded"] or 0.0),
            tuple(str(r[f]) for f in COMBO))):
        s = r["shown"]
        keep = {True: "yes", None: "undecided", False: "no"}[r["keep"]]
        hd = "-" if s["harm_dev"] is None else f"{s['harm_dev']} ({s['harm_dev_excl_cut']})"
        L.append(f"| {keep} | {r['similarity']} | {r['screen']} | {r['rule']} | {r['guard']} "
                 f"| {s['point']} | {hd} | "
                 f"{'-' if s['harm_cal'] is None else s['harm_cal']} | "
                 f"{_pct(s['recall_cal'])} | {_pct(s['recall_reworded'])} | "
                 f"{_pct(s['recall_same_frame'])} | {r['n_points_meeting']} | "
                 f"{', '.join(s['fails']) or '-'} |")
    return "\n".join(L) + "\n"


# ── files ────────────────────────────────────────────────────────────────────
def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def write_output(path_stem: Path, content: dict, markdown: str, smoke: bool,
                 meta: dict) -> tuple[Path, Path]:
    """``<stem>[_SMOKE].json`` and ``.md``. A smoke file holds its content
    under ``SMOKE_NOT_DATA``, a real one under ``data``."""
    stem = path_stem.with_name(path_stem.name + ("_SMOKE" if smoke else ""))
    stem.parent.mkdir(parents=True, exist_ok=True)
    payload = {"producer": "hnav/stage1/dev_measure.py", "smoke": bool(smoke),
               "stamp": SMOKE_STAMP if smoke else "real vectors and real NLI",
               "data_class": "development", "campaign_result": False, "meta": meta,
               ("SMOKE_NOT_DATA" if smoke else "data"): content}
    jp, mp = stem.with_suffix(".json"), stem.with_suffix(".md")
    jp.write_text(json.dumps(_jsonable(payload), indent=1) + "\n", encoding="utf-8")
    mp.write_text(markdown, encoding="utf-8")
    return jp, mp


def read_output(path, allow_smoke: bool = False) -> dict:
    """The content of a file written by :func:`write_output`. A smoke file is
    refused unless ``allow_smoke`` is passed."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("smoke") or "SMOKE_NOT_DATA" in payload or "data" not in payload:
        if not allow_smoke:
            raise MeasureError(f"REFUSED: {path} is a smoke output and is not data")
        return payload["SMOKE_NOT_DATA"]
    return payload["data"]


# ── command line ─────────────────────────────────────────────────────────────
def _load_screen(path: Path):
    from hnav.geometry_filter.geo_artifact import GeoIdentityScreen
    return GeoIdentityScreen.load(path)


def main(argv=None) -> int:
    from hnav.geometry_filter.geo_artifact import ARTIFACT_JSON
    ap = argparse.ArgumentParser(
        description="Development measurements with real vectors (see the module docstring).")
    ap.add_argument("--stores", nargs="*", default=[],
                    help="assembled development store directories")
    ap.add_argument("--calibration", nargs="*", default=[], metavar="SUBSET",
                    help="benchmark calibration stores: sh_6k and/or sh_32k")
    ap.add_argument("--out", required=True, help="output directory (new files)")
    ap.add_argument("--smoke", action="store_true",
                    help="HashEmbedder and StubNLI; outputs are stamped and are not data")
    ap.add_argument("--smoke-embedder", action="store_true")
    ap.add_argument("--stub-nli", action="store_true")
    ap.add_argument("--registry", default=None,
                    help="generator registry directory (default: the committed one)")
    ap.add_argument("--screen", default=str(ARTIFACT_JSON),
                    help="identity screen JSON (default: the committed artifact)")
    ap.add_argument("--screen-name", default=None,
                    help="name of the screen in the tables (default: committed, or the "
                         "file's stem for another file)")
    ap.add_argument("--operating-point", default=str(OPERATING_POINT),
                    help="operating-point JSON: cos_pair, NLI threshold and tau are read "
                         "from it")
    ap.add_argument("--tau", default=None, help="overrides the operating point's tau")
    ap.add_argument("--cos-pair", type=float, default=None)
    ap.add_argument("--nli-threshold", type=float, default=None)
    ap.add_argument("--pool-floor", type=float, default=POOL_FLOOR)
    ap.add_argument("--k", type=int, default=K_SCALING)
    ap.add_argument("--abtt-components", type=int, default=ABTT_COMPONENTS)
    ap.add_argument("--max-nli-pairs", type=int, default=MAX_NLI_PAIRS)
    ap.add_argument("--fit-store", default=None,
                    help="generated store the labelled identity candidates are fitted on "
                         "(default: the first other store of --stores; the store itself, "
                         "flagged in-sample, when there is no other)")
    ap.add_argument("--skip-identity", action="store_true")
    args = ap.parse_args(argv)

    smoke_emb = args.smoke or args.smoke_embedder
    smoke_nli = args.smoke or args.stub_nli
    smoke = smoke_emb or smoke_nli
    out = Path(args.out)
    try:
        for s in args.calibration:
            if s not in CALIBRATION:
                raise MeasureError(f"REFUSED: {s!r} is not a calibration store "
                                   f"{CALIBRATION}; sh_64k and sh_262k are never read for a "
                                   "method choice.")
        if not args.stores and not args.calibration:
            raise MeasureError("nothing to measure: give --stores and/or --calibration")
        stores = [load_generated(d, args.registry) for d in args.stores]
        names = [s.name for s in stores] + list(args.calibration)
        if len(set(names)) != len(names):
            raise MeasureError(f"two stores share a name: {names}")
        fit_extra = None
        if args.fit_store and Path(args.fit_store).resolve() not in \
                [Path(d).resolve() for d in args.stores]:
            fit_extra = load_generated(args.fit_store, args.registry)
        stores += [load_benchmark(s) for s in args.calibration]

        screen, screen_manifest = _load_screen(Path(args.screen))
        op = json.loads(Path(args.operating_point).read_text(encoding="utf-8"))
        committed = Path(args.screen).resolve() == ARTIFACT_JSON.resolve()
        cfg = Settings(
            cos_pair=args.cos_pair if args.cos_pair is not None
            else float(op["thresholds"]["cos_pair"]),
            tau=args.tau if args.tau is not None else op["ces"]["tau"],
            nli_threshold=args.nli_threshold if args.nli_threshold is not None
            else float(op["thresholds"]["nli_contradiction"]),
            pool_floor=args.pool_floor, k=args.k, abtt_components=args.abtt_components,
            max_nli_pairs=args.max_nli_pairs,
            screen_name=args.screen_name or ("committed" if committed
                                             else Path(args.screen).stem))
        if cfg.cos_pair < cfg.pool_floor:
            raise MeasureError("cos_pair lies below the pool floor")

        if smoke_emb:
            from hnav.core.embedding import HashEmbedder
            embedder, embed_tag = HashEmbedder(dim=len(screen.probe_w)), "HashEmbedder"
        else:
            from hnav.config import get_config
            from hnav.core.embedding import build_embedder, cache_key
            c = get_config()
            embedder = build_embedder(c)
            embed_tag = cache_key(c.embed_model, c.embed_dtype, c.embed_max_length)
        if smoke_nli:
            from hnav.core.read_gate import StubNLI
            client, nli_tag = StubNLI(), "StubNLI"
        else:
            from hnav.config import get_config
            from hnav.core.read_gate import build_nli
            c = get_config()
            client, nli_tag = build_nli(c), f"{c.nli_model}|L{c.nli_max_length}"

        def embed(texts):
            return np.asarray(embedder.encode(list(texts)), dtype=np.float64)

        vectors = {s.name: embed(s.texts) for s in stores}
        generated = [s for s in stores if s.kind == "generated"]
        meta = {"embedder": embed_tag, "nli": nli_tag, "settings": cfg.to_dict(),
                "screen": {"file": str(args.screen),
                           "fingerprint": screen.fingerprint(),
                           "manifest_fingerprint": screen_manifest.get("fingerprint")},
                "operating_point_file": str(args.operating_point),
                "embedder_cache": {"hits": getattr(embedder, "n_hits", None),
                                   "misses": getattr(embedder, "n_misses", None)}}
        results = []
        for s in stores:
            fit = twins_vectors = None
            if s.kind == "generated" and not args.skip_identity:
                fs = fit_extra or next((g for g in generated if g.name != s.name), s)
                fV = vectors[fs.name] if fs.name in vectors else embed(fs.texts)
                fit = (fs, fV)
                if fs.twins is not None:
                    twins_vectors = (unit_rows(embed(fs.twins[0])),
                                     unit_rows(embed(fs.twins[1])))
            tag = hashlib.sha256(("\n".join(s.texts) + "||" + nli_tag).encode("utf-8")
                                 ).hexdigest()[:12]
            d = out / s.name
            d.mkdir(parents=True, exist_ok=True)
            res = measure(s, vectors[s.name], client, screen, cfg,
                          nli_path=d / f"nli_table_{tag}{'_SMOKE' if smoke_nli else ''}.json",
                          fit=fit, twins_vectors=twins_vectors,
                          identity=not args.skip_identity)
            jp, _ = write_output(d / "dev_measure", res, render_store(res, smoke,
                                                                      cfg.to_dict()),
                                 smoke, meta)
            print(f"wrote {jp}")
            results.append(res)
        summary = summarise(results)
        jp, mp = write_output(out / "DEV_MEASURE_SUMMARY", summary,
                              render_summary(summary, smoke), smoke, meta)
        print(f"wrote {jp}\nwrote {mp}")
    except MeasureError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

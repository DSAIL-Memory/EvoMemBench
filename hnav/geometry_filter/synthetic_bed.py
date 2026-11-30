"""Synthetic test bed for the identity candidates.  SIMULATION — NOT EVIDENCE.

Every number this module produces comes from a made-up generative model of
sentence vectors. It shows which mechanism CAN work under which assumption
and which cannot; it says nothing about real embeddings. No number from here
may be quoted as a property of the method on text. The measurement that
decides is the one on development stores (``identity_candidates.measure_store``).

Model (a simulation, chosen for transparency, not fitted to anything):

    x = sum_j c_j * common_j            a few dominant directions shared by all
      + relation_r                      one vector per relation
      + subject_s                       one vector per subject
      + frame_{r,f} (+ own part)        sentence frame f of relation r
      + value_{r,v}                     one vector per value of relation r
      + noise

    frame_{r,f} = frame_norm * ( sqrt(1-rho_f) * g_f + sqrt(rho_f) * h_{r,f} )
        g_f is shared by all relations, h_{r,f} belongs to one relation.
        A share ``frame_interaction`` of the frame energy is an own random
        part per (subject, frame): the part of a rewording no subspace learns.
    value_{r,v} = value_norm(kind) * ( sqrt(1-rho_v) * z B + sqrt(rho_v) * z' B_r )
        B is a rank-``value_rank`` basis shared by all relations, B_r belongs
        to one relation. kind is "place" (short value, small norm) or
        "person" (long value, large norm).

Three stores per run, in the simulation:

    template   seen relations, ONE frame per relation, both versions of a key
               in that frame. Today's screen is fitted here (whitening, the
               |d_hat| probe, the zero-false-positive anchors), mirroring how
               the committed artifact was fitted on template sentences.
    dev        seen relations, reworded: several frames, half of the keys with
               their two versions in different frames, look-alikes, and frame
               twins. The labelled candidates are fitted here.
    eval       seen AND unseen relations, new subjects, values from the other
               half of every value pool. Everything is scored here.

Defaults were fixed before any result was looked at (25 November 2026). The
norms were set so that the simulated raw cosines fall near the committed
figures quoted in the night brief (same-frame versions about 0.97 for short
values and 0.93 for long ones, different-frame versions about 0.92,
look-alikes 0.83–0.89); that is a choice of scale, not a fit. Conclusions are
to be read from the sensitivity sweep, not from the default setting.

Run:  python -m hnav.geometry_filter.synthetic_bed
Writes ``synthetic_bed_results.json`` and ``SYNTHETIC_TABLES.md`` under
``stage0_results/dev_method/synthetic_bed/``.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib

import numpy as np

from . import identity_candidates as ic
from .geo_artifact import GeoIdentityScreen

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "stage0_results" / "dev_method" / "synthetic_bed"
DISCLAIMER = ("SIMULATION: numbers from a made-up generative model of sentence vectors. "
              "They show which mechanism can work under which assumption; they are not "
              "evidence about real embeddings or about the method on text.")
DEFAULT_SEEDS = (2026112501, 2026112502, 2026112503, 2026112504, 2026112505)
POOL = 40                     # values per relation in each half of its pool


@dataclasses.dataclass(frozen=True)
class BedConfig:
    dim: int = 256
    # shared dominant directions
    n_common: int = 3
    common_norm: float = 3.0
    common_spread: float = 0.15
    # component norms
    relation_norm: float = 1.0
    subject_norm: float = 1.0
    frame_norm: float = 0.8
    value_norm_place: float = 0.5
    value_norm_person: float = 0.9
    noise_norm: float = 0.2
    # frames
    n_frames: int = 4
    frame_relation_specificity: float = 0.5      # rho_f
    frame_interaction: float = 0.3               # share of frame energy no subspace learns
    diff_frame_share: float = 0.5                # share of keys whose versions differ in frame
    # values
    value_rank: int = 40
    value_relation_specificity: float = 0.5      # rho_v
    value_axis_sparsity: float = 0.0             # share of coordinates a value basis never
                                                 # touches (0 = rotation-invariant world)
    person_share: float = 0.5
    # relations and store size
    n_rel_seen: int = 12
    n_rel_unseen: int = 8
    keys_per_relation: int = 30
    uniques_per_relation: int = 15
    # look-alikes
    lookalikes_per_key: int = 1
    lookalike_value_share: float = 0.5           # share of look-alikes sharing a value
    lookalike_subject_similarity: float = 0.0    # cosine of its subject to the key's subject
    # fitting
    twins_per_relation: int = 20
    abtt_share: float = 0.05                     # 128 of 2,560 in the committed artifact
    k_frame: int = ic.K_FRAME_DEFAULT
    k_value: int = ic.K_VALUE_DEFAULT
    k_neighbours: int = ic.K_NEIGHBOURS_DEFAULT
    unit_normalise: bool = True                  # False only for exact-geometry tests


# One-at-a-time sweep around the defaults; fixed before any result was looked at.
SWEEP = (
    ("frame_norm", (0.4, 1.2)),
    ("frame_interaction", (0.0, 0.7)),
    ("frame_relation_specificity", (0.0, 1.0)),
    ("value_relation_specificity", (0.0, 1.0)),
    ("value_rank", (10, 120)),
    ("value_norm_person", (0.6, 1.4)),
    ("lookalikes_per_key", (3,)),
    ("lookalike_value_share", (0.0, 1.0)),
    ("lookalike_subject_similarity", (0.5,)),
    ("n_rel_seen", (4,)),
    ("noise_norm", (0.5,)),
    ("k_frame", (4, 32)),
    ("k_value", (5, 60)),
    ("k_neighbours", (5, 30)),
)
# Added AFTER the first run was looked at (25 November 2026), defaults untouched, and
# each for a stated reason; the first run's rows are reproduced unchanged.
#   value_axis_sparsity  the first run put the simulated |d_hat| probe at chance even
#                        inside seen relations, which contradicts the committed
#                        measurement on real vectors (object-vs-subject AUROC 0.96,
#                        REPORT.md §2). A rotation-invariant world has no coordinate
#                        structure for that probe to use; this knob gives value edits a
#                        coordinate support so that today's probe can be simulated at all.
#   n_frames             the default world has four frames per relation, so a record's
#                        neighbours share its frame; a rewording model produces far more
#                        frames than that. Local centering was the strongest candidate
#                        in the first run and this is the assumption it rests on.
#   keys_per_relation    the same question from the side of store density.
SWEEP_ADDED = (
    ("value_axis_sparsity", (0.75, 0.9)),
    ("n_frames", (16, 64)),
    ("keys_per_relation", (8,)),
)


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _orthonormal_rows(rng, k: int, dim: int) -> np.ndarray:
    return np.linalg.qr(rng.normal(size=(dim, k)))[0].T


def _sparse_orthonormal_rows(rng, k: int, dim: int, sparsity: float) -> np.ndarray:
    """Orthonormal rows supported on a random subset of the coordinates."""
    n_support = max(k, int(round((1.0 - sparsity) * dim)))
    support = np.sort(rng.choice(dim, size=n_support, replace=False))
    out = np.zeros((k, dim))
    out[:, support] = _orthonormal_rows(rng, k, n_support)
    return out


class World:
    """The fixed part of one simulated run: directions, relations, frames, values."""

    def __init__(self, cfg: BedConfig, rng: np.random.Generator) -> None:
        self.cfg = cfg
        d = cfg.dim
        self.n_rel = cfg.n_rel_seen + cfg.n_rel_unseen
        self.seen = np.arange(self.n_rel) < cfg.n_rel_seen
        kind = np.zeros(self.n_rel, dtype=bool)                 # True = person-valued
        for group in (np.flatnonzero(self.seen), np.flatnonzero(~self.seen)):
            kind[group[: int(round(cfg.person_share * len(group)))]] = True
        self.person = kind
        self.common = _orthonormal_rows(rng, cfg.n_common, d)
        self.relation = cfg.relation_norm * _unit(rng.normal(size=(self.n_rel, d)))
        g = _unit(rng.normal(size=(cfg.n_frames, d)))
        h = _unit(rng.normal(size=(self.n_rel, cfg.n_frames, d)))
        rf = cfg.frame_relation_specificity
        self.frame = np.sqrt(1.0 - rf) * g[None, :, :] + np.sqrt(rf) * h   # (rel, frame, d)
        if cfg.value_axis_sparsity > 0.0:
            mk = lambda: _sparse_orthonormal_rows(rng, cfg.value_rank, d, cfg.value_axis_sparsity)
        else:
            mk = lambda: _orthonormal_rows(rng, cfg.value_rank, d)
        self.value_shared = mk()
        self.value_rel = np.stack([mk() for _ in range(self.n_rel)])
        rv = cfg.value_relation_specificity
        self.values = np.empty((self.n_rel, 2 * POOL, d))        # [:POOL] fit half, [POOL:] eval half
        for r in range(self.n_rel):
            z = rng.normal(size=(2 * POOL, cfg.value_rank)) / np.sqrt(cfg.value_rank)
            z2 = rng.normal(size=(2 * POOL, cfg.value_rank)) / np.sqrt(cfg.value_rank)
            norm = cfg.value_norm_person if kind[r] else cfg.value_norm_place
            self.values[r] = norm * (np.sqrt(1.0 - rv) * z @ self.value_shared
                                     + np.sqrt(rv) * z2 @ self.value_rel[r])

    def subject(self, rng) -> np.ndarray:
        return self.cfg.subject_norm * _unit(rng.normal(size=self.cfg.dim))

    def own_frame_part(self, rng) -> np.ndarray:
        return _unit(rng.normal(size=self.cfg.dim))

    def record(self, rng, rel: int, subject: np.ndarray, frame: int, own: np.ndarray,
               value: int) -> np.ndarray:
        c = self.cfg
        coef = c.common_norm / np.sqrt(c.n_common) + c.common_spread * rng.normal(size=c.n_common)
        fr = c.frame_norm * (np.sqrt(1.0 - c.frame_interaction) * self.frame[rel, frame]
                             + np.sqrt(c.frame_interaction) * own)
        noise = c.noise_norm * rng.normal(size=c.dim) / np.sqrt(c.dim)
        return coef @ self.common + self.relation[rel] + subject + fr + self.values[rel, value] + noise


def make_store(world: World, rng: np.random.Generator, relations, pool: str,
               template: bool = False, twins: bool = False) -> dict:
    """One simulated store with its pair table. ``pool`` selects the half of
    every value pool (``fit`` or ``eval``). ``template``: one frame per
    relation and no frame variation at all."""
    cfg = world.cfg
    lo = 0 if pool == "fit" else POOL
    rows: list[np.ndarray] = []
    tab = {k: [] for k in ("ia", "ib", "category", "relation", "seen", "kind",
                           "pair_shares_value")}
    twin_a, twin_b = [], []

    def put(vec) -> int:
        rows.append(vec)
        return len(rows) - 1

    def pair(i, j, cat, rel, shares=False):
        tab["ia"].append(i); tab["ib"].append(j); tab["category"].append(cat)
        tab["relation"].append(int(rel)); tab["seen"].append(bool(world.seen[rel]))
        tab["kind"].append("person" if world.person[rel] else "place")
        tab["pair_shares_value"].append(bool(shares))

    def pick_frame() -> int:
        return 0 if template else int(rng.integers(cfg.n_frames))

    for rel in relations:
        n_diff = 0 if template else int(round(cfg.diff_frame_share * cfg.keys_per_relation))
        twin_keys = set(rng.choice(cfg.keys_per_relation,
                                   size=min(cfg.twins_per_relation, cfg.keys_per_relation),
                                   replace=False).tolist()) if twins else set()
        for k in range(cfg.keys_per_relation):
            subj = world.subject(rng)
            v_old, v_new = (lo + rng.choice(POOL, size=2, replace=False)).tolist()
            f_old = pick_frame()
            own_old = world.own_frame_part(rng)
            if k < n_diff:
                f_new = int((f_old + 1 + rng.integers(cfg.n_frames - 1)) % cfg.n_frames)
                own_new = world.own_frame_part(rng)
                cat = ic.VERSION_DIFF
            else:
                f_new, own_new, cat = f_old, own_old, ic.VERSION_SAME
            x_old = world.record(rng, rel, subj, f_old, own_old, v_old)
            i_old = put(x_old)
            i_new = put(world.record(rng, rel, subj, f_new, own_new, v_new))
            pair(i_old, i_new, cat, rel)
            if k in twin_keys and cfg.n_frames > 1:
                f_tw = int((f_old + 1 + rng.integers(cfg.n_frames - 1)) % cfg.n_frames)
                twin_a.append(x_old)
                twin_b.append(world.record(rng, rel, subj, f_tw, world.own_frame_part(rng), v_old))
            for _ in range(cfg.lookalikes_per_key):
                lam = cfg.lookalike_subject_similarity
                s2 = lam * subj + np.sqrt(1.0 - lam ** 2) * world.subject(rng)
                if rng.random() < cfg.lookalike_value_share:
                    shares = "old" if rng.random() < 0.5 else "new"
                    v_l = v_old if shares == "old" else v_new
                    cat_l = ic.LOOK_OLD if shares == "old" else ic.LOOK_NEW
                else:
                    shares, cat_l = "none", ic.LOOK_NONE
                    v_l = v_old
                    while v_l in (v_old, v_new):
                        v_l = int(lo + rng.integers(POOL))
                i_l = put(world.record(rng, rel, s2, pick_frame(), world.own_frame_part(rng), v_l))
                pair(i_l, i_old, cat_l, rel, shares == "old")
                pair(i_l, i_new, cat_l, rel, shares == "new")
        for _ in range(cfg.uniques_per_relation):
            put(world.record(rng, rel, world.subject(rng), pick_frame(),
                             world.own_frame_part(rng), int(lo + rng.integers(POOL))))
    V = np.vstack(rows)
    A = np.vstack(twin_a) if twin_a else np.zeros((0, cfg.dim))
    B = np.vstack(twin_b) if twin_b else np.zeros((0, cfg.dim))
    if cfg.unit_normalise:
        V, A, B = _unit(V), _unit(A), _unit(B)
    return {"V": V, "table": {k: np.asarray(v) for k, v in tab.items()}, "twins": (A, B)}


# ── today's screen, refitted on the simulated template store ─────────────────
def fit_today_screen(template: dict, cfg: BedConfig) -> GeoIdentityScreen:
    """``geo_artifact.main`` step by step on simulated data: whitening = mean +
    top principal directions of the store; probe = balanced logistic on
    ``|d_hat|`` of version pairs against same-relation other-subject pairs;
    anchors = the joint zero-false-positive staircase; scales = feature
    standard deviations. Differences from the committed fitter: the logistic
    is this repository's numpy one, the pool is the labelled pairs (the
    simulation has no cosine pool and no NLI), and the whitening is fitted on
    the simulated template store."""
    V, t = template["V"], template["table"]
    mean = V.mean(axis=0)
    n_comp = max(1, int(round(cfg.abtt_share * cfg.dim)))
    _, _, vt = np.linalg.svd(V - mean, full_matrices=False)
    comps = vt[:n_comp]
    yy = np.isin(t["category"], ic.POSITIVE_CATEGORIES)
    probe = ic.AbsProfileProbe().fit(V[t["ia"]], V[t["ib"]], yy.astype(float))
    art0 = GeoIdentityScreen(probe.w, probe.b, mean, comps, 0.0, 0.0, 1.0, 1.0)
    F = np.array([art0.margins_pair(V[i], V[j]) for i, j in zip(t["ia"], t["ib"])])
    s_w, s_p = float(F[:, 0].std(ddof=1)), float(F[:, 1].std(ddof=1))
    best = (-1.0, None)
    for t_w in np.unique(np.quantile(F[:, 0], np.linspace(0, 1, 200))):
        m = F[:, 0] >= t_w
        neg = F[m & ~yy, 1]
        t_p = float(neg.max()) + 1e-12 if len(neg) else -np.inf
        rec = float(((F[:, 1] > t_p) & m & yy).sum() / max(yy.sum(), 1))
        if rec > best[0]:
            best = (rec, (float(t_w), t_p))
    T_w, T_p = best[1]
    return GeoIdentityScreen(probe.w, probe.b, mean, comps, T_w, T_p, s_w, s_p)


# ── one run ──────────────────────────────────────────────────────────────────
CELLS = tuple((frame, seen, kind)
              for frame in ("same", "diff")
              for seen in ("seen", "unseen")
              for kind in ("place", "person", "all"))


def build_scorers(cfg: BedConfig, template: dict, dev: dict, eval_store: dict) -> tuple[dict, dict]:
    screen = fit_today_screen(template, cfg)
    base = ic.abtt_transforms(screen.abtt_mean, screen.abtt_components)
    scorers: dict = {
        "raw_cos": ic.TransformedCosine([], "raw_cos"),
        "today_whitened_cos": ic.GeoScreenColumn(screen, "cos_w_margin"),
        "today_probe": ic.GeoScreenColumn(screen, "probe_margin"),
        "today_screen": ic.GeoScreenColumn(screen, "score"),
    }
    td = dev["table"]
    lab = np.isin(td["category"], ic.POSITIVE_CATEGORIES + ic.NEGATIVE_CATEGORIES)
    y = np.isin(td["category"], ic.POSITIVE_CATEGORIES)[lab].astype(float)
    # control: today's probe DESIGN given the reworded calibration data
    scorers["abs_probe_refit_on_dev"] = ic.AbsProfileProbe(name="abs_probe_refit_on_dev").fit(
        dev["V"][td["ia"][lab]], dev["V"][td["ib"][lab]], y)
    fitted = ic.fit_candidates(dev["V"], td, twins=dev["twins"], base=base,
                               k_frame=cfg.k_frame, k_value=cfg.k_value)
    scorers.update(fitted["scorers"])
    scorers.update(ic.store_scorers(eval_store["V"], base=base, fitted=fitted,
                                    k=cfg.k_neighbours))
    return scorers, {"frame_rank": fitted["frame"].rank if fitted["frame"] else 0,
                     "value_rank": fitted["value"].rank,
                     "today_anchor": {"T_w": screen.T_w, "T_p": screen.T_p}}


def _cell_masks(table: dict) -> dict:
    cat, seen, kind = table["category"], table["seen"], table["kind"]
    neg = np.isin(cat, ic.NEGATIVE_CATEGORIES)
    out = {}
    for frame, s, k in CELLS:
        stratum = (seen == (s == "seen")) & ((kind == k) if k != "all" else True)
        pos = stratum & (cat == (ic.VERSION_SAME if frame == "same" else ic.VERSION_DIFF))
        out[f"{frame}/{s}/{k}"] = (pos, stratum & neg)
    return out


def run_once(cfg: BedConfig, seed: int) -> dict:
    """One simulated run. Returns, per scorer and cell, AUROC and recall at
    zero false positives of that cell's version pairs against the look-alike
    pairs of the same stratum; for today's screen also the accept rates at its
    own frozen anchor (tau = 0). A simulation, not a measurement."""
    rng = np.random.default_rng(seed)
    world = World(cfg, rng)
    seen_rel = np.flatnonzero(world.seen)
    template = make_store(world, rng, seen_rel, "fit", template=True)
    dev = make_store(world, rng, seen_rel, "fit", twins=True)
    ev = make_store(world, rng, np.arange(world.n_rel), "eval")
    scorers, info = build_scorers(cfg, template, dev, ev)
    t = ev["table"]
    masks = _cell_masks(t)
    out: dict = {"simulation": True, "seed": int(seed), "info": info,
                 "n_records": {"template": int(len(template["V"])), "dev": int(len(dev["V"])),
                               "eval": int(len(ev["V"]))},
                 "scorers": {}}
    for name, sc in scorers.items():
        s = np.asarray(sc.score_pairs(ev["V"], t["ia"], t["ib"]), dtype=np.float64)
        cells = {c: {"auroc": ic.auroc(s[p], s[n]),
                     "recall_at_zero_fp": ic.recall_at_zero_fp(s[p], s[n]),
                     "n_pos": int(p.sum()), "n_neg": int(n.sum())}
                 for c, (p, n) in masks.items()}
        entry = {"cells": cells}
        if name == "today_screen":
            acc = {}
            for frame, cat in (("same", ic.VERSION_SAME), ("diff", ic.VERSION_DIFF)):
                for sn in ("seen", "unseen"):
                    m = (t["category"] == cat) & (t["seen"] == (sn == "seen"))
                    acc[f"version_{frame}/{sn}"] = float((s[m] >= 0).mean())
            negm = np.isin(t["category"], ic.NEGATIVE_CATEGORIES)
            for sn in ("seen", "unseen"):
                for flag, nm in ((True, "same_value"), (False, "other_value")):
                    m = negm & (t["seen"] == (sn == "seen")) & (t["pair_shares_value"] == flag)
                    acc[f"lookalike_{nm}/{sn}"] = float((s[m] >= 0).mean()) if m.any() else float("nan")
            entry["accept_rate_at_frozen_anchor"] = acc
        out["scorers"][name] = entry
    raw = np.asarray(scorers["raw_cos"].score_pairs(ev["V"], t["ia"], t["ib"]))
    out["raw_cosine_median"] = {
        f"{c}/{k}": float(np.median(raw[(t["category"] == c) & (t["kind"] == k)]))
        for c in sorted(set(t["category"].tolist())) for k in ("place", "person")
        if ((t["category"] == c) & (t["kind"] == k)).any()}
    return out


def _aggregate(runs: list[dict]) -> dict:
    agg: dict = {"simulation": True, "n_seeds": len(runs), "scorers": {}}
    for name in runs[0]["scorers"]:
        cells = {}
        for c in runs[0]["scorers"][name]["cells"]:
            cells[c] = {}
            for metric in ("auroc", "recall_at_zero_fp"):
                x = np.array([r["scorers"][name]["cells"][c][metric] for r in runs])
                cells[c][metric] = {"mean": float(np.nanmean(x)), "min": float(np.nanmin(x)),
                                    "max": float(np.nanmax(x))}
        entry = {"cells": cells}
        if "accept_rate_at_frozen_anchor" in runs[0]["scorers"][name]:
            keys = runs[0]["scorers"][name]["accept_rate_at_frozen_anchor"]
            entry["accept_rate_at_frozen_anchor"] = {
                k: float(np.nanmean([r["scorers"][name]["accept_rate_at_frozen_anchor"][k]
                                     for r in runs])) for k in keys}
        agg["scorers"][name] = entry
    agg["raw_cosine_median"] = {
        k: float(np.mean([r["raw_cosine_median"][k] for r in runs if k in r["raw_cosine_median"]]))
        for k in runs[0]["raw_cosine_median"]}
    agg["info"] = {"frame_rank": runs[0]["info"]["frame_rank"],
                   "value_rank": runs[0]["info"]["value_rank"],
                   "n_records": runs[0]["n_records"]}
    return agg


def run(cfg: BedConfig = BedConfig(), seeds=DEFAULT_SEEDS) -> dict:
    return _aggregate([run_once(cfg, s) for s in seeds])


def sweep(base: BedConfig = BedConfig(), seeds=DEFAULT_SEEDS,
          grid=SWEEP + SWEEP_ADDED) -> dict:
    out = {"simulation": True, "disclaimer": DISCLAIMER,
           "defaults": dataclasses.asdict(base), "seeds": list(seeds),
           "default": run(base, seeds), "sweep": []}
    for knob, values in grid:
        for v in values:
            cfg = dataclasses.replace(base, **{knob: v})
            out["sweep"].append({"knob": knob, "value": v, "result": run(cfg, seeds)})
    return out


# ── tables ───────────────────────────────────────────────────────────────────
SHORT = {
    "raw_cos": "raw cos", "today_whitened_cos": "today: whitened cos",
    "today_probe": "today: probe", "today_screen": "today: screen (min)",
    "abs_probe_refit_on_dev": "today's probe design, refit on dev",
    "value_complement_cos": "value-complement cos",
    "frame_removed_cos": "frame-removed cos",
    "frame_value_removed_cos": "frame+value-removed cos",
    "energy_probe": "energy probe (3 features)",
    "abs_probe_after_frame_removal": "abs probe after frame removal",
    "local_centered_cos": "local centering",
    "local_scaled_cos": "local scaling (CSLS)",
    "local_centered_value_removed_cos": "local centering + value removal",
}


def _fmt(cell: dict, metric: str, spread: bool = True) -> str:
    m = cell[metric]
    return f"{m['mean']:.2f} ({m['min']:.2f}–{m['max']:.2f})" if spread else f"{m['mean']:.2f}"


def tables_markdown(res: dict) -> str:
    d = res["default"]
    L = ["# Synthetic bed — tables (SIMULATION, not evidence)", "", DISCLAIMER, "",
         f"Seeds: {res['seeds']}. Every cell is the mean over the seeds; brackets give the "
         "lowest and highest seed. Simulated numbers only.", "",
         "Simulated store sizes (records): " + json.dumps(d["info"]["n_records"]) +
         f"; fitted ranks in the simulation: frame {d['info']['frame_rank']}, "
         f"value {d['info']['value_rank']}.", "",
         "## S1. Simulated raw cosine, median by pair category (scale check of the simulation)",
         "", "| category | place-like value | person-like value |", "| --- | --- | --- |"]
    cats = sorted({k.split("/")[0] for k in d["raw_cosine_median"]})
    for c in cats:
        L.append(f"| {c} | {d['raw_cosine_median'].get(c + '/place', float('nan')):.3f} | "
                 f"{d['raw_cosine_median'].get(c + '/person', float('nan')):.3f} |")
    for metric, title in (("recall_at_zero_fp", "recall at zero false positives"),
                          ("auroc", "AUROC")):
        L += ["", f"## S2. Default setting of the simulation — {title}", "",
              "Version pairs of the cell against the look-alike pairs of the same stratum "
              "(simulated).", "",
              "| scorer | " + " | ".join(f"{f}-frame, {s}, {k}" for f, s, k in CELLS
                                         if k != "all") + " |",
              "| --- |" + " --- |" * 8]
        for name in d["scorers"]:
            L.append(f"| {SHORT.get(name, name)} | " + " | ".join(
                _fmt(d["scorers"][name]["cells"][f"{f}/{s}/{k}"], metric)
                for f, s, k in CELLS if k != "all") + " |")
    acc = d["scorers"]["today_screen"]["accept_rate_at_frozen_anchor"]
    L += ["", "## S3. Today's screen at its own frozen anchor (tau = 0), simulated accept rates",
          "", "The anchor is the zero-false-positive point of the simulated template store; "
          "the table shows what a fixed threshold accepts on the simulated reworded store.", "",
          "| pair group | accepted |", "| --- | --- |"]
    L += [f"| {k} | {v:.2f} |" for k, v in acc.items()]
    names = list(d["scorers"])
    for cell, title in (("diff/seen/all", "different-frame versions, seen relations"),
                        ("diff/unseen/all", "different-frame versions, unseen relations"),
                        ("same/seen/all", "same-frame versions, seen relations"),
                        ("same/unseen/all", "same-frame versions, unseen relations")):
        L += ["", f"## S4. Sensitivity of the simulation — recall at zero false positives, {title}",
              "", "One knob changed at a time; simulated means over the seeds. The rows for "
              "value_axis_sparsity, n_frames and keys_per_relation were added after the "
              "first run was looked at (reasons in synthetic_bed.py); the defaults were "
              "not changed.", "",
              "| setting | " + " | ".join(SHORT.get(n, n) for n in names) + " |",
              "| --- |" + " --- |" * len(names)]
        L.append("| default | " + " | ".join(
            _fmt(d["scorers"][n]["cells"][cell], "recall_at_zero_fp", False) for n in names) + " |")
        for row in res["sweep"]:
            L.append(f"| {row['knob']} = {row['value']} | " + " | ".join(
                _fmt(row["result"]["scorers"][n]["cells"][cell], "recall_at_zero_fp", False)
                for n in names) + " |")
    L += ["", DISCLAIMER, ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=DISCLAIMER)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--seeds", type=int, default=len(DEFAULT_SEEDS),
                    help="number of the fixed seeds to use")
    args = ap.parse_args(argv)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = sweep(seeds=DEFAULT_SEEDS[: args.seeds])
    (out_dir / "synthetic_bed_results.json").write_text(
        json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / "SYNTHETIC_TABLES.md").write_text(tables_markdown(res), encoding="utf-8")
    print(DISCLAIMER)
    print(f" wrote {out_dir / 'synthetic_bed_results.json'} and SYNTHETIC_TABLES.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

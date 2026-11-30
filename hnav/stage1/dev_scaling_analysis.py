#!/usr/bin/env python3
"""Raw cosine against locally scaled similarities on the calibration stores.

OFFLINE TIER, DEVELOPMENT DATA ONLY (``sh_6k`` + ``sh_32k``). No model, no
vectors, no network: everything is read from committed files.

    stage0_results/conflict_pairs/audit_candidates_cos080.jsonl.gz
        every unordered pair of a store at raw cosine >= 0.80 (campaign
        embeddings), with fact ids and parser fields
    stage0_results/conflict_pairs/audit_candidates_cos080.summary.json
        store sizes
    In-Episode-Knowledge/.../Conflict_Resolution.json
        the fact list (``context``) of each store, parsed with the validated
        parser into (key, serial, value). The ``questions`` / ``answers``
        keys are never read.
    stage0_results/conflict_pairs/gold_conflict_dataset.jsonl.gz
        ``gold_update`` labels, for one sensitivity row. Read only.

Lines of other subsets are skipped before they are parsed.

Question. Does a similarity rescaled by the two records' neighbourhoods
separate the two versions of one key (same key, different value: POSITIVE)
from the other pairs of the store, and in particular from look-alikes (same
relation, different subject: HARD NEGATIVE), better than raw cosine does?

Truncation, and how it is handled. Only pairs at cosine >= 0.80 are committed,
so a record's neighbourhood is known down to 0.80 and not below. Every scaled
score here is therefore the FLOORED variant of ``hnav/core/local_scaling.py``
(``floor=0.80``): a similarity below the floor counts as the floor. Under that
definition tonight's numbers are exact, not approximate (asserted against the
dense implementation in the tests), and every pair below 0.80 has floored CSLS
and floored margin <= 0 and is no candidate for the rank score. Relative to
the unfloored quantity the bias has a known direction: the floored r(x) is an
UPPER bound on the true mean neighbour similarity, so records in sparse
regions are lifted LESS than unfloored scaling would lift them. Tonight's
figures understate what scaling does for sparse pairs, and say nothing about
unfloored scores of pairs below 0.80; both need the vectors.

k. Declared before any number was looked at: k = 5 primary, k = 3 and k = 10
as sensitivity. The usual k = 10 was not made primary because the median
record has 3 (sh_6k) and 7 (sh_32k) known neighbours at >= 0.80. A record with
fewer than k known neighbours has its missing ones filled with the floor.

Run:  python3 hnav/stage1/dev_scaling_analysis.py
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hnav.adapters.mab_adapter import explode_facts  # noqa: E402
from hnav.core.local_scaling import threshold_pair_budget  # noqa: E402
from hnav.labeling.conflict_analysis import parse  # noqa: E402
from hnav.stage1 import select_threshold_rule as sel  # noqa: E402

PAIRS_DIR = REPO / "stage0_results" / "conflict_pairs"
CANDIDATES = PAIRS_DIR / "audit_candidates_cos080.jsonl.gz"
CAND_SUMMARY = PAIRS_DIR / "audit_candidates_cos080.summary.json"
GOLD = PAIRS_DIR / "gold_conflict_dataset.jsonl.gz"
DATA = REPO / "In-Episode-Knowledge/INEP-KNOW/MemoryAgentBench/data/Conflict_Resolution.json"
OUT_DIR = REPO / "stage0_results" / "dev_method" / "scaling"

SUBSETS = sel.CALIBRATION                    # ("sh_6k", "sh_32k") — nothing else
FLOOR = 0.80
K_PRIMARY, K_SENSITIVITY = 5, (3, 10)
SIGMA_MIN = 1e-3
BUDGET_PRIMARY, BUDGET_SENSITIVITY = 0.5, (0.25, 1.0)   # pairs per record
SIGMA_C = 1.0
FIXED_RAW = (0.88, 0.90, 0.94)               # pool floor, grid floor, operating point
MIN_POS_FOR_RELATION_ROW = 10

# Relations whose value is a person, by the meaning of the relation (the
# value names a human being). Fixed here by reading the relation list, before
# any score was computed. "was performed by" (people and bands) and
# "was developed by" (mostly organisations) are NOT counted as person-valued.
PERSON_RELATIONS = frozenset({
    "The name of the current head of the | government is ",
    "The name of the current head of state in | is ",
    "The chief executive officer of | is ",
    "The author of | is ",
    "| was founded by ",
    "The chairperson of | is ",
    "| is married to ",
    "| was created by ",
    "The director of | is ",
    "The head coach of | is ",
    "|'s child is ",
    "The Governor of | is ",
    "The mother of | is ",
    "The father of | is ",
})

SCORES = ("raw_cosine", "csls", "local_margin", "local_z", "neg_mutual_rank")
SCORE_FORMULA = {
    "raw_cosine": "s(a,b)",
    "csls": "2 s(a,b) - r_k(a) - r_k(b), r_k = mean of the k nearest (floored)",
    "local_margin": "min over x in (a,b) of s(a,b) - mean of x's k nearest OTHER neighbours (floored)",
    "local_z": "min over x of (s(a,b) - mu_x) / max(sigma_x, 1e-3), mu/sigma over x's k nearest (floored)",
    "neg_mutual_rank": "-max(rank_a(b), rank_b(a)), rank = number of strictly closer neighbours",
}


# ── loading ──────────────────────────────────────────────────────────────────
def load_records(subset: str) -> dict:
    """id -> (key, serial, value) for EVERY fact of the store's context. Only
    the ``context`` string of the item is touched."""
    data = json.loads(DATA.read_text(encoding="utf-8"))
    for it in data:
        name = (it["metadata"]["qa_pair_ids"][0].rsplit("_no", 1)[0]
                .replace("factconsolidation_", ""))
        if name == subset:
            context = it["context"]
            break
    else:
        raise SystemExit(f"subset {subset} not found in {DATA.name}")
    recs = {}
    for serial, text in explode_facts(context):
        p = parse(text)
        recs[f"fact:{serial}"] = ((None, serial, text) if p is None
                                  else ((p[0], p[1]), serial, p[2]))
    return recs


def load_pairs(subset: str, path: Path = CANDIDATES) -> list[dict]:
    if subset not in SUBSETS:
        raise SystemExit(f" REFUSED: {subset} is not a calibration subset {SUBSETS}.")
    tag = f'"subset": "{subset}"'
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if tag not in line:
                continue                      # other subsets: never parsed
            r = json.loads(line)
            pm = r["parser_metadata"]
            pa, pb = pm["fact_a_parsed"], pm["fact_b_parsed"]
            both = bool(pm["both_parse"])
            rows.append({
                "pair_id": r["pair_id"], "a": r["fact_a_id"], "b": r["fact_b_id"],
                "cos": float(r["cosine_similarity"]),
                "positive": bool(both and pm["same_key"] and not pm["same_object"]),
                "duplicate": bool(both and pm["same_key"] and pm["same_object"]),
                "hard_negative": bool(both and pm["same_relation"]
                                      and not pm["same_subject"]),
                "relation": pa["relation"] if both and pm["same_relation"] else None,
                "_parsed": (pa, pb),
            })
    return rows


def load_gold_update(subset: str) -> dict:
    """pair_id -> (gold_update, tier) for one calibration subset."""
    tag = f'"subset": "{subset}"'
    out = {}
    with gzip.open(GOLD, "rt", encoding="utf-8") as fh:
        for line in fh:
            if tag not in line:
                continue
            r = json.loads(line)
            out[r["pair_id"]] = (bool(r["gold_update"]), r["tier"])
    return out


def check_consistency(pairs: list[dict], records: dict) -> None:
    """The parser fields committed with the pairs and the records parsed from
    the context must be the same facts."""
    for p in pairs:
        for rid, parsed in zip((p["a"], p["b"]), p["_parsed"]):
            rec = records[rid]
            want = (None if parsed is None
                    else ((parsed["relation"], parsed["subject"]), parsed["object"]))
            got = None if rec[0] is None else (rec[0], rec[2])
            if want != got:
                raise SystemExit(f"record {rid} disagrees with the committed "
                                 f"parser fields: {want} vs {got}")
        if p["positive"] != sel.is_true_pair(p["a"], p["b"], records):
            raise SystemExit(f"label mismatch on {p['pair_id']}")


# ── scores on the truncated pair graph (floored variant) ─────────────────────
def neighbour_lists(pairs: list[dict]) -> dict:
    """id -> known similarities (>= floor), sorted descending."""
    nb = defaultdict(list)
    for p in pairs:
        if p["cos"] < FLOOR:
            raise ValueError("a pair below the floor is in the table")
        nb[p["a"]].append(p["cos"])
        nb[p["b"]].append(p["cos"])
    return {k: np.sort(np.asarray(v))[::-1] for k, v in nb.items()}


def _top_filled(vals: np.ndarray, k_eff: int) -> np.ndarray:
    """The k_eff largest of ``vals`` (descending), missing ones = floor."""
    top = vals[:k_eff]
    if len(top) < k_eff:
        top = np.concatenate([top, np.full(k_eff - len(top), FLOOR)])
    return top


def _without_one(vals: np.ndarray, s: float) -> np.ndarray:
    """``vals`` (descending) with ONE occurrence of s removed."""
    i = int(np.searchsorted(-vals, -s, side="left"))
    if i >= len(vals) or vals[i] != s:
        raise ValueError("pair similarity not found in its record's list")
    return np.delete(vals, i)


def score_pairs(pairs: list[dict], n_records: int, k: int) -> dict:
    """All scores for every pair of one store. Returns name -> np.ndarray in
    pair order. Floored at ``FLOOR``; see the module docstring."""
    nb = neighbour_lists(pairs)
    k_r = min(k, n_records - 1)
    k_m = min(k, n_records - 2)
    r = {x: float(_top_filled(v, k_r).mean()) for x, v in nb.items()}
    stats = {x: (float(_top_filled(v, k_r).mean()),
                 max(float(_top_filled(v, k_r).std()), SIGMA_MIN))
             for x, v in nb.items()}
    out = {n: np.empty(len(pairs)) for n in SCORES}
    for i, p in enumerate(pairs):
        a, b, s = p["a"], p["b"], p["cos"]
        out["raw_cosine"][i] = s
        out["csls"][i] = 2 * s - r[a] - r[b]
        m, z, rk = [], [], []
        for x in (a, b):
            others = _without_one(nb[x], s)
            m.append(s - float(_top_filled(others, k_m).mean()))
            z.append((s - stats[x][0]) / stats[x][1])
            rk.append(int((nb[x] > s).sum()))
        out["local_margin"][i] = min(m)
        out["local_z"][i] = min(z)
        out["neg_mutual_rank"][i] = -max(rk)
    return out


def neighbourhood_means(pairs: list[dict], records: dict, k: int) -> np.ndarray:
    """Floored r_k for EVERY record of the store, including those with no
    known neighbour (r = floor)."""
    nb = neighbour_lists(pairs)
    k_r = min(k, len(records) - 1)
    return np.array([float(_top_filled(nb[x], k_r).mean()) if x in nb else FLOOR
                     for x in records])


# ── metrics ──────────────────────────────────────────────────────────────────
def auroc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    """P(pos > neg) + 0.5 P(pos == neg), by average ranks."""
    if not len(pos) or not len(neg):
        return None
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    u = ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def recall_at_zero_fp(pos: np.ndarray, neg: np.ndarray) -> float | None:
    """Share of positives strictly above the best negative."""
    if not len(pos):
        return None
    return float((pos > neg.max()).mean()) if len(neg) else 1.0


def at_threshold(score: np.ndarray, pos_mask: np.ndarray, t: float) -> dict:
    acc = score >= t
    tp = int((acc & pos_mask).sum())
    n_pos = int(pos_mask.sum())
    return {"threshold": float(t), "n_accepted": int(acc.sum()),
            "true_accepted": tp, "false_accepted": int(acc.sum()) - tp,
            "recall": tp / n_pos if n_pos else None,
            "precision": tp / int(acc.sum()) if acc.any() else None}


def block(score, pos, neg_rest, neg_hard, thresholds: dict) -> dict:
    out = {
        "n_pos": int(pos.sum()), "n_rest": int(neg_rest.sum()),
        "n_hard_negative": int(neg_hard.sum()),
        "auroc_vs_rest": auroc(score[pos], score[neg_rest]),
        "auroc_vs_hard_negative": auroc(score[pos], score[neg_hard]),
        "recall_at_zero_fp_vs_rest": recall_at_zero_fp(score[pos], score[neg_rest]),
    }
    universe = pos | neg_rest                 # counts stay inside the slice
    for name, t in thresholds.items():
        out[name] = at_threshold(score[universe], pos[universe], t)
    return out


def analyse_store(subset: str, pairs: list[dict], records: dict, k: int,
                  gold: dict | None = None) -> dict:
    n = len(records)
    sc = score_pairs(pairs, n, k)
    pos = np.array([p["positive"] for p in pairs])
    hard = np.array([p["hard_negative"] for p in pairs])
    rest = ~pos
    rel = np.array([p["relation"] or "" for p in pairs])
    person = np.array([r in PERSON_RELATIONS for r in rel])

    r_all = neighbourhood_means(pairs, records, k)
    deg = np.array([0] * (n - len(neighbour_lists(pairs)))
                   + [len(v) for v in neighbour_lists(pairs).values()])
    res = {"subset": subset, "n_records": n, "n_pairs": len(pairs), "k": k,
           "n_positive": int(pos.sum()), "n_hard_negative": int(hard.sum()),
           "n_duplicate": int(sum(p["duplicate"] for p in pairs)),
           "known_neighbours": {
               "records_with_none": int((deg == 0).sum()),
               "median": float(np.median(deg)),
               "share_with_fewer_than_k": float((deg < k).mean())},
           "r_k_floored": {"mean": float(r_all.mean()), "std": float(r_all.std())},
           "scores": {}}

    sigma_thr = float(r_all.mean() + SIGMA_C * r_all.std())
    for name in SCORES:
        s = sc[name]
        thr = {}
        for m in (BUDGET_PRIMARY,) + BUDGET_SENSITIVITY:
            thr[f"budget_{m}"] = threshold_pair_budget(s, n, m)
        if name == "raw_cosine":
            thr["sigma_rule"] = sigma_thr
            for t in FIXED_RAW:
                thr[f"fixed_{t}"] = t
        overall = block(s, pos, rest, hard, thr)
        zero_fp_t = float(s[rest].max())
        by_type = {}
        for label, mask in (("person_valued", person), ("other", ~person & (rel != ""))):
            b = block(s, pos & mask, rest & mask, hard & mask, thr)
            # recall of this slice's positives above the STORE's best negative
            b["recall_above_store_best_negative"] = (
                float((s[pos & mask] > zero_fp_t).mean()) if (pos & mask).any() else None)
            by_type[label] = b
        by_rel = {}
        for rname in sorted(set(rel[pos])):
            mask = rel == rname
            if int((pos & mask).sum()) < MIN_POS_FOR_RELATION_ROW:
                continue
            b = block(s, pos & mask, rest & mask, hard & mask, thr)
            b["recall_above_store_best_negative"] = float((s[pos & mask] > zero_fp_t).mean())
            b["person_valued"] = rname in PERSON_RELATIONS
            by_rel[rname] = b
        entry = {"formula": SCORE_FORMULA[name], "overall": overall,
                 "by_value_type": by_type, "by_relation": by_rel}
        if gold is not None:
            g = np.array([gold.get(p["pair_id"], (False, "missing"))[0] for p in pairs])
            quarantined = np.array([gold.get(p["pair_id"], (False, "missing"))[1]
                                    in ("discovered_unverified", "missing")
                                    for p in pairs])
            entry["gold_update_sensitivity"] = {
                "n_pos": int(g.sum()), "n_excluded": int(quarantined.sum()),
                "auroc_vs_rest": auroc(s[g], s[~g & ~quarantined]),
                "recall_at_zero_fp_vs_rest": recall_at_zero_fp(s[g], s[~g & ~quarantined])}
        res["scores"][name] = entry
    res["_score_arrays"] = sc
    return res


def run_selection(stores: dict, score_arrays: dict) -> dict:
    """The selection rule of ``select_threshold_rule`` per score, pooled over
    the calibration stores as the campaign pools them. STORE-LEVEL and
    SCREEN-ONLY: every pair of the store at or above the threshold is linked,
    with no page restriction, no slot probe and no NLI check. It measures the
    screen's own false links, not the method's harm."""
    raw_pool = np.concatenate([score_arrays[s]["raw_cosine"] for s in stores])
    out = {}
    for name in SCORES:
        pool = np.concatenate([score_arrays[s][name] for s in stores])
        grid = (list(sel.DEFAULT_GRID) if name == "raw_cosine"
                else sel.equivalent_grid(sel.DEFAULT_GRID, raw_pool, pool))
        tables = {s: ([(p["a"], p["b"], float(v))
                       for p, v in zip(pairs, score_arrays[s][name])], recs)
                  for s, (pairs, recs) in stores.items()}
        r = sel.select_operating_point(tables, grid)
        cells = [{"raw_grid_point": g0, **{k: v for k, v in c.items()}}
                 for g0, c in zip(sel.DEFAULT_GRID, r["cells"])]
        out[name] = {"status": r["status"], "fallback": r["fallback"],
                     "chosen_threshold": r["chosen"]["threshold"] if r["chosen"] else None,
                     "chosen": r["chosen"], "least_harm": r["least_harm"],
                     "cells": cells}
    return out


# ── report ───────────────────────────────────────────────────────────────────
def _f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}"


def _short(rel: str) -> str:
    return rel.replace("|", "X").strip()


# The reading below was written on 25 November 2026 from the numbers this
# script produced. It is tied to them by READING_FINGERPRINT: if any reported
# figure changes, the summary says the reading is stale instead of repeating it.
READING_FINGERPRINT = "6a8e2e18fb804eb3"
READING = """\
All figures are measured on template sentences of the two calibration stores, with the floored
scores, at the store level. Nothing here is a measurement of the method (no page, no probe, no
NLI check), and nothing here is a measurement on reworded sentences.

**Does scaling help? Yes, on every overall measure, on both stores.**

- *Ranking.* AUROC against look-alikes (same relation, different subject) rises from 0.9856 to
  0.9970 (CSLS) on sh_6k and from 0.9905 to 0.9992 on sh_32k; the local margin gives 0.9966 and
  0.9989. The share of version pairs above the store's best-scoring other pair rises from 7.5 %
  to 70.6 % (sh_6k) and from 0.7 % to 20.1 % (sh_32k).
- *At the rule-derived threshold* (0.5 pairs per record): recall rises from 98.1 % to 100 %
  (sh_6k) and from 92.5 % to 98.9 % (sh_32k), with fewer false acceptances (71 to 68; 383 to
  329). The rule itself gives different raw thresholds for the two stores (0.8793 and 0.9096),
  as intended. At the stricter budget of 0.25 pairs per record recall is 66 % against 71 %
  (sh_6k) and 66 % against 69 % (sh_32k) with 8 against 1 and 29 against 6 false acceptances.
- CSLS and the leave-the-partner-out margin are equivalent within noise. The z-score and the
  mutual rank are worse than both and are not worth carrying further: the rank admits many
  ties, the z-score is unstable where a record has few known neighbours.
- The conclusion does not depend on k (3, 5, 10) or on taking labels from the audited dataset.

**For which relations.** The gain is concentrated where raw cosine is weakest, the
person-valued relations. On sh_32k their AUROC against look-alikes of the same slice goes from
0.9299 to 0.9979, and their recall at the budget threshold from 78.4 % to 98.2 %; the other
relations go from 97.4 % to 99.2 %. Per relation at the budget threshold on sh_32k: "was
founded by" 72 % to 100 %, "is married to" 75 % to 100 %, "The author of" 86 % to 100 %, "was
created by" 58 % to 97 %, "The director of" 70 % to 90 %, "'s child is" 73 % to 100 %, and
among the others "is famous for" 67 % to 100 %, "was performed by" 72 % to 100 %, "is employed
by" 75 % to 100 %. At the strict budget (0.25) person-valued recall doubles (23 % to 43 % on
sh_6k, 24 % to 50 % on sh_32k).

**Where it hurts.**

- *Relations whose subjects are themselves near-duplicates.* A version pair that sits among
  look-alike subjects (England / United Kingdom / Great Britain; numbered product series) is in
  a dense neighbourhood and is penalised with it. On sh_32k at the budget threshold: "The name
  of the current head of state in" 100 % to 80 %, "was developed by" 100 % to 87.5 % (CSLS; the
  margin keeps 100 %), "The company that produced" 100 % to 91.7 % (CSLS) and 83.3 % (margin).
  These rows have 10 to 24 positives each.
- *At the strict budget the non-person relations lose a little* (sh_32k: 80.6 % to 75.0 %):
  scaling moves recall from place-valued to person-valued relations; the total rises.
- *Loose thresholds and the grouping step.* In the store-level deletion simulation, at an equal
  number of accepted pairs, the scaled scores cause about twice as many harmful deletions as
  raw cosine in the loose part of the grid (at the 0.88 point: 390 for raw cosine, 906 for
  CSLS), although they accept more true pairs. The false pairs raw cosine accepts lie inside a
  few dense template cliques; the false pairs a scaled score accepts are spread over many
  records, and each one joins two keys. In the strict part the order reverses (0.94 point: 42
  against 17, recall 76 % against 81 %; 0.96 point: 10 against 4). Scaling therefore does not
  remove the key-erasure failure and makes it worse if it is used to loosen the screen without
  a guard on group formation.
- *No score reaches zero harmful deletions at any grid point* in that simulation; the selection
  rule returns its flagged fallback for all five. This is expected for a first screen alone and
  is the reason the later stages exist; it also shows the fallback case is not hypothetical.

**What is not shown and must be measured with vectors.**

- Reworded pairs (the audit's second failure). CSLS and the margin are unchanged when every
  similarity of a store drops by the same amount, which is the property wanted, but rewording
  does not lower similarities uniformly. No committed file holds a store of reworded sentences
  with all pairwise similarities; the claim that scaling recovers reworded pairs is an
  inference, not a measurement.
- Unfloored scores. Below 0.80 nothing is known. The floor biases against scaling for sparse
  records (they are lifted less), but an unfloored score can also lift a false pair of two
  isolated records from below 0.80; that risk cannot be seen here.
- Whitened cosine. The method's screen uses the ABTT-whitened cosine, not raw cosine. Whitening
  already removes part of the template direction; the gain of scaling on top of it may be
  smaller than the gain over raw cosine shown here.
- The page. The method links records of one retrieved page (50 facts), not of the whole store.
  Whether neighbourhoods are taken from the page or from the store is a design choice with
  different numbers; the store is the natural choice because a page holds too few neighbours.
"""


def _rounded(x):
    """Floats to 6 decimals, so the fingerprint does not move with the last
    bits of a numpy build."""
    if isinstance(x, float):
        return round(x, 6)
    if isinstance(x, dict):
        return {k: _rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_rounded(v) for v in x]
    return x


def figures_fingerprint(result: dict) -> str:
    return hashlib.sha256(json.dumps(_rounded(result), sort_keys=True)
                          .encode()).hexdigest()[:16]


def render(result: dict) -> str:
    L = []
    A = L.append
    A("# Thresholds from a store's own similarity distribution: what the committed pairs show")
    A("")
    A("Produced by `hnav/stage1/dev_scaling_analysis.py` from committed files only; no model, no "
      "vectors. Development data only: `sh_6k` and `sh_32k`, reported per store, never pooled "
      "(the selection rule in the last table pools counts over the two stores as the campaign "
      "does). `sh_64k` lines of the input files are skipped unparsed.")
    A("")
    A("## What is compared")
    A("")
    A("- **Positive:** the two records share subject and relation and differ in value (parser "
      "fields; all 160 / 835 such pairs of the two stores lie above cosine 0.80).")
    A("- **Rest:** every other pair of the store at raw cosine >= 0.80. **Hard negative:** same "
      "relation, different subject.")
    A("- **Scores** (functions in `hnav/core/local_scaling.py`, floored at 0.80):")
    for n in SCORES:
        A(f"  - `{n}`: {SCORE_FORMULA[n]}")
    A(f"- **k = {result['k_primary']}** (declared before the numbers were seen); "
      f"k = {', '.join(str(k) for k in K_SENSITIVITY)} as sensitivity.")
    A(f"- **Rule-derived threshold (pair budget):** the score of the ceil(m N)-th best pair of the "
      f"store, N records, m = {BUDGET_PRIMARY} pairs per record (m = "
      f"{', '.join(str(b) for b in BUDGET_SENSITIVITY)} as sensitivity). m is a declared "
      "constant, not fitted; no label enters the rule. For raw cosine a second rule is shown: "
      f"mean + {SIGMA_C:g} standard deviation of the records' floored r_k.")
    A("")
    A("## Truncation")
    A("")
    A("Only pairs at raw cosine >= 0.80 are committed. The scores are therefore the **floored** "
      "variant (a similarity below 0.80 counts as 0.80). For that variant the numbers below are "
      "exact; every pair below 0.80 has floored CSLS and margin <= 0 and is no candidate for the "
      "rank score, so the counts of false acceptances are complete wherever the threshold is "
      "above 0. Against the unfloored scores the bias has one direction: the floored r(x) is an "
      "upper bound on the true mean neighbour similarity, so a record in a sparse region is "
      "lifted less than it would be. The figures understate the effect of scaling on sparse "
      "pairs, and they cannot show an unfloored score lifting a pair from below 0.80 (true or "
      "false). A record with fewer than k known neighbours has the missing ones set to 0.80.")
    A("")
    A("| store | records | pairs >= 0.80 | positives | hard negatives | records with no known "
      "neighbour | median known neighbours | share with fewer than k |")
    A("|---|---|---|---|---|---|---|---|")
    for s in SUBSETS:
        r = result["stores"][s]
        kn = r["known_neighbours"]
        A(f"| {s} | {r['n_records']} | {r['n_pairs']} | {r['n_positive']} | "
          f"{r['n_hard_negative']} | {kn['records_with_none']} | {kn['median']:g} | "
          f"{_pct(kn['share_with_fewer_than_k'])} % |")
    A("")
    for s in SUBSETS:
        r = result["stores"][s]
        A(f"## {s}: overall")
        A("")
        A("| score | AUROC vs rest | AUROC vs hard negatives | recall at zero false positives | "
          f"budget threshold (m={BUDGET_PRIMARY}) | recall there | false accepted there | precision |")
        A("|---|---|---|---|---|---|---|---|")
        for n in SCORES:
            o = r["scores"][n]["overall"]
            b = o[f"budget_{BUDGET_PRIMARY}"]
            A(f"| {n} | {_f(o['auroc_vs_rest'], 4)} | {_f(o['auroc_vs_hard_negative'], 4)} | "
              f"{_pct(o['recall_at_zero_fp_vs_rest'])} % | {_f(b['threshold'], 4)} | "
              f"{_pct(b['recall'])} % | {b['false_accepted']} | {_pct(b['precision'])} % |")
        A("")
        o = r["scores"]["raw_cosine"]["overall"]
        A("Raw cosine at fixed numbers and at the second rule: "
          + "; ".join(f"{t}: recall {_pct(o[f'fixed_{t}']['recall'])} %, "
                      f"{o[f'fixed_{t}']['false_accepted']} false" for t in FIXED_RAW)
          + f"; sigma rule ({_f(o['sigma_rule']['threshold'], 4)}): recall "
            f"{_pct(o['sigma_rule']['recall'])} %, {o['sigma_rule']['false_accepted']} false.")
        A("")
        A("Budget sensitivity (recall % / false accepted):")
        A("")
        A("| score | " + " | ".join(f"m = {m}" for m in sorted((BUDGET_PRIMARY,) + BUDGET_SENSITIVITY)) + " |")
        A("|---|---|---|---|")
        for n in SCORES:
            o = r["scores"][n]["overall"]
            A(f"| {n} | " + " | ".join(
                f"{_pct(o[f'budget_{m}']['recall'])} / {o[f'budget_{m}']['false_accepted']}"
                for m in sorted((BUDGET_PRIMARY,) + BUDGET_SENSITIVITY)) + " |")
        A("")
        A(f"### {s}: by value type")
        A("")
        A("Recall of the slice's positives above the store's best negative (one store-wide "
          "threshold), and at the budget threshold.")
        A("")
        A("| score | slice | positives | AUROC vs hard negatives of the slice | recall at zero "
          "false positives (store-wide) | recall at budget threshold |")
        A("|---|---|---|---|---|---|")
        for n in SCORES:
            for lab in ("person_valued", "other"):
                b = r["scores"][n]["by_value_type"][lab]
                A(f"| {n} | {lab} | {b['n_pos']} | {_f(b['auroc_vs_hard_negative'], 4)} | "
                  f"{_pct(b['recall_above_store_best_negative'])} % | "
                  f"{_pct(b[f'budget_{BUDGET_PRIMARY}']['recall'])} % |")
        A("")
        A(f"### {s}: by relation (relations with at least {MIN_POS_FOR_RELATION_ROW} positives)")
        A("")
        A("Each cell: recall % at zero false positives store-wide / recall % at the budget "
          "threshold. P = person-valued.")
        A("")
        rels = list(r["scores"]["raw_cosine"]["by_relation"])
        A("| relation | P | positives | raw >= 0.94 | " + " | ".join(SCORES) + " |")
        A("|---|---|---|---|" + "---|" * len(SCORES))
        for rn in rels:
            b0 = r["scores"]["raw_cosine"]["by_relation"][rn]
            cells = []
            for n in SCORES:
                b = r["scores"][n]["by_relation"][rn]
                cells.append(f"{_pct(b['recall_above_store_best_negative'])} / "
                             f"{_pct(b[f'budget_{BUDGET_PRIMARY}']['recall'])}")
            A(f"| {_short(rn)} | {'P' if b0['person_valued'] else ''} | {b0['n_pos']} | "
              f"{_pct(b0['fixed_0.94']['recall'])} | " + " | ".join(cells) + " |")
        A("")
    A("## Sensitivity to k (overall)")
    A("")
    A("| store | k | score | AUROC vs rest | AUROC vs hard negatives | recall at zero false "
      "positives | recall / false accepted at budget threshold |")
    A("|---|---|---|---|---|---|---|")
    for s in SUBSETS:
        for k in sorted((result["k_primary"],) + K_SENSITIVITY):
            for n in SCORES[1:]:
                o = result["k_sensitivity"][s][str(k)][n]
                b = o[f"budget_{BUDGET_PRIMARY}"]
                A(f"| {s} | {k} | {n} | {_f(o['auroc_vs_rest'], 4)} | "
                  f"{_f(o['auroc_vs_hard_negative'], 4)} | "
                  f"{_pct(o['recall_at_zero_fp_vs_rest'])} % | {_pct(b['recall'])} % / "
                  f"{b['false_accepted']} |")
    A("")
    A("## Labels from the audited dataset instead of the parser (sensitivity)")
    A("")
    A("Positive = `gold_update` (core and fork tiers); the quarantined `discovered_unverified` "
      "pairs are left out of both sides.")
    A("")
    A("| store | score | positives | AUROC vs rest | recall at zero false positives |")
    A("|---|---|---|---|---|")
    for s in SUBSETS:
        for n in SCORES:
            g = result["stores"][s]["scores"][n]["gold_update_sensitivity"]
            A(f"| {s} | {n} | {g['n_pos']} | {_f(g['auroc_vs_rest'], 4)} | "
              f"{_pct(g['recall_at_zero_fp_vs_rest'])} % |")
    A("")
    A("## The selection rule on the wide grid (store level, screen only)")
    A("")
    A("`hnav/stage1/select_threshold_rule.py`: highest recall with zero harmful deletions, ties "
      "to the stricter threshold; grid 0.80 to 0.96 in steps of 0.02 for raw cosine, and for "
      "each scaled score the grid that admits the same number of pairs at each point. "
      "**This is not the method:** every pair of the whole store at or above the threshold is "
      "linked, with no page restriction, no slot probe and no NLI check, and groups are "
      "connected components. It measures how many harmful deletions the first screen alone "
      "would cause, which is what the later stages then have to remove.")
    A("")
    A("| score | status | chosen threshold | recall | harmful deletions | deletions |")
    A("|---|---|---|---|---|---|")
    for n in SCORES:
        r = result["selection"][n]
        c = r["chosen"] or r["least_harm"]
        A(f"| {n} | {r['status']}{' (fallback)' if r['fallback'] else ''} | "
          f"{_f(r['chosen_threshold'], 4)} | {_pct(c['recall'])} % | {c['n_harmful']} | "
          f"{c['n_deleted']} |")
    A("")
    A("Harmful deletions / recall % at each grid point (raw grid point; scaled scores at the "
      "equivalent point):")
    A("")
    A("| raw grid point | " + " | ".join(SCORES) + " |")
    A("|---|" + "---|" * len(SCORES))
    for i, g0 in enumerate(sel.DEFAULT_GRID):
        A(f"| {g0:.2f} | " + " | ".join(
            f"{result['selection'][n]['cells'][i]['n_harmful']} / "
            f"{_pct(result['selection'][n]['cells'][i]['recall'])}" for n in SCORES) + " |")
    A("")
    A("## Reading")
    A("")
    fp = result["figures_fingerprint"]
    if fp == READING_FINGERPRINT:
        A(READING.strip())
    else:
        A(f"**STALE.** The reading in the script was written for figures with fingerprint "
          f"`{READING_FINGERPRINT}`; this run produced `{fp}`. Rewrite it from the tables above.")
    A("")
    return "\n".join(L)


# ── main ─────────────────────────────────────────────────────────────────────
def compute() -> dict:
    stores, primary, arrays, ksens = {}, {}, {}, {}
    for s in SUBSETS:
        pairs, records = load_pairs(s), load_records(s)
        n_expected = json.loads(CAND_SUMMARY.read_text())["subsets"][s]["n_facts"]
        if len(records) != n_expected:
            raise SystemExit(f"{s}: {len(records)} records, summary says {n_expected}")
        check_consistency(pairs, records)
        gold = load_gold_update(s)
        res = analyse_store(s, pairs, records, K_PRIMARY, gold)
        arrays[s] = res.pop("_score_arrays")
        primary[s] = res
        stores[s] = (pairs, records)
        ksens[s] = {}
        for k in sorted((K_PRIMARY,) + K_SENSITIVITY):
            rk = analyse_store(s, pairs, records, k)
            ksens[s][str(k)] = {n: rk["scores"][n]["overall"] for n in SCORES}
    result = {
        "what": "raw cosine vs floored locally scaled scores on the calibration stores",
        "inputs": {p.relative_to(REPO).as_posix():
                   hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (CANDIDATES, CAND_SUMMARY, GOLD, DATA)},
        "floor": FLOOR, "k_primary": K_PRIMARY, "k_sensitivity_values": list(K_SENSITIVITY),
        "budget_primary": BUDGET_PRIMARY, "sigma_c": SIGMA_C,
        "person_relations": sorted(PERSON_RELATIONS),
        "truncation": "floored variant: exact for floor=0.80; floored r(x) is an upper "
                      "bound on the unfloored r(x), so sparse records are lifted less",
        "stores": primary, "k_sensitivity": ksens,
        "selection": run_selection(stores, arrays),
    }
    result["figures_fingerprint"] = figures_fingerprint(
        {k: result[k] for k in ("stores", "k_sensitivity", "selection")})
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()
    result = compute()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scaling_analysis.json").write_text(
        json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "SCALING_SUMMARY.md").write_text(render(result), encoding="utf-8")
    print(f" wrote {out / 'scaling_analysis.json'}")
    print(f" wrote {out / 'SCALING_SUMMARY.md'}")
    print(f" figures fingerprint {result['figures_fingerprint']}"
          + ("" if result["figures_fingerprint"] == READING_FINGERPRINT
             else "  (READING IS STALE)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

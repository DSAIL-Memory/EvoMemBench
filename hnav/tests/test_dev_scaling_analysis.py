"""hnav/stage1/dev_scaling_analysis.py: the truncated-graph scores against the
dense implementation, the metrics against brute force, the data discipline,
and the committed output against a recomputation."""
from __future__ import annotations

import gzip
import json

import numpy as np
import pytest

from hnav.core import local_scaling as ls
from hnav.labeling.conflict_analysis import parse
from hnav.stage1 import dev_scaling_analysis as d


def clustered_cosines(seed: int, n_clusters: int = 6, per: int = 5, dim: int = 24):
    """Unit vectors in tight clusters, so that many pairs lie above 0.80 and
    many below, and some records have fewer than k neighbours above it."""
    rng = np.random.default_rng(seed)
    V = []
    for c in range(n_clusters):
        centre = rng.normal(size=dim)
        spread = 0.15 + 0.12 * c                  # tight to loose clusters
        for _ in range(per if c else 2):          # one cluster of only two
            V.append(centre + spread * rng.normal(size=dim))
    V = np.asarray(V)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    return V @ V.T


@pytest.mark.parametrize("seed,k", [(0, 3), (1, 5), (2, 10), (3, 2)])
def test_truncated_scores_equal_the_dense_floored_scores(seed, k):
    S = clustered_cosines(seed)
    n = len(S)
    pairs = [{"a": f"f{i}", "b": f"f{j}", "cos": float(S[i, j])}
             for i in range(n) for j in range(i + 1, n) if S[i, j] >= d.FLOOR]
    below = sum(1 for i in range(n) for j in range(i + 1, n) if S[i, j] < d.FLOOR)
    assert len(pairs) > 20 and below > 20          # the truncation is real
    got = d.score_pairs(pairs, n, k)

    f = d.FLOOR
    C = ls.csls(S, k, floor=f)
    M = ls.local_margin(S, k, floor=f, combine="min")
    Z = ls.symmetric(ls.row_zscore(S, k, floor=f, sigma_min=d.SIGMA_MIN), "min")
    R = ls.mutual_rank(S, floor=f)
    for idx, p in enumerate(pairs):
        i, j = int(p["a"][1:]), int(p["b"][1:])
        assert got["raw_cosine"][idx] == S[i, j]
        assert got["csls"][idx] == pytest.approx(C[i, j], abs=1e-12)
        assert got["local_margin"][idx] == pytest.approx(M[i, j], abs=1e-12)
        assert got["local_z"][idx] == pytest.approx(Z[i, j], rel=1e-9, abs=1e-9)
        assert got["neg_mutual_rank"][idx] == -R[i, j]

    # r_k for every record, including records with no known neighbour
    recs = {f"f{i}": None for i in range(n)}
    assert np.allclose(d.neighbourhood_means(pairs, recs, k),
                       ls.knn_mean_similarity(S, k, floor=f))


def test_a_pair_below_the_floor_is_refused():
    with pytest.raises(ValueError):
        d.neighbour_lists([{"a": "x", "b": "y", "cos": 0.79}])


def test_auroc_against_brute_force_with_ties():
    rng = np.random.default_rng(4)
    pos = np.round(rng.normal(1.0, 1.0, 40), 1)    # rounding creates ties
    neg = np.round(rng.normal(0.0, 1.0, 55), 1)
    brute = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (40 * 55)
    assert d.auroc(pos, neg) == pytest.approx(brute)
    assert d.auroc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert d.auroc(np.array([0.0]), np.array([1.0])) == 0.0
    assert d.auroc(np.array([1.0, 1.0]), np.array([1.0])) == 0.5
    assert d.auroc(np.array([]), neg) is None


def test_recall_metrics_closed_form():
    pos = np.array([0.99, 0.95, 0.91, 0.85])
    neg = np.array([0.93, 0.80, 0.93])
    assert d.recall_at_zero_fp(pos, neg) == 0.5    # strictly above 0.93
    assert d.recall_at_zero_fp(np.array([0.93]), neg) == 0.0      # a tie is not above
    score = np.concatenate([pos, neg])
    mask = np.array([True] * 4 + [False] * 3)
    a = d.at_threshold(score, mask, 0.93)
    assert (a["n_accepted"], a["true_accepted"], a["false_accepted"]) == (4, 2, 2)
    assert a["recall"] == 0.5 and a["precision"] == 0.5


def test_slice_counts_stay_inside_the_slice():
    score = np.array([0.9, 0.8, 0.95, 0.99])
    pos = np.array([True, False, False, False])
    rest = np.array([False, True, False, False])   # 0.95 and 0.99 are outside
    b = d.block(score, pos, rest, rest, {"t": 0.85})
    assert b["t"]["n_accepted"] == 1 and b["t"]["false_accepted"] == 0


# ── data discipline ──────────────────────────────────────────────────────────
def test_only_calibration_subsets_and_other_lines_are_never_parsed(tmp_path):
    assert d.SUBSETS == ("sh_6k", "sh_32k")
    with pytest.raises(SystemExit):
        d.load_pairs("sh_64k")
    with pytest.raises(SystemExit):
        d.load_pairs("sh_262k")
    good = {"pair_id": "sh_6k:1-2", "subset": "sh_6k", "fact_a_id": "fact:1",
            "fact_b_id": "fact:2", "cosine_similarity": 0.9,
            "parser_metadata": {
                "fact_a_parsed": {"relation": "| is married to ", "subject": "A", "object": "B"},
                "fact_b_parsed": {"relation": "| is married to ", "subject": "A", "object": "C"},
                "both_parse": True, "same_key": True, "same_relation": True,
                "same_subject": True, "same_object": False}}
    p = tmp_path / "c.jsonl.gz"
    with gzip.open(p, "wt", encoding="utf-8") as fh:
        fh.write('{"pair_id": "sh_64k:1-2", "subset": "sh_64k", THIS IS NOT JSON\n')
        fh.write(json.dumps(good) + "\n")
    rows = d.load_pairs("sh_6k", p)                # the broken line was skipped
    assert len(rows) == 1 and rows[0]["positive"] and not rows[0]["hard_negative"]
    assert rows[0]["relation"] == "| is married to "


def test_person_relations_are_real_parser_relations():
    for rel in d.PERSON_RELATIONS:
        pre, mid = rel.split("|")
        got = parse(f"{pre}Some Subject{mid}Some Person.")
        assert got is not None and got[0] == rel, rel
    assert "| was born in the city of " not in d.PERSON_RELATIONS
    assert "| was performed by " not in d.PERSON_RELATIONS


# ── the committed output ─────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def recomputed():
    return d.compute()


def test_committed_inputs_have_the_documented_counts(recomputed):
    s6, s32 = recomputed["stores"]["sh_6k"], recomputed["stores"]["sh_32k"]
    assert (s6["n_records"], s6["n_pairs"], s6["n_positive"]) == (455, 882, 160)
    assert (s32["n_records"], s32["n_pairs"], s32["n_positive"]) == (2310, 16918, 835)
    assert set(recomputed["stores"]) == {"sh_6k", "sh_32k"}


def test_budget_threshold_admits_the_budget(recomputed):
    for s, n in (("sh_6k", 455), ("sh_32k", 2310)):
        b = recomputed["stores"][s]["scores"]["raw_cosine"]["overall"]["budget_0.5"]
        assert b["n_accepted"] == int(np.ceil(0.5 * n))        # no ties in raw cosine
        assert b["true_accepted"] + b["false_accepted"] == b["n_accepted"]


def test_committed_output_matches_a_recomputation_and_reading_is_current(recomputed):
    committed = json.loads((d.OUT_DIR / "scaling_analysis.json").read_text(encoding="utf-8"))
    assert committed["figures_fingerprint"] == recomputed["figures_fingerprint"]
    assert recomputed["figures_fingerprint"] == d.READING_FINGERPRINT
    md = (d.OUT_DIR / "SCALING_SUMMARY.md").read_text(encoding="utf-8")
    assert "STALE" not in md and md == d.render(recomputed)


def test_selection_cells_at_the_loosest_point_accept_every_pair(recomputed):
    # at raw 0.80 every committed pair is accepted, whatever the score:
    # recall 1 and identical harm for all five scores
    first = [recomputed["selection"][n]["cells"][0] for n in d.SCORES]
    assert all(c["recall"] == 1.0 for c in first)
    assert len({c["n_harmful"] for c in first}) == 1
    assert all(c["n_accepted"] == 882 + 16918 for c in first)

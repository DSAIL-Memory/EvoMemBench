# Deletion rules replayed on the calibration stores: summary

Development measurement of 25 November 2026 for the v2 candidates. Not a result of the
paper. Produced by `hnav/stage1/dev_rule_replay.py` from committed data; every number below
is in `rule_replay.json`, and the full tables (all thresholds, both stand-ins, by relation, by
value type, keys harmed and erased) are in `REPLAY_TABLES.md`. Stores: sh_6k (455 records,
160 superseded) and sh_32k (2,310 records, 835 superseded). sh_64k was not read.

## What was replayed, and what stands in for what

- **Rules.** The eight rules of `hnav/core/supersession.py`. `component` is the shipped rule.
- **Similarity: raw cosine** (Qwen3-Embedding-4B, `audit_candidates_cos080.jsonl.gz`, all
  pairs at 0.80 or above). No whitened cosine, slot-probe score or screen score is committed
  per pair, so the method's own screen is not replayed; the threshold on raw cosine stands in
  for it.
- **Verification.** (a) Committed NLI scores: **none exist** for these pairs, so this stand-in
  is absent. (b) `same_relation`: every pair of two different sentences in the same relation
  template passes; this is the NLI check's measured blindness to the subject, taken to its
  limit, and it is harsher than the real check. (c) `oracle`: a pair passes only with the same
  key and different values; the ceiling.
- **Graph.** One graph over the whole store. The method builds its graph on the retrieved
  pool of one question, so these counts are per store and are not comparable with the
  `n_suppressed_*` of a run. At the method's frozen operating point `component` made no
  harmful deletion on these two stores in the campaign; the harm counted here is what the
  rule would do if the screen and the check let every same-relation look-alike through.
- **Ground truth.** Keys and values from the validated template parser. Superseded = a later
  record of the same key has a different value. Harmful = the key of the deleted record is
  left without its current value.

## Tables under stand-in (b), `same_relation`, raw cosine

Cell: **superseded records deleted / harmful deletions**. `ceiling` is the number of
superseded records deleted under stand-in (c), `oracle`, which is the same for every rule and
has no harmful deletion at any threshold. Same-value deletions are 0 in every cell of both
stores. Neither store has a key with three or more records.

sh_6k (160 superseded records):

| cos >= | cross-key edges | ceiling | component | direct_edge | nearest_partner | nearest_margin | mutual_nearest | best_earlier | one_to_one | nearest_component |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.80 | 557 | 160 | 84 / 210 | 106 / 158 | 160 / 27 | 160 / 22 | 159 / 13 | 154 / 38 | 139 / 75 | 149 / 65 |
| 0.82 | 338 | 160 | 105 / 159 | 120 / 122 | 160 / 24 | 160 / 19 | 159 / 13 | 156 / 33 | 145 / 61 | 153 / 52 |
| 0.84 | 200 | 159 | 123 / 111 | 133 / 88 | 159 / 20 | 159 / 18 | 158 / 13 | 157 / 26 | 149 / 44 | 153 / 44 |
| 0.86 | 112 | 158 | 135 / 73 | 143 / 55 | 158 / 16 | 158 / 14 | 157 / 11 | 156 / 20 | 151 / 32 | 153 / 33 |
| 0.88 | 52 | 157 | 146 / 38 | 148 / 30 | 157 / 10 | 157 / 9 | 156 / 8 | 155 / 14 | 154 / 17 | 153 / 22 |
| 0.90 | 29 | 153 | 149 / 20 | 150 / 17 | 153 / 9 | 153 / 8 | 152 / 7 | 153 / 9 | 153 / 10 | 152 / 13 |
| 0.92 | 13 | 138 | 135 / 12 | 137 / 8 | 138 / 4 | 138 / 4 | 137 / 4 | 138 / 5 | 138 / 6 | 137 / 7 |
| 0.94 | 6 | 118 | 117 / 6 | 118 / 4 | 118 / 3 | 118 / 3 | 117 / 3 | 118 / 3 | 118 / 4 | 117 / 6 |
| 0.96 | 4 | 85 | 85 / 3 | 85 / 3 | 85 / 2 | 85 / 2 | 85 / 2 | 85 / 2 | 85 / 3 | 85 / 3 |

sh_32k (835 superseded records):

| cos >= | cross-key edges | ceiling | component | direct_edge | nearest_partner | nearest_margin | mutual_nearest | best_earlier | one_to_one | nearest_component |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.80 | 13804 | 835 | 234 / 1633 | 348 / 1353 | 827 / 222 | 810 / 154 | 823 / 45 | 781 / 260 | 656 / 597 | 742 / 515 |
| 0.82 | 8354 | 835 | 305 / 1409 | 461 / 1050 | 827 / 181 | 810 / 128 | 823 / 43 | 793 / 216 | 697 / 470 | 753 / 438 |
| 0.84 | 4684 | 832 | 412 / 1113 | 577 / 743 | 825 / 144 | 808 / 107 | 821 / 41 | 810 / 160 | 745 / 341 | 772 / 342 |
| 0.86 | 2424 | 824 | 533 / 779 | 669 / 467 | 817 / 105 | 800 / 85 | 814 / 31 | 808 / 123 | 767 / 241 | 779 / 255 |
| 0.88 | 1136 | 813 | 644 / 476 | 721 / 300 | 809 / 79 | 792 / 66 | 806 / 27 | 804 / 89 | 782 / 154 | 784 / 178 |
| 0.90 | 504 | 792 | 695 / 272 | 748 / 151 | 788 / 38 | 773 / 30 | 785 / 14 | 788 / 46 | 779 / 75 | 771 / 113 |
| 0.92 | 186 | 735 | 686 / 146 | 719 / 69 | 733 / 24 | 719 / 21 | 730 / 13 | 734 / 32 | 731 / 42 | 723 / 68 |
| 0.94 | 44 | 639 | 631 / 43 | 640 / 21 | 640 / 13 | 631 / 13 | 637 / 6 | 640 / 17 | 639 / 19 | 638 / 29 |
| 0.96 | 12 | 465 | 469 / 5 | 470 / 2 | 470 / 2 | 466 / 2 | 468 / 1 | 470 / 2 | 470 / 2 | 470 / 3 |

A count above the ceiling (sh_32k at 0.94 and 0.96) is a superseded record whose own newer
version is below the threshold and which was deleted through a look-alike edge instead.

By value type (stand-in `same_relation`; cell: superseded deleted of superseded in store /
harmful; person-valued = the 13 relations of `PERSON_VALUED` in the script, fixed before any
number was computed):

| store | cos >= | value type | component | nearest_partner | mutual_nearest |
| --- | --- | --- | ---: | ---: | ---: |
| sh_6k | 0.90 | person-valued | 35/42 / 7 | 38/42 / 1 | 37/42 / 1 |
| sh_6k | 0.90 | other-valued | 114/118 / 13 | 115/118 / 8 | 115/118 / 6 |
| sh_6k | 0.94 | person-valued | 17/42 / 2 | 18/42 / 0 | 17/42 / 0 |
| sh_6k | 0.94 | other-valued | 100/118 / 4 | 100/118 / 3 | 100/118 / 3 |
| sh_32k | 0.90 | person-valued | 135/185 / 67 | 160/185 / 6 | 160/185 / 1 |
| sh_32k | 0.90 | other-valued | 560/650 / 205 | 628/650 / 32 | 625/650 / 13 |
| sh_32k | 0.94 | person-valued | 76/185 / 8 | 78/185 / 2 | 78/185 / 1 |
| sh_32k | 0.94 | other-valued | 555/650 / 35 | 563/650 / 11 | 559/650 / 5 |

All rules, all thresholds and the split by relation are in `REPLAY_TABLES.md`.

## What the tables show

1. When look-alikes pass verification, `component` erases keys at every threshold and the
   per-record rules remove most of that harm without losing superseded records:
   `nearest_partner` deletes at least as many superseded records as `component` in every cell
   of both stores (sh_32k at 0.90: 788 against 695, with 38 harmful deletions against 272) and
   stays within 8 records of the ceiling everywhere; `mutual_nearest` has the fewest harmful
   deletions of all rules (sh_32k at 0.90: 14) at a cost of 0 to 4 superseded records against
   `nearest_partner`.
2. No rule reaches zero harmful deletions under this stand-in, and the remainder cannot be
   repaired on the graph: under `nearest_partner`, `nearest_margin` and `mutual_nearest` every
   remaining harmful deletion, in every cell, is the only record of its key
   (`harmful_single_record_key` equals `harmful`), deleted because its closest verified
   partner is a later record about another subject (for example "The capital of Great Britain
   is London." against "The capital of United Kingdom is London.", raw cosine 0.971); that
   case has to be stopped at verification, not at the deletion rule.
3. Several candidates do not help or cost recall: `direct_edge` removes only the transitive
   part and leaves most of the harm (sh_32k at 0.90: 151); `one_to_one`, `nearest_component`
   and `best_earlier` never leave less harm than `nearest_partner` and usually leave more;
   `nearest_margin` at 0.02 lowers harm slightly but loses superseded records (sh_32k at 0.94:
   631 against 640); person-valued relations lose recall from the threshold itself (sh_32k at
   0.94: 78 of 185 under `nearest_partner`, 76 under `component`), which no deletion rule
   changes.

## What this replay cannot say

- Nothing about the real check: with the NLI model and the method's screen far fewer
  look-alike edges exist than under `same_relation`, so the harm counts are an upper stress
  test, not a prediction. Under the `oracle` stand-in every rule gives the same deletions.
- Nothing about keys with three or more versions: neither calibration store has one. On such
  a key `nearest_partner` and `mutual_nearest` can keep a middle version
  (`hnav/tests/test_supersession.py`, the three-version tests); the planned test set has two
  versions per conflicted key.
- Nothing about reworded pairs, whose cosine lies below the same-template range measured here.
- Deleting a subset of `component`'s plan (guaranteed for every rule) does not by itself
  guarantee no new harm. Take a key with records of values v, w, v in that order whose last
  two records are both joined to a later look-alike: `component` deletes both and the first
  record still shows the current value v; a rule that spares the middle record leaves w as
  the newest survivor. This did not occur in the replay (same-value deletions are 0
  everywhere and no key has three records), but it is why harm is measured and not inferred.

## To measure with the real method (GPU machine)

The option is `ReadGate(..., deletion_rule=<rule>)`; the default is byte-identical to the
shipped behaviour. `detector_gap.make_gate` reads `cell.get("deletion_rule", "component")`,
and the frozen cell picks the key up from `thresholds.deletion_rule` of an operating-point
file when it is present (it is absent from every committed one). To replay a candidate with
the real screen and the real NLI scores on the calibration stores, copy
`stage0_results/geometry_filter/geo_operating_point.json` to a new file, add
`"deletion_rule": "nearest_partner"` (then `"mutual_nearest"`) under `thresholds`, and pass
it with `--operating-point` to the same `detector_gap.py` command that produced the committed
calibration run, with `--subsets sh_6k sh_32k`. The selection grid (`--select`) has no rule
axis; that was not built.

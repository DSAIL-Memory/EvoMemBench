# The two fixes together, and the harm that is left: summary

Development measurement of the night of 24–25 November 2026 for the v2 candidates. Not a
result of the paper. Produced by `hnav/stage1/dev_combined_replay.py` from committed data;
every number below is in `combined_replay.json`, and the full tables are in
`COMBINED_TABLES.md`. Stores: sh_6k (455 records, 160 superseded, 133 keys with one record)
and sh_32k (2,310 records, 835 superseded, 632 keys with one record). sh_64k was not read.

## In five sentences

1. The two fixes work together: deciding deletions record by record removes the damage that
   store-relative similarity does under today's grouping rule, and store-relative similarity
   then finds more of the old records, most of all for relations whose value is a person.
2. Together they still do not reach zero wrong deletions in this stress test: at the setting
   that deletes 97 % of the old records, 34 records out of 2,765 are deleted that should have
   stayed, where today's rule with plain cosine never gets above 85 % and deletes 292 wrongly
   at that point.
3. Every wrong deletion that is left is the same case: a fact that has only one record is
   deleted because a later record about a different but similarly named subject says the same
   thing ("The capital of Great Britain is London." against "The capital of United Kingdom is
   London.").
4. Nine ways of telling such a pair from a true old-and-new pair by looking at the other
   records around the two were built and measured; none removes the wrong deletions without
   also giving up about half of the correct ones, and a test shows why none can: some of
   these pairs have no other record near them at all.
5. This test lets every pair of sentences of one template through the verification step, which
   the real method does not, so the counts are a worst case; whether the remaining case
   survives the real screen (which looks at where in the sentence two records differ) has to
   be measured on the GPU day with the vectors.

## What was replayed

- **Similarities.** Raw cosine, CSLS and the local margin (k = 5, floored at 0.80), as in
  `dev_scaling_analysis.py`. The z-score and the mutual rank were left out because
  `SCALING_SUMMARY.md` found them worse than both.
- **Rules.** The eight rules of `hnav/core/supersession.py`. A rule ranks a record's
  partners by the same similarity that set the threshold.
- **Grid.** The raw-cosine grid 0.80 to 0.96; for a scaled score each point is the threshold
  that admits the same number of pairs (`select_threshold_rule.equivalent_grid`, pooled over
  the two stores). A point is named by its raw-cosine value. Two label-free per-store
  thresholds are added: the score of the pair at 0.5 and at 0.25 pairs per record.
- **Verification stand-in.** `same_relation`: every pair of two different sentences in one
  relation template passes. The ceiling uses `oracle`. No NLI score exists for these pairs.
- **Graph.** One graph over the whole store, not over a retrieved page.
- **Check that the data are read the same way.** Before anything is written the script
  recomputes sh_32k at raw cosine 0.90 (component 695 / 272, nearest_partner 788 / 38,
  mutual_nearest 785 / 14, as in `REPLAY_SUMMARY.md`) and the store-level screen-only harm at
  the 0.88 point (390 for raw cosine, 906 for CSLS, as in `SCALING_SUMMARY.md`). All five
  numbers are reproduced; the tests also compare all 144 raw-cosine cells with
  `rule_replay.json`.

Person-valued relations are the 13 of `dev_rule_replay.PERSON_VALUED`. The scaling analysis
used a list of 14 (it also counts "was created by"); numbers by value type here follow the
rule replay and are not comparable to the last digit with `SCALING_SUMMARY.md`.

## 1. Similarity × rule

Cell: **superseded records deleted / harmful deletions**, summed over the two stores (995
superseded records). Same-value deletions are 0 in every cell. Per-store tables, all eight
rules, the split by relation and the per-store budget thresholds are in `COMBINED_TABLES.md`.

| point | raw / component | raw / nearest_partner | raw / mutual_nearest | CSLS / component | CSLS / nearest_partner | CSLS / mutual_nearest | margin / component | margin / mutual_nearest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.80 | 318 / 1843 | 987 / 249 | 982 / 58 | 318 / 1843 | 990 / 250 | 986 / 88 | 318 / 1843 | 983 / 90 |
| 0.84 | 535 / 1224 | 984 / 164 | 979 / 54 | 348 / 1769 | 990 / 243 | 986 / 88 | 357 / 1726 | 983 / 90 |
| 0.88 | 790 / 514 | 966 / 89 | 962 / 35 | 694 / 939 | 990 / 202 | 986 / 87 | 670 / 951 | 983 / 88 |
| 0.90 | 844 / 292 | 941 / 47 | 937 / 21 | 885 / 396 | 989 / 119 | 986 / 73 | 873 / 395 | 981 / 68 |
| 0.92 | 821 / 158 | 871 / 28 | 867 / 17 | 950 / 81 | 963 / 41 | 962 / 34 | 941 / 85 | 953 / 32 |
| 0.94 | 748 / 49 | 758 / 16 | 754 / 9 | 802 / 13 | 803 / 10 | 803 / 9 | 798 / 15 | 799 / 8 |
| 0.96 | 554 / 8 | 555 / 4 | 553 / 3 | 568 / 4 | 568 / 4 | 568 / 4 | 569 / 3 | 569 / 3 |
| 0.5 pairs per record | 846 / 241 | 925 / 41 | 921 / 22 | 927 / 246 | 987 / 88 | 984 / 59 | 911 / 268 | 980 / 53 |
| 0.25 pairs per record | 655 / 21 | 658 / 7 | 655 / 5 | 687 / 5 | 687 / 5 | 687 / 4 | 685 / 5 | 685 / 4 |

The same cells split by value type, **person-valued (227 superseded) ; other-valued (768)**:

| point | raw / component | raw / mutual_nearest | CSLS / component | CSLS / mutual_nearest |
| --- | ---: | ---: | ---: | ---: |
| 0.88 | 173 / 105 ; 617 / 409 | 210 / 4 ; 752 / 31 | 172 / 144 ; 522 / 795 | 225 / 12 ; 761 / 75 |
| 0.90 | 170 / 74 ; 674 / 218 | 197 / 2 ; 740 / 19 | 200 / 70 ; 685 / 326 | 225 / 10 ; 761 / 63 |
| 0.92 | 143 / 35 ; 678 / 123 | 156 / 1 ; 711 / 16 | 205 / 12 ; 745 / 69 | 208 / 4 ; 754 / 30 |
| 0.94 | 93 / 10 ; 655 / 39 | 95 / 1 ; 659 / 8 | 145 / 0 ; 657 / 13 | 145 / 0 ; 658 / 9 |
| 0.96 | 36 / 1 ; 518 / 7 | 36 / 1 ; 517 / 2 | 86 / 0 ; 482 / 4 | 86 / 0 ; 482 / 4 |
| 0.5 pairs per record | 165 / 66 ; 681 / 175 | 189 / 3 ; 732 / 19 | 207 / 46 ; 720 / 200 | 224 / 7 ; 760 / 52 |

Least harm at equal recall (the grid is coarse, so this is the fairest comparison it allows;
cell: harmful deletions, with the recall reached and the point):

| configuration | recall ≥ 95 % | recall ≥ 90 % | recall ≥ 80 % | recall ≥ 75 % |
| --- | ---: | ---: | ---: | ---: |
| raw / component | not reached | not reached | 158 (82.5 %, 0.92) | 49 (75.2 %, 0.94) |
| raw / mutual_nearest | 35 (96.7 %, 0.88) | 21 (94.2 %, 0.90) | 17 (87.1 %, 0.92) | 9 (75.8 %, 0.94) |
| CSLS / component | 81 (95.5 %, 0.92) | 81 (95.5 %, 0.92) | 13 (80.6 %, 0.94) | 13 (80.6 %, 0.94) |
| CSLS / mutual_nearest | 34 (96.7 %, 0.92) | 34 (96.7 %, 0.92) | 9 (80.7 %, 0.94) | 9 (80.7 %, 0.94) |
| margin / mutual_nearest | 32 (95.8 %, 0.92) | 32 (95.8 %, 0.92) | 8 (80.3 %, 0.94) | 8 (80.3 %, 0.94) |

**Selection.** `select_threshold_rule.select_operating_point` simulates the component rule
only, so its criterion (`select`: zero harmful deletions, then highest recall, ties to the
stricter threshold, flagged fallback to least harm) was applied to this replay's own pooled
cells. For all 24 (similarity, rule) combinations the status is `no_zero_harm_point` and the
fallback fires; it picks the 0.96 point every time:

| similarity | rule | point picked (fallback) | threshold in the score's units | recall | harmful | sh_6k | sh_32k |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| raw cosine | component | 0.96 | 0.9600 | 55.7 % | 8 | 85 / 3 | 469 / 5 |
| raw cosine | nearest_partner | 0.96 | 0.9600 | 55.8 % | 4 | 85 / 2 | 470 / 2 |
| raw cosine | mutual_nearest | 0.96 | 0.9600 | 55.6 % | 3 | 85 / 2 | 468 / 1 |
| CSLS | every rule | 0.96 | 0.1869 | 57.1 % | 4 | 117 / 2 | 451 / 2 |
| local margin | every rule | 0.96 | 0.1140 | 57.2 % | 3 | 120 / 2 | 449 / 1 |

(The other raw-cosine rules pick the same point with 4 to 6 harmful deletions; see the tables.)

### What these tables show

1. **The per-record rule is what makes store-relative similarity usable.** Under `component`
   the scaled scores are worse than raw cosine wherever the screen is loose (0.88 point: 939
   harmful against 514; 0.90 point: 396 against 292), as the scaling analysis found. Under
   `mutual_nearest` that blow-up is gone (0.90 point: 73; 0.88 point: 87), and the rule keeps
   99 % recall where `component` has 70 to 89 %.
2. **With a per-record rule, scaling buys recall, not safety.** At equal recall the harm is
   the same within the coarseness of the grid: 34 harmful at 96.7 % (CSLS, 0.92 point) against
   35 at 96.7 % (raw cosine, 0.88 point). At an equal number of admitted pairs scaling has
   more recall and more harm (0.90 point: 986 / 73 against 937 / 21). The reason is in
   section 2: CSLS lifts a pair whose two records have no other close neighbour, and that is
   exactly what a surviving look-alike pair looks like.
3. **Where scaling clearly helps is the strict end and the person-valued relations.** At the
   0.94 point CSLS with `mutual_nearest` deletes 803 superseded records with 9 harmful
   deletions, raw cosine 754 with 9; of the 227 person-valued superseded records it deletes
   145 with no harmful deletion in that slice, raw cosine 95 with 1. At the 0.96 point: 86
   against 36. This is the audit's third failure (person-valued relations lost at a strict
   threshold), and it is repaired without added harm in this replay.
4. **Scaling also rescues `component` at the strict end** (0.92 point: 950 / 81 against
   821 / 158; 0.94 point: 802 / 13 against 748 / 49), but `mutual_nearest` never makes more
   harmful deletions than `component` in any of the 66 cells (three similarities, eleven
   thresholds, two stores), and deletes fewer superseded records in two of them, by one
   record each (raw cosine, sh_32k at 0.96 and sh_6k at 0.25 pairs per record).
5. **The label-free threshold (0.5 pairs per record) lands in the loose region** and is not
   safe under any rule here (CSLS / mutual_nearest: 984 / 59); 0.25 pairs per record is strict
   (687 / 4) and loses a third of the recall. The budget constant decides the outcome more
   than the choice of similarity does.
6. **The residual is the same under every similarity.** Under `nearest_partner`,
   `nearest_margin` and `mutual_nearest`, for all three similarities and all eleven thresholds
   on both stores, every harmful deletion is the only record of its key (harmful deletions on
   keys with more than one record: 0 in all 198 cells; asserted in the tests). At the 0.90
   point with raw cosine and `mutual_nearest` that is 7 of sh_6k's 133 single-record keys and
   14 of sh_32k's 632.
7. **Relations that lose recall under CSLS with a per-record rule** are the ones the scaling
   summary named (near-duplicate subjects): at the 0.90 point on sh_32k, "The capital of" 22 of
   23, "The name of the current head of state in" 9 of 10, "was developed by" 21 of 24, "was
   created by" 30 of 33, "The director of" 9 of 10; all other relations are complete. The harm
   concentrates in relations with few distinct values: "is a citizen of" 15 of the 59 harmful
   deletions, "is associated with the sport of" 11.

## 2. The residual: one record, deleted by another subject's look-alike

**What the pairs are.** At the 0.90 point (raw cosine, `mutual_nearest`) 21 harmful deletions
are left on the two stores; all 21 are listed in `COMBINED_TABLES.md`. In 20 of them the two
records state the **same value** for two different subjects whose names resemble each other:
England / United Kingdom / Great Britain; "Leo Stein" / "Leo Gordon"; "Gala RFC" /
"Galwegians RFC"; "The Walt Disney Company" / "Disney Channel"; two television series of one
broadcaster. Raw cosine of these pairs is 0.917 to 0.993, inside the range of true version
pairs (median 0.964). Under CSLS at the same point there are 73, 61 of them same-value.

**What was built.** `hnav/core/pair_isolation.py`: pure functions of the pair graph and the
serials (no text, no vector, no label). The guard keeps a deletion only if the pair (deleted
record, its best later partner) passes one condition; the neighbourhood is every committed
pair of the store at raw cosine ≥ 0.80, whatever its relation.

| measure | what it asks | AUROC, superseded against harmful deletions (sh_6k / sh_32k; 0.90 point, raw cosine, `nearest_partner`) |
| --- | --- | ---: |
| raw cosine of the pair | (reference) | 0.77 / 0.84 |
| `runner_up_gap`, k = 1 | does the partner beat the best third record of either side | 0.85 / 0.92 |
| `runner_up_gap`, k = 5 | does it beat the mean of the next five | 0.87 / 0.92 |
| `runner_up_ratio` | the same as a ratio above the floor | 0.76 / 0.90 |
| `crowd_count`, band 0.04 | how many third records are within 0.04 of the partner | 0.25 / 0.13 (a crowd means look-alike) |
| `neighbour_jaccard` | do the two records share their other neighbours | 0.38 / 0.27 (sharing means look-alike) |
| number of common neighbours | | 0.35 / 0.20 |
| `profile_gap` | do the common neighbours sit equally near both | 0.58 / 0.45 (no information) |
| `closer_earlier_partner` | does the later record have a closer earlier record of its own | (yes / no; see below) |

**Which of the ideas hold.**

- *Isolation holds as a tendency.* A version pair stands 0.10 to 0.12 above its best third
  record (median); a harmfully deleting pair stands 0.04 above (sh_6k) or below it (sh_32k,
  median −0.01). This is the strongest signal measured.
- *Shared neighbours: the reverse of the first guess.* Two versions of one key share FEWER of
  their neighbours than two look-alikes do (median Jaccard 0.33 and 0.53 against 1.0 and
  0.90). A look-alike pair with the same value sits inside the group of all records with that
  relation and value; two versions with different values sit in two different such groups.
  The signal is weak (AUROC 0.27 to 0.38 read as "sharing means look-alike") and useless as a
  guard: requiring Jaccard ≤ 0.9 removes 154 of 937 correct deletions and leaves 12 of 21
  harmful ones.
- *"The partner has no closer earlier partner"* removes the look-alikes whose later record has
  an older version of its own: with `nearest_partner` at the 0.90 point 941 / 47 becomes
  937 / 34. `mutual_nearest` already contains this condition (the guard changes nothing on
  it: 937 / 21 with and without).
- *Witnesses* (an added idea): a record's neighbours that fail verification with it, for
  example another relation of the same subject, should be shared by two versions and not by
  two subjects. Measured at the 0.90 point: 31 % of the correct pairs and 33 % of the harmful
  ones share a witness (286 of 937 against 7 of 21). No separation; at a floor of 0.80 fewer
  than half of the records have a witness at all.

**As a guard** (pooled over the two stores, `mutual_nearest`, raw cosine; cell: superseded
deleted / harmful; the full sweeps for all three similarities and both base rules are in
`COMBINED_TABLES.md`):

| guard, parameter | 0.84 | 0.88 | 0.90 | 0.92 | 0.94 | 0.96 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 979 / 54 | 962 / 35 | 937 / 21 | 867 / 17 | 754 / 9 | 553 / 3 |
| gap to best third record ≥ 0.00 | 968 / 51 | 954 / 35 | 929 / 21 | 860 / 17 | 750 / 9 | 550 / 3 |
| ≥ 0.02 | 919 / 29 | 906 / 23 | 883 / 16 | 820 / 12 | 721 / 6 | 530 / 2 |
| ≥ 0.04 | 856 / 17 | 843 / 15 | 825 / 11 | 773 / 8 | 684 / 5 | 509 / 1 |
| ≥ 0.05 | 815 / 13 | 803 / 11 | 787 / 9 | 742 / 6 | 656 / 3 | 498 / 0 |
| ≥ 0.06 | 760 / 9 | 755 / 9 | 743 / 8 | 703 / 5 | 621 / 3 | 470 / 0 |
| ≥ 0.10 | 486 / 4 | 486 / 4 | 486 / 4 | 463 / 2 | 416 / 1 | 342 / 0 |
| gap to mean of next five ≥ 0.05 | 936 / 20 | 923 / 18 | 900 / 13 | 834 / 10 | 729 / 7 | 536 / 3 |
| ≥ 0.08 | 821 / 8 | 821 / 8 | 808 / 8 | 753 / 5 | 662 / 4 | 499 / 1 |
| ≥ 0.12 | 505 / 2 | 505 / 2 | 505 / 2 | 505 / 2 | 455 / 1 | 361 / 0 |

**Result, stated plainly: nothing reaches zero harmful deletions on both stores without
losing about half of the recall.**

- The best harmless setting found is raw cosine at the 0.96 point with a gap of at least 0.05
  to the best third record: 498 of 995 superseded records (50.1 %; sh_6k 82 / 0, sh_32k
  416 / 0). Without the guard the same point deletes 553 with 3 harmful. It is fragile in
  both directions: at a gap of 0.04 one harmful deletion is back, and one grid step looser
  (0.94) there are at least 3 for every gap up to 0.06.
- With CSLS or the local margin as the similarity no gap, ratio or crowd guard reaches zero at
  any grid point (least: 2); only the requirement that the two records SHARE neighbours does,
  at 14 % (CSLS) and 38 % (margin) recall. The guards and the scaled scores use the same information: the k = 5 gap
  is the local margin in other words, and "no third record within p" is the k = 1 gap > p.
  Stacking them moves a setting along the same recall-harm curve and does not lift the curve.
- The smallest harm at high recall, any combination: 28 to 29 harmful at ≥ 95 % recall
  (k = 5 gap ≥ 0.04 on raw cosine or CSLS, against 34 to 35 without a guard), 13 at ≥ 90 %
  (k = 5 gap ≥ 0.05, raw cosine, 0.90 point: 900 / 13, against 937 / 21 without), 5 at ≥ 75 %.
  A k = 5 gap guard therefore removes roughly a third of the residual for 4 points of recall;
  that is the whole gain.
- **Why not more.** Of the 21 residual pairs, 2 have no other neighbour above 0.80 on either
  side and 2 more have none on one side (two broadcast series; two football clubs; two rugby
  clubs; two Ford models); to any function of the pair graph these are a clean two-version
  key, and the test `test_two_isolated_pairs_are_indistinguishable_whatever_they_are` states
  this as a property of the module. The others are look-alikes that stand as far above their
  third records as version pairs do (England / United Kingdom head of state: cosine 0.993, gap
  0.041; French Third Republic / France: 0.950, gap 0.075), because the two subjects are near
  synonyms. What separates them from a version pair is *where* the two sentences differ (the
  subject, not the value), and neither the pair graph nor the serials hold that.

## 3. What this cannot show

Everything above is template text, raw cosine among whole-store pairs at ≥ 0.80, and a
verification stand-in that passes every same-relation pair. The method's screen adds the
whitened cosine and the slot probe on the difference vector, then NLI, on a page of one
question; under it the committed calibration run had zero harmful deletions at 0.94.

**Expected to carry over (structural; they do not depend on which score fills the graph):**

| finding | why it should carry | what the run with vectors must measure to confirm |
| --- | --- | --- |
| A per-record rule deletes a subset of `component`'s plan and removes hub and chain erasure | guaranteed by construction (`supersession.py`); measured here for three similarities | harmful deletions and suppressed-stale counts of `component`, `nearest_partner`, `mutual_nearest` under the real screen and NLI on sh_6k and sh_32k at `cos_pair` 0.88 / 0.90 / 0.92 / 0.94 |
| A scaled score must not be combined with `component` at a loose threshold | the false pairs it admits are spread over many records, each joining two keys; a property of local scaling, not of raw cosine | the same grid with the scaled score in place of the cosine pool, both rules |
| Under a per-record rule every remaining harmful deletion is a single-record key | follows from the rule: a record with a newer version of its own has that version as its nearest partner unless a look-alike is nearer | for every harmful deletion of the run: number of records of its key, and the partner that deleted it |
| Isolation guards and scaled scores are one signal | algebra: the k-gap is the local margin | none needed; do not spend a grid axis on both |
| The pair graph cannot separate an isolated look-alike pair from a version pair | proved for the functions here | not a measurement; it sets what the screen must do |

**Artefacts of the stand-in, or unknown until measured:**

| finding here | why it may not hold | what to measure |
| --- | --- | --- |
| The harm counts themselves (21 at the 0.90 point, 9 at 0.94) | the stand-in lets every same-relation pair through; the real screen exists to stop subject-different pairs | the residual pairs listed in `combined_replay.json` (`residual_cases`: 21 for raw cosine and 73 for CSLS at the 0.90 point) pushed through the real screen: whitened cosine, probe score, NLI both directions, per pair. If the probe rejects them the residual is an artefact; if it passes the near-synonym subjects (England / United Kingdom) it is real and will also occur among the look-alikes of the new test set |
| "Scaling buys recall, not safety" | measured at equal counts of admitted pairs on raw cosine; whitening already removes part of the template direction, so both the gain and the added harm of scaling may shrink | CSLS and margin computed on the whitened cosine, unfloored, same rules, same grid |
| Person-valued recall 95 → 145 of 227 at the 0.94 point without harm in the slice | the most useful number here, and the least certain: raw cosine is where person-valued pairs are weakest, the real screen may already recover part of them | recall by value type under the real screen with and without the scaled score, on sh_6k and sh_32k |
| The size of the isolation effect (a k = 5 gap removes a third of the residual) | neighbourhoods are floored at 0.80 and taken over the whole store; 28 of sh_6k's and 73 of sh_32k's records have no known neighbour | the gap computed from full rows of the similarity matrix; page neighbourhood against store neighbourhood |
| The witness idea fails | only witnesses above 0.80 could be seen; other relations of the same subject mostly lie below | the same count with the full matrix (top-k neighbours that fail verification) |
| No selection reaches zero harm; the fallback fires for all 24 combinations | consequence of the stand-in | the selection rule on the real run, with a rule axis (`--select` has none yet) |
| Nothing here concerns reworded pairs | the committed pairs are template sentences | recall on the reworded development pairs for each (similarity, rule) kept |

**For the decision of the GPU day.** Against the three conditions of the night's brief (no harmful
deletion on development data, no loss of recall on sh_6k and sh_32k, more recall on reworded
pairs), this replay supports `mutual_nearest` (or `nearest_partner`) as the deletion rule:
it never makes more harmful deletions than `component` and is within one superseded record
of it or ahead in every cell. It supports a scaled score
only together with such a rule and only if the real screen stops the same-value look-alikes,
because scaling raises their rank. It does not support adding an isolation guard: under the
stand-in it costs recall for a partial reduction, and it cannot reach zero.

## Files

- `hnav/core/pair_isolation.py`: the measures and the guard (pure functions; tests in
  `hnav/tests/test_pair_isolation.py`).
- `hnav/stage1/dev_combined_replay.py`: the replay (tests in
  `hnav/tests/test_dev_combined_replay.py`, which recompute the committed JSON and tables and
  assert the numbers quoted above).
- `combined_replay.json`: all cells; `guard_cells` holds one row per (store, similarity,
  point, base rule, guard, parameter); `residual_cases` lists the remaining harmful deletions
  as sentences.
- `COMBINED_TABLES.md`: generated tables.

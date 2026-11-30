# Thresholds from a store's own similarity distribution: what the committed pairs show

Produced by `hnav/stage1/dev_scaling_analysis.py` from committed files only; no model, no vectors. Development data only: `sh_6k` and `sh_32k`, reported per store, never pooled (the selection rule in the last table pools counts over the two stores as the campaign does). `sh_64k` lines of the input files are skipped unparsed.

## What is compared

- **Positive:** the two records share subject and relation and differ in value (parser fields; all 160 / 835 such pairs of the two stores lie above cosine 0.80).
- **Rest:** every other pair of the store at raw cosine >= 0.80. **Hard negative:** same relation, different subject.
- **Scores** (functions in `hnav/core/local_scaling.py`, floored at 0.80):
  - `raw_cosine`: s(a,b)
  - `csls`: 2 s(a,b) - r_k(a) - r_k(b), r_k = mean of the k nearest (floored)
  - `local_margin`: min over x in (a,b) of s(a,b) - mean of x's k nearest OTHER neighbours (floored)
  - `local_z`: min over x of (s(a,b) - mu_x) / max(sigma_x, 1e-3), mu/sigma over x's k nearest (floored)
  - `neg_mutual_rank`: -max(rank_a(b), rank_b(a)), rank = number of strictly closer neighbours
- **k = 5** (declared before the numbers were seen); k = 3, 10 as sensitivity.
- **Rule-derived threshold (pair budget):** the score of the ceil(m N)-th best pair of the store, N records, m = 0.5 pairs per record (m = 0.25, 1.0 as sensitivity). m is a declared constant, not fitted; no label enters the rule. For raw cosine a second rule is shown: mean + 1 standard deviation of the records' floored r_k.

## Truncation

Only pairs at raw cosine >= 0.80 are committed. The scores are therefore the **floored** variant (a similarity below 0.80 counts as 0.80). For that variant the numbers below are exact; every pair below 0.80 has floored CSLS and margin <= 0 and is no candidate for the rank score, so the counts of false acceptances are complete wherever the threshold is above 0. Against the unfloored scores the bias has one direction: the floored r(x) is an upper bound on the true mean neighbour similarity, so a record in a sparse region is lifted less than it would be. The figures understate the effect of scaling on sparse pairs, and they cannot show an unfloored score lifting a pair from below 0.80 (true or false). A record with fewer than k known neighbours has the missing ones set to 0.80.

| store | records | pairs >= 0.80 | positives | hard negatives | records with no known neighbour | median known neighbours | share with fewer than k |
|---|---|---|---|---|---|---|---|
| sh_6k | 455 | 882 | 160 | 557 | 28 | 2 | 70.3 % |
| sh_32k | 2310 | 16918 | 835 | 13804 | 73 | 6 | 41.0 % |

## sh_6k: overall

| score | AUROC vs rest | AUROC vs hard negatives | recall at zero false positives | budget threshold (m=0.5) | recall there | false accepted there | precision |
|---|---|---|---|---|---|---|---|
| raw_cosine | 0.9851 | 0.9856 | 7.5 % | 0.8793 | 98.1 % | 71 | 68.9 % |
| csls | 0.9967 | 0.9970 | 70.6 % | 0.0240 | 100.0 % | 68 | 70.2 % |
| local_margin | 0.9965 | 0.9966 | 70.0 % | 0.0126 | 100.0 % | 68 | 70.2 % |
| local_z | 0.9898 | 0.9941 | 0.0 % | 0.1279 | 100.0 % | 68 | 70.2 % |
| neg_mutual_rank | 0.9844 | 0.9884 | 0.0 % | -1.0000 | 100.0 % | 119 | 57.3 % |

Raw cosine at fixed numbers and at the second rule: 0.88: recall 98.1 %, 68 false; 0.9: recall 95.6 %, 37 false; 0.94: recall 73.8 %, 8 false; sigma rule (0.8659): recall 98.8 %, 119 false.

Budget sensitivity (recall % / false accepted):

| score | m = 0.25 | m = 0.5 | m = 1.0 |
|---|---|---|---|
| raw_cosine | 66.2 / 8 | 98.1 / 71 | 99.4 / 296 |
| csls | 70.6 / 1 | 100.0 / 68 | 100.0 / 295 |
| local_margin | 70.6 / 1 | 100.0 / 68 | 100.0 / 295 |
| local_z | 66.2 / 8 | 100.0 / 68 | 100.0 / 295 |
| neg_mutual_rank | 98.8 / 21 | 100.0 / 119 | 100.0 / 362 |

### sh_6k: by value type

Recall of the slice's positives above the store's best negative (one store-wide threshold), and at the budget threshold.

| score | slice | positives | AUROC vs hard negatives of the slice | recall at zero false positives (store-wide) | recall at budget threshold |
|---|---|---|---|---|---|
| raw_cosine | person_valued | 44 | 0.9435 | 0.0 % | 95.5 % |
| raw_cosine | other | 116 | 0.9929 | 10.3 % | 99.1 % |
| csls | person_valued | 44 | 0.9991 | 43.2 % | 100.0 % |
| csls | other | 116 | 0.9982 | 81.0 % | 100.0 % |
| local_margin | person_valued | 44 | 0.9988 | 43.2 % | 100.0 % |
| local_margin | other | 116 | 0.9978 | 80.2 % | 100.0 % |
| local_z | person_valued | 44 | 0.9937 | 0.0 % | 100.0 % |
| local_z | other | 116 | 0.9946 | 0.0 % | 100.0 % |
| neg_mutual_rank | person_valued | 44 | 0.9871 | 0.0 % | 100.0 % |
| neg_mutual_rank | other | 116 | 0.9891 | 0.0 % | 100.0 % |

### sh_6k: by relation (relations with at least 10 positives)

Each cell: recall % at zero false positives store-wide / recall % at the budget threshold. P = person-valued.

| relation | P | positives | raw >= 0.94 | raw_cosine | csls | local_margin | local_z | neg_mutual_rank |
|---|---|---|---|---|---|---|---|---|
| X is a citizen of |  | 14 | 92.9 | 7.1 / 100.0 | 92.9 / 100.0 | 92.9 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |
| X is associated with the sport of |  | 19 | 100.0 | 15.8 / 100.0 | 89.5 / 100.0 | 89.5 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |
| X was created in the country of |  | 11 | 100.0 | 54.5 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |

## sh_32k: overall

| score | AUROC vs rest | AUROC vs hard negatives | recall at zero false positives | budget threshold (m=0.5) | recall there | false accepted there | precision |
|---|---|---|---|---|---|---|---|
| raw_cosine | 0.9900 | 0.9905 | 0.7 % | 0.9096 | 92.5 % | 383 | 66.8 % |
| csls | 0.9989 | 0.9992 | 20.1 % | 0.0266 | 98.9 % | 329 | 71.5 % |
| local_margin | 0.9985 | 0.9989 | 19.2 % | 0.0144 | 99.0 % | 328 | 71.6 % |
| local_z | 0.9975 | 0.9980 | 0.0 % | 0.1729 | 98.7 % | 331 | 71.3 % |
| neg_mutual_rank | 0.9963 | 0.9970 | 0.0 % | -1.0000 | 98.3 % | 607 | 57.5 % |

Raw cosine at fixed numbers and at the second rule: 0.88: recall 97.4 %, 1377 false; 0.9: recall 94.9 %, 593 false; 0.94: recall 76.5 %, 58 false; sigma rule (0.8875): recall 96.3 %, 1011 false.

Budget sensitivity (recall % / false accepted):

| score | m = 0.25 | m = 0.5 | m = 1.0 |
|---|---|---|---|
| raw_cosine | 65.7 / 29 | 92.5 / 383 | 97.5 / 1496 |
| csls | 68.5 / 6 | 98.9 / 329 | 100.0 / 1475 |
| local_margin | 68.1 / 9 | 99.0 / 328 | 100.0 / 1475 |
| local_z | 67.1 / 18 | 98.7 / 331 | 99.5 / 1479 |
| neg_mutual_rank | 96.4 / 74 | 98.3 / 607 | 99.8 / 1641 |

### sh_32k: by value type

Recall of the slice's positives above the store's best negative (one store-wide threshold), and at the budget threshold.

| score | slice | positives | AUROC vs hard negatives of the slice | recall at zero false positives (store-wide) | recall at budget threshold |
|---|---|---|---|---|---|
| raw_cosine | person_valued | 218 | 0.9299 | 0.0 % | 78.4 % |
| raw_cosine | other | 617 | 0.9977 | 1.0 % | 97.4 % |
| csls | person_valued | 218 | 0.9979 | 4.1 % | 98.2 % |
| csls | other | 617 | 0.9995 | 25.8 % | 99.2 % |
| local_margin | person_valued | 218 | 0.9967 | 3.7 % | 97.7 % |
| local_margin | other | 617 | 0.9994 | 24.6 % | 99.5 % |
| local_z | person_valued | 218 | 0.9956 | 0.0 % | 96.8 % |
| local_z | other | 617 | 0.9988 | 0.0 % | 99.4 % |
| neg_mutual_rank | person_valued | 218 | 0.9950 | 0.0 % | 96.3 % |
| neg_mutual_rank | other | 617 | 0.9975 | 0.0 % | 99.0 % |

### sh_32k: by relation (relations with at least 10 positives)

Each cell: recall % at zero false positives store-wide / recall % at the budget threshold. P = person-valued.

| relation | P | positives | raw >= 0.94 | raw_cosine | csls | local_margin | local_z | neg_mutual_rank |
|---|---|---|---|---|---|---|---|---|
| The author of X is | P | 43 | 53.5 | 0.0 / 86.0 | 4.7 / 100.0 | 4.7 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |
| The capital of X is |  | 23 | 69.6 | 0.0 / 95.7 | 0.0 / 95.7 | 0.0 / 95.7 | 0.0 / 95.7 | 0.0 / 91.3 |
| The chairperson of X is | P | 12 | 33.3 | 0.0 / 66.7 | 0.0 / 100.0 | 0.0 / 91.7 | 0.0 / 91.7 | 0.0 / 91.7 |
| The chief executive officer of X is | P | 15 | 53.3 | 0.0 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |
| The company that produced X is |  | 12 | 75.0 | 0.0 / 100.0 | 0.0 / 91.7 | 0.0 / 83.3 | 0.0 / 91.7 | 0.0 / 91.7 |
| The director of X is | P | 10 | 10.0 | 0.0 / 70.0 | 0.0 / 90.0 | 0.0 / 90.0 | 0.0 / 90.0 | 0.0 / 90.0 |
| The headquarters of X is located in the city of |  | 22 | 100.0 | 0.0 / 100.0 | 40.9 / 100.0 | 36.4 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |
| The name of the current head of state in X is | P | 10 | 80.0 | 0.0 / 100.0 | 0.0 / 80.0 | 0.0 / 80.0 | 0.0 / 80.0 | 0.0 / 80.0 |
| The name of the current head of the X government is | P | 13 | 92.3 | 0.0 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |
| The official language of X is |  | 17 | 94.1 | 0.0 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |
| The type of music that X plays is |  | 19 | 100.0 | 0.0 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |
| The univeristy where X was educated is |  | 24 | 91.7 | 0.0 / 100.0 | 4.2 / 100.0 | 4.2 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |
| X died in the city of |  | 15 | 80.0 | 0.0 / 100.0 | 13.3 / 100.0 | 13.3 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |
| X is a citizen of |  | 96 | 94.8 | 0.0 / 100.0 | 17.7 / 100.0 | 14.6 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |
| X is affiliated with the religion of |  | 56 | 94.6 | 7.1 / 100.0 | 28.6 / 100.0 | 28.6 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |
| X is associated with the sport of |  | 75 | 98.7 | 2.7 / 100.0 | 45.3 / 100.0 | 41.3 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |
| X is employed by |  | 12 | 41.7 | 0.0 / 75.0 | 33.3 / 100.0 | 33.3 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |
| X is famous for |  | 12 | 8.3 | 0.0 / 66.7 | 0.0 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |
| X is located in the continent of |  | 25 | 100.0 | 0.0 / 100.0 | 20.0 / 100.0 | 20.0 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |
| X is married to | P | 28 | 35.7 | 0.0 / 75.0 | 14.3 / 100.0 | 10.7 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |
| X plays the position of |  | 37 | 100.0 | 0.0 / 100.0 | 5.4 / 100.0 | 8.1 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |
| X speaks the language of |  | 16 | 100.0 | 0.0 / 100.0 | 50.0 / 100.0 | 43.8 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |
| X was born in the city of |  | 14 | 100.0 | 0.0 / 100.0 | 64.3 / 100.0 | 64.3 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |
| X was created by | P | 33 | 33.3 | 0.0 / 57.6 | 9.1 / 97.0 | 9.1 / 97.0 | 0.0 / 93.9 | 0.0 / 87.9 |
| X was created in the country of |  | 41 | 100.0 | 0.0 / 100.0 | 41.5 / 100.0 | 39.0 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |
| X was developed by |  | 24 | 75.0 | 0.0 / 100.0 | 16.7 / 87.5 | 16.7 / 100.0 | 0.0 / 91.7 | 0.0 / 87.5 |
| X was founded by | P | 36 | 16.7 | 0.0 / 72.2 | 0.0 / 100.0 | 0.0 / 100.0 | 0.0 / 97.2 | 0.0 / 100.0 |
| X was performed by |  | 29 | 41.4 | 0.0 / 72.4 | 27.6 / 100.0 | 27.6 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |
| X was written in the language of |  | 10 | 100.0 | 0.0 / 100.0 | 80.0 / 100.0 | 80.0 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |
| X worked in the city of |  | 10 | 100.0 | 0.0 / 100.0 | 40.0 / 100.0 | 40.0 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |
| X works in the field of |  | 13 | 84.6 | 0.0 / 100.0 | 30.8 / 100.0 | 30.8 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |
| X's child is | P | 11 | 18.2 | 0.0 / 72.7 | 0.0 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 | 0.0 / 100.0 |

## Sensitivity to k (overall)

| store | k | score | AUROC vs rest | AUROC vs hard negatives | recall at zero false positives | recall / false accepted at budget threshold |
|---|---|---|---|---|---|---|
| sh_6k | 3 | csls | 0.9972 | 0.9974 | 65.0 % | 100.0 % / 68 |
| sh_6k | 3 | local_margin | 0.9970 | 0.9970 | 65.6 % | 100.0 % / 68 |
| sh_6k | 3 | local_z | 0.9912 | 0.9947 | 0.0 % | 100.0 % / 68 |
| sh_6k | 3 | neg_mutual_rank | 0.9844 | 0.9884 | 0.0 % | 100.0 % / 119 |
| sh_6k | 5 | csls | 0.9967 | 0.9970 | 70.6 % | 100.0 % / 68 |
| sh_6k | 5 | local_margin | 0.9965 | 0.9966 | 70.0 % | 100.0 % / 68 |
| sh_6k | 5 | local_z | 0.9898 | 0.9941 | 0.0 % | 100.0 % / 68 |
| sh_6k | 5 | neg_mutual_rank | 0.9844 | 0.9884 | 0.0 % | 100.0 % / 119 |
| sh_6k | 10 | csls | 0.9959 | 0.9956 | 68.1 % | 99.4 % / 69 |
| sh_6k | 10 | local_margin | 0.9959 | 0.9955 | 64.4 % | 99.4 % / 69 |
| sh_6k | 10 | local_z | 0.9907 | 0.9946 | 2.5 % | 100.0 % / 68 |
| sh_6k | 10 | neg_mutual_rank | 0.9844 | 0.9884 | 0.0 % | 100.0 % / 119 |
| sh_32k | 3 | csls | 0.9991 | 0.9994 | 15.8 % | 99.5 % / 324 |
| sh_32k | 3 | local_margin | 0.9986 | 0.9990 | 15.2 % | 98.6 % / 332 |
| sh_32k | 3 | local_z | 0.9954 | 0.9958 | 0.0 % | 98.1 % / 336 |
| sh_32k | 3 | neg_mutual_rank | 0.9963 | 0.9970 | 0.0 % | 98.3 % / 607 |
| sh_32k | 5 | csls | 0.9989 | 0.9992 | 20.1 % | 98.9 % / 329 |
| sh_32k | 5 | local_margin | 0.9985 | 0.9989 | 19.2 % | 99.0 % / 328 |
| sh_32k | 5 | local_z | 0.9975 | 0.9980 | 0.0 % | 98.7 % / 331 |
| sh_32k | 5 | neg_mutual_rank | 0.9963 | 0.9970 | 0.0 % | 98.3 % / 607 |
| sh_32k | 10 | csls | 0.9983 | 0.9987 | 28.9 % | 98.8 % / 330 |
| sh_32k | 10 | local_margin | 0.9979 | 0.9984 | 27.1 % | 98.4 % / 333 |
| sh_32k | 10 | local_z | 0.9983 | 0.9988 | 1.0 % | 98.9 % / 329 |
| sh_32k | 10 | neg_mutual_rank | 0.9963 | 0.9970 | 0.0 % | 98.3 % / 607 |

## Labels from the audited dataset instead of the parser (sensitivity)

Positive = `gold_update` (core and fork tiers); the quarantined `discovered_unverified` pairs are left out of both sides.

| store | score | positives | AUROC vs rest | recall at zero false positives |
|---|---|---|---|---|
| sh_6k | raw_cosine | 160 | 0.9825 | 7.5 % |
| sh_6k | csls | 160 | 0.9958 | 70.6 % |
| sh_6k | local_margin | 160 | 0.9953 | 70.0 % |
| sh_6k | local_z | 160 | 0.9892 | 0.0 % |
| sh_6k | neg_mutual_rank | 160 | 0.9810 | 0.0 % |
| sh_32k | raw_cosine | 829 | 0.9886 | 0.7 % |
| sh_32k | csls | 829 | 0.9983 | 19.5 % |
| sh_32k | local_margin | 829 | 0.9978 | 18.0 % |
| sh_32k | local_z | 829 | 0.9968 | 0.0 % |
| sh_32k | neg_mutual_rank | 829 | 0.9944 | 0.0 % |

## The selection rule on the wide grid (store level, screen only)

`hnav/stage1/select_threshold_rule.py`: highest recall with zero harmful deletions, ties to the stricter threshold; grid 0.80 to 0.96 in steps of 0.02 for raw cosine, and for each scaled score the grid that admits the same number of pairs at each point. **This is not the method:** every pair of the whole store at or above the threshold is linked, with no page restriction, no slot probe and no NLI check, and groups are connected components. It measures how many harmful deletions the first screen alone would cause, which is what the later stages then have to remove.

| score | status | chosen threshold | recall | harmful deletions | deletions |
|---|---|---|---|---|---|
| raw_cosine | no_zero_harm_point (fallback) | 0.9600 | 55.3 % | 10 | 566 |
| csls | no_zero_harm_point (fallback) | 0.1869 | 57.0 % | 4 | 572 |
| local_margin | no_zero_harm_point (fallback) | 0.1140 | 57.1 % | 3 | 572 |
| local_z | no_zero_harm_point (fallback) | 1.9333 | 55.5 % | 20 | 572 |
| neg_mutual_rank | no_zero_harm_point (fallback) | 0.0000 | 96.8 % | 82 | 1058 |

Harmful deletions / recall % at each grid point (raw grid point; scaled scores at the equivalent point):

| raw grid point | raw_cosine | csls | local_margin | local_z | neg_mutual_rank |
|---|---|---|---|---|---|
| 0.80 | 1480 / 100.0 | 1480 / 100.0 | 1480 / 100.0 | 1480 / 100.0 | 1480 / 100.0 |
| 0.82 | 1257 / 100.0 | 1472 / 100.0 | 1446 / 100.0 | 1454 / 100.0 | 1463 / 100.0 |
| 0.84 | 972 / 99.6 | 1436 / 100.0 | 1392 / 100.0 | 1414 / 99.9 | 1429 / 100.0 |
| 0.86 | 646 / 98.7 | 1300 / 100.0 | 1255 / 100.0 | 1305 / 99.8 | 1347 / 100.0 |
| 0.88 | 390 / 97.5 | 906 / 100.0 | 863 / 100.0 | 901 / 99.6 | 1100 / 99.8 |
| 0.90 | 216 / 95.0 | 460 / 99.9 | 434 / 99.4 | 453 / 99.3 | 607 / 98.6 |
| 0.92 | 117 / 87.7 | 123 / 96.7 | 122 / 95.7 | 119 / 97.7 | 607 / 98.6 |
| 0.94 | 42 / 76.1 | 17 / 80.5 | 20 / 80.2 | 36 / 79.1 | 82 / 96.8 |
| 0.96 | 10 / 55.3 | 4 / 57.0 | 3 / 57.1 | 20 / 55.5 | 82 / 96.8 |

## Reading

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

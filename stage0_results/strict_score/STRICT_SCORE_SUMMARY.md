# Strict score of the committed campaign

Produced by `python3 hnav/stage1/strict_score.py rescore` from the per-question answers committed under `pipelines/*/results/*/detector_gap_<subset>.json`. No model was called and nothing was fitted; re-scoring committed sh_64k answers is reporting. Numbers are per subset, never pooled.

**Standard** is the benchmark's scorer (a reference answer is a substring of the normalised answer). **Strict** additionally requires that no other value of the questioned key is in the answer; when one value is a substring of the other, an occurrence inside a longer occurrence of the other class does not count (rule in the docstring of `hnav/stage1/strict_score.py`).

## Result

- Runs scored: 50 (run directory x subset). Comparisons native vs `detector_suppress`: 150 (each run on all questions, the conflicted stratum and the unique stratum).
- Standard score reproduced exactly from the committed records in every cell: **yes** (answer flags, per-stratum counts, discordant cells and exact p).
- Answers that contain both a current and another value of the key: **1** over all runs and both arms.
- Answers the benchmark's scorer accepts although they name only the other value, the current one being a substring of it: **10** (the same question in several runs; listed below).
- Answers on which the nesting rule gives a verdict other than plain containment would: **0**.
- Comparisons whose sign changes under the strict score: **0**; that lose significance at 0.05: **0**; that gain it: **0**.

The local answering models are cut at 10 generated tokens, which leaves little room to name two values; the figures above say nothing about a model that is not cut (the hosted reference model), for which `hosted_reference.py score` reports the same strict score.

## Labels

| subset | questions | conflicted | unique | unmapped | conflicted without another value | reference not the latest serial | several reference answers | nested values |
|---|---|---|---|---|---|---|---|---|
| sh_6k | 100 | 74 | 26 | 0 | 0 | 0 | 0 | 0 |
| sh_32k | 100 | 65 | 35 | 0 | 0 | 2 | 0 | 1 |
| sh_64k | 100 | 66 | 34 | 0 | 0 | 2 | 0 | 0 |

"Nested values": questions on which a current value and another value of the key are substrings of one another after normalisation, so that plain containment cannot separate them:

- sh_32k question 21: current `rugby`, other `rugby union` (current_in_superseded)

## `hnav_geo`: the thesis comparison

k/n correct. `committed` is the count recorded in the run file; `std` is recomputed here from the answer text. `rejected` = answers the standard score accepts and the strict score does not (native + method). p is exact McNemar, native vs the method.

| model | subset | stratum | native committed | native std | native strict | method committed | method std | method strict | rejected | b/c std | p std | b/c strict | p strict | change |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen3-4B-Instruct-2507 | sh_6k | conflicted | 4/74 | 4/74 | 4/74 | 51/74 | 51/74 | 51/74 | 0+0 | 1/48 | 1.78e-13 | 1/48 | 1.78e-13 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_6k | unique | 26/26 | 26/26 | 26/26 | 26/26 | 26/26 | 26/26 | 0+0 | 0/0 | 1 | 0/0 | 1 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_6k | all | 30/100 | 30/100 | 30/100 | 77/100 | 77/100 | 77/100 | 0+0 | 1/48 | 1.78e-13 | 1/48 | 1.78e-13 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_32k | conflicted | 19/65 | 19/65 | 18/65 | 43/65 | 43/65 | 42/65 | 1+1 | 1/25 | 8.05e-07 | 1/25 | 8.05e-07 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_32k | unique | 34/35 | 34/35 | 34/35 | 34/35 | 34/35 | 34/35 | 0+0 | 0/0 | 1 | 0/0 | 1 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_32k | all | 53/100 | 53/100 | 52/100 | 77/100 | 77/100 | 76/100 | 1+1 | 1/25 | 8.05e-07 | 1/25 | 8.05e-07 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_64k | conflicted | 17/66 | 17/66 | 17/66 | 29/66 | 29/66 | 29/66 | 0+0 | 1/13 | 0.00183 | 1/13 | 0.00183 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_64k | unique | 28/34 | 28/34 | 28/34 | 27/34 | 27/34 | 27/34 | 0+0 | 1/0 | 1 | 1/0 | 1 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_64k | all | 45/100 | 45/100 | 45/100 | 56/100 | 56/100 | 56/100 | 0+0 | 2/13 | 0.00739 | 2/13 | 0.00739 | - |
| Qwen/Qwen3.5-9B | sh_6k | conflicted | 13/74 | 13/74 | 13/74 | 55/74 | 55/74 | 55/74 | 0+0 | 0/42 | 4.55e-13 | 0/42 | 4.55e-13 | - |
| Qwen/Qwen3.5-9B | sh_6k | unique | 26/26 | 26/26 | 26/26 | 26/26 | 26/26 | 26/26 | 0+0 | 0/0 | 1 | 0/0 | 1 | - |
| Qwen/Qwen3.5-9B | sh_6k | all | 39/100 | 39/100 | 39/100 | 81/100 | 81/100 | 81/100 | 0+0 | 0/42 | 4.55e-13 | 0/42 | 4.55e-13 | - |
| Qwen/Qwen3.5-9B | sh_32k | conflicted | 27/65 | 27/65 | 27/65 | 52/65 | 52/65 | 52/65 | 0+0 | 2/27 | 1.62e-06 | 2/27 | 1.62e-06 | - |
| Qwen/Qwen3.5-9B | sh_32k | unique | 34/35 | 34/35 | 34/35 | 34/35 | 34/35 | 34/35 | 0+0 | 0/0 | 1 | 0/0 | 1 | - |
| Qwen/Qwen3.5-9B | sh_32k | all | 61/100 | 61/100 | 61/100 | 86/100 | 86/100 | 86/100 | 0+0 | 2/27 | 1.62e-06 | 2/27 | 1.62e-06 | - |
| Qwen/Qwen3.5-9B | sh_64k | conflicted | 24/66 | 24/66 | 24/66 | 36/66 | 36/66 | 36/66 | 0+0 | 0/12 | 0.000488 | 0/12 | 0.000488 | - |
| Qwen/Qwen3.5-9B | sh_64k | unique | 27/34 | 27/34 | 27/34 | 26/34 | 26/34 | 26/34 | 0+0 | 1/0 | 1 | 1/0 | 1 | - |
| Qwen/Qwen3.5-9B | sh_64k | all | 51/100 | 51/100 | 51/100 | 62/100 | 62/100 | 62/100 | 0+0 | 1/12 | 0.00342 | 1/12 | 0.00342 | - |
| google/gemma-3-4b-it | sh_6k | conflicted | 22/74 | 22/74 | 22/74 | 53/74 | 53/74 | 53/74 | 0+0 | 2/33 | 3.67e-08 | 2/33 | 3.67e-08 | - |
| google/gemma-3-4b-it | sh_6k | unique | 23/26 | 23/26 | 23/26 | 23/26 | 23/26 | 23/26 | 0+0 | 0/0 | 1 | 0/0 | 1 | - |
| google/gemma-3-4b-it | sh_6k | all | 45/100 | 45/100 | 45/100 | 76/100 | 76/100 | 76/100 | 0+0 | 2/33 | 3.67e-08 | 2/33 | 3.67e-08 | - |
| google/gemma-3-4b-it | sh_32k | conflicted | 11/65 | 11/65 | 11/65 | 18/65 | 18/65 | 18/65 | 0+0 | 4/11 | 0.118 | 4/11 | 0.118 | - |
| google/gemma-3-4b-it | sh_32k | unique | 27/35 | 27/35 | 27/35 | 27/35 | 27/35 | 27/35 | 0+0 | 1/1 | 1 | 1/1 | 1 | - |
| google/gemma-3-4b-it | sh_32k | all | 38/100 | 38/100 | 38/100 | 45/100 | 45/100 | 45/100 | 0+0 | 5/12 | 0.143 | 5/12 | 0.143 | - |
| google/gemma-3-4b-it | sh_64k | conflicted | 14/66 | 14/66 | 14/66 | 17/66 | 17/66 | 17/66 | 0+0 | 0/3 | 0.25 | 0/3 | 0.25 | - |
| google/gemma-3-4b-it | sh_64k | unique | 19/34 | 19/34 | 19/34 | 19/34 | 19/34 | 19/34 | 0+0 | 1/1 | 1 | 1/1 | 1 | - |
| google/gemma-3-4b-it | sh_64k | all | 33/100 | 33/100 | 33/100 | 36/100 | 36/100 | 36/100 | 0+0 | 1/4 | 0.375 | 1/4 | 0.375 | - |
| google/gemma-4-E2B-it | sh_6k | conflicted | 16/74 | 16/74 | 16/74 | 48/74 | 48/74 | 48/74 | 0+0 | 2/34 | 1.94e-08 | 2/34 | 1.94e-08 | - |
| google/gemma-4-E2B-it | sh_6k | unique | 24/26 | 24/26 | 24/26 | 24/26 | 24/26 | 24/26 | 0+0 | 1/1 | 1 | 1/1 | 1 | - |
| google/gemma-4-E2B-it | sh_6k | all | 40/100 | 40/100 | 40/100 | 72/100 | 72/100 | 72/100 | 0+0 | 3/35 | 6.68e-08 | 3/35 | 6.68e-08 | - |
| google/gemma-4-E2B-it | sh_32k | conflicted | 17/65 | 17/65 | 17/65 | 31/65 | 31/65 | 31/65 | 0+0 | 1/15 | 0.000519 | 1/15 | 0.000519 | - |
| google/gemma-4-E2B-it | sh_32k | unique | 27/35 | 27/35 | 27/35 | 27/35 | 27/35 | 27/35 | 0+0 | 2/2 | 1 | 2/2 | 1 | - |
| google/gemma-4-E2B-it | sh_32k | all | 44/100 | 44/100 | 44/100 | 58/100 | 58/100 | 58/100 | 0+0 | 3/17 | 0.00258 | 3/17 | 0.00258 | - |
| google/gemma-4-E2B-it | sh_64k | conflicted | 21/66 | 21/66 | 21/66 | 25/66 | 25/66 | 25/66 | 0+0 | 0/4 | 0.125 | 0/4 | 0.125 | - |
| google/gemma-4-E2B-it | sh_64k | unique | 16/34 | 16/34 | 16/34 | 16/34 | 16/34 | 16/34 | 0+0 | 3/3 | 1 | 3/3 | 1 | - |
| google/gemma-4-E2B-it | sh_64k | all | 37/100 | 37/100 | 37/100 | 41/100 | 41/100 | 41/100 | 0+0 | 3/7 | 0.344 | 3/7 | 0.344 | - |
| microsoft/Phi-4-mini-instruct | sh_6k | conflicted | 14/74 | 14/74 | 14/74 | 50/74 | 50/74 | 50/74 | 0+0 | 0/36 | 2.91e-11 | 0/36 | 2.91e-11 | - |
| microsoft/Phi-4-mini-instruct | sh_6k | unique | 26/26 | 26/26 | 26/26 | 26/26 | 26/26 | 26/26 | 0+0 | 0/0 | 1 | 0/0 | 1 | - |
| microsoft/Phi-4-mini-instruct | sh_6k | all | 40/100 | 40/100 | 40/100 | 76/100 | 76/100 | 76/100 | 0+0 | 0/36 | 2.91e-11 | 0/36 | 2.91e-11 | - |
| microsoft/Phi-4-mini-instruct | sh_32k | conflicted | 16/65 | 16/65 | 16/65 | 33/65 | 33/65 | 33/65 | 0+0 | 2/19 | 0.000221 | 2/19 | 0.000221 | - |
| microsoft/Phi-4-mini-instruct | sh_32k | unique | 34/35 | 34/35 | 34/35 | 33/35 | 33/35 | 33/35 | 0+0 | 1/0 | 1 | 1/0 | 1 | - |
| microsoft/Phi-4-mini-instruct | sh_32k | all | 50/100 | 50/100 | 50/100 | 66/100 | 66/100 | 66/100 | 0+0 | 3/19 | 0.000855 | 3/19 | 0.000855 | - |
| microsoft/Phi-4-mini-instruct | sh_64k | conflicted | 16/66 | 16/66 | 16/66 | 22/66 | 22/66 | 22/66 | 0+0 | 3/9 | 0.146 | 3/9 | 0.146 | - |
| microsoft/Phi-4-mini-instruct | sh_64k | unique | 30/34 | 30/34 | 30/34 | 30/34 | 30/34 | 30/34 | 0+0 | 0/0 | 1 | 0/0 | 1 | - |
| microsoft/Phi-4-mini-instruct | sh_64k | all | 46/100 | 46/100 | 46/100 | 52/100 | 52/100 | 52/100 | 0+0 | 3/9 | 0.146 | 3/9 | 0.146 | - |

## `hnav_abtt_noparser` (reference measurement, outside the thesis comparison)

k/n correct. `committed` is the count recorded in the run file; `std` is recomputed here from the answer text. `rejected` = answers the standard score accepts and the strict score does not (native + method). p is exact McNemar, native vs the method.

| model | subset | stratum | native committed | native std | native strict | method committed | method std | method strict | rejected | b/c std | p std | b/c strict | p strict | change |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen3-4B-Instruct-2507 | sh_6k | conflicted | 4/74 | 4/74 | 4/74 | 28/74 | 28/74 | 28/74 | 0+0 | 2/26 | 3.03e-06 | 2/26 | 3.03e-06 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_6k | unique | 26/26 | 26/26 | 26/26 | 26/26 | 26/26 | 26/26 | 0+0 | 0/0 | 1 | 0/0 | 1 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_6k | all | 30/100 | 30/100 | 30/100 | 54/100 | 54/100 | 54/100 | 0+0 | 2/26 | 3.03e-06 | 2/26 | 3.03e-06 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_32k | conflicted | 19/65 | 19/65 | 18/65 | 38/65 | 38/65 | 37/65 | 1+1 | 2/21 | 6.6e-05 | 2/21 | 6.6e-05 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_32k | unique | 34/35 | 34/35 | 34/35 | 34/35 | 34/35 | 34/35 | 0+0 | 0/0 | 1 | 0/0 | 1 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_32k | all | 53/100 | 53/100 | 52/100 | 72/100 | 72/100 | 71/100 | 1+1 | 2/21 | 6.6e-05 | 2/21 | 6.6e-05 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_64k | conflicted | 17/66 | 17/66 | 17/66 | 31/66 | 31/66 | 31/66 | 0+0 | 0/14 | 0.000122 | 0/14 | 0.000122 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_64k | unique | 28/34 | 28/34 | 28/34 | 28/34 | 28/34 | 28/34 | 0+0 | 0/0 | 1 | 0/0 | 1 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_64k | all | 45/100 | 45/100 | 45/100 | 59/100 | 59/100 | 59/100 | 0+0 | 0/14 | 0.000122 | 0/14 | 0.000122 | - |

## `hnav_ces` (reference measurement, outside the thesis comparison)

k/n correct. `committed` is the count recorded in the run file; `std` is recomputed here from the answer text. `rejected` = answers the standard score accepts and the strict score does not (native + method). p is exact McNemar, native vs the method.

| model | subset | stratum | native committed | native std | native strict | method committed | method std | method strict | rejected | b/c std | p std | b/c strict | p strict | change |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen3-4B-Instruct-2507 | sh_6k | conflicted | 4/74 | 4/74 | 4/74 | 58/74 | 58/74 | 58/74 | 0+0 | 0/54 | 1.11e-16 | 0/54 | 1.11e-16 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_6k | unique | 26/26 | 26/26 | 26/26 | 26/26 | 26/26 | 26/26 | 0+0 | 0/0 | 1 | 0/0 | 1 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_6k | all | 30/100 | 30/100 | 30/100 | 84/100 | 84/100 | 84/100 | 0+0 | 0/54 | 1.11e-16 | 0/54 | 1.11e-16 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_32k | conflicted | 19/65 | 19/65 | 18/65 | 44/65 | 44/65 | 43/65 | 1+1 | 1/26 | 4.17e-07 | 1/26 | 4.17e-07 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_32k | unique | 34/35 | 34/35 | 34/35 | 34/35 | 34/35 | 34/35 | 0+0 | 0/0 | 1 | 0/0 | 1 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_32k | all | 53/100 | 53/100 | 52/100 | 78/100 | 78/100 | 77/100 | 1+1 | 1/26 | 4.17e-07 | 1/26 | 4.17e-07 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_64k | conflicted | 17/66 | 17/66 | 17/66 | 28/66 | 28/66 | 28/66 | 0+0 | 1/12 | 0.00342 | 1/12 | 0.00342 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_64k | unique | 28/34 | 28/34 | 28/34 | 27/34 | 27/34 | 27/34 | 0+0 | 1/0 | 1 | 1/0 | 1 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_64k | all | 45/100 | 45/100 | 45/100 | 55/100 | 55/100 | 55/100 | 0+0 | 2/12 | 0.0129 | 2/12 | 0.0129 | - |

## `hnav_idonly` (reference measurement, outside the thesis comparison)

k/n correct. `committed` is the count recorded in the run file; `std` is recomputed here from the answer text. `rejected` = answers the standard score accepts and the strict score does not (native + method). p is exact McNemar, native vs the method.

| model | subset | stratum | native committed | native std | native strict | method committed | method std | method strict | rejected | b/c std | p std | b/c strict | p strict | change |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen3-4B-Instruct-2507 | sh_6k | conflicted | 4/74 | 4/74 | 4/74 | 69/74 | 69/74 | 69/74 | 0+0 | 0/65 | 5.42e-20 | 0/65 | 5.42e-20 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_6k | unique | 26/26 | 26/26 | 26/26 | 26/26 | 26/26 | 26/26 | 0+0 | 0/0 | 1 | 0/0 | 1 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_6k | all | 30/100 | 30/100 | 30/100 | 95/100 | 95/100 | 95/100 | 0+0 | 0/65 | 5.42e-20 | 0/65 | 5.42e-20 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_32k | conflicted | 19/65 | 19/65 | 18/65 | 51/65 | 51/65 | 51/65 | 1+0 | 1/33 | 4.07e-09 | 1/34 | 2.1e-09 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_32k | unique | 34/35 | 34/35 | 34/35 | 34/35 | 34/35 | 34/35 | 0+0 | 0/0 | 1 | 0/0 | 1 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_32k | all | 53/100 | 53/100 | 52/100 | 85/100 | 85/100 | 85/100 | 1+0 | 1/33 | 4.07e-09 | 1/34 | 2.1e-09 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_64k | conflicted | 17/66 | 17/66 | 17/66 | 39/66 | 39/66 | 39/66 | 0+0 | 0/22 | 4.77e-07 | 0/22 | 4.77e-07 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_64k | unique | 28/34 | 28/34 | 28/34 | 27/34 | 27/34 | 27/34 | 0+0 | 1/0 | 1 | 1/0 | 1 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_64k | all | 45/100 | 45/100 | 45/100 | 66/100 | 66/100 | 66/100 | 0+0 | 1/22 | 5.72e-06 | 1/22 | 5.72e-06 | - |
| Qwen/Qwen3.5-9B | sh_6k | conflicted | 13/74 | 13/74 | 13/74 | 73/74 | 73/74 | 73/74 | 0+0 | 0/60 | 1.73e-18 | 0/60 | 1.73e-18 | - |
| Qwen/Qwen3.5-9B | sh_6k | unique | 26/26 | 26/26 | 26/26 | 26/26 | 26/26 | 26/26 | 0+0 | 0/0 | 1 | 0/0 | 1 | - |
| Qwen/Qwen3.5-9B | sh_6k | all | 39/100 | 39/100 | 39/100 | 99/100 | 99/100 | 99/100 | 0+0 | 0/60 | 1.73e-18 | 0/60 | 1.73e-18 | - |
| Qwen/Qwen3.5-9B | sh_32k | conflicted | 27/65 | 27/65 | 27/65 | 58/65 | 58/65 | 58/65 | 0+0 | 1/32 | 7.92e-09 | 1/32 | 7.92e-09 | - |
| Qwen/Qwen3.5-9B | sh_32k | unique | 34/35 | 34/35 | 34/35 | 34/35 | 34/35 | 34/35 | 0+0 | 0/0 | 1 | 0/0 | 1 | - |
| Qwen/Qwen3.5-9B | sh_32k | all | 61/100 | 61/100 | 61/100 | 92/100 | 92/100 | 92/100 | 0+0 | 1/32 | 7.92e-09 | 1/32 | 7.92e-09 | - |
| Qwen/Qwen3.5-9B | sh_64k | conflicted | 24/66 | 24/66 | 24/66 | 43/66 | 43/66 | 43/66 | 0+0 | 0/19 | 3.81e-06 | 0/19 | 3.81e-06 | - |
| Qwen/Qwen3.5-9B | sh_64k | unique | 27/34 | 27/34 | 27/34 | 26/34 | 26/34 | 26/34 | 0+0 | 1/0 | 1 | 1/0 | 1 | - |
| Qwen/Qwen3.5-9B | sh_64k | all | 51/100 | 51/100 | 51/100 | 69/100 | 69/100 | 69/100 | 0+0 | 1/19 | 4.01e-05 | 1/19 | 4.01e-05 | - |
| google/gemma-3-4b-it | sh_6k | conflicted | 22/74 | 22/74 | 22/74 | 65/74 | 65/74 | 65/74 | 0+0 | 0/43 | 2.27e-13 | 0/43 | 2.27e-13 | - |
| google/gemma-3-4b-it | sh_6k | unique | 23/26 | 23/26 | 23/26 | 24/26 | 24/26 | 24/26 | 0+0 | 0/1 | 1 | 0/1 | 1 | - |
| google/gemma-3-4b-it | sh_6k | all | 45/100 | 45/100 | 45/100 | 89/100 | 89/100 | 89/100 | 0+0 | 0/44 | 1.14e-13 | 0/44 | 1.14e-13 | - |
| google/gemma-3-4b-it | sh_32k | conflicted | 11/65 | 11/65 | 11/65 | 23/65 | 23/65 | 23/65 | 0+0 | 4/16 | 0.0118 | 4/16 | 0.0118 | - |
| google/gemma-3-4b-it | sh_32k | unique | 27/35 | 27/35 | 27/35 | 29/35 | 29/35 | 29/35 | 0+0 | 0/2 | 0.5 | 0/2 | 0.5 | - |
| google/gemma-3-4b-it | sh_32k | all | 38/100 | 38/100 | 38/100 | 52/100 | 52/100 | 52/100 | 0+0 | 4/18 | 0.00434 | 4/18 | 0.00434 | - |
| google/gemma-3-4b-it | sh_64k | conflicted | 14/66 | 14/66 | 14/66 | 19/66 | 19/66 | 19/66 | 0+0 | 1/6 | 0.125 | 1/6 | 0.125 | - |
| google/gemma-3-4b-it | sh_64k | unique | 19/34 | 19/34 | 19/34 | 19/34 | 19/34 | 19/34 | 0+0 | 1/1 | 1 | 1/1 | 1 | - |
| google/gemma-3-4b-it | sh_64k | all | 33/100 | 33/100 | 33/100 | 38/100 | 38/100 | 38/100 | 0+0 | 2/7 | 0.18 | 2/7 | 0.18 | - |
| google/gemma-4-E2B-it | sh_6k | conflicted | 16/74 | 16/74 | 16/74 | 59/74 | 59/74 | 59/74 | 0+0 | 2/45 | 1.6e-11 | 2/45 | 1.6e-11 | - |
| google/gemma-4-E2B-it | sh_6k | unique | 24/26 | 24/26 | 24/26 | 24/26 | 24/26 | 24/26 | 0+0 | 1/1 | 1 | 1/1 | 1 | - |
| google/gemma-4-E2B-it | sh_6k | all | 40/100 | 40/100 | 40/100 | 83/100 | 83/100 | 83/100 | 0+0 | 3/46 | 6.98e-11 | 3/46 | 6.98e-11 | - |
| google/gemma-4-E2B-it | sh_32k | conflicted | 17/65 | 17/65 | 17/65 | 36/65 | 36/65 | 36/65 | 0+0 | 1/20 | 2.1e-05 | 1/20 | 2.1e-05 | - |
| google/gemma-4-E2B-it | sh_32k | unique | 27/35 | 27/35 | 27/35 | 27/35 | 27/35 | 27/35 | 0+0 | 2/2 | 1 | 2/2 | 1 | - |
| google/gemma-4-E2B-it | sh_32k | all | 44/100 | 44/100 | 44/100 | 63/100 | 63/100 | 63/100 | 0+0 | 3/22 | 0.000157 | 3/22 | 0.000157 | - |
| google/gemma-4-E2B-it | sh_64k | conflicted | 21/66 | 21/66 | 21/66 | 31/66 | 31/66 | 30/66 | 0+1 | 1/11 | 0.00635 | 1/10 | 0.0117 | - |
| google/gemma-4-E2B-it | sh_64k | unique | 16/34 | 16/34 | 16/34 | 14/34 | 14/34 | 14/34 | 0+0 | 3/1 | 0.625 | 3/1 | 0.625 | - |
| google/gemma-4-E2B-it | sh_64k | all | 37/100 | 37/100 | 37/100 | 45/100 | 45/100 | 44/100 | 0+1 | 4/12 | 0.0768 | 4/11 | 0.118 | - |
| microsoft/Phi-4-mini-instruct | sh_6k | conflicted | 14/74 | 14/74 | 14/74 | 63/74 | 63/74 | 63/74 | 0+0 | 0/49 | 3.55e-15 | 0/49 | 3.55e-15 | - |
| microsoft/Phi-4-mini-instruct | sh_6k | unique | 26/26 | 26/26 | 26/26 | 26/26 | 26/26 | 26/26 | 0+0 | 0/0 | 1 | 0/0 | 1 | - |
| microsoft/Phi-4-mini-instruct | sh_6k | all | 40/100 | 40/100 | 40/100 | 89/100 | 89/100 | 89/100 | 0+0 | 0/49 | 3.55e-15 | 0/49 | 3.55e-15 | - |
| microsoft/Phi-4-mini-instruct | sh_32k | conflicted | 16/65 | 16/65 | 16/65 | 39/65 | 39/65 | 39/65 | 0+0 | 2/25 | 5.65e-06 | 2/25 | 5.65e-06 | - |
| microsoft/Phi-4-mini-instruct | sh_32k | unique | 34/35 | 34/35 | 34/35 | 33/35 | 33/35 | 33/35 | 0+0 | 1/0 | 1 | 1/0 | 1 | - |
| microsoft/Phi-4-mini-instruct | sh_32k | all | 50/100 | 50/100 | 50/100 | 72/100 | 72/100 | 72/100 | 0+0 | 3/25 | 2.74e-05 | 3/25 | 2.74e-05 | - |
| microsoft/Phi-4-mini-instruct | sh_64k | conflicted | 16/66 | 16/66 | 16/66 | 27/66 | 27/66 | 27/66 | 0+0 | 4/15 | 0.0192 | 4/15 | 0.0192 | - |
| microsoft/Phi-4-mini-instruct | sh_64k | unique | 30/34 | 30/34 | 30/34 | 30/34 | 30/34 | 30/34 | 0+0 | 0/0 | 1 | 0/0 | 1 | - |
| microsoft/Phi-4-mini-instruct | sh_64k | all | 46/100 | 46/100 | 46/100 | 57/100 | 57/100 | 57/100 | 0+0 | 4/15 | 0.0192 | 4/15 | 0.0192 | - |

## `hnav_raw` (reference measurement, outside the thesis comparison)

k/n correct. `committed` is the count recorded in the run file; `std` is recomputed here from the answer text. `rejected` = answers the standard score accepts and the strict score does not (native + method). p is exact McNemar, native vs the method.

| model | subset | stratum | native committed | native std | native strict | method committed | method std | method strict | rejected | b/c std | p std | b/c strict | p strict | change |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen3-4B-Instruct-2507 | sh_6k | conflicted | 4/74 | 4/74 | 4/74 | 68/74 | 68/74 | 68/74 | 0+0 | 0/64 | 1.08e-19 | 0/64 | 1.08e-19 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_6k | unique | 26/26 | 26/26 | 26/26 | 26/26 | 26/26 | 26/26 | 0+0 | 0/0 | 1 | 0/0 | 1 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_6k | all | 30/100 | 30/100 | 30/100 | 94/100 | 94/100 | 94/100 | 0+0 | 0/64 | 1.08e-19 | 0/64 | 1.08e-19 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_32k | conflicted | 19/65 | 19/65 | 18/65 | 49/65 | 49/65 | 48/65 | 1+1 | 1/31 | 1.54e-08 | 1/31 | 1.54e-08 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_32k | unique | 34/35 | 34/35 | 34/35 | 34/35 | 34/35 | 34/35 | 0+0 | 0/0 | 1 | 0/0 | 1 | - |
| Qwen/Qwen3-4B-Instruct-2507 | sh_32k | all | 53/100 | 53/100 | 52/100 | 83/100 | 83/100 | 82/100 | 1+1 | 1/31 | 1.54e-08 | 1/31 | 1.54e-08 | - |
| Qwen/Qwen3.5-9B | sh_6k | conflicted | 13/74 | 13/74 | 13/74 | 72/74 | 72/74 | 72/74 | 0+0 | 0/59 | 3.47e-18 | 0/59 | 3.47e-18 | - |
| Qwen/Qwen3.5-9B | sh_6k | unique | 26/26 | 26/26 | 26/26 | 26/26 | 26/26 | 26/26 | 0+0 | 0/0 | 1 | 0/0 | 1 | - |
| Qwen/Qwen3.5-9B | sh_6k | all | 39/100 | 39/100 | 39/100 | 98/100 | 98/100 | 98/100 | 0+0 | 0/59 | 3.47e-18 | 0/59 | 3.47e-18 | - |
| Qwen/Qwen3.5-9B | sh_32k | conflicted | 27/65 | 27/65 | 27/65 | 57/65 | 57/65 | 57/65 | 0+0 | 1/31 | 1.54e-08 | 1/31 | 1.54e-08 | - |
| Qwen/Qwen3.5-9B | sh_32k | unique | 34/35 | 34/35 | 34/35 | 34/35 | 34/35 | 34/35 | 0+0 | 0/0 | 1 | 0/0 | 1 | - |
| Qwen/Qwen3.5-9B | sh_32k | all | 61/100 | 61/100 | 61/100 | 91/100 | 91/100 | 91/100 | 0+0 | 1/31 | 1.54e-08 | 1/31 | 1.54e-08 | - |
| Qwen/Qwen3.5-9B | sh_64k | conflicted | 24/66 | 24/66 | 24/66 | 42/66 | 42/66 | 42/66 | 0+0 | 0/18 | 7.63e-06 | 0/18 | 7.63e-06 | - |
| Qwen/Qwen3.5-9B | sh_64k | unique | 27/34 | 27/34 | 27/34 | 25/34 | 25/34 | 25/34 | 0+0 | 2/0 | 0.5 | 2/0 | 0.5 | - |
| Qwen/Qwen3.5-9B | sh_64k | all | 51/100 | 51/100 | 51/100 | 67/100 | 67/100 | 67/100 | 0+0 | 2/18 | 0.000402 | 2/18 | 0.000402 | - |
| google/gemma-3-4b-it | sh_6k | conflicted | 22/74 | 22/74 | 22/74 | 65/74 | 65/74 | 65/74 | 0+0 | 0/43 | 2.27e-13 | 0/43 | 2.27e-13 | - |
| google/gemma-3-4b-it | sh_6k | unique | 23/26 | 23/26 | 23/26 | 24/26 | 24/26 | 24/26 | 0+0 | 0/1 | 1 | 0/1 | 1 | - |
| google/gemma-3-4b-it | sh_6k | all | 45/100 | 45/100 | 45/100 | 89/100 | 89/100 | 89/100 | 0+0 | 0/44 | 1.14e-13 | 0/44 | 1.14e-13 | - |
| google/gemma-3-4b-it | sh_32k | conflicted | 11/65 | 11/65 | 11/65 | 22/65 | 22/65 | 22/65 | 0+0 | 4/15 | 0.0192 | 4/15 | 0.0192 | - |
| google/gemma-3-4b-it | sh_32k | unique | 27/35 | 27/35 | 27/35 | 29/35 | 29/35 | 29/35 | 0+0 | 0/2 | 0.5 | 0/2 | 0.5 | - |
| google/gemma-3-4b-it | sh_32k | all | 38/100 | 38/100 | 38/100 | 51/100 | 51/100 | 51/100 | 0+0 | 4/17 | 0.0072 | 4/17 | 0.0072 | - |
| google/gemma-3-4b-it | sh_64k | conflicted | 14/66 | 14/66 | 14/66 | 19/66 | 19/66 | 19/66 | 0+0 | 0/5 | 0.0625 | 0/5 | 0.0625 | - |
| google/gemma-3-4b-it | sh_64k | unique | 19/34 | 19/34 | 19/34 | 19/34 | 19/34 | 19/34 | 0+0 | 1/1 | 1 | 1/1 | 1 | - |
| google/gemma-3-4b-it | sh_64k | all | 33/100 | 33/100 | 33/100 | 38/100 | 38/100 | 38/100 | 0+0 | 1/6 | 0.125 | 1/6 | 0.125 | - |
| google/gemma-4-E2B-it | sh_6k | conflicted | 16/74 | 16/74 | 16/74 | 59/74 | 59/74 | 59/74 | 0+0 | 2/45 | 1.6e-11 | 2/45 | 1.6e-11 | - |
| google/gemma-4-E2B-it | sh_6k | unique | 24/26 | 24/26 | 24/26 | 24/26 | 24/26 | 24/26 | 0+0 | 1/1 | 1 | 1/1 | 1 | - |
| google/gemma-4-E2B-it | sh_6k | all | 40/100 | 40/100 | 40/100 | 83/100 | 83/100 | 83/100 | 0+0 | 3/46 | 6.98e-11 | 3/46 | 6.98e-11 | - |
| google/gemma-4-E2B-it | sh_32k | conflicted | 17/65 | 17/65 | 17/65 | 36/65 | 36/65 | 36/65 | 0+0 | 1/20 | 2.1e-05 | 1/20 | 2.1e-05 | - |
| google/gemma-4-E2B-it | sh_32k | unique | 27/35 | 27/35 | 27/35 | 27/35 | 27/35 | 27/35 | 0+0 | 2/2 | 1 | 2/2 | 1 | - |
| google/gemma-4-E2B-it | sh_32k | all | 44/100 | 44/100 | 44/100 | 63/100 | 63/100 | 63/100 | 0+0 | 3/22 | 0.000157 | 3/22 | 0.000157 | - |
| google/gemma-4-E2B-it | sh_64k | conflicted | 21/66 | 21/66 | 21/66 | 29/66 | 29/66 | 29/66 | 0+0 | 1/9 | 0.0215 | 1/9 | 0.0215 | - |
| google/gemma-4-E2B-it | sh_64k | unique | 16/34 | 16/34 | 16/34 | 14/34 | 14/34 | 14/34 | 0+0 | 3/1 | 0.625 | 3/1 | 0.625 | - |
| google/gemma-4-E2B-it | sh_64k | all | 37/100 | 37/100 | 37/100 | 43/100 | 43/100 | 43/100 | 0+0 | 4/10 | 0.18 | 4/10 | 0.18 | - |
| microsoft/Phi-4-mini-instruct | sh_6k | conflicted | 14/74 | 14/74 | 14/74 | 62/74 | 62/74 | 62/74 | 0+0 | 0/48 | 7.11e-15 | 0/48 | 7.11e-15 | - |
| microsoft/Phi-4-mini-instruct | sh_6k | unique | 26/26 | 26/26 | 26/26 | 26/26 | 26/26 | 26/26 | 0+0 | 0/0 | 1 | 0/0 | 1 | - |
| microsoft/Phi-4-mini-instruct | sh_6k | all | 40/100 | 40/100 | 40/100 | 88/100 | 88/100 | 88/100 | 0+0 | 0/48 | 7.11e-15 | 0/48 | 7.11e-15 | - |
| microsoft/Phi-4-mini-instruct | sh_32k | conflicted | 16/65 | 16/65 | 16/65 | 39/65 | 39/65 | 38/65 | 0+1 | 2/25 | 5.65e-06 | 2/24 | 1.05e-05 | - |
| microsoft/Phi-4-mini-instruct | sh_32k | unique | 34/35 | 34/35 | 34/35 | 33/35 | 33/35 | 33/35 | 0+0 | 1/0 | 1 | 1/0 | 1 | - |
| microsoft/Phi-4-mini-instruct | sh_32k | all | 50/100 | 50/100 | 50/100 | 72/100 | 72/100 | 71/100 | 0+1 | 3/25 | 2.74e-05 | 3/24 | 4.92e-05 | - |
| microsoft/Phi-4-mini-instruct | sh_64k | conflicted | 16/66 | 16/66 | 16/66 | 27/66 | 27/66 | 27/66 | 0+0 | 4/15 | 0.0192 | 4/15 | 0.0192 | - |
| microsoft/Phi-4-mini-instruct | sh_64k | unique | 30/34 | 30/34 | 30/34 | 30/34 | 30/34 | 30/34 | 0+0 | 0/0 | 1 | 0/0 | 1 | - |
| microsoft/Phi-4-mini-instruct | sh_64k | all | 46/100 | 46/100 | 46/100 | 57/100 | 57/100 | 57/100 | 0+0 | 4/15 | 0.0192 | 4/15 | 0.0192 | - |

## Answers the strict rule treats differently

| pipeline | model | subset | question | arm | answer | current | other values | standard | strict | kind |
|---|---|---|---|---|---|---|---|---|---|---|
| hnav_abtt_noparser | Qwen/Qwen3-4B-Instruct-2507 | sh_32k | 21 | native | `'rugby union'` | ['rugby'] | ['rugby union'] | True | False | other value only |
| hnav_abtt_noparser | Qwen/Qwen3-4B-Instruct-2507 | sh_32k | 21 | detector_suppress | `'rugby union'` | ['rugby'] | ['rugby union'] | True | False | other value only |
| hnav_ces | Qwen/Qwen3-4B-Instruct-2507 | sh_32k | 21 | native | `'rugby union'` | ['rugby'] | ['rugby union'] | True | False | other value only |
| hnav_ces | Qwen/Qwen3-4B-Instruct-2507 | sh_32k | 21 | detector_suppress | `'rugby union'` | ['rugby'] | ['rugby union'] | True | False | other value only |
| hnav_geo | Qwen/Qwen3-4B-Instruct-2507 | sh_32k | 21 | native | `'rugby union'` | ['rugby'] | ['rugby union'] | True | False | other value only |
| hnav_geo | Qwen/Qwen3-4B-Instruct-2507 | sh_32k | 21 | detector_suppress | `'rugby union'` | ['rugby'] | ['rugby union'] | True | False | other value only |
| hnav_idonly | Qwen/Qwen3-4B-Instruct-2507 | sh_32k | 21 | native | `'rugby union'` | ['rugby'] | ['rugby union'] | True | False | other value only |
| hnav_idonly | google/gemma-4-E2B-it | sh_64k | 23 | detector_suppress | `'racing video game associated with Australian rules football'` | ['Australian rules football'] | ['racing'] | True | False | both values |
| hnav_raw | Qwen/Qwen3-4B-Instruct-2507 | sh_32k | 21 | native | `'rugby union'` | ['rugby'] | ['rugby union'] | True | False | other value only |
| hnav_raw | Qwen/Qwen3-4B-Instruct-2507 | sh_32k | 21 | detector_suppress | `'rugby union'` | ['rugby'] | ['rugby union'] | True | False | other value only |
| hnav_raw | microsoft/Phi-4-mini-instruct | sh_32k | 21 | detector_suppress | `'Rugby union'` | ['rugby'] | ['rugby union'] | True | False | other value only |

## Directories marked VOID (listed, not scored)

- `pipelines/hnav_geo/results/google_gemma-3-4b-it_2026-08-30_VOID_fp8_kv`
- `pipelines/hnav_idonly/results/google_gemma-3-4b-it_2026-08-30_VOID_fp8_kv`
- `pipelines/hnav_raw/results/google_gemma-3-4b-it_2026-08-30_VOID_fp8_kv`

## Reproduction check

Every recomputed standard figure equals the committed one (the `committed` and `std` columns above, and the committed discordant cells and p values).

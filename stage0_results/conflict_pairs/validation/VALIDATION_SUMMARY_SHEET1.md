# Label validation by two annotators — summary

- parts scored: main (150 pairs, build 841a11d328c139db)
- sentence pairs: 150 {'update_only': 15, 'core': 40, 'disputed': 40, 'lookalike': 40, 'quarantined': 15}; annotators: 2
- Both annotators are authors. The gold dataset is unchanged.
- An annotator who cannot tell answers `unsure`. A pair has a human label on a field only where both annotators answered yes or no. Every figure below is over yes/no answers only: "used" is the number of pairs it rests on, "excluded" the number left out because of an `unsure`. Do not quote a κ or a rate without its "used".

## Unsure answers

| annotator | field | unsure | core | disputed | lookalike | quarantined | update_only |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | update_conflict | 0 | 0 | 0 | 0 | 0 | 0 |
| B | update_conflict | 0 | 0 | 0 | 0 | 0 | 0 |
| A | strict_conflict | 0 | 0 | 0 | 0 | 0 | 0 |
| B | strict_conflict | 0 | 0 | 0 | 0 | 0 | 0 |

Annotator A: 0 of the 0 unsure strict_conflict answers are pairs whose update_conflict was unsure, where the question is not asked.
Annotator B: 0 of the 0 unsure strict_conflict answers are pairs whose update_conflict was unsure, where the question is not asked.
Pairs on which an annotator was unsure about either field (0): none.

## Agreement between the annotators

Over the pairs both annotators answered yes or no on the field.

| rows | field | pairs | used | excluded (unsure) | agreement | κ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| all | update_conflict | 150 | 150 | 0 | 0.993 | 0.987 |
| all | strict_conflict | 150 | 150 | 0 | 0.993 | 0.964 |
| core | update_conflict | 40 | 40 | 0 | 1.000 | — |
| core | strict_conflict | 40 | 40 | 0 | 1.000 | 1.000 |
| disputed | update_conflict | 40 | 40 | 0 | 1.000 | 1.000 |
| disputed | strict_conflict | 40 | 40 | 0 | 1.000 | 1.000 |
| lookalike | update_conflict | 40 | 40 | 0 | 0.975 | 0.000 |
| lookalike | strict_conflict | 40 | 40 | 0 | 0.975 | 0.000 |
| quarantined | update_conflict | 15 | 15 | 0 | 1.000 | — |
| quarantined | strict_conflict | 15 | 15 | 0 | 1.000 | — |
| update_only | update_conflict | 15 | 15 | 0 | 1.000 | — |
| update_only | strict_conflict | 15 | 15 | 0 | 1.000 | — |

Human label on update_conflict: possible on 150 of 150 pairs (0 have none because of an unsure answer); the annotators agree on 149 of the 150.
Human label on strict_conflict: possible on 150 of 150 pairs (0 have none because of an unsure answer); the annotators agree on 149 of the 150.
Rows on which all machine sources agreed and both annotators contradict them: 0 of 110 used (0 of 110 excluded as unsure; Wilson 95 % [0.000, 0.034]).
Disputed rows: 40 of 40 used (0 excluded as unsure); the annotators agree on 40 of them; there, 0 side with the released label and 40 with the model.

## Annotator A

- update_conflict yes on 73, unsure on 0; strict_conflict yes on 15, unsure on 0; strict without update on 0 rows
- agreement strata: contradicts the agreed label on 0 of 110 used (0 of 110 excluded as unsure; Wilson 95 % [0.000, 0.034])
- disputed rows: 0 with the released label, 40 with the model, of 40 used (0 of 40 excluded as unsure)
- time: the file holds answers only; no time per pair is recorded in it

| comparison | used | agree | rate | Wilson 95 % | excluded (unsure) |
| --- | ---: | ---: | ---: | --- | ---: |
| update_conflict vs gold_update | 150 | 110 | 0.733 | [0.657, 0.798] | 0 |
| update_conflict vs judge_update | 150 | 111 | 0.740 | [0.664, 0.804] | 0 |
| update_conflict vs parser_same_key | 150 | 118 | 0.787 | [0.714, 0.845] | 0 |
| update_conflict vs model_update | 150 | 150 | 1.000 | [0.975, 1.000] | 0 |
| strict_conflict vs gold_strict | 150 | 115 | 0.767 | [0.693, 0.827] | 0 |
| strict_conflict vs judge_strict | 150 | 102 | 0.680 | [0.602, 0.749] | 0 |
| strict_conflict vs model_strict_first_guideline | 150 | 149 | 0.993 | [0.963, 0.999] | 0 |

## Annotator B

- update_conflict yes on 74, unsure on 0; strict_conflict yes on 16, unsure on 0; strict without update on 0 rows
- agreement strata: contradicts the agreed label on 1 of 110 used (0 of 110 excluded as unsure; Wilson 95 % [0.002, 0.050])
- disputed rows: 0 with the released label, 40 with the model, of 40 used (0 of 40 excluded as unsure)
- time: the file holds answers only; no time per pair is recorded in it

| comparison | used | agree | rate | Wilson 95 % | excluded (unsure) |
| --- | ---: | ---: | ---: | --- | ---: |
| update_conflict vs gold_update | 150 | 109 | 0.727 | [0.650, 0.792] | 0 |
| update_conflict vs judge_update | 150 | 110 | 0.733 | [0.657, 0.798] | 0 |
| update_conflict vs parser_same_key | 150 | 117 | 0.780 | [0.707, 0.839] | 0 |
| update_conflict vs model_update | 150 | 149 | 0.993 | [0.963, 0.999] | 0 |
| strict_conflict vs gold_strict | 150 | 114 | 0.760 | [0.686, 0.821] | 0 |
| strict_conflict vs judge_strict | 150 | 101 | 0.673 | [0.595, 0.743] | 0 |
| strict_conflict vs model_strict_first_guideline | 150 | 148 | 0.987 | [0.953, 0.996] | 0 |

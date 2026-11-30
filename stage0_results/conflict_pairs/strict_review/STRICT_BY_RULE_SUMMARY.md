# `strict_conflict` by rule — summary

Labels from the authors' decision table, for the pairs the model annotator calls an update conflict. They are not the model's labels and not `gold_strict`; no pair was judged to produce them.

Decisions: D1 = yes, D2 = yes, D3 = confirm, D4 = no, D5 = —, D6 = —.

- override: The origianl broadcaster of … is (group A) = no. Reason: Override of D1: a programme can have a first broadcaster in each country. The first author answered no on S011.
- override: The original language of … is (group A) = no. Reason: Override of D1: a work can have more than one original language. It is one attribute with 'was written in the language of' (rubric v2, check 2), which is in group C; the first author (S002) and the model both answered no.

## By group, in pair ids

| group | n | yes | no | pending | share yes | share no | share pending |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 283 | 247 | 36 | 0 | 87.3 % | 12.7 % | 0.0 % |
| B | 494 | 494 | 0 | 0 | 100.0 % | 0.0 % | 0.0 % |
| C | 1851 | 0 | 1851 | 0 | 0.0 % | 100.0 % | 0.0 % |
| P | 9 | 5 | 4 | 0 | 55.6 % | 44.4 % | 0.0 % |
| **all** | 2637 | 746 | 1891 | 0 | 28.3 % | 71.7 % | 0.0 % |

## By group, in distinct sentence pairs

| group | n | yes | no | pending | share yes | share no | share pending |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 174 | 145 | 29 | 0 | 83.3 % | 16.7 % | 0.0 % |
| B | 293 | 293 | 0 | 0 | 100.0 % | 0.0 % | 0.0 % |
| C | 1218 | 0 | 1218 | 0 | 0.0 % | 100.0 % | 0.0 % |
| P | 7 | 3 | 4 | 0 | 42.9 % | 57.1 % | 0.0 % |
| **all** | 1692 | 441 | 1251 | 0 | 26.1 % | 73.9 % | 0.0 % |

Strict share of update conflicts: 746 of 2637 pair ids (28.3 %), 441 of 1692 sentence pairs (26.1 %).

## Against the model's first-guideline `strict_conflict`

In pair ids. Pending labels are not compared.

| rows | label | rule | compared | differ | pending |
| --- | --- | --- | ---: | ---: | ---: |
| group A | | | 283 | 29 | 0 |
| group B | | | 494 | 0 | 0 |
| group C | | | 1851 | 0 | 0 |
| group P | | | 9 | 1 | 0 |
| **all** | | | 2637 | 30 | 0 |
| A: The origianl broadcaster of … is | no | override | 29 | 29 | 0 |
| A: The original language of … is | no | override | 7 | 0 | 0 |
| A: died in the city of | yes | D1 | 52 | 0 | 0 |
| A: was born in the city of | yes | D1 | 48 | 0 | 0 |
| A: was created in the country of | yes | D1 | 121 | 0 | 0 |
| A: was founded in the city of | yes | D1 | 26 | 0 | 0 |
| B: The Governor of … is | yes | D2 | 2 | 0 | 0 |
| B: The capital of … is | yes | D2 | 67 | 0 | 0 |
| B: The chairperson of … is | yes | D2 | 39 | 0 | 0 |
| B: The chief executive officer of … is | yes | D2 | 43 | 0 | 0 |
| B: The director of … is | yes | D2 | 26 | 0 | 0 |
| B: The head coach of … is | yes | D2 | 18 | 0 | 0 |
| B: The headquarters of … is located in the city of | yes | D2 | 70 | 0 | 0 |
| B: The name of the current head of state in … is | yes | D2 | 26 | 0 | 0 |
| B: The name of the current head of the … government is | yes | D2 | 36 | 0 | 0 |
| B: is located in the continent of | yes | D2 | 71 | 0 | 0 |
| B: is married to | yes | D2 | 91 | 0 | 0 |
| B: unparsed | yes | D2 | 5 | 0 | 0 |
| C: 's child is | no | D3+D4=no | 30 | 0 | 0 |
| C: The author of … is | no | D3+D4=no | 150 | 0 | 0 |
| C: The company that produced … is | no | D3+D4=no | 35 | 0 | 0 |
| C: The official language of … is | no | D3+D4=no | 47 | 0 | 0 |
| C: The type of music that … plays is | no | D3+D4=no | 52 | 0 | 0 |
| C: The univeristy where … was educated is | no | D3+D4=no | 74 | 0 | 0 |
| C: is a citizen of | no | D3+D4=no | 331 | 0 | 0 |
| C: is affiliated with the religion of | no | D3+D4=no | 161 | 0 | 0 |
| C: is associated with the sport of | no | D3+D4=no | 224 | 0 | 0 |
| C: is employed by | no | D3+D4=no | 43 | 0 | 0 |
| C: is famous for | no | D3+D4=no | 47 | 0 | 0 |
| C: plays the position of | no | D3+D4=no | 136 | 0 | 0 |
| C: speaks the language of | no | D3+D4=no | 48 | 0 | 0 |
| C: was created by | no | D3+D4=no | 93 | 0 | 0 |
| C: was developed by | no | D3+D4=no | 74 | 0 | 0 |
| C: was founded by | no | D3+D4=no | 116 | 0 | 0 |
| C: was performed by | no | D3+D4=no | 94 | 0 | 0 |
| C: was written in the language of | no | D3+D4=no | 34 | 0 | 0 |
| C: worked in the city of | no | D3+D4=no | 30 | 0 | 0 |
| C: works in the field of | no | D3+D4=no | 32 | 0 | 0 |
| P: The name of the current head of the … government is / unparsed | yes | P->D2 | 5 | 0 | 0 |
| P: The original language of … is / was written in the language of | no | P->override / D3+D4=no | 4 | 1 | 0 |

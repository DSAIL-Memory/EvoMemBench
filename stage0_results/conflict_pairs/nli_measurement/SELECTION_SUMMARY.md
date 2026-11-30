# NLI measurement: the selection

2135 distinct sentence pairs, 4270 forward passes (both directions). Counts only: nothing here comes from an NLI model. The pairs are those of the preliminary run of 23 November 2026, rebuilt from committed inputs.

Selection SHA-256: `ca7c1d214c7510e63acd4656be1001bef578db6fb0c4645fe5f0992041d2134d`

## By kind

| kind | sentence pairs |
| --- | ---: |
| Update conflicts (same referent, same relation, different value) | 1692 |
| Same referent and relation, values compatible (containment, alias) | 26 |
| Human-labelled pairs of no other kind | 24 |
| Negatives: different referent, same relation | 150 |
| Negatives: same referent, different relation | 120 |
| Negatives: referent and relation both differ | 123 |

## Update conflicts, by group of the decision table

| group | sentence pairs | strict yes | strict no | pair ids | strict yes (pair ids) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 174 | 145 | 29 | 283 | 247 |
| B | 293 | 293 | 0 | 494 | 494 |
| C | 1218 | 0 | 1218 | 1851 | 0 |
| P | 7 | 3 | 4 | 9 | 5 |
| **all** | 1692 | 441 | 1251 | 2637 | 746 |

## Other kinds, by the decision table's answer for the relation

`single`: the table resolves the relation to strict conflict yes; `multi`: to no; `None`: the two sentences use different relations and the table has no row for the pair.

| kind | single | multi | None |
| --- | ---: | ---: | ---: |
| Same referent and relation, values compatible (containment, alias) | 4 | 21 | 1 |
| Human-labelled pairs of no other kind | 8 | 14 | 2 |
| Negatives: different referent, same relation | 37 | 113 | 0 |
| Negatives: same referent, different relation | 1 | 0 | 119 |
| Negatives: referent and relation both differ | 0 | 0 | 123 |

## Human-labelled pairs

89 sentence pairs carry the authors' earlier labels (seed sheet by the co-author, disagreement review by the first author) (43 update_conflict, 22 compatible_values, 24 human_only). 11 were labelled on both sheets; a pair labelled on both sheets keeps the later answer, and the two answers differ on 1 (P059/D002).

| stratum | sentence pairs |
| --- | ---: |
| strict_conflict yes | 17 |
| update_conflict yes, strict_conflict no | 36 |
| update_conflict no, same referent | 24 |
| update_conflict no, different referent | 12 |

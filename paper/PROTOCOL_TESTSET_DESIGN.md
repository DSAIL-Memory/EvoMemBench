# Fact-disjoint test set and calibration split: construction

**DRAFT, 24 Nov 2026, not yet registered.** It fills in §2 ("Data") of
`PROTOCOL_GENERALISATION.md` and is merged into it at registration. Items marked **[A]** were
decided by the first author on 24 November; items marked **[P]** are proposals of the Claude
session that both authors still have to accept or change. **No record, name pool or question is
generated before registration.** Code and tests written before that day run on a toy registry.

The frame fixed by `PROTOCOL_GENERALISATION.md` is unchanged: one test store of 1,200–1,500
free-text records about fictitious entities, one per line with a leading serial, at most nine
4,096-token chunks; 300 conflicted and 100 unique questions, half of the conflicted ones on ten
benchmark relations (seen) and half on ten new single-valued relations (unseen); a look-alike
for every conflicted key; a calibration split with disjoint entities and none of the unseen
relations.

## 1. Relations

**[A]** Ten relations of the benchmark, five with a place or category as value and five with a
person. Six hold one value at a time and four (marked multi) normally hold several, because
about 70 per cent of the benchmark's update conflicts lie in multi-valued relations.

| id | Canonical sentence | Subject | Value pool | Kind | Question |
|---|---|---|---|---|---|
| s01 | {s} was born in the city of {o}. | person | city | single | In which city was {s} born? |
| s02 | The headquarters of {s} is located in the city of {o}. | organisation | city | single | In which city is the headquarters of {s} located? |
| s03 | The capital of {s} is {o}. | country | city | single | What is the capital of {s}? |
| s04 | {s} is a citizen of {o}. | person | country | multi | What is the country of citizenship of {s}? |
| s05 | {s} is associated with the sport of {o}. | person | sport | multi | Which sport is {s} associated with? |
| s06 | The chief executive officer of {s} is {o}. | organisation | business person | single | Who is the chief executive officer of {s}? |
| s07 | The head coach of {s} is {o}. | team | coach | single | Who is the head coach of {s}? |
| s08 | {s} is married to {o}. | person | public figure | single | Who is {s} married to? |
| s09 | The author of {s} is {o}. | book | writer | multi | Who is the author of {s}? |
| s10 | {s} was founded by {o}. | organisation | business person | multi | Who founded {s}? |

**[A]** Ten new relations, none a near-synonym of any of the benchmark's 37, each holding one
value at a time.

| id | Canonical sentence | Subject | Value pool | Question |
|---|---|---|---|---|
| u01 | The currency of {s} is the {o}. | country | currency | What is the currency of {s}? |
| u02 | The blood type of {s} is {o}. | person | blood type | What is the blood type of {s}? |
| u03 | The home stadium of {s} is {o}. | team | stadium | What is the home stadium of {s}? |
| u04 | The port of registry of {s} is {o}. | ship | port | What is the port of registry of {s}? |
| u05 | The main hub of {s} is {o}. | airline | airport | What is the main hub of {s}? |
| u06 | The doctoral advisor of {s} is {o}. | person | scientist | Who is the doctoral advisor of {s}? |
| u07 | The architect of {s} is {o}. | building | architect | Who is the architect of {s}? |
| u08 | The editor-in-chief of {s} is {o}. | magazine | journalist | Who is the editor-in-chief of {s}? |
| u09 | The captain of {s} is {o}. | team | athlete | Who is the captain of {s}? |
| u10 | The patron saint of {s} is {o}. | town | saint | Who is the patron saint of {s}? |

**[P]** Ten further benchmark relations appear in the calibration split only, so that the refit
sees twenty relations as the test store does: died in the city of; was founded in the city of;
was created in the country of; is located in the continent of; is affiliated with the religion
of; speaks the language of; the university where … was educated; is employed by; the
chairperson of; was performed by.

## 2. Subjects and values

- **[A]** Subjects are fictitious; values are real (real cities, countries, sports, currencies,
  stadiums, people).
- **[P]** Subject names are composed by seeded code from committed lists of name parts, one
  scheme per subject type (person, organisation, country, town, team, book, song, ship, airline,
  building, magazine). No language model writes a name. A name is rejected if it equals a value
  of any pool or another generated name, ignoring case.
- **[P]** Every questioned key has its own subject. Subjects of the test store and of every
  calibration store are disjoint.
- **[P]** Value pools are committed lists, one per value kind, with people listed by the role
  they are known for. Within a pool no entry is an alias of, contains, or is contained in
  another, and no entry is a substring of another (the scorer is substring match). For the
  seen relations each pool is split by seed into a test half and a calibration half, so the
  two splits share neither subjects nor values there.
- **[P]** Within a key, the two values are different entries of the pool.

## 3. The test store: 1,250 records

| Part | Records | Rule |
|---|---|---|
| Conflicted keys | 600 | 300 keys, 15 per relation, two versions each |
| Look-alikes | 300 | One per conflicted key: same relation, a fresh subject. 150 share a value with the key (75 its old value, 75 its new one), 150 do not; balanced within seen and unseen |
| Unique keys | 100 | 5 per relation, one version, questioned |
| Other facts | 250 | A second fact about a questioned subject under another relation that fits its type; one version, not questioned |

- **[P]** Questions: 300 on conflicted keys and 100 on unique keys; the reference answer is the
  value of the key's highest serial.
- **[P]** Serials: the 1,250 records are put in a seeded random order and numbered from 0 in
  the benchmark's format; of a key's two positions the old version takes the lower.
- **[P]** The store must fit in nine chunks under the benchmark's own chunker. Assembly fails
  if it does not; nothing is trimmed silently.
- **[P]** Pair labels are fixed at construction and kept offline: a key's two versions are an
  update conflict, and a strict conflict when the relation is of the single kind (the rule of
  the annotation protocol's decision table); a look-alike and either version are not a conflict.

## 4. Wording of the records

- **[A]** Half of the conflicted keys state both versions in the same frame, half in different
  frames; results are reported for the two halves apart. 150 keys each, balanced within seen
  and unseen and as evenly over relations as 15 allows.
- **[A]** Two levels of rewording are used and a third is excluded.
  - Level 1, wording: the clause keeps its structure and the attribute is worded differently
    ("Mira Halden lives in Oslo." / "Mira Halden resides in Oslo.").
  - Level 2, structure: the clause is rebuilt ("The city where Mira Halden lives is Oslo.").
  - Excluded: indirect statement, where the fact has to be inferred ("Since last spring, Oslo
    has been home for Mira Halden.").
- **[A]** Every record is one sentence that states one fact, with the full subject and the
  full value in it; no time expression, no pronoun in place of the subject, no added
  information, no hedge, no negation.
- **[P]** Every record is reworded from its canonical sentence by one language model,
  `[PARAPHRASER]`, at a level drawn by seed. A same-frame key is reworded once; its new version
  is the same sentence with the value replaced by code. A different-frame key gets two
  independent rewordings, one of each level, which must differ after subject and value are
  masked.
- **[P]** An automatic filter accepts a rewording only if it is one sentence of at most 30
  words, contains subject and value verbatim, contains no digit, no time expression from a
  committed list and no pronoun from a committed list, and differs from the canonical sentence.
  After three refused attempts the record takes a hand-written level 2 frame from a committed
  list and is flagged; the number of flagged records is reported. No sentence is edited by hand.
- **[P]** `[PARAPHRASER]` is open. Proposal: a hosted model reached from outside this
  repository, with model identifier, version, dates, prompts and every call logged; the
  alternative is an open-weights model on the GPU machine, which others can rerun exactly but
  which is also a relative of the answering models.

## 5. The calibration split

**[P]** Four stores built by the same generator and the same `[PARAPHRASER]`, each with the
composition of the test store, over the ten seen relations and the ten calibration-only ones:
1,200 version pairs and 1,600 questions, against the minimum of 1,000 and 200. Their subjects
are disjoint from the test store's and from each other's; their values come from the
calibration halves of the pools. Four stores is a proposal: the minimum of 1,000 version pairs
does not fit in one store of nine chunks.

## 6. Inspection, hashing, provenance

- **[P]** The first author inspects 50 records of the test store, drawn by seed and stratified
  by seen and unseen and by level, against five criteria: one fact; subject and value present;
  meaning of the canonical sentence kept; natural English; the subject is not a real entity.
  The set passes if at most two records fail. If more fail, the generator is changed by a dated
  amendment and the whole set is regenerated; single records are never repaired.
- **[P]** A manifest holds the SHA-256 of the store, the questions and the label file of the
  test store and of each calibration store, with the generator's commit, the seeds, the
  rewording model and its dates, the record counts and the number of flagged records. It is
  committed before any embedding or answering model reads the files.
- **[P]** Seeds: 2026112601 for the test store, 2026112611 to 2026112614 for the calibration
  stores.

## 7. Files (contract between the generator's parts)

Package `hnav/labeling/genset/` (offline tier: it holds reference answers).

| Step | Module | Reads | Writes |
|---|---|---|---|
| Registry | `registry.py`, `data/` | relation table, value pools, name parts, frame lists | — |
| Plan | `plan.py`, `names.py` | registry, split, seed | `plan.jsonl`: one canonical record per line, nothing reworded |
| Rewording | `paraphrase.py`, `filters.py`, `prompts/` | `plan.jsonl` | `reworded.jsonl`, `rewording_log.jsonl` |
| Assembly | `assemble.py` | `reworded.jsonl` | store text, questions, label file, pair labels, manifest |

A record of `plan.jsonl`:

```json
{"record_id": "t0001", "split": "test", "store": "test", "position": 17,
 "role": "old", "key_id": "k0001", "relation_id": "s01", "seen": true,
 "subject": "Mira Halden", "subject_type": "person", "value": "Oslo",
 "canonical": "Mira Halden was born in the city of Oslo.",
 "frame_condition": "same", "level": "L2", "frame_source": null,
 "lookalike_of": null, "shares": null, "questioned": true}
```

- `role` is `old`, `new`, `unique`, `lookalike` or `other`.
- `frame_condition` is `same` or `different` for the two versions of a conflicted key and
  `none` for every other record.
- `frame_source`: for the new version of a same-frame key, the `record_id` of its old version;
  the rewording step copies that record's sentence and replaces the value. Otherwise null.
- `lookalike_of` is the `key_id` a look-alike belongs to; `shares` is `old`, `new` or `none`.

A record of `reworded.jsonl` is the same object with two more fields: `text`, the sentence that
goes into the store, and `rewording`, an object with `attempts`, `flagged`, `model`, `prompt_sha`
and `source` (`model`, `copied` for a same-frame new version, or `fallback`).

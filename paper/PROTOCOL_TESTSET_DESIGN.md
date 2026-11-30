# Fact-disjoint test set and calibration split: construction

**DRAFT, 24 Nov 2026; relation table and pool rule revised 25 Nov 2026; not yet registered.**
It fills in §2 ("Data") of `PROTOCOL_GENERALISATION.md` and is merged into it at registration. Items marked **[A]** were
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

**[A]** Ten relations of the benchmark and ten new ones (decision of 24 November). **[A]** The
share of relations whose value is a person is reduced (direction of the first author,
25 November; the table of 24 November had ten of twenty). The specifics below are proposals
**[P]** of the Claude session of 25 November: six of twenty, three seen and three unseen, chosen
by rules that use only how often a relation occurs in the benchmark and a seeded draw, never how
the method scores on a relation.

**Why six of twenty [P].** In the benchmark's 2,388 core conflict pairs, 747 (31 per cent) lie
in the 13 relations whose value is a person
(`stage0_results/dev_method/relations/benchmark_relation_counts.csv`, built from the gold
conflict dataset by the script beside it). Six of twenty relations with 15 conflicted keys each
give 90 of 300 conflicted keys, 30 per cent, the nearest share to the benchmark's that twenty
equally sized relations allow.

**Seen relations: the rule [P].** Of the five person-valued benchmark relations in the table of
24 November, the three with the most core conflict pairs are kept: "The author of" (149), "was
founded by" (116), "is married to" (91). "The chief executive officer of" (43) and "The head
coach of" (18) are dropped. They are replaced by the two benchmark relations with the most core
conflict pairs among those whose value is not a person and that the table does not hold already
as seen or calibration-only: "plays the position of" (128) and "was developed by" (74; the next
candidate, "The official language of", has 46). The same five relations follow when only the
calibration subsets sh_6k and sh_32k are counted (author 50, founded by 44, married to 36
against 20 and 6; position 38 and developed by 26 against 20).

Both replacements are multi-valued in the decision table (group C), so the table now has four
single-valued and six multi-valued seen relations, where the table of 24 November had six and
four. The rule leaves no choice here: the only single-valued benchmark relations with a
non-person value that are not yet in the table are "The original broadcaster of" (29 core pairs)
and "The original language of" (7). The authors can take those two instead if four multi-valued
relations are wanted; the cost is two relations that are rare in the benchmark. For
orientation: of the benchmark's 2,670 update conflicts (tiers core and update-only fork of the
gold conflict dataset), 1,892 (71 per cent) lie in relations of group C; of the 2,388 core
pairs, 1,613 (68 per cent). This replaces the earlier unsourced statement "about 70 per cent";
the numbers are in `benchmark_relation_counts_summary.json`. With six multi-valued seen
relations, 60 of the 150 seen conflicted keys carry the strict label (§3) instead of 90.

| id | Canonical sentence | Subject | Value pool | Kind | Question |
|---|---|---|---|---|---|
| s01 | {s} was born in the city of {o}. | person | city | single | In which city was {s} born? |
| s02 | The headquarters of {s} is located in the city of {o}. | organisation | city | single | In which city is the headquarters of {s} located? |
| s03 | The capital of {s} is {o}. | country | city | single | What is the capital of {s}? |
| s04 | {s} is a citizen of {o}. | person | country | multi | What is the country of citizenship of {s}? |
| s05 | {s} is associated with the sport of {o}. | person | sport | multi | Which sport is {s} associated with? |
| s06 | {s} plays the position of {o}. | person | position | multi | Which position does {s} play? |
| s07 | {s} was developed by {o}. | product | developer | multi | Which organisation developed {s}? |
| s08 | {s} is married to {o}. | person | public figure | single | Who is {s} married to? |
| s09 | The author of {s} is {o}. | book | writer | multi | Who is the author of {s}? |
| s10 | {s} was founded by {o}. | organisation | business person | multi | Who founded {s}? |

**[A]** Ten new relations, none a near-synonym of any of the benchmark's 37, each holding one
value at a time. **[P]** Three of them have a person as value. No benchmark frequency exists
for new relations, so two of the five person-valued ones of 24 November were dropped by a seeded
draw, `random.Random(20261125).sample(["u06", "u07", "u08", "u09", "u10"], 2)` over the ids of
that table, which gave u06 (the doctoral advisor of) and u08 (the editor-in-chief of). They are
replaced by two single-valued relations whose value is of a kind no other unseen relation uses
and that is not a person: a mountain and a flower. The kept person-valued relations are
renumbered u08 to u10.

| id | Canonical sentence | Subject | Value pool | Question |
|---|---|---|---|---|
| u01 | The currency of {s} is the {o}. | country | currency | What is the currency of {s}? |
| u02 | The blood type of {s} is {o}. | person | blood type | What is the blood type of {s}? |
| u03 | The home stadium of {s} is {o}. | team | stadium | What is the home stadium of {s}? |
| u04 | The port of registry of {s} is {o}. | ship | port | What is the port of registry of {s}? |
| u05 | The main hub of {s} is {o}. | airline | airport | What is the main hub of {s}? |
| u06 | The highest mountain of {s} is {o}. | country | mountain | What is the highest mountain of {s}? |
| u07 | The official flower of {s} is the {o}. | town | flower | What is the official flower of {s}? |
| u08 | The architect of {s} is {o}. | building | architect | Who is the architect of {s}? |
| u09 | The captain of {s} is {o}. | team | athlete | Who is the captain of {s}? |
| u10 | The patron saint of {s} is {o}. | town | saint | Who is the patron saint of {s}? |

**[P]** Ten further benchmark relations appear in the calibration split only, so that the refit
sees twenty relations as the test store does: died in the city of; was founded in the city of;
was created in the country of; is located in the continent of; is affiliated with the religion
of; speaks the language of; the university where … was educated; is employed by; the
chairperson of; was performed by. Two of these have a person as value, so a calibration store
has five person-valued relations of twenty, not six.

## 2. Subjects and values

- **[A]** Subjects are fictitious; values are real (real cities, countries, sports, currencies,
  stadiums, people).
- **[P]** Subject names are composed by seeded code from committed lists of name parts, one
  scheme per subject type (person, organisation, country, town, team, book, song, ship, airline,
  building, magazine, product). No language model writes a name. A name is rejected if it equals a value
  of any pool or another generated name, ignoring case.
- **[P]** Every questioned key has its own subject. Subjects of the test store and of every
  calibration store are disjoint.
- **[P]** Value pools are committed lists, one per value kind, with people listed by the role
  they are known for. Within a pool no entry is an alias of another, and no entry is a
  substring of another **as the scorer sees the two**: in lower case, with punctuation and the
  articles a, an and the removed (the scorer is substring match on that form). The rule has no
  exception. The pools of 24 November broke it in the blood types: "B positive" lies inside "AB
  positive", and "A positive" is scored as "positive", which lies inside every positive type.
  The blood-type pool is therefore the four types "B positive", "B negative", "O positive" and
  "O negative". No value of one pool equals a value of another, and among pools that answer the
  same kind of question (the pools of people; of organisations; of towns) no entry lies inside
  an entry of another pool. For the seen relations each pool is split by seed into a test half
  and a calibration half, so the two splits share neither subjects nor values there.
- **[P]** Open point for the authors: with four values, each blood type occurs in about a
  quarter of that relation's records. If that is unwanted, the relation has to be exchanged for
  another single-valued one with a larger pool; this is a change to the table of 24 November
  and is left to the first author.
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
- **[A]** `[PARAPHRASER]` is Claude Sonnet 5.5 (`claude-sonnet-5-5`) at reasoning effort
  high, decided by the first author on 25 November. It is reached from outside this
  repository, with model identifier, client version, dates, prompts and every call logged, and
  its output is committed, so that the stores can be rebuilt without calling it again. It is
  not the hosted answering model (Claude Opus 5.5) and is no relative of the local answering
  models. The rewording backend does not pass an effort setting yet; that is added before
  the first trial call.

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

## 8. What the generator built on 24 November adds or tightens

The generator was written from this design on 24 November (`hnav/labeling/genset/`, tested on a
toy registry; no record of the real set exists). Where it had to choose, it chose as follows.
All of these are **[P]** and are folded into the sections above at registration.

**Registry and names**
- The pools are split into a test half and a calibration half by a fixed seed of the registry
  (20261126), not by a store's seed, so every store sees the same split; names use a second
  fixed seed (20261127). A pool is split when relations of both splits use it.
- A name is refused if it equals, contains or lies inside any pool value or an earlier name of
  its store (the design said "equals"). Names carry no diacritics. Which store a name belongs
  to follows from a salted hash of the name, so the five stores are disjoint by construction.
- No value is in two pools; no value has a digit or a full stop. (Superseded on 25 November:
  the registry no longer lists pairs "never put in one key"; see §2.)
- Pool sizes: 24 to 72 entries; the closed pools have 4 (blood type) and 7 (continent). The
  lists were compiled by Claude Fable 5.2 from general knowledge (24 November; the pools
  position, developer, mountain and flower on 25 November) and are to be checked by an author
  before registration. `hnav/labeling/genset/data/README.md` lists every entry changed on
  25 November and the pools to look at by eye.
- Calibration-only relations: subject types and pools as in `data/relations.json`; their kind
  follows the decision table.

**Store**
- A store has 700 distinct subjects and 950 keys. "Other" facts go to subjects of a type that
  has more than one relation (300 eligible in the test store with the table of 25 November),
  at most one per subject, with a
  value that neither equals nor contains a value of the subject's questioned key.
- Levels: a same-frame key has one level for both versions; a different-frame key has one of
  each, the order balanced; the other roles are half and half.

**Rewording**
- A transport failure (the call itself fails) stops the run, which can be resumed; an answer
  that is not the requested JSON, or that lacks a record, counts as a refused attempt. No record
  gets more than three attempts across runs.
- The model is not told why a sentence was refused.
- A sentence is refused as the source of a same-frame key if its value does not occur exactly
  once outside the subject, or if the copy made from it would fail the filter.
- A copy of a flagged sentence is flagged, so the flagged count can exceed the fallback count;
  both are reported.
- What the filter cannot catch, and the inspection of §6 therefore has to: a shift of tense
  alone, added information, an indirect statement that keeps subject and value, hedges and
  negations other than the listed words.

**Assembly**
- Assembly rebuilds the plan from registry and seed and requires the reworded file to match it
  field by field; a change to the generator after planning stops it.
- Beyond the checks of §3 it refuses a store in which: the two versions of a same-frame key
  differ once the value is masked; the two versions of a different-frame key coincide once
  subject and value are masked; a version's sentence contains the other version's value.
- Outputs per store: `store.txt`, `questions.jsonl`, `labels.csv`, `pair_labels.csv`,
  `manifest.json`.
- The registered seeds are refused without `--registered-commit <hash>`.

**Not yet verified or built**
- The nine-chunk budget: the machine the generator was written on has neither `nltk` nor
  `tiktoken`. The canonical sentences come to about 19 tokens a record against a budget of 29.5;
  rewordings are longer. The check runs where the benchmark's chunker is installed.
- The flags that isolate a `claude -p` call from user settings have not been tried with a real
  call; a trial of a few records comes before the registered run.
- A file in the benchmark's own item format, and a command for the manifest over all five
  stores.

## 9. What the generator changed in the night of 24–25 November (all **[P]** unless marked)

Built and tested in the night of 24–25 November 2026; no model was called and no record of a
registered store exists. Where this section and an earlier one disagree, this one describes
the code.

- **Look-alikes that share a frame.** Half of the look-alikes (150) take the frame of the key
  they belong to: the sentence of one of its versions with the subject, and the value where it
  differs, replaced by code (`lookalike_frame_source`). The share is exact over the store and
  within one of a half in every cell of relation × frame condition × value shared. Reason: a
  same-frame key's two versions are one sentence with the value replaced, so without such
  look-alikes token overlap alone would separate versions from look-alikes.
- **Balance.** Frame condition is balanced inside person-valued and inside multi-valued
  relations (within one key of a half).
- **Sentence length.** The filter allows 22 words, not 30. Measured with the benchmark's own
  chunker (`stage0_results/genset_dev/chunk_budget.json`): a 1,250-record store with every
  record at W words fits nine chunks up to W = 23 and takes twelve at 30. The rewording
  prompts changed with the limit, so their hashes changed.
- **Records cut at a chunk boundary.** The benchmark's chunker separates a record's serial
  from its sentence at every chunk boundary (5 of 5 in a full-size stub store); a nine-chunk
  store will have about 8 such records, of any role. Assembly lists them in the manifest
  (`chunk_check.serials_cut_from_their_record`). Open: whether assembly should move questioned
  keys' records away from the boundaries by a seeded swap (not built).
- **Development stores.** `dev1`–`dev9`, seeds 2026112501–2026112509, split `dev`, sizes small
  (326 records) and full. Their subjects come from a reserved partition of the name space that
  no registered store draws from; they use the calibration relations and the calibration half
  of every pool only, so no test-only relation and no test-half value appears in development.
  A development store is refused wherever a registered store is expected, and the reverse.
  Reserving the partition changed which names the registered stores will draw; none had been
  drawn.
- **Frame twins** (calibration and development only): N pairs of a level 1 and a level 2
  rewording of one fact, same subject and same value, in their own files (`twins.jsonl`,
  `twins_texts.json`), never in a store. They let a refit estimate what changes when only the
  wording changes. Refused for the test split.
- **Rewording model's effort.** `--effort` is passed to the client and recorded in every log
  line, every `rewording` object and the manifest; a store cannot be resumed at another
  effort. Two processes cannot write one output, log or work directory.
- **Values and the scorer.** Plan and assembly compare values, and names, after the scorer's
  normalisation, through the registry.
- **Files added to the contract of §7** (nothing renamed or removed): plan field
  `lookalike_frame_source`; twin records with `role: "twin"`; `rewording.effort`;
  `frame_labels.csv` (`serial, record_id, split, frame_source, lookalike_frame_source,
  masked_frame`); `pair_frame_labels.csv` (`pair_type, key_id, record_id_a, record_id_b,
  shares_value, frame_shared, same_masked_frame`); manifest fields `size`,
  `lookalike_frame_share`, `frames.*`, four counts of frame sharing, `rewording.efforts`,
  `chunk_check.*`. `labels.csv` and `pair_labels.csv` are unchanged.
- **Still untried with a real call:** the client's isolation flags and `--effort`.

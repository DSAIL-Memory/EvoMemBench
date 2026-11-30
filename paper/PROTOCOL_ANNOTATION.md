# Pair-label annotation: protocol

**DRAFT v0.2, 24 Nov 2026, not yet registered.** E. Kutlu, Ş. Özönder. Stages 1–4 were carried
out on 22–23 November, before this text was written; for them this document is a record, not a
plan. Stage 0 was decided by the first author on 24 November and awaits the co-author's
signature. Stage 6 is still to come and is fixed here before it starts; for stage 5 see §6,
items 9–11. To be registered together with `PROTOCOL_GENERALISATION.md`; later changes are dated
amendments. v0.2 corrects who filled the seed sheet (§6, item 7) and records the decisions of
24 November.

## 1. Purpose

To give every pair of the conflict dataset (54,569 pair ids, 47,052 distinct sentence pairs) a
label whose origin is known, with human effort spent where it decides something: on the rules, on
a seed sample, on every pair where label sources disagree, and on an independent blind check.
The design is human-seeded, model-scaled and human-audited. The released labels of the dataset
(`gold_update`, `gold_strict`) are never overwritten; the labels produced here are added beside them.

## 2. Labels and instrument

Two outcome labels per pair. `update_conflict`: under one current value per (entity, attribute)
slot, one sentence replaces the other's value. `strict_conflict`: the two sentences cannot both
be true of the entity at the same time. Four component checks (`same_referent`, `same_relation`,
`context_overlap`, `values_incompatible`) explain an `update_conflict` answer.

The instrument is the written rubric. Rubric v1 (22 November) was ambiguous on five points, found
during stages 1–4 and listed in §6. Rubric v2 (`paper/RUBRIC_V2.md`, fixed 24 November) settles
them and is used from stage 5 on. Under v2 an annotator answers yes, no or unsure; unsure is
reserved for two cases (whether two wordings name one attribute; whether one value contains the
other), and a pair on which either annotator answers unsure receives no human label.

## 3. Label sources

Every label is stored with its source and no source is ever reported as another.

| Source | What it is |
|---|---|
| parser | Rule-based template parser; same subject and relation, different value |
| GPT-5 mini | One call per pair, six fields; the basis of the released labels |
| Fable 5.2 | Claude Fable 5.2 subagents following the guideline of stage 2 |
| rule table | Authors' decision table applied by code (stage 0) |
| annotator A, annotator B | The two authors, each labelling blind and alone. A is E. Kutlu (first author), B is Ş. Özönder |

## 4. Stages

| # | Stage | Who | Blind to | Gate, fixed beforehand | Status |
|---|---|---|---|---|---|
| 0 | **Rules.** Rubric v2, which also says what counts as containment, and a decision table of 40 rows (the 37 relations of the benchmark, one row for sentences outside its templates, two rows for pairs of wordings): whether a relation holds one value at a time, and whether mutually exclusive values of a multi-valued relation count as a strict conflict. | A and B together | — | Both authors sign the table | Decided by A on 24 Nov; B's signature pending |
| 1 | **Seed.** 60 pairs labelled on six fields: 50 from the tiers where parser and GPT-5 mini disagree, 10 controls. | B | All machine labels, tier, the key | — | Done 22 Nov |
| 2 | **Calibration.** A guideline is written from 40 seed pairs. One model worker labels the other 20 without seeing their labels. | Fable 5.2 | The 20 held-out labels | Agreement with B at least 0.85 on `update_conflict` and 0.80 on each other field | Passed: 20/20 on five fields, 19/20 on `strict_conflict` |
| 3 | **Scale.** Model workers label every remaining pair in batches of 100, from the guideline alone. Second-pass batches carry 10 hidden repeats of first-pass pairs. | Fable 5.2, 91 workers | Tier, subset, cosine, every other label | Every batch file valid; repeats and duplicate texts reported | Done: 54,509 pair ids (54,529 with the 20 of stage 2) |
| 4 | **Disagreement review.** Every sentence pair on which the model's `update_conflict` differs from the released label is labelled by a human. | A | Which source said what | — | Done 23 Nov: 40 sentence pairs, 57 pair ids |
| 5 | **Independent audit.** Both annotators label the same sample, each alone, under rubric v2, on two sheets. Main sheet, 150 sentence pairs: the 40 of stage 4; 40 drawn at random from pairs every source calls a conflict; 40 from the look-alike negatives at cosine 0.94 or above; 15 on which GPT-5 mini alone says no; 15 on which GPT-5 mini alone says yes. Test-set sheet, 50 pairs from the new test set, built when that set exists. Two questions per pair (`update_conflict`, `strict_conflict`), three answers (yes, no, unsure). The page records the seconds spent on each pair and the moment it was completed. | A and B | Every machine label, each other; for the limits see §6, item 10 | Label files frozen before agreement is computed | Main sheet drawn and built 24 Nov (seed 20261126); no answer given yet |
| 6 | **Assembly.** One table, one row per pair id, one column per source. Final `update_conflict`: the human label where stage 4 or 5 gives one (the two annotators settle their differences by discussion), otherwise the label on which the sources agree. Final `strict_conflict`: the rule table alone (`strict_by_rule_labels.csv`). The table as decided sends no pair to per-pair judgement, so no model pass is made. | Code | — | A test rebuilds the table from committed inputs | To do, Week 5 |

Stage 5 reports Cohen's kappa between the annotators, each annotator's agreement with every
machine source, and, for the 80 pairs on which every source agrees, the number on which a human
contradicts the agreed label, with an upper bound on that error rate. Every figure is computed
over the pairs both annotators answered yes or no, and is given with the number of pairs used
and the number left out as unsure. The 40 pairs of stage 4 are reported apart from the 110 that
no human had labelled before.

**Thresholds for the wording of the paper,** fixed on 24 November at the first author's
instruction, after both sheets were filled and before either was scored against a machine
label. (That the two sheets agree on all but one pair was already known to the authors.)

- Between the annotators, `update_conflict`: Cohen's kappa of 0.80 or more is reported as
  "validated by two annotators"; 0.67 to 0.80 is stated as a limitation; below 0.67 the phrase
  "human-validated" is not used.
- The model's `update_conflict` labels against the human label (the pairs on which both
  annotators give the same yes or no): they are described as "validated against human labels"
  if kappa over a sheet is 0.80 or more and agreement on its pairs that no human had
  labelled before is 0.90 or more. Each sheet is reported with how it was filled. Agreement is reported for every stratum whatever the outcome.
- `strict_conflict` has no threshold; it is assigned by rule and the agreement is reported.
- No label produced by a model is called a human label or a gold label, whatever the scores.

*Not yet agreed:* a third annotator who is not an author.

## 5. Results so far

- **Seed (stage 1).** On the 50 disputed pairs annotator B sided with the parser on 38 and with
  GPT-5 mini on 12; on the 10 controls with both.
- **Calibration (stage 2).** 20 of 20 on `update_conflict`; 19 of 20 on all six fields.
- **Scale (stage 3).** 54,509 pair ids in about 25 minutes of wall-clock time and about 10
  million tokens. 4,920 of 4,920 hidden repeats received the same six labels; of 7,092 sentence
  pairs labelled more than once under different ids, 7,091 received the same six labels.
- **Disagreement review (stage 4).** The model's label differs from the released one on 57 pair
  ids (40 sentence pairs). Annotator A agreed with the model on 56 of the 57. Ten of the 40
  sentence pairs had been in the seed and shown to the model as examples; on the 30 others A
  agreed with the model on 29. The model had been calibrated on B's seed labels, not on A's.
- **Independent audit (stage 5), first sheet (§6, item 12).** The two annotators, working
  separately, give the same `update_conflict` answer on 149 of 150 pairs (kappa 0.987) and the
  same `strict_conflict` answer on 149 (kappa 0.964); they differ on one pair. Neither answered
  unsure. The model's `update_conflict` agrees with A on 150 and with B on 149. On the 40 pairs
  of stage 4 both side with the model on all 40. On the 110 pairs every source agrees on, no
  pair is contradicted by both annotators (Wilson 95 per cent upper limit 0.034).
- **Rules (stage 0), as decided by A on 24 November.** Relations that hold one value by
  definition and those that hold one at a time in the ordinary case are strict conflicts;
  relations for which several values are normal are not, whatever the two values are; the
  original language and the first broadcaster of a work are moved to the last kind. Applied by
  code, 746 of the 2,637 pair ids the model calls an update conflict are strict conflicts
  (441 of 1,692 sentence pairs); 30 pair ids differ from the model's label of stage 3.

## 6. Deviations and limits, stated as they are

1. **Stages 1–4 were not registered in advance.** The pass mark of stage 2 was committed before
   the held-out run; nothing else was.
2. **Rubric v1 was ambiguous** on: whether "values that can coexist" are compatible; when
   contexts fail to overlap; whether the referent is the subject as written; which office titles
   are one relation; and `strict_conflict`, which it defined in two ways that disagree.
   `strict_conflict` labels made under v1, by anyone, are not used.
3. **The model was calibrated on annotator B.** B labelled the seed, so B's agreement with the
   model is not independent evidence. A's is: A reviewed the disagreements of stage 4 without
   having labelled the seed, and labels in stage 5. A was not blind to the purpose of stage 4
   (every pair on that sheet is one on which the model and the released label differ).
4. **Both annotators are authors.**
5. **The model workers were blind by instruction.** They ran as general-purpose agents inside
   the repository, could have opened other files, and very probably had the repository's
   `CLAUDE.md` in context, which describes the dataset's label conventions (no pair labels).
6. **A `strict_conflict` reference sheet of 23 November is excluded.** Twelve of its 103 rows
   were labelled by a human (which of the two annotators is still to be confirmed); the other
   91 were filled by a language model at A's request. The sheet is kept as received and used
   for nothing.
7. **Provenance of the two human sheets, corrected on 24 November.** Version 0.1 of this
   protocol recorded a statement of 23 November that A had filled both the stage 1 sheet
   (60 pairs) and the stage 4 sheet (40 pairs). On 24 November A corrected it: the stage 1
   sheet was filled by B, working on A's computer; the stage 4 sheet was filled by A. Neither
   sheet carries per-item timing or the annotator's name, so this rests on A's statement; the
   stage 5 page records the time of every answer. Files written before the correction that
   call the seed labels "the first author's" are corrected or carry a dated note.
8. **No NLI score is shown to any annotator, human or model.** The method under study verifies
   with an NLI model.
9. **The stage 5 sample was drawn before registration.** The draw is fixed by the seed and the
   quotas committed on 23 November; the sheet was built on 24 November at A's request, from the
   rubric committed immediately before it. This protocol was not yet registered on that day.
10. **Neither annotator is blind to all of the stage 5 sample.** A labelled the 40 pairs of
    stage 4 before, under rubric v1, and took part in setting the rules of stage 0 with those
    pairs in view. B labelled ten of those 40 in the seed. The 110 other pairs of the main
    sheet had been labelled by no human; they carry the independent evidence.
11. **The rules of stage 0 were set after stages 1–4, and with their results known.** The
    decision of 23 November on `strict_conflict` (two values that exclude each other count)
    was replaced on 24 November: a sentence that could not be true on its own does not make a
    strict conflict. Some answers given under rubric v1 differ from what v2 prescribes; they
    are kept as given.
12. **How the first stage 5 sheet was filled.** Each annotator decided every answer alone,
    and neither saw the other's answers (authors' statement, 24 and 25 November). The answers
    were then entered into the sheet file with a software tool, which chose no answer. The
    released files therefore hold the answers only; the page's time columns do not record
    reading time and are not released, and this sheet has no record of reading time. A
    second sheet was drawn on
    24 November (seed 2026112402; 150 sentence pairs, none of them on the first sheet and none
    from stage 4; 50 on which every source says conflict, 50 look-alike negatives, 25 on which
    GPT-5 mini alone says no and 25 on which it alone says yes).

## 7. What the paper may say

Once stage 5 is done: one author labelled a seed of 60 pairs; a guideline written from 40 of
them was checked on the other 20; a large language model then labelled the remaining 54,509
pairs under that guideline; every pair on which it differed from the released label was
reviewed by the other author; both authors then labelled, independently and under a revised
rubric, those pairs and a random sample of pairs on which all sources agree, with kappa
reported. `strict_conflict` was assigned by a rule table the authors fixed, not pair by pair.

Not to be said: that the dataset is human-labelled; that the model labels are gold; that the
annotators were independent of the authors.

## 8. Files

`hnav/labeling/audit_human_pilot.py`, `audit_model_annotator.py`, `audit_disagreement_review.py`,
`strict_decision_table.py`, `audit_validation.py` (code and tests);
`.claude/skills/pair-labelling/SKILL.md` (guideline of stage 2); `paper/RUBRIC_V2.md` and the
two annotator texts `RUBRIC_V2_ANNOTATOR_EN.txt`, `RUBRIC_V2_ANNOTATOR_TR.txt`;
`stage0_results/conflict_pairs/human_pilot/`, `model_annotation/`, `disagreement_review/`,
`strict_review/` (sheets, keys, labels, summaries, run log, the decision table and
`strict_by_rule_labels.csv`), `validation/` (stage 5 sheet, page and key);
`paper/journal/YAPILANLAR.md` (log).

# Seven-week plan, revised 23 November 2026

Target: submit to *Natural Language Processing* (Cambridge) on **Thursday 14 January 2027**.

This replaces the plan of 21 November. It keeps that plan's experiments, gates and writing
track, moves every date one week later, and reshapes the claims after the label work of
22–23 November (`YAPILANLAR.md`). Tasks marked **New** or **Changed** differ from the 21 November
plan. Who does a task: **E** = Ege, **Ş** = co-author, **C** = a Claude session in this
repository, **GPU** = a run on the GPU machine.

Trust labels are those of the readiness report: **[J]** journal rule, **[S n/8]** seen in n of 8
sampled papers, **[I]** inference.

## 0. Where the work stands (25 November, about 02:30, end of the night session) and what comes next

Written at the end of the night of 24–25 November 2026 on the second computer. The sections below
this one are still the text of 23 November, with dated status notes where 25 November (about 01:00, and
about 02:30 at the end of the night session) changed them; where they disagree with this section, this section holds. The log is in
`YAPILANLAR.md` (sections of 24 November, 25 November and the night); how to resume is in
`DEVIR_NOTU.md`, Section 11.

Three kinds of statement are kept apart in this section: **decided** (by the first author),
**proposed** (by the Claude session, awaiting the first author's answer) and **open**.

**Decided by the first author in the early hours of 25 November**

- The development stage before registration goes ahead (it was a proposal in this section
  until then). GPU work is on the GPU day (the next GPU session). Its date is not fixed: the first author said "tomorrow" at about 01:00 on 25 November.
- The aim is that the method works on the new set. That is an aim: nothing has been measured
  on reworded text.
- Still standing from earlier on 25 November: `[PARAPHRASER]` Claude Sonnet 5.5 at effort
  high, `[HOSTED]` Claude Opus 5.5 at effort medium, `[ENCODER]` bge-m3; the threshold is to
  come from the set's own cosine distribution; the share of person-valued relations is reduced.

**How to read the night's numbers**

Every number of the night is on the calibration stores sh_6k and sh_32k, on template
sentences, with raw cosine, and where a verification step is needed with the stand-in "every
same-relation pair passes" (the worst case measured for the NLI check). They show direction.
They are not results of the real screen (whitened cosine, probe, NLI), which is measured on
the GPU machine, and they say nothing about reworded pairs. The numbers of the identity
candidates come from a simulation and are no evidence about real embeddings. The numbers
themselves are in `YAPILANLAR.md` and in the summary files named below, not here.

No answering, rewording, embedding or NLI model was called in the night. No record of a
registered store exists. sh_64k was not used for any choice. The method's default behaviour
is unchanged: every new behaviour is an option whose default reproduces the committed outputs.

**What exists now, by area**

- **Labels** (the four items below are unchanged from the text of 25 November).
  - **`strict_conflict` is decided and applied** by rule (first author; the co-author
    confirmed the decision table, reported by the first author on 5 December 2026): 746 of 2,637 pair ids (28.3 per cent), 441 of 1,692 sentence
    pairs. Files: `strict_review/decision_table.csv`, `strict_by_rule_labels.csv`,
    `STRICT_BY_RULE_SUMMARY.md`.
  - **Rubric v2 is fixed** (first author; the co-author to confirm), with a third answer
    "unsure". The annotators' text: `paper/RUBRIC_V2_ANNOTATOR_EN.txt`, `..._TR.txt`.
  - **First validation sheet scored** (150 sentence pairs, labelled by the two authors
    separately): `update_conflict` kappa 0.987 (149 of 150), `strict_conflict` kappa 0.964;
    the model's `update_conflict` agrees on 150 and on 149; no pair of the 110 on which all
    sources agree is contradicted by both (upper limit 3.4 per cent). The thresholds fixed in
    the protocol are met. Files: `stage0_results/conflict_pairs/validation/`. A second sheet of
    150 fresh pairs is drawn and unused (`validation_round2/`).
  - **The record of how the first validation sheet was filled was reworded**
    (`PROTOCOL_ANNOTATION.md` §6 item 12, which is the text to cite;
    `stage0_results/conflict_pairs/validation/README.md`). The earlier open item, a statement by
    the authors about that sheet, no longer exists.
- **Protocol text.** `PROTOCOL_GENERALISATION_ADDITIONS.md` now holds, all as proposals: the
  resolutions of 25 November (record-level page, three inconsistencies), the findings of the
  design audit, the person-valued share, the strict score, and the contingency "If the error
  does not appear on fictitious subjects". `PROTOCOL_TESTSET_DESIGN.md` has the new relation
  tables (§1) and §9, what the generator changed. Nothing is registered.
- **Method candidates** (code with tests; development measurements under
  `stage0_results/dev_method/`):
  - deletion rules, `hnav/core/supersession.py`, option `ReadGate(deletion_rule=…)`, default
    `component` (today's rule); replay in `rule_replay/`. Under the stand-in, the per-record
    rules (`nearest_partner`, `mutual_nearest`) leave far fewer harmful deletions than
    `component` without losing superseded records; no rule reaches zero; `direct_edge` (the
    "edge-level grouping fix" of the earlier plan) leaves most of the harm;
  - store-relative similarity, `hnav/core/local_scaling.py`, threshold selection on a wide
    grid with a flagged fallback, `hnav/stage1/select_threshold_rule.py`; analysis in
    `scaling/`. Under the stand-in it raises recall, most on person-valued relations, lowers
    it on relations with near-duplicate subjects, and with the `component` rule it makes harm
    worse at loose thresholds;
  - the two together and the residual, `hnav/core/pair_isolation.py`; `combined/`. Under the
    stand-in, scaling with a per-record rule adds recall at the strict end and no safety at
    equal recall; no isolation guard reaches zero harm without losing about half the recall;
    the residual is a single-record key deleted by a same-value look-alike whose subject is a
    near-synonym; the selection rule's fallback fires for every combination;
  - identity when the wording changes, `hnav/geometry_filter/identity_candidates.py`;
    simulation only (`synthetic_bed/`);
  - refit without the template parser, `hnav/geometry_filter/construction_labels.py` and
    `refit_from_labels.py`; nine interpretations of "the existing procedure" (I1–I9) are
    listed in the module docstring for the protocol to state; no number measured.
- **Test-set generator** (`hnav/labeling/genset/`). Relation table with 6 of 20
  person-valued relations; development split `dev1`–`dev9` (seeds 2026112501–2026112509,
  reserved name partition, calibration relations and pool halves only); half of the
  look-alikes share their key's frame; frame twins; `--effort` for the rewording client (the
  option that was missing on 25 November); word limit 22, from the measured chunk budget.
  Plans of `dev1` (326 records, 100 questions) and `dev2` (1,250 records, 400 questions) and
  the rewording commands are in `stage0_results/genset_dev/`. Plans only: no record has been
  reworded, and the client's isolation flags and `--effort` are untried with a real call.
- **A generated store through the benchmark pipeline.**
  `hnav/labeling/genset/export_benchmark_item.py`, `hnav/stage1/store_labels.py`,
  `pipelines/_shared/custom_store.py`, `pipelines/dev_store/`; runbook
  `pipelines/DEV_STORE_RUNBOOK.md`. Nothing real run. Run time is an estimate from committed
  per-call times (800 calls: about 85 minutes on Qwen3-4B, about 44 on Phi-4-mini).
- **Measurement for the GPU day.** `hnav/stage1/dev_measure.py`: one command for score
  distributions by pair class from the construction labels, NLI pass rates, the deletion
  replay for every similarity and rule, the committed screen on sh_6k and sh_32k, and the
  keep-or-drop table. It refuses sh_64k, sh_262k and registered stores; smoke outputs cannot
  be read as data. Only its smoke path has run.
- **Strict score.** `hnav/stage1/strict_score.py`, also in `hosted_reference.py score`. The
  committed campaign re-scored (`stage0_results/strict_score/`): the standard score is
  reproduced in every cell, 11 answers are rejected, no comparison changes sign or
  significance (0 of 150). Whether it enters the protocol is a proposal (below).
- **Ready since 24 November, not run:** the hosted-model runner
  (`hnav/stage1/hosted_reference.py`; no model called); the NLI measurement with the paper's
  verifier (`hnav/labeling/nli_measurement.py`, commands in
  `stage0_results/conflict_pairs/nli_measurement/README.md`).
- **Manuscript.** `paper/hnav_geo_draft.tex` line 128 corrected (sh_6k native accuracies
  stood against the wrong models; the table was right). Reported and not changed: "at most
  one question" on the unique stratum (lines 61, 319, 399) holds only net, discordant pairs
  reach 3/3; `MULTIMODEL_SUMMARY.md` marks every `hnav_geo` sh_64k cell VOID (8 harmful
  deletions) while the draft mentions the 8 only under Limitations.
- **Tests.** The whole suite with the chunker's packages gave 1,356 passed, 3 skipped before
  the measurement script's 25 tests were added (command in `DEVIR_NOTU.md`, Section 11).

*Status on 30 November (laptop):* steps 2 and 3 below are done. `dev1`, `dev2` and both twin
files are reworded (Sonnet 5.5, effort high; two flagged fallback records) and assembled;
the chunk budget is verified. Commits `80f3b31`, `b613649`, `11107f5`, local until pushed.
Before step 4, read the two notes in `YAPILANLAR.md` (30 November): serials cut at chunk
boundaries (1 in `dev1`, 4 in `dev2`; open item 6) and few distinct frames for some relations.
The GPU machine needs these commits, so the next step is a push or a copy.

**Order of work for the GPU day (GPU machine)**

The day, in order, with commands and the check after each step, is
`pipelines/DEV_DAY_RUNBOOK.md`; it is not repeated here. In short:

1. Pull and test.
2. Reword `dev1` (the trial) and then `dev2` and the frame twins with Sonnet 5.5 at effort
   high: the first author, from a plain terminal outside any agent session (commands in
   `stage0_results/genset_dev/README.md`).
3. Assemble the stores; export.
4. Native and oracle runs of Qwen3-4B and Phi-4-mini on a development store, and their
   table. **This is the first measurement and it decides the design** (rule below).
5. `dev_measure.py` with real vectors, on the calibration stores and the development stores.
6. Refit of the screen on the development stores.
7. The committed screen on the pages of sh_6k and sh_32k with `deletion_rule`
   `mutual_nearest` and `nearest_partner` (this command is written and has never been run).
8. Decide which candidates stay.

Not in that runbook and not dependent on registration: the NLI measurement with the paper's
verifier, and the hosted model's ten-question pilot on the original stores (plain terminal,
never an agent session), which also shows whether the usage limits allow the run.

No record of the registered test set is generated and no test question is answered in this
stage.

**The criterion by which a method candidate is kept**

Three numbers, all on development data. A candidate stays only if it

1. makes no harmful deletion on the development stores and on sh_6k and sh_32k;
2. does not lower recall on sh_6k and sh_32k below today's method;
3. raises recall on reworded development pairs.

`dev_measure.py` applies this to every combination (`DEV_MEASURE_SUMMARY.md`). A point chosen
there is chosen on the data it is reported on, so none of these numbers can be quoted as a
result; the operating point of a kept candidate is selected again on the registered
calibration split. sh_64k is not read for any of it.

**The decision rule for the first measurement**

Whether the error appears at all on fictitious subjects (H1) is read from the native and
oracle runs of step 4. The rule was written before the number exists and is a proposal:
`PROTOCOL_GENERALISATION_ADDITIONS.md`, section "If the error does not appear on fictitious
subjects", point 4 (Wilson interval on conflicted questions for both local models; the
outcomes are: design kept, H1 restated as oracle headroom, or the real-subject stratum
carries the confirmatory accuracy test). The session's inference from committed results,
which is not a measurement, is that native accuracy above 50 per cent in at least one model
is more likely than not.

**Waiting for the first author**

1. **Label side.** The co-author's confirmation of rubric v2 (choices [R1]–[R4]), as a dated
   message relayed by the first author. The decision table is confirmed (5 December). Offered and undecided: both authors fill the
   second validation sheet on the page.
2. **Scoring** (proposed): main score = the cut answer under the benchmark's scorer; the
   strict score beside it for every model.
3. **`[MARGIN]`** 5 points (proposed); **`[MODEL]`** for the generative comparator, Qwen3-4B
   (proposed); **`[HARDWARE]`**, the name and card of the GPU machine.
4. **The proposed resolutions** for the record-level page and the three protocol
   inconsistencies (`PROTOCOL_GENERALISATION_ADDITIONS.md`).
5. **Relations.** The seen relations are now 4 single-valued and 6 multi-valued; the
   blood-type pool is down to four values (exchange the relation?); no pool entry has been
   checked against a source.
6. **Chunk boundaries.** Whether assembly should move questioned keys' records away from
   chunk boundaries (the benchmark's chunker cuts a record's serial from its sentence there).
7. **H1 as headroom and the real-subject stratum:** after the first measurement of
   the GPU day.
8. **Registration date:** not set. It follows the development stage. Registration by a public
   commit also needs the push decided.
9. **Email to the editorial office;** main-text budget tags; the method's name (9 December).

**After registration** (unchanged in content; no dates): the test store and the four
calibration stores (planner with `--registered-commit`, rewording with Sonnet 5.5, assembly);
inspection of 50 records by the first author and the quality-control note; the test-set
validation sheet (`audit_validation.py build-test-set`); embedding of the new stores; the
hosted model's reported run on the new set.

**Not built**

- The identity candidates as an axis of the deletion replay (they enter `dev_measure.py` as
  scores only).
- A command for a refit with a store-relative similarity.
- A deletion-plan file for `pipelines/dev_store/run.py` from a kept combination.
- A rule axis in the selection grid of `detector_gap.py` (`--select`).
- The seeded swap that would move questioned keys' records away from chunk boundaries.
- The loader and guards for the proposed real-subject stratum.
- The script that draws the test-set validation sheet's 25 version pairs and 25 look-alikes.
- The record-level index code; the baselines and the generative comparator (Weeks 3–4).

## 1. What the paper claims

Decided with the author on 23 November. Each claim lists what already supports it and what is
still missing; a claim is written in the paper only as far as its evidence goes.

| # | Claim | In hand | Missing | Weeks |
|---|---|---|---|---|
| C1 | **Problem.** When a vector memory holds several versions of a fact, small models read out the superseded value. | Measured: 94 per cent of wrong answers on conflicted questions contain a superseded value. | Whether it survives fictitious entities and a short page. | 2 |
| C2 | **Method and cost.** Version pairs can be found from embedding geometry alone, without a schema, a parser or a generative call, faster and cheaper than with language models. | Pair-level AUROC 0.972 against 0.893 for cosine. Cost of two LLM readers of the same pairs: GPT-5 mini US$19.49 for 54,569 pairs; Claude Fable 5.2 about 10 million tokens. | (a) Pair-level table: geometry, NLI, GPT-5 mini and Fable against human labels, with cost per 1,000 pairs. (b) End to end: a generative extract-then-keep-newest filter against the method, with accuracy, latency and calls. (c) Latency and memory of the filter. | 3–4 |
| C3 | **Effect.** With the filter, a small model answers conflicted questions about as well as a much larger one. | Measured: filtered Qwen3-4B is at or above unfiltered Qwen3.5-9B on all three stores (77 against 39, 77 against 61, 56 against 51). | (a) A large hosted model run in the same harness, unfiltered and filtered (Section 4, Week 2, for which model). (b) The same on the fact-disjoint test set. (c) The simple baselines. | 2–3 |
| C4 | **Scope.** The method detects supersession under a one-value-per-slot convention, not logical contradiction. | Decision of 23 November on `strict_conflict`; preliminary NLI measurement. | The share of update conflicts that are strict conflicts; the NLI measurement with the paper's own model. | 0–1 |
| C5 | **Resource.** Two additions to the FactConsolidation task of MemoryAgentBench: (a) 54,569 fact pairs with two label layers, read by two language models and checked by two human annotators; (b) a fact-disjoint test set of free-text records. | All pairs labelled by GPT-5 mini, by a rule-based parser and by Claude Fable 5.2. One annotator has labelled every pair on which they disagree: 57 pair ids, 40 sentence pairs. | The second annotator; a sample of pairs on which the sources agree; kappa. The test set itself. | 1–4 |

Rules that keep the claims honest:

- **"About as well as a large model" is a measured statement.** The protocol fixes the report
  before the run: accuracy of filtered Qwen3-4B and of the unfiltered and filtered hosted model on
  conflicted questions, the share of the gap between unfiltered Qwen3-4B and the unfiltered hosted model
  that the filter closes, and cost per question. The word "comparable" is used only if the
  filtered small model is within five points of the unfiltered large one; otherwise the paper
  gives the share of the gap closed. *The five-point margin is my proposal [I]; the authors fix
  it at registration.*
- **The hosted model is described as what it is:** a commercial model whose parameter count is
  not published, reached through Claude Code, run at a stated reasoning effort while the small
  models run with thinking disabled. The model is Claude Opus 5.5 at reasoning effort medium
  (decided 25 November; Section 0). These facts go in the text and the limitations.
- **"Checked by two humans and two models" is written out in full:** every pair labelled by two
  language models and a parser; every sentence pair on which they disagree and a stratified
  sample of those on which they agree labelled independently by two annotators, who are the
  authors. Fable 5.2 was calibrated on one annotator's pilot labels, so its agreement with that
  annotator is not independent evidence; its agreement with the second annotator is.
- **No NLI score is shown to any annotator, human or model.** The method verifies with an NLI
  model, so the labels must stay independent of one.
- **The 21 November outcome table still applies.** If the full method does not transfer to the
  fact-disjoint set, the lead claim falls back as that table says, and C2, C4 and C5 carry more
  of the paper.

Not claimed: generality to real agent memory (stated as a hypothesis); safe use in stores with
multi-valued relations; that NLI verifies conflicts; that all pairs are human-labelled; anything
about languages other than English.

## 2. What changed since the 21 November plan

1. **Dates move one week.** Week 1 is 26 November – 2 December; submission is 14 January. The
   three days before Week 1 are used for work that needs no registration (Week 0).
2. **Label validation is redesigned around what the label work found.** The sample is no longer
   500 pairs drawn by tier. It is the 40 sentence pairs on which the label sources disagree, 110
   on which they agree and 50 from the new test set: about 200, labelled by both authors. The
   110 agreement pairs are the part that tests the bulk of the dataset.
3. **The annotators are the authors.** The 21 November plan asked for non-authors. The paper
   states this openly. An outside annotator can be added at revision if a reviewer asks.
4. **The rubric is rewritten before the second annotator starts.** The first rubric was
   ambiguous in ways that produced the disputed tiers (Week 0).
5. **A large-model reference run is added,** because C3 now rests on it. It goes through the
   author's Claude Code subscription, not the API (Week 1 and Week 2).
6. **The generative comparator and the cost analysis move from "should" to "never cut",** and the
   comparator moves one week earlier, because C2 rests on them.
7. **A pair-level comparison with language-model readers is added.** It uses data that already
   exist and costs about a day.
8. **The model-scale section stays in the main text.** The 21 November budget moved it to the
   supplement; it is now the home of C3 (Section 5).
9. **Two small tasks close C4:** the `strict_conflict` pass and the NLI measurement.
10. **Done since 21 November:** open-access funding has been asked about; the co-author has seen
    the protocol draft; a 60-pair pilot, a model annotator pass over all pairs and a review of
    all disagreements are finished.

## 3. Timeline

| Week | Dates | Focus | Milestone | Gate |
|---|---|---|---|---|
| 0 | 23–25 Nov | Rubric, protocol text, journal questions | Protocol ready to register; rubric v2; `strict_conflict` reference labels | — |
| 1 | 26 Nov – 2 Dec | Registration and data | Protocol registered; test and calibration sets built; validation sample drawn | Registration precedes data generation |
| 2 | 3–9 Dec | Phenomenon checks, transfer, large-model reference | Native checks; transfer under three conditions; hosted-model runs; annotation under way | **Framing decision with co-author: 9 Dec** |
| 3 | 10–16 Dec | Baselines, robustness, comparator built | Baseline table; pair-level reader table; annotation complete and frozen | First tables in the manuscript |
| 4 | 17–23 Dec | Cost, labels, generative comparator | Latency table; agreement report; comparator results | Existing text cut to about 11,100 words |
| 5 | 24–30 Dec | Verification and data release | Verified tables; data card; claims memo | **Experimental freeze: 30 Dec** |
| 6 | 31 Dec – 6 Jan | Rewrite | Full draft inside the budget | **Draft to co-author: 4 Jan** |
| 7 | 7–13 Jan | Reproducibility and submission | Complete package | **Go/no-go: 11 Jan; submit: 14 Jan** |

Two tracks run beside the experiments, as before: writing (about one day a week from Week 2) and
annotation (Weeks 1–3).

*Status on 25 November:* the protocol is not registered on 26 November (Section 0). If the
development stage proposed on 25 November is accepted, registration moves by about a week (an
estimate, not a date), and with it Week 1's exit and Week 2's start. Whether the later weeks
absorb that week or a gate moves (the framing decision of 9 December is the first one
affected) has not been worked out and is for the authors to decide; the table above is left
as written until the first author has answered.

*Status on 25 November, about 02:30 (end of the night session):* the development stage was decided by the first author in
the early hours of 25 November and now stands between the start of Week 1 and registration. Registration has
no date; it follows the development stage (Section 0). What moves with registration, by an
amount not yet known: Week 1's registration item and everything that needs a registered
record (the test store and calibration stores, their inspection, the test-set validation
sheet), and from Week 2 onwards every run on the new test set (native checks, transfer, the
hosted model's run on the new set, baselines and the comparator on the new set). What does
not move with it: the NLI measurement with the paper's verifier, the hosted model's
ten-question pilot and its run on the original stores, the record-level index, the pair-level
reader table, the second validation sheet, the email to the editorial office and the writing
track. The dates and gates of the table are left as written; whether a gate moves (the
framing decision of 9 December is the first one affected) is for the authors to decide once
the development stage has an end.

## 4. Week by week

### Week 0 (23–25 November): what can be done before registration

*Status on 25 November:* the list below is the text of 23 November. The `strict_conflict`
items were closed on 24 November by the decision table, and rubric v2 is fixed (the
co-author's confirmation is pending); `[PARAPHRASER]`, `[HOSTED]` and `[ENCODER]` are decided;
registration is not on 26 November. What is still open is in Section 0 and Section 8.

*Status on 25 November, about 02:30 (end of the night session):* the protocol is not "ready to register": the additions
file gained proposals in the night (strict score, person-valued share, the contingency for
H1) that the first author has not yet answered, and the development stage comes first. The
effort option of the rewording backend, missing on 25 November, is built. The email to the
editorial office, the budget tags and the method's name are still open.

- [x] **E** Fill the `strict_conflict` reference sheet (received 23 November, 103 sentence pairs).
- [ ] **E** Two answers the sheet cannot be used without (`YAPILANLAR.md`, 23 November):
  - ~~how the sheet was filled~~ answered 23 November: rows S012–S102 were filled by a model,
    so only the first 12 rows are the annotator's own. Those 91 rows are not a human reference;
  - which rule stands. The sheet follows a relation-only table and says "no" on the two pairs
    that prompted the decision of 23 November (US and ancient Rome citizenship; Lu and New York
    City). Either the table is the rule, or the decision is.
  - **Due before rubric v2 goes to the second annotator (26 November).** If it is still open
    then, rubric v2 goes out with the other five fields, and `strict_conflict` is labelled
    later by both annotators on a separate one-question sheet; nothing else waits for it. The
    last point at which it can be settled without moving a gate is the label report of Week 4.
- [ ] **C**, after those answers:
  - *if the table is the rule:* derive `strict_conflict` from it for all update conflicts. No
    model pass is needed; 360 pair ids (222 sentence pairs) change from yes to no;
  - *if the decision stands:* E re-decides 7 rows that contradict it and 3 borderline ones,
    settles six relations (headquarters, married, continent, broadcaster, director, original
    language), and labels 20–30 added pairs chosen to contain mutually exclusive values. Then
    one Fable 5.2 pass over about 708 sentence pairs (up to 897), batched by relation, in which
    each worker records the period of each value as evidence, with a held-out set that contains
    such pairs. Nothing else is relabelled.
- [ ] **New, 23 November. E, Ş** Read and approve the annotation protocol
      (`paper/PROTOCOL_ANNOTATION.md`, draft v0.1): stages 1–4 are recorded as done, stages 0, 5
      and 6 are fixed before they start. It is registered together with the generalisation
      protocol on 26 November.
- [ ] **New. E, Ş** Fill the decision table of stage 0 (about 45 decisions); it replaces the
      `strict_conflict` reference sheet.
- [ ] **New. C, then E and Ş approve.** Rubric v2 for the two-annotator validation. It settles the
      points the first rubric left open:
  - `values_incompatible` is about the slot: two different values are incompatible even when
    both could hold in the world; aliases and containment are compatible. (The first rubric said
    "values that can coexist are compatible", which is how GPT-5 mini produced the 282 disputed
    pairs.)
  - `context_overlap` is "no" only when the sentences state excluding qualifiers.
  - `same_referent` follows the subject as written; a historical state and its modern successor
    are different.
  - `same_relation` for office titles: which templates count as one relation.
  - containment: a short list of what counts as "a kind of" or "part of".
  - `strict_conflict`: the two sentences cannot both be true of the entity at the same time.
- [ ] **E, Ş** Final protocol text. Add to the draft (`paper/PROTOCOL_GENERALISATION.md`):
  - the full baseline list, with raw cosine + recency and the serial-sorted page;
  - the generative comparator, the cost measurement and the second encoder, with `[MODEL]`,
    `[ENCODER]` and `[HARDWARE]` filled in;
  - **New:** the large-model reference run and its reporting rule (Section 1), with `[HOSTED]`
    and `[MARGIN]` filled in;
  - **New:** the pair-level reader comparison, as a secondary analysis with no success claim;
  - all of these are written out, ready to merge, in `paper/PROTOCOL_GENERALISATION_ADDITIONS.md`;
  - **Changed:** the label-validation design of Section 2, item 2, including what counts as a
    label correction;
  - the phenomenon threshold and the rules for reading negative results.
- [ ] **E** Email the editorial office (NLP@cambridge.org): does the word guideline count
      tables, captions, references and appendices; is about 11,500 words plus a supplement
      acceptable; does the form ask for suggested reviewers; usual time to first decision.
- [ ] **E** Fix the main-text budget and tag each planned table as main or supplement (Section 5).
- [ ] **E, Ş** Two decisions that block nothing yet but should not wait: the method's name
      without the project label, and whether the local commits are pushed (the repository is
      public, so a push publishes the manuscript source and these plans).

Deliverables: protocol ready to register; rubric v2; `strict_conflict` labels; journal email sent.

### Week 1 (26 November – 2 December): registration and data

*Status on 24 November:* the main validation sheet is drawn and scored (first sheet); the
generator, the hosted-model runner and the NLI measurement are written and tested but not run;
everything that produces a new record waits for registration (Section 0).

*Status on 25 November:* registration is not on the first day of this week. If the development
stage is accepted, this week holds that stage (development stores, measurements on the GPU
machine, candidate fixes on development data and the 6K and 32K stores) and the items below
that need the registered test set follow it; if it is not accepted, the list below stands,
with registration as soon as the open protocol items are closed. Items that need no
registration either way: the NLI measurement, the hosted model's ten-question pilot, the
record-level index. The first validation sheet is done; the co-author's labelling item below
is superseded by it.

*Status on 25 November, about 02:30 (end of the night session):* the development stage is decided and begins this week on
the GPU machine (order of the day: `pipelines/DEV_DAY_RUNBOOK.md`; Section 0). Registration,
the first item below, has no date. The items below that produce or use a registered record
(build the test set, build the calibration split, provenance, inspection of 50 examples, the
50 test-set pairs of the validation sample) wait for it. The NLI measurement, the hosted
model's ten-question pilot and the record-level index do not. The runner for the hosted model
is written (24 November); its ten-question test has not been run.

- [ ] **E, Ş** Register the protocol on the first day, before any record is generated: OSF, or
      a public commit whose hash is posted somewhere dated.
- [ ] **C, E** Build the test set: about 400 questions, 300 conflicted and 100 unique;
      fictitious entities, paraphrased free-text records, seen and unseen relations, look-alike
      negatives, labels fixed at construction.
- [ ] **C, E** Build the calibration split: entities disjoint from the test set, none of its
      unseen relations, large enough to refit the probe and thresholds.
- [ ] **C** Record provenance for both: the model that wrote the paraphrases, its version, the
      dates of use, how others can reach it, prompts, seeds, filtering [J].
- [ ] **E** Inspect at least 50 examples by hand; write a short quality-control note.
- [ ] **GPU** Build the record-level index over the 64K store from the existing embeddings.
- [ ] **Changed. C** Draw the validation sample and build its blind sheets, one row per distinct
      sentence pair:
  - 40 pairs on which the label sources disagree (the sheet exists; E has filled it);
  - 110 pairs on which they agree: 40 core version pairs, 40 look-alike negatives nearest the
    0.94 threshold, 15 update-only pairs, 15 quarantined pairs;
  - 50 pairs from the new test set: 25 version pairs and 25 look-alikes.
- [ ] **Ş** Start labelling: the 40 disputed pairs first, with rubric v2 only and without seeing
      E's labels, the pilot examples or any machine label.
- [ ] **New. GPU** Repeat the NLI measurement with the paper's verifier
      (`cross-encoder/nli-deberta-v3-large`) on the 2,135 sentence pairs of the preliminary run:
      contradiction rate on single-valued and multi-valued relations, on containment pairs and
      on look-alike negatives.
- [ ] **New, changed 23 November. C** Write the runner for the hosted model and run a
      ten-question smoke test. The model is reached through the author's Claude Code
      subscription, not the API: one non-interactive `claude -p` call per question from an
      empty directory outside this repository, with the system prompt replaced by the
      benchmark's, tools off, and JSON output for token counts. Same retrieved page, prompt and
      scoring as the local models. The smoke test must show that the reported input tokens
      match the length of our prompt, that is, that nothing else reaches the model. The run is
      **never** done with subagents inside this repository: they receive `CLAUDE.md`, which
      states the benchmark's rule, and they can open the gold answers.
- [ ] **E** Check that the subscription's terms allow an automated evaluation run of this size.
- [ ] **E** Rename and reorganise the repository.

Deliverables: registered protocol; test set and calibration split with provenance and a
quality-control note; record-level index; validation sheets; NLI table; working API adapter.

### Week 2 (3–9 December): phenomenon checks, transfer, large-model reference

*Status on 25 November:* the start of this week depends on the date of registration
(Section 3). If the development stage is accepted, its native-accuracy measurement on
development stores comes before registration; the native check on the registered test set
below stays.

*Status on 25 November, about 02:30 (end of the night session):* the native and oracle runs on a development store are the
first measurement of the GPU day; the rule by which they decide the design is a proposal in
`PROTOCOL_GENERALISATION_ADDITIONS.md` ("If the error does not appear on fictitious
subjects"). Everything in this week that runs on the new test set moves with registration,
which has no date; the hosted model's run on the three original stores does not depend on
it. The framing decision of 9 December is not re-dated here.

Days 1–2, native only
- [ ] **GPU** Native page on the new test set with two answering models: conflicted and unique
      accuracy, and the share of wrong answers that contain a superseded value.
- [ ] **GPU** Native page with record-level top-k retrieval on the 64K store, reference model.
- [ ] **E** Compare both with the protocol's phenomenon threshold.

Days 3–6, transfer
- [ ] **GPU, C** Pair-level evaluation on the new set: raw cosine, ABTT alone, probe alone, the
      full screen; token overlap, common prefix, NER subject match. Seen and unseen relations
      apart; candidate recall at 0.94.
- [ ] **GPU** End to end with two answering models: native, the full method, the method without
      the probe; each under frozen transfer, ABTT re-estimated and recalibrated, in separate
      columns.
- [ ] **C** Count harmful deletions for every plan, with intervals. No threshold is tuned on the
      test set.

**New.** Large-model reference, one to two days
- [ ] **C, E** Run the hosted reference model on the three original stores and the new test
      set, with the unfiltered page and with the filtered page. The deletion plan does not
      depend on the answering model, so the filtered page is the one already built. About 1,400
      calls: 600 on the original stores, 800 on the new set. Which model: **decided
      25 November, Claude Opus 5.5 at reasoning effort medium, one model** (the proposal of
      23 November, Sonnet 5.5 with Haiku 5.5, is withdrawn). Open: whether the usage limits
      allow the run; read from the ten-question pilot.
- [ ] **C** One run per cell; the 64K store is run three times, because the temperature cannot
      be set through this route. Report mean and range there. About 1,800 calls in all.
      Which score counts is proposed in Section 0 (cut score as main, a strict score beside
      it) and not yet answered.
- [ ] **C** Record for every call: model identifier, Claude Code version, flags, date, input and
      output tokens, latency. A subscription has no price per call, so cost per question is
      computed from the measured tokens and the public list price on the day of the run, and
      the paper says so. The journal wants name, version and dates for any AI tool that
      analyses data [J].
- [ ] **C** Report as fixed in the protocol: the three accuracies on conflicted questions, the
      share of the gap closed, cost per question for the hosted model against the small model
      with the filter.
- [ ] *Optional, first to drop:* one open-weights model of about 30B on the GPU machine, so the
      comparison does not rest on a hosted model alone.

Annotation track
- [ ] **E, Ş** Both label the 110 agreement pairs and the 50 test-set pairs; Ş finishes the 40
      disputed pairs. About two hours each.

Writing track, about one day
- [ ] **E** Statements that need no result: funding, competing interests, ethics, author
      contributions, vLLM version string, model-card access dates, Holm reference, GPT-5 mini
      snapshot and dates.
- [ ] **C** Move the development history to the supplement (about 900 words).

**Decision on 9 December, with the co-author.** The outcome table of the 21 November plan
decides the lead claim. **New:** the same meeting settles the wording of C3 from the hosted-model
result (comparable, or share of the gap closed), the method's name, and the final list of
main-text tables.

Deliverables: phenomenon checks; pair-level and end-to-end tables under three conditions;
harmful-deletion analysis; large-model reference table; a written framing decision.

### Week 3 (10–16 December): baselines, robustness, comparator built

- [ ] **GPU** End-to-end baselines, same questions, stores and scoring: raw cosine + recency;
      cosine + NLI + recency; NLI only + recency; token overlap + recency; NER subject key +
      recency; page sorted by serial; delete + move newest to end. Reference model and one
      non-Qwen model on the 64K store and the new set; the two smaller stores for the reference
      model only.
- [ ] **GPU** No-probe ablation for the other four answering models on the three original stores.
- [ ] **C, GPU** Edge-level NLI grouping fix, labelled post hoc everywhere. *25 November:* if
      the development stage is accepted, this fix is tried there, before registration, and is
      then part of the frozen method and not a post hoc change; awaiting the first author's
      answer. *25 November, about 02:30 (end of the night session):* the development stage is decided. Deletion rules were
      built as options (`hnav/core/supersession.py`); in the replay on sh_6k and sh_32k under a
      worst-case stand-in for verification, the direct-edge rule left most of the harm and
      the per-record rules left the least (`stage0_results/dev_method/rule_replay/`). Which
      rule, if any, enters the frozen method is decided from the measurements with the real
      screen, not from that replay.
- [ ] **GPU** Repeat every 64K cell three times; report mean and range.
- [ ] **GPU, C** Second encoder at pair level: bge-m3 (decided 25 November); no end-to-end run.
- [ ] **New. C** Pair-level reader table for C2: for the cosine threshold, the full screen, NLI,
      the rule-based parser, GPT-5 mini and Fable 5.2, agreement with the human labels on
      the validation sample and cost per 1,000 pairs. The parser is shown as the schema-keyed
      reference, not as a competitor.
- [ ] **Changed, moved from Week 4. C** Implement the generative comparator and smoke-test it on
      ten questions.
- [ ] **E** Friday: move finished tables into the manuscript with one draft paragraph each.

Annotation track
- [ ] **E, Ş** Finish. Both label files are frozen before anyone looks at agreement.

Writing track, about one day
- [ ] **C, E** Replace project vocabulary across text, tables and figures.
- [ ] **E** Start the figure fixes that need no result.

Conditional, two days at most, only if everything above is done by 15 December: the Turkish
pair-level check on about 200 hand-translated pairs.

Deliverables: baseline table; no-probe ablation; run-to-run variance; second-encoder
comparison; pair-level reader table; runnable comparator; frozen annotation files.

### Week 4 (17–23 December): cost, labels, generative comparator

- [ ] **GPU** Cost analysis on fixed hardware: embedding latency, NLI latency, filtering time
      per question, GPU memory, number of model calls; one-time preprocessing apart from
      per-question cost; against one generative call of the 4B model. **New:** the same table
      carries the hosted model's cost per question.
- [ ] **Changed. C** Label validation report:
  - Cohen's kappa between the two annotators, field by field;
  - each annotator against GPT-5 mini, Fable 5.2, the parser and the constructed labels of the
    new test set;
  - the two annotators resolve their disagreements by discussion; the result is the human label;
  - the adjudicated label file: the human label where one exists, otherwise the label on which
    the sources agree. The frozen dataset is not overwritten;
  - Table 4 AUROCs recomputed on the adjudicated labels, and how many flips change them (36 of
    the 5,340 evaluation labels differ so far);
  - the share of update conflicts that are strict conflicts.
- [ ] **Changed, moved from Week 5. GPU** Run the generative extract-then-keep-newest comparator:
      same 4B model, stores and questions; native, the method, the strongest non-generative
      baseline, the comparator; accuracy, conflicted accuracy, harmful deletions, latency,
      memory, extra calls. If the week is short, shrink it to the 64K store and the new set.
- [ ] **E** Friday: tables into the manuscript.

Writing track, about one day
- [ ] **C, E** Related Work from five subsections to three (about 1,000 words).
- [ ] **E** Add the citations from this journal; replace preprints with published versions.
- [ ] Gate: the existing text, before new results, is at about 11,100 words.

Optional, only if Week 3 closed on time: LongMemEval feasibility check (two days at most);
record-level retrieval in full.

Deliverables: latency and cost table; agreement report and adjudicated labels; comparator table;
Related Work in three subsections.

### Week 5 (24–30 December): verification, data release, freeze

- [ ] **GPU, C** Finish any comparator cell left from Week 4.
- [ ] **C** Verify: rerun failed cells, check unexpected results, recompute every table from the
      result files, confirm seeds, finalise intervals, reconcile label corrections.
- [ ] **New. C** Assemble the final pair dataset as one table, one row per pair id: the two
      sentences, subset and split, the duplicate-group id, the frozen labels, the GPT-5 mini,
      parser and Fable 5.2 labels, both annotators' labels where they exist, the adjudicated
      `update_conflict`, and the final `strict_conflict` under whichever rule was decided in
      Week 0. A test rebuilds it from the committed inputs and checks the counts.
- [ ] **New. C, E** Prepare the data release:
  - data card: selection frame (cosine at least 0.80, one encoder), the 32,533 unaudited
    candidates, tier definitions, who labelled what, known limits;
  - the 54,529 labelled rows are 47,052 distinct sentence pairs; release with a duplicate-group
    column so that nobody splits train and test across copies of one pair;
  - label files: frozen labels, model labels, human labels, adjudicated labels, rubric v2;
  - licence and citation of the MemoryAgentBench-derived sentences.
- [ ] **E** Count the body against the budget; confirm the main-text figures and tables.
- [ ] **30 December: freeze,** then send the co-author a claims memo: final tables, a draft
      abstract of at most 300 words, the contribution list, the agreed framing, the word count.

After the freeze: no new hypotheses, no new model comparisons, no tuning on the test set, no
post hoc change presented as preregistered.

Deliverables: verified result package; data release folder; claims memo.

### Week 6 (31 December – 6 January): rewrite

- [ ] **E, C** Rewrite abstract, introduction, contributions, results, discussion, limitations
      and conclusion to the 9 December framing and the frozen evidence.
  - Abstract at most 300 words, problem and practical outcome first, about five numbers.
  - The new test set is the headline; the 64K store is "partial overlap with calibration".
  - **New:** the contribution list follows C1–C5.
  - **New:** one paragraph that separates supersession from contradiction and gives the share of
    strict conflicts (C4).
  - **New:** NLI is described by what it was measured to do. If the Week 1 measurement confirms
    the preliminary one, it is a guard against restated values, not a verifier of conflict, and
    the limitation about multi-valued relations is rewritten.
  - **New:** the resource sentence of the abstract says who labelled what; "LLM-adjudicated" goes.
  - The missed preregistered endpoint is stated in Results and in the abstract's last clause.
  - One "Protocol and deviations" paragraph; the rest in the supplement.
- [ ] **E** Narrow the scope claim to stores of atomic fact statements.
- [ ] **E** Explain the English-only choice.
- [ ] **E** Write for readers new to agent memory; define each term at first use.
- [ ] **E, C** Fit the body to about 11,500 words; the supplement must be final [J].
- [ ] **C** House style [J]: three heading levels; "per cent"; sentence-case table headings;
      every table has a source; author–date citations.
- [ ] **E** Figures: larger fonts; "frozen transfer" and "ABTT" labels; no file names; Figure 7A
      cites the right table; 454 against 455 resolved; WCAG 2.1 AA.
- [ ] **4 January: full draft to the co-author.**

Deliverables: rewritten manuscript inside the budget; corrected figures and tables; final supplement.

### Week 7 (7–13 January): reproducibility and submission

- [ ] **Changed. E** AI-use declaration [J], each entry with name, version, dates and access:
  - in the methods: GPT-5 mini (pair labels), Claude Fable 5.2 (pair labels, calibrated on a
    human pilot), the hosted answering model or models, the model that wrote the test-set
    paraphrases;
  - in the acknowledgements: tools used for code and text.
- [ ] **E** Data availability statement with the DOI.
- [ ] **C, E** Release: tagged public repository, persistent DOI, environment specification,
      reproduction instructions, the registered protocol, both datasets with provenance, the
      label files and rubric. Reproduce one central table from a clean clone.
- [ ] **E** Alt text for every figure [J]; cross-check citations and numbering.
- [ ] **E** Author requirements: ORCID linked in ScholarOne; both names and emails on the first
      page; one PDF as "Main Document".
- [ ] **Changed. E** Ethics statement: "Ethical approval was not required." plus one sentence
      that the annotators are the authors.
- [ ] **E** Three or four suggested reviewers, in case the form asks.
- [ ] **E** Confirm the open-access answer before choosing a licence.
- [ ] **E, Ş** Preprint on submission day, or not.
- [ ] **11 January: go/no-go.** Go if the clean-clone reproduction passes and the co-author's
      substantive comments are resolved. Otherwise slip by up to one week; cut nothing from the
      evidence to hold the date.
- [ ] **E** Cover letter and submission on 14 January. Five points: a practical problem; no
      schema, parser or generative call; the evidence, led by the fact-disjoint test and the
      comparison with language models; the released data with its kappa; the limits stated plainly.

## 5. Main-text budget

Target unchanged: body about 11,500 words, abstract at most 300, about 14 figures and tables.
Changes to the 21 November budget, all estimates [I]:

| Item | 21 November | Now | Words |
|---|---|---|---|
| Model-scale comparison (Table 11, Figure 5) | Two sentences; rest to supplement | **Stays in main text**, with the hosted-model rows | +400 kept, +150 new |
| Pair-level reader comparison with cost | — | Merged into the label-agreement table; one paragraph | +150 |
| Supersession against contradiction, strict share | — | One paragraph in the problem setting | +150 |
| Detection inside the retrieved pools | Main text | Supplement; one sentence | −300 |
| "Why identity is decided geometrically", "Read time and write time" | Merged into one subsection | Same, cut harder | −300 |
| Second encoder | About 100 words | One sentence; table in supplement | −50 |
| Generative comparator and cost | About 350 words | Shares one table with the hosted-model cost | −200 |

Net change about zero. The table count stays at nine: the label-agreement table gains the
reader rows and the model table gains the hosted model.

## 6. Cut order if time runs short

Drop in this order:

1. The 262K store experiment.
2. The open-weights 30B reference model.
3. The full LongMemEval run, then its feasibility check.
4. Record-level retrieval in full; the one-day native check in Week 2 stays.
5. The Turkish pair-level check.
6. Repeated 64K runs for three of the five models.
7. The no-probe ablation on the two smaller stores.
8. The second encoder.

Never cut:

- the new-set evaluation under all three conditions, with harmful-deletion counts;
- the phenomenon checks before 9 December;
- the lexical, entity, cosine and NLI baselines end to end;
- the two-annotator validation with kappa;
- **the generative comparator, the cost analysis and the hosted reference run:** C2 and C3
  rest on them;
- the cut to the budget, the mandatory statements, the AI-use declaration and the alt text.

## 7. Risks to the claims

- **The hosted model may be far ahead;** it is Claude Opus 5.5 (decided 25 November). Published
  single-hop scores for hosted models on this task range from 60 to 96 per cent in other
  pipelines. If the filtered small model is not within the margin, C3 is written as the share
  of the gap closed and its cost, and the 4B-against-9B result remains.
- **The model labels were not fully blind.** The labelling subagents ran inside this repository
  and very probably had `CLAUDE.md` in context, which describes the dataset's label conventions
  (no pair-level labels). Recorded in `RUN_LOG.json`; stated in the data card.
- **The filter may help the hosted model as well.** That is a finding for the paper, not against it: the
  manuscript already asks whether read-time deletion helps large models.
- **The generative comparator may be more accurate than the method.** Then C2 is cost and
  independence from a generative call, as the protocol text already says.
- **The annotators are the authors.** A reviewer may ask for an independent annotator. The
  mitigation is in the design: rubric v2 only, blind to each other and to every machine label,
  files frozen before agreement is computed.
- **New, 25 November. The failure may not appear on fictitious subjects (H1),** and the method
  as frozen may miss differently worded and person-valued pairs. Findings of the design audit:
  `PROTOCOL_GENERALISATION_ADDITIONS.md`. *25 November, about 02:30 (end of the night session):* the development stage is
  decided; the contingency for H1 is proposed in the same file; candidate fixes exist as
  options and have been measured only on template sentences with stand-ins (Section 0), so
  this risk is not reduced by any measurement yet.
- **`strict_conflict` needs world knowledge.** Agreement on it may be lower than on the other
  fields. Report it as measured.
- **The NLI measurement so far used another model** (`microsoft/deberta-large-mnli`). Nothing
  about NLI is written until the Week 1 run with the paper's verifier.

## 8. Decisions still open

State at 25 November, about 02:30, end of the night session. "Proposed" means proposed by the session and not yet
answered.

1. **Registration date:** not set; it follows the development stage (Section 0). With it, the
   dates of the items that need the registered test set, and whether a gate moves (E, Ş).
2. **Which method candidates are kept,** by the three-number criterion of Section 0, after
   the measurements of the GPU day on the GPU machine (E).
3. **H1:** proposed, stated as oracle headroom instead of a 50 per cent bar, with an added
   real-subject stratum; the decision rule for the first development measurement is written
   in `PROTOCOL_GENERALISATION_ADDITIONS.md`. To be answered after that measurement (E, Ş).
4. **Scoring:** proposed, the cut answer under the benchmark's scorer as the main score and
   the strict score for every model beside it (E).
5. `[MODEL]`: proposed Qwen3-4B, new test store only. `[MARGIN]`: proposed 5 points.
   `[HARDWARE]`: the GPU machine's name and card are needed from the first author (E, Ş; at
   registration).
6. **The record-level page, the three inconsistencies and the protocol gaps of the audit:**
   proposals in `PROTOCOL_GENERALISATION_ADDITIONS.md`, awaiting the first author's yes. Added
   in the night: the nine interpretations (I1–I9) of "the existing procedure" that the refit
   without the template parser had to choose among
   (`hnav/geometry_filter/refit_from_labels.py`, docstring), for the protocol to state.
7. **Relations and pools:** the seen relations are now 4 single-valued and 6 multi-valued
   (the alternative is in `PROTOCOL_TESTSET_DESIGN.md` §1); the blood-type pool is down to
   four values (exchange the relation?); the check of the value pools against a source; the
   other items marked [P] in the test-set design (E).
8. **Chunk boundaries:** whether assembly should move questioned keys' records away from
   them (E).
9. **Whether the subscription's usage limits allow the hosted run;** read from the
   ten-question pilot.
10. **Label side:** the co-author's confirmation of rubric v2 ([R1]–[R4]; its `strict_conflict`
    paragraph follows the decision table, which is confirmed), as a dated message relayed by
    the first author; whether both authors fill the second
    validation sheet on the page (offered, not decided); a third, non-author annotator.
11. **Manuscript points reported in the night and not changed:** the wording "at most one
    question" on the unique stratum, and the sh_64k `hnav_geo` cells marked VOID in
    `MULTIMODEL_SUMMARY.md` against the draft's text (Section 0) (E).
12. The method's name (9 December).
13. Push: the branch was pushed on 24 November (handoff) and again on 30 November, with the
    work of 24 November (afternoon) and of the night of 24–25 November. Later commits are
    local until the author asks. Registration by public commit needs a push.
14. Preprint on submission day (Week 7).

Closed: `strict_conflict` (24 November, first author; decision table confirmed by the
co-author, reported 5 December); `[PARAPHRASER]` Claude Sonnet 5.5 at effort high, `[HOSTED]` Claude Opus 5.5 at effort
medium, `[ENCODER]` bge-m3 (25 November, first author); the development stage before
registration: yes (25 November, early hours, first author).

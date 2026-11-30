# Generalisation protocol: additions proposed before registration

**DRAFT, 23 Nov 2026.** Text to be merged into `PROTOCOL_GENERALISATION.md` (draft v0.1, which
the co-author has seen) before it is registered on 26 November. v0.1 itself is left untouched
until both authors agree. Five values in square brackets must be fixed at registration:
`[MODEL]`, `[ENCODER]`, `[HARDWARE]`, `[HOSTED]`, `[MARGIN]`. Section numbers are those of v0.1.

Why these additions: the claims agreed on 23 November (`journal/WEEKLY_PLAN.md` §1) compare the
method with language models on cost and accuracy. A comparison added after the results are in
would be read as chosen for its outcome, so each one is written down here with what will be
reported and what may be said.

## §4 Arms — add

- **End to end, two more baselines:** raw cosine with recency and no NLI check; the page sorted
  by serial number with nothing deleted. Thresholds are fitted as for the other baselines.
- **Generative comparator.** One call per question to `[MODEL]` that reads the same retrieved
  records and lists those stating a superseded value; the listed records are deleted (each
  group keeps its highest serial) and the answering step is unchanged. The prompt is written
  and frozen on the calibration split; no test example is used.
  *Suggested `[MODEL]`: Qwen3-4B-Instruct-2507, the reference answering model, so that no new
  model enters the study.*
- **Pair level, second encoder `[ENCODER]`.** The screen is refitted for it by the C3 procedure
  on the calibration split. Pair-level AUROC and TPR at FPR 10⁻³ only; no end-to-end run.
  *Decided by the first author on 25 November: bge-m3.*
- **Hosted reference model `[HOSTED]`.** A commercial model whose weights and parameter count
  are not public, run on the three original stores and the new test store with the same
  retrieved page, prompt and scoring as the local models, in two arms: the unedited page and
  the page after the method's deletions (the frozen plan on the original stores, the C3 plan on
  the new store). It is reached through non-interactive Claude Code calls from an empty
  directory, with the system prompt replaced by the benchmark's and all tools off; a pilot of
  ten questions must show that the reported input tokens match the length of the prompt before
  any reported run. One run per cell; three on the 64K store, because the sampling temperature
  cannot be set through this route. Model identifier, client version, flags, dates and token
  counts are recorded for every call.
  *Decided by the first author on 25 November: `[HOSTED]` is Claude Opus 5.5
  (`claude-opus-5-5`) at reasoning effort medium, one model only. The earlier proposal
  (Sonnet 5.5 with Haiku 5.5 as a second point) is withdrawn; Sonnet 5.5 rewords the new
  stores and therefore does not answer. Open: whether the subscription's usage limits allow
  the run, to be read from the ten-question pilot before any reported run.*

## §5 Secondary analyses — add (exact p-values where a test applies, no success claim)

- **Generative comparator** against native and against H-Nav-GEO under C3 (exact McNemar); its
  harmful-deletion rate as in P2.
- **Cost.** Wall-clock time and peak memory per question for the H-Nav-GEO filter and for the
  generative comparator, median and interquartile range over the test questions, on
  `[HARDWARE]`, with prompt and generated tokens for the comparator. For the hosted model,
  input and output tokens per question and the cost they imply at the public list price on the
  day of the run; the paper states that this is a list-price figure and not an amount paid.
- **Hosted reference.** For each store, conflicted-question accuracy of (i) the local reference
  model on the unedited page, (ii) the same model after the method's deletions, (iii) the
  hosted model on the unedited page, (iv) the hosted model after the deletions. Reported with
  them: the share of the gap closed, ((ii) − (i)) / ((iii) − (i)), given only where (iii)
  exceeds (i); and (iv) − (iii), whether the deletions also help the hosted model.
- **Pair-level readers.** On the validation sample of the annotation protocol
  (`PROTOCOL_ANNOTATION.md`, stage 5), agreement with the human labels of: a cosine threshold,
  the full screen, the NLI check alone, GPT-5 mini and Claude Fable 5.2, with the cost of each
  per 1,000 pairs. The rule-based parser is shown as the schema-keyed reference.
- **Label sensitivity.** Pair-level AUROC and TPR recomputed on the adjudicated labels of the
  annotation protocol (stage 6), beside the figures on the released labels.

## §7 Decisions and negative results — add

- P3 stays restricted to non-generative baselines (H5). The generative comparator is reported
  beside it with its cost. If it is significantly ahead on accuracy, the paper says so and
  states the method's contribution as cost and independence from a generative call.
- **Wording about the hosted model.** The paper says the local model with the method is
  "comparable" to the hosted model only where (ii) is within `[MARGIN]` points of (iii) on
  conflicted questions on the new test store and on the 64K store. Otherwise it reports the
  share of the gap closed and the cost, and makes no claim of parity. The measured comparison
  of the local 4B model after deletions with the local 9B model on the unedited page is
  reported in either case.
  *Proposed `[MARGIN]`: 5 points.*
- The hosted model runs at a stated reasoning effort while the local models run with thinking
  disabled; the paper states this next to the comparison.
- The label validation is governed by `PROTOCOL_ANNOTATION.md`, not by this protocol.

## Proposed resolutions of 25 November (all **[P]**; none is decided)

Written by the Claude session for the authors to accept or change before registration.

**Record-level page (§6 of v0.1).** The text there fixes the size (50 facts) and the order
(rank order). Proposed for what it leaves open:

- *Query:* the question string exactly as the benchmark passes it to its own retriever, embedded
  with the campaign encoder and its query instruction; nothing is added or removed.
- *Index:* one vector per fact of the `sh_64k` store, the committed campaign vectors; cosine
  similarity; ties broken by the lower serial.
- *Layout:* each fact on its own line in the store's own form (serial, full stop, sentence),
  placed where the benchmark puts the retrieved chunks; prompt, answering step and scoring
  unchanged.
- *Order:* nearest first, as v0.1 says. The page sorted by serial is already a separate
  baseline (§4, additions) and is not merged with this one.
- *Which questions count:* the conflicted questions whose page holds both versions of the
  questioned key, decided from the labels offline; the count is reported, and fewer than 30 is
  inconclusive, as v0.1 says.

**Three points on which the two files disagree.**

1. *Runs per cell.* "One run per cell" (§4 of v0.1) is about the local models, which run at
   temperature 0 with an A/A repeat. The hosted model has one run per cell and three on the
   64K store, because its temperature cannot be set. Proposed: the three are reported
   separately with their mean; no test is run on them; no claim rests on a single one.
2. *"The local 9B model".* Proposed definition: Qwen3.5-9B as run in the campaign, on the
   three original stores, from the committed campaign outputs. It is not run on the new test
   store, where the local models are Qwen3-4B-Instruct-2507 and Phi-4-mini-instruct; the
   comparison of the 4B model after deletions with the 9B model on the unedited page is
   therefore given on the original stores only.
3. *The strongest-baseline pool.* Proposed: the two baselines added here (raw cosine with
   recency and no NLI check; the page sorted by serial) enter the pool of P3, since both are
   non-generative and P3 is defined over non-generative baselines. The generative comparator
   stays outside it, as §7 says.

## Findings of the design audit of 25 November, and what they ask of the protocol (all **[P]**)

Two read-only audits compared the design with the method's code and the committed campaign
results. No model was run and no record generated. Figures marked (m) were read or recomputed
from committed files.

**The open question that outweighs the others: whether the failure appears at all (H1).**

- In the benchmark the superseded value is almost always the real-world one (m:
  `presentation_evidence/_scripts/HNAV_POSITION_VS_RECENCY.md`, §6, which calls the confound
  unbroken; 19 of 20 oracle failures name the real-world value). Fictitious subjects remove
  that pull. No committed number shows native accuracy below 50 per cent without it.
- Native conflicted accuracy on the original stores (m): Qwen3-4B 4/74, 19/65, 17/66 and
  Phi-4-mini 14/74, 16/65, 16/66 on 6K, 32K, 64K.
- Options, to be decided by the authors before registration: (a) keep the design and accept
  that "the failure does not survive" is a likely outcome, reported as §7 of v0.1 says;
  (b) a declared pilot before registration, on a small store with its own seed and names that
  is never part of the test set, to measure native accuracy on fictitious subjects with the
  two local models; (c) a mixed test store in which a stated share of the conflicted keys has
  real subjects whose old value is the real one, so that the contrast is designed and not
  left to chance.

**Gaps to close whatever is decided above.**

1. *C3 has no labels to fit on.* The fitting code reads fields of the template parser and of
   the audited dataset (`hnav/geometry_filter/data.py`, `geo_artifact.py`). Proposed: under C3
   these are replaced by the construction labels of the calibration stores (same key, same
   value, look-alikes as hard negatives), and the protocol says so.
2. *The cosine grid.* The grid ends at 0.90 and the pool at 0.88
   (`hnav/stage1/calibrate_read_policy.py`, `geo_artifact.py`). The ten committed pairs that
   state one attribute in two wordings lie at 0.83–0.84 and 0.91–0.93 raw cosine (m), inside
   the band of same-relation, different-subject negatives. Proposed: the grid and the pool
   floor for C3 are written down before registration; if they go below 0.90, these figures
   are the stated reason.
3. *No operating point.* If no grid point reaches zero harmful deletions on calibration, the
   existing rule returns nothing. Proposed: the protocol states what C3 reports then.
4. *P2 has no unit.* The campaign sums deletions per question (1,152 / 1,005 / 532), which
   counts one record many times. Proposed: P2 counts distinct deleted records. With about 240
   of them the criterion allows 5 harmful ones; the 64K run had 8 of 532 (summed), all by
   merging two keys' groups.
5. *The same-frame half can be solved by token overlap.* A key's two versions are one sentence
   with the value replaced, while look-alikes are reworded independently. Proposed: a fixed
   share of look-alikes takes a questioned key's frame by code; the number of distinct masked
   frames per relation is reported; the different-frame half is a declared analysis for P1
   and P3.
6. *Slices are descriptive.* 150 against 150 detects about 16 points, 75 against 75 about 23.
   Proposed: the protocol says seen/unseen and same/different-frame comparisons carry no test;
   H4 is restated as a description.
7. *P1 is well powered.* With 300 conflicted questions a net gain of 5 to 8 points is detected
   with 80 per cent power (campaign gains were 9 to 64 points); P3 is not, except against
   large differences.
8. *Person-valued relations.* Among the benchmark's 2,388 core conflict pairs, 747 (31 per
   cent) are in relations whose value is a person (m: recomputed from
   `gold_conflict_dataset.jsonl.gz`); the design has 10 of 20. Their raw cosine is low even
   in one template: the share of pairs at 0.94 or above is 19 per cent for "was founded by",
   34 for "is married to", 45 for "The author of", against 98 for "was born in the city of"
   and 100 for the headquarters relation; at 0.90 or above the first three are at 76, 87 and
   95 per cent (m). Direction given by the first author on 25 November: fewer person-valued
   relations. Proposed: 6 of 20 (three seen, three unseen), the benchmark's share, the three
   seen ones being the three most frequent in the benchmark (author, founded by, married to),
   a rule that does not look at the method's results.
9. *Small corrections.* A pool holds "B positive" and "AB positive" although §2 of the design
   says no entry is a substring of another; a 30-word sentence does not fit the per-record
   chunk budget, which is unverified; "about 70 per cent in multi-valued relations" (design,
   §1) and "below 0.74" (H3) have no committed source; the NLI measurement with the paper's
   verifier should be run before registration so that the expectation for multi-valued
   relations rests on a number.

## Strict score (proposed 25 November; **[P]**)

The benchmark's scorer counts an answer correct when the reference answer is a substring of it,
so an answer that names both the superseded and the current value counts as correct. The first
author's rule is that such an answer is wrong. Proposed: the benchmark's scorer stays the main
score, for comparability with published figures and with the campaign; beside it every model
is given a **strict score**, correct only if the answer contains the current value and does
not contain the superseded value of the questioned key, where an occurrence lying inside a
longer occurrence of the other value does not count (`hnav/stage1/strict_score.py`). For the
hosted model both scores are given for the full answer and for the answer cut to its first
line and ten words; the cut answer under the benchmark's scorer is the proposed main figure.

Re-scoring the committed campaign (50 runs; `stage0_results/strict_score/`): the standard
score is reproduced in every cell; 11 answers are rejected by the strict score, 10 of them
"rugby union" on one question whose current value "rugby" is contained in its superseded
value, and one answer that names both values; no comparison between the native arm and a
method arm changes sign or significance (0 of 150).

## If the error does not appear on fictitious subjects (study of the night of 24–25 November; **[P]**)

A read-only study of the committed results (calibration stores only; no sh_64k answer was
tabulated) prepared the decision that the first development measurement will force.

**What the committed evidence says** (m = read or tabulated from committed files):

- Native answers on conflicted questions, five models (m): on sh_6k 69 name the new value,
  283 the old one and 18 something else, of 370; on sh_32k 90, 213 and 22 of 325.
- Position, Qwen3-4B on the whole context (m, `stage0_results/stage1/stale_suppression_probe_*`):
  native 4/74 and 7/65 correct on sh_6k and sh_32k; with the new fact moved to the end 20/74
  and 33/65; with the old fact deleted 66/74 and 53/65. With serial, instruction and last
  position all in favour of the new value, 54 of 74 and 32 of 65 answers still give the old
  one.
- After oracle deletion, 19 of 20 remaining failures name the real-world value (m).
- Person-valued relations are no easier or harder for the native model (17 and 25 per cent
  against 19 and 29 for the rest, m).
- Every questioned key of the benchmark has its real-world value as the old one (a reading of
  the 139 keys, not a measurement). No committed arm separates "old" from "believed".

Inference: on fictitious subjects native accuracy will probably rise a great deal; above 50
per cent in at least one model is more likely than not.

**Proposals.**

1. *The phenomenon is stated as headroom, not as a 50 per cent bar.* H1 becomes: on conflicted
   questions the construction-key oracle arm is above the native arm (paired, exact McNemar),
   by a margin fixed before the test. A native accuracy of 60 per cent with an oracle at 95
   still leaves the method 35 points to recover.
2. *A designed contrast on real subjects, as an added stratum.* About 60 conflicted keys taken
   from sh_262k keys that occur in no smaller subset (5,128 such keys; 4,711 with a subject
   unseen in the smaller subsets, all with two versions; counts for the ten seen relations run
   from 14 to 824), reworded like the rest, in three conditions: old value real (the
   benchmark's order), new value real (the two serials exchanged), and the fictitious keys of
   the main store. This measures what the committed notes call the unbroken confound
   (`HNAV_POSITION_VS_RECENCY.md`, "Gap 2") instead of leaving the test exposed to it. It is
   an added stratum for seen relations only, never a replacement. Its cost: a loader, a guard
   against the rewording model "correcting" a counterfactual value, labels. For this stratum
   the paper's wording is "key-disjoint from every store used for fitting or confirmation",
   not "fact-disjoint": sh_262k comes from the same benchmark generator and was embedded in
   Stage 0, though no answer on it was ever produced.
3. *A third option held in reserve:* the old value stated in several records and the new one
   once (a preference mentioned across sessions and then changed). Realistic, cheap in the
   generator; it changes the method's task, since every restatement is one more record to
   delete.
4. *Decision rule for the development measurement,* written before the number exists (95 per
   cent Wilson interval, conflicted questions, both local models): a small development store
   of 80 conflicted questions decides "below 50 per cent" at 31 correct or fewer and "above"
   at 49 or more; a full one of 300 at 133 and 167. Both models below: the design is kept and
   the stratum of point 2 added as secondary. Either model not below, but the oracle gain at
   least 15 points with p < 0.01 in both: H1 as headroom, store kept. Both above and the
   oracle gain under 10 points: the real-subject stratum carries the confirmatory accuracy
   test and the fictitious part carries detection and harm only. Models split: reported as
   model-dependent, stratum added. The small store with the oracle arm is run first (about 25
   minutes for both models by the committed per-call times); the full one only if a model
   lands in the undecidable band.

The strongest objection to point 2, to be answered in the paper and not avoided: the stratum
is benchmark data from the benchmark's generator, so a reader can say that the method's
accuracy gain is shown, once more, on the benchmark's own distribution.

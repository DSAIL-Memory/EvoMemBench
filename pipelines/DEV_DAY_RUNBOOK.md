# Development day runbook: the GPU day

Written in the night of 24–25 November 2026 for the GPU day (the next GPU session). Its date is not fixed: the first author said "tomorrow" at about 01:00 on 25 November. It puts the pieces built that night into one order
for a person at the GPU machine. Nothing below has been run with a real model: every step was
built and tested on a laptop with hash vectors, a rule-based NLI stand-in, a stub rewording
and stub answers. Where a step has its own runbook this file links to it and does not repeat
it.

Everything today is **development data**: sh_6k, sh_32k and the development stores `dev1`
and `dev2` (seeds 2026112501 and 2026112502). Nothing reads sh_64k or sh_262k. Nothing calls
the generator with a registered seed (2026112601, 2026112611 to 2026112614). No result of
today is a result of the paper.

Commands run from the repository root on the GPU machine after `source
hnav/deploy/_activate.sh`, except step 2, which the first author runs from a plain terminal
outside any agent session.

Durations are given where a committed number supports one; otherwise the line says
"unknown".

| Step | What | Needs | Duration |
|---|---|---|---|
| 1 | pull, test suite | no GPU | minutes |
| 2 | reword `dev1`, `dev2` and their frame twins | plain terminal, rewording model | unknown |
| 3 | assemble the stores | no GPU, nltk + tiktoken | seconds |
| 4 | calibration half of the measurement (can run while step 2 is in progress) | GPU 1: embedder, NLI | unknown |
| 5 | export, pages, native runs of the two local models, table | GPU 1: chat server | about 85 + 44 min for a full store (committed budgets) |
| 6 | the measurement on the development stores, with the summary table | GPU 1: embedder, NLI | unknown |
| 7 | refit of the screen on the development stores, measured again | GPU 1 | unknown |
| 8 | committed screen on the benchmark pages with another deletion rule | GPU 1, chat server not needed | unknown |
| 9 | copy back and commit | | |
| 10 | decision table | | |

Steps 4, 6 and 7 load the embedding model and the NLI model on the card. Do not run them
while a chat server of step 5 holds it unless `nvidia-smi` shows room; the order above (4
before the chat server starts, 6 to 8 after it stops) avoids the question.

## 1. Pull and test

```bash
cd /mnt/nvmes/nvme1/egekutlu/EvoMemBench
git pull --ff-only
source hnav/deploy/_activate.sh
python hnav/deploy/check_env.py                       # must exit 0
python -c "import nltk, tiktoken; print('chunker ok')"
pytest hnav/tests/ -q
```

**Check before going on.** The suite is green with torch installed. On the laptop the tests
of the night's work were run file by file; the whole suite was not run there in one piece,
so a failure here is new information: stop and read it. The files of the night:

```bash
pytest hnav/tests/test_dev_measure.py hnav/tests/test_supersession.py \
       hnav/tests/test_local_scaling.py hnav/tests/test_pair_isolation.py \
       hnav/tests/test_identity_candidates.py hnav/tests/test_refit_from_labels.py \
       hnav/tests/test_construction_labels.py hnav/tests/test_genset_assemble.py \
       hnav/tests/test_genset_export_item.py hnav/tests/test_custom_store_run.py -q
```

Then the one-minute rehearsal of today's main command, which must end with three `wrote`
lines and file names that all contain `_SMOKE`:

```bash
python -m hnav.stage1.dev_measure --calibration sh_6k --out /tmp/dev_measure_rehearsal \
       --smoke --pool-floor 0.03
```

## 2. Reword the development stores (first author, plain terminal)

The commands, the trial on `dev1` first, the parallel runs and what to read in the summary
line are in [`stage0_results/genset_dev/README.md`](../stage0_results/genset_dev/README.md),
section "Commands for the GPU day", items 1 and 2. They are not repeated here. Rewording
model: Claude Sonnet 5.5 at reasoning effort high. Duration: unknown (`dev1` is 326 records
in about 13 calls plus 120 twin records; `dev2` is 1,250 records plus 400 twin records).

**Check before going on.** The last line of every `*rewording.stdout` shows `pending 0`;
read `flagged` and `fallback`. The plans must still hash to the values in that README.

## 3. Assemble

Item 3 of the same README (two `assemble` calls per store: the store, then its frame twins).
On this machine `python -m hnav.labeling.genset.assemble ...` can be run directly in place
of the `uv run` form.

**Check before going on** (item 4 of the README, in each `manifest.json`):

- exit status 0 for all four calls; `chunk_check.status` is `verified`;
- `rewording.efforts` is `["high"]`; `counts.flagged` is read and written down;
- `frames.per_relation`: a relation with very few distinct masked frames means the model
  worded all its records alike, and the "own frame" look-alikes of that relation share the
  key's frame after all (`counts.lookalike_pairs_same_masked_frame` against
  `counts.lookalike_pairs_frame_shared`). The tables of step 6 take "same frame" from
  construction (`frame_shared`), so write this difference down: it qualifies every
  different-frame number of the day;
- `chunk_check.serials_cut_from_their_record`: about eight records in a nine-chunk store.
  Step 6 reports deletions with and without the keys of these records.

Each store directory then holds `store.txt`, `questions.jsonl`, `labels.csv`,
`pair_labels.csv`, `frame_labels.csv`, `pair_frame_labels.csv`, `manifest.json`,
`twins.jsonl`, `twins_texts.json`, `twins_manifest.json`.

## 4. The calibration half of the measurement (while step 2 runs)

This needs no reworded store. It replaces the raw-cosine stand-in numbers of
`stage0_results/dev_method/rule_replay/` and `combined/` by numbers under the real screen
and the real NLI, and scores the residual pairs of `combined_replay.json` one by one.

`<YYYY-MM-DD>` in the directory names of this runbook is the date of the run: replace it
before running a command, with the same date in every step.

```bash
OUT=stage0_results/dev_method/measure_<YYYY-MM-DD>
nohup python -m hnav.stage1.dev_measure --calibration sh_6k sh_32k --out $OUT \
      > hnav/_out/dev_measure_calibration.log 2>&1 &
```

Size, from committed counts: the pool is every pair at raw cosine 0.80 or above, 882 pairs
in sh_6k and 16,918 in sh_32k (`audit_candidates_cos080.summary.json`), each put to the NLI
in both directions once; the table is kept in `$OUT/<store>/nli_table_*.json` and read back
by every later run with the same `--out`. Then 1,848 replay cells per store. Duration:
unknown.

**Checks before a number is believed** (in `$OUT/sh_6k/dev_measure.md` and
`$OUT/sh_32k/dev_measure.md`):

1. The line "Vectors against the committed raw cosines of the campaign" must give a largest
   difference at or below 1e-3. If it says "these are not the campaign's vectors", the
   embedder, dtype or truncation length differs from the campaign's (`.env`:
   `HNAV_EMBED_MODEL`, `HNAV_EMBED_DTYPE`, `HNAV_EMBED_MAX_LENGTH`); stop, nothing of the run
   is usable.
2. No file name contains `_SMOKE`.
3. "Operating point", row `component`: today's method replayed on the whole store. The
   campaign had no harmful deletion on these two stores at the operating point on pages; a
   harmful deletion here is possible (a store-level group contains every page-level group;
   convention C3 of the script) and each one is listed under the table. Read them.
4. "Residual cases": how many of the 21 (raw cosine) and 73 (CSLS) pairs behind the
   remaining harmful deletions of the stand-in replay are stopped by the screen, by the NLI,
   or survive. Pairs that survive are printed as sentences. If the near-synonym subjects
   (England / United Kingdom) survive, the residual is real and will occur among the
   look-alikes of the test set.

## 5. Native runs of the two local models on a development store

Follow [`DEV_STORE_RUNBOOK.md`](DEV_STORE_RUNBOOK.md) from its section 1 to its section 6,
with `export STORE=stage0_results/genset_dev/dev2` (the full store: 1,250 records, 400
questions, designed for nine chunks). That runbook has the export to the benchmark's item
format, the page recording, serving, the dry run, the run per model, the table and the
checks that must pass. Decide before its section 4 whether to add `--oracle` (its section 7).

Duration, from that runbook's table of committed budgets: about 85 minutes for
Qwen3-4B-Instruct-2507 and about 44 minutes for Phi-4-mini-instruct for 800 calls at the
prompt size of sh_32k (128 and 66 minutes with `--oracle`).

`dev1` is the small store (326 records, 100 questions) and has fewer than nine chunks; that
runbook's check `chunks_on_page` then needs its `--expect-chunks` option and the number has
to be reported. Use `dev1` for a first pass only if `dev2` is not reworded in time.

**Check before going on.** `VERDICT: all checks passed.` for both models. The number that
decides the design: accuracy of `native` on conflicted questions, and the share of wrong
answers that contain the superseded value. Write both into the table of step 10. The
contingency if the error does not appear on fictitious subjects is in
`paper/PROTOCOL_GENERALISATION_ADDITIONS.md`.

## 6. The measurement on the development stores

After the chat server is stopped. Same output directory as step 4, so the NLI tables of the
calibration stores are read back and not paid for again.

```bash
D=stage0_results/genset_dev
OUT=stage0_results/dev_method/measure_<YYYY-MM-DD>
nohup python -m hnav.stage1.dev_measure --stores $D/dev1 $D/dev2 \
      --calibration sh_6k sh_32k --out $OUT > hnav/_out/dev_measure.log 2>&1 &
```

The labelled identity candidates (frame removal, value complement, energy probe) of each
development store are fitted on the other one and its frame twins, so no store is scored by
a candidate fitted on itself. With one store only, the candidates are fitted on the store
itself and the report says "in-sample".

If the run stops with "exceed --max-nli-pairs": the reworded store has more pairs at raw
cosine 0.80 or above than the limit of 400,000. Write the count down (it is itself a
finding about the store's density) and rerun with `--pool-floor 0.84` in a **new** `--out`
directory, for all stores, so that every store of one summary has one floor.

Duration: unknown.

**What to read, in this order.**

1. `$OUT/dev2/dev_measure.md`, "Are the pairs visible?". Row `version_diff_frame`: how many
   of the reworded version pairs lie below the pool floor, at raw cosine 0.88 / 0.90 / 0.94,
   pass the committed screen, and pass `cos_pair` + screen + NLI together. The audit's
   second failure in one row. Rows `lookalike_*_key_frame` against `lookalike_*_own_frame`:
   whether a look-alike that takes the key's frame passes where one in its own words does
   not.
2. "Scores by pair class" and the AUROC tables: for raw cosine, whitened cosine (committed
   statistics and re-estimated on the store), the screen's margins, CSLS and the local
   margin. Then "Identity candidates": the same for every candidate of
   `identity_candidates.measure_store`. The column to look at is different-frame versions
   against look-alike pairs stating one value.
3. "Operating point": today's method on the store; recall on same-frame and on
   different-frame keys separately; harmful deletions listed as sentences.
4. "Deletion replay on the grid": superseded deleted / harmful, with the different-frame
   recall in brackets, per similarity, for `component`, `nearest_partner` and
   `mutual_nearest`, with and without the committed screen. All eight rules and the guards
   are in the JSON (`cells`).
5. `$OUT/DEV_MEASURE_SUMMARY.md`: one row per candidate combination with the three numbers
   of the keep-or-drop criterion (step 10).

**Checks.** No `_SMOKE` in any file name. The calibration checks of step 4 still hold in
this run's files. `n_cut_records` of each development store equals the manifest's count; if
the report says "chunk check not verified at assembly", go back to step 3.

## 7. Refit of the screen on the development stores

Condition C3 of the protocol by the existing arithmetic on construction labels
(`hnav/geometry_filter/refit_from_labels.py`; its docstring lists every point, I1 to I9,
where the committed procedure could not be carried over literally). Fit on one store,
measure on the other, both ways:

```bash
R=stage0_results/dev_method/refit_<YYYY-MM-DD>
python -m hnav.geometry_filter.refit_from_labels --stores $D/dev2 --out $R/fit_dev2
python -m hnav.geometry_filter.refit_from_labels --stores $D/dev1 --out $R/fit_dev1
```

Exit status 0: a screen and an operating point. Exit status 2: a screen without an operating
point; the printed `flags` say why (`no_zero_harm_point`, `no_point_with_recall`,
`anchor_recall_zero`). That outcome is a result and is written into step 10; no fallback is
applied.

Read `cos_pair`, `tau` and `nli_contradiction` of the printed `operating_point` and pass them
on (the refit's operating-point file has another layout than the campaign's, so the three
values are given by hand):

```bash
python -m hnav.stage1.dev_measure --stores $D/dev1 --calibration sh_6k sh_32k \
       --screen $R/fit_dev2/geo_identity_screen_refit.json --screen-name refit_dev2 \
       --cos-pair <cos_pair> --tau=<tau> --nli-threshold <nli> --skip-identity \
       --out $R/measure_dev1_with_fit_dev2
python -m hnav.stage1.dev_measure --stores $D/dev2 --calibration sh_6k sh_32k \
       --screen $R/fit_dev1/geo_identity_screen_refit.json --screen-name refit_dev1 \
       --cos-pair <cos_pair> --tau=<tau> --nli-threshold <nli> --skip-identity \
       --out $R/measure_dev2_with_fit_dev1
```

Write `--tau=<tau>` with the equals sign: a tau that starts with a minus sign is otherwise
read as an option. Copy the `nli_table_*.json` files of step 6 into the new `--out`
directories first (`cp $OUT/<store>/nli_table_*.json <new out>/<store>/`) to avoid paying
for the pool again; pairs that are missing are scored, nothing else changes.

A screen refitted with a store-relative similarity (the hooks `vector_transform` and
`pair_similarity` of `refit`) has no command line yet; see "Not built" below.

Duration: unknown. The refit asks the NLI for every pair inside a group of a cell, on the
whole store; a cell that would ask for more than 250,000 pairs is skipped and flagged.

## 8. The committed screen on the benchmark's pages with another deletion rule

Steps 4 and 6 replay deletions on the whole store. This step runs the shipped gate on the
pages of the calibration questions, as the campaign did, with only the deletion rule
changed (end of `stage0_results/dev_method/rule_replay/REPLAY_SUMMARY.md`). It needs the
prepass files of the campaign (`hnav/_out/stage1_prepass_sh_{6k,32k}_benchmarkpage.json`),
which exist on the GPU machine only.

```bash
X=stage0_results/dev_method/page_rule_<YYYY-MM-DD>
mkdir -p $X
for RULE in nearest_partner mutual_nearest; do
  python - "$RULE" "$X" <<'EOF'
import json, sys
rule, out = sys.argv[1], sys.argv[2]
op = json.load(open("stage0_results/geometry_filter/geo_operating_point.json"))
op["thresholds"]["deletion_rule"] = rule
json.dump(op, open(f"{out}/geo_operating_point_{rule}.json", "w"), indent=1)
EOF
  for S in sh_6k sh_32k; do
    python hnav/stage1/detector_gap.py --subsets $S --harness retrieval \
           --page-source benchmark --pair-screen geo \
           --geo-artifact stage0_results/geometry_filter/geo_identity_screen.json \
           --operating-point $X/geo_operating_point_$RULE.json --smoke-llm \
           --out $X/detector_gap_${S}_${RULE}_SMOKE.json
  done
done
```

`--smoke-llm` replaces the answering model by a stub, so no chat server is needed and the
file carries `_SMOKE`: its accuracy numbers mean nothing. What is read from it are the
detection counts, which do not depend on the answering model: `n_suppressed`,
`n_suppressed_superseded`, `n_suppressed_harmful`, `pair_recall_pool`. Compare with the
committed operating point (2,157 suppressed, 0 harmful, pool recall 0.7895 over the two
stores, `geo_operating_point.json`). This command was not run in the night: `detector_gap.py`
checks that an operating-point file was frozen for the screen it is asked for and prints
`NOTE: OPERATING-POINT OVERRIDE`; if it refuses the edited file for another reason, record
the message and leave the step. The selection grid (`--select`) has no rule axis.

Duration: unknown.

## 9. Copy back and commit

On the GPU machine, each as its own commit (never `git add -A`):

```bash
git add stage0_results/genset_dev/dev1 stage0_results/genset_dev/dev2
git commit -m "Genset: development stores dev1 and dev2 reworded and assembled (development data)"

git add pipelines/dev_store/results/
git commit -m "Dev store: native and A/A on dev2 for Qwen3-4B and Phi-4-mini (development data)"

git add stage0_results/dev_method/measure_<YYYY-MM-DD> stage0_results/dev_method/refit_<YYYY-MM-DD> \
        stage0_results/dev_method/page_rule_<YYYY-MM-DD>
git commit -m "Method: development measurements with real vectors (development data)"
```

Before the first commit read `git status`: the rewording working directory must be outside
the repository, and no `.env`, key or log with a key may be staged. Before the third: the
`.npz` of a refitted screen is a binary of a few megabytes and is wanted; any `.gz` needs a
`!name.gz` line in the nearest `.gitignore` or it is silently left out (today's files are
`.json`, `.md` and `.npz`). Check with `git status --short --ignored stage0_results/dev_method`
that nothing wanted is ignored. `hnav/_out/` and `hnav/_cache/` are not committed and the
cache is not copied between machines. Push only when the first author asks.

## 10. The decision table

A candidate is kept only if, on development data, it makes no harmful deletion, does not
lower recall on sh_6k and sh_32k against today's method, and raises recall on reworded
development pairs. `DEV_MEASURE_SUMMARY.md` applies exactly this to every combination and
every grid point (`keep`: yes, no, undecided); the table below is for the authors' reading
of it. "Today" is the row `component` of the operating-point replay.

| Question | Where | Answer |
|---|---|---|
| Native accuracy on conflicted questions, Qwen3-4B / Phi-4-mini (95 % interval) | step 5 table | |
| Share of wrong answers that contain the superseded value | step 5 table | |
| Does the test set's design change because of it? (contingency: `PROTOCOL_GENERALISATION_ADDITIONS.md`) | authors | |
| Vectors are the campaign's (largest difference) | step 4, check 1 | |
| Today: harmful deletions on sh_6k + sh_32k, whole store | summary, "Today's method" | |
| Today: recall on sh_6k + sh_32k | same | |
| Today: recall on same-frame / different-frame keys of dev1 + dev2 | same | |
| Reworded version pairs below the pool floor / at raw cosine ≥ 0.94 / passing the committed screen | step 6, reading 1 | |
| Residual pairs surviving the real screen and NLI (of 21 and of 73) | step 4, check 4 | |
| Records cut from their serial; do the harmful counts change without them? | summary, "harmful dev (without cut)" | |

Per candidate (one line each; copy from the summary's row):

| Candidate | Point | Harmful, dev | Harmful, sh_6k + sh_32k | Recall sh_6k + sh_32k (today: …) | Recall reworded (today: …) | Kept? |
|---|---|---|---|---|---|---|
| Deletion rule `nearest_partner` (raw cosine, committed screen) | | | | | | |
| Deletion rule `mutual_nearest` (raw cosine, committed screen) | | | | | | |
| CSLS on raw cosine, per-record rule | | | | | | |
| Local margin on raw cosine, per-record rule | | | | | | |
| Whitened cosine (committed / re-estimated on the store) as the pool similarity | | | | | | |
| CSLS or margin on whitened cosine | | | | | | |
| Isolation guard `gap1_ge_0.05` / `gap5_ge_0.05` | | | | | | |
| Refitted screen (step 7), out of sample | | | | | | |
| Label-free budget threshold (0.5 / 0.25 pairs per record) | per-store tables | | | | | |
| Identity candidates (frame removal, value complement, local centering, energy probe): AUROC of different-frame versions against same-value look-alike pairs, against the committed screen's | step 6, reading 2 | | | | | (measured as a score only; not yet in the replay) |

Three cautions for reading the summary:

- A point is chosen per combination **on the same data it is reported on**. That is allowed
  here (development data) and is the reason none of these numbers can be quoted as a result.
  The operating point of a kept candidate is selected again on the registered calibration
  split.
- Thresholds of a scaled similarity are placed per store from the store's own pool
  (convention C4); a point named 0.90 is a different number in each store.
- The replay is on the whole store; the method acts on a page. Harm on the whole store is an
  upper bound on harm on any page; recall is not the campaign's pool recall. Step 8 is the
  page-level check for the deletion rule alone.

## Not built

- The identity candidates are measured as scores (class distributions, AUROC) and are not
  an axis of the deletion replay: each would need its own threshold rule first.
- A command line for a refit with a store-relative similarity. `refit()` takes
  `vector_transform` and `pair_similarity`; the measurement would have to apply the same
  transform at scoring time. To be written once step 6 says which similarity is worth it.
- A deletion plan file for `pipelines/dev_store/run.py --deletion-plan` from a kept
  combination (section 8 of `DEV_STORE_RUNBOOK.md`). `dev_measure` computes the deleted rows
  of every cell but writes counts, not serial lists.

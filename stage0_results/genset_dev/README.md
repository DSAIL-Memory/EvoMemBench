# Development stores of the generator (development data, not the registered set)

Written on 25 November 2026. Everything here is **development data**: it may be looked at,
fitted on and evaluated on freely. Nothing here is part of the registered test set or of the
calibration split, and by construction nothing here can collide with them:

- seeds 2026112501 (dev1) and 2026112502 (dev2), from the development range
  2026112501–2026112509; the generator refuses these seeds in the test and calibration
  splits and refuses the registered seeds here;
- subjects from the development share of the name space, which no test or calibration
  store can draw from (`hnav/labeling/genset/names.py`);
- relations and values of the calibration split only (the ten seen relations and the ten
  calibration-only ones, calibration halves of the pools): no relation that only the test
  store has, and no value of a test half.

## What is here now

Plans only: canonical sentences, nothing reworded, no model called.

| Store | Size | Records | Keys with two versions | Questions | Twin pairs |
|---|---|---|---|---|---|
| `dev1/` | small (4 conflicted + 1 unique key per relation, 66 other facts) | 326 | 80 | 100 | 60 |
| `dev2/` | full (15 + 5 per relation, 250 other facts) | 1,250 | 300 | 400 | 200 |

In each directory: `plan.jsonl` (the store), `twins_plan.jsonl` (frame twins: the same
fact twice, to be reworded once at each level; never part of a store) and
`plan_summary.json` (counts). Registry: SHA-256
`ba43bbf8c1bcffacf72ac23fe6347981e5acb6dea89d173e3d3eaf12a24e54e9` (the registry and the
generator as published with this file).

| File | SHA-256 |
|---|---|
| `dev1/plan.jsonl` | `47fbe5e9a51d51fc0881a605f32e605ee5193d35c68bf5af5bda7b1854273340` |
| `dev1/twins_plan.jsonl` | `c6da101e06a7899b97fea02b89b08c91669ddd08e23c84f562341a2ab86f760e` |
| `dev2/plan.jsonl` | `cc98e67954a03eb12ecc1c460e3520348bbc794f75ae5369c2f265689385ddcf` |
| `dev2/twins_plan.jsonl` | `3b8a1cd37d294bd21b8bca6630d5751512f872b332a795d15bf41865dc4a79f8` |

Assembly plans each store again from the registry and the seed and requires the reworded
file to agree with it field by field. If `plan.py`, `names.py` or the registry change
before the stores are reworded, make the plans again (first command below) and compare
the hashes; a plan that no longer matches cannot be assembled.

`chunk_budget.json` is the measurement behind the word limit of 22 (see below).

## Commands for the GPU day

Run from the repository root, by the first author, **from a plain terminal outside any
agent session**. The rewording model is Claude Sonnet 5.5 (`claude-sonnet-5-5`) at
reasoning effort high.

To make the plans again (no model; output must be byte-identical to the files here):

    python3 -m hnav.labeling.genset.plan --split dev --store dev1 --seed 2026112501 --size small --twins 60  --out-dir stage0_results/genset_dev/dev1
    python3 -m hnav.labeling.genset.plan --split dev --store dev2 --seed 2026112502 --size full  --twins 200 --out-dir stage0_results/genset_dev/dev2

1. Trial first (the small store, 326 records, about 13 calls of 20 records plus retries):

       D=stage0_results/genset_dev
       W=$HOME/genset-reword-work          # outside the repository; one empty directory per run
       python3 hnav/labeling/genset/paraphrase.py \
           --plan $D/dev1/plan.jsonl --out $D/dev1/reworded.jsonl --log $D/dev1/rewording_log.jsonl \
           --backend claude-cli --model claude-sonnet-5-5 --effort high \
           --workdir $W/dev1 --allow-model-calls

   Read the summary line (accepted on first / second / third attempt, fallback, flagged) and
   a few lines of `dev1/reworded.jsonl` before going on. The flags that isolate the call
   from user settings have not been tried with a real call before this one.

2. The rest, in parallel: one process per file, each with its own output, log and working
   directory. A process that names a file or a working directory another process holds
   stops at once (exit status 1).

       for J in dev1:twins_ dev2: dev2:twins_; do
         S=${J%%:*}; P=${J##*:}
         python3 hnav/labeling/genset/paraphrase.py \
             --plan $D/$S/${P}plan.jsonl --out $D/$S/${P}reworded.jsonl \
             --log $D/$S/${P}rewording_log.jsonl \
             --backend claude-cli --model claude-sonnet-5-5 --effort high \
             --workdir $W/$S-${P}run --allow-model-calls \
             > $D/$S/${P}rewording.stdout 2>&1 &
       done; wait; tail -n 1 $D/*/*rewording.stdout

   A run that stops (transport failure) is resumed by the same command: records already
   accepted are not sent again, and refusals in the log count towards the three attempts.

3. Assembly (no model). It needs the benchmark's chunker, so `nltk` and `tiktoken`:

       for S in dev1:small dev2:full; do
         N=${S%%:*}; Z=${S##*:}; SEED=$([ $N = dev1 ] && echo 2026112501 || echo 2026112502)
         TW=$([ $N = dev1 ] && echo 60 || echo 200)
         uv run --no-project --with numpy --with nltk --with tiktoken python -m hnav.labeling.genset.assemble \
             --split dev --store $N --seed $SEED --size $Z --out-dir $D/$N
         uv run --no-project --with numpy --with nltk --with tiktoken python -m hnav.labeling.genset.assemble \
             --split dev --store $N --seed $SEED --size $Z --twins $TW --out-dir $D/$N
       done

   Per store this writes `store.txt`, `questions.jsonl`, `labels.csv`, `pair_labels.csv`,
   `frame_labels.csv`, `pair_frame_labels.csv`, `manifest.json`, and for the twins
   `twins.jsonl`, `twins_texts.json` (two aligned lists of texts, `a` and `b`) and
   `twins_manifest.json`. Exit status 3 means the chunk budget could not be verified
   (tokenizers or punkt data missing); 1 means an integrity check failed.

4. Read in `manifest.json`: `counts.flagged`, `rewording.efforts` (must be `["high"]`),
   `frames.per_relation` (distinct masked frames per relation: if a relation has very few,
   the model words every record of it alike, and the look-alikes that were meant to have
   their own wording share the frame anyway; `counts.lookalike_pairs_same_masked_frame`
   against `counts.lookalike_pairs_frame_shared` says how often),
   `chunk_check.serials_cut_from_their_record`.

## The word limit and the chunk budget

Measured with the benchmark's own chunker on stores planned from the committed registry
(`chunk_budget.json`): nine chunks of 4,096 tokens leave 29.49 tokens a record for 1,250
records, serial included. The canonical sentences take 14.1 tokens a record (5 chunks). With
every record padded to exactly W words, a store fits nine chunks up to W = 23 (28.9 tokens
a record) and takes ten at W = 24; at the 30 words the filter allowed until 25 November it
takes twelve. The filter's limit is therefore 22 words.

The benchmark's chunker leaves the serial of the first record after a chunk boundary at the
end of the chunk before it (5 of 5 boundaries on the stub store of dev2). Assembly lists
these records in the manifest; it does not move them.

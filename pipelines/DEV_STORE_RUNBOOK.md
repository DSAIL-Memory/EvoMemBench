# Development-store runbook

Written 25 November 2026 for the next GPU session (the GPU day). Its date is not fixed: the first author said "tomorrow" at about 01:00 on 25 November. Nothing in it has been run
against a model: the path was built and tested on a laptop with a toy store, stub answers and
stub pages. Every command runs from the repository root on the GPU machine after
`source hnav/deploy/_activate.sh`.

## What is measured

On a development store of fictitious subjects, do the two local answering models
(Qwen3-4B-Instruct-2507 and Phi-4-mini-instruct) still answer a conflicted question with the
superseded value? In the benchmark the old value is the real-world one, so the benchmark
cannot say. The answer decides the design of the test set, so it is taken before anything
else.

A development store is a store made by `hnav/labeling/genset` with a seed that is not one of
the registered seeds (2026112601, 2026112611 to 2026112614). The commands below refuse a
registered store, and results are stamped `data_class: development`,
`campaign_result: false`. They live under `pipelines/dev_store/results/` and are never mixed
with `pipelines/<arm>/results/`.

## What is the benchmark's and what is not

Used unchanged, by import from the code the campaign ran with: the chunker (4,096 tokens),
the system message, the query template, the `Memory i:` page layout, the generation cap of
10 tokens, temperature 0, the retrieval query, top-k 10, the scorer
(`substring_exact_match`), and the benchmark's own embedding class for the page order.

Different from a campaign run, by necessity:

- Strata, the reference serial and harm come from the store's `labels.csv`
  (`hnav/stage1/store_labels.py`), not from the template parser, which cannot read reworded
  sentences.
- No prepass, no screen and no NLI are involved in the `native` and `native_repeat` arms.
- The page order is computed by this path with the benchmark's embedding class, where the
  campaign read it from `stage0_results/stage1/chunk_embedding_refit.json`. With nine chunks
  and top-k 10 every chunk is on the page; only the order of the nine depends on the encoder.

## 0. Preconditions

```bash
cd /mnt/nvmes/nvme1/egekutlu/EvoMemBench
git pull --ff-only
source hnav/deploy/_activate.sh
python -c "import nltk, tiktoken; print('chunker ok')"
pytest hnav/tests/test_custom_store_run.py hnav/tests/test_store_labels.py \
       hnav/tests/test_genset_export_item.py -q        # expect 61 passed, 0 skipped
export STORE=<directory of the development store>
ls $STORE          # store.txt questions.jsonl labels.csv manifest.json
```

On the laptop one of the 61 is skipped (no nltk); on the GPU machine it must run: it is the
only test that puts the benchmark's real chunker in front of the exporter.

The store directory is the output of `python -m hnav.labeling.genset.assemble` for a
development seed (file contract: `paper/PROTOCOL_TESTSET_DESIGN.md` §7 and §8).

## 1. Export the store as a benchmark item (seconds, no GPU)

```bash
python -m hnav.labeling.genset.export_benchmark_item --store-dir $STORE
```

Writes `$STORE/benchmark_item.json`. Read the printed `chunk_check`:

- `"status": "verified"`, `"fallback_chunker": false`. Exit code 3 means nltk or tiktoken is
  missing; do not pass `--skip-chunk-check` here, the run refuses a store exported that way.
- `"chunks": 9`.
- `detached_serials`: records whose serial the chunker left at the end of the chunk before
  them. Expect one per chunk boundary, eight for nine chunks: the benchmark's chunker did
  this at every boundary of the toy store when it was tried with the real `nltk` (5 of 5),
  and the benchmark's own subsets have the same shape (`DANGLING_SERIAL_TAIL` in
  `hnav/adapters/mab_adapter.py`). Such a record is on the page, but the model sees it
  without its number, and no deletion arm can address it. Write the eight serials down; if
  one of them is the reference record of a question, the table reports it
  (`without_serial_in_chunk`).

## 2. Smoke rehearsal (one minute, no GPU, no model)

```bash
python pipelines/dev_store/run.py pages --store-dir $STORE --smoke-embedder
python pipelines/dev_store/run.py run --store-dir $STORE --llm-model stub --stub-llm \
       --smoke-pages --oracle --tag rehearsal
python pipelines/dev_store/analyse.py \
       pipelines/dev_store/results/*/rehearsal_SMOKE/custom_store_run_SMOKE.json --allow-smoke
```

Every line of the table must begin with `SMOKE (not data)`. Without `--allow-smoke` the table
refuses the file. Do not commit the rehearsal folder.

## 3. Record the pages with the benchmark's encoder (GPU, minutes)

Before a chat server is started on the card: the benchmark's embedding class allocates with
`device_map="auto"`.

```bash
nvidia-smi                                   # GPU0 is not ours
CUDA_VISIBLE_DEVICES=1 python pipelines/dev_store/run.py pages --store-dir $STORE
```

Writes `$STORE/benchmark_pages.json`: for each question the nine chunk indices in the
benchmark's similarity order. Recorded once per export; the command refuses to overwrite.

## 4. Per model: serve, dry run, run

Reference model first, on the frozen substrate; then Phi-4-mini from its committed
configuration. Serving rules are those of `pipelines/MULTI_MODEL_RUNBOOK.md`; nothing about
serving is new here.

```bash
# ── Qwen3-4B-Instruct-2507 ───────────────────────────────────────────────
nohup bash hnav/deploy/serve_stage1_chat.sh > hnav/_out/pipeline/chat.log 2>&1 &
until curl -sf http://localhost:8003/v1/models >/dev/null; do sleep 10; done

python pipelines/dev_store/run.py run --store-dir $STORE \
       --llm-model Qwen/Qwen3-4B-Instruct-2507 --dry-run
nohup python pipelines/dev_store/run.py run --store-dir $STORE \
       --llm-model Qwen/Qwen3-4B-Instruct-2507 --llm-base-url http://localhost:8003/v1 \
       > hnav/_out/pipeline/dev_store_qwen.log 2>&1 &

# stop the server, then:
# ── Phi-4-mini-instruct ──────────────────────────────────────────────────
nohup bash hnav/deploy/serve_campaign_model.sh hnav/deploy/models.d/01_phi4_mini.env \
       > hnav/_out/pipeline/chat.log 2>&1 &
until curl -sf http://localhost:8003/v1/models >/dev/null; do sleep 10; done

python pipelines/dev_store/run.py run --store-dir $STORE \
       --llm-model microsoft/Phi-4-mini-instruct --dry-run
nohup python pipelines/dev_store/run.py run --store-dir $STORE \
       --llm-model microsoft/Phi-4-mini-instruct --llm-base-url http://localhost:8003/v1 \
       > hnav/_out/pipeline/dev_store_phi.log 2>&1 &
```

The dry run sends nothing and writes nothing. Check in its output:

- `n_calls` is twice the number of questions (800 for 400 questions);
- `n_chunks_total` is 9;
- `approx_prompt_tokens_per_call` (characters / 4). The campaign measured 3.42 characters per
  token for Qwen3-4B and 3.92 for Phi-4-mini on benchmark text, so multiply by 1.17 and 1.02.
  The result must stay under the served window (65,536 and 49,152). Reworded English may
  tokenise differently from the benchmark's templates; if the first call is refused for
  length, the run stops with nothing written, and the window is the thing to fix, not the
  store.

Each run writes `pipelines/dev_store/results/<store>_seed<seed>/<model>_<date>/
custom_store_run.json` and refuses to overwrite it.

### Expected run time

From the committed campaign artifacts. The sh_32k subset has nine chunks on the page, as the
development store has. One `hnav_geo` arm on sh_32k is 500 calls and 17,164,325 prompt tokens
(characters / 4) in `budget` of `detector_gap_sh_32k.json`, 34,329 per call. Its duration is
the time between the `generated_at_utc` of the sh_6k and the sh_32k artifact of the same run:

| model | sh_32k, 500 calls | per call | development store, 800 calls | with `--oracle`, 1,200 calls |
|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 (`hnav_geo`, 2026-08-29) | 3,189 s | 6.4 s | about 85 min | about 128 min |
| Phi-4-mini-instruct (`hnav_geo`, `hnav_idonly`, `hnav_raw`, 2026-08-30) | 1,642 s, 1,642 s, 1,639 s | 3.3 s | about 44 min | about 66 min |

This assumes 400 questions and prompts of the sh_32k size (27.5 million prompt tokens by the
same count for 800 calls). A store that fills its nine chunks less than sh_32k does is
faster in proportion; the dry run prints the store's own count.

## 5. The table

```bash
python pipelines/dev_store/analyse.py \
       pipelines/dev_store/results/<store>_seed<seed>/Qwen_Qwen3-4B-Instruct-2507_<date>/custom_store_run.json \
       pipelines/dev_store/results/<store>_seed<seed>/microsoft_Phi-4-mini-instruct_<date>/custom_store_run.json \
       --json pipelines/dev_store/results/<store>_seed<seed>/table_<date>.json
```

Per model it prints: accuracy of `native` on conflicted questions with its 95 % Wilson
interval; the same split by frame condition, by relation seen or unseen in the benchmark, by
value class (person or other) and by value type; of the wrong answers on conflicted
questions, the share that contain the superseded value; accuracy on unique questions; the
A/A discordance. The script reads the label file and the item again, compares their hashes
with the run's, derives the strata again and scores every answer again; it exits 1 if a
check of the run failed and 2 if a file is not what the run was made on.

## 6. Checks that must pass before a number is believed

The run records them under `checks`; the table prints `VERDICT: all checks passed.` or names
the failed ones.

| check | passes when | if it fails |
|---|---|---|
| `aa_discordance_zero` | `native` and `native_repeat` agree on every question | serving is not deterministic; no number of this run is used. See the KV-cache and thinking-mode notes of `MULTI_MODEL_RUNBOOK.md` |
| `fallback_chunker_false` | the benchmark's chunker ran | install nltk and tiktoken, export again |
| `chunks_on_page` | the store has nine chunks and every page holds nine | the store is not the designed size; the comparison with sh_32k does not hold. `--expect-chunks N` exists for a deliberately smaller store and must be reported |
| `retrieval_complete` | every page holds every chunk | the page drops part of the store |
| `reference_sentence_on_page` | the sentence with the reference answer is on every page | a question cannot be answered from its page |
| `page_edits_exact` | a deletion arm removed exactly the named records | a bug; stop |

Also read, though they are not pass or fail: `outputs_differ` in the A/A line (answers that
differ as strings while scoring the same), and unique accuracy. The campaign's protective
premise was unique accuracy of at least 0.80 for the reference model; a model that cannot
answer unique questions on this store is not measuring conflict handling.

## 7. Optional: the construction-key oracle

`--oracle` adds the arm `oracle_suppress`: on each page every record that a later record of
the same construction key supersedes is deleted through the shipped `page_edit`. It is the
ceiling for any screen on this store and costs 400 more calls per model. It must be part of
the same run as `native` (one results folder per run), so decide before step 4. If the native
arm shows that a model already answers conflicted questions on fictitious subjects, the
oracle arm shows how much is left to gain.

## 8. Later: a screen's deletion arm

Once a refitted screen exists, its decisions enter as a file of serials, computed without
answers:

```json
{"item_sha256": "<sha256 of benchmark_item.json>", "delete_serials": [12, 40, 41]}
```

```bash
python pipelines/dev_store/run.py run --store-dir $STORE --llm-model <name> \
       --deletion-plan geo_v2=<plan.json> --oracle --tag <model>_geo_v2_<date>
```

The run deletes those records through `page_edit` and records, per page, how many deletions
were of superseded records, how many were harmful (the key is left without its current
value), which keys were harmed and which erased. The table prints these beside the arm's
accuracy. Nothing here computes a plan; `hnav/stage1/store_labels.py::fact_table` gives the
dictionary `detector_gap`'s scoring functions expect, with construction keys.

## 9. Keeping the results

```bash
git add pipelines/dev_store/results/<store>_seed<seed>/
git commit -m "Dev store: native and A/A on <store> for Qwen3-4B and Phi-4-mini (development data)"
```

Commit the two run files and the table, with the store directory's `benchmark_item.json`
and `benchmark_pages.json` wherever the store itself is committed. One run per model per
store and tag; a run whose checks failed is kept and reported, not repeated under the same
name.

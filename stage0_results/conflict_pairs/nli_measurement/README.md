# NLI measurement with the paper's verifier

Plan item K14 (Week 1): repeat the preliminary NLI measurement of 23 November 2026 with the
method's own verifier, `cross-encoder/nli-deberta-v3-large`, on the same 2,135 sentence pairs.
The preliminary run (`../nli_preliminary/`) used `microsoft/deberta-large-mnli` and is a dated
record only.

**Status: prepared, not run.** This directory holds the selection counts
(`SELECTION_SUMMARY.{json,md}`); no score exists yet. Code: `hnav/labeling/nli_measurement.py`,
tests: `hnav/tests/test_nli_measurement.py`.

## What is measured

How often the verifier says "contradiction" on pairs whose labels are already fixed. The method's
rule is contradiction probability at least 0.90 in both directions (the frozen operating point,
`pipelines/hnav_geo/pipeline.json`); the table also gives either direction at 0.90, and both
rules at 0.5, for comparison. Rows: update conflicts of groups A, B and C of the decision table
(`../strict_review/decision_table.csv`), strict against non-strict update conflicts, same-slot
pairs with compatible values, three kinds of look-alike negatives, and the 89 pairs the first
author labelled himself. Each rate comes with its count and a 95 % Wilson interval.

## On the GPU machine

The environment is the repository's own (`bash hnav/deploy/setup_remote.sh`, which also fetches
the verifier's weights; `python hnav/deploy/check_env.py` must exit 0). From the repository root:

```bash
source .venv-hnav/bin/activate            # on the lab boxes: source hnav/deploy/_activate.sh
python hnav/labeling/nli_measurement.py select --check    # the selection is the committed one
python hnav/labeling/nli_measurement.py run --device cuda:0
```

`run` is `score` followed by `tabulate`. Without `--device` the device is `HNAV_NLI_DEVICE`, as
in the method (GPU index 1 by default). Model, dtype, batch and `max_length` come from the same
configuration the method reads (`hnav/config.py`: `cross-encoder/nli-deberta-v3-large`, float32,
16, 512); leave them alone. If a flag changes one of them the table says in its header that it is
not the paper's verifier.

To see that the code runs before the model is loaded: add `--stub` to `run`. The stub scores are
a hash of the text; everything it writes has `_STUB` in its name and is ignored by git.

Expected runtime: 4,270 forward passes on sentence pairs of about 30 to 40 tokens, in 267 batches
of 16, plus 128 single passes for the batching check. That is under a minute on a GPU after the
model has loaded, and a few minutes on a CPU. These are estimates; nothing was timed.

## What to copy back and commit

| file | commit |
| --- | --- |
| `NLI_MEASUREMENT.md`, `NLI_MEASUREMENT.json` | yes: aggregate tables |
| `NLI_RUN_RECORD.json` | yes: model, revision, library versions, device, date, threshold |
| `nli_pair_scores.jsonl` | **no**: per-pair scores stay on the machine that made them |
| anything with `_STUB` | no |

The `.gitignore` here enforces the last two rows. Per-pair NLI scores are not committed and are
not shown to any annotator, human or model: the method under study verifies with this model, so
its output must stay away from the label files. The per-pair file holds ids, a hash of the text
and the probabilities, and no label; `tabulate` joins the labels in memory.

## Checks in the run record

- `is_paper_verifier`: model name, dtype and `max_length` are the method's.
- `model_revision`: the commit of the checkpoint on the Hugging Face hub, when the loader
  reports it. If it is `null`, write the revision into the record by hand from the cache
  directory name (`models--cross-encoder--nli-deberta-v3-large/snapshots/<revision>`).
- `truncation`: expected `n_truncated` 0; the sentences are far below 512 tokens.
- `batch_recheck`: 64 pairs rescored one input per forward pass. `max_abs_diff_contradiction`
  is the floating-point effect of padding inside a batch; `verdict_flips_at_threshold` should
  be 0. If it is not, a pair sits within that distance of 0.90 and the count in the table is
  uncertain by that many pairs; report it with the table.

## How the pairs are labelled

All labels come from committed files and none from an NLI model.

- Kind: the preliminary run's groups, made exclusive in this order: update conflict (the model
  annotator's `update_conflict`), compatible values (same referent and relation, not a
  conflict), one of the three negative kinds, and "human-labelled, no other kind".
- Group (A, B, C, P) and `strict_conflict` of an update conflict:
  `../strict_review/strict_by_rule_labels.csv`, the decision table applied on 24 November.
- Single- or multi-valued relation: the decision table's resolved answer for the relation
  (strict conflict yes = single-valued, no = multi-valued). A pair whose two sentences use
  different relations has no row in the table and no value.
- Human labels: the pilot sheet and the disagreement sheet. Eleven pairs are on both; the later
  answer is kept, as elsewhere in the audit. One pair (P059, D002) has different answers on the
  two sheets, which is why the strata read 17 and 36 here and 16 and 37 in the preliminary
  README.

Counts are distinct sentence pairs. The update-conflict rows are also given in pair ids
(2,637, of which 746 strict), the unit of the decision table's summary.

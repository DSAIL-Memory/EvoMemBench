# Synthetic bed — summary (SIMULATION, not evidence about real embeddings)

**Every number and every statement below is about a simulation.** The simulation is a
made-up generative model of sentence vectors (`hnav/geometry_filter/synthetic_bed.py`); it
shows which mechanism can work under which assumption, and it is not evidence about real
embeddings or about the method on text. Simulated tables: `SYNTHETIC_TABLES.md`; simulated
numbers in full: `synthetic_bed_results.json`. Reproduce the simulation with
`python -m hnav.geometry_filter.synthetic_bed` (five fixed seeds, no model, no data).

## What is simulated

- In the simulation a sentence vector is a sum of a few dominant shared directions, a
  relation part, a subject part, a frame part, a value part and noise.
- In the simulation three stores are drawn per run: a *template* store (one frame per
  relation) on which today's screen is refitted with the formulas of `GeoIdentityScreen`, a
  reworded *dev* store (with frame twins) on which the labelled candidates are fitted, and an
  *eval* store with seen and unseen relations, new subjects and unseen values.
- In the simulation the score reported is recall at zero false positives: the share of
  version pairs scoring above every look-alike pair of the same stratum (mean of five seeds).
- The simulation's defaults were fixed before any result was looked at; three sweep rows
  (`value_axis_sparsity`, `n_frames`, `keys_per_relation`) were added after the first
  simulated run for reasons written in the module, and the simulated default rows were
  checked to be unchanged by the addition.

## Simulated results at the default setting (recall at zero false positives)

| scorer (simulated) | same frame, seen | same frame, unseen | different frame, seen | different frame, unseen |
| --- | --- | --- | --- | --- |
| raw cosine | 0.89 | 0.89 | 0.28 | 0.27 |
| today: whitened cosine | 0.84 | 0.90 | 0.04 | 0.10 |
| today: screen (min of the two margins) | 0.75 | 0.80 | 0.03 | 0.12 |
| value-complement cosine | 0.92 | 0.97 | 0.13 | 0.20 |
| frame-removed cosine | 0.94 | 0.93 | 0.52 | 0.47 |
| frame+value-removed cosine | 0.98 | 0.99 | 0.62 | 0.56 |
| energy probe (3 features) | 0.94 | 0.99 | 0.82 | 0.79 |
| local centering | 1.00 | 1.00 | 0.83 | 0.90 |
| local centering + value removal | 1.00 | 1.00 | 0.93 | 0.98 |
| local scaling (CSLS) | 0.89 | 0.92 | 0.05 | 0.03 |

(Simulated numbers, pooled over place-like and person-like relations; the split by value kind
is in `SYNTHETIC_TABLES.md` S2.)

## What the simulation shows, mechanism by mechanism

1. **Today's screen, simulated.** In the simulation the screen fitted on template sentences
   accepts 94 % of same-frame version pairs at its own frozen anchor but only 43 % of
   different-frame pairs of seen relations, and on simulated unseen relations it accepts 45 %
   of the look-alike pairs that state the same value (`SYNTHETIC_TABLES.md` S3). In the
   simulation this reproduces the two audited failures in kind: a fixed threshold fitted on
   one frame does not see reworded pairs, and it lets value-sharing look-alikes through.
2. **A limit of the simulation concerning today's probe.** In the default simulated world the
   `|d_hat|` probe is at chance (simulated AUROC 0.55) even inside seen relations, which
   contradicts the committed measurement on real vectors (0.96, `REPORT.md` §2); a
   rotation-invariant simulated world has no coordinate structure for that probe to use. In
   the simulated worlds with `value_axis_sparsity` 0.75 and 0.9 the probe works on same-frame
   pairs (simulated recall 0.94 and 0.99) and still fails on different-frame pairs (0.05 and
   0.10), and refitting it on the reworded simulated store or after frame removal does not
   repair it (0.08–0.17). The simulation does not reproduce the measured collapse of that
   probe on unseen relations, so the simulation says nothing reliable about the probe across
   relations.
3. **Frame-direction removal, simulated.** In the simulation it is the step that moves
   different-frame pairs (0.04 → 0.52 on seen relations), and its simulated gain depends on
   how much of a frame change is shared between relations: 0.70 / 0.67 (seen / unseen) when
   frames are fully shared, 0.25 / 0.16 when every relation has its own frames. In the
   simulation raising its rank from 8 to 32 helps seen relations only (0.52 → 0.60) and not
   unseen ones (0.47 → 0.44).
4. **Value-complement similarity, simulated.** Alone it does little for different-frame
   pairs in the simulation (0.13) because the frame change is still there; added to frame
   removal it lifts the simulated person-like cell (0.11 → 0.26 seen). In the simulation its
   effect is governed by the rank and the relation-specificity of value edits: 0.92–0.93
   when the simulated value edits are low-rank or shared across relations, 0.50–0.52 when
   they are high-rank or relation-specific. The committed evidence on real vectors
   (`REPORT.md` §8: value-edit energy 0.197 inside the fitted subspace for unseen
   transitions) points to the unfavourable side of this simulated knob.
5. **Energy probe, simulated.** In the simulation the three-feature probe is the strongest
   labelled candidate on different-frame pairs (0.82 seen, 0.79 unseen) and it degrades with
   the same two simulated assumptions as its subspaces (0.37 on unseen relations when frames
   are relation-specific, 0.47 when values are). In the simulation it is slightly below the
   projected cosines on same-frame pairs of seen relations (0.94 against 0.98).
6. **Local centering, simulated.** In the simulation it is the strongest candidate
   (0.83 / 0.90, with value removal 0.93 / 0.98) and it needs no label. The simulated sweep
   shows that this does not come from frame-pure neighbourhoods: with 64 simulated frames per
   relation it still reaches 0.82 / 0.89. In the simulation it works because, once the
   neighbourhood mean has taken away what the relation shares, the subject is the largest
   part left; where the simulation makes the value part larger than the subject part
   (`value_norm_person` 1.4) it falls to 0.12 / 0.15, and with value removal to 0.30 / 0.34.
7. **Local scaling (CSLS), simulated.** In the simulation it does not help different-frame
   pairs at the default setting (0.05) and is level with raw cosine on same-frame pairs
   (0.89); the simulation gives no reason to keep it.
8. **What no simulated candidate survives.** When the simulated look-alike subject has
   cosine 0.5 with the key's subject, every simulated candidate falls on different-frame
   pairs (best: energy probe 0.44 seen, 0.27 unseen); and with long simulated values
   (`value_norm_person` 1.4) even same-frame recall is at most 0.68 for every simulated scorer.
   In the simulation geometry alone cannot separate "same subject, new value" from "similar
   subject, same value" once the value part outweighs the subject difference.

## What the simulation cannot tell, and the measurement that can

- The simulation's ranking of the candidates follows from four of its assumptions, none of
  which is known for real embeddings: the size of the subject part against the value part,
  the share of a frame change that is common to relations, the rank and relation-specificity
  of value edits, and how close look-alike subjects are.
- The simulation therefore selects nothing; it says which real quantities decide.
  `identity_candidates.energy_budget` measures the first of them on real vectors (squared
  distance of same-frame versions, of frame twins, of value-sharing look-alikes), and
  `identity_candidates.measure_store` scores every candidate of this simulated comparison on
  a development store in one call, with `exclude_relations` for the relation-disjoint check.
- A candidate is kept only on development measurements (no harmful deletion, no loss of
  recall on sh_6k and sh_32k, more recall on reworded development pairs); no simulated number
  in this file counts towards that decision.

# Synthetic bed — tables (SIMULATION, not evidence)

SIMULATION: numbers from a made-up generative model of sentence vectors. They show which mechanism can work under which assumption; they are not evidence about real embeddings or about the method on text.

Seeds: [2026112501, 2026112502, 2026112503, 2026112504, 2026112505]. Every cell is the mean over the seeds; brackets give the lowest and highest seed. Simulated numbers only.

Simulated store sizes (records): {"template": 1260, "dev": 1260, "eval": 2100}; fitted ranks in the simulation: frame 8, value 20.

## S1. Simulated raw cosine, median by pair category (scale check of the simulation)

| category | place-like value | person-like value |
| --- | --- | --- |
| lookalike_no_value | 0.841 | 0.805 |
| lookalike_shares_new | 0.854 | 0.843 |
| lookalike_shares_old | 0.852 | 0.843 |
| version_diff_frame | 0.919 | 0.877 |
| version_same_frame | 0.972 | 0.929 |

## S2. Default setting of the simulation — recall at zero false positives

Version pairs of the cell against the look-alike pairs of the same stratum (simulated).

| scorer | same-frame, seen, place | same-frame, seen, person | same-frame, unseen, place | same-frame, unseen, person | diff-frame, seen, place | diff-frame, seen, person | diff-frame, unseen, place | diff-frame, unseen, person |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| raw cos | 1.00 (1.00–1.00) | 0.79 (0.64–0.89) | 1.00 (1.00–1.00) | 0.83 (0.70–0.95) | 0.81 (0.71–0.96) | 0.00 (0.00–0.01) | 0.68 (0.53–0.80) | 0.01 (0.00–0.02) |
| today: whitened cos | 1.00 (1.00–1.00) | 0.69 (0.54–0.81) | 1.00 (1.00–1.00) | 0.81 (0.72–0.90) | 0.64 (0.42–0.90) | 0.00 (0.00–0.00) | 0.69 (0.45–0.85) | 0.00 (0.00–0.02) |
| today: probe | 0.02 (0.00–0.06) | 0.00 (0.00–0.02) | 0.04 (0.00–0.13) | 0.00 (0.00–0.02) | 0.00 (0.00–0.00) | 0.00 (0.00–0.02) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) |
| today: screen (min) | 0.95 (0.82–1.00) | 0.59 (0.44–0.76) | 0.90 (0.62–1.00) | 0.73 (0.52–0.90) | 0.54 (0.40–0.68) | 0.00 (0.00–0.00) | 0.61 (0.33–0.85) | 0.01 (0.00–0.05) |
| today's probe design, refit on dev | 0.02 (0.00–0.04) | 0.00 (0.00–0.01) | 0.03 (0.02–0.08) | 0.01 (0.00–0.03) | 0.01 (0.00–0.02) | 0.01 (0.00–0.02) | 0.01 (0.00–0.03) | 0.01 (0.00–0.02) |
| value-complement cos | 1.00 (1.00–1.00) | 0.84 (0.71–0.96) | 1.00 (1.00–1.00) | 0.95 (0.88–0.98) | 0.72 (0.54–0.90) | 0.01 (0.00–0.04) | 0.83 (0.60–1.00) | 0.01 (0.00–0.03) |
| frame-removed cos | 1.00 (1.00–1.00) | 0.87 (0.79–0.93) | 1.00 (1.00–1.00) | 0.87 (0.82–0.93) | 1.00 (1.00–1.00) | 0.11 (0.00–0.18) | 0.99 (0.98–1.00) | 0.03 (0.00–0.08) |
| frame+value-removed cos | 1.00 (1.00–1.00) | 0.96 (0.90–0.99) | 1.00 (1.00–1.00) | 0.98 (0.95–0.98) | 1.00 (1.00–1.00) | 0.26 (0.01–0.44) | 1.00 (1.00–1.00) | 0.17 (0.02–0.37) |
| energy probe (3 features) | 1.00 (1.00–1.00) | 0.92 (0.87–0.99) | 1.00 (1.00–1.00) | 0.98 (0.95–1.00) | 1.00 (1.00–1.00) | 0.74 (0.66–0.79) | 1.00 (1.00–1.00) | 0.62 (0.40–0.75) |
| abs probe after frame removal | 0.03 (0.01–0.07) | 0.00 (0.00–0.01) | 0.05 (0.00–0.10) | 0.01 (0.00–0.03) | 0.01 (0.00–0.01) | 0.00 (0.00–0.01) | 0.01 (0.00–0.02) | 0.00 (0.00–0.00) |
| local centering | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (0.98–1.00) | 1.00 (1.00–1.00) | 0.69 (0.43–0.86) | 1.00 (1.00–1.00) | 0.80 (0.58–0.90) |
| local scaling (CSLS) | 1.00 (1.00–1.00) | 0.77 (0.43–0.92) | 1.00 (1.00–1.00) | 0.85 (0.73–0.95) | 0.97 (0.94–1.00) | 0.00 (0.00–0.00) | 0.95 (0.85–1.00) | 0.00 (0.00–0.00) |
| local centering + value removal | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (0.98–1.00) | 1.00 (1.00–1.00) | 0.87 (0.60–0.98) | 1.00 (1.00–1.00) | 0.97 (0.87–1.00) |

## S2. Default setting of the simulation — AUROC

Version pairs of the cell against the look-alike pairs of the same stratum (simulated).

| scorer | same-frame, seen, place | same-frame, seen, person | same-frame, unseen, place | same-frame, unseen, person | diff-frame, seen, place | diff-frame, seen, person | diff-frame, unseen, place | diff-frame, unseen, person |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| raw cos | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 0.89 (0.87–0.91) | 1.00 (0.99–1.00) | 0.90 (0.89–0.91) |
| today: whitened cos | 1.00 (1.00–1.00) | 0.99 (0.99–0.99) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (0.99–1.00) | 0.90 (0.88–0.91) | 1.00 (0.99–1.00) | 0.91 (0.90–0.92) |
| today: probe | 0.58 (0.50–0.71) | 0.55 (0.50–0.63) | 0.59 (0.50–0.77) | 0.55 (0.50–0.62) | 0.51 (0.50–0.53) | 0.53 (0.50–0.60) | 0.51 (0.50–0.55) | 0.53 (0.50–0.59) |
| today: screen (min) | 0.99 (0.98–1.00) | 0.98 (0.96–0.99) | 0.97 (0.90–1.00) | 0.96 (0.89–1.00) | 0.98 (0.94–0.99) | 0.90 (0.87–0.91) | 0.91 (0.70–1.00) | 0.89 (0.85–0.92) |
| today's probe design, refit on dev | 0.64 (0.57–0.70) | 0.58 (0.52–0.64) | 0.66 (0.63–0.73) | 0.58 (0.52–0.62) | 0.55 (0.53–0.59) | 0.56 (0.51–0.61) | 0.57 (0.50–0.61) | 0.55 (0.52–0.57) |
| value-complement cos | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (0.99–1.00) | 0.93 (0.92–0.94) | 1.00 (0.99–1.00) | 0.94 (0.93–0.95) |
| frame-removed cos | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 0.94 (0.94–0.95) | 1.00 (1.00–1.00) | 0.93 (0.93–0.94) |
| frame+value-removed cos | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 0.98 (0.98–0.98) | 1.00 (1.00–1.00) | 0.97 (0.96–0.97) |
| energy probe (3 features) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 0.99 (0.99–0.99) | 1.00 (1.00–1.00) | 0.99 (0.99–0.99) |
| abs probe after frame removal | 0.68 (0.61–0.74) | 0.60 (0.56–0.65) | 0.68 (0.62–0.75) | 0.60 (0.57–0.62) | 0.56 (0.54–0.57) | 0.55 (0.51–0.59) | 0.57 (0.51–0.61) | 0.53 (0.47–0.56) |
| local centering | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| local scaling (CSLS) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 0.92 (0.90–0.94) | 1.00 (1.00–1.00) | 0.92 (0.91–0.94) |
| local centering + value removal | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |

## S3. Today's screen at its own frozen anchor (tau = 0), simulated accept rates

The anchor is the zero-false-positive point of the simulated template store; the table shows what a fixed threshold accepts on the simulated reworded store.

| pair group | accepted |
| --- | --- |
| version_same/seen | 0.94 |
| version_same/unseen | 0.94 |
| version_diff/seen | 0.43 |
| version_diff/unseen | 0.87 |
| lookalike_same_value/seen | 0.10 |
| lookalike_other_value/seen | 0.00 |
| lookalike_same_value/unseen | 0.45 |
| lookalike_other_value/unseen | 0.07 |

## S4. Sensitivity of the simulation — recall at zero false positives, different-frame versions, seen relations

One knob changed at a time; simulated means over the seeds. The rows for value_axis_sparsity, n_frames and keys_per_relation were added after the first run was looked at (reasons in synthetic_bed.py); the defaults were not changed.

| setting | raw cos | today: whitened cos | today: probe | today: screen (min) | today's probe design, refit on dev | value-complement cos | frame-removed cos | frame+value-removed cos | energy probe (3 features) | abs probe after frame removal | local centering | local scaling (CSLS) | local centering + value removal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | 0.28 | 0.04 | 0.00 | 0.03 | 0.01 | 0.13 | 0.52 | 0.62 | 0.82 | 0.00 | 0.83 | 0.05 | 0.93 |
| frame_norm = 0.4 | 0.60 | 0.58 | 0.01 | 0.52 | 0.01 | 0.75 | 0.66 | 0.83 | 0.94 | 0.01 | 0.98 | 0.59 | 1.00 |
| frame_norm = 1.2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.08 | 0.26 | 0.62 | 0.00 | 0.53 | 0.00 | 0.69 |
| frame_interaction = 0.0 | 0.06 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.50 | 0.61 | 0.83 | 0.01 | 0.87 | 0.02 | 0.98 |
| frame_interaction = 0.7 | 0.50 | 0.29 | 0.00 | 0.24 | 0.00 | 0.46 | 0.51 | 0.68 | 0.79 | 0.00 | 0.86 | 0.43 | 0.90 |
| frame_relation_specificity = 0.0 | 0.26 | 0.04 | 0.00 | 0.02 | 0.00 | 0.12 | 0.70 | 0.84 | 0.93 | 0.01 | 0.87 | 0.07 | 0.95 |
| frame_relation_specificity = 1.0 | 0.29 | 0.05 | 0.00 | 0.05 | 0.00 | 0.13 | 0.25 | 0.45 | 0.69 | 0.00 | 0.87 | 0.09 | 0.97 |
| value_relation_specificity = 0.0 | 0.30 | 0.04 | 0.00 | 0.05 | 0.00 | 0.47 | 0.51 | 0.93 | 0.96 | 0.01 | 0.94 | 0.12 | 1.00 |
| value_relation_specificity = 1.0 | 0.25 | 0.03 | 0.00 | 0.04 | 0.01 | 0.06 | 0.43 | 0.52 | 0.65 | 0.00 | 0.76 | 0.04 | 0.85 |
| value_rank = 10 | 0.33 | 0.04 | 0.01 | 0.06 | 0.01 | 0.36 | 0.53 | 0.92 | 0.97 | 0.01 | 0.96 | 0.12 | 1.00 |
| value_rank = 120 | 0.28 | 0.02 | 0.00 | 0.02 | 0.00 | 0.03 | 0.50 | 0.50 | 0.56 | 0.00 | 0.83 | 0.09 | 0.80 |
| value_norm_person = 0.6 | 0.48 | 0.38 | 0.00 | 0.38 | 0.00 | 0.56 | 1.00 | 1.00 | 0.99 | 0.01 | 1.00 | 0.77 | 1.00 |
| value_norm_person = 1.4 | 0.16 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 | 0.07 | 0.55 | 0.00 | 0.12 | 0.00 | 0.30 |
| lookalikes_per_key = 3 | 0.15 | 0.02 | 0.00 | 0.03 | 0.00 | 0.08 | 0.44 | 0.59 | 0.79 | 0.00 | 0.96 | 0.10 | 1.00 |
| lookalike_value_share = 0.0 | 0.50 | 0.65 | 0.00 | 0.65 | 0.00 | 0.70 | 0.99 | 1.00 | 0.87 | 0.00 | 1.00 | 0.91 | 1.00 |
| lookalike_value_share = 1.0 | 0.22 | 0.01 | 0.00 | 0.01 | 0.00 | 0.03 | 0.39 | 0.58 | 0.78 | 0.00 | 0.78 | 0.07 | 0.91 |
| lookalike_subject_similarity = 0.5 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.44 | 0.00 | 0.03 | 0.00 | 0.14 |
| n_rel_seen = 4 | 0.39 | 0.12 | 0.01 | 0.12 | 0.01 | 0.24 | 0.71 | 0.87 | 0.83 | 0.01 | 0.94 | 0.14 | 0.96 |
| noise_norm = 0.5 | 0.21 | 0.01 | 0.00 | 0.02 | 0.00 | 0.04 | 0.34 | 0.49 | 0.71 | 0.00 | 0.63 | 0.03 | 0.81 |
| k_frame = 4 | 0.28 | 0.04 | 0.00 | 0.03 | 0.01 | 0.13 | 0.44 | 0.62 | 0.82 | 0.01 | 0.83 | 0.05 | 0.93 |
| k_frame = 32 | 0.28 | 0.04 | 0.00 | 0.03 | 0.01 | 0.13 | 0.60 | 0.72 | 0.88 | 0.00 | 0.83 | 0.05 | 0.93 |
| k_value = 5 | 0.28 | 0.04 | 0.00 | 0.03 | 0.01 | 0.06 | 0.52 | 0.54 | 0.69 | 0.00 | 0.83 | 0.05 | 0.86 |
| k_value = 60 | 0.28 | 0.04 | 0.00 | 0.03 | 0.01 | 0.28 | 0.52 | 0.92 | 0.90 | 0.00 | 0.83 | 0.05 | 0.99 |
| k_neighbours = 5 | 0.28 | 0.04 | 0.00 | 0.03 | 0.01 | 0.13 | 0.52 | 0.62 | 0.82 | 0.00 | 0.78 | 0.08 | 0.91 |
| k_neighbours = 30 | 0.28 | 0.04 | 0.00 | 0.03 | 0.01 | 0.13 | 0.52 | 0.62 | 0.82 | 0.00 | 0.72 | 0.04 | 0.88 |
| value_axis_sparsity = 0.75 | 0.25 | 0.05 | 0.05 | 0.07 | 0.08 | 0.15 | 0.50 | 0.71 | 0.87 | 0.10 | 0.89 | 0.11 | 0.98 |
| value_axis_sparsity = 0.9 | 0.27 | 0.03 | 0.10 | 0.12 | 0.08 | 0.07 | 0.37 | 0.56 | 0.80 | 0.17 | 0.78 | 0.08 | 0.89 |
| n_frames = 16 | 0.40 | 0.21 | 0.00 | 0.20 | 0.00 | 0.33 | 0.36 | 0.49 | 0.78 | 0.01 | 0.91 | 0.28 | 0.97 |
| n_frames = 64 | 0.46 | 0.51 | 0.00 | 0.51 | 0.00 | 0.67 | 0.52 | 0.69 | 0.69 | 0.00 | 0.82 | 0.56 | 0.95 |
| keys_per_relation = 8 | 0.40 | 0.07 | 0.00 | 0.05 | 0.00 | 0.18 | 0.57 | 0.72 | 0.85 | 0.02 | 0.82 | 0.29 | 0.96 |

## S4. Sensitivity of the simulation — recall at zero false positives, different-frame versions, unseen relations

One knob changed at a time; simulated means over the seeds. The rows for value_axis_sparsity, n_frames and keys_per_relation were added after the first run was looked at (reasons in synthetic_bed.py); the defaults were not changed.

| setting | raw cos | today: whitened cos | today: probe | today: screen (min) | today's probe design, refit on dev | value-complement cos | frame-removed cos | frame+value-removed cos | energy probe (3 features) | abs probe after frame removal | local centering | local scaling (CSLS) | local centering + value removal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | 0.27 | 0.10 | 0.00 | 0.12 | 0.01 | 0.20 | 0.47 | 0.56 | 0.79 | 0.00 | 0.90 | 0.03 | 0.98 |
| frame_norm = 0.4 | 0.61 | 0.61 | 0.00 | 0.48 | 0.01 | 0.73 | 0.70 | 0.83 | 0.91 | 0.01 | 0.97 | 0.61 | 1.00 |
| frame_norm = 1.2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.01 | 0.03 | 0.50 | 0.00 | 0.59 | 0.00 | 0.81 |
| frame_interaction = 0.0 | 0.07 | 0.01 | 0.00 | 0.05 | 0.01 | 0.04 | 0.40 | 0.50 | 0.76 | 0.00 | 0.87 | 0.00 | 0.98 |
| frame_interaction = 0.7 | 0.48 | 0.42 | 0.00 | 0.33 | 0.00 | 0.53 | 0.53 | 0.64 | 0.71 | 0.00 | 0.84 | 0.39 | 0.97 |
| frame_relation_specificity = 0.0 | 0.25 | 0.10 | 0.00 | 0.10 | 0.01 | 0.15 | 0.67 | 0.86 | 0.93 | 0.00 | 0.91 | 0.03 | 0.98 |
| frame_relation_specificity = 1.0 | 0.29 | 0.14 | 0.00 | 0.15 | 0.00 | 0.23 | 0.16 | 0.21 | 0.37 | 0.01 | 0.90 | 0.01 | 0.97 |
| value_relation_specificity = 0.0 | 0.28 | 0.14 | 0.01 | 0.14 | 0.01 | 0.49 | 0.51 | 0.86 | 0.94 | 0.01 | 0.96 | 0.06 | 1.00 |
| value_relation_specificity = 1.0 | 0.25 | 0.11 | 0.00 | 0.10 | 0.00 | 0.11 | 0.43 | 0.38 | 0.47 | 0.00 | 0.92 | 0.03 | 0.89 |
| value_rank = 10 | 0.28 | 0.11 | 0.00 | 0.12 | 0.01 | 0.56 | 0.53 | 0.90 | 0.93 | 0.01 | 0.91 | 0.05 | 1.00 |
| value_rank = 120 | 0.18 | 0.08 | 0.00 | 0.09 | 0.01 | 0.10 | 0.49 | 0.48 | 0.57 | 0.01 | 0.83 | 0.03 | 0.86 |
| value_norm_person = 0.6 | 0.47 | 0.43 | 0.00 | 0.43 | 0.01 | 0.57 | 0.96 | 0.99 | 0.99 | 0.01 | 1.00 | 0.65 | 1.00 |
| value_norm_person = 1.4 | 0.19 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.05 | 0.19 | 0.48 | 0.00 | 0.15 | 0.00 | 0.34 |
| lookalikes_per_key = 3 | 0.19 | 0.08 | 0.00 | 0.07 | 0.00 | 0.17 | 0.44 | 0.55 | 0.79 | 0.00 | 0.92 | 0.00 | 0.97 |
| lookalike_value_share = 0.0 | 0.49 | 0.62 | 0.00 | 0.62 | 0.01 | 0.66 | 0.91 | 0.92 | 0.81 | 0.01 | 1.00 | 0.91 | 1.00 |
| lookalike_value_share = 1.0 | 0.24 | 0.13 | 0.00 | 0.13 | 0.01 | 0.22 | 0.49 | 0.59 | 0.80 | 0.00 | 0.90 | 0.01 | 0.97 |
| lookalike_subject_similarity = 0.5 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.01 | 0.27 | 0.00 | 0.02 | 0.00 | 0.15 |
| n_rel_seen = 4 | 0.25 | 0.14 | 0.01 | 0.07 | 0.00 | 0.20 | 0.50 | 0.57 | 0.70 | 0.00 | 0.91 | 0.04 | 0.97 |
| noise_norm = 0.5 | 0.21 | 0.08 | 0.00 | 0.06 | 0.00 | 0.12 | 0.42 | 0.49 | 0.71 | 0.00 | 0.81 | 0.04 | 0.95 |
| k_frame = 4 | 0.27 | 0.10 | 0.00 | 0.12 | 0.01 | 0.20 | 0.47 | 0.57 | 0.76 | 0.00 | 0.90 | 0.03 | 0.98 |
| k_frame = 32 | 0.27 | 0.10 | 0.00 | 0.12 | 0.01 | 0.20 | 0.44 | 0.54 | 0.78 | 0.00 | 0.90 | 0.03 | 0.98 |
| k_value = 5 | 0.27 | 0.10 | 0.00 | 0.12 | 0.01 | 0.11 | 0.47 | 0.47 | 0.63 | 0.00 | 0.90 | 0.03 | 0.94 |
| k_value = 60 | 0.27 | 0.10 | 0.00 | 0.12 | 0.01 | 0.25 | 0.47 | 0.64 | 0.82 | 0.00 | 0.90 | 0.03 | 0.99 |
| k_neighbours = 5 | 0.27 | 0.10 | 0.00 | 0.12 | 0.01 | 0.20 | 0.47 | 0.56 | 0.79 | 0.00 | 0.77 | 0.04 | 0.91 |
| k_neighbours = 30 | 0.27 | 0.10 | 0.00 | 0.12 | 0.01 | 0.20 | 0.47 | 0.56 | 0.79 | 0.00 | 0.76 | 0.01 | 0.93 |
| value_axis_sparsity = 0.75 | 0.33 | 0.15 | 0.07 | 0.07 | 0.11 | 0.24 | 0.43 | 0.61 | 0.82 | 0.07 | 0.95 | 0.03 | 1.00 |
| value_axis_sparsity = 0.9 | 0.31 | 0.18 | 0.11 | 0.11 | 0.10 | 0.28 | 0.50 | 0.65 | 0.85 | 0.18 | 0.92 | 0.03 | 0.98 |
| n_frames = 16 | 0.39 | 0.31 | 0.00 | 0.28 | 0.00 | 0.42 | 0.45 | 0.59 | 0.79 | 0.00 | 0.83 | 0.16 | 0.93 |
| n_frames = 64 | 0.49 | 0.48 | 0.00 | 0.48 | 0.00 | 0.58 | 0.50 | 0.64 | 0.76 | 0.01 | 0.89 | 0.45 | 0.95 |
| keys_per_relation = 8 | 0.37 | 0.21 | 0.01 | 0.20 | 0.01 | 0.35 | 0.54 | 0.62 | 0.82 | 0.01 | 0.68 | 0.09 | 0.84 |

## S4. Sensitivity of the simulation — recall at zero false positives, same-frame versions, seen relations

One knob changed at a time; simulated means over the seeds. The rows for value_axis_sparsity, n_frames and keys_per_relation were added after the first run was looked at (reasons in synthetic_bed.py); the defaults were not changed.

| setting | raw cos | today: whitened cos | today: probe | today: screen (min) | today's probe design, refit on dev | value-complement cos | frame-removed cos | frame+value-removed cos | energy probe (3 features) | abs probe after frame removal | local centering | local scaling (CSLS) | local centering + value removal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | 0.89 | 0.84 | 0.01 | 0.75 | 0.01 | 0.92 | 0.94 | 0.98 | 0.94 | 0.01 | 1.00 | 0.89 | 1.00 |
| frame_norm = 0.4 | 0.79 | 0.80 | 0.01 | 0.74 | 0.01 | 0.94 | 0.81 | 0.93 | 0.96 | 0.01 | 1.00 | 0.77 | 1.00 |
| frame_norm = 1.2 | 0.98 | 0.87 | 0.01 | 0.73 | 0.02 | 0.91 | 0.97 | 0.99 | 0.93 | 0.01 | 1.00 | 0.91 | 1.00 |
| frame_interaction = 0.0 | 0.73 | 0.69 | 0.01 | 0.43 | 0.01 | 0.83 | 0.75 | 0.87 | 0.91 | 0.01 | 0.99 | 0.62 | 1.00 |
| frame_interaction = 0.7 | 0.98 | 0.99 | 0.01 | 0.88 | 0.01 | 1.00 | 1.00 | 1.00 | 0.99 | 0.01 | 1.00 | 0.99 | 1.00 |
| frame_relation_specificity = 0.0 | 0.89 | 0.84 | 0.01 | 0.69 | 0.00 | 0.92 | 0.94 | 0.98 | 0.95 | 0.01 | 0.99 | 0.79 | 1.00 |
| frame_relation_specificity = 1.0 | 0.90 | 0.88 | 0.00 | 0.81 | 0.01 | 0.94 | 0.89 | 0.96 | 0.96 | 0.01 | 1.00 | 0.92 | 1.00 |
| value_relation_specificity = 0.0 | 0.90 | 0.86 | 0.03 | 0.78 | 0.02 | 0.99 | 0.93 | 1.00 | 0.99 | 0.02 | 1.00 | 0.94 | 1.00 |
| value_relation_specificity = 1.0 | 0.86 | 0.79 | 0.01 | 0.65 | 0.01 | 0.85 | 0.85 | 0.91 | 0.83 | 0.01 | 0.99 | 0.82 | 1.00 |
| value_rank = 10 | 0.87 | 0.86 | 0.07 | 0.83 | 0.02 | 0.99 | 0.92 | 1.00 | 0.99 | 0.05 | 1.00 | 0.92 | 1.00 |
| value_rank = 120 | 0.95 | 0.83 | 0.00 | 0.71 | 0.00 | 0.86 | 0.96 | 0.95 | 0.70 | 0.00 | 1.00 | 0.95 | 1.00 |
| value_norm_person = 0.6 | 1.00 | 1.00 | 0.00 | 1.00 | 0.01 | 1.00 | 1.00 | 1.00 | 1.00 | 0.02 | 1.00 | 1.00 | 1.00 |
| value_norm_person = 1.4 | 0.50 | 0.48 | 0.01 | 0.45 | 0.00 | 0.50 | 0.50 | 0.50 | 0.66 | 0.00 | 0.57 | 0.38 | 0.68 |
| lookalikes_per_key = 3 | 0.83 | 0.85 | 0.00 | 0.81 | 0.00 | 0.93 | 0.90 | 0.99 | 0.96 | 0.00 | 1.00 | 0.89 | 1.00 |
| lookalike_value_share = 0.0 | 0.98 | 0.99 | 0.00 | 0.99 | 0.00 | 1.00 | 1.00 | 1.00 | 0.97 | 0.01 | 1.00 | 1.00 | 1.00 |
| lookalike_value_share = 1.0 | 0.86 | 0.82 | 0.00 | 0.82 | 0.00 | 0.90 | 0.85 | 0.97 | 0.92 | 0.01 | 1.00 | 0.90 | 1.00 |
| lookalike_subject_similarity = 0.5 | 0.50 | 0.48 | 0.01 | 0.45 | 0.01 | 0.54 | 0.50 | 0.55 | 0.72 | 0.01 | 0.79 | 0.27 | 0.91 |
| n_rel_seen = 4 | 0.97 | 0.92 | 0.01 | 0.68 | 0.01 | 0.97 | 0.99 | 1.00 | 0.86 | 0.01 | 1.00 | 0.98 | 1.00 |
| noise_norm = 0.5 | 0.85 | 0.78 | 0.00 | 0.64 | 0.00 | 0.87 | 0.88 | 0.94 | 0.88 | 0.00 | 0.99 | 0.84 | 1.00 |
| k_frame = 4 | 0.89 | 0.84 | 0.01 | 0.75 | 0.01 | 0.92 | 0.92 | 0.98 | 0.94 | 0.01 | 1.00 | 0.89 | 1.00 |
| k_frame = 32 | 0.89 | 0.84 | 0.01 | 0.75 | 0.01 | 0.92 | 0.91 | 0.98 | 0.93 | 0.01 | 1.00 | 0.89 | 1.00 |
| k_value = 5 | 0.89 | 0.84 | 0.01 | 0.75 | 0.01 | 0.87 | 0.94 | 0.95 | 0.91 | 0.01 | 1.00 | 0.89 | 1.00 |
| k_value = 60 | 0.89 | 0.84 | 0.01 | 0.75 | 0.01 | 0.99 | 0.94 | 1.00 | 0.97 | 0.01 | 1.00 | 0.89 | 1.00 |
| k_neighbours = 5 | 0.89 | 0.84 | 0.01 | 0.75 | 0.01 | 0.92 | 0.94 | 0.98 | 0.94 | 0.01 | 1.00 | 0.86 | 1.00 |
| k_neighbours = 30 | 0.89 | 0.84 | 0.01 | 0.75 | 0.01 | 0.92 | 0.94 | 0.98 | 0.94 | 0.01 | 1.00 | 0.92 | 1.00 |
| value_axis_sparsity = 0.75 | 0.90 | 0.89 | 0.94 | 0.95 | 0.90 | 0.96 | 0.94 | 0.99 | 0.97 | 0.87 | 1.00 | 0.95 | 1.00 |
| value_axis_sparsity = 0.9 | 0.90 | 0.83 | 0.99 | 0.99 | 0.93 | 0.93 | 0.85 | 0.97 | 0.93 | 0.93 | 0.99 | 0.87 | 1.00 |
| n_frames = 16 | 0.95 | 0.93 | 0.01 | 0.87 | 0.00 | 0.98 | 0.95 | 0.99 | 0.98 | 0.01 | 1.00 | 0.97 | 1.00 |
| n_frames = 64 | 0.97 | 1.00 | 0.00 | 1.00 | 0.02 | 1.00 | 1.00 | 1.00 | 1.00 | 0.01 | 1.00 | 1.00 | 1.00 |
| keys_per_relation = 8 | 0.96 | 0.87 | 0.00 | 0.62 | 0.00 | 0.94 | 0.93 | 0.99 | 0.88 | 0.01 | 1.00 | 1.00 | 1.00 |

## S4. Sensitivity of the simulation — recall at zero false positives, same-frame versions, unseen relations

One knob changed at a time; simulated means over the seeds. The rows for value_axis_sparsity, n_frames and keys_per_relation were added after the first run was looked at (reasons in synthetic_bed.py); the defaults were not changed.

| setting | raw cos | today: whitened cos | today: probe | today: screen (min) | today's probe design, refit on dev | value-complement cos | frame-removed cos | frame+value-removed cos | energy probe (3 features) | abs probe after frame removal | local centering | local scaling (CSLS) | local centering + value removal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | 0.89 | 0.90 | 0.01 | 0.80 | 0.02 | 0.97 | 0.93 | 0.99 | 0.99 | 0.02 | 1.00 | 0.92 | 1.00 |
| frame_norm = 0.4 | 0.78 | 0.81 | 0.01 | 0.69 | 0.03 | 0.94 | 0.82 | 0.95 | 0.98 | 0.01 | 1.00 | 0.78 | 1.00 |
| frame_norm = 1.2 | 0.98 | 0.96 | 0.00 | 0.76 | 0.01 | 0.98 | 0.99 | 1.00 | 1.00 | 0.02 | 1.00 | 0.99 | 1.00 |
| frame_interaction = 0.0 | 0.74 | 0.75 | 0.01 | 0.50 | 0.01 | 0.88 | 0.75 | 0.92 | 0.98 | 0.02 | 0.98 | 0.71 | 1.00 |
| frame_interaction = 0.7 | 0.99 | 0.99 | 0.00 | 0.84 | 0.02 | 1.00 | 0.99 | 1.00 | 1.00 | 0.02 | 1.00 | 0.99 | 1.00 |
| frame_relation_specificity = 0.0 | 0.90 | 0.87 | 0.01 | 0.67 | 0.02 | 0.95 | 0.91 | 0.98 | 0.95 | 0.01 | 1.00 | 0.93 | 1.00 |
| frame_relation_specificity = 1.0 | 0.89 | 0.94 | 0.00 | 0.86 | 0.02 | 0.99 | 0.94 | 0.98 | 0.99 | 0.02 | 1.00 | 0.92 | 1.00 |
| value_relation_specificity = 0.0 | 0.89 | 0.91 | 0.01 | 0.79 | 0.02 | 1.00 | 0.94 | 1.00 | 1.00 | 0.03 | 1.00 | 0.96 | 1.00 |
| value_relation_specificity = 1.0 | 0.88 | 0.89 | 0.01 | 0.62 | 0.01 | 0.86 | 0.91 | 0.87 | 0.74 | 0.02 | 1.00 | 0.89 | 1.00 |
| value_rank = 10 | 0.85 | 0.87 | 0.03 | 0.77 | 0.02 | 1.00 | 0.90 | 1.00 | 0.99 | 0.04 | 0.99 | 0.88 | 1.00 |
| value_rank = 120 | 0.89 | 0.94 | 0.00 | 0.77 | 0.01 | 0.95 | 0.97 | 0.97 | 0.90 | 0.01 | 1.00 | 0.98 | 1.00 |
| value_norm_person = 0.6 | 1.00 | 1.00 | 0.00 | 1.00 | 0.03 | 1.00 | 1.00 | 1.00 | 1.00 | 0.04 | 1.00 | 1.00 | 1.00 |
| value_norm_person = 1.4 | 0.50 | 0.50 | 0.02 | 0.45 | 0.02 | 0.50 | 0.50 | 0.50 | 0.65 | 0.00 | 0.56 | 0.25 | 0.66 |
| lookalikes_per_key = 3 | 0.86 | 0.92 | 0.00 | 0.85 | 0.01 | 0.98 | 0.92 | 0.99 | 0.98 | 0.00 | 1.00 | 0.85 | 1.00 |
| lookalike_value_share = 0.0 | 0.98 | 1.00 | 0.00 | 1.00 | 0.02 | 1.00 | 1.00 | 1.00 | 0.98 | 0.02 | 1.00 | 1.00 | 1.00 |
| lookalike_value_share = 1.0 | 0.88 | 0.92 | 0.00 | 0.92 | 0.01 | 0.99 | 0.95 | 1.00 | 0.98 | 0.01 | 1.00 | 0.89 | 1.00 |
| lookalike_subject_similarity = 0.5 | 0.51 | 0.51 | 0.01 | 0.46 | 0.02 | 0.57 | 0.52 | 0.58 | 0.82 | 0.01 | 0.76 | 0.37 | 0.93 |
| n_rel_seen = 4 | 0.91 | 0.93 | 0.02 | 0.49 | 0.00 | 0.97 | 0.97 | 0.99 | 0.94 | 0.00 | 1.00 | 0.95 | 1.00 |
| noise_norm = 0.5 | 0.85 | 0.88 | 0.00 | 0.62 | 0.00 | 0.95 | 0.92 | 0.97 | 0.97 | 0.01 | 1.00 | 0.91 | 1.00 |
| k_frame = 4 | 0.89 | 0.90 | 0.01 | 0.80 | 0.02 | 0.97 | 0.94 | 0.99 | 0.97 | 0.02 | 1.00 | 0.92 | 1.00 |
| k_frame = 32 | 0.89 | 0.90 | 0.01 | 0.80 | 0.02 | 0.97 | 0.92 | 0.98 | 0.98 | 0.04 | 1.00 | 0.92 | 1.00 |
| k_value = 5 | 0.89 | 0.90 | 0.01 | 0.80 | 0.02 | 0.93 | 0.93 | 0.95 | 0.94 | 0.02 | 1.00 | 0.92 | 1.00 |
| k_value = 60 | 0.89 | 0.90 | 0.01 | 0.80 | 0.02 | 0.99 | 0.93 | 0.99 | 1.00 | 0.02 | 1.00 | 0.92 | 1.00 |
| k_neighbours = 5 | 0.89 | 0.90 | 0.01 | 0.80 | 0.02 | 0.97 | 0.93 | 0.99 | 0.99 | 0.02 | 0.99 | 0.90 | 1.00 |
| k_neighbours = 30 | 0.89 | 0.90 | 0.01 | 0.80 | 0.02 | 0.97 | 0.93 | 0.99 | 0.99 | 0.02 | 1.00 | 0.93 | 1.00 |
| value_axis_sparsity = 0.75 | 0.94 | 0.92 | 0.91 | 0.91 | 0.84 | 0.99 | 0.93 | 1.00 | 0.98 | 0.80 | 1.00 | 0.92 | 1.00 |
| value_axis_sparsity = 0.9 | 0.92 | 0.96 | 0.96 | 0.96 | 0.88 | 0.98 | 0.96 | 0.99 | 0.99 | 0.89 | 1.00 | 0.95 | 1.00 |
| n_frames = 16 | 0.96 | 0.97 | 0.00 | 0.86 | 0.00 | 1.00 | 0.97 | 1.00 | 1.00 | 0.01 | 1.00 | 0.97 | 1.00 |
| n_frames = 64 | 0.98 | 0.99 | 0.00 | 0.99 | 0.01 | 1.00 | 1.00 | 1.00 | 1.00 | 0.01 | 1.00 | 1.00 | 1.00 |
| keys_per_relation = 8 | 0.93 | 0.96 | 0.02 | 0.65 | 0.03 | 0.98 | 0.96 | 1.00 | 0.96 | 0.02 | 1.00 | 0.97 | 1.00 |

SIMULATION: numbers from a made-up generative model of sentence vectors. They show which mechanism can work under which assumption; they are not evidence about real embeddings or about the method on text.

# NfL-ORS proteomic Transformer

This repository contains the protein Transformer student used to derive a proteomic risk score. Each outcome has an independently initialized model. 

## Model

The input is a fixed, ordered set of 2,918 non-NEFL proteins. A learned protein-identity embedding is added to a learned continuous-value embedding. A two-layer Transformer encoder contextualizes the tokens; mean pooling and a 32-dimensional latent projection feed three linear outputs:

```text
2,918 proteins -> identity + value embeddings (64D)
               -> Transformer encoder (2 layers, 4 heads, FFN 128)
               -> mean pooling -> 32D latent
                                  |-> scalar student_score
                                  |-> scalar conditional-NfL prediction
                                  |-> 2,918-protein reconstruction
```

The score is trained with `MSE(student_score, Combined Cox LP) + 0.25 * MSE(conditional-NfL prediction, signed conditional NfL) + 0.05 * MSE(reconstruction, standardized proteins)`. The signed target is `(NfL_z - predicted_nfl) / predicted_sigma`. 

The default optimizer is AdamW (`learning_rate=1e-4`, `weight_decay=1e-4`) with effective batch 64, microbatch 4, dropout 0.1, and CUDA bfloat16 with PyTorch memory-efficient scaled-dot-product attention when available. `config.example.json` records the full configuration.

## Training protocol

1. Provide a fixed outer development/test split and an inner train/validation split. The code never chooses a split from prediction performance.
2. Fit protein and target normalization on inner train only. Train one student and select the earliest epoch with the lowest complete inner-validation total loss; stop after five consecutive non-improving epochs, up to 120 epochs.
3. Independently refit the teacher and normalization on the complete development cohort. Reinitialize the student and optimizer from the specified seed; train through the inner run's last completed epoch. Use the checkpoint corresponding to the selected inner epoch for development/test scoring.
4 Fit downstream Cox coefficients on development only. Apply them unchanged to held-out test participants.

The student score is not the complete final risk predictor. The downstream predictor additionally contains Clinical variables and the separately fitted Cox-LASSO protein score.

## Repository layout

- `nfl_ors/model.py`: protein tokens, Transformer encoder, pooling, and three heads.
- `nfl_ors/losses.py`: exact three-term training objective.
- `nfl_ors/data.py`: ID alignment, signed conditional-NfL target, and train-scope normalization.
- `nfl_ors/train.py`: training, validation, checkpointing, full-development refit, and inference.
- `scripts/prepare_teachers.R`: inner and full-development Cox-LASSO/Combined teachers.
- `scripts/make_splits.R`: event-stratified outer and inner split generation from supplied seeds.
- `scripts/evaluate_survival.R`: development-fitted Clinical, LASSO-score, and NfL-ORS Cox models with held-out C-index.
- `tests/`: small synthetic forward, gradient, normalization, and optimizer checks.

## Inputs and commands

The repository does not contain UK Biobank participant data, trained weights, or outcome-specific protein screening results. Prepare the private input files described in [DATA_SCHEMA.md](DATA_SCHEMA.md). Protein order and split membership must be fixed before running the code.


Run the same workflow separately for each outcome, with its own split manifest, teacher file, initialization seed, and output directory. The second outcome uses `batch_stream_index=1`; the first uses `0`.

```bash
python -m pytest -q
```

The public inputs are intentionally schema-based: local file locations and split identifiers are supplied by configuration, while feature order, architecture, losses, and fitting scopes are validated by code. Any report of held-out performance should also disclose how data splits and checkpoints were chosen.

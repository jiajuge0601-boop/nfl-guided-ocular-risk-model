# Input data contract

All tables use a unique `n_eid` identifier. Do not publish individual-level UK Biobank inputs in this repository.

| File | Required columns or shape |
| --- | --- |
| `proteins.npy` | NumPy `float32` matrix, shape `(N, 2918)`, rows in `matrix_ids.csv` order and columns in `protein_manifest.csv` order. |
| `matrix_ids.csv` | `n_eid`, one row per matrix row. |
| `protein_manifest.csv` | Ordered `workflow_column`; `gene_symbol` is recommended and must not contain `NEFL` when supplied. |
| `participants.csv` | `n_eid`, `dataset_role`, `inner_role`, `NfL_z`, `predicted_nfl`, `predicted_sigma`, optional stored `conditional_nfl`; for teacher/evaluation also `time`, `event`, and the prespecified clinical columns. |
| `lasso_matrix.csv` | `n_eid` and the prespecified Cox-LASSO candidate-protein columns. NfL is read from `participants.csv` and appended separately. |
| `selected_proteins.csv` | `outcome`, `workflow_column`, identifying the fixed candidate columns used by each outcome's Cox-LASSO teacher. |
| `clinical_covariates.txt` | One prespecified Clinical covariate name per line, with the same encoding used in the analysis table. |
| `teacher_scores.csv` | Output of `prepare_teachers.R`; see below. |

`dataset_role` must be `development` or `held_out_test`. Within development, `inner_role` must be `train` or `validation`; test participants use `held_out_test`. The same fixed participant IDs and feature order must be used for the teacher and student.

If role columns are not already available, `scripts/make_splits.R` generates them from the supplied outer and inner seeds. Its input requires `AMD_event` and `cataract_event`, and participant row order must match the analysis cohort because the original stratified sampling is row-order sensitive. No event labels are passed to the Transformer.

The teacher table includes `outcome`, `n_eid`, `innertrain_clinical_lasso_lp`, `clinical_lasso_lp`, `innertrain_lasso_protein_score`, `lasso_protein_score`, and `clinical_lp`. The first two Combined LP columns are the inner-train and full-development distillation targets respectively. They must not be interchanged. Cox-LASSO uses ten fixed CV folds generated from the supplied seed, `alpha=1`, `nlambda=100`, `type.measure="deviance"`, `standardize=FALSE`, and `lambda.min`; the Combined Cox fit uses `ties="efron"`.

Clinical categorical columns must retain the same coding and factor levels across train, validation, development, and test. The example `config.example.json` resolves data paths relative to the configuration file.

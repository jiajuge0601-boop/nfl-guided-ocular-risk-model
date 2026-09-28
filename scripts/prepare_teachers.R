#!/usr/bin/env Rscript
# Fit split-specific Clinical + Cox-LASSO teacher scores without test-set fitting.
suppressPackageStartupMessages({
  library(data.table)
  library(glmnet)
  library(survival)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 7L) {
  stop(paste(
    "Usage: Rscript scripts/prepare_teachers.R participants.csv",
    "lasso_matrix.csv selected_proteins.csv clinical_covariates.txt",
    "outcome lasso_cv_seed output_dir"
  ))
}
participants <- fread(args[[1L]], colClasses = list(character = "n_eid"))
protein_matrix <- fread(args[[2L]], colClasses = list(character = "n_eid"))
selected <- fread(args[[3L]])
clinical_covariates <- trimws(readLines(args[[4L]], warn = FALSE))
clinical_covariates <- clinical_covariates[nzchar(clinical_covariates)]
outcome <- args[[5L]]
lasso_seed <- as.integer(args[[6L]])
output_dir <- args[[7L]]
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

required <- c("n_eid", "dataset_role", "inner_role", "time", "event", "NfL_z", clinical_covariates)
if (length(setdiff(required, names(participants))) || !length(clinical_covariates) ||
    anyDuplicated(clinical_covariates) || anyDuplicated(participants$n_eid) ||
    anyDuplicated(protein_matrix$n_eid) || is.na(lasso_seed)) {
  stop("Participant schema, clinical variable list, or IDs are invalid")
}
if (!all(c("outcome", "workflow_column") %in% names(selected))) {
  stop("selected_proteins.csv requires outcome and workflow_column")
}
protein_names <- selected[selected[["outcome"]] == outcome, workflow_column]
if (!length(protein_names) || anyDuplicated(protein_names) ||
    length(setdiff(protein_names, names(protein_matrix)))) {
  stop("Missing or duplicated fixed Cox-LASSO protein inputs")
}
if (!setequal(participants$n_eid, protein_matrix$n_eid)) {
  stop("Participant and LASSO matrix IDs differ")
}
protein_matrix <- protein_matrix[match(participants$n_eid, protein_matrix$n_eid)]
if (!identical(participants$n_eid, protein_matrix$n_eid)) stop("ID alignment failed")
train <- which(participants$inner_role == "train")
validation <- which(participants$inner_role == "validation")
development <- which(participants$dataset_role == "development")
test <- which(participants$dataset_role == "held_out_test")
if (!length(train) || !length(validation) || !length(test) ||
    !setequal(development, c(train, validation))) {
  stop("Invalid inner/outer role structure")
}
if (anyNA(participants[, ..required])) stop("Missing Clinical, survival, or NfL data")
if (!all(participants$event %in% c(0L, 1L)) || any(participants$time <= 0)) {
  stop("Invalid survival outcomes")
}

x <- cbind(as.matrix(protein_matrix[, ..protein_names]), NfL_z = participants$NfL_z)
storage.mode(x) <- "double"
if (any(!is.finite(x))) stop("Nonfinite Cox-LASSO input")
rhs <- paste(clinical_covariates, collapse = " + ")
clinical_formula <- as.formula(paste("Surv(time, event) ~", rhs))
combined_formula <- as.formula(paste("Surv(time, event) ~ protein_score +", rhs))

fit_scope <- function(indices) {
  clinical_fit <- coxph(clinical_formula, data = participants[indices],
                       ties = "efron", x = TRUE, y = TRUE, model = TRUE)
  clinical_lp <- as.numeric(predict(clinical_fit, newdata = participants,
                                    type = "lp", reference = "zero"))
  set.seed(lasso_seed)
  fold_id <- sample(rep(seq_len(10L), length.out = length(indices)))
  lasso_fit <- cv.glmnet(
    x = x[indices, , drop = FALSE],
    y = Surv(participants$time[indices], participants$event[indices]),
    family = "cox", alpha = 1, foldid = fold_id, nfolds = 10L,
    nlambda = 100L, type.measure = "deviance", standardize = FALSE
  )
  protein_score <- as.numeric(predict(lasso_fit, newx = x,
                                      s = "lambda.min", type = "link"))
  combined_data <- copy(participants)
  combined_data[, protein_score := protein_score]
  combined_fit <- coxph(combined_formula, data = combined_data[indices],
                        ties = "efron", x = TRUE, y = TRUE, model = TRUE)
  combined_lp <- as.numeric(predict(combined_fit, newdata = combined_data,
                                    type = "lp", reference = "zero"))
  list(clinical_fit = clinical_fit, lasso_fit = lasso_fit,
       combined_fit = combined_fit, clinical_lp = clinical_lp,
       protein_score = protein_score, combined_lp = combined_lp)
}

inner <- fit_scope(train)
full <- fit_scope(development)
scores <- data.table(
  outcome = outcome,
  n_eid = participants$n_eid,
  time = participants$time,
  event = participants$event,
  innertrain_lasso_protein_score = inner$protein_score,
  innertrain_clinical_lasso_lp = inner$combined_lp,
  lasso_protein_score = full$protein_score,
  clinical_lasso_lp = full$combined_lp,
  clinical_lp = full$clinical_lp
)
fwrite(scores, file.path(output_dir, "teacher_scores.csv"))
saveRDS(list(clinical = inner$clinical_fit, lasso = inner$lasso_fit,
             combined = inner$combined_fit),
        file.path(output_dir, "inner_teacher_models.rds"))
saveRDS(list(clinical = full$clinical_fit, lasso = full$lasso_fit,
             combined = full$combined_fit),
        file.path(output_dir, "development_teacher_models.rds"))
cat("TEACHER_PREPARATION_OK\n")

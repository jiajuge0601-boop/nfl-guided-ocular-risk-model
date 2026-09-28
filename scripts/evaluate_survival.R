#!/usr/bin/env Rscript
# Fit final Cox models on development and evaluate fixed scores on held-out test.
suppressPackageStartupMessages({
  library(data.table)
  library(survival)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 6L) {
  stop(paste(
    "Usage: Rscript scripts/evaluate_survival.R participants.csv",
    "teacher_scores.csv development_scores.csv held_out_test_scores.csv",
    "clinical_covariates.txt output_dir"
  ))
}
participants <- fread(args[[1L]], colClasses = list(character = "n_eid"))
teacher <- fread(args[[2L]], colClasses = list(character = "n_eid"))
development_scores <- fread(args[[3L]], colClasses = list(character = "n_eid"))
test_scores <- fread(args[[4L]], colClasses = list(character = "n_eid"))
clinical_covariates <- trimws(readLines(args[[5L]], warn = FALSE))
clinical_covariates <- clinical_covariates[nzchar(clinical_covariates)]
output_dir <- args[[6L]]
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

for (d in list(participants, teacher, development_scores, test_scores)) {
  if (!"n_eid" %in% names(d) || anyDuplicated(d$n_eid)) stop("Duplicate or missing n_eid")
}
if (uniqueN(teacher$outcome) != 1L) stop("Evaluate one outcome at a time")
if (!all(c("dataset_role", "time", "event", clinical_covariates) %in% names(participants))) {
  stop("Missing participant fields")
}
if (!"lasso_protein_score" %in% names(teacher) ||
    !"student_score" %in% names(development_scores) ||
    !"student_score" %in% names(test_scores)) {
  stop("Missing protein score fields")
}
score <- rbindlist(list(development_scores, test_scores), use.names = TRUE)
if (anyDuplicated(score$n_eid) || !setequal(score$n_eid, participants$n_eid) ||
    !setequal(teacher$n_eid, participants$n_eid)) {
  stop("Participant/teacher/student ID sets differ")
}
setkey(teacher, n_eid)
setkey(score, n_eid)
d <- copy(participants)
d[, lasso_protein_score := teacher[d$n_eid, lasso_protein_score]]
d[, student_score := score[d$n_eid, student_score]]
if (anyNA(d[, c("time", "event", "lasso_protein_score", "student_score", clinical_covariates), with = FALSE])) {
  stop("Missing model inputs")
}
dev <- d[dataset_role == "development"]
test <- d[dataset_role == "held_out_test"]
if (!setequal(dev$n_eid, development_scores$n_eid) ||
    !setequal(test$n_eid, test_scores$n_eid)) stop("Score role mismatch")

clinical_rhs <- paste(clinical_covariates, collapse = " + ")
fits <- list(
  Clinical = coxph(as.formula(paste("Surv(time, event) ~", clinical_rhs)),
                   data = dev, ties = "efron", x = TRUE, y = TRUE),
  LASSO_score = coxph(Surv(time, event) ~ lasso_protein_score,
                     data = dev, ties = "efron", x = TRUE, y = TRUE),
  NfL_ORS = coxph(as.formula(paste(
    "Surv(time, event) ~", clinical_rhs,
    "+ lasso_protein_score + student_score"
  )), data = dev, ties = "efron", x = TRUE, y = TRUE)
)
predictions <- data.table(n_eid = test$n_eid, time = test$time, event = test$event)
rows <- list()
for (name in names(fits)) {
  lp <- as.numeric(predict(fits[[name]], newdata = test, type = "lp", reference = "zero"))
  predictions[, (name) := lp]
  rows[[name]] <- data.table(
    model = name,
    n = nrow(test),
    events = sum(test$event == 1L),
    c_index = as.numeric(concordance(Surv(test$time, test$event) ~ lp,
                                     reverse = TRUE)$concordance)
  )
}
fwrite(rbindlist(rows), file.path(output_dir, "test_cindex.csv"))
fwrite(predictions, file.path(output_dir, "test_predictions.csv"))
saveRDS(fits, file.path(output_dir, "development_cox_models.rds"))
cat("SURVIVAL_EVALUATION_OK\n")

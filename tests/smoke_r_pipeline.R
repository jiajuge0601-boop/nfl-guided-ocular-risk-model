#!/usr/bin/env Rscript
# Synthetic-only integration check; no participant data are read.
suppressPackageStartupMessages(library(data.table))
if (.Platform$OS.type == "windows") {
  invisible(suppressWarnings(try(Sys.setlocale("LC_CTYPE", "English_United States.utf8"), silent = TRUE)))
}
set.seed(17)
n <- 120L
ids <- sprintf("synthetic_%03d", seq_len(n))
p1 <- rnorm(n)
p2 <- rnorm(n)
participants <- data.table(
  n_eid = ids,
  dataset_role = c(rep("development", 90L), rep("held_out_test", 30L)),
  inner_role = c(rep("train", 72L), rep("validation", 18L), rep("held_out_test", 30L)),
  time = rexp(n, rate = exp(0.25 * p1) / 5) + 0.1,
  event = rbinom(n, 1L, 0.7),
  NfL_z = rnorm(n),
  predicted_nfl = rnorm(n),
  predicted_sigma = rep(1, n),
  Age = rnorm(n, 60, 8),
  Sex = rep(c(0L, 1L), length.out = n)
)
participants[, `:=`(AMD_event = event, cataract_event = rbinom(n, 1L, 0.5))]
matrix <- data.table(n_eid = ids, P1 = p1, P2 = p2)
selected <- data.table(outcome = "AMD", workflow_column = c("P1", "P2"))
tmp <- tempfile("nfl_ors_synthetic_")
dir.create(tmp)
on.exit(unlink(tmp, recursive = TRUE), add = TRUE)
fwrite(participants, file.path(tmp, "participants.csv"))
fwrite(matrix, file.path(tmp, "lasso_matrix.csv"))
fwrite(selected, file.path(tmp, "selected_proteins.csv"))
writeLines(c("Age", "Sex"), file.path(tmp, "clinical_covariates.txt"))
fwrite(data.table(n_eid = ids[1:90], student_score = p1[1:90]),
       file.path(tmp, "development_scores.csv"))
fwrite(data.table(n_eid = ids[91:120], student_score = p1[91:120]),
       file.path(tmp, "held_out_test_scores.csv"))
rscript <- file.path(R.home("bin"), if (.Platform$OS.type == "windows") "Rscript.exe" else "Rscript")
split_status <- system2(rscript, c(
  "scripts/make_splits.R", file.path(tmp, "participants.csv"),
  "29", "31", file.path(tmp, "generated_split.csv")
))
if (split_status != 0L) stop("Synthetic split generation failed")
generated <- fread(file.path(tmp, "generated_split.csv"))
if (!identical(generated$n_eid, participants$n_eid) ||
    !all(c("development", "held_out_test") %in% generated$dataset_role)) {
  stop("Synthetic split output is invalid")
}
prepare <- system2(rscript, c(
  "scripts/prepare_teachers.R",
  file.path(tmp, "participants.csv"), file.path(tmp, "lasso_matrix.csv"),
  file.path(tmp, "selected_proteins.csv"), file.path(tmp, "clinical_covariates.txt"),
  "AMD", "123", file.path(tmp, "teacher")
))
if (prepare != 0L) stop("Synthetic teacher preparation failed")
evaluate <- system2(rscript, c(
  "scripts/evaluate_survival.R", file.path(tmp, "participants.csv"),
  file.path(tmp, "teacher", "teacher_scores.csv"),
  file.path(tmp, "development_scores.csv"), file.path(tmp, "held_out_test_scores.csv"),
  file.path(tmp, "clinical_covariates.txt"), file.path(tmp, "evaluation")
))
if (evaluate != 0L) stop("Synthetic survival evaluation failed")
result <- fread(file.path(tmp, "evaluation", "test_cindex.csv"))
if (nrow(result) != 3L || any(!is.finite(result$c_index))) {
  stop("Synthetic C-index output is incomplete")
}
cat("R_SYNTHETIC_PIPELINE_OK\n")

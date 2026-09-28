#!/usr/bin/env Rscript
# Event-stratified 70:30 outer and 80:20 inner participant partition.
suppressPackageStartupMessages(library(data.table))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4L) {
  stop("Usage: Rscript scripts/make_splits.R participants.csv outer_seed inner_seed output.csv")
}
data <- fread(args[[1L]], colClasses = list(character = "n_eid"))
outer_seed <- as.integer(args[[2L]])
inner_seed <- as.integer(args[[3L]])
output_path <- args[[4L]]
if (anyNA(c(outer_seed, inner_seed)) ||
    !all(c("n_eid", "AMD_event", "cataract_event") %in% names(data)) ||
    anyNA(data[, .(n_eid, AMD_event, cataract_event)]) ||
    anyDuplicated(data$n_eid) ||
    !all(data$AMD_event %in% 0:1) || !all(data$cataract_event %in% 0:1)) {
  stop("Invalid seeds, participant IDs, or event strata")
}

data[, outer_stratum := paste0(AMD_event, "_", cataract_event)]
set.seed(outer_seed)
data[, dataset_role := {
  count <- floor(.N * 0.70)
  selected <- sample.int(.N, count, replace = FALSE)
  fifelse(seq_len(.N) %in% selected, "development", "held_out_test")
}, by = outer_stratum]
data[, outer_stratum := NULL]

data[, inner_role := "held_out_test"]
data[, inner_stratum := paste0(AMD_event, "_", cataract_event)]
set.seed(inner_seed)
data[dataset_role == "development", inner_role := {
  count <- floor(.N * 0.80)
  selected <- sample.int(.N, count, replace = FALSE)
  fifelse(seq_len(.N) %in% selected, "train", "validation")
}, by = inner_stratum]
data[, inner_stratum := NULL]

if (!setequal(data[dataset_role == "development", unique(inner_role)],
              c("train", "validation"))) {
  stop("Invalid inner partition")
}
dir.create(dirname(output_path), recursive = TRUE, showWarnings = FALSE)
fwrite(data, output_path)
cat("SPLIT_MANIFEST_OK\n")

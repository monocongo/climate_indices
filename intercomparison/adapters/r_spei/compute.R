#!/usr/bin/env Rscript
# R SPEI 1.8.1 for the intercomparison harness (REFIMPL-13, issue 1615). Called by adapter.py in the
# container; data pass by file only.
#
#   Rscript compute.R <index> <in_dir> <out_dir> key=value ...
#
# in_dir holds one CSV per series, time,value with consecutive YYYY-MM labels.
# index          spi (input.csv is precipitation), spei (input.csv is the water balance P - PET) or pet
# spi, spei      scale=N distribution=D fit=F ref_start=Y ref_end=Y
#   distribution   Gamma, PearsonIII or log-Logistic (SPEI's own spellings)
#   fit            ub-pwm, pp-pwm or max-lik
#   ref_start/end  calibration years: January of the first to December of the last
# pet            pet_method=M lat=degrees
#   TW48           thornthwaite(tas.csv)
#   HG85           hargreaves(tasmin.csv, tasmax.csv)
#   DA02           hargreaves(tasmin.csv, tasmax.csv, Pre = pr.csv)
#
# Writes out_dir/series.csv (time,value; NA, Inf and -Inf as such, full precision), warnings.txt (one
# per line) and versions.tsv (name, version).
suppressMessages(library(SPEI))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) stop("usage: compute.R <index> <in_dir> <out_dir> key=value ...", call. = FALSE)
index <- args[[1]]
in_dir <- args[[2]]
out_dir <- args[[3]]
kv <- strsplit(args[-(1:3)], "=", fixed = TRUE)
opt <- setNames(lapply(kv, `[`, 2), vapply(kv, `[`, "", 1))
need <- function(key) if (is.null(opt[[key]])) stop(sprintf("missing %s", key), call. = FALSE) else opt[[key]]

times <- NULL
missing_steps <- FALSE
series <- function(name) {
  d <- read.csv(file.path(in_dir, paste0(name, ".csv")), colClasses = c("character", "numeric"))
  d$value[is.nan(d$value)] <- NA
  times <<- d$time
  missing_steps <<- missing_steps | is.na(d$value)
  ts(d$value, start = as.integer(strsplit(d$time[[1]], "-", fixed = TRUE)[[1]]), frequency = 12)
}

caught <- character()
run <- function(expr) {
  withCallingHandlers(expr, warning = function(w) {
    caught <<- c(caught, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
}

if (index %in% c("spi", "spei")) {
  fun <- if (index == "spi") spi else spei
  fit <- run(fun(
    series("input"), as.integer(need("scale")),
    distribution = need("distribution"), fit = need("fit"),
    ref.start = c(as.integer(need("ref_start")), 1), ref.end = c(as.integer(need("ref_end")), 12),
    na.rm = TRUE, verbose = FALSE
  ))
  values <- as.numeric(fit$fitted)
} else if (index == "pet") {
  method <- need("pet_method")
  lat <- as.numeric(need("lat"))
  values <- as.numeric(run(switch(method,
    TW48 = thornthwaite(series("tas"), lat, na.rm = TRUE, verbose = FALSE),
    HG85 = hargreaves(series("tasmin"), series("tasmax"), lat = lat, na.rm = TRUE, verbose = FALSE),
    DA02 = hargreaves(series("tasmin"), series("tasmax"), lat = lat, Pre = series("pr"), na.rm = TRUE, verbose = FALSE),
    stop(sprintf("unknown pet_method %s", method), call. = FALSE)
  )))
  # hargreaves with Pre turns a missing input into 0; a step with a missing input stays missing
  values[missing_steps] <- NA
} else {
  stop(sprintf("unknown index %s", index), call. = FALSE)
}

text <- ifelse(is.na(values), "NA", sprintf("%.17g", values))
text[is.infinite(values)] <- ifelse(values[is.infinite(values)] > 0, "Inf", "-Inf")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
writeLines(c("time,value", paste(times, text, sep = ",")), file.path(out_dir, "series.csv"))
writeLines(caught, file.path(out_dir, "warnings.txt"))
packages <- c("SPEI", "lmom", "TLMoments", "lmomco")
versions <- vapply(packages, function(p) tryCatch(as.character(packageVersion(p)), error = function(e) "absent"), "")
write.table(
  data.frame(name = c("R", packages), version = c(as.character(getRversion()), versions)),
  file.path(out_dir, "versions.tsv"), sep = "\t", quote = FALSE, row.names = FALSE
)

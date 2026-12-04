# REFIMPL-35: time scPDSI::pdsi() (Sibada/scPDSI, GPL-3) on the 344 fixture divisions.
# This file is ours; the package is built outside the repository by run.sh and called unmodified.
#
# usage: Rscript run.R <r-library> <inputs-dir> <out-file> pdsi|scpdsi
# <inputs-dir> holds precip_in.txt, pet_in.txt (344 x 1536, inches) and awc.txt (inches), as written
# by ../palmer-jonking93/prep.py. The package reads millimetres.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 4, args[4] %in% c("pdsi", "scpdsi"))
.libPaths(c(args[1], .libPaths()))
pdsi <- getExportedValue(loadNamespace("scPDSI", lib.loc = args[1]), "pdsi")  # never another installed copy

started <- proc.time()[["elapsed"]]
read <- function(name) as.matrix(read.table(file.path(args[2], name))) * 25.4
precip <- read("precip_in.txt")
pet <- read("pet_in.txt")
awc <- read("awc.txt")
load_s <- proc.time()[["elapsed"]] - started

one <- function(i) {
  pdsi(precip[i, ], pet[i, ], AWC = awc[i], start = 1895, end = 2022, cal_start = 1931, cal_end = 1990,
       sc = args[4] == "scpdsi")
}

invisible(one(1))  # warm-up
started <- proc.time()[["elapsed"]]
results <- lapply(seq_len(nrow(precip)), one)
wall <- proc.time()[["elapsed"]] - started

# one row per division and output: X, PHDI, WPLM
rows <- do.call(rbind, lapply(c("X", "PHDI", "WPLM"), function(name) {
  do.call(rbind, lapply(results, function(r) as.numeric(r[[name]])))
}))
started <- proc.time()[["elapsed"]]
write.table(matrix(sprintf("%.17g", rows), nrow(rows)), args[3], quote = FALSE, row.names = FALSE, col.names = FALSE)
write_s <- proc.time()[["elapsed"]] - started
cat(sprintf(paste0('RESULT {"wall_s": %.6f, "load_s": %.6f, "write_s": %.6f, ',
                   '"stages": "water balance and recursion not separable"}\n'), wall, load_s, write_s))

# Palmer performance: manuscript 2 table and figure specification

REFIMPL-35 ([#1637](https://github.com/monocongo/climate_indices/issues/1637)). Measurements, method and
limits are in `benchmarks/README.md`, "Palmer family performance". Raw samples are in
the three `benchmarks/results/palmer_performance_*.json` files listed there; every value comes from those files
(`uv run benchmarks/palmer_performance.py report <files>`). Rendered for manuscript 2 as Table 7 and Figure 5 by
`uv run python intercomparison/figures/make.py`, within the scope below.

## Manuscript 2 scope

Manuscript 2 reports the standard family only (maintainer, 2026-12-18; "Paper B first" in map issue
[#1602](https://github.com/monocongo/climate_indices/issues/1602)), so the table and figure cover `pdsi()`. They leave out the
`scpdsi()` rows, the `ktripa` rows and the Rust `scpdsi()` line of the figure. The stored files keep all of them.

- **Vectorization block**: `pdsi()` on the 344 divisions and on the T4 subset, each backend.
- **Compiled-kernel block**: Python paired with Rust for each workload and mode, as one row per pair: the series loop, the
  divisions loop and block, the subset loop and block, and the grid block (one eager block).
- **Other-implementations block**: the `pdsi` rows of `pdi.f`, `JonKing93/pdsi` and `Sibada/scPDSI`, with the library's
  divisions loop rows (Python and Rust) as the reference, and each implementation's start-up time.
- **Notes**: the table carries the hardware record, the repetitions and the equivalence rule, read from the stored files, and the
  four footnotes below, so the caption states no number. A cell that cannot be separated reads "not separable".

## Table

One table, three blocks of rows, never combined into one multiple.

| block | rows | columns |
|---|---|---|
| Vectorization | divisions and T4 subset, each backend | loop median, block median, ratio |
| Compiled kernel | series, divisions, subset, grid; per index and path | Python median, Rust median, ratio |
| Other implementations | 344 divisions | median, min, max, water balance, recursion, start-up |

The caption states the hardware record, five repetitions, and the equivalence rule. Footnotes: `pdi.f`
is built with `-O0` and includes process start and text input and output; Octave ran under amd64 emulation; "not separable" stays in
the cell and is never left blank; implementations labelled `pdsi` differ in recursion lineage.

## Figure

Full T4 grid. Two panels sharing the x axis, threads 1, 2, 4, 8.

- **Left: wall clock, s, log axis.** Four `pdsi()` lines, backend (colour) by block count, 8 or 64 (line
  style), and one Rust `scpdsi()` line at 64 blocks (marker shape). Median with min-max bars. The two
  one-eager-block `pdsi()` medians as horizontal reference lines.
- **Right: efficiency**, T(1) / (n T(n)) against one thread at the same block count, with the ideal at 1.
- Mark 4 threads as the number of "Super" cores. Do not draw a causal label for the 8-thread penalty: core
  speed was not isolated from memory pressure.
- **Timing boundary.** The caption states it: pool medians are execution only (the blocks are cut and copied
  before the timer, benchmarks/README.md "Layer 3"), while the one-eager-block reference lines time the whole
  call. The figure does not mark the difference.

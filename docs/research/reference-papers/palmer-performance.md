# Palmer performance: manuscript 2 table and figure specification

REFIMPL-35 ([#1637](https://github.com/monocongo/climate_indices/issues/1637)). Measurements, method and
limits are in `benchmarks/README.md`, "Palmer family performance". Raw samples are in
`benchmarks/results/palmer_performance_{comparators,library,grid}_*.json`; every value below comes from those
files (`uv run benchmarks/palmer_performance.py report <files>`). Not rendered.

## Table

One table, three blocks of rows, never combined into one multiple.

| block | rows | columns |
|---|---|---|
| Vectorization | divisions and T4 subset, each backend | loop median, block median, ratio |
| Compiled kernel | series, divisions, subset, grid; per index and path | Python median, Rust median, ratio |
| Other implementations | 344 divisions | median, min, max, water balance, recursion, start-up |

The caption states the hardware record, three repetitions, and the equivalence rule. Footnotes: `pdi.f`
includes process start and text input and output; Octave ran under amd64 emulation; "not separable" stays in
the cell and is never left blank; implementations labelled `pdsi` differ in recursion lineage.

## Figure

Full T4 grid, `pdsi()`. Two panels sharing the x axis, threads 1, 2, 4, 8.

- **Left: wall clock, s, log axis.** Four lines: backend (colour) by block count, 8 or 64 (line style). Median
  with min-max bars. The two one-eager-block medians as horizontal reference lines.
- **Right: efficiency**, T(1) / (n T(n)) against one thread at the same block count, with the ideal at 1.
- Mark 4 threads as the number of "Super" cores. Do not draw a causal label for the 8-thread penalty: core
  speed was not isolated from memory pressure.

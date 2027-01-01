# The standard Palmer path against NCEI `pdi.f`, statement by statement and month by month

**Ticket:** REFIMPL-46, [#1661](https://github.com/monocongo/climate_indices/issues/1661). **Map:** [#1602](https://github.com/monocongo/climate_indices/issues/1602). Follows REFIMPL-26 ([#1628](https://github.com/monocongo/climate_indices/issues/1628), the [Palmer provenance record](../../algorithm_refs/palmer-provenance.md)) and the REFIMPL-31 comparison ([`palmer-comparison.md`](palmer-comparison.md)).
**Run:** 2026-12-12 from commit `8817318da0e90b2e174a79e0e7db1c6dcc7ca2ca` with a clean tree, on macOS 27.2.1 arm64, Python 3.14.7, NumPy 2.4.6, GNU Fortran 16.2.0 (Homebrew GCC) with `-std=legacy -O0 -w` (the double-precision build adds `-fdefault-real-8 -fdefault-double-8`). Stored results: `intercomparison/studies/refimpl-46-pdi-fidelity/results/fidelity.json`; code: `intercomparison/studies/refimpl-46-pdi-fidelity/fidelity.py`.
**Follow-up run (REFIMPL-48, [#1942](https://github.com/monocongo/climate_indices/issues/1942)):** 2026-12-19 from commit `5a1e69d03c903c4cbed497ab6dae42d1532c4df8` with a clean tree, on the same platform and compiler. It isolates the cross-division dependence of section 4.4. Stored results: `intercomparison/studies/refimpl-46-pdi-fidelity/results/isolation.json`; code: `intercomparison/studies/refimpl-46-pdi-fidelity/isolate.py`. It is exploratory and post hoc, and changes no result of the run above.
**Line numbers** for the library are at `8962862d`, the base of the branch this report was written on. The `pdi.f` line numbers are those of the pinned file (899 lines).

## 1. Question and answer

**Question.** Does the standard Palmer path (`drought/palmer.py`, `_palmer_pdi.py`, `_palmer_common.py` and the Rust `palmer.rs`, `palmer_pdi.rs`, `palmer_zindex.rs`) reproduce NCEI's public `pdi.f`, statement by statement and month by month? Each divergence is classified C1 (the library differs, `pdi.f` agrees with the literature: fix it), C2 (`pdi.f` differs from the literature: the maintainer decides) or C3 (precision only: document it); the remaining rows of [section 5](#5-classification) are design differences (G) and `pdi.f`-only defects (Q).

**Answer.** Yes, apart from two departures that the maintainer chose in [ADR-0030](../../adr/0030-palmer-end-of-record-flush.md). The comparison is against a double-precision build of `pdi.f` run one division per process, on all 344 divisions, 1,536 months each (1895-2022).

- **Water balance, coefficients, K, the departure and Z agree in every month.** The largest difference in any of them is 3.2e-11 (the departure `d`); Z agrees to 4.2e-12 ([table](#41-the-library-at-main-against-pdif-stage-by-stage)).
- **Before the flush fixes the indices agreed in every month.** At revision R0 (before [#1665](https://github.com/monocongo/climate_indices/issues/1665)), 0 of 528,384 months differ by more than 1e-6 in PDSI, PHDI or PMDI. The largest differences are 3.3e-12, 3.3e-12 and 5.5e-12.
- **At `main`, 177 PDSI, 24 PHDI and 858 PMDI months differ, every one in the last 24 months of the record, and every one is attributed.** #1665 accounts for 177 PDSI, 24 PHDI and 252 PMDI months; [#1666](https://github.com/monocongo/climate_indices/issues/1666) accounts for the other 606 PMDI months. No month is unattributed and none lies before the last 24 months. [#1662](https://github.com/monocongo/climate_indices/issues/1662) and the changes after #1666, [#1663](https://github.com/monocongo/climate_indices/issues/1663) among them, change no month of the library's output ([4.2](#42-the-indices-at-each-revision)). [#1664](https://github.com/monocongo/climate_indices/issues/1664) is already in R0, which matches, and cannot move this fixture ([attribution](#43-attribution-of-every-differing-month)).
- **The single-precision build, reading the fixture's PE, is within 2.8e-5 of the double-precision one in Z, and within 3.9e-5 in the coefficients, but not in the indices.** One division (0907) has a 14-month PDSI episode, 1915-05 to 1916-06, that differs by up to 1.09. In PDSI, every other division stays within 0.005 of the double-precision build in every month. The episode is the recursion's response to Z differences of at most 2.6e-6: in 1915-05 the probability that the drought has ended, computed from each build's Z, is 99.99997% for the double-precision build and 100.00006% for the single, so one build continues the drought and the other ends it. It does not come from the cross-division carry-over ([4.4](#44-the-two-pdif-builds-and-the-many-division-process)).
- **The public `pdi.f`, run on all 344 divisions in one process, differs from itself run one division at a time** in 11,491 PDSI months (307 divisions). The library, which computes each division alone, does not show that dependence. The cause is one array element, `PX2(j,m)`, that a division inherits from the division before it: a build that clears `PX2` for each division differs from the one-division runs in no month ([4.4](#44-the-two-pdif-builds-and-the-many-division-process), REFIMPL-48).
- Not measured here: Rust (taken from REFIMPL-31, which found Rust and Python output identical, H1b and H2c), and the issue's pre-fix figure of 1.2e-14 ([section 7](#7-what-this-does-not-show)).

## 2. Sources

| Item | Value |
| --- | --- |
| Program | NCEI `pdi.f`, last modified 2013-04-03, 33,877 bytes, 899 lines |
| Manifest id | `ncei-pdi-f` in [`sources/sources.yaml`](sources/sources.yaml) |
| URL | `https://www.ncei.noaa.gov/pub/data/nidis/software/ncei/palmer/pdi.f`; `run.sh` fetches the same file, with the same digest, from `https://www1.ncdc.noaa.gov/pub/data/nidis/software/ncei/palmer/` |
| SHA-256 | `e0c58ccbdc5fe694e9218e317065cf14cb6095de329e1dd43087fab67f20cb9e`, checked by `run.sh` before it compiles, and recorded in `fidelity.json` |
| Soil file | `soilcnst.asc`, 1998-01-12, 17,286 bytes, SHA-256 `40fc3a55a0c91aa1f83ce753b45950b2dbebad7c2fb7d23c9e829416cae588c2` |
| Status of the program | drought.gov says it is "not an exact copy of what is run on NCEI's internal servers, but represents general use version approved for public release", furnished "as is". No licence is stated. |
| Handling | Fetched into a gitignored work directory by the recipe; compiled and run there; not vendored. The report paraphrases it and quotes none of it. |
| Builds | `containers/palmer-ncei-pdi/run.sh` in modes `supplied-dp` (double precision, compiled with `-fdefault-real-8 -fdefault-double-8`) and `supplied-sp` (the single precision the file declares). `instrument.py` makes both read the fixture's precipitation and PE (it sets `PE = T`) as 12-decimal text, so neither computes its own PE: the single-precision build is the program's arithmetic on the fixture's PE, not the program as published ([section 7](#7-what-this-does-not-show)). |
| Run configuration | `run.sh` edits three values in the file's parameter statement: `nendyr` 2000 to 2022, `nendmo` 9 to 12 and `iouteyr` 2000 to 2022, so the record runs to December 2022. The calibration window stays 1931-1990. |

## 3. The static map

Every statement block of `pdi.f` from line 289 to line 899, with the two blocks before it that set the layer capacities and the record end. Columns: the `pdi.f` lines; what the block does (paraphrased); the Python and Rust code that does it; the row of the [provenance record](../../algorithm_refs/palmer-provenance.md) it belongs to; and the status. *same* means the same arithmetic and the same branch conditions as read from the source, up to the evaluation-order and derived-constant differences listed under C3-1; the numeric run in [section 4](#4-numeric-results) tests that reading. Anything else is a divergence id from [section 5](#5-classification).

Python paths are in `src/climate_indices/drought/`: `palmer.py` is **P**, `_palmer_pdi.py` is **R** (recursion). Rust paths are in `crates/climate-indices/src/`: `palmer.rs` is **W**, `palmer_zindex.rs` is **Z**, `palmer_pdi.rs` is **D**.

### Layer capacities and record end (before 289)

| `pdi.f` | What the block does | Python | Rust | Row | Status |
| --- | --- | --- | --- | --- | --- |
| 227-240 | Rewinds the soil file and reads the first row for the division (read at 228-235; a division with no row stops the program), whose capacity is the underlying layer only. Sets the surface capacity to 1.0, starts both layers full, and makes the total the underlying capacity plus 1.0 (237-240). | `AWCTOP` (P:31); `_get_awc_bot` (P:112); `ss`, `su` start (P:357-358) | `AWCTOP`, `awc_bottom` (W:17, 33); `ss`, `su` start (W:268-269) | 2 | G-3: the library's `awc` is the total, `awc = WCBOT + 1` |
| 280-283 | Sets a leap-year flag with the Julian rule; skips the months after `nendmo` in the last year. | none: PE is an input. The recursion stops at the last real month: `calculate`, `_real_months` (R:575-636) | `calculate` runs the months it is given (D:434) | 1 | Q-3 (leap rule); C1-2 (the stop at `nendmo`) |

### Water balance (289-410)

| `pdi.f` | What the block does | Python | Rust | Row | Status |
| --- | --- | --- | --- | --- | --- |
| 289 | Soil moisture at the start of the month: surface plus under. | P:363 | W:274 | 5 | same |
| 290 | Potential recharge: total capacity minus that moisture. | P:364 | W:275 | 4 | same |
| 294-315 | PE inside the program: Thornthwaite from the fitted soil-file terms `B`, `H` and `TLA`, zero at or below 32 °F, a separate form at or above 80 °F, daily to monthly with the Julian leap rule (311-312). | none; `eto_thornthwaite` (`eto.py`) is a separate function | none; `eto.rs` is separate | 1 | G-2 (PE is an input); Q-3 |
| 319-324 | Potential loss: PE if the surface layer covers it, else the under-layer share over the total capacity plus the surface moisture, capped at the start-of-month moisture. | `_calc_potential_loss` (P:123-141), called at P:367 | `potential_loss` (W:40-44), called at W:277 | 6 | same |
| 331-358 | Precipitation at least PE: ET equals PE, no loss; the surface layer recharges first, then the under layer, and the rest is runoff. | `_calc_recharge` (P:184-198, 214-220) | `recharge` (W:65-86) | 3 | same, with the evaluation order of 355 (C3-1) |
| 359-379 | PE above precipitation: the loss comes from the surface layer alone, or from both with the under-layer loss scaled by the total capacity and capped at the under-layer moisture. | `_calc_recharge` (P:201-212; under-layer loss at P:203) | `recharge` (W:89-99; at W:90) | 3 | same since #1664 (C1-3, the divisor of the under-layer loss) |
| 380-395 | Adds the month's terms to the calibration-year sums. `pdi.f` also sums temperature; the library does not need it. | P:375-384 | W:280-292 | 7 | same |
| 396-410 | Stores the month's arrays and carries both layers to the next month. | P:386-399 | W:294-305 | 3 | same |

### CAFEC coefficients, K and Z (437-531, 565-574)

| `pdi.f` | What the block does | Python | Rust | Row | Status |
| --- | --- | --- | --- | --- | --- |
| 441-449 | α: ET sum over PE sum; both zero gives 1, only the denominator zero gives 0. | `_calc_cafec_ratio` (P:225-247), applied at P:408 | none (Python only) | 7 | same |
| 453-461 | β: recharge sum over potential-recharge sum; same sentinels. | P:409 | none | 7 | same |
| 465-473 | γ: runoff sum over start-of-month-moisture sum; same sentinels. | P:410 | none | 7 | same |
| 477-481 | δ: loss sum over potential-loss sum; denominator zero gives 0 with no both-zero case. | P:411, with the both-zero value 0.0 | none | 7 | same |
| 488 | T ratio, from the calibration sums, with no zero guard. | `_calc_zindex_factors` (P:414-423) | none | 10 | same (neither guards it) |
| 492-502 | Turns the calibration sums into means. Only the printed output uses them. | not formed | not formed | none | not needed |
| 508-523 | Sums \|P − P̂\| over the calibration years. | `_calc_k_prime_and_dbar` (P:440-449) | `k_prime_and_dbar` (Z:158-166), `cafec` (Z:78-83) | 8, 9 | same |
| 524-529 | D̄ as that sum over the number of calibration years; K′ = 1.5 · log10((T ratio + 2.8) / D̄) + 0.5; SWTD accumulates D̄ · K′. | P:451-452 (D̄ and K′), P:474 (SWTD) | Z:168-174 | 10, 11 | same, with SWTD summed by `np.sum` (C3-1) |
| 530-531 | K = 17.67 · K′ / SWTD. | `_calc_kfactors` (P:464-475; K at P:475) | none (Python only) | 11 | same |
| 536-541 | Prints the coefficients. | none | none | none | output only |
| 565-574 | CAFEC precipitation, departure, and Z as K times the departure. | `_calc_cafec_zindex` (P:490-514), run for the whole record first by `_calc_raw_zindex` (P:517-529) | `raw_zindex` (Z:211-222) | 8, 9, 12 | same |

### The spell recursion (544-766)

| `pdi.f` | What the block does | Python | Rust | Row | Status |
| --- | --- | --- | --- | --- | --- |
| 544-550 | Zeroes V, PRO, X1, X2, X3; K8 and K8MAX start at 1. Nothing in the program clears the probability, X1, X2 and X3 arrays (declared at 132-133) for a new division: the reset list at the start of each division (252-270) omits them. | `_initialize_state` (R:150-189): `k8` counts the pending months from 0; there is no K8MAX; every array starts at zero | `Cell::new` (D:115-144) | none | same, except C2-1 (no stale K8MAX) and Q-2 (the carry across divisions) |
| 557-564 | Loops over years and months, records the month in the pending window, skips the months after `nendmo`. | `calculate` (R:631-633); `_advance_month` (R:501-502) | `advance_month` (D:337-339) | none | same; C1-2 for the stop |
| 575-585 | No abatement underway (probability exactly 100 or 0) and X3 within ±0.5: the spell has ended; sets PV, the month's probability and the month's X3 to 0, and goes on to the X1/X2 step. | `_advance_month` (R:511, 518, 540-543) | `advance_month` (D:344-350) | 14, 18 | same |
| 586-604 | Wet spell (X3 above 0.5): Z at or above 0.15 intensifies, else abatement 170. Drought (X3 below −0.5): Z at or below −0.15 intensifies, else abatement 180. | `_advance_month` (R:520-528, 544-546) | `advance_month` (D:351-366) | 17 | same, including a NaN X3 (no test holds) falling through to 170: Python R:529-531, 545 and Rust D:363-366 |
| 605-611 | Abatement underway: positive X3 goes to 170, else to 180. | `_advance_month` (R:533-536) | `advance_month` (D:367-371) | 18 | same, including the fall-through to 170 when X3 is NaN: both tests in `pdi.f` fail, and Python (R:535) and Rust (D:367-368) route it to 170 |
| 615-621 | 170, wet abatement: U = Z − 0.15; PV adds the smaller of V and 0; PV at or above 0 means the probability is back to 0 (go to 210); else Ze = −2.691 · X3 + 1.5. | `_statement_170` (R:464-482; Ze at R:480) | `statement_170` (D:323-334) | 16, 17 | same |
| 625-630 | 180, drought abatement: U = Z + 0.15; PV adds the larger of V and 0; PV at or below 0 goes to 210; else Ze = −2.691 · X3 − 1.5. | `_statement_180` (R:443-461; Ze at R:459) | `statement_180` (D:309-320) | 16, 17 | same |
| 638-651 | 190: Q is Ze if PRO is exactly 100, else Ze + V; PPR = (PV / Q) · 100 (645); at 100 or above (646) it is clamped and X3 goes to 0, else X3 takes its weighted carry. | `_statement_190` (R:421-440) | `statement_190` (D:287-306) | 18 | same |
| 658-672 | 200, X1: the weighted carry of X1 (0.897 and 1/3), floored at 0; at 1 or above with X3 zero it becomes X3, is cleared, and the pending months are assigned (case 1). | `_statement_200` (R:367-378) | `statement_200` (D:237-246) | 14 | same |
| 673-687 | X2: the weighted carry of X2, capped at 0; at −1 or below with X3 zero it becomes X3 and the pending months are assigned (case 2). In the month X1 establishes a spell this step is skipped, so that month's PX2 is left as the array held it. | R:380-389 | D:248-258 | 14 | same; C2-3 for the month X1 establishes |
| 688-705 | X3 still zero: if X1 is zero, X is X2 (case 2); if X2 is zero, X is X1 (case 1); assign. | R:391-399 | D:260-270 | 19 | same |
| 713-720 | Nothing determined: stop the program if a 41st pending month would be stored (K8 above 40); else store X1, X2, X3 in the window, X = X3, advance K8 (718) and set K8MAX to the new K8 (719). | R:407-416 (no limit) | D:275-282 | 19 | G-1 (the window is sized to the record) |
| 725-740 | 210, accept the stored X3 values: clears V, X1, X2, PPR; X3 takes its weighted carry; with nothing pending the PDSI, PHDI and PMDI are written, else assign (case 3). | `_statement_210` (R:342-358), `_assign` (R:300-327) | `statement_210` (D:214-226), `assign` (D:192-201) | 19, 20, 21 | same |
| 745-749 | 220: saves V, PRO, X1, X2, X3 for the next month. | `_statement_220` (R:330-339) | `statement_220` (D:204-211) | none | same |
| 754-766 | 240, end of record: sets the year to the last and the month to 12 (754-755); for the months from 1 to K8MAX − 1 (759) writes PDSI = X and PHDI = the stored X3, or X when that is zero (760-763), and takes each month's PMDI from the last year's month-12 PPR, X1, X2 and X3 (764-765). K8MAX is the value K8 took after the last store (719); it is not a count of the months pending now. | `_finish_up` (R:549-572) | `finish_up` (D:382-390) | 19, 22 | C2-1 (the stale K8MAX), C2-2 (the PMDI of the flushed months) |
| 770-787 | Writes the indices; goes to the next division. | none | none | none | not applicable |

### ASSIGN and CASE (792-899)

| `pdi.f` | What the block does | Python | Rust | Row | Status |
| --- | --- | --- | --- | --- | --- |
| 806-815 | Stores X in the window; with nothing pending, writes PDSI, PHDI (X when X3 is zero) and the PMDI, and returns. | `_assign` (R:306, 310-322) | `assign` (D:193-197) | 19-21 | same |
| 816-820 | Case 3: every pending X is the stored X3. | `_flush_spells` (R:273-281) | `flush` (D:179-182) | 19 | same |
| 821-835 | Cases 1 and 2: backtrack through the window, taking X1 or X2 until it is zero, then switching to the other. Exact comparisons with zero. | `_backtrack_assigned_values` (R:246-268) | `backtrack` (D:156-175) | 19 | same |
| 841-849 | Writes PDSI, PHDI and the PMDI for every pending month and the current one. | `_flush_spells` (R:285-297) via `_record_index_values` (R:223-243) | `flush` (D:186-188) via `record` (D:147-153) | 19-22 | same |
| 850-851 | Resets K8 to 1 and sets K8MAX, a variable local to ASSIGN, so the main program's K8MAX is never reset. | `_assign` (R:327) | `assign` (D:200) | 19 | C2-1 |
| 853-854 | Stops on an unexpected end of file; no statement leads to it. | none | none | none | unreachable |
| 875-880 | CASE, X3 zero: X1, unless \|X2\| is larger, then X2. A tie gives X1. | `_case` (R:212, 220) | `case` (D:65, 77) | 20, 22 | same since #1662 (C1-1) |
| 883-886 | CASE: a probability not strictly between 0 and 100 gives X3. | `_case` (R:216) | `case` (D:72-73) | 22 | same |
| 888-897 | CASE: the probability-weighted sum of X3 and X2 (X3 positive) or X1 (X3 negative). | `_case` (R:214-215) | `case` (D:66-71) | 22 | same |

### The REFIMPL-26 handoff, checked

The handoff note that scoped this study (a local file, not committed; written 2026-11-19 against library revision `46481c48`) made these statements about `pdi.f`. Each was checked against the pinned source and the library at `8962862d`.

- **`pdi.f` line numbers.** All hold except two. The soil row is read at 228 (227 is the `rewind`), and the finish-up loop is at 759, with the year and month set at 754-755 (the handoff gave about 756-766).
- **Divergence 1, the PMDI tie.** Confirmed: `pdi.f` 878-879 gives a tie to X1. Fixed by [#1662](https://github.com/monocongo/climate_indices/issues/1662); `_case` is now at R:204-220 and the Rust `case` at D:64-78.
- **Divergence 2, the final month's PMDI.** Confirmed at 754-766. The handoff called it a C2 question and noted that it is wrong for a record that ends before December. The study also found the stale K8MAX (850-851), which the handoff did not list. Decided in ADR-0030; fixed by #1666 and #1665.
- **Divergence 3, `awc` in UL.** Confirmed, and its limit is right: `WCTOT` equals the library's `awc` whenever `awc` is at least 1, so only `awc` below 1 differs. #1664 closed a difference at `awc == 0` (provenance D1, D9); for `awc` between 0 and 1 the denominators differ, the under layer starts empty and its loss stays zero. Fixed by [#1664](https://github.com/monocongo/climate_indices/issues/1664); UL is now at P:203 and W:90. No fixture division is below 1 (smallest 4.0).
- **Divergence 4, the K8 limit.** Confirmed at 713; the library sizes the window to the record (R:150-166, D:129-133). Kept as a design choice (G-1).
- **Divergence 5, precision.** Measured in [4.4](#44-the-two-pdif-builds-and-the-many-division-process).
- **Its suggested numerical pass** (feed `pdi.f`'s PE to `pdsi()`) is what the supplied-PE builds do. Its separate comparison of `eto_thornthwaite` with the `pdi.f` PE is not done here; it belongs to [#1634](https://github.com/monocongo/climate_indices/issues/1634).

## 4. Numeric results

The reference is the double-precision build, **run once per division** in a fresh process. All 344 divisions are compared, and the tolerance for "differs" is 1e-6, the protocol's *equivalent*. Differences are absolute. The numbers are in `fidelity.json`.

### 4.1 The library at `main` against `pdi.f`, stage by stage

The library is the Python backend at `8817318d`. "Months" counts months over 1e-6, over all 344 divisions.

| Stage | Largest difference | Months | | Stage | Largest difference | Months |
| --- | --- | --- | --- | --- | --- | --- |
| α | 6.4e-13 | 0 | | PL | 2.2e-12 | 0 |
| β | 6.6e-12 | 0 | | R | 2.6e-12 | 0 |
| γ | 5.1e-13 | 0 | | TL | 1.8e-12 | 0 |
| δ | 2.2e-12 | 0 | | ET | 1.8e-12 | 0 |
| T ratio | 5.9e-12 | 0 | | RO | 2.6e-12 | 0 |
| K′ | 5.5e-13 | 0 | | PR | 3.5e-12 | 0 |
| K | 6.1e-13 | 0 | | PRO | 3.5e-12 | 0 |
| departure `d` | 3.2e-11 | 0 | | Z | 4.2e-12 | 0 |
| **PDSI** | **3.42** | **177** | | **PMDI** | **5.54** | **858** |
| **PHDI** | **0.619** | **24** | | | | |

No stage has a mask mismatch (a month that is NaN on one side only). The three indices are the only stages that differ, and section 4.3 attributes all of those months.

### 4.2 The indices at each revision

The library at five revisions against the same `pdi.f` run. Each step is one merged PR, checked with `git log --first-parent`: R0 is the merge of #1684 (the #1664 fix); R1 is #1685 (#1665); R2 is #1688 (#1662); R3 is #1686 (#1666). `main` also contains the later changes to the Palmer files: #1691 (#1663), #1712 (the missing-month handling of `pdsi()`) and #1760 (the type checker).

| Revision | Commit | PDSI months (divisions) | PHDI months (divisions) | PMDI months (divisions) | Z months |
| --- | --- | --- | --- | --- | --- |
| R0, before #1665 | `394c23fa` | 0 | 0 | 0 | 0 |
| R1, after #1665 | `0f37cefa` | 177 (51) | 24 (14) | 252 (80) | 0 |
| R2, after #1662 | `0fb9c78a` | 177 (51) | 24 (14) | 252 (80) | 0 |
| R3, after #1666 | `4aadaa0a` | 177 (51) | 24 (14) | 858 (262) | 0 |
| `main` | `8817318d` | 177 (51) | 24 (14) | 858 (262) | 0 |

At R0 the largest difference is 3.3e-12 in PDSI and PHDI and 5.5e-12 in PMDI. The library output changes between R0 and `main` in exactly the 177, 24 and 858 months above (largest change 3.42, 0.619 and 5.54), and in none of the first 1,512 months of any division. Z does not change. Comparing each revision's output with the one before it (`stepwise_change_between_revisions` in `fidelity.json`): #1665 changes 177 PDSI, 24 PHDI and 252 PMDI months, by up to 3.42, 0.619 and 5.54; #1662 changes no month of any index; #1666 changes the 606 PMDI months, by up to 4.34, and no PDSI or PHDI month; the later changes change none.

### 4.3 Attribution of every differing month

A differing month at `main` is assigned to the step where its unbroken run of differences began; a run that reaches R0 never matched and would be *unattributed*. The code is `attribute` in `fidelity.py`, with a test on synthetic arrays (`tests/test_pdi_f_fidelity_study.py`).

| Index | Differing months at `main` | #1665 | #1662 | #1666 | later changes | unattributed |
| --- | --- | --- | --- | --- | --- | --- |
| PDSI | 177 in 51 divisions | 177 | 0 | 0 | 0 | 0 |
| PHDI | 24 in 14 divisions | 24 | 0 | 0 | 0 | 0 |
| PMDI | 858 in 262 divisions | 252 | 0 | 606 | 0 | 0 |

Every attributed month is in 2021 or 2022: 168 of the 177 PDSI months and 593 of the 606 #1666 months are in 2022. REFIMPL-31 matched #1665 and #1666 only by the counts (177, 24 and 858) and the two-year window. Its [monthly counts](palmer-comparison-prereg.md#amendments) now show when the differences occurred, but not in which divisions. `fidelity.json` lists each month as `[division, year, month]`.

### 4.4 The two `pdi.f` builds and the many-division process

**Single against double precision, one process per division.** Largest differences over all divisions and months:

| Quantity | Largest difference | Months over 1e-6 | Months over 0.005 |
| --- | --- | --- | --- |
| water balance (PRO, PL, PR, R, TL, ET, RO) | 3.5e-6 (RO) | up to 308 (RO) | not counted |
| α, γ, δ, K′, K | 7.6e-7 | 0 | not counted |
| β | 3.9e-5 | 10 | not counted |
| departure `d` | 2.3e-5 | 32,525 | not counted |
| T ratio | 8.0e-6 | 31 | not counted |
| Z | 2.8e-5 (division 0702) | 52,519 | 0 |
| PDSI | 1.09 (division 0907) | 37,516 | 14 |
| PHDI | 1.09 (division 0907) | 48,928 | 14 |
| PMDI | 0.44 (division 0907) | 77,752 | 13 |

The median over divisions of the largest PDSI difference is 1.9e-6. All 14 PDSI months over 0.005 are in division 0907, from 1915-05 to 1916-06, and they are consecutive (`fidelity.json` records the first and last month and that nothing lies between them). There Z differs by 1.2e-6 at the first of them (2.6e-6 at most in the division), and the largest PDSI difference, 1.09, is in that episode.

**Where the 1.09 comes from.** Run on each build's own Z series, the library's recursion reproduces that build's PDSI to within 1.3e-12 (double precision) and within 4.0e-6 (single precision, median 7.7e-8) in every one of the first 1,512 months, with no month over 0.005. In the last 24 months the double-precision run differs in 177 months in 51 divisions, the counts of section 4.3. So the recursion's arithmetic in single precision does not move a branch, and the PDSI difference between the two builds is the recursion's response to the difference in their Z series (at most 2.6e-6 in this division). A response of 1.09 to a perturbation of that size needs a discontinuity. Stepping the library's recursion on the two Z series of division 0907 (`first_spell_state_difference` in `fidelity.json`) finds it: 1915-05 is the first month where the spell state the two carry forward differs, and PDSI is within 0.005 in every earlier month. Going into 1915-05 a drought is in force (probability 100, X3 = −1.2195, implied by that month's X3); in 1915-05 Z is +1.63, so the drought starts to abate (statement 180) and `pdi.f` tests whether it has ended: PV = Z + 0.15 against Ze = −2.691 · X3 − 1.5, and PPR = (PV / Q) · 100 at or above 100 (625-630, 638-646). In double precision PV = 1.7816582 and Ze = 1.7816588, so PPR = 99.99997%, the test at 646 fails, the drought continues (X3 = −0.5500) and the month is held pending. In single precision PV = 1.7816594 and Ze = 1.7816584, so PPR = 100.00006%: the drought ends, X3 is 0, and the month takes X1 = Z/3 = +0.5439 (the PDSI at 1915-05 is −0.5500 in the double-precision output and +0.5439 in the single-precision output; those two values are read from `fort.22` of the 344-division runs, whose division-0907 maximum (1.0939) and 14-month count equal the per-process ones, and are not in `fidelity.json`; the double-precision value also equals the stored `x3`). PV, Ze and PPR are the library's recursion computed in double precision from each build's printed Z; `pdi.f` does not write PPR, so the single build's own PPR is not recorded, but its X3 becoming 0 confirms the outcome. The builds then carry different states, and their PDSI series are within 0.005 again from 1916-07. PPR is within 3.3e-7 of 100 (relative) in one build and 5.6e-7 past it in the other, which a Z difference of 1.2e-6 is enough to move. This answers the question REFIMPL-31 left open (ledger P31-P). The 1.09 is not the many-division carry-over, since it is the same in one-process-per-division runs, and the bound of 2.8e-5 is a bound on Z, not on the indices. The single-precision build here reads the fixture's PE; precision in `pdi.f`'s own PE computation is not bounded by any of this.

**One process for 344 divisions against one process per division**, double precision:

| Index | Months over 1e-6 | Months over 0.005 | Divisions | Largest difference |
| --- | --- | --- | --- | --- |
| Z | 0 | 0 | 0 | 0 |
| PDSI | 11,491 | 10,422 | 307 | 3.86 (4509) |
| PHDI | 12,313 | 10,930 | 305 | 3.55 (4106) |
| PMDI | 15,332 | 13,716 | 331 | 1.70 (2702) |

Z is identical, so the water balance is unaffected; the difference is in the recursion. Against this single process the library differs by 11,667 PDSI, 12,337 PHDI and 16,178 PMDI months (up to 3.86, 3.55 and 5.54), which are the REFIMPL-31 figures for H2a.

**The cause, isolated (REFIMPL-48, run 2026-12-19 at `5a1e69d0`).** In the month X1 establishes a spell, the branch at 660-670 jumps to 220 and does not reach the assignment of `PX2(j,m)` at 673. Statement 748 then copies that element into X2 for the next month. `PX2` is not in the list that is reset for each division (252-270), so the element still holds what the previous division left there for the same year and month. `isolate.py` builds variants of the instrumented program that differ from it by the inserted statements alone. It runs each on all 344 divisions in one process and compares it with the unmodified build run one process per division. Months that differ by more than 1e-6:

| Build, 344 divisions in one process | PDSI | PHDI | PMDI |
| --- | --- | --- | --- |
| Unmodified (the table above) | 11,491 | 12,313 | 15,332 |
| `px2(j,m)=0.` added to the reset list, after 269 | 0 | 0 | 0 |
| `ppr`, `px1` and `px3` cleared there, and `px2` left | 11,491 | 12,313 | 15,332 |
| `PX2(j,m) = 0.` added to the establishing branch, after 666 | 0 | 0 | 0 |

Z is identical in every row, and in the two rows of zeros the indices are identical too, to the 12 decimals printed. A trace build, which adds only two write statements (one of them in a loop over the years), recorded each `PX2(j,m)` that the branch left unassigned, and the whole array as each division left it. There were 20,859 such reads. The 63 of the first division, which has no predecessor, are zero. Each of the other 20,796 equals what the previous division left in that element, and 4,056 of them are nonzero. The trace build's four index files are byte-identical to the unmodified build's.

A division's output therefore depends on which division ran before it. The unmodified build, run on the 344 divisions in reverse order, differs from its own forward run in 19,050 PDSI months (336 divisions, up to 3.86), 20,231 PHDI months (335, 3.55) and 25,481 PMDI months (343, 1.70), with Z identical.

**The program as published.** The same comparison with `run.sh published` (single precision, the program's own PE, two decimals): one process against one process per division differs in 10,493 PDSI months (306 divisions, up to 3.86), 10,999 PHDI months and 13,819 PMDI months, with Z identical. Of the PDSI months, 2,648 change Palmer class. In those 10,493 months, 88.1% of per-division values and 26.5% of one-process values are within 0.05 of the stored nClimDiv fixture. Division 4509, September 1934, is an example: -3.85 in one process, 0.01 alone, 0.01 in nClimDiv.

**The 0.05 boundary.** To reproduce the issue, `isolate.py` compares the parsed output with the `float32` fixture, not the printed decimals. For example, in July 1978 division 0103 had -0.69 in one process and -0.64 in nClimDiv. The stored difference is 0.0500000143, just outside the cutoff. A separate check at published precision rounds each value to integer hundredths (`np.rint(100 * value)`) before comparing the absolute difference with 5. This includes 181 more per-division months and 244 more one-process months. The shares become 9,424/10,493 (89.8%) and 3,027/10,493 (28.8%), respectively. These counts and the July 1978 example come from a check made during review, outside `isolate.py`; `isolation.json` does not hold them and the check's code is not in the repository. The check does not replace the comparison in `isolation.json`.

**Three rules for X2 in the establishing month.** Three variants assign `PX2(j,m)` after 666: zero (the library's rule), the update of any other month (`AMIN1(.897 * X2 + Z(j,m)/3., 0.)`, the default of the Wells C++), and the previous month's X2 unchanged (the Wells C++ with its `-b` flag). Each ran on the 344 divisions in one process, in double precision. PDSI months that differ by more than 0.005:

| Rules compared | Months | Largest difference | Within 0.05 of nClimDiv | Nearer nClimDiv |
| --- | --- | --- | --- | --- |
| Zero against updated | 201 | 0.11 | 81.6% against 65.7% | 114 against 87 |
| Zero against kept | 15,468 | 4.57 | 89.1% against 23.8% | 13,536 against 1,932 |
| Updated against kept | 15,487 | 4.57 | 88.8% against 23.9% | 13,542 against 1,945 |

No month has a value under one rule and not under another. nClimDiv does not look like the output of a program that keeps last month's X2. Between zero and updating it favours zero, but in 201 months only and by a small margin. This is evidence about nClimDiv, not about what Palmer (1965) intended.

**Against the earlier run.** Issue [#1942](https://github.com/monocongo/climate_indices/issues/1942) reports these figures from GNU Fortran 13.3.0 on Linux. `isolate.py` holds them as `EXPECTED`, committed in `a31a6725` before the script first ran on all 344 divisions and not changed since, with one check of its own (that the trace build leaves the output unchanged). The script first ran at `a31a6725`; that run's file is in the history at `c7e3aa85`. A review before the pull request then tightened what the script refuses and added the count of months that have a value under one rule only. The stored results are from the rerun at `5a1e69d0`, in which every number of the first run is unchanged. `isolation.json` gives each expected value beside the observed one: 65 of 66 reproduce. The exception is the class-change count, 2,648 here against 2,649. The protocol's rule puts a value on a class boundary in the class below; under the opposite rule the count is 2,643. The earlier run's script was not kept, so its rule is not known and the difference is unexplained.

### 4.5 Two divisions in both orders (post hoc, 2027-01-01)

**Question.** Section 4.4 runs all 344 divisions. Can two divisions alone show that the order changes the output, with the month, the value read and the division that wrote it? This check is for [#2050](https://github.com/monocongo/climate_indices/issues/2050). It was chosen after the results of 4.4 were read, so it is post hoc.

**The pair.** A rule chose it, not a search. In the run of all 344 divisions, the largest PDSI difference between `pdi.f` as published and `pdi.f` with `PX2` cleared for each division is in division 4509, September 1934: −3.85 and 0.01. That episode starts from a value that division 4508 wrote, so the pair is 4508 and 4509. Here "as published" means the program's own statements, in the double-precision build that reads the fixture's PE.

**Result.** In each order the first division does not change when `PX2` is cleared, and the second one does. A month counts when the two builds differ by more than 1e-6, the limit of 4.4:

| Order | Division that changes | PDSI months | Largest PDSI difference | First and last PDSI month | PDSI months in another class | PHDI months | PMDI months |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4508, 4509 | 4509 | 53 | 3.86 | 1909-03, 1968-04 | 13 | 62 | 68 |
| 4509, 4508 | 4508 | 21 | 0.44 | 1910-03, 1963-03 | 7 | 20 | 33 |

Every PDSI and PHDI month in the table also differs by more than 0.005, a limit added for this check. For PMDI, 32 of the 33 months of division 4508 do. The PDSI months fall in six episodes. Each starts in the month after `pdi.f` reads an element of `PX2` that it did not assign for that division:

| Order | Episode | Read in | Value read | Written by |
| --- | --- | --- | --- | --- |
| 4508, 4509 | 1909-03 to 1909-04 | 1909-02 | −0.1449 | 4508 |
| 4508, 4509 | 1934-02 to 1937-01 | 1934-01 | −0.3173 | 4508 |
| 4508, 4509 | 1967-02 to 1968-04 | 1967-01 | −0.1147 | 4508 |
| 4509, 4508 | 1910-03 to 1911-04 | 1910-02 | −0.4892 | 4509 |
| 4509, 4508 | 1962-06 to 1962-07 | 1962-05 | −0.2731 | 4509 |
| 4509, 4508 | 1962-11 to 1963-03 | 1962-10 | −0.1266 | 4509 |

With `PX2` cleared, both orders give each division the values of a process of its own, for PDSI, PHDI and PMDI. In this build the elements that no division has written are zero, so the first division reads zeros. Another compiler or other flags could start storage with other values.

**How far back a value comes from.** Section 4.4 found that each read after the first division holds what the previous division left in that element. That division need not have written it. If it established a wet spell in the same month, it left the element as it was. Of the 20,859 unassigned reads in the run of all divisions, 14,489 were written by the division just before, 6,247 by one further back (up to 12 divisions), and 123 by none. The 123 are zero in this build. Of the 4,056 nonzero values, 2,904 were written one division back and 1,152 further back (up to 9).

**Arrays.** The runs were rebuilt at `v3.4.1` on Linux x86-64, and they do not reproduce the stored digest of the comparison. The maintainer accepted them on 2027-01-01, under limits set after that. See [the comparison report](palmer-comparison.md#post-hoc-checks-on-the-v341-arrays-2027-01-01). The run of all divisions gives the stored counts of `isolation-v3.4.1.json`: 11,491 PDSI months, 20,859 unassigned reads and 4,056 nonzero.

Result: `intercomparison/studies/refimpl-46-pdi-fidelity/results/order-pair-v3.4.1.json`, with both series for every month that changes. It was written at `40171b0c`. Code: `order_pair.py`, which needs the `gfortran` that built the runs. `$WORK` is the work directory of the [v3.4.1 command sheet](reproducibility.md#all-palmer-studies-at-one-release-tag), and `$OUT` is an absolute path outside the checkout. The tag does not have the script, so run it from a later revision (`git switch main` and `uv sync --locked`):

```bash
uv run python intercomparison/studies/refimpl-46-pdi-fidelity/order_pair.py --work "$WORK" --results "$OUT"
```

## 5. Classification

| ID | Class | What | Evidence |
| --- | --- | --- | --- |
| C1-1 | C1, fixed | A PMDI tie went to X2 | [#1662](https://github.com/monocongo/climate_indices/issues/1662), PR #1688. `pdi.f` 875-880 gives a tie to X1. Changes no month of the library's output (R1 to R2 in 4.2: 0 months in every index), so no fixture month's output depends on the tie rule. |
| C1-2 | C1, fixed | A record that ends before December ran through the NaN padding | [#1663](https://github.com/monocongo/climate_indices/issues/1663), PR #1691. `pdi.f` stops at `nendmo` (283, 562). Cannot move the fixture, whose records all end in December; not exercised. |
| C1-3 | C1, fixed | The under-layer loss divided by `awc`, not by the total capacity | [#1664](https://github.com/monocongo/climate_indices/issues/1664), PR #1684. `pdi.f` 372. R0 includes it and matches. The smallest fixture AWC is 4.0, so the two forms differ only for `awc` below 1 and are not exercised. |
| C2-1 | C2, changed | The stale `K8MAX` (the K8 left by the last store, 719) re-flushed months a closed spell had resolved | [#1665](https://github.com/monocongo/climate_indices/issues/1665), PR #1685, [ADR-0030](../../adr/0030-palmer-end-of-record-flush.md) decision 1. 177 PDSI, 24 PHDI, 252 PMDI months (4.3). |
| C2-2 | C2, changed | The months pending at the end of the record took the final month's PMDI | [#1666](https://github.com/monocongo/climate_indices/issues/1666), PR #1686, ADR-0030 decision 2. 606 PMDI months (4.3). |
| C2-3 | C2, kept | X2 is not updated in the month X1 establishes a spell (`pdi.f` 658-687) | The library restarts from zero. At R0 it matches `pdi.f` run per division in every month, which is consistent with the unassigned element starting at zero in a one-division process. Kept on the outcome recorded on #1661, which says this matches nClimDiv better than updating X2. Ledger P31-S's figures (the library within 0.05 of nClimDiv in 87.5% of the months where it differs from the single-process `pdi.f`, against 30.5% for `pdi.f`) compare the library with the many-division run, so they show that restarting X2 beats a carried-over value, not that it beats updating X2; they are not support for this choice. Neither was re-measured here. REFIMPL-48 measured both (4.4). Against a carried-over value: where the published-precision program differs between one process and one process per division, the per-division value is within 0.05 of the stored nClimDiv fixture in 88.1% of the months and the one-process value in 26.5%. Against updating X2: in the 201 months where the PDSI of the two rules differs by more than 0.005, the PDSI from restarting at zero is within 0.05 of the nClimDiv PDSI in 81.6% and the PDSI from updating in 65.7%. That is weak support for zero over updating, and it comes from nClimDiv, not from Palmer (1965). |
| C3-1 | C3, precision | The published `pdi.f` uses default REAL, and the library evaluates three expressions in another order | 4.4: Z within 2.8e-5, β within 3.9e-5, one 14-month PDSI episode up to 1.09, from the test at 646 in 1915-05, where PPR is within 6e-7 (relative) of 100 in both builds. The three evaluation differences: (a) `pdi.f` 355 computes `(SS + P) − PE`; the library computes `ss + (p − pet)` (P:194, W:80). (b) `pdi.f` accumulates SWTD in sequence (524-529); the library uses `np.sum` (pairwise, on a transposed contiguous copy, P:470-474). (c) The library forms .897, the divisor 3, 2.691 and 1.5 from the duration factors m and b (`b / (m + b)`, R:94-107, 352, 367, 381, 433; `-b · x3 ∓ 0.5 · (m + b)`, R:459, 480), where `pdi.f` has literals (650, 658, 673, 729; 620, 630). The duration-factor overrides in `pdsi()` are outside this map. At R0 no month differs by more than 3.3e-12 in PDSI and PHDI or 5.6e-12 in PMDI. Document; do not change. |
| G-1 | Design | `pdi.f` stops when a 41st pending month would be stored; the library sizes the window to the record | `_initialize_state` (R:150-157). No `pdi.f` run stopped on the 344 divisions, so none had more than 40 months pending. |
| G-2 | Design | The library takes PE as an input; `pdi.f` computes it | Both builds here read the fixture's PE, so PE is not compared. [#1634](https://github.com/monocongo/climate_indices/issues/1634) owns the PE method. |
| G-3 | Design | The library's `awc` is the total; `pdi.f` reads the underlying layer | `tests/fixture/palmer_awc.json` equals the soil file's value plus 1.0 for all 344 divisions, within 1e-3 (`prep.py` checks this on every run). Provenance D1. |
| Q-1 | `pdi.f` only | The first 58 rows of `soilcnst.asc` are another series whose ids collide with division ids | Applying the program's read rule (the first row whose blank-stripped id matches, as `prep.py` does) to the full file gives the wrong row for one division, 1010: it reads row 49, whose id `101 0` has underlying capacity 5.0 (total 6.0), in place of its own row (total 7.0). The recipe drops rows 1-58. |
| Q-2 | `pdi.f` only | The probability, X1, X2 and X3 arrays are never cleared for a new division, and PX2 is left unassigned in the month X1 establishes a spell | Measured: in one process, 11,491 PDSI months in 307 divisions differ from a one-division run, with Z identical (4.4). The source shows how (132-133, the per-division reset list at 252-270 that omits these arrays, 544-550, 658-687), and REFIMPL-31 found that a build with signalling-NaN initialization stops at that read (ledger P31-S). Isolated by REFIMPL-48 (4.4, ledger P48-X): with `PX2` cleared for each division no month differs; with the other three arrays cleared and `PX2` left, the counts do not change; and each of the 20,796 unassigned reads after the first division holds what the previous division left in that element (the first division's 63 reads are zero). |
| Q-3 | `pdi.f` only | The leap flag uses the Julian rule | `pdi.f` 280 gives 1 for 1900, so February 1900 has 29 days in the PE it computes (311-312). The library takes PE as input and has no leap rule; the committed PE fixtures inherit it (provenance row 1). |
| Q-4 | `pdi.f` only | Two input checks do not do what they say. Read from the source; not run, since the fixture has no missing month and 344 clean divisions | The synchronization checks (179, 200, 202) stop only when both the year and the id differ, not when either does. Filling a missing temperature (216) runs on into the stop at 217. |

C1 and C3 need no maintainer decision. C2 is decided: the maintainer chose C2-1 and C2-2 on 2026-11-19 (ADR-0030), and C2-3 stays (the outcome recorded on #1661).

## 6. Reproduce

Needs `uv`, `curl`, `shasum` and `gfortran`, and network access (`run.sh` downloads `pdi.f`; `uv` resolves its environment), and a clean checkout at `8817318d` or a descendant. `run.sh` fetches `pdi.f` and stops if its SHA-256 differs. The comparison refuses a checkout with uncommitted files, and it refuses a pdi.f run made at another commit or whose soil files are not the ones its `soilcnst.asc` gives, a library run made from another commit or tree state, that read modified fixtures, or whose imported package is not the one its label names, and an executable that is not the one its run's provenance records. It checks these before it runs `pdi.f`, and it writes nothing if the checkout or its fixtures change during the run.

```bash
git checkout --detach 8817318da0e90b2e174a79e0e7db1c6dcc7ca2ca
mkdir -p intercomparison/studies/refimpl-46-pdi-fidelity/work/library
bash docs/research/reference-papers/containers/palmer-ncei-pdi/run.sh . intercomparison/studies/refimpl-46-pdi-fidelity/work/pdi_f-supplied-dp supplied-dp
bash docs/research/reference-papers/containers/palmer-ncei-pdi/run.sh . intercomparison/studies/refimpl-46-pdi-fidelity/work/pdi_f-supplied-sp supplied-sp
for pair in R0:394c23fa R1:0f37cefa R2:0fb9c78a R3:4aadaa0a; do label=${pair%%:*}; commit=${pair##*:}; mkdir -p intercomparison/studies/refimpl-46-pdi-fidelity/work/src/$label; git archive $commit src | tar -x -C intercomparison/studies/refimpl-46-pdi-fidelity/work/src/$label; PYTHONPATH=intercomparison/studies/refimpl-46-pdi-fidelity/work/src/$label/src uv run python intercomparison/studies/refimpl-46-pdi-fidelity/fidelity.py library intercomparison/studies/refimpl-46-pdi-fidelity/work/library/$label.npz --revision $(git rev-parse $commit); done
uv run python intercomparison/studies/refimpl-46-pdi-fidelity/fidelity.py library intercomparison/studies/refimpl-46-pdi-fidelity/work/library/main.npz --revision $(git rev-parse HEAD) --stages
uv run python intercomparison/studies/refimpl-46-pdi-fidelity/fidelity.py compare --work intercomparison/studies/refimpl-46-pdi-fidelity/work
```

The `work/` directory is gitignored. The earlier revisions are run on the Python backend from their extracted `src/` (no `-I`, so `PYTHONPATH` is read); the extracted trees have no compiled extension. `fidelity.json` records the SHA-256 of each tree's Python source (names and contents, not bytecode caches), so a repeat extraction of the same commit gives the same digest (`fidelity.py` pins the four digests of R0-R3 as `SOURCE_SHA256`, and `compare` refuses a tree that does not match), and of both executables; the double-precision executable has the digest that REFIMPL-31 recorded (`ea7e6958...`), so it is the same program on this toolchain (the digest depends on GCC 16.2.0 on arm64 and will differ elsewhere). It records the harness commit and cleanliness, the compiler and its flags, and every number quoted here, but not the interpreter, NumPy or platform versions of the run line above.

The isolation of 4.4 (REFIMPL-48) needs the same tools and a clean checkout at `5a1e69d0` or a descendant. `isolate.py` refuses what `compare` refuses, and also a `pdi.f` run that was built by another compiler than the `gfortran` on the path, or whose `upstream/pdi.f` is not the file it recorded. It stops if the trace build's index files are not the run's, since that build adds writes only. Leave `PALMER_DIVISIONS` unset. The script refuses a subset of the divisions.

The commands below reproduce the historical run. To use the additional checks from review, skip the checkout step and run all three commands at the current revision. The script checks the SHA-256 of the instrumented `pdi_patched.f` before building any variant. It reruns each original `pdi` on its own `fort.10`, `fort.11` and `fort.14` and requires byte-identical `fort.21`–`fort.24` files. Both per-division comparisons now use the same input rows as their one-process runs.

```bash
git checkout --detach 5a1e69d03c903c4cbed497ab6dae42d1532c4df8
bash docs/research/reference-papers/containers/palmer-ncei-pdi/run.sh . intercomparison/studies/refimpl-46-pdi-fidelity/work/pdi_f-supplied-dp supplied-dp
bash docs/research/reference-papers/containers/palmer-ncei-pdi/run.sh . intercomparison/studies/refimpl-46-pdi-fidelity/work/pdi_f-published published
uv run python intercomparison/studies/refimpl-46-pdi-fidelity/isolate.py --work intercomparison/studies/refimpl-46-pdi-fidelity/work
```

It writes `results/isolation.json` and prints how many of the expected values reproduced. Each variant is the run's own `pdi_patched.f` with statements inserted after a numbered line of the fetched `pdi.f`; the line's text is read from the fetched file at run time, so no line of `pdi.f` is in the repository, and the variant sources and executables stay in `work/isolation/`. `isolation.json` records the harness commit and cleanliness, the platform, the digests of `pdi.f`, the soil file and every executable, the compiler and its flags, the statements each variant adds, and every number that 4.4 quotes from this run except those of the published-precision check in the 0.05 paragraph.

### Rerun on v3.4.1, 2026-12-26

Both scripts were run again at the release tag `v3.4.1` (`e27bcd9a876d152bc6275bd92c6f976d0b40edc4`), with a clean tree, on macOS 27.3.1 arm64 with GNU Fortran 16.2.0. No count, difference or attribution changed.

- `fidelity.json`: six of 3,677 values differ. They are the commit (twice), the source digest of the current library, the digests of the two executables, and `double_is_the_refimpl31_executable`, which is now false because it compares the double-precision executable with the one in the original `inputs.json` of REFIMPL-31. The executable is the one in the rerun's `inputs-v3.4.1.json`.
- `isolation.json`: 12 of 506 values differ. They are the commit, the platform and the digests of ten executables. Again 65 of the 66 expected values reproduce, and the exception is the same 2,648 against 2,649.

The executables have new digests although the compiler version is the same. The reason was not traced. The new records are `fidelity-v3.4.1.json` and `isolation-v3.4.1.json`, beside the originals. The commands are in the [command sheet](reproducibility.md#all-palmer-studies-at-one-release-tag).

## 7. What this does not show

- **One compiler and one platform for the month-by-month comparison.** GNU Fortran 16.2.0 at `-O0` on macOS arm64. REFIMPL-31 saw `-O2` change the PDSI output of the many-division process in a scratch build (ledger P31-S). REFIMPL-48 built the same source with `-O2` in place of `-O0`: no month differs from the `-O0` output by more than 1e-6, and the largest difference is 1.0e-12, the last printed decimal, in Z as in the indices. The same holds for the build that clears `PX2`, so the optimization level changes the last printed decimal and not the carry-over. The scratch build was not stored, so how large the change seen then was is not known. The carry-over counts of 4.4 were also reported from GNU Fortran 13.3.0 on Linux (issue [#1942](https://github.com/monocongo/climate_indices/issues/1942)); that run's script and outputs are not in the repository.
- **The public `pdi.f` is not NCEI's operational copy.** drought.gov says so. Whether NCEI's operational run has the cross-division dependence of Q-2, or the flush behaviour that C2-1 and C2-2 departed from, is not known; it is the question of [#1608](https://github.com/monocongo/climate_indices/issues/1608) and [#1803](https://github.com/monocongo/climate_indices/issues/1803). For Q-2 there is indirect evidence that it does not: where the published-precision program differs between one process and one process per division, the stored nClimDiv fixture is within 0.05 of the per-division value in 88.1% of the months and of the one-process value in 26.5% (4.4). That is agreement with a product, not a reading of the operational code. *Added 2026-12-24 ([`palmer-matched-inputs.md`](palmer-matched-inputs.md)): on NCEI's current inputs the product has the per-division value in all 10,488 months where the two configurations of `pdi.f` differ, and the one-process value in none. For the flush, NCEI's later program `pdi_v2.f90` and the product's PDSI keep C2-1, the rewriting of resolved months, and follow the library on C2-2, the PMDI of each pending month. NCEI has not said which program it runs.*
- **The isolation of 4.4 is exploratory and post hoc.** REFIMPL-48 ran after the results of this report were read, with expected values taken from an earlier run. It shows the cause of the cross-division difference. It does not show that zero is what Palmer (1965) intended for X2 in the establishing month, which Palmer's text leaves open (ledger P46-K).
- **The fixture is complete and ends in December.** 344 divisions of 128 full years, with no missing month. The paths that C1-2 (a record ending before December), the missing-data rules, Q-4 and `awc` below 1 concern are not exercised by this comparison.
- **PE is not compared.** Both builds take the fixture's PE, so `eto_thornthwaite` against `pdi.f`'s internal PE is open ([#1634](https://github.com/monocongo/climate_indices/issues/1634)), and the single-precision bounds of 4.4 exclude the precision of `pdi.f`'s own PE computation.
- **Rust was not run here.** REFIMPL-31 found Rust and Python identical on this platform for `pdsi()` (H1b, H2c). This comparison used the Python backend.
- **The issue's pre-fix 1.2e-14 is not reproduced.** The outcome on [#1661](https://github.com/monocongo/climate_indices/issues/1661) reports agreement within 1.2e-14 before the fixes. This run measured the same pre-fix state (R0) at 3.3e-12 in PDSI and PHDI, 5.5e-12 in PMDI and 4.2e-12 in Z, and did not try to reconcile the two. Both builds here read and write 12-decimal text (`instrument.py`), which limits agreement to about 1e-12; whether that is the whole difference was not tested. Both figures are far below the 1e-6 tolerance.
- **Attribution is by revision.** A month is credited to the PR after which its unbroken run of differences, ending at `main`, began. The stepwise comparison in 4.2 shows how much each PR changed the library's output; neither it nor the attribution separates two effects inside one PR.

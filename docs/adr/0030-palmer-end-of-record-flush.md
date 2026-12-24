# The Palmer end-of-record flush touches only months still pending

## Status

Accepted. The maintainer made decisions 1 and 2 on 2026-11-19 after
[REFIMPL-46 (#1661)](https://github.com/monocongo/climate_indices/issues/1661) compared the
standard Palmer path with NCEI `pdi.f`. The maintainer recorded decision 3 in
[#1689](https://github.com/monocongo/climate_indices/pull/1689) and linked it from
[the tracking issue](https://github.com/monocongo/climate_indices/issues/1663#issuecomment-7091623769).
This update addresses [#1678](https://github.com/monocongo/climate_indices/issues/1678).
[#1665](https://github.com/monocongo/climate_indices/issues/1665) implemented decision 1.
[#1666](https://github.com/monocongo/climate_indices/issues/1666) implemented decision 2.
[#1663](https://github.com/monocongo/climate_indices/issues/1663) implemented decision 3.

## Context

When a record ends, a Palmer spell may still be open: some months have a provisional index
and no resolved one. `pdi.f` flushes those months at label 240 (lines 754-766). Both the
Python recursion (`_palmer_pdi._finish_up`) and the Rust kernel (`palmer_pdi::finish_up`)
reproduced that flush statement by statement, and the REFIMPL-46 comparison found two places
where it departs from the literature and from its own evident intent. These are Category C2
in that study's classification: `pdi.f` differs from the literature, so the maintainer
decides. A third defect, the padding below, is Category C1: the library differs from `pdi.f`,
and `pdi.f` agrees with the literature. All three are corrections to intended behaviour, not a
new algorithm or a new default. Palmer (1965) is the reference for PDSI. For PMDI, the study
used the NCEI readme and Heim (2002). The NCEI readme cites Heddinghaus and Sabol (1991),
whose paper the study did not review.

1. **A stale high-water mark.** `pdi.f` means to reset `k8max` when a spell resolves
   (ASSIGN, lines 850-851). `k8max` is neither an argument of ASSIGN nor in COMMON, so
   line 851 assigns a local variable, and the main program's `k8max` keeps the length of the
   last deferral run. The end-of-record flush then rewrites those slots again, although their
   spell had already resolved. Their PDSI and PHDI return to the provisional value from when
   the month was deferred, and their PMDI becomes the final month's. On division 0101 ending
   December 2002, the PMDI of February to November 2002 (-0.88 to 1.57) became 1.78. Across
   3,680 December record endings (every third division, end years 1991-2022), the stale flush
   changed 1,905 PDSI months (up to 9.55), 137 PHDI months (up to 0.94) and 3,517 PMDI months
   (up to 9.49).
2. **The final month's PMDI.** Months still pending at the end of the record get PDSI = X3
   and PHDI = X3, which is the right provisional value, but their PMDI is the final month's
   (`pdi.f` calls `CASE` for each pending slot with the same December state). PMDI is defined
   per month as a probability-weighted value of that month's terms (NCEI `divisional-readme.txt`
   item 4; Heim 2002, p. 1156). `pdi.f` itself computes it per month elsewhere (ASSIGN,
   lines 846-848; statement 210).
3. **NaN padding drives the recursion.** For a record that does not end in December,
   `palmer.py` pads the final year with NaN and the spell recursion runs through the padded
   months (`_palmer_pdi.calculate`; Rust `palmer_pdi.rs`, whose contract says "NaN Z still
   advances the recursion"). A NaN Z can cause transitions through statements 170, 190 and 200
   and backtrack months that are still pending. Before #1666, `_finish_up` also read
   `final_wplm` from a padded month. `pdi.f` stops at the last month with data (`nendmo`,
   lines 562-564) and flushes at label 240. On 2026-11-22, the comparison at `0f37cefa` used
   344 divisions and cut the 1536-month fixture inputs to 1530 months (June 2022).
   PMDI is NaN in 627 months of 182 divisions, 552 of them in the last six months.
   PDSI differs from the full run in 306
   months of 82 divisions (up to 5.09) and PHDI in 8 months of 7 divisions (up to 0.81); those
   counts include months that are legitimately still pending at the cut, so only the NaN PMDI
   counts are unambiguous defects. Division 0101 loses its last three PMDI months.
   [#1663](https://github.com/monocongo/climate_indices/issues/1663) measured 182 divisions and
   627 NaN PMDI months. [#1678](https://github.com/monocongo/climate_indices/issues/1678)
   measured 552 NaN months in the last six months and 22 zero months, with division 0101 losing
   all six, on `55f3f28c`; the zeros do not reproduce on `0f37cefa`, and #1665 landed in
   between.

The library had reproduced the first two on purpose, because agreement with `pdi.f` on full-year
records to 1e-14 was the validation. Reproducing them also meant that appending data to a
record, or truncating it, could change months a spell had long since resolved.

## Decision

1. **The flush rewrites only months still pending.** `_finish_up` and `finish_up` flush the
   `k8` months of the open window, and the high-water mark `k8max` is removed, because nothing
   reads it. A month a spell has resolved keeps its recorded PDSI, PHDI and PMDI whatever
   happens later in the record. This departs from `pdi.f` deliberately, in the direction the
   Fortran's own ASSIGN intended. *Implemented by #1665.*
2. **Each flushed month gets the PMDI of its own state.** The flush computes
   `CASE(ppr, px1, px2, px3)` from that month's own values, not the final month's.
   *Implemented by #1666.*
3. **The recursion stops at the last month of the supplied record.** NaN padding added after
   that month to complete the final calendar year does not advance the spell or the deferral
   run. The flush uses only months on the supplied time axis. Pending months keep
   PDSI = PHDI = X3 and take their own PMDI (decision 2). This decision does not change the
   treatment of NaNs supplied by the caller, including interior gaps and trailing NaNs in
   individual cells. `pdi.f` requires complete data. This decision leaves December-ending
   records unchanged (their changes come from decisions 1 and 2). *Implemented by
   [#1663](https://github.com/monocongo/climate_indices/issues/1663); relies on decision 2.*

## Scope

Decision 1 preserves the PDSI, PHDI and PMDI of resolved months in the last deferral run.
Decision 2 changes only the PMDI of months still pending at the end.
Decision 3 can change PDSI, PHDI and PMDI for records that do not end in December.
Only `pdsi()` and the standard recursion change. The Z-Index and the Wells recursion
behind `scpdsi()` do not change. The Python (`_palmer_pdi`) and Rust (`palmer_pdi`) kernels
change together in each pull request. Native parity requires `rtol = atol = 1e-10` and matching
NaN positions (`tests/test_native_parity_palmer.py`). The division-wide tests require exact
agreement on macOS arm64. No registry entry may loosen these requirements.

The three changes touch the same lines, so each issue lands in its own pull request and
updates this record's status line.

## Consequences

- **Default output changes for some records (decision 1).** The months that move are those of the last
  deferral run, which the stale flush rewrote at the end of the record although their spell had
  resolved. That run is usually near the end but need not be: if the spell then runs on without
  deferring, the rewritten months can lie two or more years before the end. A record ending in
  December 2002 and the same record extended to 2022 now agree on every resolved month. A month
  still pending at the end is unchanged by decision 1.
- **Agreement with nClimDiv improves.** Against NCEI nClimDiv over the 344 fixture divisions,
  the maximum PMDI difference falls from 5.5748 to 1.7026, the PDSI mean from 0.0432 to
  0.0428, and the PMDI median from 0.0191 to 0.0190; the PDSI median (0.0127) and the 86.2%
  within 0.05 are unchanged. `tests/test_nclimdiv_reference.py` records the new measurements.
- **NCEI's later program keeps the behaviour of decision 1 and has that of decision 2** (added
  2026-12-24). `pdi_v2.f90`, dated 2024-01-22, still rewrites resolved months at the end of a
  record, but gives each pending month its own PMDI. The operational product shows the same: in the
  files of 2026-12-07 its PDSI differs from the library's in 137 of 544,552 months, all in the last
  24, and its PMDI in none. The difference is temporary: in a record that was cut in December 2022
  and then extended, all 185 such PDSI months returned to the library's value. See
  [`palmer-matched-inputs.md`](https://github.com/monocongo/climate_indices/blob/main/docs/research/reference-papers/palmer-matched-inputs.md).
- **Decision 2 changes PMDI for some months still pending at the end of a record.**
  Compared with decision 1 alone, 606 months in 182 fixture divisions change by more
  than 5e-5. The largest change is 4.34 in division 0207. Decision 2 does not change
  PDSI or PHDI. With the same Z-Index and duration factors, extending the record does
  not change a pending month's PMDI because spell resolution uses the same monthly state.
- **The library deliberately differs from `pdi.f` in two cases.** It does not re-flush
  resolved months, and it uses each pending month's own state for PMDI. The provenance
  record (`palmer-provenance.md`, rows 19 and 22 and D9) describes all three changes.
- **The standard-Palmer fixtures were regenerated.** `tests/fixture/palmer/` holds the
  library's PDSI, PHDI and PMDI output. Compared with fixture 1.1.1, fixture 1.2.0 reflects
  both decisions: 177 PDSI months in 51 divisions, 24 PHDI months in 14 divisions, and
  858 PMDI months in 262 divisions changed. The largest combined PMDI change is 5.54 in
  division 2010. For decision 1 alone, the mean absolute difference from nClimDiv fell
  on the changed months for PDSI (1.29 to 0.045) and PMDI (1.48 to 0.057). For PHDI it
  fell on average (0.42 to 0.19) but rose in divisions 1108 and 1109. Decision 3 does not
  change these December-ending fixtures.
- **Test decision 1 by cutting division 0101 at December 2002.** Every month before
  December 2002 must agree with the full run. The existing Python test,
  `test_resolved_months_survive_truncating_the_record_division_0101`, uses
  `tests/fixture/palmer/0101/zindex.npy` (1895-2022). Use the same cut for the Rust truncation check.
- **Test decision 2 without padding.** Cut the same Z-Index fixture at December 1900.
  August through December 1900 are still pending, and their `CASE` values differ. Check both
  kernels against the expected per-month PMDI, not just against each other.
- **Test decision 3 by cutting the division 1102 precipitation and PET inputs at June 2022.**
  Use the same 1931-1990 calibration period and AWC for the full and cut runs. Compare the cut
  run with the zero-prefixed reference: the same Z series with Z = 0 months prepended, which
  moves the run's year boundary so its last real month is the twelfth. A longer run truncated
  at the cut keeps its pending-spell state, so it is not a valid reference. Check the pending
  months against their own provisional PDSI, PHDI, and PMDI. Require finite PMDI throughout
  the cut fixture. Run these checks on both backends. Also check that decision 3 leaves the December-ending case unchanged from decision 2.
- **REFIMPL-29's mechanism F is retired.** The divergence study counted this bug as
  Pdi-vs-Wells class F. With decision 1 the library follows the Wells rule there, so the F
  case no longer diverges, and the pinned study results remain the record of the pinned commit.
- **The Wells recursion is unaffected.** `scpdsi()` never had this flush.

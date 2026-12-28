# The xarray seam owns calendar conversion, and requires Gregorian January-origin input

## Status

Amended: issue #758 replaced operation-specific ratio budgets with one absolute fixed-cost budget;
issue #1999 added the command line's check of monthly input.

The NumPy index implementations group monthly values into 12 positional slots per year and daily
values into 366, treating every year as a leap year and every series as beginning in January.
`xarray_adapter.py` converts Gregorian daily input to that all-leap calendar before computation and
restores Gregorian positions afterward — synthesizing February 29 in non-leap years as the mean of
February 28 and March 1, the same conversion the CLI already performed with
`utils.transform_to_366day()` and `utils.transform_to_gregorian()`. Input is therefore restricted to
`standard`, `gregorian`, or `proleptic_gregorian` `datetime64` coordinates beginning in January
(January 1 for daily), and anything else raises `CoordinateValidationError`. A caller who hands the
xarray API an ordinary Gregorian daily series would reasonably expect the labeled coordinates to be
honored rather than reinterpreted positionally, and before this change they were not: results were
silently shifted for every calendar day after February 28 of a non-leap year, then relabeled with
the original coordinates, which hid the drift. Owning conversion at the seam keeps the NumPy
implementations untouched, as [ADR-0001](./0001-dual-numpy-xarray-api.md) requires, and leaves the
separate execution paths of [ADR-0002](./0002-multiprocessing-cli-dask-xarray.md) intact.

Rejecting rather than normalizing is deliberate. A partial *final* year is supported, because the
positional layout of every preceding year is still determined. A partial *first* year is not, because
padding one would require guessing the caller's intent about where the calendar begins, and guessing
wrong reintroduces exactly the silent drift this decision removes. `cftime` calendars are rejected
outright rather than approximated. `noleap` and `360_day` have no faithful mapping onto the 366-day
layout. `all_leap` matches that layout exactly, but is rejected for a different reason: the interface
accepts only `datetime64` coordinates, and cftime cannot supply one.

## Consequences

Callers must pass Gregorian datetime coordinates starting in January; monthly series beginning in
another month, daily series beginning after January 1, and cftime-backed coordinates now raise
instead of returning quietly wrong numbers. Daily results from the xarray API changed numerically for
any series containing a non-leap year — they were previously drifted and are now calendar-aligned.
Validation costs one periodicity check per invocation. `xr.infer_freq` proved too expensive for that
— it dominated the check at roughly 97% of its cost, and because it scales with series length the
overhead did not amortize as a 1-D series grew. `_match_supported_periodicity()` therefore recognizes
the two supported layouts with vectorized `datetime64` arithmetic, falling back to `xr.infer_freq`
only for input it does not match, where the exact frequency string is still wanted for the error
message. That keeps the check fixed per call and negligible for gridded workloads, so
`tests/test_benchmark_overhead.py` guards it with the same absolute fixed-cost budget as the other
measured adapters rather than an operation-specific ratio tied to NumPy runtime.

Conversion itself is not free, and it is quantized by year: a daily series is padded to whole 366-day
years, so a partial final year costs a full extra year of core computation no matter how short it is.
A four-day tail on a five-year series makes the NumPy core process 2196 elements instead of 1830, 20%
more, and measurably so — it inflated `pet_hargreaves` overhead from roughly 60% to 85% locally until
the daily benchmark fixtures were pinned to whole calendar years. Callers batching daily data will get
the most out of it by passing whole years. The padding is correctness-preserving either way: the
unfilled tail slots stay NaN through the computation and are discarded when the result is restored to
its Gregorian coordinate.

The policy lives in one place — `utils.DailyCalendarPlan.from_year_span()` owns the day
distribution, and `_build_calendar_plan()` owns the xarray coordinate validation —
and is applied by the `@xarray_adapter` decorator (SPI, SPEI, EDDI, PNP), by the
hand-written `pet_thornthwaite` and `pet_hargreaves` paths, and by the CLI through
`__main__._daily_calendar_plan()` for daily input. For monthly input the CLI checks the January start
and the consecutive months in `__main__._validate_monthly_start()` (#1999). That function does not
check the calendar, so unlike the xarray API it does not reject a `cftime` coordinate.

Two paths remain uncovered, deliberately. `@xarray_adapter(infer_params=False)` disables coordinate
inference entirely, and with it the calendar contract, so a function decorated that way and given an
explicit `Periodicity.daily` still computes positionally against Gregorian input. That escape hatch
exists so a caller can opt out of every inference this adapter performs, and no shipped wrapper uses
it — but it is the one remaining way to get silently drifted output, and anything adopting it takes
on the conversion itself. `pci()` is also uncovered: it is a manual single-year wrapper requiring
exactly 365 or 366 values, and its contract needs a separate decision. scPDSI has no direct xarray
API; the standard `pdsi()` adapter landed in #1016.

# scPDSI: the clean-room core against the previous path (#1765)

The self-calibrating Palmer core in `src/climate_indices/drought/_palmer_selfcal.py` was written from
Wells et al. (2004) and Palmer (1965) through
[the specification](../../design/scpdsi-clean-room-spec.md), without consulting another implementation.
It was frozen at commit `09d0159a` before anyone compared it with the previous path. This record measures
how its results differ and which rules cause the difference.

The previous arrays are a baseline, not the truth. They come from a build of the reference C++
(`tests/fixture/palmer/provenance.json`). A difference from them is not evidence of an error in either path,
and it is not a reason to change the new core: a change needs the specification or a page of a paper.

## Method

- Data: 344 climate divisions, January 1895 to December 2022, calibration 1931-1990, 528,384 months.
- Both paths use the library's own water balance and departures, so the comparison covers K', the duration
  factors, the recursion and the percentile step only.
- PHDI and PMDI are derived from the new core's output as the standard Palmer path derives them.
- Attribution: a scratch copy of the new core takes the previous path's rule for one choice at a time, then
  for all choices except one, then for all of them. The library is not changed.

`uv run python scripts/compare_cleanroom_scpdsi.py` writes
[`scpdsi-cleanroom-differences.json`](scpdsi-cleanroom-differences.json) in about 35 seconds. The script imports the
previous modules, so run it at the commit that added it
(`git log --diff-filter=A -- scripts/compare_cleanroom_scpdsi.py`).

## Size of the differences

Absolute differences over all divisions and months. Classes are Palmer's eleven.

| Series | Median | 95th percentile | Maximum | Class changed | By two or more | Sign changed | Correlation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `scpdsi` | 0.099 | 1.38 | 8.10 | 23.1% | 5.6% | 6.0% | 0.956 |
| `scphdi` | 0.144 | 1.63 | 6.44 | 27.4% | 6.7% | 7.1% | 0.964 |
| `scpmdi` | 0.159 | 0.97 | 4.45 | 28.2% | 3.3% | 5.7% | 0.981 |
| `sczindex` | 0.015 | 0.28 | 5.12 | | | | |

- Duration factors: the dry pair is the same in every division (within 2e-7). The wet pair differs in all 344.
- The median difference of a division is above 0.1 in 188 divisions, above 0.5 in 4 and above 1.0 in none.
- Differences above 2 cover 3.3% of the months. In 68% of those, PHDI agrees within 1. The two paths then have a
  similar established spell, but an ending period closes in one and not in the other, and Palmer's backtracking
  assigns the waiting months to a different index. The largest difference is of this kind: division 0405,
  October 2015, 0.00 against -8.10, with an established drought near -8 in both paths.
- Time in the extreme classes during calibration, averaged over the divisions: dry 1.9% (baseline 2.0%), wet 2.4%
  (baseline 2.1%). The rescaling step aims at 2%.
- No division raised a status flag.

## Causes

"Moves scPDSI" is the effect of giving the new core only that rule. "Left without it" is the share of months that still
differ from the baseline by more than 0.5 when the new core takes every other rule. With no rule taken, that share is
15.3%.

| Rule of the previous path | Row | Moves scPDSI: 95th percentile | Moves scPDSI by more than 0.5 | Left without it |
| --- | --- | --- | --- | --- |
| Wet sums of 1.25 times their 98th percentile or more are discarded | OC-06, row 24 | 1.56 | 15.4% | 15.7% |
| Three rescaling passes, not one | D7 | 0.18 | 1.7% | 1.5% |
| A spell is established at 0.5, not 1.0 | OC-13, D3 | 0.14 | 1.5% | 1.7% |
| Percentiles are a truncated order statistic, not interpolated | OC-23, row 24 | 0.15 | 1.5% | 2.0% |
| X2 is carried with the wet intercept | D6 | 0.11 | 1.0% | 0.8% |
| A spell continues when its ending probability is negative | OC-17 | 0.00 | 0.0% | 0.2% |
| The opposite candidate is kept when a spell is established | OC-21 | 0.00 | 0.0% | 0.0% |
| Undecided months at the end of the record report X3, which is 0 with no spell | OC-20 | 0.00 | 0.0% | 0.0% |

D and row numbers are those of [the provenance record](../../algorithm_refs/palmer-provenance.md); OC numbers are
those of the specification.

- **The wet filter dominates.** Neither paper describes it. The new core uses the largest wet sum of each length, as
  it uses the smallest dry sum.
- **D5 causes no difference.** Both paths use half the fitted slope as the effective-moisture offset; the specification
  derives it from Palmer's own definition (OC-15). With Palmer's printed 0.15 instead, 3.0% of the months of the new
  core would move by more than 0.5.
- **Window lengths (row 24) cause no difference.** Both paths use the same ten lengths, from 3 to 48 months; otherwise
  the dry factors would differ.
- **What remains is not explained.** With all eight rules taken, the median difference is 2e-8. A difference above 1e-6
  remains in 4,627 months (0.88%) of 15 divisions: 0202, 0302, 0702, 0901, 1401, 1404, 2001, 2402, 2907, 3204, 3506,
  4001, 4105, 4110 and 4302. It is above 0.5 in 79 of these months (0.015% of all), in 13 divisions: all but 0901 and
  1404. When both recursions run on the baseline's own Z, 14 runs of months still differ, and each has a month with a
  negative ending probability in the 24 months before it. The cause was not traced further, so no rule in the table
  accounts for these months.

## Behaviour that differs without showing here

- The previous path raises `ConvergenceError` or `InsufficientDataError` when a location cannot be calibrated. The new
  core returns NaN and a status flag.
- When one side has no usable duration factors, the new core borrows the other side's and sets a flag. The previous path
  raises.

## Speed

On one Apple laptop, NumPy only, 29 divisions, median: the new core takes about 1.3 ms per division, and `scpdsi()`
with the previous path about 69 ms, of which the shared water balance is about 38 ms. The new core needs no
vectorizing.

# The standard Palmer indices of three earlier releases

**Ticket:** [#2047](https://github.com/monocongo/climate_indices/issues/2047). The notice to users ([#2039](https://github.com/monocongo/climate_indices/issues/2039)) promises this comparison.
**Pre-registration:** [`palmer-old-releases-prereg.md`](palmer-old-releases-prereg.md), tag `prereg/2047-1` on commit `212069dc2e76fc3140d319e0d9741deb0b658c46`.
**Registered run:** 2027-01-01, from the tagged commit with a clean tree, on Linux x86-64. Scores: `intercomparison/studies/palmer-old-releases/results/results.json`.
**Amendment 1, *post hoc*:** 2027-01-01, run from commit `98c5f93e` and scored from commit `65461940`, each with a clean tree. Release 1.0.13 on Python 3.9. Scores: `results/results-amendment-1.json`.
**Exploratory counts:** `exploratory.py` on the runs of amendment 1. They were chosen after the results were seen. Record: `results/exploratory.json`.

## Answer

The comparison covers 344 US climate divisions, January 1895 to December 2022, with the same inputs for every release. All differences are from release 3.4.1. They do not show that 3.4.1 is right.

- **2.4.0 and 3.2.0** agree with 3.4.1 until March 2021. All their differences above 0.005 are in the last 21 months of the record, by up to 3.42 in the PDSI and 5.54 in the PMDI. Their Z-Index is the same.
- **1.0.13, `pdsi()` called with inches,** returns no value for 2022. In the 1,524 months that it returns, 99.94% of the PDSI values are in the same category. The PDSI differs by more than 0.05 in 479 months, by up to 6.01. Of those months, 275 are in 2021, where 1.0.13 had not used the months of 2022 and 3.4.1 had.
- **The unit error of the command line in 1.0.2 to 1.0.13,** reproduced with 1.0.13, changes the PDSI throughout the record (*post hoc*). In the median division, the mean absolute difference is 1.17 and 69% of the months are in another category. These values cannot be corrected by a factor.

## Expectations

| ID | Expectation, in short | Registered run | Amendment 1, *post hoc* |
| --- | --- | --- | --- |
| E1 | Z-Index of 2.4.0 and 3.2.0 equals 3.4.1 | holds | holds |
| E2 | 2.4.0 equals 3.2.0 in all four indices | holds | holds |
| E3 | 3.2.0 differs in 177 PDSI, 24 PHDI and 856 PMDI months | holds | holds |
| E4 | 1.0.13 has a higher Z-Index in 74 known months, by more than 0.005 in 73 | holds | holds |
| E5 | PDSI of 1.0.13 differs by more than 0.05 in more than half the divisions, but in fewer than 5% of the months of the median division | **fails**: 124 of 344 divisions; the median division has none | **fails**, the same |
| E6 | With the unit error, more than 25% of the months of the median division are in another PDSI category, and the median MAE is larger than for any release run in inches | **no verdict**: U-mm and U-in failed | holds: 69%, and 1.17 |

**E5.** 1.0.13 is closer to 3.4.1 than expected. The expectation rested on two causes that both act in few divisions ([section 2](#2-release-1013)).

## 1. Releases 2.4.0 and 3.2.0

Counts are months, with divisions in brackets. Full record, 528,384 months:

| Release | Index | Months over 0.005 | Months over 0.05 | Months over 1 | Largest (division, month) | Same category |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| 2.4.0 | PDSI | 177 (51) | 175 (51) | 118 (39) | 3.42 (1502, 2022-03) | 99.970% |
| 2.4.0 | PHDI | 24 (14) | 22 (14) | 0 (0) | 0.62 (1407, 2021-10) | 99.999% |
| 2.4.0 | PMDI | 856 (261) | 838 (261) | 398 (170) | 5.54 (2010, 2022-05) | 99.878% |
| 2.4.0 | Z-Index | 0 (0) | 0 (0) | 0 (0) | below 1e-13 | n/a |
| 3.2.0 | PDSI | 177 (51) | 175 (51) | 118 (39) | 3.42 (1502, 2022-03) | 99.970% |
| 3.2.0 | PHDI | 24 (14) | 22 (14) | 0 (0) | 0.62 (1407, 2021-10) | 99.999% |
| 3.2.0 | PMDI | 856 (261) | 838 (261) | 398 (170) | 5.54 (2010, 2022-05) | 99.878% |
| 3.2.0 | Z-Index | 0 (0) | 0 (0) | 0 (0) | below 1e-13 | n/a |

The differences are the end-of-record faults that were corrected in 3.3.0 and described in [`pdi-f-fidelity.md`](pdi-f-fidelity.md), sections 4.2 and 4.3. The first month above 0.005 is April 2021 for the PDSI and PMDI, and July 2021 for the PHDI. The last month is November 2022. For a record that ends in another month, we expect the affected months at its own end. That was not run.

## 2. Release 1.0.13

Main window, January 1895 to December 2021, 524,256 months. The table also has 2.4.0 and 3.2.0, as registered:

| Release | Index | Months over 0.005 | Months over 0.05 | Months over 1 | Largest (division, month) | Same category |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| 1.0.13 | PDSI | 1,185 (147) | 479 (124) | 270 (95) | 6.01 (1606, 2021-10) | 99.938% |
| 1.0.13 | PHDI | 1,013 (72) | 228 (40) | 11 (8) | 2.33 (3006, 2007-09) | 99.989% |
| 1.0.13 | PMDI | 1,056 (78) | 248 (45) | 0 (0) | 0.75 (3006, 2007-11) | 99.989% |
| 1.0.13 | Z-Index | 73 (49) | 58 (43) | 1 (1) | 1.29 (2103, 2012-03) | n/a |
| 2.4.0 | PDSI | 9 (6) | 9 (6) | 5 (4) | 2.62 (3906, 2021-09) | 99.998% |
| 2.4.0 | PHDI | 2 (2) | 2 (2) | 0 (0) | 0.62 (1407, 2021-10) | 100.000% |
| 2.4.0 | PMDI | 25 (12) | 25 (12) | 15 (11) | 5.08 (1401, 2021-04) | 99.996% |
| 2.4.0 | Z-Index | 0 (0) | 0 (0) | 0 (0) | below 1e-13 | n/a |
| 3.2.0 | PDSI | 9 (6) | 9 (6) | 5 (4) | 2.62 (3906, 2021-09) | 99.998% |
| 3.2.0 | PHDI | 2 (2) | 2 (2) | 0 (0) | 0.62 (1407, 2021-10) | 100.000% |
| 3.2.0 | PMDI | 25 (12) | 25 (12) | 15 (11) | 5.08 (1401, 2021-04) | 99.996% |
| 3.2.0 | Z-Index | 0 (0) | 0 (0) | 0 (0) | below 1e-13 | n/a |

- **Missing months.** `pdsi()` of 1.0.13 returned 1,524 of 1,536 months in every division. The 12 months of 2022 are missing, not different.
- **Alignment.** The lag check passed in all 344 divisions.
- **PDSI at or below -2.** With 1.0.13, 32 months enter and 3 leave.

Against 3.4.1 on a record that also ends in December 2021:

| Release | Index | Months over 0.005 | Months over 0.05 | Months over 1 | Largest (division, month) | Same category |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| 1.0.13 | PDSI | 905 (72) | 199 (41) | 6 (2) | 3.60 (3006, 2007-05) | 99.991% |
| 1.0.13 | PHDI | 1,013 (72) | 228 (40) | 11 (8) | 2.33 (3006, 2007-09) | 99.989% |
| 1.0.13 | PMDI | 1,056 (78) | 248 (45) | 0 (0) | 0.75 (3006, 2007-11) | 99.989% |
| 1.0.13 | Z-Index | 73 (49) | 58 (43) | 1 (1) | 1.29 (2103, 2012-03) | n/a |

**Where the PDSI differences come from.** The counts are exploratory, except those of E4:

1. **The end of the record.** The last months of any record are provisional. 3.4.1 itself changes by more than 0.05 in 283 PDSI months of 95 divisions, and by up to 6.01, when 2022 is added. All of them are in 2020 and 2021. This is an effect of the comparison: 3.4.1 had the months of 2022, and 1.0.13 left them out. With the same end, 1.0.13 differs in 199 months of 41 divisions instead of 479 of 124.
2. **The loss coefficient (E4).** In 74 months of 49 divisions the Z-Index of 1.0.13 is higher, by up to 1.29. For a calendar month without potential loss in the calibration period, 1.0.13 sets the coefficient to 1. Release 3.4.1 and `pdi.f` set it to 0. Of the 199 months, 161 are in these divisions at or after the first such month.
3. **Something else.** In 11 of the 41 divisions above 0.05 the Z-Index has no change above 0.000001, so the loss coefficient cannot be the cause there. They hold 34 months, by up to 0.66. Another 4 months come before the first change of the Z-Index in their division. The rule for the opposite incipient spell, named in E5, could explain them. It was not isolated, and it may also act in the other divisions.

## 3. The unit error of the command line in 1.0.2 to 1.0.13

Everything in this section is *post hoc*, from amendment 1.

**In the registered run there is no number.** On Python 3.10 with Numba 0.56.4, `indices.scpdsi()` of 1.0.13 raised an error in all 344 divisions, for both inputs: `ValueError: Failed in object mode pipeline (step: object mode frontend)`. The command line called this function, so in this environment it would fail in the same way. It was not run to confirm this. On Python 3.9 with the same package versions, it ran in all 344 divisions. R1 on Python 3.9 was equal to the registered R1 in every value: the two files have the same checksum.

| Comparison | Series | Median MAE [95% interval] | 5th to 95th percentile | Months over 1 | Largest (division, month) | Same category, median division |
| --- | --- | --- | --- | ---: | --- | ---: |
| U-mm against U-in | PDSI | 1.17 [1.13, 1.26] | 0.86 to 2.68 | 46.8% | 1155.6 (4201, 1982-11) | 30.6% |
| U-mm against U-in | PHDI | 1.24 [1.22, 1.28] | 1.00 to 2.10 | 47.7% | 30.5 (0404, 1907-11) | 28.8% |
| U-mm against U-in | PMDI | 1.14 [1.13, 1.18] | 0.92 to 1.91 | 46.9% | 29.7 (0404, 1907-11) | 26.9% |
| U-mm against U-in | Z-Index | 1.07 [1.04, 1.09] | 0.85 to 1.44 | 34.6% | 81.9 (0404, 2009-11) | n/a |
| U-mm against 3.4.1 | PDSI | 1.17 [1.13, 1.26] | 0.86 to 2.68 | 46.8% | 1155.6 (4201, 1982-11) | 30.6% |
| U-mm against 3.4.1 | PHDI | 1.38 [1.35, 1.42] | 1.04 to 2.40 | 51.9% | 31.1 (0404, 1907-11) | 27.0% |
| U-mm against 3.4.1 | PMDI | 1.24 [1.20, 1.29] | 0.95 to 2.22 | 50.6% | 30.1 (0404, 1907-11) | 25.6% |
| U-mm against 3.4.1 | Z-Index | 1.07 [1.04, 1.08] | 0.85 to 1.62 | 35.9% | 81.4 (0404, 2009-11) | n/a |

- **U-mm against U-in is the effect of the unit error.** The release and the function are the same.
- **U-mm against 3.4.1 is what a user sees on recomputing.** For the PDSI it adds the differences of section 2, which are small beside the unit error.
- **Only the PDSI is a standard index here.** This function returns the PHDI, PMDI and Z-Index after self-calibration.
- **The sign of the Z-Index** is opposite in 17.5% of all months, so a wet month counts as dry or the reverse. This agrees with the negative monthly weights that the pre-registration derives.
- **PDSI at or below -2.** With the unit error, 28,902 months enter and 61,940 leave, U-mm against U-in. The total falls from 100,340 to 67,302 (exploratory).
- **Very large values.** The PDSI goes above 20 or below -20 in 15 divisions, and reaches 1,150 in absolute value in division 4201, November 1982 (exploratory). In the other 329 divisions, no value of this size shows that something is wrong.
- **No correction factor exists.** The correlation between the two PDSI series is 0.68 in the median division, and from -0.21 to 0.86 over all of them (exploratory). The indices must be computed again.

## 4. Limits

- One set of inputs: US climate divisions, complete records, capacity of 4 to 11 inches, calibration on 1931 to 1990. Missing values and partial years are not tested.
- 1.0.13 stands for 1.0.10 to 1.0.12, which have the same `palmer.py`. Other 1.x releases were not run. #2039 finds the same unit error in the source of 1.0.2 to 1.0.13.
- The unit error was reproduced with the function that the command line called, in `float64`. The command line itself was not run.
- Neighbouring divisions are correlated, so the intervals understate the uncertainty.
- The median MAE of 1.0.13, 2.4.0 and 3.2.0 in inches is near zero, because the median division has no or few differences. The counts describe these releases better. The MAE and its intervals are in the result files.

## 5. Reproduce

From a clean checkout that has the tag, on Linux x86-64:

```bash
STUDY=intercomparison/studies/palmer-old-releases
# the registered run, from the tagged commit
git checkout prereg/2047-1
for r in 3.4.1 1.0.13 2.4.0 3.2.0; do uv run python $STUDY/study.py run $r; done
uv run python $STUDY/study.py score
# keep these scores outside the checkout: the tag has no results file, and a run needs a clean tree
mv $STUDY/results/results.json ../registered-results.json
# amendment 1 and the exploratory counts, from a commit that has this report
git checkout main
for r in 3.4.1 1.0.13 2.4.0 3.2.0; do uv run python $STUDY/study.py --amendment-1 run $r; done
uv run python $STUDY/study.py --amendment-1 score
uv run python $STUDY/exploratory.py
```

The raw series are not committed. The result files hold their checksums.

# Palmer (1965) literature fixtures

Numbers printed in Palmer, W. C. (1965), *Meteorological Drought*, U.S. Weather
Bureau Research Paper No. 45, transcribed for a stage-by-stage check of the
library's Palmer computation against a source that predates every software
lineage. Ticket: [#1630](https://github.com/monocongo/climate_indices/issues/1630)
(REFIMPL-28). The scan is not committed (see `provenance.json`); only transcribed
numbers are.

Source PDF used: `https://ncei.noaa.gov/monitoring-content/temp-and-precip/drought/docs/palmer.pdf`,
65 pages, SHA-256 `9b52259f8732de597f4c8c34982b196a03a5dc2668fdca0d0a5b22cf60d1e65f`.
Page numbers below are the printed page numbers; the PDF page is printed page + 6.

## Files

Physical quantities are in inches (precipitation, PE, soil moisture) and degrees
Fahrenheit, exactly as printed; coefficients, weights, indices, and percentages
are dimensionless. An empty field is a dashed or blank cell in the print; `T`
(trace) is kept as a token.

| File | Table (printed page) | Content |
| --- | --- | --- |
| `table1_water_balance_central_iowa.csv` | Table 1 (p. 10) | Hydrologic accounting, central Iowa, 1933-1935, AWC 1.00 + 9.00 in. 36 months |
| `table2_long_term_means.csv` | Table 2 (p. 12) | Long-term monthly means, western Kansas (1887-1957, AWC 1 + 5) and central Iowa (1931-57, AWC 1 + 9) |
| `table3_coefficients.csv` | Table 3 (p. 12) | CAFEC coefficients alpha, beta, gamma, delta, and the weighting columns `k` and `K`, both regions |
| `table4_moisture_departures_western_kansas.csv` | Table 4 (p. 15) | CAFEC computation, western Kansas, June 1932 - May 1935 (36 months) |
| `table5_departures_western_kansas.csv` | Table 5 (p. 16) | Moisture departures d, western Kansas, 1887-1962 (912 months), with the four printed summary rows (1887-1957) |
| `table6_departures_central_iowa.csv` | Table 6 (p. 17) | Moisture departures d, central Iowa, 1930-1962 (396 months), with the four printed summary rows (1931-1957) |
| `table9_k_factors.csv` | Table 9 (p. 25) | D-bar, K', D-bar K' and K for western Kansas and central Iowa (the two regions that Tables 2 and 3 also cover), with the printed sums |
| `table12_severity_western_kansas.csv` | Table 12 (p. 31) | X1/X2/X3 spell recursion, western Kansas, April 1888 - July 1891 (40 months), every printed column |
| `table13_severity_western_kansas_1887_1962.csv` | Table 13 (p. 35) | X, western Kansas, 1887-1962 (912 months) |
| `table16_severity_central_iowa_1930_1962.csv` | Table 16 (p. 41) | X, central Iowa, 1930-1962 (396 months) |

Not transcribed: Tables 7-8, 10-11, 14-15 and 17 onward, and the other seven
regions of Table 9 (no matching means). Tables 5, 6, 13 and 16 were added on
2026-12-24 (#1644): with Table 3's K they give a complete input and output
series for the recursion.

## Transcription protocol

1. Pass 1: read each table from 300 dpi page images, cell by cell.
2. Arithmetic audits on the printed numbers alone, no library involved (tests in
   `tests/test_palmer_literature.py`): every column sum, `S = Ss + Su`,
   `P = ET + RO + dS` and `PR = AWC - S'` in Table 1, `P-hat = col6 + col7 + col8 - col9`,
   `d = P - P-hat`, `z = d k`, `Z = d K` and `alpha PE`, `beta PR`, ... in Table 4,
   `D-bar K'`, `K = 17.67 K' / sum` and Equation 26 in Table 9, and the recurrences
   `Z/3`, `-0.103 X(i-1)`, `dX = Z/3 - 0.103 X(i-1)`, `X = X(i-1) + dX` and
   `Pe = 100 V / Q` in Table 12.
3. Pass 2: an independent re-transcription from the images, made without access
   to pass 1, then compared cell by cell. Every disagreement was settled against a
   600 dpi view of the page. See "Verification result" below.

A cell that fails an audit is either a transcription error (fixed) or a printing
error in the paper. Printing errors are **not corrected** in the CSVs; they are
listed below and handled in the tests.

## Printing inconsistencies found

All were re-read at 600 dpi (`pdftoppm -r 600`): the CSV matches the page.

| Where | Printed | Arithmetic from the neighbouring printed cells | Consequence |
| --- | --- | --- | --- |
| Table 4, April 1934, columns 8 and 9 | gamma PRO = 0.26, delta PL = 0.06 | gamma PRO = 0.0359 x 1.65 = 0.06; delta PL = 0.2688 x 0.95 = 0.26. `P-hat = 2.43` only holds with the two values swapped | Columns 8 and 9 are transposed in the print for that row. `P-hat`, `d`, `z`, `Z` are consistent. |
| Table 9, western Kansas, April and May, row K | 1.38 (April), 1.54 (May) | `17.67 K' / 15.41` gives 1.54 (April), 1.38 (May), which is also what Table 3 column 7 prints | The K values for April and May are transposed in Table 9. Table 3 is used as the reference. Table 4's Z values agree with Table 3. |
| Table 9, western Kansas, February, row D-bar K' | blank | `0.43 x 1.92 = 0.83` | One illegible/omitted cell, left empty. |
| Table 5, May, sum of positive d | 46.63 | The 71 cells give 47.63, which also balances the printed negative sum of 47.57 | One digit of the sum is misprinted; the cells stand. |
| Table 5, December, sum of negative d | 14.25 | The cells give 14.23 | Not explained; 0.02 in 71 years. |
| Table 5, August, mean d | .01 | The cells give -0.011 | The sign is not printed. |
| Table 5 against Table 9, western Kansas, July, mean absolute d | 1.52 (Table 5), 1.56 (Table 9) | The cells give 1.52. K' = 1.20 in Table 9 follows from 1.56 | Palmer's K for July uses 1.56. The recursion test uses his K, so nothing changes. |
| Table 6, November 1931 | 0.85 | The printed sum and mean absolute d both need 4.85 | A digit is missing from the cell. |
| Table 6, August 1957 | -0.39 | The printed sums need +0.39 | The sign of the cell is wrong. |
| Table 6, September 1930 | -2.14 | The printed X needs -2.09 to -1.97 | Found on 2026-12-29 by the month-to-month check. No printed sum covers 1930. Not corrected in any count. |
| Table 6, August 1958 | 0.28 | The printed X needs -0.36 to -0.23 | As above, for 1958; probably a missing minus sign. |
| Table 6, December 1960 | -0.40 | The printed X needs -0.63 to -0.56 | As above, for 1960. |
| Table 13, October 1909 | 0.33 | 0.07, from September and October, and the same value gives the printed November | The cell is wrong in the print; November uses 0.07. |
| Table 12, April 1889, Z | 0.58 | 0.35 (Table 5) x 1.54 = 0.54 | The other 75 printed values of Z in Tables 4 and 12 are d x K rounded to 0.01. |
| Table 12, June 1889, X1 | 1.10 | X1 (May) 0.95 + dX1 0.25 = 1.20 | X1 and X3 carry 1.10 forward, so the printed X3 from June 1889 onward is 0.10 below the value the corrected X1 gives (an offset decaying by 0.897 a month). |
| Table 12, June 1890, Z/3 | -0.94 | -2.92 / 3 = -0.97. Z itself is right: Table 5 d x Table 3 K = -2.28 x 1.28 = -2.92 | The printed dX2 (-0.84) uses -0.94, so the slip carries into X2 and then X3. |
| Table 12, July 1891, Z/3 | 1.74 | 4.22 / 3 = 1.41. Z itself is right: Table 5 d x Table 3 K = 3.06 x 1.38 = 4.22 | The printed dX3 (1.46) and X3 (4.21) use 1.74, so the slip carries into X3. |

An earlier version of this list named Z as the wrong value in those two rows. The signed list
[`author-check/tables-1-2-3-4-9-12.md`](author-check/tables-1-2-3-4-9-12.md), kept unchanged, repeats that
error in its note above Table 12 (Z of -2.82 and 5.22) and in its `†` marks on the two Z cells. Z is right
there; Z/3 is the misprint.

## Hypotheses and tolerances (committed before any library comparison was run)

A tolerance is set by print precision, never by what makes a test pass. The
half-unit of a printed quantity is 0.005 for two decimals and 0.00005 for four.
Where a library result is built from several rounded printed inputs, the bound is
the sum of the half-units of each input weighted by its coefficient (worst-case
propagation, computed in the test for the H2, H3 and H4 bounds). The audit identity
tolerance is one print unit (0.01) plus 0.0005 for accumulated floating-point error.

| Stage | Library code | Hypothesis | Tolerance |
| --- | --- | --- | --- |
| H1 water balance | `palmer._calc_water_balances` (Python path) | Every printed Table 1 column (`Ss`, `Su`, `S`, `PR`, `R`, `PL`, `L`, `ET`, `RO`) is reproduced for all 36 months from the printed P and PE, starting with both layers full | 0.01 in (one print unit: rounded inputs and a rounded output) per cell |
| H2 CAFEC coefficients | `palmer._calc_cafec_ratio` | The printed Table 3 alpha-delta lie inside the interval implied by rounding the Table 2 means (Table 3's footnote says they were computed from sums, so exact agreement is not expected) | Interval arithmetic on the 0.005 half-unit of each mean; the number of months where the interval is narrower than 0.02 is reported |
| H3 K factors | `palmer._calc_kfactors` | Given the printed D-bar and K', the library normalisation reproduces Table 3 column 7 K | Propagated from the half-units of K' and the printed sum |
| H4 d, z, Z | `palmer._calc_cafec_zindex` | From the printed PE, PR, PRO, PL, P and the printed Table 3 coefficients and K, the library reproduces `P-hat`, `d` and `Z` for all 36 months | Propagated from the half-units of each printed input and coefficient |
| H5 X recursion (pdi.f lineage) | `_palmer_pdi.calculate` with Palmer's p = 0.897, q = 1/3 | Fed the printed Z, it reproduces printed X for all 40 months | 0.02 |
| H6 X recursion (Wells lineage) | `_palmer_wells.calculate`, same factors | Differs from the printed X, because Wells establishes a spell at \|X\| >= 0.5 where Palmer prints 1.0 (mechanism E in `docs/research/reference-papers/palmer-recursion-divergence.md`) | 0.02, as for H5 |
| H7 X recursion on the full tables (pdi.f lineage) | `_palmer_pdi.calculate`, same factors | See "Rules for the full tables" | 0.02, as for H5 |

Table 12 is a mid-series excerpt. Palmer states that March 1888 had Z = +0.81 and
X = +0.27. The test therefore starts the series in January 1888 with Z = 0, 0, 0.81;
that prefix is modelled, not printed, and only April 1888 onward is compared.
A month is excluded from the H5 count only if it is downstream of one of the
three printed inconsistencies above, and every excluded month is named in the test.

## Rules for the full tables (Tables 5, 6, 13 and 16)

Written on 2026-12-24 and committed before the test that applies them. They are not blind: the
2026-12-23 audit had already counted matching months from a draft transcription (789 of 912 for
Kansas, 236 of 396 for Iowa), and those counts were known when the rules were written.

1. **Input.** Z = d x K, with d from Table 5 or 6 and the monthly K of Table 3, in decimal
   arithmetic, rounded to 0.01 with halves away from zero. Tables 4 and 12 print Z for 76 of
   these months and 75 agree with this rule. The series starts from zero in its first month.
2. **Match.** The printed X is within 0.02 of the recursion's PDSI, as in H5.
3. **Main benchmark.** Western Kansas. Central Iowa is secondary: it is less than half as long and two
   of its printed departures are wrong. Iowa is counted twice, as printed and with those two
   cells corrected (November 1931 to 4.85, August 1957 to +0.39).
4. **Misses.** Every Kansas miss goes to the first category that fits, and the count of each is
   reported:
   * *End of record*: the month is still undecided when the record ends (0 < Pe < 100 % in
     December 1962 and back to the last decided month).
   * *Sign misprint*: the printed X has the size of the recursion's X and the opposite sign.
   * *Selection*: the printed X is within 0.02 of another of that month's three candidates X1, X2
     and X3 than the one Palmer's written rule (pp. 30 and 33) assigns.
   * *Slip that persists*: the printed X steps away from the recursion in one month, and the
     following months continue from the printed value.

   A miss that fits none is reported as unexplained. The categories describe how the print
   departs from the recursion. They use the recursion to find the slips, so they are a diagnosis
   and no second score: the score is the count under rule 2.

## Verification result

**Transcription.** Pass 1 and the blind pass 2 agree on all 2,600 cells (six files, with
the identifier columns and the blanks; no disagreement), and both found the same printing oddities independently.

Tables 5, 6, 13 and 16 were read the same way on 2026-12-24 by two passes, the second by a reader
that saw only the page images. They agree in all 2,616 monthly cells. Table 5's departures equal
Table 4's in the 36 months that both print, and Table 13's X equals Table 12's in 40. Tables 13 and
16 have no printed sums; outside those 40 months the author's check and the month-to-month check below
cover them.

**Check by the author.** On 2026-12-29 James Adams compared every row of the ten tables with the page
images of the scan and found no error. The two lists with the ticks are in [`author-check/`](author-check/),
copied unchanged; the images and the PDF that they name are not committed. The lists equal the CSVs: 1,973
values in Tables 1, 2, 3, 4, 9 and 12, and in Tables 5, 6, 13 and 16 2,616 monthly values and the summary
rows of Tables 5 and 6. The same check covered Equations 20 and 24 to 27, the class boundaries of Table 11,
the near-normal and 0.15 passages (p. 35) and the zero-candidate rule (p. 39).

**Month-to-month check.** Written on 2026-12-29, after every result here was known. It changes no count and
corrects no cell. Tables 13 and 16 have no printed sums, but each X must follow from the X printed before it
and the d of its month: `0.897 X(i-1) + Z/3` if the spell goes on, or `Z/3` if X starts again from zero.

* **Result.** 1,266 of 1,306 steps agree within 0.02, the tolerance fixed earlier for X: 896 of 911 for western
  Kansas and 370 of 395 for central Iowa. The tests pin the other 40.
* **What it can see.** A slip of 0.03 in one X, or of 0.10 in one d, breaks a step in over 99% of the cells
  tested. It sees about 60% of slips of 0.02 in X and almost none of 0.01.
* **The 40 months.** An AI tool compared the X and the d of each with the page images again. All match the
  print. In 25 of them the next printed X follows from the printed one, so Palmer's own calculation used it.

| Months | Cause |
| --- | --- |
| Kansas, April 1887 | The sign of X is misprinted |
| Kansas, June 1889, June 1890, July 1891 | The slips of Table 12 listed above |
| Kansas, October and November 1909 | October prints 0.33 where 0.07 fits the months on both sides |
| Kansas, the other 9 | Slips of 0.03 to 0.58, all but one carried forward; see the categories below |
| Iowa, November 1931, August 1957 | The two misprinted departures listed above. With 4.85, November 1931 is still 0.09 above the calculation, like the ten months before it |
| Iowa, September 1930, August 1958, December 1960 | The printed d does not give the printed X; see the list above |
| Iowa, April 1935 | No slip: a dry candidate that began in March gives -0.629 for the printed -0.63 |
| Iowa, January to October 1931 | Ten months in a row, 0.07 to 0.24 above the calculation; cause not established |
| Iowa, the other 9 | 0.02 to 0.33 in size; cause not established |

**Which check covers which cells.**

| Cells | Two passes | Author | Printed arithmetic | Month to month |
| --- | --- | --- | --- | --- |
| Tables 1, 2, 3, 4, 9, 12 | yes | yes | most columns; see the limits below | no |
| Table 5 for 1887-1957 and Table 6 for 1931-1957 (1,176 cells) | yes | yes | column sums | yes |
| Table 5 for 1958-1962 and Table 6 for 1930 and 1958-1962 (132 cells) | yes | yes | none | yes |
| Tables 13 and 16 (1,308 cells) | yes | yes | 40 months, against Table 12 | yes, except the first month of each |

**Corrections to the pre-registered bounds, made after the first run.** Two bounds omitted a
rounding that the paper itself documents, and one count was mis-stated; the tolerances (0.01,
0.02) are unchanged.

* H4: Table 4's footnote says column 10 is `col 6 + col 7 + col 8 - col 9`, so the printed
  P-hat is the sum of four products each rounded to 0.01. The first-run bound left those four
  roundings out, so June 1933 measured 0.0142 against 0.0066 and missed by 0.0076; the committed
  bound adds `4 x 0.005`. The audit already confirms the footnote holds. The first-run bound is exceeded in 8 of
  the 36 months: June 1932, May, June and August 1933, and March, April, August and September 1934 (May 1933
  by only 0.00005). Counted post hoc on 2026-12-31; none exceeds the committed bound.
* H2: the rule above takes only the rounding of the means. The test, committed with the first results,
  also allows for the four-place rounding of the printed coefficient (0.00005). Without it 90 of the 92
  values lie inside, not 91: western Kansas September beta, printed 0.0009, falls below 0.000908. This
  item was missing here until 2026-12-29.
* H2: the number of coefficient-months whose interval is defined is 92 (not the 93 first
  written down).

**Per stage** (`tests/test_palmer_literature.py`, marker `validation`):

| Stage | Outcome |
| --- | --- |
| H1 water balance | One month from the printed start state: reproduced within 0.01 in in 33 of 36 months. 1933-08 (0.012), 1934-05 (0.0201) and 1934-07 (0.0124) are not. Print rounding fully explains none of them: the printed inputs of 1933-08 allow a loss of 1.1168 to 1.1304 against the printed 1.11, 1934-05 exceeds its print-rounding bound of 0.016, and 1934-07 only just exceeds its bound of 0.0115. In all three the printed loss is smaller than `(PE - P) S'u / AWC` computed from the printed values; cause not established. Carrying the library's own state over the 36 months drifts from the print by up to 0.0286 (S'u, July 1934), as expected when 72 inputs are rounded to 0.01. |
| H2 coefficients | 91 of 92 testable Table 3 values lie inside the interval implied by Table 2's rounded means, widened by Table 3's own four-place rounding (75 of the 92 intervals are narrower than 0.02, so informative). Western Kansas May beta prints 0.1155; R = 0.38 and PR = 3.36 allow at most 0.1148. |
| H3 K normalization | Reproduced for both regions within the propagated bound (largest difference 0.0053, western Kansas). Equation 26 for K' from Table 2's means and Table 9's D-bar holds in 23 of 24 months; central Iowa December prints 1.55 where the means give 1.566 (0.016 against a bound of 0.013). |
| H4 P-hat, d, Z | Reproduced for all 36 months within the propagated bound (largest differences: P-hat 0.0142, d 0.0142, Z 0.0272). |
| H5 X, pdi.f lineage | Within 0.02 of the printed X in 32 of 40 months. The other eight (1889-06, 1889-07, 1890-06 to 1890-10, 1891-07) follow from the three printing inconsistencies: with Z set to three times the printed Z/3 that the printed recursion used in June 1890 and July 1891, and June 1889 X1 taken as 0.95 + 0.25, every month is within 0.02. The set of eight is defined by that tolerance: November and December 1890 (0.016 and 0.0197) are also downstream of the June 1890 Z/3 slip but fall inside it. |
| H6 X, Wells lineage | Differs from the printed X in 7 further months where pdi.f agrees (1889-02 to 1889-05, 1890-01 to 1890-03). Switching only the establishment threshold in a copy of the pdi.f recursion (mechanism E of #1631) reproduces the Wells series within 1e-9 on this input. |
| H7 full tables, main benchmark | Within 0.02 of the printed X in 789 of 912 western Kansas months from the d of Table 5. |
| H7 full tables, secondary | Within 0.02 of the printed X in 235 of 396 central Iowa months from the d of Table 6, and in 245 of 396 with the two misprinted departures corrected. |
| H7 establishment threshold | Where the pdi.f and Wells recursions differ by more than 0.02, the printed X is nearer the pdi.f recursion in 56 of 56 western Kansas months, and in 22 of 32 central Iowa months with the two misprinted departures corrected (9 of 19 as printed). |

**Kansas misses by the categories above.** 15 slips that persist account for 111 of the 123 months.
The largest are -0.88 (November 1948), +0.40 (August 1952), +0.35 (July 1891) and +0.20 (April 1911);
the other eleven are at most 0.10. With each carried forward, 12 months are left: one sign misprint (April 1887, -0.84 for
+0.84), seven selections (February 1910, October and November 1911 and December 1914, where Palmer
keeps X3, and February to April 1932, where he keeps X1), three at the end of the record (October to
December 1962) and one unexplained cell (October 1909, 0.33 for 0.07). It fits none of these categories; the
month-to-month check shows that the next month does not use the printed 0.33.

**The establishment threshold.** On the same Z the Wells recursion is within 0.02 in 735 Kansas
months. For Iowa the printed X is nearer the pdi.f recursion in 9 of the 19 months where the two
differ as printed, and in 22 of 32 as corrected. The recursions differ in more than the threshold, so this is not a test of it alone.

**How the Iowa misses are spread.** With the two departures corrected, the 151 months outside 0.02 form 12 runs of
consecutive months. Five runs of 13 months or longer hold 126 of them; the other seven, of one to eight months, hold 25.
Counted post hoc on 2026-12-31.

| Run | Months |
| --- | ---: |
| September 1930 to May 1933 | 33 |
| April 1942 to July 1945 | 40 |
| October 1947 to October 1948 | 13 |
| August 1958 to August 1960 | 25 |
| December 1960 to February 1962 | 15 |

**Against the drafts.** The Kansas count equals the draft count. For Iowa the draft gave 236 and 246:
it used a tolerance of 0.0201, and July 1945 differs by 0.02003.

Limits of the transcription audits: they catch gross slips, not last-digit ones (a 0.01 error
goes unnoticed in most Table 1 and Table 4 cells). Some columns are unconstrained or only
partly constrained: `t_f` in Tables 1 and 2, Table 1's `delta_ss_in` and `delta_su_in`
(audited only as their sum), Table 3 column `k` for central Iowa (no printed d to test it
against), Table 4 `pro_in` and, for the most part, `pr_in` (gamma and beta are small), and
Table 12 `v`, `pe_pct` and the X1/X2/X3 cells printed as 0. For those the guards are the blind
second pass and the author's check of 2026-12-29; the checksum detects later edits to the CSVs, not a slip already present when the
digest was recorded. The Table 12 count of 32 matching months depends on the 0.02
tolerance: November and December 1890 (0.016, 0.0197) are inside it and October 1890 (0.0210)
is not.

Added on 2026-12-24 (#1644), after the results above were known: the library's own Equation 26,
fed Table 2's means and Table 9's D-bar, gives the printed K' in the same 23 of 24 months; Table 2
satisfies `PR + S' = AWC` exactly and `P = ET + R + RO - L` within its rounding; and the pdi.f
recursion reproduces Table 2 of Alley (1984), a second author's worked example: started so that the
first month has the printed X, it gives the printed X of the other 12.

Seventeen of the 92 coefficient intervals are wider than 0.02 (the test's `informative`
counter pins the other 75), so H2 does not constrain a last-digit transcription slip in those
cells.

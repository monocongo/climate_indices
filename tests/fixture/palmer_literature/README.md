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
| `table9_k_factors.csv` | Table 9 (p. 25) | D-bar, K', D-bar K' and K for western Kansas and central Iowa (the two regions that Tables 2 and 3 also cover), with the printed sums |
| `table12_severity_western_kansas.csv` | Table 12 (p. 31) | X1/X2/X3 spell recursion, western Kansas, April 1888 - July 1891 (40 months), every printed column |

Not transcribed: Tables 5-8 and 10-11 (departure series or worked months with no
inputs), Table 13 onward (X without inputs), and the other seven regions of
Table 9 (no matching means).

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

All were re-read at 600 dpi: the CSV matches the page.

| Where | Printed | Arithmetic from the neighbouring printed cells | Consequence |
| --- | --- | --- | --- |
| Table 4, April 1934, columns 8 and 9 | gamma PRO = 0.26, delta PL = 0.06 | gamma PRO = 0.0359 x 1.65 = 0.06; delta PL = 0.2688 x 0.95 = 0.26. `P-hat = 2.43` only holds with the two values swapped | Columns 8 and 9 are transposed in the print for that row. `P-hat`, `d`, `z`, `Z` are consistent. |
| Table 9, western Kansas, April and May, row K | 1.38 (April), 1.54 (May) | `17.67 K' / 15.41` gives 1.54 (April), 1.38 (May), which is also what Table 3 column 7 prints | The K values for April and May are transposed in Table 9. Table 3 is used as the reference. Table 4's Z values agree with Table 3. |
| Table 9, western Kansas, February, row D-bar K' | blank | `0.43 x 1.92 = 0.83` | One illegible/omitted cell, left empty. |
| Table 12, June 1889, X1 | 1.10 | X1 (May) 0.95 + dX1 0.25 = 1.20 | X1 and X3 carry 1.10 forward, so the printed X3 from June 1889 onward is 0.10 below the value the corrected X1 gives (an offset decaying by 0.897 a month). |
| Table 12, June 1890, Z/3 | -0.94 | -2.92 / 3 = -0.97. Z itself is right: Table 5 d x Table 3 K = -2.28 x 1.28 = -2.92 | The printed dX2 (-0.84) uses -0.94, so the slip carries into X2 and then X3. |
| Table 12, July 1891, Z/3 | 1.74 | 4.22 / 3 = 1.41. Z itself is right: Table 5 d x Table 3 K = 3.06 x 1.38 = 4.22 | The printed dX3 (1.46) and X3 (4.21) use 1.74, so the slip carries into X3. |

The two Table 5 departures were read from the scan (p. 16) for this check; Table 5 itself is not transcribed here.
An earlier version of this list named Z as the wrong value in those two rows.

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

Table 12 is a mid-series excerpt. Palmer states that March 1888 had Z = +0.81 and
X = +0.27. The test therefore starts the series in January 1888 with Z = 0, 0, 0.81;
that prefix is modelled, not printed, and only April 1888 onward is compared.
A month is excluded from the H5 count only if it is downstream of one of the
three printed inconsistencies above, and every excluded month is named in the test.

## Verification result

**Transcription.** Pass 1 and the blind pass 2 agree on all 2,600 cells (six files, no
disagreement), and both found the same printing oddities independently.

**Corrections to the pre-registered bounds, made after the first run.** One bound omitted a
rounding that the paper itself documents, and one count was mis-stated; the tolerances (0.01,
0.02) are unchanged.

* H4: Table 4's footnote says column 10 is `col 6 + col 7 + col 8 - col 9`, so the printed
  P-hat is the sum of four products each rounded to 0.01. The first-run bound left those four
  roundings out, so June 1933 measured 0.0142 against 0.0066 and missed by 0.0076; the committed
  bound adds `4 x 0.005`. The audit already confirms the footnote holds.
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

Limits of the transcription audits: they catch gross slips, not last-digit ones (a 0.01 error
goes unnoticed in most Table 1 and Table 4 cells). Some columns are unconstrained or only
partly constrained: `t_f` in Tables 1 and 2, Table 1's `delta_ss_in` and `delta_su_in`
(audited only as their sum), Table 3 column `k` for central Iowa (no printed d to test it
against), Table 4 `pro_in` and, for the most part, `pr_in` (gamma and beta are small), and
Table 12 `v`, `pe_pct` and the X1/X2/X3 cells printed as 0. For those the guard is the blind
second pass; the checksum detects later edits to the CSVs, not a slip already present when the
digest was recorded. The Table 12 count of 32 matching months depends on the 0.02
tolerance: November and December 1890 (0.016, 0.0197) are inside it and October 1890 (0.0210)
is not.

Added on 2026-12-24 (#1644), after the results above were known: the library's own Equation 26,
fed Table 2's means and Table 9's D-bar, gives the printed K' in the same 23 of 24 months; Table 2
satisfies `PR + S' = AWC` exactly and `P = ET + R + RO - L` within its rounding; and the pdi.f
recursion reproduces Table 2 of Alley (1984), a second author's worked example, in all 13 months.

Seventeen of the 92 coefficient intervals are wider than 0.02 (the test's `informative`
counter pins the other 75), so H2 does not constrain a last-digit transcription slip in those
cells.

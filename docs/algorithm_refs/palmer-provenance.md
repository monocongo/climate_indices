# Palmer Provenance Record

This page traces each step of the Palmer computation to the published equation
or reference-code statement the implementation follows, and to the Python and
Rust functions that realize it. It does not change or re-validate the algorithm;
the validation status is in {doc}`palmer` and `VALIDATION.md`.

[#1765](https://github.com/monocongo/climate_indices/issues/1765) replaced the
self-calibrating path. Rows 23-26 describe the new one. The rows for the earlier
one, used up to v3.4.1, are in [this page at that tag](https://github.com/monocongo/climate_indices/blob/v3.4.1/docs/algorithm_refs/palmer-provenance.md).

Line numbers are at commit `46481c48`; function names are the stable handle.
Source ids, URLs and the SHA-256 digests of local copies (`pdi.f` among them) are
in the manifest `docs/research/reference-papers/sources/sources.yaml`.
`scpdsi.cpp` line numbers refer to the original C++ in `scPDSI.zip`, SHA-256
`52ceeb4287396e969556548bd8c2c12baa95bf14f80a92e366f6aeaef24e30ba`
(`docs/research/reference-papers/scpdsi-decisions.md`).
Where and from what the two recursions were written, and what may be said about
their terms, is in [Provenance and licence statement](#provenance-and-licence-statement).

## How to read the table

**Status**

- **V**: the formula was read in a source text opened for this record.
- **R**: taken from reference code that was opened; no primary text for this step was located.
- **V+R**: both.
- **S**: described only in a secondary source or an official description, not a primary paper.
- **M**: decided by the maintainer in the
  [specification](https://github.com/monocongo/climate_indices/blob/main/docs/design/scpdsi-clean-room-spec.md) (an `OC-` number), because the papers
  do not settle it.
- **U**: no opened source supports the step. Every U row is listed under
  [Unresolved rows](#unresolved-rows).

**Sources opened for this record**

| Short name | What was read | Location |
| --- | --- | --- |
| Palmer 1965 | Palmer, W. C. (1965), *Meteorological Drought*, U.S. Weather Bureau Research Paper No. 45; the NCEI scan, read from page images. Page numbers are the printed ones. | `ncei.noaa.gov/monitoring-content/temp-and-precip/drought/docs/palmer.pdf` |
| Alley 1984 | Alley, W. M. (1984), The Palmer Drought Severity Index: limitations and assumptions, *J. Climate Appl. Meteor.* 23, 1100-1109; scanned copy, read from page images. | local copy |
| Karl 1986 | Karl, T. R. (1986), The sensitivity of the Palmer Drought Severity Index and Palmer's Z-index to their calibration coefficients including potential evapotranspiration, *J. Climate Appl. Meteor.* 25, 77-86; scanned copy, read from page images. | local copy |
| Heddinghaus and Sabol 1991 | Heddinghaus, T. R., and Sabol, P. (1991), A review of the Palmer Drought Severity Index and where do we go from here? *Preprints, 7th Conf. on Applied Climatology*, AMS, 242-246; scanned copy, read in full on 2026-12-23. The NCEI readme cites it. | `ncei.noaa.gov/monitoring-content/temp-and-precip/drought/docs/heddinghaus-sabol-pmdi-article.pdf` |
| Jacobi 2013 | Jacobi, J., Perrone, D., Duncan, L. L., and Hornberger, G. (2013), A tool for calculating the Palmer drought indices, *Water Resour. Res.* 49, 6086-6089; read in full on 2026-12-19, without its supporting information. Used for D1 only. | local copy |
| Wells 2004 | Wells, N., Goddard, S., and Hayes, M. J. (2004), A self-calibrating Palmer Drought Severity Index, *J. Climate* 17, 2335-2351; text and page images. | local copy |
| Heim 2002 | Heim, R. R., Jr. (2002), A review of twentieth-century drought indices used in the United States, *Bull. Amer. Meteor. Soc.* 83, 1149-1165. A secondary source, used for the PMDI description only. | local copy |
| Wells C++ (Sibada port) | `src/pdsi.cpp`, `src/pdsi_ext.cpp`, `src/pdsi.h` and `R/scpdsi.R` of `Sibada/scPDSI` 0.1.3 (GPL-3), commit `10f8c3b`. Read for this record; no source file is vendored. It is a port of the Wells, Goddard and Hayes C++, not the original. The self-calibrating path up to v3.4.1 was written with reference to it (see the [statement](#provenance-and-licence-statement)). | `github.com/Sibada/scPDSI` |
| NCEI readme | `divisional-readme.txt` of the nClimDiv monthly files: the PDSI, PHDI, PMDI definitions and the 1931-1990 calibration statement. | `ncei.noaa.gov/monitoring-content/data/us/climdiv/monthly/current/divisional-readme.txt` |
| `pdi.f` | NCEI's public Fortran (2013-04-03, 899 lines), read in full and compiled outside the repository for the comparison in D9. drought.gov: "not an exact copy of what is run on NCEI's internal servers, but represents general use version approved for public release", furnished "as is"; no licence is stated. Not vendored. | `ncei.noaa.gov/pub/data/nidis/software/ncei/palmer/pdi.f` |
| Wells C++ (original) | `src/scpdsi.cpp` (v2.0, 5,179 lines) and the manual, from the authors' distribution. Read only. No licence is stated in the zip or the manual. Its header says it derives from NCDC `pdsi.f` and `palmcode.f`. | `greenleaf.unl.edu/downloads/scPDSI.zip` |

**Source not opened.** Karl and Knight (1985).

## Steps

### 1. Potential values and water balance

| # | Step | Source | Python | Rust | Deviation or note | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | PE (potential evapotranspiration) | Palmer 1965 p. 7: PE is "Thornthwaite's potential evapotranspiration term"; Alley 1984 p. 1101 and Karl 1986 p. 78 say the same. `pdi.f` computes it internally (294-315): Thornthwaite from the fitted `B`, `H` and `TLA` of `soilcnst.asc`, 0 at or below 32 °F, a separate form at or above 80 °F, and a Julian leap rule (280) that gives February 1900 29 days | Input to the Palmer functions. Thornthwaite: `drought/eto.py:eto_thornthwaite` | `eto.rs:thornthwaite` | The Palmer code accepts any PE series; it does not compute PE. The committed `pet.npy` fixtures equal `pdi.f`'s single-precision PE, Julian February 1900 included (D9). They use the constants of `soilcnst.asc`, dated 1998. NCEI later published `soilconstdiv.`, dated 2024-01-22 (`ncei-soilconstdiv-2024` in `sources.yaml`): `B` and `H` differ in all 344 divisions, the capacities and `TLA` in none. | V+R |
| 2 | Layer capacities | Palmer 1965 p. 8: 1 in. surface layer, remainder underlying (6 = 1 + 5 in Kansas, 10 = 1 + 9 in Iowa). Alley 1984 p. 1101: 25 mm in the surface layer. Wells C++ `CalcActual` (`pdsi.cpp:2959`, `2966`). `pdi.f` 228, 237-240: the input `WCBOT` is the underlying layer; `WCTOP = 1.0`, `WCTOT = WCBOT + WCTOP`; both layers start full | `AWCTOP = 1.0` (`palmer.py:30`); `_get_awc_bot` = `max(awc - 1, 0)` (111) | `awc_bottom` (`palmer.rs:33`) | `awc` is the total, so `awc = WCBOT + 1`. The sources do not address `awc < 1`. The code still starts the surface layer at 1.0. See D1. | V+R |
| 3 | Actual loss, recharge, runoff, ET; layer update | Palmer 1965 p. 7, Eqs. (1) and (2): `Ls = S's or (PE - P)`, whichever is smaller; `Lu = (PE - P - Ls)·S'u/AWC`, `Lu <= S'u`; no runoff until both layers are at capacity. Alley 1984 p. 1101 states the same rules. Wells C++ `CalcActual` (`pdsi.cpp:2945-3016`). `pdi.f` 331-379 | `_calc_recharge` (143), `_calc_water_balances` (348) | `recharge` (61), `water_balance` (215) | Vectorized with `np.where`. UL divides by `awc_bot + AWCTOP = max(awc, 1)` (`palmer.py:202`, `palmer.rs:90`), as `pdi.f` does (`WCTOT`, 372); Palmer 1965 Eq. (2), Alley 1984 Eq. (2) and the Wells C++ `CalcActual` divide by `AWC`. The forms agree for the AWC values in use (`>= 1` in); see D1. | V+R |
| 4 | PR, potential recharge | Palmer 1965 p. 10, Eq. (3): `PR = AWC - S'`. Alley 1984 p. 1101, Eq. (1): `PR = AWC - (Ss + Su)`. Wells C++ `CalcPR` (`pdsi.cpp:2913`). `pdi.f` 290: `PR = WCBOT + WCTOP - SP` | `pr = awc_bot + AWCTOP - sp` (`palmer.py:363`) | `water_balance` (`palmer.rs:276`) | The `pdi.f` form. Equals `AWC - S'` when `awc >= 1`. | V+R |
| 5 | PRO, potential runoff | Palmer 1965 p. 11, Eq. (5): `PRO = AWC - PR = S'`; footnote 1 notes the author would now prefer `PRO = 3P - PR`. Alley 1984 p. 1101, Eq. (3), repeats that remark. Wells C++ `CalcPRO` (`pdsi.cpp:2922`). `pdi.f` 289: `SP = SS + SU` | `sp = ss + su` (`palmer.py:362`) | `water_balance` (`palmer.rs:275`) | None. | V+R |
| 6 | PL, potential loss | Palmer 1965 p. 10, Eq. (4): `PL = PLs + PLu`, `PLs = PE or S's` whichever is smaller, `PLu = (PE - PLs)·S'u/AWC`. Alley 1984 p. 1101, Eq. (2), is the same. Wells C++ `CalcPL` (`pdsi.cpp:2931-2939`) divides by `AWC` and caps at `PRO`. `pdi.f` 319-324 divides by `WCBOT + WCTOP` and caps at `SP` | `_calc_potential_loss` (122): divides by `awc_bot + AWCTOP` and caps at `ss + su` | `potential_loss` (`palmer.rs:40`) | **Follows `pdi.f`; differs from Palmer, Alley and the Wells C++ when `awc < 1`**: the denominator is `max(awc, 1)`, not `awc`. See D1. | V+R |

### 2. CAFEC coefficients, departures, Z-Index

| # | Step | Source | Python | Rust | Deviation or note | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 7 | α, β, γ, δ | Palmer 1965 p. 11 Eq. (6) `α = ET̄/PE̅`; p. 13 Eqs. (7)-(9) `β = R̄/PR̄`, `γ = RO̅/PRO̅`, `δ = L̄/PL̅`; p. 12 footnote 4: when ET̄ and PE̅ are both zero, α = 1, and α = 0 only when ET̄ = 0 and PE̅ > 0. Alley 1984 p. 1101, Eq. (4); Karl 1986 p. 78, Eqs. (6)-(9). Wells C++ `CalcWBCoef` (`pdsi.cpp:3022-3058`). `pdi.f` 441-481 | `_calc_cafec_coefficients` (401), `_calc_cafec_ratio` (224) | none (Python only) | Sentinels: both sums zero gives 1.0 for α, β, γ and 0.0 for δ; denominator zero with numerator nonzero gives 0.0. Same as `CalcWBCoef` and `pdi.f`. Palmer states the rule for α only. | V+R |
| 8 | CAFEC precipitation P̂ | Palmer 1965 p. 14, Eqs. (10)-(14): `P̂ = α·PE + β·PR + γ·PRO - δ·PL`. Alley 1984 p. 1101, Eq. (5); Karl 1986 p. 78, Eqs. (1)-(5). Wells C++ `Calcd` (`pdsi.cpp:1923`). `pdi.f` 518-519, 568-572 | `_calc_cafec_zindex` (489) | `CafecInputs::cafec` (`palmer_zindex.rs:78`) | The code fixes the summation order so tests can pin it. | V+R |
| 9 | Moisture departure d | Palmer 1965 p. 15, Eq. (15): `d = P - P̂`. Alley 1984 p. 1101, Eq. (5); Karl 1986 p. 78, Eq. (10). Wells C++ `Calcd`. `pdi.f` 520, 573 | `_calc_cafec_zindex` (512) | `raw_zindex` (`palmer_zindex.rs:211`) | None. | V+R |
| 10 | D̄ and K′ | Palmer 1965 p. 24 (Fig. 3) and p. 25 Eq. (26): `K′ = 1.5·log10[((PE+R+RO)/(P+L) + 2.80)/D̄] + 0.50`, D̄ the monthly mean of \|d\|. Wells 2004 p. 2337, Eq. (1), gives the same form. Wells C++ `CalcK` (`pdsi.cpp:2042-2056`). `pdi.f` 488 (the T ratio from the calibration sums, no zero guard), 516-527 | `_calc_zindex_factors` (413), `_calc_k_prime_and_dbar` (425; K′ at 451) | `k_prime_and_dbar` (`palmer_zindex.rs:138`) | The 2.8 is inside the logarithm. **Karl 1986 p. 78, Eq. (13), prints `+ 2.8·D̄⁻¹` outside the logarithm**; the code follows Palmer and Wells. See D8. The T ratio stays in Python. The Sibada R wrapper sets 1.5, 2.8, 0.5 (`R/scpdsi.R:17-19`). A zero D̄ gives K′ = 0.5 in the C++ (`pdsi.cpp:2053`); the Rust returns inf/NaN with no substitution (`palmer_zindex.rs` doc comment). | V+R |
| 11 | K, the 17.67 scaling | Palmer 1965 p. 26, Eq. (27): `K = (17.67 / ΣD̄K′)·K′`; the 17.67 is the mean annual `ΣD̄K′` over the nine areas of Table 9 (p. 25). Wells 2004 p. 2337, Eq. (2), and Alley 1984 p. 1101, Eq. (7); Karl 1986 p. 78, Eq. (12). Wells C++ `CalcOrigK` (`pdsi.cpp:2156`), constant `R/scpdsi.R:21`. `pdi.f` 524-531 | `_calc_kfactors` (454; 17.67 at 474) | none (Python only) | The sum is taken over a contiguous transpose to avoid a 1-ULP strided-reduction difference (`palmer.py:464-472`). | V+R |
| 12 | Z-Index | Palmer 1965 p. 19, Eq. (19): `z = d·k`. Wells 2004 p. 2337, Eq. (3); Alley 1984 p. 1101, Eq. (6); Karl 1986 p. 78, Eq. (11). `pdi.f` 574 | `_calc_raw_zindex` (516) | `raw_zindex` (`palmer_zindex.rs:211`) | None. | V+R |

### 3. Duration factors and the three candidate indices

| # | Step | Source | Python | Rust | Deviation or note | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 13 | Standard duration factors p = 0.897, q = 1/3 | Palmer 1965 p. 21 Eq. (20) `X = Σz/(0.309t + 2.691)`; p. 22 Eq. (24) `ΔX = z/3 - 0.103·X(i-1)`, Eq. (25) `X = X(i-1) + z/3 - 0.103·X(i-1)`. Wells 2004 p. 2337, Eq. (4): `Xi = 0.897·X(i-1) + (1/3)·Zi`; p. 2342 Eqs. (18)-(20) generalize it | `_palmer_pdi.py`: `_PALMER_P = 0.897`, `_PALMER_Q = 1/3`; `PdiDurationFactors.from_defaults` gives m = (1-p)/q, b = p/q | `palmer_pdi.rs:carry` (48) | Palmer's page prints 0.103, 0.309, 2.691 and 1/3; Wells 2004 prints 0.897. Wells Eq. (19) gives `p = 1 - m/(m+b)` and Eq. (20) `q = C/(m+b)`, with `m = -1.236`, `b = -10.764`, `C = -4` for Palmer's values (p. 2342). The Sibada R wrapper sets `PDSI.p = 0.897`, `PDSI.q = 1/3` (`R/scpdsi.R:13-14`). `pdi.f` writes the literals `.897` and `/3.` (650, 658, 673, 729); the code's `b/(m+b)` differs from them only in the last bits (D9). | V+R |
| 14 | X1 (wet candidate), X2 (dry candidate), X3 (established spell) | Palmer 1965 p. 32: X3 is "reserved for... any wet spell or any drought which has become definitely established; i.e., X1 >= 1.00 or X2 <= -1.00". Alley 1984 p. 1103 gives the same ±1.00. **Wells 2004 p. 2337: "A spell becomes established when it reaches the threshold of ±0.5"**, because values between -0.5 and 0.5 are "normal". Wells C++ `ChooseX` (`pdsi.cpp:3581-3649`) and `CalcOneX` (`pdsi.cpp:2400`). `pdi.f` 658-705: `PX1 >= 1.` or `PX2 <= -1.` with `PX3 = 0` | `_statement_200` (`_palmer_pdi.py:360`, promotes at ±1) | `statement_200` (`palmer_pdi.rs:229`) | **The papers give two establishment thresholds**: ±1.0 in Palmer and Alley, ±0.5 in Wells. See D3. In the month X1 establishes a spell, `pdi.f` leaves `PX2` unassigned (658-670) and the code reproduces it; see D9. | V+R |
| 15 | Wet/dry duration factors | Wells 2004 p. 2342: "two sets of duration factors, one each for dry periods and wet periods, are required for each location"; Eqs. (18)-(20). Wells C++ `CalcOneX` (`pdsi.cpp:2416-2424`): `X3 >= 0` uses the wet factors | `_select_duration_factors` (`_palmer_pdi.py:191`); x3 == 0 uses the wet factors (`_palmer_pdi.py:194-196`) | `palmer_pdi.rs:select` (35) | Palmer 1965 has one pair of factors, and standard PDSI here uses one pair. The `X3 >= 0` tie-break is in the C++ only; Wells 2004 does not state it. | V+R |

### 4. Spell ending, backtracking, selection

| # | Step | Source | Python | Rust | Deviation or note | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | Z needed to end a spell, Ze | Palmer 1965 p. 29 Eq. (28) `Ze = -2.691·X(i-1) - 1.50` (drought); p. 30 Eq. (31) `Z = -2.691·X(i-1) + 1.50` (wet). Alley 1984 p. 1103, Eqs. (12) and (13). Wells C++ `CalcOneX` (`pdsi.cpp:2441`): `ZE = (m+b)(wd·0.5 - c·X3)`, which equals `0.5·wd·(m+b) - b·X3`. `pdi.f` 620 (wet) and 630 (drought) | `_statement_180` (`_palmer_pdi.py:442`; Ze at 458) and `_statement_170` (463; Ze at 479) | `statement_180` (`palmer_pdi.rs:309`), `statement_170` (323) | With p = 0.897 and q = 1/3 the pdi form reproduces ±1.50. The statement numbers 170-220 are `pdi.f`'s own labels (170 at 615, 180 at 625, 190 at 638, 200 at 658, 210 at 725, 220 at 745), each verified against the code's function of that name. Wells 2004 says how backtracking works is "beyond the scope of this study" (p. 2337) and gives no Ze equation. | V+R |
| 17 | Effective wetness/dryness U | Palmer 1965 p. 29 Eq. (29) `Uw = Z + 0.15` (ending a drought); p. 30 Eq. (32) `Ud = Z - 0.15` (ending a wet spell). Alley 1984 p. 1103, Eq. (15) and the unnumbered wet-spell form. Wells C++ `CalcOneX` (`pdsi.cpp:2443`): `newV = Z - wd·(m·0.5) + ...`. `pdi.f` 615, 625 | `Uw = z + 0.15` (`_palmer_pdi.py:447`), `Ud = z - 0.15` (468) | `statement_180`/`170` | The published 0.15. The Wells C++ uses `0.5·m` (0.1545 for the standard m), which Wells 2004 does not describe. See D5. | V |
| 18 | Probability a spell has ended, Pe | Palmer 1965 p. 29 Eq. (30): `Pe = ΣU / (Ze + ΣU - U) × 100 = 100V/Q`, with `ΣU = 0` if negative; footnote 7. Alley 1984 p. 1103, Eq. (14); Karl 1986 pp. 81-83 describes Pe. Wells C++ `CalcOneX` (`pdsi.cpp:2442-2462`); `Prob >= 100 - tolerance` ends the spell. `pdi.f` 638-651, with exact `PRO.EQ.100.` and `PPR.GE.100.` | `_statement_190` (`_palmer_pdi.py:420`; Q 427, Pe 429) | `statement_190` (`palmer_pdi.rs:287`) | The library applies no tolerance. | V+R |
| 19 | Backtracking, assignment of X | Palmer 1965 p. 33: while X3 is 0, X takes X1 or X2 according to which reached zero first, applied back through the period. Alley 1984 p. 1104: "(i) assign X = X1 until X1 = 0; (ii) then assign X = X2 until X2 = 0; (iii) repeat steps (i) and (ii) until a month was reached which already had an X value assigned". Wells C++ `Backtrack` (`pdsi.cpp:3562-3578`) and `ChooseX` (3626-3640). `pdi.f` ASSIGN (792-855) and label 240 (754-766) | `_backtrack_assigned_values` (`_palmer_pdi.py:245`), `_flush_spells` (270), `_assign` (299), `_finish_up` (540) | `backtrack` (`palmer_pdi.rs:156`), `flush` (178), `assign` (192), `finish_up` (380) | The end-of-record flush rewrites only the months still pending. `pdi.f` never resets the main program's `k8max` (ASSIGN's `k8max = k8` at 851 sets a local), so it re-flushes months a closed spell had resolved; the code stopped reproducing that in #1665 (ADR-0030) and `pdi.f` still does; see D9. Code uses exact-zero comparisons where the C++ uses `tolerance` in `Backtrack` (`pdsi.cpp:3575`); see {doc}`palmer` "Exact-zero comparisons". | V+R |
| 20 | PDSI selection | Palmer 1965 p. 33 (rule above). Alley 1984 p. 1104 and Wells 2004 p. 2337: with no established spell, the PDSI is X1 or X2, "whichever has the largest absolute value"; with an established spell it is X3. NCEI readme: "Only one value is selected as the PDSI drought index for the month." `pdi.f` CASE (875-880) | `_record_index_values` (`_palmer_pdi.py:222`) | `palmer_pdi.rs:record` (147) | None of the opened papers says which of X1 and X2 wins a tie in absolute value; `pdi.f` CASE gives X1 (879). See D2. `_record_index_values` only stores what backtracking assigned (row 19); the largest-\|X\| comparison is in `_case` (`_palmer_pdi.py:211`) and supplies the near-real-time PMDI. | V |
| 21 | PHDI | Karl 1986 p. 83: the PHDI "does not change sign until Pe equals 100%, and it only differs from the actual value of the PDSI when a series of months are encountered when 0 < Pe < 100%". Heim 2002 p. 1156: the X3 term "has come to be known as the Palmer Hydrological Drought Index". NCEI readme item 2. Wells C++ `getPHDI` (`pdsi.cpp:3982-3993`): PHDI = X3 when X3 is nonzero, else X. `pdi.f` 733-734, 761-763, 810-811, 843-845: the same rule | `_record_index_values` (`_palmer_pdi.py:236`); for `scpdsi()`, `_calculate_scpdsi_prepared` | `palmer_pdi.rs:record` | No source gives an equation labelled PHDI; the rule is `pdi.f`'s and the C++'s, consistent with Karl's and Heim's descriptions. Karl and Knight (1985), the cited PHDI atlas, was not opened. | V+R |
| 22 | PMDI | Heddinghaus and Sabol 1991 p. 243, in words, for an operational weekly index: the modification "takes the sum of the wet and dry terms after they have been weighted by their probabilities", and equals the PDSI when the probability is 0% or 100%. Heim 2002 p. 1156: the NWS modification "allows computation of the PDSI operationally by taking the sum of the wet and dry terms after they have been weighted by their probabilities (P and 100% - P, where P = the probability that the spell is over)", citing Heddinghaus and Sabol (1991). NCEI readme item 4: "a weighted average of the wet and dry index terms, using the probability as the weighting factor". Wells C++ `getWPLM` (`pdsi.cpp:3945-3980`). `pdi.f` CASE (861-899) | `_case` (`_palmer_pdi.py:203`), also for `scpdsi()` | `palmer_pdi.rs:case` (64) | **Tie behaviour matches `pdi.f` and `getWPLM`; tolerance behaviour differs from `getWPLM` only**; see D2. `pdi.f` gives every month flushed at the end of the record the final month's PMDI; the library gives each month its own ([#1666](https://github.com/monocongo/climate_indices/issues/1666), ADR-0030); see D9. Alley 1984 p. 1104 describes an earlier operational rule, from a 1983 personal communication with Heddinghaus: X3 when 0 < Pe <= 50, else the X1 or X2 of opposite sign to X3; that rule is not the weighted average and is not implemented. Heddinghaus and Sabol 1991 p. 243 describe the same rule for a drought, as the "previous system" at the Climate Analysis Center: X3 up to 50%, X1 above it. Their paper gives no rule for X3 = 0 and no tie rule; those are `pdi.f`'s. Neither function cites it. | V+R |

### 5. Self-calibrating replacements (Wells et al. 2004)

The code is `drought/_palmer_selfcal.py`, written from Wells 2004, Palmer 1965 and the
[specification](https://github.com/monocongo/climate_indices/blob/main/docs/design/scpdsi-clean-room-spec.md), whose step numbers its comments give.

| # | Step | Source | Python | Rust | Deviation or note | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 23 | K replacement: K′ from the local climate, then K rescaled so that the 2nd and 98th percentiles of the calibration-period PDSI move to -4 and +4 | Wells 2004 p. 2337, Eq. (1), and p. 2339, Eqs. (8) and (9): `K = K′(-4.00 / 2nd percentile)` if d < 0, `K = K′(4.00 / 98th percentile)` if d >= 0; "the PDSI must first be calculated using Z = dK′"; f_e = 2% | `self_calibrated_palmer` (steps 1-3, 11 and 12), `_percentile` | none (Python on both backends) | The percentiles are taken of the calibration-period PDSI, not of Z. The paper names no percentile method; the code interpolates (OC-23). The index is computed again after the rescaling, so its percentiles are near -4 and +4, not exactly on them. | V+M |
| 24 | Self-calibrating duration factors | Wells 2004 pp. 2342-2345: separate wet and dry fits by least squares on the accumulated Z over several lengths, Eq. (21) `ΣZ = mt + b`; the line is shifted by changing only the y intercept (p. 2343); points are dropped from the long end until the correlation magnitude is at least 0.85, with at least four points (pp. 2344-2345); Eqs. (19)-(20) convert m and b to p and q | `self_calibrated_palmer` (steps 4 and 5), `_side_factors` (steps 6 to 9) | none (Python on both backends) | The paper gives neither the interval lengths (OC-05) nor the rule for the most extreme wet sum (OC-06). The code takes the largest wet sum, as it takes the smallest dry sum, and discards none. | V+M |
| 25 | The spell recursion with those factors | Wells 2004 p. 2342, Eqs. (18)-(20): `Xt = p·X(t-1) + q·Zt`, with the p and q of the kind of spell. The mechanics (X1, X2, X3, the end of a spell, backtracking) are Palmer 1965 pp. 28-33, because Wells 2004 leaves them out (p. 2337) | `index_from_anomalies` (step 10) | `palmer_selfcal.rs:index_from_anomalies` | A spell is established at ±1.0, as in Palmer (OC-13; see D3). X1 uses the wet pair, X2 the dry pair, and X3 the pair of its own sign (OC-14; see D6). The effective-moisture offset is Palmer's derivation with the fitted factors, `0.5·(1 - p)/q` (OC-15; see D5). With p = 0.897 and q = 1/3 the recursion equals the `pdi.f` recursion on Palmer's Table 12 (`tests/test_palmer_literature.py`). | V+M |
| 26 | Rescaling passes | Wells 2004 p. 2339: "the 2d and 98th percentile of PDSI values are used to compute K with (9), and then the PDSI is recomputed"; the step list on p. 2345 has the percentile step (5-6) once | `self_calibrated_palmer` (step 13); `scpdsi()` returns `rescale_passes = 1` | none (Python on both backends) | One pass, as in the paper, with the duration factors of the first calculation (OC-10). See D7. | V |

## Differences found while tracing

Each is recorded. Dispositions belong to the REFIMPL-24 discrepancy ledger.

**D1. AWC semantics and the PL and UL denominators.** `pdi.f` reads the
underlying-layer capacity `WCBOT` (228) and sets `WCTOP = 1.0` and
`WCTOT = WCBOT + WCTOP` (237-240). PL divides by `WCBOT + WCTOP` (322) and UL by
`WCTOT` (372). The repository's `awc` is the total, so `awc = WCBOT + 1`;
`tests/fixture/palmer_awc.json` equals `WCBOT + 1` for all 344 divisions.
`_calc_potential_loss` divides by `awc_bot + AWCTOP = max(awc, 1)`
(`palmer.py:139`, `palmer.rs:42`), as `pdi.f` does; Palmer 1965 Eq. (4),
Alley 1984 Eq. (2) and the Wells C++ `CalcPL` divide by `AWC`. The two agree for
the AWC values in use (`>= 1` in). UL divides by the same combined capacity
(`palmer.py:202`, `palmer.rs:90`), which `pdi.f` calls `WCTOT` (372), so the
`awc == 0` difference is closed (issue #1664). For `awc < 1` the underlying layer
starts empty and the loss stays zero, so no output value changes; the expression
then differs from Palmer Eq. (2), Alley Eq. (2) and the Wells `CalcActual`, as PL
does. NCDC's program once differed here. Jacobi et al. (2013, p. 6088) report that
it divided the underlying-layer loss by `AWC + 1`, where `AWC` is already the
combined capacity of both layers, and that it was changed in April 2013 to divide
by `AWC`. The public `pdi.f`, dated 2013-04-03, has the changed form. A comment
removed from this repository in 2023 (`2c2d2e62`) said the same. Jacobi et al. found
no justification for the extra inch. Reading a total capacity as `WCBOT` would
produce it, but that is an inference.

**D2. PMDI near-normal and tolerance rules.** With no established spell
(`x3 == 0`), `pdi.f` CASE returns `X1` unless `ABS(X2) .GT. ABS(X1)` (878-879),
and `getWPLM` returns `x1` unless `-x2 > x1 + tolerance`; both give a tie to `x1`.
`_case` and `_pmdi` (and `case` and `pmdi` in Rust) return `x2` only if
`|x2| > |x1|`, so an exact tie goes to `x1`, as in both references
([#1662](https://github.com/monocongo/climate_indices/issues/1662)). Alley 1984
and Wells 2004 say "largest absolute value" without a tie rule.
`pdi.f` compares the probability exactly with 0 and 100 (883), as the Python
does; `getWPLM` treats probabilities within `tolerance/100` of 0 or 1 as the
established case; the library does not apply that tolerance.

**D3. Spell-establishment threshold.** Palmer 1965 (p. 32) and Alley 1984
(p. 1103) establish a spell at X1 >= 1.00 or X2 <= -1.00, which the pdi lineage
follows. Wells 2004 (p. 2337) states ±0.5 as the threshold for the SC-PDSI. Both
are published; this is a method choice. `scpdsi()` used ±0.5 up to v3.4.1 and uses
Palmer's ±1.0 since #1765 (OC-13).

**D4. Citation error.** `self_calibration.py:3` named the third author of Wells
et al. (2004) "Wilhite"; every other mention says Hayes. Fixed in this PR.

**D5. The 0.15 constant.** Palmer 1965 and Alley 1984 print 0.15 in the
effective-moisture definitions. The Wells C++ uses `0.5·m`, which is 0.1545 for
the standard m. Wells 2004 does not describe the change, so it rests on the
reference code alone. The original C++ has the same `0.5·m` (`scpdsi.cpp:2819`),
so it is not an artefact of the port.
`scpdsi()` keeps half the fitted slope since #1765, for another reason: Palmer's own
derivation of 0.15 (p. 29) gives it when the fitted factors replace his (OC-15).

**D6. Wet intercept in the dry coefficient.** The Wells C++ computes the dry
carry coefficient with `wetb`, where Wells 2004 Eq. (19) would use the dry
intercept. The original C++ has it too (`scpdsi.cpp:3913`), so it is not an
artefact of the port. It is a candidate defect in the comparator lineage, for
REFIMPL-06. `scpdsi()` kept it up to v3.4.1 to match the oracle. Since #1765 the dry
coefficient uses the dry intercept, as Eq. (19) does.

**D7. Number of rescaling passes.** Wells 2004 describes one percentile rescale
(pp. 2339, 2345), and the original C++ `SCMonthlyPDSI` calls `Calibrate()` once
(`scpdsi.cpp:1825`). The three passes are the Sibada port's own
(`pdsi_ext.cpp:268-269`). `scpdsi()` followed the port up to v3.4.1, and REFIMPL-33
kept three passes for that code
([decision and measurement](https://github.com/monocongo/climate_indices/blob/main/docs/research/reference-papers/scpdsi-decisions.md)).
Since #1765 it makes one, as the paper does.

**D8. Karl 1986 prints K′ differently.** Karl 1986 p. 78, Eq. (13), shows
`K′ = 1.5·log10[(PE+R+RO)/(P+L)] + 2.8·D̄⁻¹ + 0.5`, with the 2.8 outside the
logarithm. Palmer 1965 Eq. (26) and Wells 2004 Eq. (1) put it inside, divided by
D̄, and the code follows them. The difference is probably typographic; it is
recorded so nobody "corrects" the code to Karl.

**D9. `pdi.f` fidelity.** The line-by-line and numerical comparison with `pdi.f` is
REFIMPL-46 ([#1661](https://github.com/monocongo/climate_indices/issues/1661)); its report is
[`pdi-f-fidelity.md`](https://github.com/monocongo/climate_indices/blob/main/docs/research/reference-papers/pdi-f-fidelity.md).

- **Agreement before the flush fixes.** On the 344 fixture divisions, against a
  double-precision `pdi.f` build run one division per process, the library agreed in every
  month. At the run commit (`8817318d`) the water-balance terms, the coefficients and K
  differ by at most 6.6e-12 and the departures by at most 3.3e-11 (report section 4.1). At
  R0, before [#1665](https://github.com/monocongo/climate_indices/issues/1665), Z differs by
  at most 4.3e-12, PDSI and PHDI by at most 3.3e-12, and PMDI by at most 5.6e-12; no step
  changes Z. The earlier figure of 1.2e-14 was not reproduced. The
  single-precision build, reading the fixture's PE, differs from the double-precision one
  by at most 2.8e-5 in Z and 3.9e-5 in the coefficients. In PDSI one 14-month episode, in
  division 0907, differs by up to 1.09, after Z differences of at most 2.6e-6: the
  spell-end test at `pdi.f` 646 in 1915-05 gives 99.99997% for the double-precision
  build and 100.00006% for the single (computed from each build's Z). These figures cover the fixture's PE (so not `pdi.f`'s own PE),
  the Python backend, records that end in December, and one compiler on one platform; the
  report's section 7 lists the limits.
- **Faithful to `pdi.f` but unsupported by any opened source.** The library does not
  update X2 in the month X1 establishes a spell (row 14). It matches `pdi.f` run one
  division per process with the arrays starting at zero; the many-division process
  differs (ledger P31-S, P46-X), because the element `pdi.f` leaves unassigned in that
  month still holds what the previous division left there (isolated by REFIMPL-48,
  ledger P48-X; `pdi-f-fidelity.md` section 4.4). The Wells manual calls a
  related behaviour "the bug found in the FORTRAN program" (its `-b` flag). In the
  Wells C++ (`ChooseX`), with `-b` X2 keeps the previous month's value in the month X1
  establishes a spell, and without it X2 is recomputed in that month as in any other.
  Neither is the library's rule, which restarts X2 from zero. REFIMPL-48 put each rule
  into `pdi.f` on the 344 divisions and compared the PDSI each gives. Restarting and
  recomputing differ in 201 PDSI months by more than 0.005 (up to 0.11); in those months
  the nClimDiv PDSI is within 0.05 of the PDSI from restarting in 81.6% and of the PDSI
  from recomputing in 65.7%. Restarting and keeping differ in 15,468 PDSI months (up to
  4.57), where the nClimDiv PDSI is within 0.05 of the PDSI from restarting in 89.1% and
  of the PDSI from keeping in 23.8% (ledger P48-K). Wells et al. (2004), read in full for
  REFIMPL-48, describes neither the update of X2 in that month nor a value carried
  from another division; of the C++, only `ChooseX` and the flag handling were read
  for that question.
- **Other fidelity notes.** An exact PMDI tie now goes to X1, as in `pdi.f`
  ([#1662](https://github.com/monocongo/climate_indices/issues/1662)).
  The UL denominator at `awc == 0` now matches `pdi.f`
  ([#1664](https://github.com/monocongo/climate_indices/issues/1664)).
- **Maintainer decisions, recorded in {doc}`ADR-0030 <../adr/0030-palmer-end-of-record-flush>`.**
  The stale `k8max` (row 19), which re-flushed months a closed spell had already resolved,
  is **fixed** ([#1665](https://github.com/monocongo/climate_indices/issues/1665)): the library now flushes only the months still pending, so it
  differs from `pdi.f` on the months the stale flush rewrote. The final-month PMDI of the
  flushed months is **fixed** too ([#1666](https://github.com/monocongo/climate_indices/issues/1666)).
  The flush now records each month's PMDI from its own `ppr`/`px1`/`px2`/`px3`.
  With both fixes, the maximum PMDI difference from nClimDiv fell from 5.5748 to 1.7026.
  The median fell from 0.0191 to 0.0190. The recursion now stops at the last real month
  of a record that ends before December, as `pdi.f` does at `nendmo`, so the NaN padding
  of the final calendar year never enters it
  ([#1663](https://github.com/monocongo/climate_indices/issues/1663)). The X2 behaviour stays:
  nClimDiv agrees with it better than with updating X2.

**D10. The new self-calibrating path against the earlier one.** The
[measured differences](https://github.com/monocongo/climate_indices/blob/main/docs/research/reference-papers/scpdsi-cleanroom-differences.md)
on the 344 climate divisions come mostly from eight rules of the earlier path. The largest
cause is a filter on the wet sums that the C++ has and neither paper describes. A small part
is not explained: with all eight rules applied, 4,627 months (0.88%) in 15 divisions still
differ by more than 1e-6.

## History

From `git log --follow` on the Palmer module and its successors.

| Date | Commit | Event |
| --- | --- | --- |
| 2017-06-13 | `cccf6ff9` | The initial commit includes the original Palmer module and the NOAA public-domain notice as its `LICENSE`. The maintainer recalls obtaining the code from NCEI or drought.gov. `831f6da8` changed the licence to GPL v2 on the same day. |
| 2017-07-28 | `0b15ec8c` | "new translation of pdinew.f"; `c3b2d165` (2017-09-07) matches `pdinew.f` "&gt;99%"; `pdinew.py` was removed in `1957371d` (2018-05-15). |
| 2018-01-16 | `2ffebdcd` | Licence changed to BSD-3-Clause. |
| 2023-06-30 | `2c2d2e62` | Palmer code removed ([522]). |
| 2023-12-12 | `749ddf09` | Palmer re-added (Nathan Nayda) with docstrings naming `pdi.f` statements; these docstrings were dropped on 2026-09-29. |
| 2026-08-08 | `d0a3a401` | scPDSI design: traced from the `Sibada/scPDSI` C++. Removed from `main` in `2ee0f18b` (2026-09-15). |
| 2026-08-08 | `a4e3fc62` | scPDSI self-calibration order statistic (`self_calibration.py`). |
| 2026-08-15 | `f1118052` | Self-calibrating Palmer index (`_palmer_wells.py`). |
| 2026-09-16 | `050f3a2f` | One duration-factor contract and one CAFEC/Z-Index step shared (`_palmer_duration.py`). |
| 2026-09-17 | `4722d189` | n-D block path: the spell recursion vectorized for gridded input (#937). Design records: ADR-0009, ADR-0011. |
| 2026-09-29 | `1c3c9d47` | Standard recursion split into `_palmer_pdi.py` with a Z-series interface; `_palmer_common.py` follows in `9bd8b016`. |
| 2026-10-08 | `fc27e35e`, `257e2ea5`, `140558f4` | Rust ports of the water balance, then the Z-Index, pdi, Wells and self-calibration kernels; Python dispatch and PyO3 bindings (RUST-008). |
| 2026-10-19 | `87be2477` | Crate renamed from `climate-core` to `climate-indices`. |
| 2026-11-03 | `a525f367` | Moved into the `drought` package. |
| 2026-12-07 | `96bdfd2f` | [Specification](https://github.com/monocongo/climate_indices/blob/main/docs/design/scpdsi-clean-room-spec.md) of the self-calibrating index written from the two papers only (#1765). |
| 2026-12-25 | `09d0159a` | `_palmer_selfcal.py` written from the specification and the papers. The earlier modules (`self_calibration.py`, `_palmer_wells.py`, `_palmer_duration.py`) and their Rust ports are removed after it. |

## Provenance and licence statement

REFIMPL-27 ([#1629](https://github.com/monocongo/climate_indices/issues/1629)).
Status: **approved**. The maintainer [approved the wording on 2026-12-06](https://github.com/monocongo/climate_indices/pull/1799).
The wording matches [the statement merged in #1766](https://github.com/monocongo/climate_indices/blob/dc17ed37e1661af40e51352c574c0fcc36fecb39/docs/algorithm_refs/palmer-provenance.md#provenance-and-licence-statement), which still had status **proposed**.
The statement records the history and the maintainer's account (2026-12-04).
It gives no legal opinion and changes no licence.

### Record

| Path | Evidence in the repository | Maintainer's account |
| --- | --- | --- |
| Standard (`pdsi()`: `drought/_palmer_pdi.py`, `drought/palmer.py`) | `cccf6ff9` carries the NOAA public-domain notice and commented MATLAB-syntax lines that load `NCDC_soilcnst.txt`. `0b15ec8c` is a "new translation of pdinew.f". `749ddf09` has docstrings "Translated from statement ... in NCEI's pdi.f". | The 2017 code was ported from code obtained from NCEI or drought.gov. The 2023 re-addition was translated from NCEI's `pdi.f`; the exact file version is not confirmed. |
| Self-calibrating, up to v3.4.1 (`drought/self_calibration.py`, `drought/_palmer_wells.py`, `drought/_palmer_duration.py`, the scPDSI functions of `drought/palmer.py`) | `d0a3a401` says it was "Traced directly from the Wells, Goddard &amp; Hayes reference C++ implementation (`Sibada/scPDSI` on GitHub, GPLv3 — used here for algorithm reference only...)". The plan for `self_calibration.py` (`d61d4e5a`, also removed in `2ee0f18b`) says "Every function is a faithful port of the reference C++ (`Sibada/scPDSI`, GPLv3, algorithm reference only...)". `self_calibration.py` calls itself "a faithful port of the reference implementation" and names its C++ functions. D6, D7 and parts of row 24 are behaviour that the paper does not give. | Written by reading the `Sibada/scPDSI` source. |
| Self-calibrating, since #1765 (`drought/_palmer_selfcal.py`) | The [specification](https://github.com/monocongo/climate_indices/blob/main/docs/design/scpdsi-clean-room-spec.md) names its two sources and records each decision that the papers leave open. The module and its tests were committed (`09d0159a`) before the first comparison with the earlier path. | Written from Wells et al. (2004), Palmer (1965) and the specification, without consulting other implementations of the index. |
| Rust kernels | `257e2ea5`: "line-by-line ports of the Python reference". `palmer_selfcal.rs` is a port of `_palmer_selfcal.py`. | The ports share the source history of their respective Python paths. |
| scPDSI oracle arrays | `tests/fixture/palmer/provenance.json`: produced by running the `Sibada/scPDSI` C++ outside the repository; only numeric arrays are committed. So the oracle comparison is not independent of the source the path was written from. | n/a |

Where the design commit, `provenance.json` or the docstrings say "reference C++",
the code meant is the Sibada port. It is not the authors' original C++, which the
repository first records as read for this record (REFIMPL-26), after the
self-calibrating path was written.
`_palmer_wells.py` cited Wells et al. (2004) for the method; the paper was not the
only input.

### Statement since #1765

Status: **approved**. The maintainer approved the wording on 2026-12-26
([#1998](https://github.com/monocongo/climate_indices/pull/1998)).

This statement covers the self-calibrating core: `drought/_palmer_selfcal.py` and its Rust port,
`palmer_selfcal.rs`. The other stages of `scpdsi()` belong to the standard path and share its
history: the water balance, the CAFEC coefficients and the moisture departures (rows 2-9), and the
PHDI and PMDI rules (rows 21 and 22).

> The self-calibrating path of `climate_indices` was written from Wells et al. (2004),
> Palmer (1965) and a specification derived from those two papers, without consulting
> other implementations of the index. Releases up to v3.4.1 contain an earlier path
> that was written with reference to the source of `Sibada/scPDSI` (GPL-3); its licence
> terms remain undetermined.

### Statement for the paper

This statement covers the releases up to v3.4.1, which the paper describes.

> The standard Palmer path of `climate_indices` follows the NCEI `pdi.f` lineage.
> It was ported in 2017 from code obtained from NCEI or drought.gov (including a
> translation of `pdinew.f`) and re-added in 2023 as a translation of NCEI's
> `pdi.f`; the exact file version is not confirmed. NCEI releases `pdi.f` publicly
> "as is"; we found no licence statement for the file. The self-calibrating path
> follows the recursion of Wells et al. (2004). It was written with reference to
> the source of `Sibada/scPDSI` (GPL-3), a port of the authors' C++, and is not a
> clean-room implementation. The primary licence of `climate_indices` is
> BSD-3-Clause; its Rust routines include third-party code, some under the Boost
> Software License 1.0, so the distribution metadata reads
> `BSD-3-Clause AND BSL-1.0`. The licence terms for the self-calibrating path
> remain undetermined. Issue #1765 tracks a clean-room rewrite.

### Not established

- The redistribution terms of NCEI's Fortran and the exact version followed
  (REFIMPL-06, [#1608](https://github.com/monocongo/climate_indices/issues/1608)).
- The licence of the authors' original C++ (#1608).
- The licence terms for the self-calibrating path of the releases up to v3.4.1, given its use of
  `Sibada/scPDSI` as a source reference. Later versions do not contain that path (#1765).

## Unresolved rows

These are the steps that no located primary source covers in full, for REFIMPL-06 (#1608).
Three items listed in earlier versions of this record are now settled. NCEI `pdi.f`
is publicly available, and its statement labels are verified (rows 14-22). The
original Wells C++ has been opened: D5 and D6 are properties of the original code,
and D7's three passes belong to the port alone. Jacobi et al. (2013) has been read (D1).

1. **PMDI (row 22).** Heddinghaus and Sabol (1991, p. 243), the primary source,
   give the probability weighting in words. They give no rule for X3 = 0 and no
   tie rule, so those parts of the step, D2's tie rule among them, follow the
   reference code, not a paper.
2. **PHDI (row 21).** Described in Karl 1986 and Heim 2002 but no formula is
   given; Karl and Knight (1985), the PHDI atlas, was not opened.

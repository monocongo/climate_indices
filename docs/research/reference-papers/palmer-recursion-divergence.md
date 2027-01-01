# Palmer recursion divergence: `pdi.f` versus Wells

**Ticket:** REFIMPL-29, [#1631](https://github.com/monocongo/climate_indices/issues/1631). **Map:** [#1602](https://github.com/monocongo/climate_indices/issues/1602).
**Pinned version:** `46481c48c79e878eb50ce3398ba062fd3a1ff38c` (`origin/main`, 2026-11-18).
**Status:** complete. Everything down to "Deviations" was committed before any analysis; the deviations were committed before the runs they affect, except D3 and D4, which record post-run corrections found in review; "Results" was written afterwards. Reproduce with `uv run python scripts/characterize_palmer_recursion_divergence.py` (about 10 minutes) and `uv run python scripts/find_palmer_minimal_sequences.py` (about 4 minutes); the committed JSON files are their outputs. Re-running both scripts reproduced the committed files byte for byte.

**Three pairs of records.** The sections down to "Limitations" describe the registered run at the pinned version, whose records are kept as `palmer-recursion-divergence-results-46481c48.json` and `palmer-recursion-divergence-sequences-46481c48.json`. `palmer-recursion-divergence-results.json` and `palmer-recursion-divergence-sequences.json` hold the [rerun of 2026-12-24](#rerun-on-the-current-code-2026-12-24) (deviation D5), which manuscript 2 quotes. The pair with `-v3.4.1` in its names holds the [run at the release tag](#the-same-scripts-on-v341-2026-12-26) and is byte-identical to that rerun.

**The earlier scPDSI recursion.** `_palmer_wells.py` and the two scripts were removed after v3.4.1, when
[#1765](https://github.com/monocongo/climate_indices/issues/1765) replaced the self-calibrating path. Run them at the
`v3.4.1` tag. The tools for the `pdi.f` side are in `scripts/palmer_pdi_tools.py`.

## Question

Given an identical Z-Index series and identical duration factors, exactly when and why do `climate_indices.drought._palmer_pdi.calculate` and `climate_indices.drought._palmer_wells.calculate` produce different PDSI values, and which behavior does Palmer (1965) support?

## Claims being tested

None of these is a finding yet. Each is a lead to confirm or refute at the pinned version.

| Lead | Source |
| --- | --- |
| The two recursions disagree on about 6.3% of months by up to 8 PDSI units | `tests/fixture/palmer/provenance.json`, measured with the Wells C++ in standard mode, not with `_palmer_wells.py` |
| On the disputed months the `pdi.f` values are closer to NOAA operational data 88% of the time | same file, against `tests/fixture/nclimdiv` |
| The two weighting-fraction forms agree in exact arithmetic but not bitwise | docstrings of `_palmer_pdi.py` and `_palmer_duration.py` |

The provenance figures describe the Wells **C++**. This study runs the Python port `_palmer_wells.py`, which `tests/test_scpdsi.py` matches to the C++ at `atol=5e-5` on the fitted-factor series. The first result to report is whether the Python port reproduces the 6.3% and 8-unit figures.

## Sample

- All 344 climate divisions, 1,536 months each (1895-01 to 2022-12), no missing values in the committed Z series.
- Input: `tests/fixture/palmer/<division>/zindex.npy`, passed unchanged. It is the library's own Z-Index, which `VALIDATION.md` already records as matching nClimDiv. It is not NOAA data (see the fixture provenance).
- `pdi.f` side: `_palmer_pdi.calculate`, with the series reshaped to `(128, 12, 1)`.
- Wells side: `_palmer_wells.calculate` on the flat series.
- Reference for H4: `tests/fixture/nclimdiv/pdsi.npy`, shape `(344, 1536)`, rows in `divisions.json` order.

## Configurations

| ID | Duration factors | Purpose |
| --- | --- | --- |
| **P** (primary) | Palmer's national constants, `DurationFactors.from_defaults()` and a `PdiDurationFactors` with the same `wetm, wetb, drym, dryb` | The configuration standard `pdsi()` uses |
| **F** (secondary) | Each division's fitted `scdurfact.npy`, passed to both | Exposes any difference that needs `wetb != dryb`, such as the Wells `dryc` cross coefficient |
| **P-fp** | P, with `_palmer_pdi._weighting_fraction` replaced by the Wells complement form `1 - m/(m+b)` | Isolates floating-point effects |
| **P-fp2** | P, with the Wells coefficients replaced by the division form `b/(m+b)` | The same isolation in the other direction |

Hypotheses are tested on **P**. **F** is reported alongside it and does not enter any pass/fail threshold.

## Definitions

- **Disagreement.** `|PDSI_pdi - PDSI_wells| > 1e-9`. Counts at 0.01, 0.5, and 1.0 are also reported.
- **Episode.** A maximal run of consecutive disagreeing months in one division.
- **First divergence.** The first month of an episode where the two machines' state differs. Because the two recursions backtrack, the *output* month can precede the *state* month that caused it. Classification therefore looks at state, not at output position.
- **Class.** Assigned to each episode by the first-divergence state pair. The classes are fixed here, in this order of precedence:
  1. **floating-point.** The episode disappears under P-fp or P-fp2.
  2. **establishment.** The two machines differ on whether an incipient index (X1 or X2) is promoted to X3 this month, or on the threshold used.
  3. **termination.** The two machines differ on whether an established spell ends this month.
  4. **abatement.** An established spell is mid-abatement (probability strictly between 0 and 100) and the two machines differ on the probability or the abatement trigger.
  5. **tie between candidates.** X1 and X2 are both candidates and the machines choose differently, or one hits an exact-zero candidate.
  6. **backtracking.** The state agrees at the first divergence, but the deferred months are resolved to different candidate series.
  7. **unclassified.** Anything else. Any unclassified episode means Done-when is not met, and is reported as such.
- **Logic difference.** An episode that survives both P-fp and P-fp2.
- **Palmer category.** The 11-class table: extremely wet (>= 4.00), very wet (3.00 to 3.99), moderately wet (2.00 to 2.99), slightly wet (1.00 to 1.99), incipient wet (0.50 to 0.99), near normal (-0.49 to 0.49), incipient dry (-0.50 to -0.99), mild (-1.00 to -1.99), moderate (-2.00 to -2.99), severe (-3.00 to -3.99), extreme (<= -4.00). The boundaries are Palmer's as reproduced by NCEI. They have **not** been checked against the 1965 report's own table, and the report states that before using any of them. `suitability.drought_category` is not used: it classifies SPI/SPEI on the U.S. Drought Monitor scale.

## Hypotheses and thresholds

All on configuration P.

| ID | Hypothesis | Pass if |
| --- | --- | --- |
| H1 | The Python recursions reproduce the provenance figures | Disagreement rate in [5.3%, 7.3%] and maximum \|difference\| in [7.0, 9.0] |
| H2 | Every episode falls in a named class | Unclassified episodes = 0 |
| H3 | Floating-point effects are negligible | Episodes classed floating-point account for < 0.1% of disagreeing months |
| H4 | `pdi.f` is the closer lineage to nClimDiv on disputed months | `pdi.f` closer in >= 80% of disagreeing months, ties excluded and counted. The claim being checked is 88% |
| H5 | The two lineages agree wherever neither is near a spell boundary | Months where both machines hold an established spell with \|X3\| > 1.5 and the same sign for the previous 3 months disagree in < 0.5% of cases |

A failed hypothesis is reported as failed. No threshold is changed after the first run; a change is a deviation recorded below.

## Descriptive outputs (no thresholds)

- Disagreement rate by division, by decade, and by season.
- Episode-length distribution.
- Fraction of disagreeing months whose Palmer category differs.
- Largest disagreement per class, and the division and month.

## Procedure

1. This commit.
2. `scripts/characterize_palmer_recursion_divergence.py` runs both recursions without modifying either module. It writes `palmer-recursion-divergence-results.json`, deterministically, with no random numbers.
3. For each observed class, greedy deletion reduces a real episode to a Z sequence that reproduces the class. Each reduced sequence is traced to a line in both modules.
4. `tests/test_palmer_recursion_divergence.py` pins both outputs on each reduced sequence.
5. The textual analysis compares each class with Palmer (1965) and Wells, Goddard, and Hayes (2004).

## Out of scope

Changing either recursion, and deciding which one `pdsi()` or `scpdsi()` should use. Disagreements are logged in the [REFIMPL-24 ledger](discrepancy-ledger.md), whose entries cite the tests; any default change would need its own issue and ADR.

## Deviations

### D1. Classification by harmonization, not by first state divergence (before any attribution run)

The pre-registered rule classified an episode by the first month in which the two machines' state differed. A probe of that rule on configuration P (signature table only; no class counts, hypotheses H1 to H5 untouched) gave 3,832 output episodes but 83,014 maximal runs of state mismatch. The abatement probability differs between the machines in most abatement months without changing PDSI, so "first state difference" is usually not output-relevant. The rule is dropped.

Replacement. Four code-level differences were read from the two modules before any run:

| Mechanism | `pdi.f` (`_palmer_pdi.py`) | Wells (`_palmer_wells.py`) | Maps to class |
| --- | --- | --- | --- |
| **E** establishment threshold | promote X1/X2 to X3 at \|X\| >= 1 | at \|X\| >= 0.5 | establishment |
| **T** termination | a spell with \|X3\| <= 0.5 is treated as ended | a spell persists until the end probability reaches 100 | termination |
| **A** abatement trigger | fixed 0.15 | half the fitted slope (0.1545 at Palmer's factors) | abatement |
| **Tol** tolerances | exact comparisons | 1e-5 in the carry term and the 100% test | abatement |

Each is neutralized by editing a copy of `_palmer_pdi.py` *in memory* so that it uses the Wells rule; neither module on disk changes. The 16 subsets of {E, T, A, Tol} are run on configuration P, and each P episode (an output run from the base comparison) is attributed as follows:

- **E / T / A / Tol**: exactly one single-mechanism variant removes every disagreeing month of the episode.
- **overdetermined**: more than one single-mechanism variant removes it. The set is listed.
- **interaction**: no single mechanism removes it, but a subset of two or more does. The smallest subset is listed.
- **residual**: the full harmonization still leaves it. The tie and backtracking classes live here: they are the exact-zero tie-breaks and the deferred-month resolution, which this study does not harmonize. A residual episode is then examined by hand, and anything that cannot be named is **unclassified**.
- **floating-point**: unchanged from the pre-registration (P-fp, P-fp2).

H2 passes if there are no unclassified episodes; H3, H4 and H5 are unchanged. "Logic difference" now means an episode with a mechanism, interaction or residual attribution that survives P-fp and P-fp2. The synthetic sequences are found per mechanism by greedy deletion on a real episode that the mechanism alone removes; rounding follows the deletion fixed point, so they are reduced rather than proven minimal.

### D2. Two further mechanisms and a leave-one-out attribution rule (after the four-mechanism factorial)

The 16-subset factorial over {E, T, A, Tol} ran once, before this entry. It left 1,098 disagreeing months in 111 episodes on configuration P after all four were harmonized. Reading the shortest residual episodes by hand found two more code-level differences, each tested for whether harmonizing it clears what is left; the six-mechanism set then leaves 0 months:

| Mechanism | `pdi.f` (`_palmer_pdi.py`) | Wells (`_palmer_wells.py`) | Maps to class |
| --- | --- | --- | --- |
| **C** candidate carried at establishment | `_statement_200` recomputes `px2` only where X1 was not promoted (`active & ~branch1`), so `px2` restarts from zero after an X1 promotion | `_candidate_values` recomputes X2 every month, and `_establish_spell` zeroes only the promoted candidate | tie between candidates |
| **F** end-of-record flush | `_finish_up` rewrites the slots `0..k8max-1` (the most recent deferral run's length) from the tentative `x` array | no equivalent step | backtracking |

The 64-subset factorial over six mechanisms would take about 40 minutes, so the attribution rule is changed to *counterfactual necessity*:

- Run: the base, the full harmonization, each mechanism alone (6 runs), and the full harmonization minus each one mechanism (6 runs).
- An episode's **label** is the set of mechanisms whose omission from the full harmonization leaves the episode's span disagreeing (its *necessary set*), for example `E`, `E+C`, or `F`.
- If the necessary set is empty (each mechanism is individually dispensable), the label is **overdetermined**, with the mechanisms that remove it alone listed.
- If the full harmonization leaves the episode, the label is **residual**. The study is complete for configuration P only if no episode is residual.

The four-mechanism factorial is kept in the report as an exploratory result, labelled as such. The pre-registered hypotheses H1 to H5 and their thresholds are unchanged. Configuration F (fitted factors) is characterized by its headline rates only: its attribution needs a further mechanism (Wells' `dryc` cross coefficient) and is not run here.

### D3. The H3 statistic measured months, not episodes (recorded after the first run)

The pre-registered H3 statistic divided the number of episodes that disappear under P-fp or P-fp2 by the number of disagreeing months, so the units did not match. The script now sums the removed episodes' lengths and divides by the disagreeing months. Both definitions give 0 on this fixture, so the H2 to H5 outcomes and every reported number are unchanged; only the process record changes. This entry was written after the first run, when the mismatch was found in review, and it is recorded here to keep the pre-registration trail complete.

A later review found another aggregation error: H3 used the larger per-variant total instead of the union of episodes removed by either variant. The script now counts each removed base episode once across P-fp and P-fp2. Both variants remove zero episodes on this fixture, so this correction leaves the recorded result unchanged.

### D4. H5 measures a three-month lookback, not the measured month's spell (recorded after review)

The H5 implementation checks only the previous three months. It does not require the measured month to retain the same spell or exceed |X3| = 1.5. The lookback test and its 0.5% threshold remain unchanged. The results now describe agreement after three established months, rather than agreement inside an established spell. The test cannot establish whether disagreement occurs away from spell boundaries. The original pre-registration above remains unchanged for the process record.

### D5. Rerun on the current code, with a post hoc block (2026-12-24)

[#1665](https://github.com/monocongo/climate_indices/issues/1665) removed mechanism F from the library, and `_advance_month` gained an argument, so the scripts stopped on current code. The rerun moves the pin to `273c71120452025ac0f57eda579a513ab1efdbf0`, passes that argument through the two trace wrappers, and drops F from the mechanisms, because no source text is left to harmonize. `variant_masks` now runs the 344 divisions in one call instead of one call each; on 39 divisions and all seven variants the two gave the same bits. The hypotheses, thresholds, class definitions and sequence search are unchanged.

The results also gain a `post_hoc` block, written after H1 to H5 were known: the months that leave or enter each drought class, and a split of the months in which H5 fails. It changes no verdict.

### Other change before the first commit

The plan named `suitability.drought_category` for category changes. It was replaced by the Palmer table above because that function classifies SPI/SPEI.

## Results

Everything below is for configuration **P** (Palmer's national factors) unless stated. Counts come from `palmer-recursion-divergence-results-46481c48.json`.

### Hypotheses

| ID | Pass? | Observed |
| --- | --- | --- |
| H1 reproduces the provenance figures | **pass** | 33,373 of 528,384 months disagree (6.316%), maximum \|difference\| 8.135 PDSI units. The provenance figures were measured with the Wells C++; the Python port reproduces them |
| H2 every episode in a named class | **pass** | 3,832 episodes, 0 residual after harmonizing E, T, A, C, F, Tol (D2) |
| H3 floating point negligible | **pass** | 0 episodes disappear under P-fp or P-fp2. The two weighting-fraction forms differ by 1 ulp (`0.8970000000000001` against `0.897`) and move PDSI by up to 5e-15, but flip no branch on any division. Both figures were observed during the run; the results JSON does not carry them |
| H4 `pdi.f` closer to nClimDiv | **pass** | closer on 29,249 of 33,373 disagreeing months (87.6%), no ties. The provenance file says 88% for the C++ |
| H5 agreement after three established months (D4) | **fail** | 9,990 of 248,033 months (4.03%) disagree after three same-sign established months with \|X3\| > 1.5 in both machines. The threshold is 0.5%. The measured month can end or change the spell; this test does not locate disagreement relative to spell boundaries. Which classes produce it was not attributed |

The largest disagreement (8.135 units, division 0501, October 1915) belongs to class A, the smallest-looking difference of all: a threshold of 0.15 against 0.1545.

### Classes

An episode's label lists the mechanisms whose omission from the full harmonization leaves the episode disagreeing (D2). This necessity applies only within the full harmonization. A subset can remove the episode without including every listed mechanism. No episode needed Tol: leaving only Tol out of the full harmonization leaves 0 disagreeing months, so the 1e-5 tolerances in the Wells recursion are not needed to remove any disagreement above 1e-9. Whether they change output values below that threshold was not tested. All classes below are logic differences; the floating-point class is empty.

| Class | Episodes | Months | Largest \|difference\| (division, month) | Reduced sequence (active months) |
| --- | ---: | ---: | --- | ---: |
| E | 3,415 | 30,212 | 3.516 (3009, 1899-12) | 5 |
| E+T | 85 | 1,008 | 1.704 (0304, 1943-05) | 4 |
| E+A | 50 | 410 | 3.534 (2001, 1986-01) | 2 |
| E+C | 40 | 350 | 3.952 (3204, 1959-09) | 18 |
| A | 163 | 806 | **8.135** (0501, 1915-10) | 5 |
| C | 21 | 162 | 0.102 (2902, 1968-09) | 15 |
| F | 38 | 133 | 3.417 (1502, 2022-03) | 6 |
| E+F | 4 | 75 | 2.498 (1207, 2022-08) | 4 |
| E+A+C | 4 | 56 | 2.864 (0603, 1982-07) | 30 |
| A+C | 1 | 22 | 3.133 (0907, 1989-04) | 20 |
| E+T+A | 2 | 20 | 1.917 (3310, 1943-06) | 10 |
| E+T+C | 3 | 99 | 0.673 (1901, 1971-12) | 19 |
| overdetermined (E+A, E+F, A+F) | 6 | 20 | n/a | not sought |

Months in any class containing a mechanism: E 96.6%, A 3.9%, T 3.4%, C 2.1%, F 0.6% (overdetermined episodes excluded). Class E accounts for 90.5% of all disagreeing months, and harmonizing E alone cuts the 33,373 disagreeing months to 3,012 (30,361 fewer, 91.0%); the other mechanisms matter mostly in combination with it. Each sequence is reduced by greedy deletion and then rounded for readability, not proven shortest. Rounding runs after the deletion fixed point, so it can make a month redundant again: a single-month deletion still preserves the class in five of the twelve pinned sequences (`A+C`, `C`, `E+F`, `E+T+A`, `E+T+C`), so the reduced lengths are not proven minimal. Every sequence is pinned in `tests/test_palmer_recursion_divergence.py`, one test per measured sequence; the `overdetermined` class has no sequence. Sequences for `E+A`, `E+A+C` and `E+T+C` hold unrounded values because rounding them loses the class: they sit on a branch boundary.

### What each mechanism is, and what Palmer (1965) says

Line numbers are for `src/climate_indices/drought/` at the pinned commit. Palmer quotations are from an OCR of the scanned report. Page numbers are pages of the PDF file, six more than the printed number (PDF p. 38 is printed p. 32); row E gives the printed page, checked visually, and links the PDF page.

| Mechanism | `pdi.f` port | Wells port | Palmer (1965) | Determined by the text? |
| --- | --- | --- | --- | --- |
| **E** establishment threshold | promote at \|X\| >= 1 (`_palmer_pdi.py:375,386`) | at \|X\| >= 0.5 (`_palmer_wells.py:217,227`) | [Palmer (1965), printed p. 32](https://www.ncei.noaa.gov/monitoring-content/temp-and-precip/drought/docs/palmer.pdf#page=38) establishes a spell when X1 ≥ 1.00 or X2 ≤ −1.00. The earlier OCR misread both candidates and lost equality. | **Yes** for the standard port, including equality. Wells et al. (2004, p. 2337) describe the alternative threshold of 0.5. |
| **T** termination | a spell with \|X3\| <= 0.5 has ended (`_palmer_pdi.py:512`) | persists until the end probability reaches 100 (`:149-164`) | "as soon as the severity index reaches the 'near normal' category, which lies between -0.50 and +0.50, no drought exists" (p. 35) | **Yes, for `pdi.f`**, on that passage. The text does not say what to do when the probability and the \|X3\| <= 0.5 rule disagree |
| **A** abatement trigger | fixed 0.15 (`_palmer_pdi.py:450,471,518`) | half the fitted slope, 0.1545 at national factors (`_palmer_wells.py:187`) | Setting X = 0.50 and ΔX = 0 in the index recurrence "one finds that Z = -0.15" and "Ue = Z + 0.15" (p. 35) | **No.** The printed 0.15 is the rounding of 0.309 × 0.5 = 0.1545. Both ports are consistent with the text; it does not say which to use. The 0.0045 gap produces the largest disagreement in the fixture |
| **C** candidate carried | `px2` restarts from zero after an X1 promotion (`_palmer_pdi.py:384`) | X2 recomputed every month (`_palmer_wells.py:74-77`) | X1 and X2 "must be computed at every opportunity" while a spell runs; the worked example computes the opposite-sign index in the month a spell is established (p. 38) | **Open.** Weakly favours Wells: the text does not say what happens to X2 in the establishing month itself |
| **F** end-of-record flush | `_finish_up` rewrites `0..k8max-1` stale slots (`_palmer_pdi.py:557-569`) | no such step | no passage on undecided months at the end of the record was found in pp. 36-41; the zero-candidate rule for deciding earlier months is on p. 39 ("we assign X = X2 in February and also for the preceding January and December") | **No.** Possible defect in `climate_indices` (see below) |
| **Tol** tolerances | exact comparisons | 1e-5 | not stated | **Not needed.** No episode depends on it |

Palmer's Table 11 (p. 34) prints the class boundaries with gaps (for example "-.49 to .49 near normal" and "-.50 to -.99 incipient drought"), so inclusivity at the boundaries is not stated. The study used left-closed magnitudes (0.50 to 0.99, 1.00 to 1.99, ...), as pre-registered.

**What could not be checked in this study.** Wells, Goddard, and Hayes (2004) was not read during REFIMPL-29: the AMS host refused the fetch (HTTP 403). Row E's statement from Wells et al. (2004, p. 2337) was checked later against the publisher PDF (`wells-2004` in `sources/sources.yaml`); every other Wells statement above is about the Python port or the provenance record. The NCEI `pdi.f` source and the Wells C++ were not consulted either during REFIMPL-29, so "follows `pdi.f`" means "follows the module docstring".

### The end-of-record flush (class F)

> **Update, 2026-11-22.** [#1665](https://github.com/monocongo/climate_indices/issues/1665) (ADR-0030) fixed this defect: `_finish_up` now flushes only the `k8` months still pending, which matches the Wells output on the `F` test sequence only; this study did not read Wells. The paragraph below, the class tables, and the pinned results describe the library at the pinned commit and are kept as the record. After the fix the `F` sequence no longer diverges, `E+F` classifies as `E`, and the `E+T+C` sequence loses the five months (15-19) its stale flush had rewritten. `scripts/characterize_palmer_recursion_divergence.py` no longer carries mechanism `F`. Its pin moved on 2026-12-24, and the [rerun](#rerun-on-the-current-code-2026-12-24) is on the code after the fix.

Class F covers 38 episodes alone, plus 9 more combined with E or A (47 in all): on these the `pdi.f` port overwrites months that backtracking had already resolved. `_finish_up` iterates over `k8max`, which `_statement_220` overwrites with the current `k8` whenever a deferral starts, so it holds the most recent deferral run's length rather than the longest run in the record. At the end of the record the current window `k8` has usually closed, so the loop rewrites slots that belong to an earlier, already-resolved window with their tentative values. In the pinned `C` sequence the run reached 8 deferred months but the final `k8max` is 1, so the flush processes one slot. The 48 episodes that remain when only F is left unharmonized all start between months 1515 and 1535 of the 1,536-month record (the last 21 months); that start-month range was observed during the run and is not in the results JSON. Whether the Fortran does the same is not known, and whether it affects the nClimDiv comparison was not tested. This is logged in the ledger as a possible defect for the maintainer to decide; this study changes nothing.

### Persistence and category

- Episodes last 1 month (270), 2 (477), 3 (499), 4 to 6 (1,040), 7 to 12 (832), 13 to 24 (458), and over 24 (256).
- 10,010 disagreeing months (30.0%) fall in a different Palmer class under the two recursions.
- Division rates range from 0.52% (3207) to 16.0% (3906), median 6.1%; no division is free of disagreement. By decade the rate runs from 4.9% (1990s) to 8.7% (1890s); by calendar month it is flat (2,720 to 2,844 disagreeing months per month).

### Configuration F (fitted duration factors)

Reported by headline only. With each division's fitted factors the recursions disagree on 259,544 of 528,384 months (49.1%), by up to 13.27 units, and `pdi.f` is closer to nClimDiv on 58.8% of them. The difference from P is expected from the code: A applies half the *fitted* slope in the Wells port against a fixed 0.15, and the Wells port uses a cross coefficient (`dryc`) built from the wet intercept. Attribution for F was not run, so its classes are unknown. Which recursion is right under fitted factors was not established, and neither is ruled out as defective: `pdsi()` does not use fitted factors unless asked, and `scpdsi()` selects the Wells recursion, but that is API selection, not a correctness finding.

### Figure specifications

Figure 1 is rendered as manuscript 2 Figure 4 by `uv run python intercomparison/figures/make.py` (`intercomparison/figures/m2_fig4_divergence_rate.py`). Figure 2 is rendered by `intercomparison/figures/m2_fig_division_0101_divergence.py` as `figure-division-0101-divergence.pdf`, from the series stored by the [post hoc run](#post-hoc-categories-single-changes-and-traces). It marks two months with E, January and March 1919, because the Wells rules alone establish a spell in each.

1. **Disagreement rate by division.** One value per division, `per_division_rate_P` in the results file (range 0.5% to 16%). Ranked horizontal bars with the median (6.0% in the rerun) marked and the lowest and highest divisions labelled; a choropleth over nClimDiv boundaries would need a geometry source that is not in the repository. The rendered figure has no class colouring, because the results file does not store each division's dominant class.
2. **Annotated example series.** Division 0101, months 288 to 309 (1919-01 to 1920-10): Z-Index as bars, `pdi.f` and Wells PDSI as two lines, the two months in which the Wells port alone establishes a spell, January 1919 (`x3 = -0.618`) and March 1919 (`x3 = 0.704`), both below `pdi.f`'s threshold of 1 in magnitude, marked with the label E, and the later month where the two series rejoin marked. Source values are reproducible from the fixture with the commands above.

## Rerun on the current code, 2026-12-24

Same fixture, configuration, hypotheses and thresholds, on the code after #1665 (D5). No verdict changes.

| Quantity | Registered run, `46481c48` | Rerun, `273c7112` |
| --- | ---: | ---: |
| Disagreeing months (H1) | 33,373 (6.316%) | 33,213 (6.286%) |
| Largest \|difference\|, division 0501, October 1915 (H1) | 8.135 | 8.135 |
| Episodes; residual (H2) | 3,832; 0 | 3,789; 0 |
| Months removed by the floating-point variants (H3) | 0 | 0 |
| `pdi.f` closer to nClimDiv (H4) | 87.6% | 88.1% (29,250 of 33,213, no ties) |
| Disagreeing after three established months (H5, **fail**) | 9,990 of 248,033 (4.03%) | 9,942 of 248,033 (4.01%) |
| Months in another Palmer class | 10,010 (30.0%) | 9,860 (29.7%) |
| Class E: episodes; months | 3,415; 30,212 | 3,420; 30,287 |
| Class E+C: episodes; months | 40; 350 | 39; 338 |
| Classes with F: episodes; months | 47; 223 | none |
| Lowest and highest division rate | 0.52% (3207), 16.0% (3906) | 0.52% (3207), 15.6% (0101) |
| Median division rate | 6.1% | 6.0% |

Classes A, C, E+T, E+A, E+A+C, A+C, E+T+A and E+T+C keep their episodes and months. The whole change follows from the end-of-record rule: harmonizing F alone in the registered run already left 33,213 months. The [cross-implementation study](palmer-comparison.md) counts the same 33,213 from its own arrays.

**Size of the disagreements (post hoc).** 7,048 months (1.3% of all) differ by more than 0.5, and 1,006 (0.19%) by more than 1. Of the 100,342 months with a PDSI of −2 or less under the `pdi.f` rules, 619 leave that class under the Wells rules and one enters it. For −3 or less the counts are 46,076, 239 and one; for −4 or less, 17,892, 67 and none.

**Termination (post hoc).** Changing T alone changes no month. T is necessary only together with E, in 90 episodes (E+T, E+T+A and E+T+C).

**Why H5 fails (post hoc).** In 9,610 of the 9,942 months (96.7%) the two X3 values already differed in the month before. Inside an established spell such a gap shrinks only by the factor 0.897 a month, so three months do not remove it. 9,082 months (91.3%) lie in episodes where the establishment threshold alone is necessary, and 9,537 (95.9%) in episodes where it is necessary with or without another rule. The gaps are mostly small: 738 of the 248,033 months (0.30%) differ by more than 0.25, and 367 (0.15%) by more than 0.5. H5 stays failed. Its premise, that the two recursions agree a few months after a spell is established, was wrong.

### The same scripts on v3.4.1, 2026-12-26

Both scripts were run again at the release tag `v3.4.1` (`e27bcd9a876d152bc6275bd92c6f976d0b40edc4`), in a checkout of their own. They first check that the recursion modules are those of `273c7112`. Both output files are byte-identical to those of the rerun above, so its table and post hoc figures stand, and H5 still fails. The files are stored as `palmer-recursion-divergence-results-v3.4.1.json` and `palmer-recursion-divergence-sequences-v3.4.1.json`.

### Post hoc: categories, single changes and traces

Run on 2026-12-31 for [#2046](https://github.com/monocongo/climate_indices/issues/2046), after H1 to H5 were known. It registers no hypothesis and changes no verdict. The script runs against a checkout of `v3.4.1`. It refuses a checkout of another commit, or one whose package, study script or fixtures differ on disk from the tag. It stops unless it first gives the values stored in `palmer-recursion-divergence-results-v3.4.1.json`: the differing months, the largest difference, the class changes, the episodes, the months left by each change of rules, and the H5 counts. It gave all of them.

```bash
git worktree add --detach ../climate_indices-v3.4.1 v3.4.1
uv run --project ../climate_indices-v3.4.1 python \
    intercomparison/studies/palmer-recursion-categories/categories.py --checkout "$PWD/../climate_indices-v3.4.1"
```

The results are in `intercomparison/studies/palmer-recursion-categories/results/categories.json`.

**Category transitions.** Months by Palmer class under each set of rules. A value on a boundary belongs to the class farther from zero, so +2.00 is moderately wet and −2.00 is moderate drought. No PDSI value in either series lies exactly on a boundary, so that choice changes no count here. Each column or row is named by the boundary of its class nearer to zero.

| `pdi.f` rules ↓, Wells rules → | ≤ −4 | −3 | −2 | −1 | −0.5 | near normal | 0.5 | 1 | 2 | 3 | ≥ 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ≤ −4 | 17,825 | 65 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 |
| −3 | 0 | 27,947 | 220 | 0 | 0 | 14 | 3 | 0 | 0 | 0 | 0 |
| −2 | 0 | 1 | 53,665 | 555 | 8 | 31 | 5 | 1 | 0 | 0 | 0 |
| −1 | 0 | 0 | 1 | 80,156 | 1,215 | 183 | 13 | 10 | 0 | 0 | 0 |
| −0.5 | 0 | 0 | 0 | 3 | 48,396 | 2,331 | 72 | 19 | 3 | 0 | 0 |
| near normal | 0 | 0 | 0 | 9 | 528 | 67,070 | 529 | 14 | 4 | 0 | 0 |
| 0.5 | 0 | 0 | 0 | 11 | 81 | 1,765 | 35,753 | 9 | 0 | 0 | 0 |
| 1 | 0 | 0 | 0 | 12 | 38 | 180 | 900 | 72,641 | 2 | 0 | 0 |
| 2 | 0 | 0 | 0 | 1 | 15 | 55 | 21 | 539 | 57,194 | 2 | 0 |
| 3 | 0 | 0 | 0 | 0 | 10 | 25 | 1 | 3 | 240 | 32,694 | 2 |
| ≥ 4 | 0 | 0 | 0 | 0 | 2 | 18 | 3 | 0 | 0 | 86 | 25,183 |

The 9,860 months off the diagonal are the class changes of the table above. In 867 of them the two classes are not neighbors.

**Changing one rule.** "Only this rule" gives the Wells form to one rule and leaves the others as in `pdi.f`; "all but this rule" does the reverse. An episode is one of the 3,789 in the unchanged recursions. It is removed when no month of its span still differs, and it remains when at least one does.

"Months left" counts every month that differs after the change, also the months that did not differ before it, which are in no episode. With only E changed, 611 of the 2,846 months are new in this sense, and with only A changed, 8 of the 32,316. With all rules but one changed, the new months are 8 for E, 98 for A, 501 of the 936 for C and 20 for T. The other changes make no new month differ.

| Rule | Only this rule: months left | Only this rule: episodes removed | All but this rule: months left | All but this rule: episodes remaining |
| --- | ---: | ---: | ---: | ---: |
| E establishment threshold | 2,846 | 3,422 | 32,119 | 3,603 |
| A abatement offset | 32,316 | 164 | 1,255 | 220 |
| C candidate carried | 33,004 | 21 | 936 | 68 |
| T termination | 33,213 | 0 | 766 | 90 |
| Tol tolerances | 33,213 | 0 | 0 | 0 |

**Category changes by division.** The share of months in different classes runs from 0.065% (2902) to 5.6% (3008), with a median of 1.8%. In the months that H5 tests, which follow three months with an X3 of one sign and above 1.5 in magnitude in both recursions, 933 of 248,033 (0.38%) are in different classes, against the 9,942 (4.01%) that differ by more than 1e-9. In 96 divisions no such month changes class; the highest share is 2.3% (0501).

**Smaller limits.** 30,824 months differ by more than 0.005, and 25,228 by more than 0.05.

**Division 0501, September 1915 to December 1917.** The two states (X1, X2, X3 and the end probability) are the same in September 1915. They first differ in October 1915, also the month of the largest difference, and only in the end probability: 3.009 under the `pdi.f` rules and 3.029 under the Wells rules. X1, X2 and X3 stay equal through August 1917. In September the end probability returns to 0 under the `pdi.f` rules but is 1.039 under the Wells rules. The first cancels the possible end of the wet spell, so the months since October 1915 keep their X3 values. The second leaves the end open until December 1917, when the probability reaches 100 in both; the months since October 1915 then take their X1 or X2 values. October 1915 is therefore 7.955 under one set of rules and −0.180 under the other. The PDSI series differ through September 1917, and the states agree again in December 1917.

**Division 0101, January 1919 to October 1920.** This is the series of figure specification 2, which [#1949](https://github.com/monocongo/climate_indices/issues/1949) asked for. #1949 names the pin `46481c48`. The series stored here is from `v3.4.1`, whose results are byte-identical to the stored rerun. The value that #1949 gives, an established X3 of 0.704 under the Wells rules, is that of March 1919. It is not the first: the Wells rules had already established a dry spell in January 1919, at −0.618, which the `pdi.f` rules did not. The spell of March ends in April 1919, the first month in which the PDSI differs. Both recursions establish a wet spell in May 1919, at 1.013 and 0.873, and the PDSI differs through August 1920. The two PDSI series are equal again from September 1920, when both take X2. The X3 values still differ then, 3.134 against 3.110.

## Limitations

- Wells et al. (2004), `pdi.f` and Wells C++ sources were not consulted during this study; row E cites Wells et al. (2004, p. 2337), checked later against the publisher PDF (`wells-2004` in `sources/sources.yaml`).
- Palmer page references come from OCR of a scan, except for the establishment condition on printed page 32, which was checked visually.
- Configuration F not attributed. H5's failure was attributed only after the fact, in the rerun.
- One fixture (344 divisions, 1895 to 2022) and one parameter set for the hypotheses.
- The harmonizing edits are string replacements on a copy of `_palmer_pdi.py`; `build_pdi_variant` fails loudly if the source changes, but a refactor would need the replacements updated.

## Opportunity

Palmer's Table 12 (a 40-month western Kansas example with every intermediate column) is a candidate stage-by-stage literature fixture for REFIMPL-28 (#1630) and REFIMPL-26 (#1628). It is a scan, so it would need the transcription route used for earlier fixtures.

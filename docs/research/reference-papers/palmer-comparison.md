# Palmer cross-implementation comparison on the 344 climate divisions

**Ticket:** REFIMPL-31, [#1633](https://github.com/monocongo/climate_indices/issues/1633). **Map:** [#1602](https://github.com/monocongo/climate_indices/issues/1602).
**Pre-registration:** [`palmer-comparison-prereg.md`](palmer-comparison-prereg.md), tag `prereg/1633-1` on `7d09408abcdddbeb4ee7d423979d3ddaa3bf7a6d` (created 2026-12-06).
**Run:** 2026-12-06 from commit `4d266838037b1daeaa46fdd79430f75315774394`, a descendant of the tag, with a clean tree, on macOS 27.2.1 arm64, Python 3.14.7, NumPy 2.4.6, SciPy 1.17.1, pandas 3.1.1, GNU Fortran 16.2.0 (Homebrew GCC). All seven runs and the comparison share that commit; the comparison covers all 344 divisions with none absent.
**Status:** the registered results below were written from `results/verdicts.json` and `results/metrics.json.gz` as they came out. [Exploratory results](#exploratory-results-post-hoc-and-otherwise) include one analysis chosen after the H2a verdict was read ([Amendment 5](palmer-comparison-prereg.md#amendments)); it is marked *post hoc*.

## Result in brief

| Expectation of #1633 | Verdict | Hypotheses |
| --- | --- | --- |
| 1. Z-Index agrees across implementations when K is computed the same way | **holds** | H1a, H1b, H1c, H1d all pass |
| 2. PDSI agrees within a recursion lineage | **does not hold** | H2b and H2a fail (both were expected to); H2c and H2d pass |
| 3. Differences across lineages reproduce REFIMPL-29 | **holds** | H3 passes (rate and maximum only) |
| 4. scPDSI K and duration factors differ only through documented choices | **holds as registered, which is narrow** | H4a and H4b pass; the verdict does not cover duration factors between the library and `scpdsi-tools` |

- Every final-index difference above the reporting precision is attributed to a first differing stage; none is unattributed ([attribution](#attribution-to-a-stage)).
- H2a failed for a reason the pre-registration did not give. Its stated reason, the end-of-record flush of [ADR-0030](../../adr/0030-palmer-end-of-record-flush.md), accounts for only part of the failing months. Most of them are mid-record differences that disappear when `pdi.f` is run one division per process. [Post hoc](#post-hoc-pdif-run-one-division-per-process), this study finds that the output of the public `pdi.f` for a division differs between a 344-division process and a one-division process, which the library, computing each division on its own, does not show. That earlier divisions are the source is inferred, not measured. (REFIMPL-48 has since measured it: see the [follow-up of 2026-12-19](#post-hoc-pdif-run-one-division-per-process).)
- `scpdsi()` matches the Wells-lineage oracle arrays within 9e-7 in every division (H1d, H2d, H4b), and the Rust path is identical to the Python path (`d` = 0 in every division) for both functions on this platform (H1b, H2c).

## Registered results

The criterion is the one in the [pre-registration](palmer-comparison-prereg.md#hypotheses). *Same class* needs all 344 divisions *numerically identical* or *equivalent* (`d <= 1e-6`); *oracle* needs `d <= 5e-5` in all 344; both need a mask mismatch of 0. `d` is the largest absolute difference over a division's finite months. "Pass" counts divisions. The last column is the largest `d` over the 344 divisions.

| ID | Pair (package vs reference) | Stage | Criterion | Pass | Max d | Verdict | Known beforehand |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H1a | `library-python/pdsi` vs `pdi_f-supplied-dp` | z | same class | 344 | 4.2e-12 | pass | not measured as stated |
| H1b | `library-native` vs `library-python`, `pdsi` and `scpdsi` | z | same class | 344, 344 | 0 | pass | expected to pass |
| H1c | `library-python/scpdsi` vs `ktripa` | z | same class | 344 | 8.9e-15 | pass | not measured |
| H1d | `library-python/scpdsi` vs `wells-oracle` | z_final | oracle | 344 | 6.0e-7 | pass | asserted by the test suite |
| H2a | `library-python/pdsi` vs `pdi_f-supplied-dp` | pdsi, phdi, pmdi | same class | 34, 39, 3 | 3.86, 3.55, 5.54 | **fail** | expected to fail (ADR-0030) |
| H2b | `library-python/pdsi` vs `jonking93` | pdsi, pmdi | same class | 0, 0 | 38.3, 37.7 | **fail** | expected to fail |
| H2c | `library-native` vs `library-python`, `pdsi` and `scpdsi` | pdsi, phdi, pmdi | same class | 344 each | 0 | pass | expected to pass |
| H2d | `library-python/scpdsi` vs `wells-oracle` | pdsi, phdi, pmdi | oracle | 344 each | 4.7e-7, 4.7e-7, 8.9e-7 | pass | asserted by the test suite |
| H3 | the two recursions on the library's `pdsi()` Z, national factors | pdsi | rate and maximum | n/a | 8.1351 | pass | not measured at this commit |
| H4a | `library-python/scpdsi` vs `ktripa` | kprime, z | same class | 344, 344 | 8.9e-16, 8.9e-15 | pass | not measured |
| H4b | `library-python/scpdsi` vs `wells-oracle` | dur | oracle | 344 | 2.7e-7 | pass | asserted by the test suite |

**H3.** The two recursions disagree by more than 1e-9 on 33,213 of 528,384 months, 6.286%, against the registered 6.316% (REFIMPL-29, 33,373 months). The difference is 0.030 percentage points and the registered allowance is 0.05. The largest difference is 8.1351 against 8.135 (allowance 0.001). The allowance was written for the 177 months the flush fix changed; this study does not attribute the 160 fewer months. REFIMPL-29's six mechanisms are not re-measured.

**Follow-up, 2026-12-24: attributed.** The paragraph above is the study's text and is kept as written. REFIMPL-29's stored results already answer it: with only its end-of-record flush rule (mechanism F) harmonized, 33,213 disagreeing months remain of 33,373, which is this study's count (`attribution.remaining_disagreeing_months["only F"]` in [`palmer-recursion-divergence-results-46481c48.json`](palmer-recursion-divergence-results-46481c48.json)). So the flush changes alone account for the 160 fewer months. The two counts match; the months themselves were not compared.

**H2a, by division.** PDSI is numerically identical in 34 divisions, below reporting precision in 1, category-preserving in 15, and category-changing in 294. PHDI: 39, 1, 29, 275. PMDI: 3, 0, 9, 332.

**H2b.** All 344 divisions are category-changing for both indices, and the median per-division mean absolute difference is 0.083 for PDSI.

**H4 is narrow.** Its pass says that with the same inputs the library and `scpdsi-tools` form the same K' and unscaled Z (to 9e-15), and that the library's fitted duration factors equal the Wells-lineage oracle's (to 2.7e-7). It does not say the library and `scpdsi-tools` differ in duration factors or later stages only through documented choices. The two differ in `dur` in all 344 divisions ([attribution](#attribution-to-a-stage)), and their documented differences (the fitting procedure, the rescaling passes, the spell rules) are not separated here.

## Attribution to a stage

Per division and pair, the first compared stage that is neither numerically identical nor equivalent. A stage an implementation does not expose is skipped, so an attribution never names a stage earlier than the evidence reaches. Counts are divisions whose final index (PDSI, PHDI or PMDI) differs above reporting precision; `unattributed` is 0 for every pair.

| Pair | Divisions | First differing stage (divisions) | Reading |
| --- | --- | --- | --- |
| `library-python/pdsi` vs `pdi_f-supplied-dp` | 341 | pdsi 310, pmdi 31 | everything through Z is identical (4.2e-12); the first difference is the recursion |
| `library-python/pdsi` vs `pdi_f-supplied-sp` | 341 | d 184, ro 57, pr 53, z 22, trat 16, beta 7, pl 2 | single precision differs from the first stage that rounds differently |
| `library-python/pdsi` vs `pdi_f-published` | 341 | z 341 | its own Thornthwaite PE, so the water balance is not comparable; only Z onward is |
| `library-python/pdsi` vs `jonking93` | 344 | pr 121, pl 110, beta 48, alpha 30, delta 27, gamma 8 | the water balance, then the coefficients; `trat`, `k`, `kprime`, `z` and the departure all differ |
| `library-python/scpdsi` vs `ktripa` | 344 | dur 344 | K' and Z agree; the duration factors do not |
| `ktripa` vs `wells-oracle` | 344 | dur 344 | `dur` first differs; the oracle exposes no K' or unscaled Z, so the comparison starts there |
| `library-python/scpdsi` vs `wells-oracle` | 0 | none | |
| `library-native` vs `library-python`, both functions | 0 | none | |
| any pair against `nclimdiv` | 344 | z 344 | nClimDiv exposes Z and the indices only |

## Exploratory results (post hoc and otherwise)

Everything below is exploratory in the sense of the pre-registration. `exploratory.json` is the source of the table.

### Final indices, every pair

Median over divisions of the per-division mean absolute difference (MAE), the largest per-division maximum, and the median share of months that change class on Palmer's boundaries. The nClimDiv rows add the median same-class share.

| Pair | Index | Median MAE | Max d | Median class-change share | Same class (nClimDiv) |
| --- | --- | --- | --- | --- | --- |
| `library-python/pdsi` vs `pdi_f-supplied-dp` | PDSI | 0.0028 | 3.86 | 0.33% | |
| `library-python/pdsi` vs `pdi_f-published` | PDSI | 0.0053 | 3.86 | 0.98% | |
| `library-python/pdsi` vs `jonking93` | PDSI | 0.083 | 38.3 | 6.8% | |
| `library-python/pdsi` vs `nclimdiv` | PDSI | 0.033 | 7.63 | 2.8% | 97.2% |
| `pdi_f-supplied-dp` vs `nclimdiv` | PDSI | 0.037 | 7.63 | 3.3% | 96.7% |
| `pdi_f-published` vs `nclimdiv` | PDSI | 0.036 | 7.63 | 3.3% | 96.7% |
| `jonking93` vs `nclimdiv` | PDSI | 0.097 | 38.4 | 7.7% | 92.3% |
| `library-python/scpdsi` vs `ktripa` | PDSI | 0.29 | 8.10 | 23.5% | |
| `library-python/scpdsi` vs `nclimdiv` | PDSI | 0.76 | 9.38 | 56.2% | 43.8% |
| `ktripa` vs `nclimdiv` | PDSI | 0.69 | 10.2 | 51.9% | 48.1% |

The medians are of per-division MAEs, not the pooled median absolute difference of 0.0127 that `VALIDATION.md` reports for `pdsi()` against nClimDiv. The scPDSI pairs against nClimDiv are characterization only: nClimDiv uses fixed national factors and scPDSI self-calibrates. The PHDI and PMDI rows are in `results/exploratory.json`.

**Follow-up, 2026-12-24 ([#1644](https://github.com/monocongo/climate_indices/issues/1644)): the nClimDiv rows measure the inputs.** The PE that every run here reads comes from NCEI's 1998 heat-index constants, and the record stops in 2022. On NCEI's current inputs `pdsi()` is within 0.0051 of the product's PDSI, PHDI, PMDI and Z-Index in all 528,384 months of 1895-2022. The constants alone account for 98.8% of the months more than 0.05 away. See [`palmer-matched-inputs.md`](palmer-matched-inputs.md). The table keeps the registered inputs.

### Post hoc: `pdi.f` run one division per process

**Why.** H2a failed in 310 divisions. The registered explanation is ADR-0030's end-of-record flush, which the public `pdi.f` runs on the last deferral run of a record. That run is usually near the end, but ADR-0030 (Consequences) says it can lie two or more years before it, so distance from the end does not by itself exclude the flush. Of the 11,667 PDSI months that differ by more than 1e-6, only 271 are in the last 24 months, and in the median division the first differing month is 1,230 months before the end of the record. The differences are 1,198 episodes (median 6 months). The one-process-per-division rerun below was made to separate the two readings. Where the library and `pdi.f` disagree, the library is within 0.05 of nClimDiv in 87.5% of the months and `pdi.f` in 30.5%.

**What was tried.** The recorded double-precision executable (SHA-256 `ea7e6958…`) was run again once per division, each in a fresh process, from the same inputs. This analysis was chosen after the verdicts were read, so it is post hoc, and it replaces nothing: the verdicts above come from the registered single-process run.

| Index | Registered run (344 divisions, one process): months differing from the library | One process per division: months differing from the library | of which in the last 24 months |
| --- | --- | --- | --- |
| PDSI | 11,667 in 310 divisions, max 3.86 | **177 in 51 divisions**, max 3.42 | 177 of 177 |
| PHDI | 12,337 in 305 divisions, max 3.55 | 24 in 14 divisions, max 0.62 | 24 of 24 |
| PMDI | 16,178 in 341 divisions, max 5.54 | 858 in 262 divisions, max 5.54 | 858 of 858 |

With one process per division, Z agrees with the library to 4.2e-12, and the only differing months are in the last 24 months of the record. For PDSI there are 177 of them, the same number as the library PDSI months the flush fix (#1665) changed. The stored results keep counts and the number of differing months at each month from the end, summed over the divisions ([Amendment 9](palmer-comparison-prereg.md#amendments)), not the division each month is in, so this is a match in count and place, not a month-by-month match. The flush is the candidate explanation for the disagreement when `pdi.f` starts each division fresh; comparing the months themselves would confirm or reject it. The registered run and the per-process run differ in 11,491 PDSI months, and the library agrees with the per-process run, not the registered one.

**Mechanism: not isolated.** The unmodified source leaves `PX2` unassigned in the month X1 establishes a spell (provenance row 14), and the next month reads it. Two builds of the same patched source, made in a scratch directory and not stored, are consistent with a read of an unassigned value: compiled with signalling-NaN initialization and floating-point traps, the program stops at the statement `PX2(j,m) = .897 * X2 + Z(j,m)/3.` (upstream line 673); and `-O2` changes the PDSI output where `-O0` reproduces the recorded run. A worked case, computed in a scratch session and not stored, is division 4709, September 1995: Z is -1.783, the library gives PDSI -0.5943 (Z/3, a dry candidate restarted from zero), and the single-process `pdi.f` gives -0.8367, which implies a carried dry candidate of -0.270 that neither a restart nor a free-running candidate (-1.014) explains. That the carried value comes from the previous division's array is an inference, not a measurement.

**Follow-up, 2026-12-19 (REFIMPL-48, [#1942](https://github.com/monocongo/climate_indices/issues/1942)): isolated.** The paragraph above is the study's text and is kept as written. A later exploratory run built variants of the same instrumented source (`intercomparison/studies/refimpl-46-pdi-fidelity/isolate.py`, results in `results/isolation.json` beside it, commit `5a1e69d0`). With `PX2` cleared for each division, the 344-division process differs from the one-division runs in no month of PDSI, PHDI or PMDI. With `PPR`, `PX1` and `PX3` cleared and `PX2` left, all 11,491 PDSI months remain. A trace of the 20,859 reads of an unassigned `PX2(j,m)` found that the 63 in the first division are zero and that each of the other 20,796 holds what the previous division left in that element. So the carried value does come from the previous division's array. Run in reverse division order, the same build differs from its forward run in 19,050 PDSI months. With `-O2` in place of `-O0` the output changed in the last printed decimal only (largest difference 1.0e-12, no month over 1e-6), in Z as in the indices, and equally in the build that clears `PX2`. The scratch `-O2` build described above was not stored, so the size of the change seen then is not known. The tables are in [`pdi-f-fidelity.md`](pdi-f-fidelity.md#44-the-two-pdif-builds-and-the-many-division-process) section 4.4, and the ledger entries are P48-X, P48-O, P48-P and P48-K. The registered H2a verdict is unchanged.

**What this does not show.** It is one build (double precision, `-O0`), one division order, and one compiler. It does not show that NCEI's operational run has the same dependence; drought.gov states that the public `pdi.f` is not an exact copy of what NCEI runs. It does not show which month ordering would make the single-process run agree. (The follow-up of 2026-12-19 adds a second division order and an `-O2` build. It still does not show what NCEI's operational run does.)

### Single against double precision

In the registered single-process runs the single-precision build (`pdi_f-supplied-sp`) differs from the double-precision one by up to 1.09 PDSI and 1.09 PHDI, and in 37,560 PDSI months by more than 1e-6. Provenance D9 records at most 2.8e-5. The per-process comparison was run for the double-precision build only, so this study cannot say whether the two builds agree to D9's bound when run one division per process. REFIMPL-46 ran it ([`pdi-f-fidelity.md`](pdi-f-fidelity.md) section 4.4): Z agrees to 2.8e-5, and PDSI differs by up to 1.09 in one 14-month episode of one division.

### `jonking93`

All 344 divisions differ from the library at the water balance or the coefficients, and so in K and Z. The pre-registered candidate causes, the ten-year spin-up and the scalar T per site, are not separated here; the study has no run that removes one of them.

**Follow-up, 2026-12-24 ([#1644](https://github.com/monocongo/climate_indices/issues/1644)): separated.** The paragraph above is the study's text and is kept as written. Variants of the same Octave run remove three rules one at a time: the loss from the under layer without a floor at zero, one ratio of demand to supply per site, and the calibration years in a separate water balance. With the library's recursion on its Z, flooring the loss takes the largest PDSI difference from 38.3 to 8.2, and removing all three takes the median division MAE from 0.055 to 0.000 and the largest difference to 3.7. The variant for the calibration years also removes the ten-year spin-up, so the two are not separated from each other. The spin-up was a registered candidate; the floor was not. See [section 4.6 of the matched-input report](palmer-matched-inputs.md#46-jonking93pdsi) and ledger entry P31-J. The registered H2b verdict is unchanged.

### `scpdsi-tools` is not Wells-like

At the pinned commit its establishment, quiet-spell and abatement rules are the `pdi.f`-side ones, so under the survey rubric it is neither Wells-like nor NCEI-like (corrected in [`palmer-comparators.md`](palmer-comparators.md)). This is why no same-lineage hypothesis uses it. K' and Z agree with the library to 9e-15, so the 0.29 median MAE of the final index starts at the duration factors and cannot be split further here.

## Limits

- Neighbouring divisions are spatially correlated, so the bootstrap intervals in the stored metrics understate uncertainty.
- One platform. The Python and native paths were compared on macOS arm64 only; the x86 path is not measured.
- Own-PE experiments were not run, except the as-published `pdi.f`; the PE-method comparison belongs to REFIMPL-32 ([#1634](https://github.com/monocongo/climate_indices/issues/1634)).
- No comparator's maintainers have reviewed these configurations (REFIMPL-06, [#1608](https://github.com/monocongo/climate_indices/issues/1608)).
- The `jonking93` recipe printed `error: ignoring const execution_exception& while preparing to exit` after its own checks (528,384 of 528,384 months finite). It wrote all outputs and its provenance. This is console output and is not stored.
- In the registered configuration (344 divisions in one process) the output of `pdi.f` for a division differs from its output in a one-division process (11,491 PDSI months). This study inferred that the earlier divisions in the process are the source and did not measure it; REFIMPL-48 measured it on 2026-12-19 ([follow-up](#post-hoc-pdif-run-one-division-per-process)): the source is the `PX2` element the previous division left. The registered H2a verdict stands; the post hoc rerun shows where the months are.

## Rerun on v3.4.1, 2026-12-26

The seven runs, the comparison and the post hoc analyses were repeated at the release tag `v3.4.1` (`e27bcd9a876d152bc6275bd92c6f976d0b40edc4`), a descendant of the pre-registration tag, with a clean tree, on macOS 27.3.1 arm64, Python 3.14.7, NumPy 2.4.6, SciPy 1.17.1, pandas 3.1.2 and GNU Fortran 16.2.0 ([Amendment 11](palmer-comparison-prereg.md#amendments)). No result changed, and every hypothesis keeps its verdict: H2a and H2b still fail.

- `metrics.json`: three of 2,931,601 values differ, namely the date, the commit and the digest of `inputs.json`.
- `attribution.json` and `exploratory.json` are byte-identical. `verdicts.json` differs in the commit.
- `exploratory-pdi-per-process.json` differs in the commit and the digest of the `pdi.f` executable.
- `inputs.json` differs in the commits, the pandas and macOS versions, the digest of `uv.lock`, the digests of the three `pdi.f` executables, and those of the 14 `temps.npy` files that were corrected after the registered run ([#1722](https://github.com/monocongo/climate_indices/issues/1722)).

The executables have new digests although the compiler version is the same. The reason was not traced. The new files are beside the originals, with `-v3.4.1` in their names. This report and the paper keep reading the originals. The commands are in the [command sheet](reproducibility.md#all-palmer-studies-at-one-release-tag).

## Post hoc checks on the v3.4.1 arrays, 2027-01-01

Four checks for [#2050](https://github.com/monocongo/climate_indices/issues/2050). Three are here. The fourth, two divisions run through `pdi.f` in both orders, is in [`pdi-f-fidelity.md`](pdi-f-fidelity.md#45-two-divisions-in-both-orders-post-hoc-2027-01-01) section 4.5. All were chosen after the results above were read, so all are post hoc. They change no stored result.

**The arrays were rebuilt, and the stored digest was not reproduced.** The `work/` directory of the v3.4.1 rerun was not used. The seven runs were made again at `v3.4.1` (`e27bcd9a`) with a clean tree, on Linux x86-64 with Python 3.14.7 and GNU Fortran 16.2.0 (conda-forge). The rebuilt `metrics.json` has SHA-256 `5e88ebcf…`, and the stored one has `8935a917…`. The likely cause is the platform: the stored run was made on macOS arm64, and the last bits of some results differ. On 2027-01-01 the maintainer accepted the rebuilt arrays in place of the kept ones that #2050 asks for, under the limits below. They were set after that failure and before the checks were run, so they are post hoc too:

- Every category value of the standard indices must be identical. All 495,520 are.
- Every month count of the double-precision `pdi.f` runs must be identical. All are.
- Every other number must be within 0.005, half of the last decimal that NCEI publishes. Of 285,558 numbers, 33,012 differ, by 6.5e-6 at most.

Seven difference-class labels moved, all for numbers next to a class limit and all in pairs with a single-precision `pdi.f` build. Each result file lists them under `arrays`, with both digests. `rebuilt.py` makes this check, and every script below stops if it fails. It also computes the error statistics of every division again from the arrays, and stops unless they equal those in the rebuilt `metrics.json`.

### Category columns under two boundary rules

**Question.** The category columns above put a value on a class boundary in the drier class. The [recursion study](palmer-recursion-divergence.md) puts it in the class farther from zero. The two rules differ on the wet side only: +2.00 is slightly wet under the first and moderately wet under the second. Does the choice change the columns?

**Result.** Yes, a little, and only beside a series that is published to two decimals. The registered columns were computed again first, and each equals its stored value exactly. Then the same pairs and arrays were classified by the second rule. The computed series have no value on a wet boundary, except for one month each of PDSI and PHDI in the single-precision `pdi_f-supplied-sp`. nClimDiv has 2,701 (PDSI), 2,769 (PHDI) and 3,067 (PMDI), and `pdi_f-published` has 2,854, 2,833 and 2,987.

Division-months in different classes, of 528,384, and the medians over divisions, for every row whose count changes. Where a percentage changes at the printed precision, both values are given, the registered rule first:

| Pair | Index | Drier class (registered) | Farther from zero | Median class-change share | Same class (nClimDiv) |
| --- | --- | --- | --- | --- | --- |
| `jonking93` vs `nclimdiv` | PDSI | 43,618 | 44,587 | 7.7% → 8.0% | 92.3% → 92.0% |
| `jonking93` vs `nclimdiv` | PMDI | 41,781 | 43,196 | 7.2% → 7.6% | 92.8% → 92.4% |
| `library-python/pdsi` vs `nclimdiv` | PDSI | 18,938 | 19,358 | 2.8% → 2.9% | 97.2% → 97.1% |
| `library-python/pdsi` vs `nclimdiv` | PHDI | 18,864 | 19,472 | 2.8% → 3.0% | 97.2% → 97.0% |
| `library-python/pdsi` vs `nclimdiv` | PMDI | 22,284 | 22,859 | 3.4% → 3.5% | 96.6% → 96.5% |
| `library-python/pdsi` vs `pdi_f-published` | PDSI | 5,829 | 5,772 | 0.98% → 0.91% |  |
| `library-python/pdsi` vs `pdi_f-published` | PHDI | 5,065 | 5,056 | 0.78% |  |
| `library-python/pdsi` vs `pdi_f-published` | PMDI | 6,269 | 6,208 | 1.0% → 0.98% |  |
| `library-python/pdsi` vs `pdi_f-supplied-sp` | PDSI | 2,804 | 2,805 | 0.33% |  |
| `library-python/pdsi` vs `pdi_f-supplied-sp` | PHDI | 2,337 | 2,338 | 0.26% |  |
| `pdi_f-published` vs `nclimdiv` | PDSI | 21,202 | 21,200 | 3.3% | 96.7% |
| `pdi_f-published` vs `nclimdiv` | PHDI | 20,710 | 20,741 | 3.3% | 96.7% |
| `pdi_f-published` vs `nclimdiv` | PMDI | 25,055 | 25,049 | 3.9% → 4.0% | 96.1% → 96.0% |
| `pdi_f-supplied-dp` vs `nclimdiv` | PDSI | 21,347 | 21,767 | 3.3% → 3.4% | 96.7% → 96.6% |
| `pdi_f-supplied-dp` vs `nclimdiv` | PHDI | 20,767 | 21,372 | 3.2% → 3.3% | 96.8% → 96.7% |
| `pdi_f-supplied-dp` vs `nclimdiv` | PMDI | 25,022 | 25,613 | 3.9% → 4.0% | 96.1% → 96.0% |

The largest change in a printed percentage is 0.4 points, in PMDI for `jonking93` against nClimDiv. For the library against nClimDiv the same-class share changes from 97.2% to 97.1% (PDSI), 97.2% to 97.0% (PHDI) and 96.6% to 96.5% (PMDI). No count changes for the library against itself on the native path, against `jonking93`, or against `pdi_f-supplied-dp`. The table under [Final indices, every pair](#final-indices-every-pair) keeps the registered rule.

Result: `intercomparison/studies/refimpl-31-palmer/results/category-rule-v3.4.1.json`, with both sets of columns for every pair.

### The largest `jonking93` difference

**Two baselines.** The typical PDSI difference between `JonKing93/pdsi` and the library depends on the recursion. With the package's own recursion the median division MAE is 0.083. With the library's recursion on the package's Z it is 0.055. The largest difference is 38.3 under both.

**Where it is.** Division 3904, December 1896. The library's PDSI is 3.05 and the package's is −35.29, a difference of 38.34. Z is −1.53 and −105.87.

**Inputs.** Both calculations read the same precipitation, PE and soil capacity (8.0 inches), in inches. None of the inputs is missing or negative, so neither units nor a missing-value code is the cause.

**First parting.** With limits of 0.005 for a monthly value and 0.0005 for a coefficient (both post hoc), the two calculations part in January 1895, the first month, at the soil moisture that the month starts with. The package starts from ten years of mean climate and the library from full soil. Potential recharge and potential runoff, the first two stages in the registered order, both follow from it, so both differ, by 4.03 inches. This gap is gone after March 1895, and it is not the cause of the 38.3.

**Cause.** The cause is the December loss coefficient δ: 0 in the library and −361.85 in the package. The package floors the change of the under layer at zero, but it records the loss without that floor, so a recorded loss can be negative. This happens in 89 of the 720 calibration months, and in 19 of the 60 Decembers. The mean December loss is then −0.034 inches. The mean December potential loss is only 0.000095 inches, because one December of the 60 has any. δ is the ratio of the two. In December 1896 PE is 0.103 inches, so the loss term alone adds 37.4 inches to the CAFEC precipitation:

| December 1896, inches | Library | Package |
| --- | --- | --- |
| Precipitation | 0.030 | 0.030 |
| CAFEC evapotranspiration term | 0.103 | 0.103 |
| CAFEC recharge term | 0.455 | 0.455 |
| CAFEC runoff term | 0.001 | 0.001 |
| CAFEC loss term | 0.000 | 37.416 |
| Departure | −0.529 | −37.945 |

**Test.** With the recorded loss floored at zero, the edit that [`variants.py`](palmer-matched-inputs.md#46-jonking93pdsi) makes, December δ is 0 and the difference in that month falls from 38.34 to 0.07. The largest difference in the division is then 1.59, in July 1991. The 8.2 of section 4.6 of that report is the largest over all 344 divisions.

Result: `intercomparison/studies/palmer-jonking93-variants/results/largest-difference-v3.4.1.json`, with the months over each limit for every stage.

### The `jonking93` driver against the package's own `pdsi()`

**Question.** The comparison does not call the package's entry point, `pdsi()`, because that function computes its own PE from temperature. Its driver, `jk_run_all.m`, repeats the steps of `pdsi.m` on the PE of the comparison. The recipe's earlier check set `pdsi()` beside the driver for division 0101, but the two had different PE. The median Z difference was 0.0118, which mixes the PE with any difference in the steps. Does the driver repeat `pdsi()` when both have the same PE?

**Result.** Yes, to rounding error, on the three divisions tested. `pdsi()` was run on 0101, on 3904 (the division above, with 511 months without PE) and on 0807 (the warmest, with 556 months above 26.5 °C, where the PE formula takes another branch). The driver then ran on the PE that `pdsi()` returned. The largest differences over the three divisions:

| Quantity | Largest difference | Limit (post hoc) |
| --- | --- | --- |
| Coefficients α, β, γ and δ | 7.3e-15 | 0.0005 |
| K | 8.9e-16 | 0.0005 |
| Z | 2.8e-14 | 0.005 |
| PDSI | 7.1e-15 | 0.005 |

`pdsi()` does not return its coefficients. They come from a copy of `pdsi.m` with one more output, and the run stops unless the copy returns the index, Z and PE of `pdsi()` bit for bit. The other 341 divisions were not run through `pdsi()`.

Result: `intercomparison/studies/palmer-jonking93-variants/results/entry-point-v3.4.1.json`.

### Commands

`$WORK` is the work directory of the [v3.4.1 command sheet](reproducibility.md#all-palmer-studies-at-one-release-tag), after its `study.py` and `exploratory.py` steps. Those steps run on a checkout of the tag, which does not have the scripts below. Keep `$WORK`, and run them from a later revision that has them: `git switch main` and `uv sync --locked`. `$OUT` is an absolute path outside the checkout, because the scripts refuse a checkout with uncommitted files. The records were written at `4c8cb4c0`. The last two commands need git, docker and the network, and the third reads what the second wrote.

```bash
uv run python intercomparison/studies/refimpl-31-palmer/category_rule.py --work "$WORK" --results "$OUT"
uv run python intercomparison/studies/palmer-jonking93-variants/largest.py --work "$WORK" --results "$OUT"
uv run python intercomparison/studies/palmer-jonking93-variants/entry_point.py --work "$WORK" --results "$OUT"
```

## Reproduce

The registered run is made at the registered revision. `exploratory.py` was added after it, so the post hoc analyses are run from a later revision. `work/` is gitignored and so survives the switch.

```bash
git switch --detach 4d266838
STUDY=intercomparison/studies/refimpl-31-palmer
WORK=$PWD/$STUDY/work
```

Run the "Analysis code" block of [the pre-registration](palmer-comparison-prereg.md) here, which builds `$WORK` from a clean tree. Then return to the revision you came from, which must contain `exploratory.py` (this report's branch, or `main` once it is merged):

```bash
git switch -
.venv/bin/python $STUDY/verdicts.py $WORK/results
.venv/bin/python $STUDY/exploratory.py summary $WORK/results
.venv/bin/python $STUDY/exploratory.py pdi-per-process --work $WORK
```

Since that revision, `study.py` and `_provenance.py` have changed how they invoke git and look up the pre-registration tag. `study.py` now also writes manifest paths with forward slashes on Windows to match the registered manifest. `verdicts.py` and `exploratory.py` read the stored `results/` and do not call that lookup. `pdi-per-process` stops before it runs anything unless the fixture checksums, the recorded executable, the soil file and the three runs it reads match `$WORK/results/inputs.json`, which `study.py compare` wrote ([Amendment 10](palmer-comparison-prereg.md#amendments)). A pass shows that `$WORK` and the fixtures are still those of the run that was compared. It does not show that this is the registered run: a `$WORK` that was rebuilt with a different library passes against its own manifest. To check that, compare the file with the committed `results/inputs.json`. The check skips the `temps.npy` files: only the as-published `pdi.f` reads them, the supplied-PE runs read `pet.npy` and `precips.npy`, and 14 of them changed with the T1 1.0.1 sign fix after the registered run ([Amendment 9](palmer-comparison-prereg.md#amendments)).

The stored files are in [`intercomparison/studies/refimpl-31-palmer/results/`](https://github.com/monocongo/climate_indices/tree/main/intercomparison/studies/refimpl-31-palmer/results): `inputs.json` (checksums, provenance), `attribution.json`, `verdicts.json`, `exploratory.json`, `exploratory-pdi-per-process.json`, and `metrics.json.gz` (3.4 MB; the uncompressed file has SHA-256 `c6bcc95cb39be1b262628698b08501656fca2dcafc0acfbebcd100193be50b57`). `verdicts.py` reads the gzipped file directly.

## Specifications for manuscript 2

Venue and framing are not decided here ([#1812](https://github.com/monocongo/climate_indices/issues/1812)). These are data specifications, not prose.

Rendered by `uv run python intercomparison/figures/make.py` (REFIMPL-40, [#1642](https://github.com/monocongo/climate_indices/issues/1642)) into [`manuscript-2/`](manuscript-2/): tables 1 to 5 as LaTeX fragments, figures 1 to 3 as PDF, and the numbers ledger (`numbers.json`, `numbers.tex`) that `intercomparison/figures/check_numbers.py` holds manuscript text to.

**Scope.** By the maintainer's decision of 2026-12-18 ("Paper B first" in the [map](https://github.com/monocongo/climate_indices/issues/1602)), manuscript 2 reports the standard family only. Tables 1 to 4 and figures 1 to 3 leave out the runs, pairs and hypotheses on the self-calibrating index (`library-*/scpdsi`, `ktripa`, `wells-oracle`). Table 2 names the registered hypotheses it does not show. This report keeps every registered result, and the registered results in the stores are unchanged.

**Tables**

1. *Implementations and configurations.* One row per run: implementation, pin, rung, configuration. Source: [the pre-registration table](palmer-comparison-prereg.md#implementations-and-configurations) and `results/inputs.json`.
2. *Registered hypotheses and verdicts.* The table under [Registered results](#registered-results), one row per hypothesis row, with the known-beforehand column kept so the replications are not read as new predictions. Source: `results/verdicts.json`.
3. *First differing stage.* The table under [Attribution](#attribution-to-a-stage), one row per pair. Source: `results/verdicts.json`, key `attribution`.
4. *Final-index agreement.* Median per-division MAE, largest `d`, class-change share, and for nClimDiv the same-class share, for PDSI, PHDI and PMDI. Source: `results/exploratory.json`.
5. *`pdi.f` one process against many* (main text, Table 5, marked post hoc). The three-row table under [post hoc](#post-hoc-pdif-run-one-division-per-process). Source: `results/exploratory-pdi-per-process.json`.

**Figures**

1. *Stage chain by pair.* Rows are pairs, columns are the stages in the registered order; a cell is the share of divisions whose class at that stage is numerically identical or equivalent, blank where the stage is not exposed. Only the stages a shown pair exposes are drawn. Of the three `pdi.f` configurations, only `pdi_f-supplied-dp` agrees with the library through Z in every division. Its first differences occur in the recursion. Source: `results/attribution.json`, `class_counts`.
2. *Where the differences are in the record.* For `pdi_f-supplied-dp` against the library, the count of differing PDSI months by distance from the end of the record, for the registered run and for one process per division, on a log axis. Shows 11,667 months spread through the record against 177 in the last 24. The x axis is the years before the end of the record (linear) and the y axis the differing months in that year (log); a year with none is left blank, and the per-process run's two years are marked. Source: `results/exploratory-pdi-per-process.json`, `pdsi.<run>.months_by_month_from_end`, the differing months summed over the 344 divisions at each month counted back from the end (element 0 is the last month), which the figure sums in 12-month blocks. The figure refuses a histogram that does not add up to the stored `months` and `months_in_last_24`.
3. *Per-division maximum difference.* Empirical CDF over the 344 divisions of `d` for PDSI, one curve per pair (a pair with `d` = 0 in every division cannot be drawn on the logarithmic axis and is named in the legend), with vertical lines at 0.005, 0.5 and Palmer's category width. Source: the per-division row 5 records in `metrics.json.gz`.

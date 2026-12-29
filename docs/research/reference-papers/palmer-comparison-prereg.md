# Pre-registration: Palmer cross-implementation comparison (REFIMPL-31)

Issue: [REFIMPL-31](https://github.com/monocongo/climate_indices/issues/1633), part of the [reference-implementation map](https://github.com/monocongo/climate_indices/issues/1602).
Date: 2026-11-30. Tag: `prereg/1633-1`, created 2026-12-06 on `7d09408a` ([Amendment 1](#amendments)).
Protocol: [`protocol.md`](protocol.md) version 1.1.0.

This file fixes the hypotheses, sample, configurations, and analysis code before the study runs.
It reports no result.
The maintainer of `climate_indices` wrote the protocol and runs the study.

## What was already known

This pre-registration is not blind. These observations existed when the thresholds below were written:

- [`palmer-comparators.md`](palmer-comparators.md): smoke runs of the three comparators on the 344 divisions, against nClimDiv, the library fixtures, and the Wells oracle fixtures. Examples: 1.4% of published-`pdi.f` PDSI months are more than 0.05 from the library fixtures; `ktripa/scpdsi-tools` is within 0.05 of the Wells oracle on 24.7% of PDSI months.
- [`palmer-provenance.md`](../../algorithm_refs/palmer-provenance.md) D9: REFIMPL-46 measured agreement within 1.2e-14 between the library and a double-precision `pdi.f` build, *before* the end-of-record flush fixes ([ADR-0030](../../adr/0030-palmer-end-of-record-flush.md)) changed the library on purpose.
- [`palmer-recursion-divergence.md`](palmer-recursion-divergence.md): on one Z series with Palmer's national duration factors, the two recursions disagree on 6.316% of months, by up to 8.135, also before those fixes.
- [`palmer-rust-parity.md`](palmer-rust-parity.md): the Python and Rust paths are byte-identical on macOS arm64.
- The pilot below.

Several rows of the [hypotheses table](#hypotheses) therefore have outcomes that are already known or expected. They are replications, not tests of a new prediction:

| Rows | What is already known | Source |
| --- | --- | --- |
| H1b, H2c | expected to pass | `palmer-rust-parity.md` |
| H1d, H2d, H4b | asserted for all 344 divisions at `atol=5e-5` by the test suite, so expected to pass | `tests/test_scpdsi.py::test_climate_division_matches_scpdsi_oracle` |
| H2a | expected to fail | ADR-0030 |
| H2b | expected to fail: 69.9% of `jonking93` PDSI months were within 0.05 of the library fixtures | `palmer-comparators.md`, before the flush fix |

H1a, H1c, H3, and H4a have not been measured as stated here (H1a was measured before the flush fix, by D9).

### Pilot

On 2026-11-30 each run was made for division 0101 only, to test the code.
Up to the writing of this file, what had been looked at was: the `ktripa` recipe's own printout against the Wells oracle for 0101 (medians near 0.13 for scPDSI, 0.05 for the self-calibrated Z), and two parse checks internal to one run (the instrumented `pdi.f` reads the supplied PE back to within 5e-13, and its K, K' and mean departures satisfy Palmer's 17.67 identity).
The pilot's cross-implementation metrics were written to disk and not opened.
The code review that followed read source only. It found that the first `library-native` runs had computed the public outputs in Python, and that `scpdsi-tools` does not use the Wells spell rules. The hypotheses table was revised for the second finding before the tag: two same-lineage rows comparing `scpdsi-tools` were removed. No pilot result informed the revision. The pilot was then repeated for 0101 with the revised recipes and code, and again its metrics and attribution files were not opened.

## Sample

- **Population:** the 344 US climate divisions of `tests/fixture/nclimdiv/divisions.json`. All are used, so there is no selection rule. `n_units` = 344.
- **Record:** January 1895 to December 2022 (1536 months). **Calibration Period:** 1931 to 1990.
- **Inputs:** `tests/fixture/palmer/<division>/precips.npy` and `pet.npy` (inches), and `tests/fixture/palmer_awc.json`. `temps.npy` feeds only the as-published `pdi.f`. `study.py compare` records a checksum for each input.
- **Seed:** 1633, for the bootstrap over divisions.

## Implementations and configurations

Pins are listed here because [`comparators.lock.yaml`](comparators.lock.yaml) does not cover the Palmer comparators.
Each configuration is the recipe or script at the tagged commit.

| Run | Implementation and pin | Configuration | Rung |
| --- | --- | --- | --- |
| `library-python/pdsi`, `/scpdsi` | `climate_indices` at the tagged commit | `study.py library --backend python` | P1 |
| `library-native/pdsi`, `/scpdsi` | the same commit, Rust extension built with `maturin develop --release` | `study.py library --backend native` | P1 |
| `pdi_f-published` | NCEI `pdi.f` sha256 `e0c58ccbdc5fe694e9218e317065cf14cb6095de329e1dd43087fab67f20cb9e`, `soilcnst.asc` sha256 `40fc3a55a0c91aa1f83ce753b45950b2dbebad7c2fb7d23c9e829416cae588c2`; gfortran | `containers/palmer-ncei-pdi/run.sh <repo> <work> published` (its own Thornthwaite PE) | P0 |
| `pdi_f-supplied-dp` | the same sources | `... supplied-dp` (`instrument.py`, double precision) | P1 |
| `pdi_f-supplied-sp` | the same sources | `... supplied-sp` (`instrument.py`, the published single precision) | P1 |
| `jonking93` | `JonKing93/pdsi` `9a636117577f476a93f206897fb91dc94d4eddc2`, Octave image `gnuoctave/octave@sha256:100d394c57b86469748d26ddafcf73a1074338a66dabcababe2e4e05146772b9` | `containers/palmer-jonking93/run.sh` (supplied PE) | P1 |
| `ktripa` | `ktripa/scpdsi-tools` `c73b22c89218236e766fbf2895f2a16ebd8f366e`; Wells K and duration factors with `pdi.f`-side spell rules | `containers/palmer-ktripa/run.sh` | P1 |
| `wells-oracle` | the committed `sc*.npy` and `scdurfact.npy` arrays (Wells C++ lineage, `Sibada/scPDSI`) | fixtures; stored outputs only | P1 |
| `nclimdiv` | `tests/fixture/nclimdiv` | fixtures; operational product, two decimals | P0 |

Each run writes a `provenance.json` as its last step: the repository commit and whether the tree was modified when the run started or when it ended, the platform, the Python, NumPy, SciPy, and pandas versions, the `uv.lock` checksum, and, per recipe, the upstream pins, the container image, or the gfortran version and flags. The gfortran version is the host's and is recorded, not pinned. `compare` copies these into `results/inputs.json` with the seed, the Calibration Period, and the input checksums, and the metrics document carries that file's checksum. With `--prereg-tag`, `compare` refuses to run unless every run is present, from the commit being compared, and from an unmodified tree, and the comparison covers all 344 divisions, each exactly once. With or without a tag, it writes nothing if the commit, or whether the tree is modified, differs between its start and the point where it has hashed its inputs. Both this check and the one in each run's `provenance.json` look at the checkout only at those two points. A change made and reverted between them is not detected, so neither a clean record nor an input checksum proves which bytes a run computed on. With or without a tag, `compare` also refuses a run whose recorded backend or mode differs from its directory name, and a division listed twice. Of the protocol's C6 fields, the period label is the calendar month, no output bound applies, and the C4 zero-handling inputs do not apply to PDSI.
No comparator's maintainers have reviewed these configurations (REFIMPL-06, [#1608](https://github.com/monocongo/climate_indices/issues/1608)).

`instrument.py` changes two things in a scratch copy of `pdi.f`: PE is read from the temperature input instead of computed, and the inputs and outputs are widened to 12 decimals, with K', the mean absolute departure, and T added to the coefficient record.
It is an exception to the REFIMPL-30 recipe rule that only the parameter statement is edited.
The unpatched program stays as the as-published run.

**One departure from the protocol's safeguards.** Every library index that is compared across implementations comes from the public `pdsi()` and `scpdsi()`. No public function returns the earlier stages, so `study.py` reads them from the private functions those two call, in the same order, and a run stops if this chain does not reproduce the public Z-Index of `pdsi()` exactly. H3 also calls the two private recursion functions, because no public function runs the Wells recursion on a given Z with the national factors.

**Rust dispatch.** The library uses Rust only when every NumPy floating-point error policy is `ignore`. `study.py` sets that policy for both backends, and the native run stops unless every Palmer kernel was called.

## Rungs

P0 and P1 of the [Palmer ladder](protocol.md#palmer-ladder) are run.
Spin-up and initial state, K form, recursion rules, and rescaling passes are unalignable, so a P1 difference between two different implementations is a residual with those axes unaligned.
The Python and native library runs of one function (H1b, H2c) share all four, so a difference between them is a backend difference.
#1633 asks for each implementation's own PE as a separate experiment. This pre-registration runs only `pdi_f-published`, and that is a reduction in scope. `JonKing93/pdsi` could be run on its own PE with the latitude in `soilcnst.asc` (the recipe does so for 0101, but `compare` does not read it), and the library's `eto_thornthwaite` is not run either. `scpdsi-tools` derives PE from daily temperature, which the fixtures do not have. The PE-method comparison belongs to REFIMPL-32 ([#1634](https://github.com/monocongo/climate_indices/issues/1634)).

## Class edges and stages

- **Difference classes:** the protocol's thresholds. For PDSI, PHDI, and PMDI the class edges are Palmer's category boundaries, -4, -3, -2, -1, -0.5, 0.5, 1, 2, 3, 4, with the upper-edge-inclusive rule; the five classes up to -0.5 are the drought classes. Other stages have no class edges, so a difference above 0.005 is *above reporting precision*.
- **Stage order, for attribution:** water balance (PR, PRO, PL, R, total loss, ET, runoff); CAFEC (alpha, beta, gamma, delta, T) and the departure d; K', K, the unscaled Z; duration factors; the self-calibrated Z; PDSI, PHDI, PMDI.
- **Attribution rule:** per division and pair, the first *compared* stage that is neither *numerically identical* nor *equivalent*. A stage an implementation does not expose is skipped, and the report lists the stages compared, so an attribution never names a stage earlier than the evidence reaches.

| Run | Stages not available |
| --- | --- |
| `pdi_f-supplied-*` | duration factors (the literals .897 and 1/3 in the source); d is derived as Z / K |
| `pdi_f-published`, `nclimdiv` | everything before Z |
| `jonking93` | R, total loss, ET, and runoff over the full record; duration factors; PHDI |
| `ktripa` | alpha to delta and T (the departure carries them) |
| `wells-oracle` | everything except the duration factors, the self-calibrated Z, and the indices |

## Hypotheses

They are the four expectations of [#1633](https://github.com/monocongo/climate_indices/issues/1633).
The measure is the difference class (row 5) of each division's pair of series.
A *same-class* criterion passes only when all 344 divisions are *numerically identical* or *equivalent* (`d <= 1e-6`).
An *oracle* criterion applies to the Wells oracle, whose stored arrays the library is held to at an absolute tolerance of 5e-5: it passes only when `d <= 5e-5` in all 344 divisions.
Under both, the mask mismatch (row 9) must also be 0 in every division, so months present on one side only cannot pass.
A hypothesis passes only when every row under it passes; each row is also reported on its own.

| ID | Expectation | Pair (package vs reference) | Stage | Criterion |
| --- | --- | --- | --- | --- |
| H1a | Z agrees where K is computed the same way | `library-python/pdsi` vs `pdi_f-supplied-dp` | z | same class |
| H1b | | `library-native` vs `library-python`, both functions | z | same class |
| H1c | | `library-python/scpdsi` vs `ktripa` | z (unscaled) | same class |
| H1d | | `library-python/scpdsi` vs `wells-oracle` | z_final | oracle |
| H2a | PDSI agrees within a recursion lineage | `library-python/pdsi` vs `pdi_f-supplied-dp` | pdsi, phdi, pmdi | same class |
| H2b | | `library-python/pdsi` vs `jonking93` | pdsi, pmdi | same class |
| H2c | | `library-native` vs `library-python`, both functions | pdsi, phdi, pmdi | same class |
| H2d | | `library-python/scpdsi` vs `wells-oracle` | pdsi, phdi, pmdi | oracle |
| H3 | Differences across lineages reproduce REFIMPL-29 | the two recursions on the library's `pdsi()` Z, national factors | pdsi | see below |
| H4a | scPDSI K differs only by documented choices | `library-python/scpdsi` vs `ktripa` | kprime and z | same class |
| H4b | scPDSI duration factors differ only by documented choices | `library-python/scpdsi` vs `wells-oracle` | dur | oracle |

- **H1 and `jonking93`.** It is not in H1: its source forms T as one scalar per site by matrix right-division and starts the water balance from a ten-year spin-up, so its K is not computed the same way.
- **H2b** is in H2 because `palmer-comparators.md` classes `jonking93` as NCEI-like. Its different K gives it a different Z, so a failure does not by itself show a different recursion; the attribution shows the first differing stage.
- **No H2 row for `scpdsi-tools`.** Its establishment, quiet-spell, and abatement rules are the `pdi.f`-side ones (`palmer-comparators.md`, correction of 2026-11-30), so it shares a recursion lineage with neither the Wells arrays nor `scpdsi()`, and it has fitted duration factors and a different K from `pdsi()`. Its pairs are exploratory.
- **H2a is expected to fail** because ADR-0030 changed the end-of-record flush on purpose. The verdict stands as registered. Whether the differing months are flush months is exploratory.
- **H3** passes when the share of months with `|difference| > 1e-9` is within 0.05 percentage points of 6.316% and the largest difference is within 0.001 of 8.135. The 0.05 points allow for the flush fix (#1665), which changed 177 library PDSI months, 0.034 points of the record. H3 tests the rate and the maximum only. REFIMPL-29's six *mechanisms* are not re-measured, because its script is pinned to an earlier commit, so expectation 3 gets a verdict on the rate and maximum only.
- **H4** passes when H4a and H4b pass. Its verdict covers two things: with the same inputs the two implementations form the same K' and unscaled Z, and the library fits the duration factors of the Wells lineage. It does **not** show that the library and `scpdsi-tools` differ in duration factors or later stages only through documented choices. Their documented differences are the fitting procedure (the library follows the C++ window list and correlation trimming, provenance rows 23 to 26; `scpdsi-tools` fits every window length from 1 to 48 months), the rescaling (three fixed passes, D7, against damped iteration for up to eight), and the spell rules above. Their effects are not separated, and their sizes are exploratory.

## Measures reported

For every pair in `study.PAIRS` and every compared stage: rows 4, 5, and 9 per division. For PDSI, PHDI, and PMDI also row 6 on the edges above and, for the nClimDiv pairs, rows 7 and 8 (C3).
Across divisions: rows 16 and 17 for every numeric scalar of rows 4, 6, 7, and 9 (the bootstrap interval is keyed on the summarized row). Neighbouring divisions are spatially correlated, so these intervals understate uncertainty.
Series-level classes are reported as counts per class over the 344 divisions.

## Exclusions and floors

- No division is excluded. Non-finite months leave a pair's measures and are counted in the mask mismatch. NCEI's -99.99 and `pdi.f`'s -99 codes are read as missing.
- If a run fails for a division, the study stops; excluding it is an amendment.
- nClimDiv is published to two decimals and the committed inputs are not byte-identical to NCEI's, which gives a practical floor near 0.013. No hypothesis uses nClimDiv.
- The published `pdi.f` prints two decimals, so its pairs cannot be closer than *below reporting precision*.

## Exploratory

Everything not in the hypotheses table or H3 is exploratory, including:

- every nClimDiv pair (C3, descriptive);
- the published and single-precision `pdi.f` pairs, and reconciling the 2.8e-5 bound of provenance D9 with the 1.4% of months in `palmer-comparators.md`;
- the stage attribution itself, the effect of the `jonking93` spin-up and scalar T, and the cause of the `scpdsi-tools` gap to the Wells oracle;
- every `scpdsi-tools` result outside H1c and H4a, including `ktripa` against `wells-oracle`.

## Analysis code

[`intercomparison/studies/refimpl-31-palmer/study.py`](https://github.com/monocongo/climate_indices/blob/main/intercomparison/studies/refimpl-31-palmer/study.py) with `intercomparison/metrics.py`, at the tagged commit.

```bash
STUDY=intercomparison/studies/refimpl-31-palmer
WORK=$PWD/$STUDY/work
RECIPES=docs/research/reference-papers/containers
uv run maturin develop --release
.venv/bin/python $STUDY/study.py library --work $WORK --backend python
.venv/bin/python $STUDY/study.py library --work $WORK --backend native
for MODE in published supplied-sp supplied-dp; do bash $RECIPES/palmer-ncei-pdi/run.sh . $WORK/pdi_f-$MODE $MODE; done
bash $RECIPES/palmer-jonking93/run.sh . $WORK/jonking93
bash $RECIPES/palmer-ktripa/run.sh . $WORK/ktripa
.venv/bin/python $STUDY/study.py compare --work $WORK --prereg-tag prereg/1633-1
```

`compare` writes `results/inputs.json`, `results/attribution.json`, and then `results/metrics.json` under the work directory, after removing any earlier set; a set without `metrics.json` is incomplete. All seven run directories (two library backends, three `pdi.f` modes, `jonking93`, and `ktripa`) must be present, and compared over all 344 divisions, for the result to qualify.

## Procedure

1. This file, the recipes, and the analysis code are merged.
2. The maintainer approves an annotated tag `prereg/1633-1`, with the date in its message, on that commit of `main`, and its push.
3. The study runs from that commit or a descendant. Its results cite the tag and the commit.
4. Anything changed after the tag is an amendment: dated, listed with its reason, and marked *post hoc* wherever it affects a number.

## Amendments

Amendments 1 to 4 are dated 2026-12-06. They were made after the tag and before the study ran, and before any comparison output was opened. None changes a hypothesis, a threshold, the sample, or a number, so none is marked *post hoc*. A later amendment that affects a number will be.

1. **The tag exists.** `prereg/1633-1` is an annotated tag on `7d09408abcdddbeb4ee7d423979d3ddaa3bf7a6d`, the merge of #1716. It was created and pushed on 2026-12-06. The header said "not yet created" because it was written before the tag. [Procedure](#procedure) steps 1 and 2 are done.
2. **Changes after the tag.** The study runs from a descendant of the tag. These commits changed a file the run executes or reads (found with `git log prereg/1633-1..HEAD` over the study, `metrics.py`, `contract.py`, the recipes and `_provenance.py`, the Palmer sources the two public functions execute, `crates/`, the fixtures, `uv.lock` and `pyproject.toml`, then read as diffs). None changes a number:

   | Commit | Change | Why no number changes |
   | --- | --- | --- |
   | `f94f37c8` | `palmer-ncei-pdi/run.sh` records `pdi_executable_sha256`; `palmer-ktripa/run.sh` runs Python with `-B`; `_provenance.py` gains an unused `--artifact` mode | one more provenance field; no bytecode written |
   | `5275798f` | `contract.py` adapter request path (`needs_inputs`) | not called by the study |
   | `3277d14c` | one line of `protocol.md` | text |
   | `5acef732` | mypy replaced by ty: type-comment removals, `cast()` calls, `Generator` annotations, `np.asarray(time_index.year)` in the `DatetimeIndex` branch of `_calibration_period.py` | the study passes a start year, so that branch is not reached |
   | `86b23825`, `b47dcb85` | docstrings in `_palmer_wells.py` and `self_calibration.py` | text |
   | `5a4894e0`, `51b80ab5`, `5f599634` | dependency bumps; ty settings | numpy 2.4.6, scipy 1.17.1 and pandas 3.1.1 are the same at the tag and now |

   The Rust sources of the Palmer kernels are unchanged. Other commits since the tag change `crates/climate-indices/src/lib.rs`, `lmoments.rs`, `loglogistic.rs`, `pearson.rs`, `zero_inflated.rs`, `special/` and `crates/climate-py/src/lib.rs` (the Pearson III and zero-inflated kernels, and a `ClimateError::InvalidInput` variant the Palmer kernels do not construct), so the extension is a different build from the tag's, with the same Palmer code. No Palmer source imports `special`. `compute.py` and the distribution fits are not executed by `pdsi()` or `scpdsi()`. Two more sets of post-tag changes execute nothing the study reads: docstring and comment edits in `drought/indices.py` (zero-mass wording, `ty: ignore` comments), and the `palmer-sibada/` timing recipe, which is new since the tag; the study reads the stored oracle arrays in `tests/fixture/palmer`, which are unchanged. The README, NUMERICS and LICENSE files of `crates/climate-indices/` also changed. The list of changed Rust files and these two sentences were completed on 2026-12-06 after the run, in review; the commits and the conclusion are as written.
3. **A verdict script.** `intercomparison/studies/refimpl-31-palmer/verdicts.py` is added before the run. After `compare` it reads `metrics.json` and `attribution.json` and applies the criteria of the [hypotheses table](#hypotheses) and the H3 text as written. It computes no new measure. It refuses a comparison that is not against this tag from a clean tree. Run it as `.venv/bin/python $STUDY/verdicts.py $WORK/results` after `compare`.
4. **Where results are stored.** Under `intercomparison/studies/refimpl-31-palmer/results/`: `inputs.json`, `attribution.json`, `verdicts.json`, and `metrics.json` as `gzip -n -9` if the compressed file is at most 5 MB. If it is larger, the repository holds the rows 16 and 17 records and the SHA-256 of the full file, which is kept for a data deposit.
5. **Exploratory analyses after the verdicts (post hoc).** Made 2026-12-06, after the study ran and the verdicts were read. H2a failed as expected, but its differing months are mostly far from the end of the record, which the registered explanation (ADR-0030, the end-of-record flush) does not cover. `intercomparison/studies/refimpl-31-palmer/exploratory.py` was added to locate those months, summarize every pair, and rerun the recorded double-precision `pdi.f` executable once per division in a fresh process, which tests whether `pdi.f` carries state from one division to the next in the single-process run. The analysis was chosen after seeing the H2a result, so it is *post hoc*. It is exploratory in the sense of [Exploratory](#exploratory). It changes no hypothesis, threshold, sample, or registered verdict: the verdicts come from the registered runs, and the per-process rerun is reported beside them, not instead of them.
6. **Checks tightened after the run (changes no number).** Made 2026-12-06 after a review of this branch, before any push. `verdicts.py` now refuses two records for one division and a comparison without the H3 measure, and its checks that the file is the registered comparison are `load_metrics`, which `exploratory.py summary` now uses as well. `exploratory.py` refuses two arrays that do not have the same months, and `pdi-per-process` also compares the executable with the SHA-256 in the committed `inputs.json`. The tests now compare the hypotheses table, the tag, its commit and the tolerances with the registered text. With the changed scripts, `verdicts.json` and `exploratory.json` regenerate byte for byte from the stored `metrics.json.gz` and `attribution.json`. `study.py` and `metrics.py`, which produced the numbers, are unchanged since `4d266838`.
7. **Checks and statements corrected after review of #1826 (changes no number).** Made 2026-12-06 after review of this branch, before any merge. `exploratory.py pdi-per-process` now stops before it runs a process unless the fixture checksums, the division list, the provenance of the library and both `pdi.f` runs it reads, the executable, `soilcnst.asc` and the `soilcnst_div.asc` and `fort.14` derived from it match the committed `results/inputs.json`, and it creates its results directory first. On the registered work directory the checks pass and the rerun reproduces `exploratory-pdi-per-process.json` apart from its `harness` field. Two statements are qualified. Amendment 5 said the registered explanation does not cover differing months far from the end of the record; ADR-0030 (Consequences) lets the flush rewrite months two or more years before the end, so distance alone does not exclude it, and the report now says so. The 177 PDSI months of the per-process rerun match the number #1665 changed in count and in place, but the stored results do not identify the months, so the flush is the candidate explanation; the report, `VALIDATION.md` and ledger P31-F say so. The Reproduce block now runs the registered analysis at `4d266838` and the post hoc analyses from a later revision that has `exploratory.py`.
8. **A lightweight tag is refused (changes no number).** Made 2026-12-15, after the study ran. `study.py compare --prereg-tag` accepted a lightweight tag and recorded its own commit, although the [procedure](#procedure) requires an annotated tag ([#1910](https://github.com/monocongo/climate_indices/issues/1910)). `preregistration()` now stops with an error for a lightweight tag. `prereg/1633-1` is annotated, so the recorded tag and commit are unchanged.
9. **The month of each difference, and `temps.npy` left out of the input check (post hoc; adds a measure, changes no number).** Made 2026-12-19, after the study ran and the verdicts were read, for Figure 2 of manuscript 2 ([#1895](https://github.com/monocongo/climate_indices/issues/1895)). `exploratory.py` `locate()` now also stores `months_by_month_from_end`: the differing months, summed over the divisions, at each month counted back from the end of the record. Element 0 is the last month; the first 24 elements sum to `months_in_last_24` and all of them to `months`. It is a new measure of the same differences, chosen after the H2a verdict was read, so it is *post hoc*. Amendment 7 said the stored results do not identify the months; they now identify them by distance from the end, though not the divisions they fall in. `pdi-per-process` no longer compares `temps.npy` with `results/inputs.json`. Only the as-published `pdi.f` reads those files (`prep.py` without `supplied`); the supplied-PE runs read `pet.npy` and `precips.npy`. The T1 1.0.1 sign fix ([#1722](https://github.com/monocongo/climate_indices/issues/1722)) changed 14 of them after the registered run, which made the check refuse every run on `main`. Every other input, the executable, the soil files and the provenance of the runs are still checked, and on the registered work directory they match. The rerun at the commit that `harness` records reproduces every value of `exploratory-pdi-per-process.json` that was stored before, apart from `harness`, and adds the histograms.
10. **Two statements corrected (changes no number).** Made 2026-12-24, after the study ran. The "practical floor near 0.013" against nClimDiv is not a floor: it is the effect of the PE inputs, which come from NCEI's 1998 constants ([`palmer-matched-inputs.md`](palmer-matched-inputs.md)). `exploratory.py pdi-per-process` now checks a run against the `inputs.json` of the results it analyses, not against the committed one, so a run at another commit can be analysed.
11. **Rerun at a release tag (changes no number).** Made 2026-12-26, after the study ran. The comparison was repeated at `v3.4.1` (`e27bcd9a`), so that a released version can be cited for it. No hypothesis, threshold, configuration or measure changed. Of the input files, only the 14 `temps.npy` files of Amendment 9 differ from the registered run, and every metric, attribution and verdict is the same ([rerun](palmer-comparison.md#rerun-on-v341-2026-12-26)). The registered records remain the ones that the report states.

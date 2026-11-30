# Pre-registration: Palmer cross-implementation comparison (REFIMPL-31)

Issue: [REFIMPL-31](https://github.com/monocongo/climate_indices/issues/1633), part of the [reference-implementation map](https://github.com/monocongo/climate_indices/issues/1602).
Date: 2026-11-30. Tag: `prereg/1633-1` (not yet created, see [Procedure](#procedure)).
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

### Pilot

On 2026-11-30 each run was made for division 0101 only, to test the code.
Before this file was written, what was looked at was: the `ktripa` recipe's own printout against the Wells oracle for 0101 (medians near 0.13 for scPDSI, 0.05 for the self-calibrated Z), and two parse checks internal to one run (the instrumented `pdi.f` reads the supplied PE back to within 5e-13, and its K, K' and mean departures satisfy Palmer's 17.67 identity).
The pilot's cross-implementation metrics were written to disk and not opened.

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
| `ktripa` | `ktripa/scpdsi-tools` `c73b22c89218236e766fbf2895f2a16ebd8f366e` | `containers/palmer-ktripa/run.sh` | P1 |
| `wells-oracle` | the committed `sc*.npy` and `scdurfact.npy` arrays (Wells C++ lineage, `Sibada/scPDSI`) | fixtures; stored outputs only | P1 |
| `nclimdiv` | `tests/fixture/nclimdiv` | fixtures; operational product, two decimals | P0 |

Software versions and the platform are recorded with the results.
No comparator's maintainers have reviewed these configurations (REFIMPL-06, [#1608](https://github.com/monocongo/climate_indices/issues/1608)).

`instrument.py` changes two things in a scratch copy of `pdi.f`: PE is read from the temperature input instead of computed, and the inputs and outputs are widened to 12 decimals, with K', the mean absolute departure, and T added to the coefficient record.
It is an exception to the REFIMPL-30 recipe rule that only the parameter statement is edited.
The unpatched program stays as the as-published run.

**One departure from the protocol's safeguards.** Every library index comes from the public `pdsi()` and `scpdsi()`. No public function returns the earlier stages, so `study.py` reads them from the private functions those two call, in the same order. A test checks that this chain reproduces the public Z-Index of `pdsi()`.

## Rungs

P0 and P1 of the [Palmer ladder](protocol.md#palmer-ladder) are run.
Spin-up and initial state, K form, recursion rules, and rescaling passes are unalignable, so every P1 difference is a residual with those axes unaligned.
Each implementation's own PE is a separate experiment: `pdi_f-published` only. `JonKing93/pdsi` computes its own PE from temperature and latitude, which the division fixtures do not store, and `scpdsi-tools` derives it from daily temperature, which they do not have.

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
| H2e | | `library-python/scpdsi` vs `ktripa` | pdsi, phdi, pmdi | same class |
| H2f | | `ktripa` vs `wells-oracle` | pdsi, phdi, pmdi | oracle |
| H3 | Differences across lineages reproduce REFIMPL-29 | the two recursions on the library's `pdsi()` Z, national factors | pdsi | see below |
| H4a | scPDSI K differs only by documented choices | `library-python/scpdsi` vs `ktripa` | kprime and z | same class |
| H4b | scPDSI duration factors differ only by documented choices | `library-python/scpdsi` vs `wells-oracle` | dur | oracle |

- **H1 and `jonking93`.** It is not in H1: its source forms T as one scalar per site by matrix right-division and starts the water balance from a ten-year spin-up, so its K is not computed the same way.
- **H2a is expected to fail** because ADR-0030 changed the end-of-record flush on purpose. The verdict stands as registered; whether the differing months are the flush months is reported, not used to change the verdict.
- **H3** passes when the share of months with `|difference| > 1e-9` is within 0.05 percentage points of 6.316% and the largest difference is within 0.001 of 8.135. The 0.05 points allow for the flush fix (#1665), which changed 177 library PDSI months, 0.034 points of the record. H3 tests the rate and the maximum only. REFIMPL-29's six *mechanisms* are not re-measured: its script is pinned to an earlier commit.
- **H4** rests on H4a and H4b. If both pass, `scpdsi-tools` and the library enter duration-factor fitting with the same unscaled Z, so any difference in their duration factors comes from the fitting procedure and any later difference from that or the rescaling rule. Both are documented choices: the library follows the C++ window list, correlation trimming, and three fixed passes (provenance rows 23 to 26, D7); `scpdsi-tools` fits every window length from 1 to 48 months and rescales with damping for up to eight passes. The sizes of those differences are exploratory. If H4a fails, H4 fails and the first differing stage is reported.

## Measures reported

For every pair in `study.PAIRS` and every compared stage: rows 4, 5, and 9 per division. For PDSI, PHDI, and PMDI also row 6 on the edges above.
Across divisions: rows 16 and 17 for RMSE and `max|a - b|` (the bootstrap interval is keyed on row 4). Neighbouring divisions are spatially correlated, so these intervals understate uncertainty.
Series-level classes are reported as counts and shares.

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
- duration-factor and rescaled-Z differences between `scpdsi-tools` and the library.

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

`compare` writes `results/metrics.json`, `results/attribution.json`, and `results/inputs.json` under the work directory. All five recipe and library runs must be present for the result to qualify.

## Procedure

1. This file, the recipes, and the analysis code are merged.
2. The maintainer approves an annotated tag `prereg/1633-1`, with the date in its message, on that commit of `main`, and its push.
3. The study runs from that commit or a descendant. Its results cite the tag and the commit.
4. Anything changed after the tag is an amendment: dated, listed with its reason, and marked *post hoc* wherever it affects a number.

## Amendments

None.

# Pre-registration: attribution of the scPDSI differences (REFIMPL-49)

Issue: [REFIMPL-49](https://github.com/monocongo/climate_indices/issues/2018), part of the [reference-implementation map](https://github.com/monocongo/climate_indices/issues/1602).
Protocol: [`protocol.md`](protocol.md) version 1.1.0.
Tag: `prereg/2018-1`, not yet created.
**Status: draft.** [Open before the tag](#open-before-the-tag) lists what is missing. No run has been made.

The maintainer of `climate_indices` wrote the protocol and runs the study.

## Question

`scpdsi()` changed when the clean-room core replaced the earlier path ([#1765](https://github.com/monocongo/climate_indices/issues/1765)).
Which stages cause the differences between the self-calibrating PDSI programs that can be run, and where does the new core stand among them?

The study attributes differences. It does not say which program is right: no accepted reference series for scPDSI exists.
Agreement does not validate `scpdsi()`, and disagreement does not refute it.

## What was already known

This pre-registration is not blind.

| Known | Source |
| --- | --- |
| The new core against the stored `Sibada/scPDSI` arrays: 23.08% of the months change class, median difference 0.099, largest 8.10. The dry duration factors agree within 2e-7; the wet ones differ in all 344 divisions | [`scpdsi-cleanroom-differences.md`](scpdsi-cleanroom-differences.md) |
| The effect of eight rules, swapped one at a time and all but one. The filter on the wet sums dominates. With all eight swapped, 4,627 months in 15 divisions differ by more than 1e-6 | the same record |
| The earlier path against `scpdsi-tools`: K' and the unscaled Z agree within 9e-15, the duration factors differ in all 344 divisions, and the median division has 23.5% of its months in another class | [`palmer-comparison.md`](palmer-comparison.md) |
| The original C++ rescales once and the Sibada port three times. The original has the wet intercept in the dry carry factor, as the port has | [`palmer-provenance.md`](../../algorithm_refs/palmer-provenance.md), D6 and D7 |
| The rules of `scpdsi-tools` in the [table below](#rules-read-from-source), read from its source on 2026-12-27 | commit `c73b22c8` |

**Not known when this was written:** any result of the new core against `scpdsi-tools`; any output of the original C++; whether the original C++ has the filter on the wet sums.
The filter is documented from the port only (`pdsi.cpp`, provenance row 24 at `v3.4.1`).

### Rules read from source

| Stage | New core | `scpdsi-tools` |
| --- | --- | --- |
| F: window lengths | ten, from 3 to 48 months | every length from 1 to 48 months |
| F: extreme wet sum | the largest | the largest |
| F: points dropped until the correlation reaches 0.85 | yes | no |
| F: line shifted to the most extreme point | yes | no, the least-squares intercept is used |
| C: rescaling | one pass, full ratio | up to 8, square root of the ratio held between 0.5 and 2, the best-scoring series kept |
| C: percentile | interpolated at rank `0.02 n + 0.5` | interpolated by `numpy.nanpercentile` |
| R: a spell is established at | 1.0 | 1.0 |
| R: effective-moisture offset | half the fitted slope | 0.15 |
| R: an established spell within 0.5 of zero | no separate rule | ends when no ending period is open |
| R: undecided months at the end of the record | X3, or the candidates when no spell is established | X3 |

The table is a reading aid and not a complete list. The attribution below exchanges whole stages, so a rule missing from the table does not bias it.

## Sample

- **Population:** the 344 US climate divisions of `tests/fixture/nclimdiv/divisions.json`, all of them. `n_units` = 344.
- **Record:** January 1895 to December 2022 (1,536 months). **Calibration Period:** 1931 to 1990.
- **Inputs:** `tests/fixture/palmer/<division>/precips.npy` and `pet.npy` (inches), and `tests/fixture/palmer_awc.json`.
- **Seed:** 2018, for the bootstrap over divisions.

## Implementations and configurations

| Run | Implementation and pin | Configuration |
| --- | --- | --- |
| `library-python/scpdsi` | `climate_indices` at the tagged commit | `study.py library --backend python` of REFIMPL-31 |
| `library-native/scpdsi` | the same commit, Rust extension built with `maturin develop --release` | `... --backend native` |
| `wells-oracle` | the committed `sc*.npy` and `scdurfact.npy` (`Sibada/scPDSI`, three passes) | stored output only |
| `ktripa` | `ktripa/scpdsi-tools` `c73b22c89218236e766fbf2895f2a16ebd8f366e` | `containers/palmer-ktripa/run.sh` |
| `wells-original` | `src/scpdsi.cpp` in `scPDSI.zip`, SHA-256 `52ceeb4287396e969556548bd8c2c12baa95bf14f80a92e366f6aeaef24e30ba` | recipe to be written |

- The earlier library path is not run again. It matched `wells-oracle` within 9e-7 in every division (REFIMPL-31), so the stored arrays stand for it.
- The original C++ states no licence. The recipe fetches it at run time, and it is run privately. The repository gets measurements only: no source, patch or output series.
- Whoever opens the original C++ or the port for this study does not write or change the `scpdsi()` core or its specification.
- No maintainer of a comparator has reviewed these configurations ([#1608](https://github.com/monocongo/climate_indices/issues/1608)).

## Rungs

P1 of the [Palmer ladder](protocol.md#palmer-ladder): the same precipitation, PET, available water capacity and Calibration Period.
The K form, the recursion rules and the number of passes cannot be aligned by options. The stage exchange below measures the last two instead.

## Stage exchange

From the same unscaled Z, each program has three stages:

- **F:** the duration factors;
- **C:** the rescaling loop, with its percentiles;
- **R:** the spell recursion.

Each stage is taken from one of two programs, which gives eight combinations per pair of programs.
The stage functions of both programs are called unmodified. When C is the new core, `self_calibrated_palmer` runs its own rescaling loop with `duration_factors` and `recursion` supplied from outside (added in `dde6000c`). Neither `scpdsi-tools` nor the earlier path (`_calculate_scpdsi_prepared` in `palmer.py`) exposes its rescaling loop as a separate function accepting external stages, so when C is one of those programs the study script restates the loop around the unmodified stage functions.

| Exchange | Programs | Commit |
| --- | --- | --- |
| E1 | the new core and `scpdsi-tools` | the tagged commit |
| E2 | the new core and the earlier path | `dde6000c`, which is on `main` and holds both |

**Checks that stop the study.** With all three stages from one program, the chain must reproduce that program's own scPDSI within 1e-6 in all 344 divisions; for the earlier path, `wells-oracle` within 5e-5. The new core at `dde6000c` must equal the public `scpdsi()` of the tagged commit exactly on this sample, because one test of the fitted factors was added in between.

**Effect of a stage.** For one division, the share of months in another class when only that stage is exchanged, against the new core with nothing exchanged.

**Departure from the safeguards.** The protocol allows no private argument and no path that a user cannot reach. The stage exchange calls private functions of the library and of `scpdsi-tools`. Its results are labelled as attribution and are never reported as output of either program. Every whole-program comparison uses the public functions.

## Class edges

- Palmer's boundaries as in [REFIMPL-31](palmer-comparison-prereg.md#class-edges-and-stages): -4, -3, -2, -1, -0.5, 0.5, 1, 2, 3, 4, upper edge inclusive.
- H1 uses the class rule of the record that it repeats (`_classify` of the core).

## Hypotheses

*Same class* means that all 344 divisions are *numerically identical* or *equivalent* (`d <= 1e-6`). The mask mismatch must be 0 in every division for any row to pass.

| ID | Hypothesis | Measure and criterion | Expected |
| --- | --- | --- | --- |
| H1 | The recorded change is reproduced | `library-python/scpdsi` against `wells-oracle`: the pooled share of months in another class is within 0.05 percentage points of 23.08% | pass, a replication |
| H2 | The backends agree | `library-native` against `library-python`, scPDSI, PHDI, PMDI and final Z: same class | pass, a replication on macOS arm64 |
| H3 | The programs agree before calibration | `library-python/scpdsi` against `ktripa`, K' and unscaled Z: same class | pass |
| H4 | The new core is closer to `scpdsi-tools` than the earlier path was | per division, the share of months in another class for the new core against `ktripa`, minus that share for `wells-oracle` against `ktripa`: the 95% bootstrap interval of the median is below 0 | pass; both programs keep the largest wet sum and establish a spell at 1.0 |
| H5 | Exchanging the duration factors has the largest single-stage effect on the new core in E1 | E1: the median effect of F is larger than that of C and that of R, and the 95% bootstrap intervals of the two paired differences are above 0 | pass; the fits differ in lengths, trimming and line shift |
| H6 | The authors' program produces the same wet duration factors as the port | `wells-original` against `wells-oracle`, the wet duration factors: within the printed precision in all 344 divisions | none stated |
| H7 | The original agrees with the one-pass earlier path on scPDSI across the 344 divisions | `wells-original` against E2 with every stage from the earlier path and one pass, scPDSI: within the printed precision in all 344 divisions | none stated |

- H4 is about shared readings of the papers. A pass is weak support, because the two rules named in it were read from source beforehand. `scpdsi-tools` has one author and, at the pin, only a synthetic self-check.
- H5 ranks single-stage moves away from the unchanged new core; it does not measure how much of the full gap to `ktripa` each stage closes (single- and two-stage effects are reported under [Measures reported](#measures-reported)).
- H6 can fail for a reason other than the filter. The dry factors are reported beside the wet ones: a dry mismatch means that the inputs or the fit differ, and H6 is then *not decided*.
- H7 tests output agreement within the printed precision across these 344 divisions; it does not establish that pass count is the only implementation difference between the original and the port without separate source evidence.
- If the recipe cannot supply the fixture PET to the original C++, H6 and H7 are *not run*, and the report says so.
- Neighbouring divisions are correlated, so the bootstrap intervals understate uncertainty. Each report of one says so in the same sentence.

## Reading the results

No outcome changes the core. A change needs the specification or a page of a paper, and a decision of the maintainer.

| Outcome | What the documents then say |
| --- | --- |
| H6 passes | `wells-original` agrees with the port's wet duration factors across all 344 divisions. On its own that establishes factor agreement only; stating that the authors' program applies the port's undocumented filter requires confirming the filter in the original source (if confirmed, the documents state that the new core follows the paper and departs from the program; otherwise they report wet-factor agreement only) |
| H6 fails, and the dry factors agree | `wells-original` disagrees with the port's wet duration factors while matching its dry factors. On its own that reports a wet-factor mismatch without attributing it to the wet fitting procedure, because dry-factor agreement does not establish that the unscaled Z series entering the fit agree; attributing the mismatch to the fit or to the filter requires establishing matching unscaled Z inputs or confirming the difference in the original source |
| H6 not decided or not run | The origin of the filter stays open |

A reply from the authors' group on whether the filter was intended is reported beside the result. It does not replace H6.

## Measures reported

- For every whole-program pair, per division: rows 4, 5, 6 and 9 of the [measure reference](protocol.md#measure-reference). Across divisions: rows 16 and 17.
- For E1 and E2: the effect of each stage alone, and of each pair of stages.

## Exclusions

No division is excluded. If a run fails for a division, the study stops, and excluding it is an amendment.

## Exploratory

Everything outside the hypotheses table, including:

- **the 0.88%:** E2 shows which stage holds the 4,627 months. The first month of each run of differing months is then traced in both recursions. The lead is the record's note that each run in the baseline's own Z follows a month with a negative ending probability;
- the size of each rule inside a stage;
- PHDI and PMDI, the extreme classes, and any regional pattern;
- every pair not named in a hypothesis.

## Open before the tag

1. **Recipe for `wells-original`.** Not written. It must state how the program receives PET, how many decimals it prints, and whether it prints the duration factors. If it needs a patched scratch copy, the recipe says what the patch changes.
2. **Tolerance of H6 and H7.** "Printed precision" becomes a number once the recipe states the decimals: half a unit of the last one.
3. **Analysis code.** `intercomparison/studies/refimpl-49-scpdsi-attribution/study.py`: the E1 and E2 chains and the verdicts. The runs and the pair metrics come from the REFIMPL-31 script and `intercomparison/metrics.py`.
4. **What the recipe author learns.** Writing the recipe means reading the original C++. If that shows whether the filter is there, it moves to [What was already known](#what-was-already-known), and H6 becomes a check of a reading.
5. **Pilot.** Division 0101 only (`PALMER_DIVISIONS=0101`), to test the code. Because `containers/palmer-ktripa/run_all.py` prints comparison metrics against `wells-oracle` to stdout even for a single division, invoke `containers/palmer-ktripa/run.sh` with stdout redirected to `/dev/null` (leaving stderr visible for failures), and do not open any cross-program metric or output file written by the pilot before the tag.
6. **Approval** by the maintainer.

## Procedure

1. This file, the recipe and the analysis code are merged.
2. The maintainer approves an annotated tag `prereg/2018-1`, with the date in its message, on that commit of `main`, and its push.
3. The study runs from that commit or a descendant. E2 runs from a checkout of `dde6000c` with the study script of the tagged commit. The results cite the tag and both commits.
4. Failed hypotheses and surviving disagreements go to the [#1626](https://github.com/monocongo/climate_indices/issues/1626) ledger as `P49-...`.
5. Anything changed after the tag is an amendment: dated, listed with its reason, and marked *post hoc* wherever it affects a number.

## Amendments

None. The file is a draft until the tag exists.

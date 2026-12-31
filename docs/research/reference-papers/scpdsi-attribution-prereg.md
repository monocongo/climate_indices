# Pre-registration: attribution of the scPDSI differences (REFIMPL-49)

Issue: [REFIMPL-49](https://github.com/monocongo/climate_indices/issues/2018), part of the [reference-implementation map](https://github.com/monocongo/climate_indices/issues/1602).
Protocol: [`protocol.md`](protocol.md) version 1.1.0.
Tags: `prereg/2018-1` for H1 to H5, not yet created. H6 and H7 wait for a [second registration](#second-registration-h6-and-h7), `prereg/2018-2`.
**Status: draft.** [Open before the tag](#open-before-the-tag) lists what is missing. The only runs are the [pilot](#open-before-the-tag) on division 0101 and `exchange` on every division, which compares nothing. Nobody has opened their output.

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
| F: points dropped until the correlation reaches 0.85 | yes (signed ±0.85, stopping at four points even if unmet) | no |
| F: line shifted to the most extreme point | yes | no, the least-squares intercept is used |
| C: rescaling | one pass, full ratio | up to 8, square root of the ratio held between 0.5 and 2, the best-scoring series kept |
| C: percentile | linearly interpolated at ranks `0.02 n + 0.5` and `0.98 n + 0.5`, clamped to `[1, n]` | interpolated by `numpy.nanpercentile` |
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
| `library-python/scpdsi` | `climate_indices` at the tagged commit | `study.py library --backend python` of REFIMPL-31 for the public outputs; for H3, K' read from `_palmer_selfcal.self_calibrated_palmer().k_prime` and unscaled Z captured from the `anomalies` argument passed to its first `recursion` callback (because `.z` on the returned dataclass is the rescaled series) |
| `library-native/scpdsi` | the same commit, Rust extension built with `maturin develop --release` | `... --backend native` |
| `wells-oracle` | the committed `sc*.npy` and `scdurfact.npy` (`Sibada/scPDSI`, three passes) | stored output only |
| `ktripa` | `ktripa/scpdsi-tools` `c73b22c89218236e766fbf2895f2a16ebd8f366e` | `containers/palmer-ktripa/run.sh` |
| `wells-original` | `src/scpdsi.cpp` from `scPDSI.zip` (`https://greenleaf.unl.edu/downloads/scPDSI.zip`, archive SHA-256 `52ceeb4287396e969556548bd8c2c12baa95bf14f80a92e366f6aeaef24e30ba`) | [second registration](#second-registration-h6-and-h7) only; recipe to be written |

- The earlier library path is not run again. It matched `wells-oracle` within 9e-7 in every division (REFIMPL-31), so `wells-oracle` serves as the port baseline in whole-program comparisons; values within 9e-7 can still sit on opposite sides of a class edge (in REFIMPL-31's stored row 6 metrics against `ktripa`, `wells-oracle` differs from the earlier path by one month in seven of the 344 divisions), so H4 compares directly against `wells-oracle` rather than claiming exact class-share identity with the earlier path.
- The original C++ states no licence. The recipe fetches it at run time, builds and runs it privately in an isolated disposable directory outside the checkout ([`sources/README.md`](sources/README.md)), and leaves the repository with measurements and provenance only: no source, source fragment, diff, patch file or output series.
- The recipe author who opens the original C++ or the port for this study is separate from the isolated author of the `scpdsi()` core and its specification, and does not write or change either; the recipe records this separation and notes that [`palmer-provenance.md`](../../algorithm_refs/palmer-provenance.md) already records earlier read-only access to the original C++ for REFIMPL-26.
- [`comparators.lock.yaml`](comparators.lock.yaml) does not cover the Palmer comparators, so pins are listed in the table above and each adapter configuration is the recipe or script at the tagged commit. Each run and the comparison record the C6 provenance fields of [`protocol.md`](protocol.md#c6-reproducibility-and-provenance): protocol version, pre-registration tag and commit, adapter configuration commit and tag, package version or commit, `uv.lock` checksum, configuration arguments, input checksums, platform, NumPy version, seed `2018`, configured and effective `calibration_years` (`1931`–`1990`, with effective marked `unverified` for any comparator such as `wells-original` that does not expose it), per-step integer `period_label` (calendar month `1`–`12`, matching REFIMPL-31's calendar-month convention), `output_bound` (`None`), and C4 zero-handling (`not applicable`), plus the `scPDSI.zip` archive and extracted `src/scpdsi.cpp` SHA-256 digests for `wells-original` (without committing source or series).
- No maintainer of a comparator has reviewed these configurations ([#1608](https://github.com/monocongo/climate_indices/issues/1608)).

## Rungs

P1 of the [Palmer ladder](protocol.md#palmer-ladder): the same precipitation, PET, available water capacity and Calibration Period.
Soil-moisture spin-up and initial state, the K form, duration-factor fitting, the recursion rules and the number of rescaling passes cannot be aligned by options; the stage exchange below measures duration factors, rescaling and recursion (F, C and R) instead.

## Stage exchange

From the same unscaled Z (pinned to the clean-room core's first-pass `z_first` captured at the first `recursion` callback, which every hybrid chain uses as its input, with the all-other-program chain checked against that program's own unscaled Z within `1e-6`), each program has three stages:

- **F:** the duration factors;
- **C:** the rescaling loop, with its percentiles;
- **R:** the spell recursion.

Each stage is taken from one of two programs, which gives eight combinations per pair of programs.
The stage functions of both programs are called unmodified. When C is the new core, `self_calibrated_palmer` runs its own rescaling loop with `duration_factors` and `recursion` supplied from outside (`duration_factors` from `09d0159a`, `recursion` added in `dde6000c`). Neither `scpdsi-tools` nor the earlier path (`_calculate_scpdsi_prepared` in `palmer.py` at `dde6000c`) exposes its rescaling loop as a separate function accepting external stages, so when C is one of those programs the study script restates the loop around the unmodified stage functions.

| Exchange | Programs | Commit |
| --- | --- | --- |
| E1 | the new core and `scpdsi-tools` | the tagged commit |
| E2 | the new core and the earlier path | `dde6000c`, which is on `main` and holds both |

**Checks that stop the study.** With all three stages from one program, the chain must reproduce that program's own scPDSI within 1e-6 in all 344 divisions; for the earlier path, `wells-oracle` within 5e-5. The new core at `dde6000c` must equal the tagged commit's `library-python/scpdsi` exactly on this sample (a runtime guard checking `0 < p < 1` and `0 < q < inf` on fitted factors was added in `9be3402a` in between, so this check confirms it changes no division).

**When a check stops the study.** The stop is reported, with the check and the number of divisions that fail it, and no verdict, metric or attribution is written. The check on the unscaled Z in E1 has the limit of H3. If that check fails, the report says that H3 fails on the unscaled Z and that the other hypotheses are *not run*. Whether they still mean anything is then a question for a scientific adviser, and any way to continue is an amendment.

**Effect of a stage.** For one division, the share of months in another class when only that stage is exchanged, against the new core with nothing exchanged.

**Departure from the safeguards.** The protocol allows no private argument and no path that a user cannot reach. The stage exchange calls private functions of the library and of `scpdsi-tools`, H3 reads K' from `_palmer_selfcal.self_calibrated_palmer().k_prime` and captures unscaled Z from the `anomalies` argument of its first `recursion` callback because `scpdsi()` does not expose them (`.z` is the rescaled series) and REFIMPL-31's `study.py` reads those two stages from the standard Palmer helpers instead of the clean-room core, and H1 replicates its earlier figure with `_palmer_selfcal._classify` (or its equivalent symmetric boundary rule). Stage-exchange results are labelled as attribution and are never reported as output of either program. Every whole-program comparison uses the public functions.

## Class edges

- Palmer's boundaries as in [REFIMPL-31](palmer-comparison-prereg.md#class-edges-and-stages): -4, -3, -2, -1, -0.5, 0.5, 1, 2, 3, 4, upper edge inclusive.
- H1 uses the class rule of the record that it repeats (`_classify` of the core), which is symmetric (closed at the limit nearer zero: upper-inclusive on negative edges, lower-inclusive on positive edges) and therefore falls outside `protocol.md`'s and `intercomparison/metrics.py`'s `upper_inclusive`/`lower_inclusive` rule parameter.

## Hypotheses

*Same class* means that all 344 divisions are *numerically identical* or *equivalent* (`d <= 1e-6`). The mask mismatch must be 0 in every division for any row to pass.
`prereg/2018-1` registers H1 to H5. H6 and H7 are a draft until their [second registration](#second-registration-h6-and-h7).

| ID | Hypothesis | Measure and criterion | Expected |
| --- | --- | --- | --- |
| H1 | The recorded change is reproduced | `library-python/scpdsi` against `wells-oracle`: the pooled share of months in another class is within 0.05 percentage points of 23.08% | pass, a replication |
| H2 | The backends agree | `library-native` against `library-python`, scPDSI, PHDI, PMDI and final Z: same class | pass, a replication on macOS arm64 |
| H3 | The programs agree before duration-factor fitting and rescaling | `library-python/scpdsi` (clean-room core `k_prime` and first-pass unscaled Z) against `ktripa`, K' and unscaled Z: same class | pass |
| H4 | The new core is closer to `scpdsi-tools` than `wells-oracle` is | per division, the share of months in another class for the new core against `ktripa`, minus that share for `wells-oracle` against `ktripa`: the 95% bootstrap interval of the median (seed 2018, stream 2, row key 6) is below 0 | pass; both programs keep the largest wet sum and establish a spell at 1.0 |
| H5 | Exchanging the duration factors has the largest single-stage effect on the new core in E1 | E1: the median effect of F is larger than that of C and that of R, and the 95% bootstrap intervals of the two paired differences (`effect(F) - effect(C)` and `effect(F) - effect(R)`, seed 2018, stream 2, row key 6) are above 0 | pass; the fits differ in lengths, trimming and line shift |
| H6 | The authors' program produces the same wet duration factors as the port | `wells-original` against `wells-oracle`, the wet duration factors: within `max(half a unit of the last printed decimal, 1e-6)` in all 344 divisions | none stated |
| H7 | The original agrees with the one-pass earlier path on scPDSI across the 344 divisions | `wells-original` against E2 with every stage from the earlier path and one pass, scPDSI: within `max(half a unit of the last printed decimal, 1e-6)` in all 344 divisions | none stated |

- Tolerance comparisons for H6, H7 and the *same class* threshold use the protocol's `error <= tolerance * (1 + 1e-9)` rule ([Conventions](protocol.md#conventions)). H4 and H5 compute row-17 bootstrap intervals with `intercomparison/metrics.py`'s `median_interval(..., seed=2018, row=6)` (so H5's two paired differences share stream-2 key 6 and reuse the same index draws, as `protocol.md` specifies for statistics of the same row and sample size).
- H4 is about shared readings of the papers. A pass is weak support, because the two rules named in it were read from source beforehand. `scpdsi-tools` has one author and, at the pin, only a synthetic self-check.
- H5 ranks single-stage moves away from the unchanged new core; it does not measure how much of the full gap to `ktripa` each stage closes (single- and two-stage effects are reported under [Measures reported](#measures-reported)).
- H6 can fail for a reason other than the filter. The dry factors are reported beside the wet ones using the same tolerance as the wet factors (`max(half a unit of the last printed decimal, 1e-6)`): a dry mismatch in any division means that the inputs or the fit differ, and H6 is then *not decided*.
- H7 tests output agreement within its tolerance across these 344 divisions; it does not establish that pass count is the only implementation difference between the original and the port without separate source evidence.
- If the recipe cannot supply the fixture PET to the original C++, H6 and H7 are *not run*, and the report says so. If the recipe supplies PET and runs the original C++ but cannot obtain its duration factors, H6 is *not run* while H7 still runs.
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

- For every whole-program pair, per division: rows 4, 5, 6 and 9 of the [measure reference](protocol.md#measure-reference), with row 6 computed on Palmer's edges and `drought_codes=5` (the five classes up to `-0.5`). Across divisions: rows 16 and 17 (with seed 2018, keyed by the summarized row) for the numeric scalars of rows 4, 6 and 9 (and `d` from row 5), and counts and shares per difference class over the 344 divisions for row 5 (never summarized as a numeric average).
- For E1 and E2: the effect of each stage alone, and of each pair of stages.

## Exclusions

No division is excluded. If a run fails for a division, the study stops, and excluding it is an amendment.

## Exploratory

Everything outside the hypotheses table, including:

- **the 0.88%:** E2 exchanges unmodified whole stages (mixing the eight known rules with the 4,627-month remainder), so isolating which stage holds the 4,627 months requires comparing the eight-rule variant against the earlier path by stage, or tracing the differing runs directly in both recursions on the baseline's own Z. The lead is the record's note that 14 runs of months still differ on the baseline's own Z, each with a month of negative ending probability in the preceding 24 months;
- the size of each rule inside a stage;
- PHDI and PMDI outside H2, the extreme classes, and any regional pattern;
- every pair not named in a hypothesis.

## Open before the tag

1. **Analysis code.** Written. `PRINTED_DECIMALS` stays empty for this tag ([second registration](#second-registration-h6-and-h7)). `intercomparison/studies/refimpl-49-scpdsi-attribution/study.py` has the E1 and E2 chains, the H3 clean-room `k_prime` and first-pass unscaled Z capture (via the first `recursion` callback), and the verdicts. Deterministic pair metrics call `intercomparison/metrics.py` directly, and every row-17 bootstrap call passes `seed=2018` explicitly (with stream-2 row key `6` for H4 and H5) rather than using REFIMPL-31's hardcoded `SEED = 1633` in `compare_pair`. For E2, the script runs against the `dde6000c` checkout using only APIs present at `dde6000c` — calling `_palmer_selfcal.self_calibrated_palmer` directly for the new-core stages and `dde6000c`'s earlier-path helpers (`_scpdsi_duration_factors`, `_rescale_scpdsi_zindex`, `_wells_recursion`, `self_calibration.nan_safe_percentile`) for the earlier-path stages, without running REFIMPL-31's `study.py library` or `palmer.scpdsi()` (which still runs the earlier path at `dde6000c` and lacks `_selfcal_recursion`). A run's own `provenance.json` holds its commit, environment and configuration; `inputs.json` of the comparison adds the C6 fields that are the same for every run.
2. **Pilot.** Division 0101 only, to test the code: pass `--divisions 0101` to REFIMPL-31's `study.py` (which ignores `PALMER_DIVISIONS`), `PALMER_DIVISIONS=0101` to `containers/palmer-ktripa/run.sh`, and the same single-division limit to the `wells-original` recipe and the REFIMPL-49 `study.py`. Redirect stdout to `/dev/null` (leaving stderr visible for failures) on every pilot command that can print cross-program metrics, duration factors or verdicts — including `containers/palmer-ktripa/run.sh` (whose `run_all.py` prints comparison metrics against `wells-oracle` even for one division), the `wells-original` recipe, and the REFIMPL-49 `study.py` — and do not open any cross-program metric, factor or output file written by the pilot before the tag. Done on 2026-12-28 for everything but `wells-original`: every command ended with status 0. For `compare` that status says that the [checks that stop the study](#stage-exchange) hold on division 0101, one of which is the criterion of H3 for the unscaled Z. No other result was seen. Repeated on 2026-12-29 at `bdb30f6e` and at `1bd3b7c1`, and on 2026-12-31 at `69e878c5`, `c9daf31b` and `2281d5ea`, each time after changes from the review of the script, with the same outcome.
   **`exchange` on every division:** the `exchange` command of the study script may also run on all 344 divisions before the tag, because it writes arrays and compares nothing. Only its exit status is read, and the division and stage that a failure names. Its arrays are not opened, and they are not used in the study. `compare` still refuses every division but 0101 without the tag. Done on 2026-12-29 at `8c3db9fb`: E1 and E2 ended with status 0, so every array is finite in all 344 divisions. The same run had been made at `f9f28cab`, just before this paragraph was committed, also with status 0.
3. **Approval** by the maintainer. No scientific adviser has reviewed this design.

## Second registration: H6 and H7

`prereg/2018-1` registers H1 to H5. None of them reads `wells-original`, so they do not need its recipe.
H6 and H7 stand in this file as a draft. A second tag, `prereg/2018-2`, registers them once the points below are settled.

- **Until then H6 and H7 are *not run*,** and the report of H1 to H5 says so. The study script refuses a work directory that holds `wells-original` while `PRINTED_DECIMALS` is empty.
- **The output of the original C++ stays unseen until `prereg/2018-2`.** Its recipe runs the fixtures for division 0101 only, under the rules of the [pilot](#open-before-the-tag), and nobody opens or compares its output.
- The results of H1 to H5 will be known by then. No output of the original C++ is in them.
- Settling the points below is part of the draft. It is not an amendment of `prereg/2018-1`.

Open before `prereg/2018-2`:

1. **Recipe for `wells-original`.** Not written. The study script reads its output from `<work>/wells-original`: `stages.npz` with `pdsi` (division, month) and, if the program gives them, `dur` (division; `wetm`, `wetb`, `drym`, `dryb`, with `m = (1 - p) / q` and `b = p / q`); `divisions.json`; and the `provenance.json` that `containers/_provenance.py` writes, with the extra keys `archive_sha256`, `source_sha256`, `decimals_pdsi` and `decimals_dur`. It must verify the `scPDSI.zip` archive SHA-256 before extraction, record the extracted `src/scpdsi.cpp` SHA-256, build and run in an isolated disposable directory outside the checkout ([`sources/README.md`](sources/README.md)), state how the program receives PET, how many decimals it prints, and whether it prints the duration factors, and record the recipe author's separation from the isolated author of the `scpdsi()` core and specification. If it needs a patched scratch copy, that copy stays in the disposable directory outside the checkout and is deleted after the run, and the recipe describes the behavioural change in prose only without committing upstream source fragments, diffs or patch files.
2. **Tolerance of H6 and H7.** Once the recipe states the number of printed decimals `k`, each tolerance is fixed as `max(0.5 * 10^-k, 1e-6)` (compared with `error <= tolerance * (1 + 1e-9)`). The `1e-6` floor stays above the known floating-point differences between the earlier path and `wells-oracle` (`4.7e-7` on scPDSI, `2.7e-7` on duration factors in REFIMPL-31) if the program prints seven or more decimals. `k` is the constant `PRINTED_DECIMALS` of the study script, empty until then. It is not read from the run: a run that records another `k` is refused. With `prereg/2018-2`, the script also refuses to run without `wells-original`, so a recipe that cannot supply the PET means that H6 and H7 stay *not run* and get no tag.
3. **What the recipe author learns.** Writing the recipe means reading the original C++. If that shows whether the filter is there, it moves to [What was already known](#what-was-already-known), and H6 becomes a check of a reading.
4. **A scientific adviser's answer on that tolerance.** The maintainer leaves this choice to an adviser. The adviser may also propose changes to H6 and H7 before the tag.
   - *The problem.* If the program prints five decimals or fewer, rounding alone can use the whole half unit. Any difference in floating-point arithmetic then puts some months over `0.5 * 10^-k`, and one such month fails the hypothesis.
   - *The proposal.* Add the two terms, `0.5 * 10^-k + 1e-6`, which leaves room for both.
   - *The question.* Is that the right limit for "the same result", or can the two programs differ by more and still count as the same for users of the index?
5. **Approval** by the maintainer.

## Procedure

1. This file and the analysis code are merged. Then the first release with the new core is prepared on `main`: `v3.4.1` does not contain it, and the protocol allows [no unreleased branch](protocol.md#safeguards).
2. The maintainer approves an annotated tag `prereg/2018-1`, with the date in its message, on the commit of `main` that the tag of that release names, and its push. The library under study is then one that a user can install.
3. The study runs at the tagged commit only, and the study script refuses any other. The Rust extension is built from that commit just before the native run, because no run can record which source its extension came from. E2 runs from a checkout of `dde6000c` with the study script of the tagged commit. The results cite the tag and both commits, and qualify under [`protocol.md`](protocol.md#pre-registration) only when `git rev-parse 'refs/tags/prereg/2018-1^{commit}'` equals the cited commit, `git merge-base --is-ancestor <cited commit> <commit that adds the results>` passes, and any adapter tags match the commits named here.
4. Failed hypotheses and surviving disagreements go to the [#1626](https://github.com/monocongo/climate_indices/issues/1626) ledger as `P49-...`, each with a cause class and an owner.
5. Anything changed after the tag is an amendment: dated, listed with its reason, and marked *post hoc* wherever it affects a number. An amendment that changes code needs a tag of its own, because the study runs at the tagged commit only.
6. H6 and H7 go through the same steps later, with their recipe and `prereg/2018-2`.

## Amendments

None. The file is a draft until the tag exists.

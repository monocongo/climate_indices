# Palmer Rust kernels: parity, branch stability, and cross-platform reproducibility

**Ticket:** REFIMPL-34, [#1636](https://github.com/monocongo/climate_indices/issues/1636). **Map:** [#1602](https://github.com/monocongo/climate_indices/issues/1602).
**Pinned version:** `380aa01f` (`origin/main`, 2026-11-21) for H1–H3; `b3854aaf` (`origin/main`, 2026-11-26; run 2026-11-27) for the five-platform run.
**Status:** H1–H3 were measured on macOS arm64. The [five-platform run](https://github.com/monocongo/climate_indices/actions/runs/46069019548) measured H1, the output criteria of H2, H4 and H5. The H3 boundary tests passed on output agreement only. H4 and H5 are refuted. A local substitution experiment traced the main split to one-ulp differences in `log10` on the Python path. The Rust attribution and the cause of the other differences are inferred (see "H4, H5"). The T4 grid is still deferred to [#1612](https://github.com/monocongo/climate_indices/issues/1612). Commit `eb710e28` records the original plan. See D1–D8 for differences between that plan and this record. Reproduce with `uv run python scripts/measure_palmer_parity.py measure --out parity.json` (about 25 seconds on four workers) and `CLIMATE_INDICES_REQUIRE_NATIVE=1 uv run pytest tests/test_native_parity_palmer.py`. `uv run maturin develop --release` builds the extension that the tests need, and the tests run whenever it is present. `CLIMATE_INDICES_REQUIRE_NATIVE=1` makes a missing extension fail instead of skip the module. The five reports of the run are stored as `parity-<target>.json.gz` in [`intercomparison/studies/refimpl-34-parity/results/`](../../../intercomparison/studies/refimpl-34-parity/results/), because the CI artifacts expire on 2027-02-25. `compare` reads plain JSON, so gunzip a copy first; [`reproducibility.md`](reproducibility.md) gives the command and the digest of each uncompressed report.

## Question

Can the manuscript state that the Rust and Python Palmer paths give the same results, on which platforms, and to what tolerance? The Palmer recursions branch on exact comparisons with zero and on fixed thresholds, so a one-ulp difference upstream of a sentinel could flip a branch and produce a large difference. The registry tolerance of `1e-10` does not rule that out on inputs outside the registry.

## Claims being tested

None of these is a finding yet. Each is a lead to confirm or refute at the pinned version.

| Lead | Source |
| --- | --- |
| Rust and Python `pdsi()` and `scpdsi()` agree within `rtol = atol = 1e-10` on all 344 divisions, with matching signs | `tests/test_native_parity_palmer.py`, `test_every_division_matches_for_pdsi` and `..._for_scpdsi` (asserts a tolerance, records no maxima) |
| The Palmer kernels contain no fused multiply-add | `crates/climate-indices/src/palmer*.rs` has no `mul_add`; `docs/architecture.md` limits FMA to `special::mul_add` on aarch64 |
| The release build keeps IEEE semantics and sets no `target-cpu` | `Cargo.toml` `[profile.release]`; no `.cargo/config` in the tree |
| The scPDSI rescale, the percentile and the CAFEC coefficients run in NumPy on both paths; the Rust kernels are the water balance, K-prime and dbar, the raw Z-Index, and `palmer_pdi` or `palmer_wells` with `scpdsi_duration_factors` | `src/climate_indices/drought/palmer.py`, `_rescale_scpdsi_zindex`, `_calc_cafec_coefficients`; `_PDSI_KERNELS` and `_SCPDSI_KERNELS` in `tests/test_native_parity_palmer.py` |
| Native Palmer is tested only on Linux x86-64 and macOS arm64 | `.github/workflows/unit-tests-workflow.yml`, `test-native` job |

## Sample

- All 344 climate divisions, 1,536 months each (1895-01 to 2022-12), from `tests/fixture/palmer/<division>/` (`precips.npy`, `pet.npy`) and `tests/fixture/palmer_awc.json`. Calibration 1931-1990, as in `tests/conftest.py`.
- Entry points: `palmer.pdsi` and `palmer.scpdsi`, run twice per division, once with `palmer._native` set to the extension and once to `None`.
- Outputs compared: every array in the return value (PDSI, PHDI, PMDI, Z-Index, and for scPDSI the same set), plus the fitted parameter dictionary.
- Not in the sample: the T4 CONUS grid (tier not yet assembled, owned by REFIMPL-10, [#1612](https://github.com/monocongo/climate_indices/issues/1612)); `pdsi()` on that grid is deferred to it.

## Hypotheses

| Id | Hypothesis | Refuted if |
| --- | --- | --- |
| H1 | Maximum absolute difference between the Rust and Python result is at most `1e-10`, for every output, on all 344 divisions, for both `pdsi()` and `scpdsi()` | any output exceeds `1e-10` |
| H2 | No month has a different spell state between the two paths: the sign of every output element matches exactly, and NaN positions match | any month differs in sign, zero-ness, or NaN position |
| H3 | Engineered series that sit on each sentinel and threshold, and one ulp either side, take the same branch on both paths | any engineered series gives different signs, or a difference above `1e-10`, between paths |
| H4 | The Rust results are bit-identical across the five wheel targets of `release.yml` (Linux x86-64 and aarch64, macOS arm64 and x86-64, Windows x86-64) | any output of any division differs in its float64 bytes between two platforms |
| H5 | The pure-Python results are also bit-identical across the same platforms | same, for the Python path |

H2 and H3 state the original hypotheses. The tests observe the returned values, not the internal spell state or branch decisions. Output agreement alone cannot confirm the internal claims.

H5 is a control: if H4 holds and H5 does not, the Python outputs differ end to end across platforms. This does not identify which Python-path operation caused the difference. It also does not show that the Rust intermediate values are platform-invariant. Attribution needs further isolation. See the Python-path `log10` substitution in "H4, H5".

## Method

1. **Full-fixture parity (H1, H2).** `scripts/measure_palmer_parity.py` runs both paths on each division. It records the maximum absolute and relative differences and the sign, NaN-position, and infinity mismatch counts for each index array. For the fitted parameters it records the maximum absolute difference. It also records the toolchain: `rustc -vV`, `rustc --print cfg` (the host target features, not the flags the extension was built with), and the NumPy and platform versions. The release profile is read from `Cargo.toml`, not measured.
2. **Engineered boundary series (H3).** A deterministic generator in the test module builds Z series, run through `palmer._pdi_recursion` and `palmer._wells_recursion` on both paths. Each series places a value on a boundary and then on the neighbours at `np.nextafter` distance. The boundaries come from the branch inventory in "Branch inventory" below. The committed divergence sequences in `palmer-recursion-divergence-sequences.json` are also run through both Rust and Python.
3. **Gaps and zeros.** NaN gaps and zero precipitation are added to the division inputs, because the parity registry's input builders clip precipitation to [5, 300] and fill NaN, so they never produce either.
4. **Cross-platform (H4, H5).** `.github/workflows/palmer-reproducibility.yml`, `workflow_dispatch` only, runs the measurement (digests are always recorded, see D1) on each target and compares the SHA-256 of the raw float64 bytes per division and output across platforms. A platform not yet run is reported as not run, not as passing.

## Branch inventory

From `_palmer_wells.py` and `_palmer_pdi.py` and their Rust mirrors `palmer_wells.rs` and `palmer_pdi.rs`. The engineered series target the spell thresholds and the exact zeros directly; the probability bounds and clamps are state the series reach only through those:

- Spell thresholds: `direction * z >= 0.5 * slope` (signed; `slope` is `wetm` or `drym`) in the Wells continuation, taken only when `probability` is 0 or 100; `x1 >= 0.5` and `x2 <= -0.5` in the Wells establishment; `|x3| <= 0.5`, `x3 > 0.5`, `x3 < -0.5` and `z >= 0.15`, `z <= -0.15` in the `pdi.f` month advance.
- Probability bounds: `prob <= 0` and `prob >= 100` in `_pmdi`, the `abatement_underway` test (`probability` not 0 or 100) in `_continue_spell`, and `prob >= 100 - 1e-5` (`_TOLERANCE`) in `_abatement_transition`.
- Exact zeros: `x1`, `x2`, `x3` equal to `0.0` in `_pmdi`, `_continue_spell`, `_establish_spell`, the backtrack, and the PHDI fallback; `px1 >= 1` and `px2 <= -1` with `px3 == 0` in `_statement_200`.
- Clamps: `max(0, ...)` and `min(0, ...)` in `_candidate_values`.

## Thresholds

- **Measured maximum (H1):** The measurement records the maximum absolute difference for each output. It counts sign and NaN-position mismatches for the index arrays only. `tests/test_native_parity_palmer.py` enforces a combined `assert_allclose` tolerance (`0.0` on macOS arm64, `1e-10` elsewhere), not the H1 absolute bound alone. On targets other than macOS arm64, `python = 10` and `rust = 10 + 5e-10` pass the test tolerance of `1.1e-9`. But the absolute difference exceeds the H1 bound of `1e-10`. The recorded maximum absolute difference is the H1 evidence. A measurement-only run exits 0 even above `1e-10`.
- **Test tolerance:** The tests use `assert_allclose`, which checks `|rust - python| <= atol + rtol * |python|`, with matching signs and NaN positions. The full-division tests use a single platform-wide tolerance: `rtol = atol = 0.0` on macOS arm64 and `1e-10` elsewhere. Boundary tests use `rtol = atol = 1e-10` on all platforms. The measurement reports separate maxima per output; these are not separate test thresholds.
- **Cross-platform** (H4, H5): equality of the float64 bytes, no tolerance. A difference is a finding to attribute (fused multiply-add, the math library, NumPy), not a failure to hide.
- **Branch flip:** any engineered or fixture case where the paths take a different branch, recorded in the REFIMPL-24 ledger ([#1626](https://github.com/monocongo/climate_indices/issues/1626)) with its cause and owner.

## Out of scope

Performance ([#1637](https://github.com/monocongo/climate_indices/issues/1637)); the T4 grid ([#1612](https://github.com/monocongo/climate_indices/issues/1612)); changing any kernel, tolerance, or dispatch rule.

## Deviations

The study recorded these deviations after the first measurement run.

- **D1.** The plan said a `--digest` flag would add SHA-256 digests. The script records them always, for both the Rust and the Python path, because H5 needs the Python digests and a measurement without them cannot be compared later.
- **D2.** The plan said to pin the measured maxima. When the pin was set, only macOS arm64 had been measured, so only that platform pins `0.0` (`PINNED_RTOL`, `PINNED_ATOL` in `tests/test_native_parity_palmer.py`). Every other platform keeps the registry's `1e-10`; D8 says why the five-platform run left this unchanged. A `0.0` pin on an unmeasured platform would be a guess.
- **D3.** The first boundary tests put one boundary value in a series and compared the two paths. They passed, but a probe showed they were vacuous: a lone `z` on a threshold gives `z / 3` whichever branch is taken, and an injected Rust mutant (`pv > 0.0` in place of `pv >= 0.0`) was not caught. They were replaced by corpora of (one ulp below, on, one ulp above) triples with a floor on how many triples change the answer, and the mutants were then caught (see "Results").
- **D4.** The plan listed NaN gaps as a new case. `test_missing_months_match` already covers them, so only zero precipitation was added.
- **D5.** The first macOS arm64 measurement was invalid and was discarded. The script took the extension from `palmer._native`, which each call left switched off, so every division after a pool worker's first compared Python with Python and reported identical. Found in pre-PR review, fixed in `0508b366` (the extension now comes from the backend module and is restored in a `finally`), and the full measurement re-run; the numbers below are from the re-run. The per-division pytest tests were never affected.
- **D6.** An earlier draft called the Wells entry-threshold mutant equivalent, on the strength of identical output on 300 random series and on the spell corpus. Review produced a counterexample (see "Which boundaries are live"), a deterministic test now pins it, and the Rust mutant fails it.
- **D7.** After the first measurement, the Claims table clarified which stages run in Rust or NumPy. The Method clarified which toolchain details the script records and removed the planned `--digest` option (D1). The Branch inventory corrected the Wells signed continuation threshold and the conditions for its probability checks. The Thresholds section now distinguishes the measured maximum from the test tolerance (D2).
- **D8.** H4 was expected to hold. The five-platform run refuted both H4 and H5. The workflow's compare step stays failing, because it is the hypothesis test, and the difference was traced instead. The trace added steps the plan did not have: two local reproductions checked against the CI digests, a `log10` substitution, and a correct-rounding check against `decimal`. Their scripts are not committed; "H4, H5" gives the procedure. D2 is unchanged: the run reports `0.0` on three more targets, but the pin stays on macOS arm64 only, because those targets run only in the dispatch workflow and the June-cut test is outside the measurement.

## Results

H1–H3: pinned version `380aa01f`, rustc 1.99.0 (LLVM 23.1.1), `aarch64-apple-darwin`, Python 3.14.7, NumPy 2.4.6, release profile `lto = "thin"`, `codegen-units = 1`, no `target-cpu` flag.

### H1, H2: 344 divisions, macOS arm64

For `pdsi()` and `scpdsi()`, all four index arrays had maximum absolute and relative differences of **0.0**, with no sign or NaN-position mismatches. The fitted parameters also had a maximum absolute difference of **0.0**. Each output had matching float64 digests on both paths in all 344 divisions. The review measurement reproduced these results and verified the expected Rust kernel calls for every division. H1 and the output criteria for H2 held. The measurement did not compare internal spell states.

### H3: engineered boundary series, macOS arm64

| Corpus | Cases run on both paths | Triples with a numerical response to a one-ulp input change | Disagreements |
| --- | --- | --- | --- |
| Random Z with 60% boundary entries, one entry moved one ulp either way, `pdi.f` recursion | 1,500 triples | 28 (PDSI), 14 (PHDI), 6 (PMDI) | 0 |
| Same, Wells recursion | 600 triples | 4 | 0 |
| Established spell, then a threshold value, one ulp either side, `pdi.f` | 384 triples | 26 | 0 |
| Same, Wells | 384 triples | 30 | 0 |
| The twelve minimal divergence sequences of REFIMPL-29 ([#1631](https://github.com/monocongo/climate_indices/issues/1631)) | 12, both recursions | n/a | 0 |
| Wells, a spell terminated and a new one established in the same month, then `z` one ulp below, on, and one ulp above `0.5 * wetm` (wet) or `0.5 * drym` (dry) | 2 triples | 2 | 0 |
| Division 4002 with 8% of months and one whole year set to zero precipitation | `pdsi()`, `scpdsi()` | n/a | 0 |

The random corpora use -0.0 (equal to 0), +-0.15, +-0.5, +-1 and one ulp either side. The spell corpora add thresholds computed from the default duration factors (`wetm = drym = 0.309`, `wetb = dryb = 2.691`): `0.5 * wetm`, `0.5 * (m + b)` and their multiples, so the wet and dry sides of those corpora are not independent. The two spell-termination triples are exact negatives of each other for the same reason. No Palmer-fitted factors with `wetm != drym` are exercised.

The outputs agreed within the test tolerance. In the Wells counts, all three runs of each counted triple returned results. These tests did not observe which branches ran, so H3 remains unverified.

After both flush fixes, revision `632282e7` produced 27 PDSI, 13 PHDI, and 0 PMDI responses on the random corpus. The established-spell corpus produced 14 PMDI responses. The table above retains the results from `380aa01f`.

**Which boundaries are live.** Injected Rust mutants, each built, run against the tests, and reverted:

| Mutant | Caught |
| --- | --- |
| `palmer_pdi.rs` `statement_170`: `pv >= 0.0` to `pv > 0.0` | yes, by the random straddling corpus |
| `palmer_pdi.rs` `statement_180`: `pv <= 0.0` to `pv < 0.0` | yes, by the random straddling corpus |
| `palmer_pdi.rs` `advance_month`: `z >= 0.15` to `z > 0.15`, and to `z >= 10.0` | not by the corpora |
| `palmer_wells.rs` `continue_spell`: `direction * z >= abatement_z` to `>` | not by the corpora; yes by the termination test added after review (D6) |

The corpora did not detect the two `pdi.f` mutants. The `z >= 10.0` change in Python also left the output unchanged on 300 random series. This does not prove equivalence. A month can end one spell and establish the opposite spell, leaving `pro == 100` and nonzero `x3` and `v`. Statement 170 uses `min(v, 0)` for wet-spell carry, and statement 180 uses `max(v, 0)` for dry-spell carry. The earlier explanation incorrectly assumed that `v` or `x3` must be zero after a spell ends.

The Wells entry test is **not** redundant. It is equivalent to the abatement path only when `probability == 0`, where `v == 0`. When a spell terminates and a new one is established in the same month, the state carries `probability == 100` and a nonzero `v`; a `z` exactly on `0.5 * slope` then restarts the spell (`v = 0`, `probability = 0`), while one ulp below continues the abatement. For `wetm = drym = 0.897`, `wetb = dryb = 0.333` and `z = [-1, 3, 0, t, t, t]` with `t = 0.4485`, the PDSI at index 4 is 0.51175 on the threshold and 0.36463 one ulp below. Random draws reach that state rarely, which is why the corpora missed it, and the previous version of this paragraph, which called the Wells mutant equivalent from a null result on the random corpus, was wrong.

### H4, H5: cross-platform

[Run 46069019548](https://github.com/monocongo/climate_indices/actions/runs/46069019548) at `b3854aaf`, 2026-11-27. On every target the measurement and the Palmer parity tests passed (789 tests each). The compare job failed on the Rust comparison. The Python control does not gate the job, and it also listed differing outputs. Counts are out of 3,440 outputs: 344 divisions, 2 indices, and 5 outputs (PDSI, PHDI, PMDI, Z-Index, fitted parameters).

| Platform | Runner | Rust vs Python max abs (max rel) | Rust outputs differing from macOS arm64 | Python outputs differing from macOS arm64 | Rust max abs difference from macOS arm64 |
| --- | --- | --- | --- | --- | --- |
| macOS arm64 (`aarch64-apple-darwin`) | `macos-latest`, macOS 26.7.2 | 0.0 | reference | reference | reference |
| Linux aarch64 (`aarch64-unknown-linux-gnu`) | `ubuntu-24.04-arm`, glibc 2.39 | 0.0 | 1,980 in 233 divisions | 1,980 in 233 divisions | 7.38e-14 |
| Linux x86-64 (`x86_64-unknown-linux-gnu`) | `ubuntu-latest`, glibc 2.43 | 7.38e-14 (8.1e-10) | 1,980 in 233 divisions, bytes equal to Linux aarch64 | 23 in 3 divisions (0805, 1109, 4505) | 7.38e-14 |
| macOS x86-64 (`x86_64-apple-darwin`) | `macos-15-intel`, macOS 15.7.9 | 0.0 | 9 in division 0505 | the same 9 | not measured |
| Windows x86-64 (`x86_64-pc-windows-msvc`) | `windows-latest`, Windows Server 2025 | 0.0 | 14 in divisions 1409 and 4505 | the same 14 | not measured |

The measured absolute errors satisfy H1 on all five targets. For the four index arrays, no platform had a sign, NaN-position or infinity mismatch between paths. These comparisons satisfy the output criteria of H2. The fitted-parameter comparisons record maximum absolute errors and digests, not mismatch counts. On Linux x86-64 the Rust-versus-Python maxima are 4.4e-15 (PDSI, PHDI, PMDI) and 5.3e-15 (Z-Index) for `pdsi()`, and 5.2e-14, 6.2e-14, 7.4e-14 and 3.9e-14 for `scpdsi()`, with 3.5e-14 in the scPDSI parameters. The 8.1e-10 relative maximum is on a near-zero PMDI value. The last column comes from the local reproductions described below. It is nearly the Linux x86-64 Rust-versus-Python comparison, because Linux x86-64 NumPy matches macOS arm64 in all but 23 outputs, and the per-output maxima of the two comparisons agree exactly.

All targets use rustc 1.99.0 (LLVM 23.1.1) with the release profile `lto = "thin"` and `codegen-units = 1`, no `target-cpu` and no fast-math flag; the Palmer kernels contain no `mul_add`. Default target features from `rustc --print cfg` (compile-time defaults, not the runner CPU): macOS arm64 28 features including `neon`, `fp16`, `dotprod`, `fcma` and `jsconv`; Linux aarch64 `neon`; Linux x86-64 `fxsr`, `sse`, `sse2`; macOS x86-64 up to `sse4.1`, `ssse3`, `cmpxchg16b`; Windows up to `sse3`, `cmpxchg16b`. Python 3.14.10 (3.14.7 on macOS x86-64) and NumPy 2.4.6 everywhere. NumPy picks its SIMD kernels at run time, and the report does not record which kernels ran.

**Cause.** A local substitution experiment traced the Python-path split between glibc and Apple's libm to `log10` in K′, `1.5 * log10((trat + 2.8) / dbar) + 0.5`. Rust computes K′ in `palmer_k_prime` (`palmer_zindex.rs`). NumPy computes it in `_calc_k_prime_and_dbar`. `log10` is the only transcendental function in either path. For each division, `pdsi()` and `scpdsi()` evaluate it on the same 12 calendar-month arguments. The CI reports contain output digests and same-platform error metrics. The local experiments below provide the attribution evidence:

1. Two local builds of `b3854aaf` matched the CI digests on all 3,440 outputs for both paths. One build ran on macOS arm64. The other ran on Linux aarch64 in a Debian trixie container (glibc 2.41, CPython 3.14.3). The local arrays supply the cross-platform error measurements below.
2. The K′ `log10` arguments are bit-identical on the two platforms. The `log10` results differ by exactly one ulp for 663 of the 4,128 arguments (344 divisions by 12 months; 16%), in 301 divisions. The 233 divisions with an output difference are exactly those whose K′ differs. In the other 68, the one-ulp change rounds away in `1.5 * log10(...) + 0.5`, so K′ is bit-identical.
3. The macOS arm64 Python path used glibc's `log10` results in all 688 K′ calls (344 divisions, 2 indices). This reproduced all 3,440 Linux aarch64 output digests. The experiment demonstrates that the `log10` differences suffice to account for the Python output differences. The matching Rust and Python output digests support the same attribution for Rust, but the experiment did not substitute Rust's `log10` results.
4. Against an 80-digit `decimal` reference, Apple's arm64 `log10` is correctly rounded on 4,127 of the 4,128 arguments. glibc's is correctly rounded on 3,464: it is one ulp off on 664, including the one where both libraries return the same wrong value.

With glibc 2.39, 2.41 and 2.43 on two architectures, the Rust path gave identical Palmer outputs, which is why Linux x86-64 Rust equals Linux aarch64. The `log10` values themselves were captured only for 2.41. On Linux x86-64, the NumPy path differs from the Rust (glibc) path in 1,981 outputs but from macOS arm64 in only 23. This is consistent with NumPy using a different `log10` implementation. NumPy's Linux x86-64 builds can dispatch `log10` to their own SIMD implementation at run time. The report does not record which implementation ran.

The remaining differences among the platforms outside glibc are attributed by inference, because their arrays were not recovered: macOS x86-64 in 0505, Windows in 1409 and 4505, and Linux x86-64 NumPy in 0805, 1109 and 4505. Rank the 344 divisions by how close their nearest K′ `log10` value lies to a rounding midpoint. Divisions 1409 and 4505 rank first and second (1.97e-6 and 1.58e-5 ulp from the midpoint), and 1109, 0805 and 0505 rank 7th, 10th and 17th. Results near a rounding midpoint are sensitive to small approximation errors. The ranks support the `log10` explanation but do not establish it. The magnitude of these differences is not measured.

Between macOS arm64 and the glibc outputs (both paths on Linux aarch64, and the Rust path on Linux x86-64), the largest difference is 7.38e-14 (scPDSI PMDI, division 2001), and 5.3e-15 for `pdsi()`. No output month changed sign or NaN position. As in H2, the comparison did not inspect internal spell states.

### Rerun on v3.4.1, 2026-12-26

[Run 52014959789](https://github.com/monocongo/climate_indices/actions/runs/52014959789) repeated the five-platform measurement at the release tag `v3.4.1` (`e27bcd9a876d152bc6275bd92c6f976d0b40edc4`). The measurement and the Palmer parity tests passed on every target (789 tests each). Each report has the same 3,440 output digests as the stored report of its platform, on the Rust path and on the Python path, and the same error metrics. The reports differ in the Python version (now 3.14.11 on all five), in the runner's system version on three targets, and in an `environment` block that the script did not write before. In that block the Windows report has another `uv.lock` digest than the other four: it is the digest of the same file with CRLF line endings.

The counts and the Rust-versus-Python maxima in the table above therefore hold for `v3.4.1`. Its runner column describes the first run, and its last column came from local reproductions and was not measured again. The compare job failed on the Rust comparison as before, because H4 is refuted. The Python control, which does not gate the job, lists the same differing outputs as before, so H5 stays refuted. A local measurement on macOS 27.3.1 arm64 with Python 3.14.7 also matches the stored macOS arm64 report in every output. The new reports are beside the originals, with `-v3.4.1` in their names. The paper's table keeps reading the originals.

### Sentence for the manuscript

Rust and Python `pdsi()` and `scpdsi()` agreed for 344 climate divisions on each of the five release targets. Their outputs were byte-identical on four targets and within 7.4e-14 (absolute) on Linux x86-64. No index month differed in sign or NaN position. Outputs were not bit-identical across targets. In local arm64 comparisons, glibc and Apple's libm differed by one ulp for 16% of the `log10` results used to compute K′. Substituting glibc's `log10` values reproduced the Linux aarch64 Python digests, with differences from macOS arm64 in 233 divisions and at most 7.4e-14. Matching Rust and Python digests support the same explanation for the Rust results on those targets. Compared with macOS arm64, macOS x86-64, Windows, and Linux x86-64 NumPy differed in one, two, and three divisions, respectively. The study infers a `log10` cause for these differences and does not measure their magnitude. The boundary tests (`rtol = atol = 1e-10`) passed on all five targets across 2,868 engineered boundary triples, 12 divergence sequences, two mirrored Wells spell-termination triples and the zero-precipitation case. They did not compare internal branch decisions.

### Table for manuscript 2

Manuscript 2 reports the standard family only (maintainer, 2026-12-18; "Paper B first" in map issue [#1602](https://github.com/monocongo/climate_indices/issues/1602)), so the table covers `pdsi()` and does not read the `scpdsi()` blocks of the five reports. The study record above, its two-index counts and the sentence stay as they are. `uv run python intercomparison/figures/make.py` renders the table from the stored reports R7 to R11 as `manuscript-2/tables/table6-parity.tex`.

One row per target, with macOS arm64 as the reference. Counts are out of 1,720 outputs: 344 divisions times five outputs (PDSI, PHDI, PMDI, Z-Index and the fitted parameters).

| Column | Value |
| --- | --- |
| Rust–Python max abs difference (max relative) | the largest `max_abs` over PDSI, PHDI, PMDI and Z-Index in the report's own `pdsi.*` summaries, with the largest `max_rel` of the four in brackets |
| Parameters, max abs | `pdsi.params` `max_abs`, the fitted parameters' largest absolute difference |
| Sign, NaN, infinity mismatches | summed over the four index arrays, three counts |
| Rust outputs differing from macOS arm64 | outputs whose `rust_sha256` differs from the reference report's for the same division and output, with the divisions they fall in: the ids when there are three or fewer, otherwise their number |
| Python outputs differing from macOS arm64 | the same for `python_sha256` |

The magnitude of the differences from macOS arm64 (at most 7.38e-14 over both indices, 5.3e-15 for `pdsi()`) comes from local reproductions whose arrays are not stored, so the table leaves it out. Adding the table's counts to those of the `scpdsi()` blocks gives the study's totals: Rust 1,980, 1,980, 9 and 14, Python 1,980, 23, 9 and 14 (Linux aarch64, Linux x86-64, macOS x86-64, Windows). A test in `tests/test_manuscript_figures.py` checks that tie.

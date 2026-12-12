# Global scPDSI characterization against CRU scPDSI

**Ticket:** REFIMPL-47, [#1740](https://github.com/monocongo/climate_indices/issues/1740). **Map:** [#1602](https://github.com/monocongo/climate_indices/issues/1602).
**Protocol:** [`protocol.md`](protocol.md) version 1.1.0. **Tag:** `prereg/1740-1`, to be made on the commit that merges this file, with the maintainer's approval.
**Status:** pre-registered; not run.
The maintainer of `climate_indices` wrote the protocol and runs the study.

The sections under [Pre-registration](#pre-registration) are as tagged. [Amendments](#amendments) lists what changed afterwards.

## Pre-registration

### Question

How does `scpdsi()` compare with the Climatic Research Unit (CRU) global self-calibrating PDSI when both start from the same climate data?
The [REFIMPL-33 decision](scpdsi-decisions.md) scopes the answer as characterization.
The product's code is not public, and its method is known only from its file attributes and readme.
So agreement does not validate `scpdsi()`, and disagreement does not refute it.
The study changes no status in [`VALIDATION.md`](../../../VALIDATION.md).

### What was already known

The product file was opened before this registration, for its attributes and its land mask only.
No product value was read, compared or summarised, and `scpdsi()` has been run on only 3 of these cells, in the dry run below.
Sources: the file's global attributes, the [2025 readme](https://crudata.uea.ac.uk/cru/data/drought/scpdsi.global2025.readme.txt), the [CRU drought page](https://crudata.uea.ac.uk/cru/data/drought/) and the [CRU TS 4.10 release notes](https://crudata.uea.ac.uk/cru/data/hrg/cru_ts_4.10/Release_Notes_CRU_TS_4.10.txt), all read on 2026-12-08 UTC.

| Item | Product | Source |
| --- | --- | --- |
| File | `cru-ts4.10.1903-2025.scpdsi.nc`, 355,230,575 bytes, SHA-256 `36a05706112b3d99910bf14ce298de55454a753554ab9ad1ba792944ec5bcd21` | download |
| Grid and period | 0.5 degree, 720 by 360, January 1903 through December 2025 (1,476 months); the first 24 months of the run were cut for spin-up artefacts | readme, `history` |
| Climate driver | `cru_ts4.10prelim.1901.2025.pre.dat.nc` and `...pet.dat.nc`, a preliminary 4.10 run; the file was created on 2026-03-08 | `source_pre`, `source_pet`, `creation_date` |
| Released driver | CRU serves only run `2604091129` of CRU TS 4.10 (released 2026-06-07); the preliminary run is not published | CRU TS 4.10 page |
| PET | "CRU TS PET", which is FAO-56 Penman-Monteith ([`inputs.md`](inputs.md), T3) | `long_name` |
| Snow | none ("no snow") | `long_name` |
| Calibration Period | 1901 to 2025 | `calperiod` |
| `climperiod` | 1961 to 1990; its role is not stated | attribute |
| Spin-up | 10 years; the procedure is not stated | `spinup_years` |
| Soil | `faowhc-glob05x05.nc`; not published with the product or with CRU TS | `source_whc` |
| Code | a Python port of the earlier Fortran code, first used for this version; not public | readme |
| Precision | rounded to 4 decimals | `history` |
| Licence | Open Database License 1.0 | CRU drought page |

- The method paper ([van der Schrier et al., 2013](https://doi.org/10.1002/jgrd.50355)) could not be read: on 2026-12-08 UTC Wiley answered 403 and the UEA repository a bot check. Every method axis not in the table is unverified (protocol C3 and C6).
- The product's land mask over the sample, read before this registration: 227 of the 1,000 cells have no value in any month (hyper-arid 136, arid 15, semi-arid 18, dry sub-humid 27, humid 31), and 18 more have no value in some months (2, 6, 3, 4, 3).
- A dry run before this registration read the pinned CRU TS 4.10 `pre` and `pet` at all 1,000 cells: none has a non-finite month. It ran `scpdsi()` on the first 3 hyper-arid cells with a stand-in soil value of 5 inches, not the registered soil: 2 raised `ConvergenceError` ("scPDSI K-prime calibration produced non-finite values"). Its outputs were not kept.
- On NCEI's divisional inputs, `scpdsi()` differs from nClimDiv PDSI by a median absolute 0.4731 ([`tests/test_nclimdiv_reference.py`](../../../tests/test_nclimdiv_reference.py)). That comparison uses another product, other inputs and another calibration; it sets no expectation here.
- The Dai sc_PDSI_pm product ([GDEX d299000](https://gdex.ucar.edu/datasets/d299000/): 2.5 degree, 1850 to 2018, CC BY 4.0) was read and is not included: the maintainer had decided to leave it out before it was read.

### Fixed choices

| Item | Choice |
| --- | --- |
| Sample | the cells of `T3/global-sample` ([`inputs.md`](inputs.md), `intercomparison/inputs/t3/selection.json`): 1,000 cells of 0.5 degrees, 200 in each UNEP aridity stratum, ranked with seed 1612. `n_units` = 1,000 |
| Climate inputs | CRU TS 4.10, run `2604091129`: `pre` (mm per month) and `pet` (mm per day, times the days in the month), January 1901 through December 2025 (1,500 months), at those cells. File digests are pinned in the study and recorded in [`sources.json`](../../../intercomparison/inputs/global-scpdsi/sources.json) |
| Units | inches (mm divided by 25.4) |
| Soil | the [decision rule](#soil-decision-rule) below |
| Calibration Period | 1901 to 2025, the product's `calperiod` |
| Entry point | `scpdsi()`, `data_start_year` 1901, one call per cell through `run_chunk` in `scripts/prototype_gridded_scpdsi.py`, on the Rust Palmer kernels; the driver stops if they are missing |
| Compared series | scPDSI only; the product carries no PHDI, PMDI or Z-Index |
| Windows | January 1903 through December 2025 (1,476 months), and 2025 alone (12 months), which the readme says later CRU TS versions are likely to revise |
| Comparator | the product above; implementation id `cru_scpdsi`, independence *unknown* (no source) |
| Class edges | Palmer's, as in REFIMPL-31: -4, -3, -2, -1, -0.5, 0.5, 1, 2, 3, 4, upper edge inclusive; the five classes below -0.5 are drought |
| Bootstrap seed | 1740 |
| Analysis code | `intercomparison/studies/refimpl-47-global-scpdsi/study.py` and `scripts/prototype_gridded_scpdsi.py` at the tagged commit, or at a descendant commit listed under [Amendments](#amendments) |

#### Soil decision rule

- CRU's soil field `faowhc-glob05x05.nc` is requested from CRU through REFIMPL-06 ([#1608](https://github.com/monocongo/climate_indices/issues/1608)). The maintainer sends the request.
- If CRU supplies the field by 2027-01-08, an amendment dated before any run pins its SHA-256 and adds its reader, and the run uses it.
- Otherwise the run uses Webb et al. (2000), [ORNL DAAC 548](https://doi.org/10.3334/ORNLDAAC/548), `wrroot.asc`: potential storage of water in the root zone, mm, on a 1 degree grid, with the SHA-256 ORNL DAAC publishes, `9d296e904990f587966d6220e9c3382248e4b948fd3ded1a2c580f1ef15df2c1`. Each 0.5 degree cell takes the value of the 1 degree cell that holds its centre; NODATA or a value of 0 or below is missing.
- The results name the branch that ran.

### Rungs

P0. The inputs come from the same source, but they are not the same values: the product ran on the preliminary 4.10 run and this study runs on the released one.
Under the Webb branch the soil also differs.
The Calibration Period is aligned, and so is the soil under the CRU branch.
Not alignable: spin-up and initial state (the product spins up for 10 years by a procedure it does not state; `scpdsi()` starts in January 1901 without one), the K form, the spell recursion, the number of rescaling passes, how the soil field is split between Palmer's two layers, the role of `climperiod`, and the code itself.

### Hypotheses

| Row | Hypothesis | Fails if |
| --- | --- | --- |
| H1 | Two runs on one machine, commit and prepared input give identical outputs | the two runs' output SHA-256 differ |

### Characterization

This part has no hypothesis and no tolerance.

- **Unit:** one cell.
- **Pair:** the library's scPDSI against the product's, over months where both are finite.
- **Per cell and window:** pair agreement (row 4: bias as library minus product, MAE, RMSE, Pearson r, max absolute difference), difference class (row 5), class-change share (row 6), same-class and within-one share (row 7), confusion matrix (row 8) and mask mismatch (row 9). Class rows use the edges above.
- **Across cells:** for each scalar of rows 4 to 7 and 9, the median with the 5th and 95th percentiles, `n_units` and `n_units_defined` (row 16), and a 95% bootstrap interval of the median (row 17, 10,000 draws, seed 1740). These are given for all cells and for each aridity stratum.
- **Categorical, across cells:** row 5 classes and row 8 matrices are reported as counts and shares over the compared cells, never as an average class (protocol C3), per window, for all cells and for each aridity stratum: the number of cells in each difference class, and the row 8 matrices summed. The class shares are over the compared cells; the matrix shares are over their finite month pairs.
- **Dependence:** the intervals treat cells as independent. Neighbouring cells share interpolated station data, so the intervals are narrower than that dependence warrants, and every interval reported says so in the same sentence.
- **Precision:** the product's 4-decimal rounding alone can contribute up to 5e-5 in a month, so the classes *numerically identical* and *equivalent* are not expected.

### Exclusions and floors

A cell is not compared when any of these holds. Each reason is recorded, and a cell can have several.

1. `ProductMasked`: the product has no value in any month of 1903 to 2025.
2. `MissingAwc`: the soil field has no value for the cell.
3. `NonFiniteClimateInput`: a month of `pre` or `pet` in 1901 to 2025 is not finite.
4. `ConvergenceError`, `InsufficientDataError` or `AllMissing`: `scpdsi()` raises or returns no result.

Months where either series is missing are not compared, and row 9 gives their share.
There is no retry and no parameter substitution.
A stratum's summary is reported whatever its `n_units_defined`, which is printed with it.

### Exploratory

Anything else reported is exploratory and is marked so: for example maps, differences by calendar month, or attributing large differences to the soil field or the spin-up.

### Procedure

1. This file and the analysis code merge. The maintainer creates and pushes the annotated tag `prereg/1740-1` on the merge commit.
2. The soil branch is settled by the rule; an amendment for the CRU branch is dated before step 3.
3. From a clean checkout of the tagged commit or a descendant: `prepare`, `run --name run-1`, `run --name run-2`, then `compare --prereg-tag prereg/1740-1`. Each result cites the tag and the commit it was made at.
4. The results are added to this file. Every disagreement goes to the [#1626](https://github.com/monocongo/climate_indices/issues/1626) ledger as `P47-...`. `lineage.json` gains the product as an implementation, and `VALIDATION.md` and [`palmer.md`](../../algorithm_refs/palmer.md) cite the result as characterization.

### Reproduce

The CRU files need no login; `wrroot.asc` needs an Earthdata login.
Set `D` to a data directory that holds only `wrroot.asc`. Then, from the repository root:

```bash
B=https://crudata.uea.ac.uk/cru/data/hrg/cru_ts_4.10/cruts.2604091129.v4.10
(
  cd "${D:?set D to the data directory}" || exit
  curl --fail-early -fR -O "$B/pre/cru_ts4.10.1901.2025.pre.dat.nc.gz" -O "$B/pet/cru_ts4.10.1901.2025.pet.dat.nc.gz" || exit
  curl -fR -O https://crudata.uea.ac.uk/cru/data/drought/cru-ts4.10.1903-2025.scpdsi.nc || exit
  gunzip -k cru_ts4.10.1901.2025.pre.dat.nc.gz cru_ts4.10.1901.2025.pet.dat.nc.gz
) &&
uv run maturin develop --release &&
S=intercomparison/studies/refimpl-47-global-scpdsi/study.py &&
.venv/bin/python "$S" prepare --work "$D/work" --pre "$D/cru_ts4.10.1901.2025.pre.dat.nc" --pet "$D/cru_ts4.10.1901.2025.pet.dat.nc" --product "$D/cru-ts4.10.1903-2025.scpdsi.nc" --awc "$D/wrroot.asc" &&
.venv/bin/python "$S" run --work "$D/work" --name run-1 &&
.venv/bin/python "$S" run --work "$D/work" --name run-2 &&
.venv/bin/python "$S" compare --work "$D/work" --prereg-tag prereg/1740-1
```

`wrroot.asc` comes from <https://data.ornldaac.earthdata.nasa.gov/protected/global_soil/WebbRosenzweig/data/wrroot.asc>.
`prepare` stops unless every file matches the digest pinned in the study.
`run` needs the Rust extension that `maturin develop` builds; the steps after it use `.venv/bin/python`, because `uv run` can re-sync the environment and replace that build.
A failed step stops the rest without closing the shell.

## Amendments

A commit after the tag that changes a file the run executes or reads is listed here with its date, as [`palmer-comparison-prereg.md`](palmer-comparison-prereg.md) does.

| No. | Date | Change | Affects a number |
| --- | --- | --- | --- |

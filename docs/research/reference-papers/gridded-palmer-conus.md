# Gridded CONUS Palmer demonstration

**Ticket:** REFIMPL-37, [#1639](https://github.com/monocongo/climate_indices/issues/1639). **Map:** [#1602](https://github.com/monocongo/climate_indices/issues/1602).
**Protocol:** [`protocol.md`](protocol.md) version 1.1.0. **Tag:** `prereg/1639-1` (commit `d38ba070`).
**Status:** Reproduced on Linux x86-64 on 2026-12-20. The [second-machine results](#second-machine-results) meet the [A7](#amendments) criterion for explained differences. The output digests differ.
The maintainer of `climate_indices` wrote the protocol and runs the study.
Records: manifests of the [first run](gridded-palmer-conus-manifest.json), the [second run](gridded-palmer-conus-manifest-run2.json) and the [rerun after A2](gridded-palmer-conus-manifest-a2.json), [failing cells](gridded-palmer-conus-failures.json), [parity sample](gridded-palmer-conus-parity.json), [divisional measures](gridded-palmer-conus-divisions.json), [map extract](gridded-palmer-conus-maps.npz) of the figures.

The sections under [Pre-registration](#pre-registration) are as tagged. [Amendments](#amendments) lists what changed afterwards.

## Pre-registration

### What was already known

- [`gridded-scpdsi-prototype.md`](gridded-scpdsi-prototype.md) ran `scpdsi()` on this grid, period, PET and AWC at library `c2cb3862`: 27 cells failed. Its outputs were not compared with any product.
- [`palmer-rust-parity.md`](palmer-rust-parity.md): the Python and Rust paths were byte-identical on the 344 divisions on macOS arm64.
- `tests/test_nclimdiv_reference.py`: on divisional inputs with PE from NCEI's 1998 constants (calibration 1931 to 1990), the median absolute PDSI difference from nClimDiv is 0.0127 for `pdsi()` and 0.4731 for `scpdsi()`.

### Fixed choices

| Item | Choice |
| --- | --- |
| Climate inputs | the `T4/nclimgrid` tier ([`inputs.md`](inputs.md)): all 469,758 land cells, January 1981 through December 2024 (528 months), verified by the tier content digest |
| Soil | USGS gNATSGO available water capacity, 0 to 100 cm (<https://doi.org/10.5066/P9TI3IS8>), SHA-256 `d31bca9a73a3bd5cd68c8a769e35bf1948d17cb58e56e10dad5f1b71c91bf2b5`, harmonized by `prototype_gridded_scpdsi.py prepare` |
| PET | Thornthwaite from the tier's `tavg`, as nClimDiv uses |
| Calibration Period | 1981 to 2024, the whole record. nClimDiv calibrates on 1931 to 1990, which the tier does not cover |
| Units | inches |
| Outputs | `pdsi()`: PDSI, PHDI, PMDI, Z-Index. `scpdsi()`: the same four, self-calibrated. PET and AWC |
| Failure handling | a failing cell is NaN in all four outputs of its entry point and is listed; no retry, no parameter substitution |
| Analysis code | `scripts/gridded_palmer_conus.py` and `scripts/prototype_gridded_scpdsi.py` at commit `9872e062` |
| Comparator | the nClimDiv fixture (`tests/fixture/nclimdiv`), an external product; no comparator package is run |
| Ladder | P0 only. nClimDiv is built from other inputs, so P1 is not reachable |

### Hypotheses

| Row | Hypothesis | Fails if |
| --- | --- | --- |
| H1 | Two runs on one machine, commit and input give identical outputs | any float64 output digest differs between the two manifests |
| H2 | On every 100th land cell the Rust and Python paths agree | any of the eight outputs differs by more than `1e-10` in absolute value, a NaN position or a sign differs, or one path fails and the other does not |
| H3 | `scpdsi()` fails on the same cells as the prototype (a replication) | the set of failing coordinates differs from `gridded-scpdsi-prototype-full-grid-results.json` |

### Divisional characterization

This has no hypothesis and no tolerance: inputs, soil and Calibration Period all differ from nClimDiv's.
No category measure applies.
It validates neither entry point and changes no status in [`VALIDATION.md`](../../../VALIDATION.md).

- **Unit:** one climate division (344).
- **Aggregation:** a cell belongs to the division whose polygon, in NOAA's `CONUS_CLIMATE_DIVISIONS` shapefile, contains its centre. The shapefile's NAD 83 coordinates are used as the grid's. The division value for a month is the cosine-of-latitude weighted mean of its finite cells.
- **Period:** January 1981 through December 2022 (504 months), where the fixture ends.
- **Pairs:** each of the eight gridded series against the nClimDiv series of the same name; the self-calibrated series against the standard nClimDiv one.
- **Measures, per division:** median absolute difference, mean difference (grid minus nClimDiv), share of months within 0.5, and Pearson r, over months where both are finite.
- **Summary:** minimum, 10th percentile, median, 90th percentile and maximum across divisions.

Anything else reported is exploratory and is marked so.

### Figure specifications

1. **Drought month.** CONUS maps of PDSI and scPDSI for July 2012 from the grid, with the nClimDiv divisional PDSI for the same month. One diverging colour scale, centred on 0, clipped at -6 and 6; failed cells in a distinct grey.
2. **Divisional comparison.** A division map of the median absolute difference from nClimDiv, one panel for `pdsi()` and one for `scpdsi()` PDSI, on one sequential scale.

## Amendments

| No. | Date | Change | Affects a number |
| --- | --- | --- | --- |
| A1 | 2026-12-04 | The first run at the tagged analysis code stopped before computing anything: the driver assumed ascending latitudes, and nClimGrid's run north to south. The analysis code is now `09e94a3e`. No output existed. | no |
| A2 | 2026-12-04 | A code review after the results changed the analysis code, now `ba0f6fa4`: `run` also requires the pre-registered soil checksum; the records carry the software identity, environment and `uv.lock` checksum, with their inputs or the manifest of the run they read, which `divisions` now requires; `prepare` (`prototype_gridded_scpdsi.py`) records the software identity, and the parity and divisional records the calibration years; the Zarr provenance record names the source files and the library version; the `pdsi()` outputs are released before `scpdsi()` runs. All four steps were run again: every output digest, the failure list, and every parity and divisional value are unchanged. | no |
| A3 | 2026-12-06 | A review of the pull request changed the analysis code, now `6f435f92`: `parity` rejects a `--stride` below 1, and stops when the floating-point reporting policy would keep `palmer` off the Rust kernels, in which case both legs run Python and agree trivially; `divisions` reads only the land cells, as stored, and widens one month at a time, which lowers its peak resident set from 8.1 GiB to 4.1 GiB; `run_suite` and `divisions` carry two comments for the static analysis. `parity` and `divisions` were run again: every parity and divisional value is unchanged. `prepare` and `run` were not, and differ from `ba0f6fa4` by one comment; the stored grid is the one computed at `ba0f6fa4`. | no |
| A4 | 2026-12-06 | Later driver checks require the Rust Palmer kernels, verify the prepared arrays and the divisional inputs, and check the stored months and land-cell values. Parity records the number of finite pairs and differences involving infinities. | Full grid not rerun; published records unchanged |
| A5 | 2026-12-19 | The run record said this study has no adapter configuration because it runs no comparator package. The protocol counts `climate_indices` as a comparator, so the library's arguments, as the analysis code at `9872e062` passes them and as [Fixed choices](#fixed-choices) pins the choices behind them, are its adapter configuration, and `prereg/1639-1` is its adapter tag ([#1913](https://github.com/monocongo/climate_indices/issues/1913)). The tag points to `d38ba070`, not to the named configuration commit `9872e062`. `d38ba070` adds only this file to `9872e062`, so the scripts at the tag are identical to that commit's, and the protocol's check that each adapter tag points to the named configuration commit is read here by content, not by hash. Protocol 1.1.0 does not state that reading. No commit to the two scripts between `9872e062` and this amendment changes a value passed to `pdsi()`, `scpdsi()` or `eto_thornthwaite()`. That covers A1 to A4, including the parity refactor `9603152d` between A3 and A4. The later changes were `0d48c891`, `694abe6d` and `822c76ab`. Commit `694abe6d` made `years` a keyword argument to `run_chunk`. Its default passes the same years to `scpdsi()` as before. Merge `1c127b50` combined the last two changes without further edits to either script. | no |
| A6 | 2026-12-20 | The figure specifications drop the scPDSI panels (maintainer decision of 2026-12-18: scPDSI is out of the paper's figures; the study record keeps every registered result). Figure 1 is `pdsi()` against the nClimDiv divisional PDSI for July 2012, and Figure 2 is the `pdsi()` panel alone: each division's median absolute difference between its cosine-weighted grid mean of PDSI and nClimDiv, over January 1981 to December 2022. Without the scPDSI panels, no panel needs a grey for failed cells: `pdsi()` failed on none. The figures are drawn by `intercomparison/figures/` (`m2_fig_conus_drought_month.py`, `m2_fig_conus_division_difference.py`) from [`gridded-palmer-conus-maps.npz`](gridded-palmer-conus-maps.npz), a 1.7 MB extract of the A2 grid, and from the divisional record, so `make.py --check` runs without the 7.4 GiB store. The extract holds the grid axes, July 2012 `pdsi` as stored, the division of every cell and the checksums of the run manifest and of the polygons. | no |
| A7 | 2026-12-20 | Two subcommands of `scripts/gridded_palmer_conus.py` were added after the results. `compare` measures the cell-by-cell differences between two runs, and between the prepared inputs each was computed from, after checking each store against its own manifest. `extract` writes the map data of A6. `divisions` now shares its input checks with them; its tests are unchanged and pass, and it was not run again on the grid. Neither subcommand changes `prepare`, `run` or `parity`. Both accept a prepared file without array checksums, as `prepare` wrote it before A4 (the A2 file and the one the second machine writes at `6f435f92` have none); any checksum that is recorded is still enforced. The second-machine procedure is under [Reproduce](#reproduce). **Read before the rerun, so the result is judged by a rule written first:** the runs *match* if every `float64` output digest is equal. Otherwise a difference is *explained under the [numerical contract](../../rust-numerical-contract.md)*, which requires no bit-for-bit agreement across platforms, only if (a) NaN positions, signs and the failure lists agree; (b) no stored difference reaches 0.5, since a month moved to another Palmer branch changes an index by whole units; and (c) the differences below 0.5 are classed by the record as within one `float32` spacing or larger, and by whether the prepared inputs already differ at that cell. A difference of 0.5 or more in a cell whose prepared inputs are bit-identical is *not explained*; the rerun then does not close #1639 and the difference goes to the [discrepancy ledger](discrepancy-ledger.md). | no |

## Reproduce

The commands below pin the historical A3 reproduction. For a run with the A4 checks, use the current driver and repeat `prepare` to add the array checksums. These checks detect mismatches between local artifacts. They do not authenticate the prepared file.

```bash
git checkout 6f435f92
uv sync --locked --extra aws --group dev
uv run maturin develop --release
.venv/bin/python scripts/prototype_gridded_scpdsi.py prepare \
    --prcp nclimgrid_prcp.nc --tavg nclimgrid_tavg.nc --usgs-awc-dir AWC_DIR --stride 1 --out full.npz
.venv/bin/python scripts/gridded_palmer_conus.py run \
    --npz full.npz --prcp nclimgrid_prcp.nc --tavg nclimgrid_tavg.nc --out-dir run1
.venv/bin/python scripts/gridded_palmer_conus.py run \
    --npz full.npz --prcp nclimgrid_prcp.nc --tavg nclimgrid_tavg.nc --out-dir run2   # H1
.venv/bin/python scripts/gridded_palmer_conus.py parity --npz full.npz --out parity.json
.venv/bin/python scripts/gridded_palmer_conus.py divisions \
    --npz full.npz --out-dir run1 --shapefile CONUS_CLIMATE_DIVISIONS.shp.zip --out divisions.json
```

Inputs:

- **nClimGrid-Monthly** `prcp` and `tavg`. The files are mutable; `run` stops unless the 1981 to 2024 window has the tier's content digest. This run used retrieval `2026-11` of `intercomparison/inputs/t4/sources.json`.
- **AWC.** `awc_gNATSGO_US.tif` from <https://doi.org/10.5066/P9TI3IS8>, saved as `AWC_DIR/usgs_awc.tif`: 1,107,534,422 bytes, SHA-256 as under [Fixed choices](#fixed-choices). The download is a browser step.
- **Division polygons.** <https://www.ncei.noaa.gov/pub/data/cirs/climdiv/CONUS_CLIMATE_DIVISIONS.shp.zip> (redirects): 35,544,701 bytes, SHA-256 `edcfadfd390f41eafb8cd4e112d3ead7444a25e505f43fa29107f0c64516aeb3`. The copy used is dated 2026-12-01; on 2026-12-04 the live object had the same size, and it was not hashed.

A reproduction compares `outputs` and `failures` in the two manifests, and the two failure lists. Timings and environment differ.

### Second machine

Use the A2 grid from `ba0f6fa4` as run A and the Linux grid from `6f435f92` as run B. Both use the same source files. See [Code versions](#code-versions) for the differences between checkouts. The 2026-11 copies of the two nClimGrid files cannot be downloaded again: NOAA replaced both objects on 2026-12-12 (see I11b and I12b of [`reproducibility.md`](reproducibility.md)), so the files that the first machine holds are uploaded. `run` still verifies them against the tier's content digest. The Python is the 3.14.7 of the first machine and the toolchain is the one `rust-toolchain.toml` pins.

```bash
git clone https://github.com/monocongo/climate_indices.git
cd climate_indices
git checkout 6f435f92
uv python install 3.14.7
uv sync --locked --extra aws --group dev
uv run maturin develop --release
.venv/bin/python scripts/prototype_gridded_scpdsi.py prepare \
    --prcp nclimgrid_prcp.nc --tavg nclimgrid_tavg.nc --usgs-awc-dir AWC_DIR --stride 1 --out full.npz
.venv/bin/python scripts/gridded_palmer_conus.py run \
    --npz full.npz --prcp nclimgrid_prcp.nc --tavg nclimgrid_tavg.nc --out-dir run --workers 4
.venv/bin/python scripts/gridded_palmer_conus.py parity --npz full.npz --out parity.json
```

On the first machine, put the prepared files and run directories under `a2/` and `machine2/`. Use the comparison checkout (`9ae4dbf9`) for the next commands. The map extract uses A2 alone.

```bash
.venv/bin/python scripts/gridded_palmer_conus.py compare \
    --run-a a2/run --run-b machine2/run --npz-a a2/full.npz --npz-b machine2/full.npz --out compare.json
.venv/bin/python scripts/gridded_palmer_conus.py extract \
    --npz a2/full.npz --out-dir a2/run --shapefile CONUS_CLIMATE_DIVISIONS.shp.zip \
    --out gridded-palmer-conus-maps.npz
```

`compare` verifies each store against its own manifest, then reports, for each of the ten stored variables and for the prepared `precip`, `pet` and `awc` (`float64`): whether the digests are equal, the number of cell-months that differ, the largest absolute and relative difference, the differences of one representable value and of more, the differences of at least 0.005, 0.5 and 1.0, mismatches in NaN position and sign, the 20 largest differences with their coordinates, and whether the failure lists agree as sets of coordinates and classes. Comparing the prepared inputs separates a difference already in the inputs (NumPy's vectorised Thornthwaite, raster resampling) from one in the Palmer recursion. The current driver also requires the prepared PET and AWC to have the `float64` digests in the run's manifest, and each failure list to hold the counts per class that the manifest records. `9ae4dbf9`, which made the committed records, has neither check. It is run on A2 against itself and on the first against the second run before it is used on the second machine: both give zero everywhere, which also reproduces H1 independently.

## Second-machine host selection (2026-12-20)

**Decision (maintainer, 2026-12-20):** an AWS EC2 Linux x86-64 instance, launched, run and terminated by the maintainer. Nothing else here is a recommendation.

The run needs about 12 GiB of memory (peak resident set 11.8 GiB at `ba0f6fa4`), the files it reads and writes total about 16 GB (inputs 4.4 GB, prepared file 3.8 GiB, store 7.4 GiB), and a CPU that is not an Apple M5. The facts below were read from the cited pages on 2026-12-20 unless the row says otherwise. Where a page did not state a figure, the row says so.

| Option | Facts | Source | Verdict |
| --- | --- | --- | --- |
| ECMWF JupyterHub | sessions run on HPCF and ECS, for registered users with access to those services | [ECMWF JupyterHub](https://confluence.ecmwf.int/display/UDOC/JupyterHub) | not available: needs an ECMWF account with computing access |
| ECMWF Data Store hub | open to all Data Store users; the listed profile is 4 GB of RAM, 2 CPUs, 5 hours, "some small data processing" | [JupyterHub for the Data Store Services](https://confluence.ecmwf.int/spaces/UDOC/pages/462526111/JupyterHub+for+ECMWF+s+Data+Store+Services+DSS) | too small for the 11.8 GiB peak |
| NASA NCCS hubs | access may need a NAMS request, and some hubs only answer from the NASA network or by VPN | [NCCS JupyterHub](https://nccs.nasa.gov/?p=2686) | not available without a request |
| NASA VEDA and Openscapes hubs | membership or a request, as search results reported on 2026-12-19; both pages now return HTTP 404 and were not re-read | `nasa-impact.github.io/veda-docs/services/jupyterhub.html`, `nasa-openscapes.github.io/earthdata-cloud-cookbook/policies-admin` | not available without membership; unverified |
| WEkEO JupyterHub | the Earth Observation Tools server has 3.5 CPU and 14 GB of RAM; the personal space is limited to 20 GB | [computing resources](https://help.wekeo.eu/en/articles/7945473-which-are-the-computing-resources-of-the-wekeo-jupyterhub), [storage](https://help.wekeo.eu/en/articles/13925506-managing-storage-in-your-wekeo-jupyterhub-environment) | too tight: 14 GB against an 11.8 GiB peak leaves no room for the operating system and the pool, and 20 GB against 16 GB of files is little better |
| Copernicus Data Space JupyterHub | Small, Medium and Large flavours, 10 GB of storage per instance; the page gives no memory figure, and a search result's 16 GB for Large was not confirmed | [CDSE JupyterHub](https://documentation.dataspace.copernicus.eu/Applications/JupyterHub.html) | 10 GB of storage cannot hold the files; memory unverified |
| Google Colab, free | a "standard" memory profile, with no figure in the FAQ; about 12.7 GB is the commonly reported value, which is unverified | [Colab FAQ](https://research.google.com/colaboratory/faq.html) | no margin over the peak, and no promised resources |
| Kaggle notebooks | only third-party pages were found; specifications not verified | none read | not considered further |
| Cloudflare Containers | the largest instance type, `standard-4`, has 4 vCPU, 12 GiB of memory and 20 GB of disk; these are also the account limits per instance | [limits](https://developers.cloudflare.com/containers/platform-details/limits/) | 12 GiB against an 11.8 GiB peak: no margin |
| GitHub Actions `ubuntu-latest` | 4 CPUs, 16 GB of RAM, 14 GB of SSD, x64 | [GitHub-hosted runners](https://docs.github.com/en/actions/reference/runners/github-hosted-runners) | the files total about 16 GB, over the 14 GB disk, and the 1.1 GB AWC file is a browser download that would need hosting |
| EC2 Mac (`mac2.metal`) | billing is per second with a 24-hour minimum allocation of the host; a price of about $15 to $20 for the minimum was an estimate and was not verified | [EC2 Mac instances](https://aws.amazon.com/ec2/instance-types/mac/) | possible, but 15 to 20 times the cost, and it repeats the platform of the first run (see below) |
| **EC2 x86-64 (`r7i.xlarge`)** | 4 vCPUs and 32 GiB of memory, EBS-only | [R7i instances](https://aws.amazon.com/ec2/instance-types/r7i/), [On-Demand pricing](https://aws.amazon.com/ec2/pricing/on-demand/) | **chosen** in Ohio (`us-east-2`) |

Why EC2 x86-64:

- **Memory and cores.** 32 GiB holds the 11.8 GiB peak with room for the worker pool, and the four cores match `--workers 4`.
- **A different platform, on purpose.** [`palmer-rust-parity.md`](palmer-rust-parity.md) (H4, H5) found that every Linux target differs from macOS arm64 in the last bits: glibc's `log10` is one unit in the last place off Apple's for 16% of the arguments of K′, by at most 7.4e-14 in the divisional outputs. A second Apple machine would probably match and show little. This one tests the [numerical contract](../../rust-numerical-contract.md) where it is expected to bend.
- **The same input bytes.** The files of the first run are uploaded, so there is no dependence on the replaced NODD objects and no AWC file to host.
- **Bounded cost.** The operator scheduled shutdown after six hours and terminated the instance early. The estimate for 2.25 hours through cleanup was USD 0.62 including storage and IPv4, excluding transfer and tax. Actual charges were unavailable at cleanup.
- **Retrieval.** The operator verified the downloaded output tree (11.93 GB) and run log against the host by checksum, then checked the SHA-256 of the manifest, failure list and parity report before termination.

## Run record

### First machine

- **Code:** the results were first computed at `0c94b697`, clean tree (`09e94a3e` plus the commit that records A1), with two runs for H1. After A2, all four steps were run again at `ba0f6fa4`, clean tree. After A3, `parity` and `divisions` were run again at `6f435f92`, clean tree, on the A2 inputs and grid; the committed parity and divisional records are that rerun's. Their data fields match the [A2 parity](https://github.com/monocongo/climate_indices/blob/8874198a/docs/research/reference-papers/gridded-palmer-conus-parity.json) and [A2 divisional](https://github.com/monocongo/climate_indices/blob/8874198a/docs/research/reference-papers/gridded-palmer-conus-divisions.json) records. Only the software identity changed. The failure list is byte-identical in all three runs (SHA-256 `139ab2939f466a712d113c25451add0929e5c012aa4e95acefcdd764797b70ed`).
- **Protocol C6:** protocol 1.1.0; tag `prereg/1639-1` at `d38ba070`; the adapter configuration is the library's arguments as the analysis code at `9872e062` passes them, which [Fixed choices](#fixed-choices) pins, and that tag is its adapter tag, because `d38ba070` carries scripts identical to that commit's ([A5](#amendments)). The dependency lock is `uv.lock`, the same file at both commits; the rerun's records hold its checksum. The period label is the calendar month, no output bound applies, the C4 zero-handling inputs do not apply to Palmer, and nothing is random, so there is no seed. The `0c94b697` manifests predate the recorded lock checksum and the identity of the code that ran `prepare`.
- **Machine:** Apple M5 (4 performance and 6 efficiency cores), 32 GB, macOS 27.2.1, Python 3.14.7, NumPy 2.4.6, release build of the extension, 10 worker processes for `scpdsi()`.
- **Time at `0c94b697`:** `prepare` 37 s. `run` 101 s and 71 s by its own manifest (first and second run); the first took 116 s of wall time with a peak resident set of 11.9 GiB. `parity` took 6 minutes. `divisions` took 28 minutes of wall time for 45 s of user CPU time on a machine that was swapping; that is not a compute cost.
- **Time at `ba0f6fa4`:** `prepare` 36 s. `run` 103 s by its manifest, 116 s of wall time, peak resident set 11.8 GiB. `parity` 5 minutes. `divisions` 40 s, peak resident set 8.1 GiB.
- **Time at `6f435f92`:** `parity` 515 s of wall time for 390 s of user CPU time, started at a load average of 37; that is not a compute cost. `divisions` 27 s, peak resident set 4.1 GiB.
- Wall times and peak memory are observations from the operator's logs, which are not committed.

### Second machine run

On 2026-12-20 an EC2 `r7i.xlarge` ran Ubuntu 24.04.5 on an Intel Xeon Platinum 8488C with glibc 2.39, Rust 1.99.0 and four workers. Wall times were 73 s for preparation, 249 s for the grid and 664 s for parity. Peak resident memory for the grid was 14,784,156 KiB. The [Linux manifest](gridded-palmer-conus-manifest-machine2.json) records 226 s inside the driver. The divisional characterization and figures still use A2.

The frozen November 2026 precipitation and temperature files and the gNATSGO raster matched A2 by SHA-256. Both runs verified the same T4 content digest for January 1981 through December 2024. A separate check of NOAA's live objects after parity found that both differed from the frozen retrieval (see I11b and I12b in the [inventory](reproducibility.md)). Neither live file entered the calculation.

### Code versions

Both manifests report `climate_indices` 3.3.0, Python 3.14.7, NumPy 2.4.6, native extension 0.1.1 and the same `uv.lock` digest. The two clean source checkouts postdate the `v3.3.0` tag (`e068e6cc`). They already include the Palmer fixes for missing months, partial calibration years and failed cells (`ed25be1b`, `d9d049b2`, `61af4a7d`).

- **A2 to Linux.** Between `ba0f6fa4` and `6f435f92`, the library, Rust kernels and preparation script were unchanged. The only edit inside `run_suite` was a comment. A3 changed checks in the divisional and parity code.
- **Linux to release 3.4.0.** Comparing `6f435f92` with tag `v3.4.0` (`e602020e`) gave identical Python syntax trees after removing docstrings in the Palmer modules, self-calibration, Thornthwaite PET and AWC ingestion. The existing native dispatch helpers and Palmer bindings were unchanged. The Rust Palmer and self-calibration changes were documentation only. The release labels scPDSI experimental. The study drivers and dependency lock changed, so the results describe the pinned checkouts. No grid was computed from the 3.4.0 release.

## Data description

A run writes `palmer.zarr` (Zarr format 3, no consolidated metadata, 7.4 GiB on disk) on the nClimGrid grid, 596 latitudes (north to south) by 1385 longitudes, with 528 monthly steps from January 1981:

| Variables | Dimensions | Units |
| --- | --- | --- |
| `awc` | lat, lon | inches |
| `pet` | time, lat, lon | inches |
| `pdsi`, `phdi`, `pmdi`, `zindex` (from `pdsi()`) | time, lat, lon | none |
| `scpdsi`, `scphdi`, `scpmdi`, `sczindex` (from `scpdsi()`) | time, lat, lon | none |

All are `float32` (computed in `float64`) and NaN off the 469,758 land cells. A failing cell is also NaN in the four outputs of the entry point that failed (here `scpdsi()`). Each carries the record of [`docs/provenance.md`](../../provenance.md), and a `history` attribute saying that it is derived and modified from nClimGrid. In the rerun after A2 the record names each source file by checksum and DOI, and `climate_indices_version` is set; the stores of the first two runs lack both.

[`gridded-palmer-conus-maps.npz`](gridded-palmer-conus-maps.npz) is not part of a run. It holds, from the A2 grid, `lat`, `lon`, July 2012 `pdsi` as stored (596 by 1385, `float32`, NaN off land), `division` (the index of each cell's division in `codes`, `int16`, -1 for none), `codes`, `month`, and the SHA-256 of the run manifest and of the polygons. `extract` writes the same bytes on a rerun.

The manifest holds two SHA-256 digests per variable, over the land cells in grid order, one time step at a time, with one NaN bit pattern: of the computed `float64` values and of the stored `float32` values. As an operator check with no committed script, the stored arrays of the first run and of the rerun were read back: all ten matched their `float32` digests and were NaN off the land cells.

## Results

### Hypotheses

| Row | Result | Observed |
| --- | --- | --- |
| H1 | pass | all ten `float64` digests, the failure counts and the failure list are identical between the first and second run |
| H2 | pass as recorded | 4,698 cells: largest absolute difference 0.0 in all eight outputs; no NaN, finite sign or outcome mismatch. No sampled cell failed. The historical record does not count finite pairs or check differences involving infinities. |
| H3 | pass | 27 failing cells, at the prototype's coordinates (the coordinates are identical at full precision) |

### Second-machine results

**Explained differences under [A7](#amendments).** The [comparison](gridded-palmer-conus-compare.json) checked each store against its own manifest. All ten computed `float64` digests differed across platforms. At stored `float32` precision, PET and AWC matched exactly. Across the eight indices there were 103 differing values, including 24 in the standard family. No absolute difference reached 0.005, well below the A7 threshold of 0.5. Signs and positions of missing values agreed throughout. H1 above concerns repeat runs on the same machine.

Each count below is a cell-month for one output. One step is the distance between adjacent representable `float32` values.

| Output | One step | More than one step | Maximum absolute difference |
| --- | ---: | ---: | ---: |
| PDSI | 3 | 0 | 4.77e-7 |
| PHDI | 1 | 0 | 4.77e-7 |
| PMDI | 10 | 0 | 4.77e-7 |
| Z-Index | 9 | 1 | 1.19e-7 |
| scPDSI | 7 | 0 | 2.38e-7 |
| scPHDI | 7 | 0 | 2.38e-7 |
| scPMDI | 54 | 3 | 2.38e-7 |
| scZ-Index | 7 | 1 | 1.19e-7 |

**Prepared inputs.** Precipitation matched exactly. Before storage, PET differed in 34,228,981 cell-months by at most 1.43e-14 inches and AWC in 222,008 cells by at most 3.20e-14 inches. Of the 103 differing outputs, 54 were at cells with differences in both inputs and 48 at cells with differences in PET alone. All five differences larger than one step were near zero at cells with differing inputs. The sole difference at a cell with identical prepared inputs was one step in scPMDI in June 2008 (2.84e-14). These classifications establish where differences occurred. They do not identify the floating-point operation responsible.

**How to read the [cell record](gridded-palmer-conus-compare-cells.json).** `a` is A2 and `b` is Linux. The record supplements `compare`, which retains only the 20 largest differences per variable. To reproduce it, repeat `cell_differences` with `LARGEST` at least 57 for scPMDI and use all differing rows for each output. Count steps as the larger minus the smaller of the two values that the driver's `_ordered` function gives for the `float32` pair, as `cell_differences` does. `_ordered` returns unsigned integers, so a subtraction the other way wraps. Join each latitude and longitude to the prepared land cell. Flag each input whose `float64` bits differ anywhere in that cell's record, including months other than the output month. Neither historical prepared file contains the array checksums added in A4.

**Failures and parity.** The [Linux failure list](gridded-palmer-conus-failures-machine2.json) and [A2 list](gridded-palmer-conus-failures.json) agree by coordinates and error class. Both have zero standard failures and the same 27 self-calibration convergence failures. The files differ in numeric details in messages and AWC values. In the separate [Linux Rust and Python comparison](gridded-palmer-conus-parity-machine2.json), all 4,698 sampled cells completed on both paths. The largest absolute difference was 5.78e-15 for the standard family and 5.23e-13 across all eight outputs (upper bounds rounded up). Both are below H2's 1e-10 limit. No NaN, sign or outcome mismatch occurred. The historical parity script did not count finite pairs or check infinity mismatches.

### Failing cells

`pdsi()` failed on none of the 469,758 cells. `scpdsi()` raised `ConvergenceError` on 27: on 26 a fitted duration term (`dryc`, 1.002 to 1.050) had magnitude 1 or more, and on 1 the calibration gave invalid dry or wet percentile anchors. Their available water capacity is 2.05 to 5.02 in (median 2.75 in; 5.38 in over the grid). That is an association in one configuration. The convergence-failure map, as 5 degree boxes named by their south-west corner (every other box has no failure):

| Box | Land cells | Failing |
| --- | --- | --- |
| 45° N, 125° W | 8,685 | 25 |
| 35° N, 125° W | 7,086 | 1 |
| 40° N, 75° W | 10,705 | 1 |

### Divisional characterization

469,748 cells fall in a division, 10 in none, and 1 in two (counted in the first, in fixture order). Every division has cells, from 26 to 6,685. All 344 divisions have 504 compared months in all eight series. The failing cells are absent from the `scpdsi()` division means.

Distributions across the 344 divisions:

#### Median absolute difference

| Series | Min | p10 | Median | p90 | Max |
| --- | --- | --- | --- | --- | --- |
| `pdsi()` PDSI | 0.239 | 0.329 | 0.553 | 1.119 | 2.355 |
| `pdsi()` PHDI | 0.222 | 0.365 | 0.689 | 1.333 | 2.676 |
| `pdsi()` PMDI | 0.231 | 0.314 | 0.570 | 1.138 | 2.302 |
| `pdsi()` Z-Index | 0.165 | 0.228 | 0.314 | 0.441 | 0.720 |
| `scpdsi()` PDSI | 0.354 | 0.572 | 0.840 | 1.411 | 2.741 |
| `scpdsi()` PHDI | 0.427 | 0.656 | 0.974 | 1.521 | 2.865 |
| `scpdsi()` PMDI | 0.413 | 0.598 | 0.834 | 1.340 | 2.546 |
| `scpdsi()` Z-Index | 0.167 | 0.252 | 0.373 | 0.611 | 0.774 |

#### Mean difference, grid minus nClimDiv

| Series | Min | p10 | Median | p90 | Max |
| --- | --- | --- | --- | --- | --- |
| `pdsi()` PDSI | -2.479 | -1.131 | -0.268 | 0.477 | 1.269 |
| `pdsi()` PHDI | -2.486 | -1.186 | -0.316 | 0.537 | 1.483 |
| `pdsi()` PMDI | -2.419 | -1.068 | -0.265 | 0.468 | 1.290 |
| `pdsi()` Z-Index | -0.797 | -0.395 | -0.110 | 0.184 | 0.467 |
| `scpdsi()` PDSI | -2.562 | -1.210 | -0.324 | 0.499 | 1.338 |
| `scpdsi()` PHDI | -2.603 | -1.446 | -0.362 | 0.594 | 1.908 |
| `scpdsi()` PMDI | -2.488 | -1.236 | -0.311 | 0.441 | 1.359 |
| `scpdsi()` Z-Index | -0.800 | -0.441 | -0.121 | 0.184 | 0.540 |

#### Share of months within 0.5

| Series | Min | p10 | Median | p90 | Max |
| --- | --- | --- | --- | --- | --- |
| `pdsi()` PDSI | 0.026 | 0.261 | 0.470 | 0.666 | 0.760 |
| `pdsi()` PHDI | 0.006 | 0.165 | 0.381 | 0.641 | 0.819 |
| `pdsi()` PMDI | 0.004 | 0.192 | 0.446 | 0.706 | 0.887 |
| `pdsi()` Z-Index | 0.286 | 0.566 | 0.708 | 0.820 | 0.911 |
| `scpdsi()` PDSI | 0.069 | 0.175 | 0.305 | 0.447 | 0.603 |
| `scpdsi()` PHDI | 0.042 | 0.127 | 0.260 | 0.391 | 0.554 |
| `scpdsi()` PMDI | 0.052 | 0.169 | 0.306 | 0.423 | 0.575 |
| `scpdsi()` Z-Index | 0.339 | 0.421 | 0.640 | 0.808 | 0.956 |

#### Pearson r

| Series | Min | p10 | Median | p90 | Max |
| --- | --- | --- | --- | --- | --- |
| `pdsi()` PDSI | 0.885 | 0.923 | 0.950 | 0.969 | 0.983 |
| `pdsi()` PHDI | 0.907 | 0.949 | 0.968 | 0.981 | 0.990 |
| `pdsi()` PMDI | 0.923 | 0.956 | 0.975 | 0.986 | 0.992 |
| `pdsi()` Z-Index | 0.917 | 0.960 | 0.978 | 0.986 | 0.993 |
| `scpdsi()` PDSI | 0.679 | 0.827 | 0.893 | 0.951 | 0.978 |
| `scpdsi()` PHDI | 0.675 | 0.763 | 0.858 | 0.944 | 0.986 |
| `scpdsi()` PMDI | 0.771 | 0.854 | 0.913 | 0.962 | 0.988 |
| `scpdsi()` Z-Index | 0.919 | 0.961 | 0.977 | 0.986 | 0.993 |

The two series differ in soil constants, Calibration Period, start of record (1981 against 1895), climate inputs, and order of operations (cells computed, then averaged). This study does not separate those causes; REFIMPL-32 ([#1634](https://github.com/monocongo/climate_indices/issues/1634)) is to vary the Calibration Period, the soil constant and the start of record one at a time. The differences are entries G37-DIV (`pdsi()`) and G37-SC (`scpdsi()`) of the [discrepancy ledger](discrepancy-ledger.md).

**Clarification, 2026-12-24.** The PET formulation differs too, so "as nClimDiv uses" under [Fixed choices](#fixed-choices) holds for the method's name only. NCEI's public `pdi.f` (lines 294-315) reads its heat-index constants from a file and uses a separate sine form at or above 80 °F. The library's `eto_thornthwaite` takes the heat index from the mean monthly temperatures of the record it is given and has no separate hot form. The day-length terms also differ. This study did not compare the two PETs or the two sets of climate inputs.

**Follow-up, 2026-12-24: the calibration period (post hoc).** On NCEI's divisional inputs, changing only the calibration period to 1981-2024 gives the mean difference of the grid in each division (r = 0.996, slope 1.00; the median absolute mean difference is 0.48 for the grid and 0.04 after subtracting this effect). The median of the median absolute differences is 0.37 from calibration alone, against 0.55 for the grid, so the other factors remain unseparated. See [section 4.5 of the matched-input report](palmer-matched-inputs.md#45-the-calibration-period-alone).

### Exploratory: the largest divisional differences

Chosen after seeing the results, and not explained by any test here. The five divisions with the largest `pdsi()` PDSI median absolute difference are also the five largest for `scpdsi()`:

| Division | Name | Cells | Median absolute difference | Mean difference | Pearson r |
| --- | --- | --- | --- | --- | --- |
| 3907 | South Dakota, East Central | 1,512 | 2.36 | -2.14 | 0.942 |
| 3906 | South Dakota, Central | 1,732 | 2.21 | -2.48 | 0.896 |
| 3209 | North Dakota, Southeast | 1,298 | 2.10 | -2.13 | 0.902 |
| 3903 | South Dakota, Northeast | 1,323 | 2.05 | -1.93 | 0.919 |
| 2502 | Nebraska, North Central | 3,085 | 2.03 | -1.84 | 0.916 |

## Archiving and redistribution

**Decision (maintainer, 2026-12-04):** archive the recipe and the checksums, not the dataset, and mint no DOI. The grid is not committed. The committed records hold digests, statistics, quantiles of the soil constant and the 27 failing cells with theirs.

Terms of the inputs, should the dataset be deposited later. This is not legal advice.

- **nClimGrid-Monthly.** [`nclimgrid-acquisition-and-redistribution.md`](../nclimgrid-acquisition-and-redistribution.md) records NOAA's terms: open data, no implied endorsement, and a modified dataset must not be presented as original NOAA data. Cite Vose et al. (2014), NOAA Monthly U.S. Climate Gridded Dataset (NClimGrid), Version 1, `prcp` and `tavg`, 1981 to 2024, DOI 10.7289/V5SX6B56, accessed 2026-11-12.
- **Soil.** Boiko, Kagone and Senay (U.S. Geological Survey, 2021), "Soil properties dataset in the United States", <https://doi.org/10.5066/P9TI3IS8>. Checked on 2026-12-04: the DataCite record lists no rights; the ScienceBase item page refused an automated fetch (HTTP 403) and was not read. The metadata file in the download (`awc_metadata.xml`) gives access constraints "None. Please see 'Distribution Info' for details." and use constraints "None. Users are advised to read the dataset's metadata thoroughly to understand appropriate use and data limitations." USGS's [copyright policy](https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits) says "USGS-authored or produced data and information are considered to be in the U.S. Public Domain" and asks for credit. Read the item page before any deposit.
- **Division polygons** and the nClimDiv fixture are used for the comparison only; the polygons are not redistributed here.

## Limits

- The two platforms cover macOS arm64 and Linux x86-64. The stored grids resolve differences only at `float32` precision. The `float64` digests establish inequality but cannot locate or measure those differences.
- Thornthwaite PET, one soil source with a 100 cm column, and a 1981 to 2024 Calibration Period. No variation was run.
- The recursion starts in January 1981, so the first months carry the initial state.
- The polygons' NAD 83 coordinates are used without reprojection.
- This is a demonstration of scale. It is not a validated product and is not updated.
- The figures are drawn for `pdsi()` only, from the committed extract and divisional record ([A6](#amendments)), by the pipeline of REFIMPL-40 ([#1642](https://github.com/monocongo/climate_indices/issues/1642)). The scPDSI panels of the specification are not drawn; its results stay in the tables above.

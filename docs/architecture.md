# Technical Architecture

## Executive Summary

The **climate_indices** library implements a **layered library architecture** optimized for scientific computing on climate data. The architecture separates concerns across five distinct layers: CLI interfaces for batch processing, dual public APIs (legacy numpy + modern xarray), core computation logic, mathematical/statistical algorithms, and infrastructure services.

### Architectural Highlights
- **Dual API Design**: Maintains backward-compatible numpy API while providing modern xarray/Dask integration
- **Layered Separation**: Clean boundaries between user interfaces, computation, and infrastructure
- **Parallelization Strategy**: Shared-memory multiprocessing for the CLI's SPI, SPEI, PNP, PET, and Palmer indices; Dask for the xarray API and the CLI indices that call it
- **Exception Hierarchy**: Structured error handling with context-rich exceptions
- **Test Architecture**: Comprehensive fixture-based testing with property-based validation

### Design Principles
1. **Scientific Correctness**: Implementations strictly follow peer-reviewed methodologies
2. **Backward Compatibility**: Legacy numpy API remains stable across minor versions
3. **Performance**: Optimized for gridded datasets with 10⁶+ cells
4. **Type Safety**: Package-wide ty checking and required annotations, configured in `pyproject.toml`
5. **Observability**: Structured logging with performance metrics

## Technology Stack

### Core Dependencies
| Dependency | Version | Purpose |
|------------|---------|---------|
| **Python** | 3.11-3.15 | Language runtime |
| **scipy** | >=1.15.3 | Statistical distributions, numerical optimization |
| **xarray** | >=2025.8.0 | Labeled multi-dimensional arrays, CF metadata |
| **dask** | >=2025.7.0 | Parallel computation, lazy evaluation |
| **h5netcdf** | >=1.8.0 | NetCDF file I/O backend |
| **h5py** | >=3.11.0 | HDF5 library for h5netcdf (Python 3.11-3.14) |
| **netCDF4** | >=1.7.6 | NetCDF file I/O backend on Python 3.15, where h5py has no wheels yet |
| **cftime** | >=1.6.4 | Calendar-aware datetime handling |
| **structlog** | >=24.1.0 | Structured logging with context |

### Development Dependencies
| Tool | Purpose |
|------|---------|
| **pytest** | Test runner with fixtures and parametrization |
| **hypothesis** | Property-based testing for invariants |
| **pytest-benchmark** | Performance regression testing |
| **pytest-cov** | Code coverage reporting |
| **ty** | Static type checking |
| **ruff** | Linting and code formatting |
| **sphinx** | Documentation generation |

### Build and Deployment
- **Build Backend**: Hatchling (PEP 517 compliant); the optional Rust extension is built with maturin (see [Optional Rust Backend](#optional-rust-backend)). The `hatch_build.py` build hook embeds the source commit in the sdist and the wheel, and the release workflow runs it as a script before the maturin builds ([Dataset provenance](provenance.md#software-identity))
- **Package Manager**: uv (modern resolver, lockfile support)
- **CI/CD**: GitHub Actions (3 workflows: unit tests, releases, benchmarks)
- **Container**: Docker with Python 3.14-slim base image
- **Documentation**: Sphinx with ReadTheDocs hosting

## Layered Architecture Pattern

```
┌────────────────────────────────────────────────────────────────────┐
│                         CLI Layer                                  │
├────────────────────────────────────────────────────────────────────┤
│  __main__.py          │  Full-featured CLI (all indices)          │
├────────────────────────────────────────────────────────────────────┤
│                      Public API Layer                              │
├────────────────────────────────────────────────────────────────────┤
│  typed_public_api.py  │  Typed overloads, xarray wrappers        │
│  xarray_adapter.py    │  CF-compliant xarray interface           │
│  validation.py        │  Shared input validation facade          │
│  drought/indices.py    │  Legacy numpy API (backward compat)       │
├────────────────────────────────────────────────────────────────────┤
│                    Computation Layer                               │
├────────────────────────────────────────────────────────────────────┤
│  compute.py           │  Core algorithms (scaling, fitting, PDF) │
│  drought/palmer.py     │  Palmer drought indices implementation    │
├────────────────────────────────────────────────────────────────────┤
│                 Math/Statistics Layer                              │
├────────────────────────────────────────────────────────────────────┤
│  drought/eto.py        │  PET: Thornthwaite, Hargreaves methods   │
│  lmoments.py          │  L-moments for distribution fitting       │
├────────────────────────────────────────────────────────────────────┤
│                  Infrastructure Layer                              │
├────────────────────────────────────────────────────────────────────┤
│  utils.py             │  Utilities, calendar conversions         │
│  logging_config.py    │  Structured logging setup                │
│  exceptions.py        │  Exception hierarchy with context        │
│  performance.py       │  Performance metrics tracking            │
│  provenance.py        │  Output provenance records               │
└────────────────────────────────────────────────────────────────────┘
```

### Drought namespace

`climate_indices.drought` owns the drought, Palmer, and PET implementations.
Its facade lazily resolves the same `typed_public_api` objects that the package root exports.
It also exports the same `HumidityInputs` and `RadiationInputs` classes.
The lazy `__getattr__` avoids initialization cycles with the adapters.
Generic `standardized_index` and `fit_diagnostics` functions and shared PET implementations remain here for now.
KBDI stays in `fire`; EDI stays in `flood`.

Four of the five old public module paths are warning-emitting `sys.modules` identity aliases until removal in 4.0.0.
They preserve monkeypatch behavior and old public-module pickle lookups during the deprecation period.
The fifth, `self_calibration`, was removed with the module it named (#1765).
The four old private `_palmer_*` paths have no aliases.
See [ADR-0027](adr/0027-drought-namespace-and-module-migration.md) for the complete module table.
Unless stated otherwise, the short module names `indices`, `palmer`, `eto`, and `pm_eto` below refer to `drought` modules.

### Shared domain vocabulary

`vocabulary.py` defines `Distribution`, `Periodicity`, `OutputScale`,
`ZeroHandling`, and `Aggregation`, their validation tables, and shared choice
validators. It imports only the standard library and `exceptions.py`.
`compute.py` and `indices.py` import these definitions without a reverse
import from the computation layer into the public API.

New code imports the types from `climate_indices.vocabulary`.
Existing paths, including `indices.Distribution` and `compute.Periodicity`,
remain available as re-exports of the same objects.
The enums retain their original `__module__` values for pickle and autodoc
compatibility. `validate_output_scale` also retains its documented module path.

### Layer Responsibilities

#### 1. CLI Layer
**Purpose**: Command-line interfaces for batch processing NetCDF datasets.

**Modules**:
- **`__main__.py`**: Full-featured CLI supporting SPI, SPEI, PET, Palmer, and PNP indices
  - Multiprocessing pool for gridded data parallelization
  - NetCDF dimension validation through the validation facade, and coordinate
    conversion
  - Shared memory arrays for worker processes
  - Dataset layout detection (grid, divisions, timeseries)

**Entry Points** (`pyproject.toml`):
```toml
[project.scripts]
climate_indices = "climate_indices.__main__:main"
process_climate_indices = "climate_indices.__main__:main"
```

#### 2. Public API Layer
**Purpose**: User-facing interfaces for programmatic access.

**Modules**:
- **`typed_public_api.py`**: Modern xarray API with statically typed overloads
  - Type-safe wrappers for SPI and SPEI
  - Enforces keyword-only arguments
  - Fully annotated signatures, required by Ruff's `ANN` rules

- **`xarray_adapter.py`**: CF-compliant xarray interface
  - Coordinate validation and alignment
  - CF metadata preservation and generation
  - Dask array support with chunking validation
  - PET computation (Thornthwaite, Hargreaves)

- **`validation.py`**: Public validation facade shared by the CLI, the xarray
  and fire adapters
  - Input type detection (`DataArray`, `ndarray`; `Dataset` is rejected with a
    select-a-variable hint)
  - Dataset-layout classification (grid, divisions, timeseries) and the
    dimension orders each layout accepts
  - Time-dimension, monotonicity, and Dask single-chunk validation

- **`drought/indices.py`**: Legacy numpy API
  - Backward-compatible function signatures
  - Direct numpy array inputs/outputs
  - Re-exports the Distribution enum (`Distribution.gamma`, `Distribution.pearson`)
  - SPI, SPEI, PNP, PET computation

**API Design Decision**: The dual API approach allows:
- **Legacy users**: Continue using numpy arrays without migration
- **Modern users**: Leverage xarray's labeled dimensions, CF metadata, and Dask parallelization
- **Migration path**: xarray API uses numpy implementation internally

#### 3. Computation Layer
**Purpose**: Core mathematical algorithms for climate index calculation.

**Modules**:
- **`compute.py`**: Core computation functions
  - `prepare_scaled()`: Shared flatten/clip/roll-sum/reshape preparation for the fitting-based indices
  - `is_all_missing()`, `reshape_time_major()`, `unfold_time_major()`: single owner of all-missing detection and the time-major block round trip
  - `fit_and_standardize()`: Shared parameter normalization, gamma/Pearson dispatch, and Pearson→gamma fall-back seam for SPI and SPEI
  - `gamma_parameters()`, `pearson_parameters()`: Distribution fitting
  - `transform_fitted_gamma()`, `transform_fitted_pearson()`: CDF transformation
  - `sum_to_scale()`: Optimized sliding window summation
  - Re-exports the `Periodicity` enum: `monthly` (12 steps/year), `daily` (366 steps/year), and `hourly` (8784 steps/year), with a `period_length` property and a `unit()` method

- **`drought/palmer.py`**: Palmer Drought Index family
  - PDSI (Palmer Drought Severity Index)
  - PHDI (Palmer Hydrological Drought Index)
  - PMDI (Palmer Modified Drought Index)
  - ZINDEX (Palmer Z-Index)
  - scPDSI (Self-calibrated Palmer Drought Severity Index), available through the NumPy `palmer.scpdsi()` API. It is [experimental](algorithm_refs/palmer.md).

**Key Algorithms**:
1. **SPI/SPEI Computation**:
   ```
   Input: precip (or P-PET)
   ↓
   Scale to an N-step window (sum_to_scale)
   ↓
   Fit distribution (gamma or Pearson Type III) per calendar month/day
   ↓
   Transform to standard normal via CDF (scipy.stats)
   ↓
   Output: SPI/SPEI values
   ```

2. **Distribution Fitting Strategy**:
   - **Gamma**: Thom's (1958) closed-form approximation to the maximum-likelihood estimate (α, β parameters)
   - **Pearson Type III**: L-moments (location, scale, skew parameters)
   - **Calibration period**: Default 30+ years, user-configurable
   - **Handling zeros**: Probability of zero tracked separately
   - **Fall-back policy**: SPI falls back from a failed Pearson Type III fit, or one that
     loses most of the input's valid values, to gamma; SPEI propagates the failure.
     `compute.fit_and_standardize()` takes this as `fallback_to_gamma`, so the divergence
     is a parameter of one seam rather than a copy of the fit/dispatch branch in each
     index function.

#### 4. Math/Statistics Layer
**Purpose**: Low-level mathematical and statistical functions.

**Modules**:
- **`drought/eto.py`**: Potential Evapotranspiration methods
  - **Thornthwaite (1948)**: Monthly PET from temperature and latitude
    - Heat index computation
    - Day length adjustment based on latitude
  - **Hargreaves (1985)**: Daily PET from temperature range and solar radiation
    - Requires tmin, tmax, and latitude
    - Extraterrestrial radiation calculation

- **`lmoments.py`**: L-moments for robust distribution fitting
  - Implements Hosking (1990) L-moments algorithm
  - Used for Pearson Type III parameter estimation
  - More robust than conventional moments for skewed distributions

**Design Note**: This layer has no dependencies on upper layers and could be extracted as standalone utilities.

#### 5. Infrastructure Layer
**Purpose**: Cross-cutting concerns (utilities, logging, error handling).

**Modules**:
- **`exceptions.py`**: Exception hierarchy
  - Base: `ClimateIndicesError` (catch-all for library errors)
  - Computation: `DistributionFittingError`, `InsufficientDataError`, `PearsonFittingError`
  - Validation: `DimensionMismatchError`, `CoordinateValidationError`, `InputTypeError`, `InvalidArgumentError`
  - Warnings: `MissingDataWarning`, `ShortCalibrationWarning`, `GoodnessOfFitWarning`, `InputAlignmentWarning`
  - All exceptions carry context attributes (e.g., `distribution_name`, `input_shape`, `parameters`)

- **`logging_config.py`**: Structured logging configuration
  - `configure_logging()`: Sets up structlog on the root logger, writing to standard error
  - `log_format="console"` (default): Human-readable colored output
  - `log_format="json"`: One JSON object per line for log aggregators
  - Context binding for tracing

- **`utils.py`**: Utility functions
  - Calendar conversions: `transform_to_366day()`, `transform_to_gregorian()`
  - Calendar planning: `DailyCalendarPlan`
  - Data validation: `is_data_valid()`
  - Array reshaping: `reshape_to_2d()`, `reshape_to_divs_years_months()`
  - Periodicity utilities: `gregorian_length_as_366day()`

- **`performance.py`**: Memory metrics
  - `get_process_memory_mb()`: current process memory usage
  - `check_large_array_memory()`: returns memory metrics when arrays exceed the 1 GB threshold

- **`provenance.py`**: Output provenance (see [Dataset provenance](provenance.md))
  - Builds the strict-JSON `climate_indices_provenance` record and the searchable
    `climate_indices_git_commit` attribute; `build_output_attrs()` in `xarray_adapter.py`
    attaches them, so every adapter and the CLI share one path
  - Describes inputs from attributes, encodings, and in-memory indexes only; it never
    reads data, and the numerical kernels never import it
  - `software_identity()`: the version and source commit, resolved once per process
  - `with_source()`: caller-supplied source identifiers for an input

## Optional Rust Backend

Numerical kernels are being migrated to Rust as an internal acceleration
backend. The public Python API is the compatibility and citation contract:
users import and call `climate_indices` exactly as before, and nothing in the
public signatures or results depends on whether the backend is installed.

```
Cargo.toml                       # Cargo workspace
crates/climate-indices/          # pure Rust numerical kernels, published as `climate-indices`
crates/climate-py/               # PyO3/NumPy bindings -> climate_indices._native
src/climate_indices/_native.pyi  # type stub for the extension
```

- **`climate-indices`** is pure numerical Rust. It has no PyO3, NumPy bindings,
  Python exceptions, or CPython assumptions, receives already-validated
  numbers, and returns numbers. It publishes to crates.io on its own `0.x`
  track, independent of the Python distribution's version
  ([ADR-0021](adr/0021-climate-indices-crate-identity.md)). The reserved
  `0.0.0` release contains no algorithms; the first real release supersedes it.
- **`climate-py`** is the only crate that knows about Python. It converts
  arrays and errors at the boundary and holds no climate algorithm. It stays
  `publish = false`, inherited from the workspace, and reaches a user only as
  the wheel `climate_indices._native`.
- **Dispatch** has one seam. `climate_indices._native_backend` is the only
  module that imports `climate_indices._native`, inside `try`/`except
  ImportError`; without the extension every computation runs in pure Python.
  It owns the kernel-presence check, the plain, aligned float64 and
  reporting-policy gate, and the translation of the extension's errors. The
  module that owns each computation (`compute`, `eto`, `pm_eto`, `palmer`,
  `fire._native`, `flood._native`, `compound._bootstrap`, `runs`) keeps its eligibility rule and its
  marshalling, and copies the extension into its own `_native` attribute,
  the family's switch. A runtime error raised by the extension propagates
  and is never silently retried in Python.
- **Reference implementation**: the Python implementations stay alive and
  directly testable. They are the oracle for Rust parity tests until a separate,
  explicit decision retires them.

**Ported kernels.** The gamma fit and transform behind SPI were the first port,
followed by EDDI's empirical ranking and inverse normal, the distribution fits
SPEI adds, Pearson Type III (also used by SPI and the standardized index), the
log-logistic (generalized logistic, GLO), the beta fit and CDF, the PNP and PCI numerical blocks, the
fire-weather recurrences, CFFWIS behavior indices and overwinter Drought Code,
the flood family, the empirical distribution's plotting positions, the Palmer
family's water balance, Z-index, and spell recursions, Run Theory identification
and per-run metrics, compound bootstrap resample metrics, gamma goodness-of-fit
D statistics, and trailing Timescale sums and means.
Fosberg FFWI, HDW, and Haines remain in Python.
The gamma and distribution-fit kernels
replace the
numerical blocks inside `compute.py` functions; the EDDI, PNP, and PCI kernels
replace the blocks inside the `indices.py` functions that own them, so the
validation, calibration-period resolution, data-quality and goodness-of-fit
warnings, the Pearson-to-gamma fallback, logging, zero placement, support-limit
masks, and output scaling around them still run in Python, and every caller of
those functions (SPI, SPEI and the standardized index, `fit_diagnostics`, the
xarray adapter) uses them:

| Python seam | Rust kernel (`climate-indices`) |
|---|---|
| eligible trailing-window sums in `compute.sum_to_scale` | `aggregation::trailing_sum` (`trailing_mean` is also public Rust) |
| Thom closed-form block of `compute.gamma_parameters` | `gamma::gamma_parameters` |
| `scipy.stats.gamma.cdf` and zero-mass mixing in `compute.transform_fitted_gamma` | `gamma::gamma_probabilities` |
| sorted CDFs and KS D statistics in `compute._check_goodness_of_fit` for a single gamma series | `gamma::gamma_ks_statistics` |
| `scipy.stats.norm.ppf` in `_distributions._scale.to_output_scale` (gamma, beta, Pearson III, log-logistic, GEV) | `special::norm_ppf` |
| the year loop of `eto.eto_thornthwaite` | `eto::thornthwaite` |
| the day loop of `eto.eto_hargreaves` | `eto::hargreaves` |
| FAO-56 Eq 6 in `pm_eto.pm_eto` | `pm_eto::pm_eto` |
| the intermediate chain of `pm_eto.penman_monteith_eto` | `pm_eto::penman_monteith_eto` |
| sample L-moments and the Pearson Type III fit of `compute.pearson_parameters` (`lmoments.fit`, `fit_spatial`) | `lmoments::sample_lmoments`, `pearson::pearson_parameters` |
| `scipy.stats.pearson3.cdf` in `_distributions/pearson.py` (`transform`, and `cdf`, which SPAI's Pearson Type III also scores through) | `pearson::pearson_cdf_block` |
| sorted CDFs and KS D statistics in `compute._check_goodness_of_fit` for a single Pearson III series | `pearson::pearson_ks_statistics` |
| GLO fit of `compute.loglogistic_parameters` (`lmoments.fit_glo`, `fit_glo_spatial`) | `loglogistic::loglogistic_parameters` |
| GLO probability step of `_distributions/loglogistic.py` (`transform`, `cdf`) | `loglogistic::loglogistic_cdf_block` |
| method-of-moments fit of `_distributions/beta.py` (`fit_parameters`, which `compute.beta_parameters` delegates to) | `beta::beta_parameters` |
| `scipy.stats.beta.cdf` in `_distributions/beta.py` (`transform`, `cdf`) | `beta::beta_cdf_block` |
| GEV fit of `compute.gev_parameters` (`lmoments.fit_gev`, `fit_gev_spatial`, via `_distributions/gev.py`) | `gev::gev_parameters` |
| rank count and Tukey plotting position in the per-period loop of `indices.eddi` | `eddi::tukey_probabilities` |
| `indices._hastings_inverse_normal` | `eddi::hastings_inverse_normal` |
| rank count and SEI plotting position in `_distributions.empirical.rank` | `empirical::plotting_positions_in_place` |
| calibration normals and ratios in `indices.percentage_of_normal` | `pnp::pnp_normals`, `pnp::pnp_percentages` |
| monthly reduction and ratio in `indices.pci` | `pci::pci` |
| threshold scan and per-run metrics in `runs._identify_runs` | `runs::identify_runs` |
| paired and independence-null metrics in `compound._bootstrap._resample` | `compound::resample_metrics` |

**Timescale Aggregation (#1485).** `aggregation::trailing_sum` and `trailing_mean`
accept borrowed `(steps, cells)` views and retain the shape.
Each window starts independently, so missing values, infinities, overflow, and cancellation cannot contaminate later windows.
Multiple cells use oldest-to-newest addition; a singleton cell uses NumPy's pairwise grouping.
The work remains O(steps × cells × Timescale), without the Python path's padded
concatenation; the binding copies the input once.

`compute.sum_to_scale` dispatches plain, aligned float64 C-contiguous Spatial Blocks under the shared reporting-policy gate.
A one-dimensional series retains `np.convolve` at every Timescale.
Its summation order differs from the singleton Spatial Block reduction and can depend on BLAS, and the kernel was slower than `np.convolve` at every measured length, so the series dispatch was removed.
Non-C-contiguous blocks retain Python: the rule is conservative, and dispatch would first copy them to C order.
Invalid or overlong windows, empty records, other dtypes, and direct two-dimensional inputs retain their existing Python behavior.
Mask normalization precedes dispatch; `scale == 1` still returns the original input.
`compute.prepare_scaled` retains its mean division and never calls `trailing_mean`.
The binding copies input storage before releasing the GIL, as the other native bindings do.
See [the measured time and memory results](https://github.com/monocongo/climate_indices/blob/main/benchmarks/README.md#timescale-aggregation-port-1485).

The compound bootstrap kernel accepts Boolean occurrences and Python-generated int64 year indices.
Python retains support selection, random generators, point estimates, quantiles, p-values, quality flags, and warnings.
The dispatch evaluates at most 256 resamples per native call to limit index-array memory.
It calls `_year_indices` separately for each resample and channel, in the original order.
It does not batch random draws or change either generator's stream.
Targeted tests require exact results, including NaN positions, across batch boundaries and when a block spans the entire support.

**Beta (#1432).** `_distributions/beta.py` dispatches its method-of-moments fit
(`fit_parameters`, which `compute.beta_parameters` delegates to) to
`beta::beta_parameters` and its CDF (`cdf`, and `transform` through it) to
`beta::beta_cdf_block`, as `_distributions/loglogistic.py` does for GLO. This reaches
`standardized_index(..., Distribution.beta)` and its callers, including
`energy.srepi` and `energy.standardized_demand_index`. The mixing of the zero and one
boundary masses (`_mixture`), the support check, the logging and the clip at +-3.09
stay in Python; the inverse normal uses `special::norm_ppf`, as it does for the gamma, Pearson Type III,
GLO and GEV transforms (#1833).

The fit reproduces the NumPy method of moments over the strict interior (0, 1), by
explicit counts, including the order of the column sums: a single column is summed
pairwise as NumPy does and a wider block row by row. For a C-ordered block both paths
return bit-identical shapes and masses on every edge column in
`tests/test_native_parity_beta.py` (all 0, all 1, all missing, one interior value, a
constant, a value one ulp inside a boundary, a value in the rounding band outside [0, 1],
-0.0). A block that is not C-contiguous keeps the NumPy fit. A different reduction order
can change whether a constant column has a valid fit.

SciPy evaluates the beta CDF with Boost Math's `ibeta`, and the crate evaluates it with
its Cephes `incbet` port (`special/beta.rs`), which the Pearson Type III shape and the
censored GLO fit already use ([ADR-0017](adr/0017-rust-core-acceleration-backend.md#decision),
decision 7, amended by #1432). Two measured differences decide how that port is
dispatched, and `NUMERICS.md` (`Beta CDF`) records the measurements:

- **Continued-fraction length.** Cephes stops its continued fraction after 300 terms.
  With x near 1 the terms it needs grow as the second shape shrinks and the first grows:
  343 at (100, 0.05), 723 at (1000, 0.05), 2,092 at (1000, 0.01). At 300 terms the CDF is
  off by up to 9e-10 (4.5e-9 after the inverse normal) for a from 300 to 500 and b from
  0.05 to 0.07, where the pair #1432 reported (a = 397.2, b = 0.05, x = 0.99987) is 2.6e-10
  off, and at 1,000 terms by up to 1.5e-5 at b = 1e-3. The crate runs up to 5,000 terms, a
  factor of 6.9 over the largest count in the probe for shapes in the dispatched range.
- **Shape range.** The prefactor's arithmetic error grows with the shape: 3.0e-9 after the
  inverse normal for shapes in (1e4, 1e5], and 2.2e-8 in (3e5, 1e6]. Below 0.05 the probe
  grids stop. A quantile scan finds nothing outside the contract down to a shape of 1e-3,
  but the term need passes the limit near there (6,549 at (1000, 1e-3)) and the CDF is
  9.4e-8 off at (1000, 1e-4). `_distributions/beta.py` therefore sends a block with a
  shape above `NATIVE_SHAPE_LIMIT` (1,000) or below `NATIVE_SHAPE_FLOOR` (0.05), zero and
  negative included, to SciPy, rows `beta_shape_above_limit` and `beta_shape_below_floor` under
  `Dispatch routing`. The method of moments gives a shape above the limit only for a very
  narrow series (a calendar step whose variance is below about 1/1,000 of
  `mean * (1 - mean)`).

With both shapes from 0.05 to 1,000 no point on any probe grid leaves the contract: the
largest difference is 1.8e-12 in the CDF and 3.7e-11 after the inverse normal and the clip,
under SciPy 1.17.1 and 1.18.1, so no tolerance exception is needed.

Small differences between the kernel and SciPy can change a finite normal score to an
infinity. This matters when the caller does not clip the scores, as in `transform_fitted_beta`.
For normal scores, the transform recomputes the continuous CDF with SciPy where the mixed
probability is at or below 0.01 or at or above 0.99. This keeps the native CDF for central
probabilities and preserves SciPy's behavior in both tails.

The port adds the beta kernels to the Rust crate. The benchmark includes a 4,096-cell
block where Rust is faster and a case near the shape limits where SciPy is faster.
See `Beta port (#1432)` in `benchmarks/README.md` for the measurements and their limits.

The PET entry points follow the same dispatch rule as the gamma kernels. The
public FAO-56 helper functions stay Python callables; `pm_eto.penman_monteith_eto`
resolves the humidity and radiation pathways, and checks the wind measurement
height and the `rh_min`-without-`rh_max` case, before the kernel is reached, so
the Python and Rust paths raise the same error in the same order. `eto` also
keeps a Thornthwaite block with an all-NaN month column in Python, since only the
Python path reports `np.nanmean`'s empty-slice warning. Each kernel copies every
operand it reads before it releases the GIL, so the native route holds the caller's
arrays, flattened real-array inputs, and those copies: a bounded multiple of the
request. Penman-Monteith passes constants as scalars, caches station/astronomy
terms on exact input bits, and evaluates Eq 6 without intermediate arrays.
Thornthwaite/Hargreaves still pass constant latitudes as zero-stride views, and
Hargreaves reports the bytes it copies beside the arrays it is handed, so the
logged memory model covers the route the dispatch selected. Their measured effect on
three representative inputs is in `benchmarks/README.md`; RUST-011 owns whether
each kernel is worth its conversion overhead.

EDDI is non-parametric, so no SciPy special function is ported for it: its
probabilities are a count of the period's climatology values strictly below each
value, converted by the Tukey plotting position. The chunking Python applies
across cells (`_EDDI_RANK_COMPARISON_ELEMENT_BUDGET`) only bounds an intermediate
under the Python path; the Rust kernel walks every column in one pass, which
cannot change a count. The calibration-period resolution, the leading-scale-pad
mask, and the unfolding to the caller's layout stay in Python, as they did.

The empirical distribution has no fit: `k` counts the Calibration Period values
at or below each value (maximum-tie rank). `empirical::plotting_positions_in_place`
sorts each non-missing calibration column once and uses binary searches for
`p = (1 + k) / (n + 2)`. Signed zeros compare equal, infinities rank normally,
and a column with fewer than ten valid calibration values produces NaN.
The binding applies Cephes `ndtri` to the owned result in place for normal output.
Python retains bounded scaling, calendar preparation, broadcasting, and clipping.
An older extension without `empirical_transform` keeps the Python implementation.

The empirical native route has a different peak-memory bound from the Python
reference's one input-sized float64 work array. For contiguous prepared inputs,
let `V` be the values' bytes, `C` the calibration sample's bytes, and `Y` its years.
Beyond caller-owned inputs, the binding needs `V + C + 8Y` bytes: a values copy
that doubles as the result, a calibration copy, and one reusable sorted column.
It copies before releasing the GIL to prevent concurrent mutation of caller-owned
storage, and it copies into standard layout, so a Fortran-ordered or strided
input still returns a C-ordered array. The kernel ranks each value of the owned
copy in place and applies `ndtri` in place for normal output, so the separate
values-sized result allocation is gone. Bounded scaling allocates no second
result. Non-contiguous folding can also copy up to `V + C` bytes before the
binding runs.
The measured peak RSS increase for the 47-million-value case was 503 MB with a
20-year calibration sample and 755 MB with a 60-year one, both within 50 KiB of
that bound. The same blocks rose 881 MB and 1132 MB while the kernel allocated
its own result. The Python reference rose by 469 MB and 485 MB on the same
blocks. These measurements cover `empirical.rank`, not the full index pipeline,
where a later clipped copy can set the process peak; see `benchmarks/README.md`
for the command, the timings, and the complete-call rows.

The special functions are line-by-line ports of the Cephes `igam`, `ndtri`,
`ndtr`, and `lgam` that SciPy 1.17 evaluates, since a generic implementation
would not hold the parity contract in the transformed tails. The L-moment fits
route to Rust only for a block whose values are all NaN or at most `1e100` in
magnitude: an infinity (or an overflowing weighted sum) makes the L-moments NaN,
which the single-series Python fit returns as NaN parameters but the cell-axis
fit marks invalid, so those blocks keep the Python fit. The `climate_indices.lmoments`
log records that the single-series fits write per failed step (an `ERROR` for
invalid L-moments, and a `WARNING` for a step with fewer than four non-NaN
values) are not written by the Rust fit, as they are not by the cell-axis fit;
the failed-fit count and the high-failure-rate warning are unchanged, and a
failure rate at or below that warning's threshold logs one
`distribution_fitting_failures` `WARNING` with the counts on every backend. SciPy's
last-bit results depend on whether its build fuses multiply-adds (aarch64 builds
do, x86-64 wheels do not), and the Pearson fit's `exp(gammaln(a) - gammaln(a + 0.5))`
amplifies one ulp by up to `1e11` for a near-symmetric sample, so the ported
`lgam` and polynomial helpers fuse on aarch64 and only there (`special::mul_add`).
The fire-weather recurrences are the one port that does not replace a block
inside a Python function: each replaces a recurrence's whole day loop, so the
Rust side owns the time axis while Python keeps the calendar, the validation,
and the error surface around it:

| Python seam | Rust kernel (`climate-indices`) |
|---|---|
| `fire.ffmc` recurrence | `fire::ffmc` over `recurrence::run` |
| `fire.duff_moisture_code` recurrence | `fire::dmc` over `recurrence::run` |
| `fire.drought_code` recurrence | `fire::dc` over `recurrence::run` |
| `fire.kbdi` recurrence | `fire::kbdi` over `recurrence::run` |
| `fire._initial_spread_index` | `fire::initial_spread_index` |
| `fire._buildup_index` | `fire::buildup_index` |
| `fire._cffwis_fwi` | `fire::fwi` |
| `fire._daily_severity_rating` | `fire::daily_severity_rating` |
| `fire.overwinter_drought_code` (`evaluate()`) | `fire::overwinter_dc` |

`recurrence::run` ports the shared day loop in `climate_indices._recurrence`:
the ADR-0007 missing-day policy, the ADR-0010 seasonal carry mask, the spin-up
offset, and the recorded-history NaNs are identical in both.
`climate_indices.fire._native` builds each code's kernel from the same
`_CodeInputs` its Python step reads, so the two paths cannot disagree about
which arrays a code consumes, and the KBDI, FFMC, DMC, and DC daily updates are
line-by-line ports of the Python expressions, including the
`np.maximum`/`np.minimum` NaN propagation and NumPy's operation order. The
combined `cffwis()` orchestrator runs each of its three codes through the same
kernels; the components are independent, so running them outside the shared day
loop cannot change a result. The CFFWIS behavior indices (ISI, BUI, FWI, DSR)
and the overwinter Drought Code are ported under RUSTUP-08: they complete the
Fire Weather Index System in the crate even though the Python speed stays near
1x, and the Python expressions in `_cffwis_behavior.py` and `_cffwis.py` stay
the parity oracles. The standalone elementwise indices (Fosberg FFWI, HDW,
Haines) stay in Python for 3.1.1; RUSTUP-09 to RUSTUP-11 are closed as not
planned and can reopen if a Rust user needs them.

The Palmer family ports its loops and state machines. Dispatch for every stage
lives in `palmer.py`, which owns `pdsi()` and `scpdsi()`; the private
`_palmer_pdi` and `_palmer_selfcal` functions stay pure
Python and remain the oracle when called directly:

| Python seam | Rust kernel (`climate-indices`) |
|---|---|
| `palmer._calc_water_balances` (with `_calc_potential_loss`, `_calc_recharge`) | `palmer::water_balance` |
| `palmer._calc_k_prime_and_dbar` (PDSI K factors) | `palmer_zindex::k_prime_and_dbar` |
| `palmer._calc_raw_zindex` (with `_calc_cafec_zindex`) | `palmer_zindex::raw_zindex` |
| `_palmer_pdi.calculate`, from `_calculate_pdsi_prepared` | `palmer_pdi::calculate` |
| `_palmer_selfcal.index_from_anomalies`, from `_calculate_scpdsi_prepared` | `palmer_selfcal::index_from_anomalies` |

The CAFEC ratios (`_calc_cafec_coefficients`), the T ratio
(`_calc_zindex_factors`) and the K-factor normalization in `_calc_kfactors` stay
in Python for the fire indices' reason: each is one NumPy expression. So do the
`PdiDurationFactors` validation, masks, fully-missing-cell NaNs, and logging. For
scPDSI only the recursion is ported, because its two runs take about 70% of the time
of the self-calibrating core; the rest of the core (K-prime, the duration factors and
the percentiles) stays in Python on both backends. The PDI state machine Python vectorizes
across cells partitions every cell into exactly one branch each month, so the
kernel runs it one cell at a time with the same branch order and exact-zero
comparisons. A scalar AWC goes to Rust only when it is a Python `int`/`float` or
an `np.float64` (other scalars keep their NumPy type promotion in Python), and an
array AWC only when it is one plain float64 value per cell. An infinite Z value
keeps the `pdi.f` recursion in Python, which raises its own error; the
self-calibrating recursion treats it as a missing month on both paths. The native water balance releases its
unused Python output placeholders before allocating Rust outputs; its inputs are
still copied before releasing the GIL. The K-prime and raw Z-index stages borrow
the CAFEC arrays with the GIL held, avoiding five full-record copies per stage.

The flood family ports the computation behind each NumPy entry point in
`climate_indices.flood`, with the Antecedent Precipitation Index running on the
same `recurrence::run` driver as the fire codes rather than a second recurrence
interface:

| Python seam | Rust kernel (`climate-indices`) |
|---|---|
| `scipy.ndimage.correlate1d` window of `flood.effective_precipitation` | `flood::effective_precipitation` |
| calendar-day standardization of `flood.edi` | `flood::edi` |
| annual maxima and standardization of `flood.flood_index` | `flood::flood_index` |
| `flood.antecedent_precipitation_index` recurrence | `flood::antecedent_precipitation_index` over `recurrence::run` |

The effective-precipitation kernel reproduces `correlate1d`'s general loop
(the newest day's term first, then the window from its oldest day) and its
NaN propagation, so a window holding a missing day is NaN. The EDI and Flood
Index calibration sums follow NumPy's axis-0 reduction, which adds the years
sequentially for a block of several columns and pairwise for a single one (a
1-D Flood Index sample); both share the population SD and the `8 * eps * |mean|`
rounding guard. `climate_indices.flood._native` hands each kernel the blocks and
the Calibration Period rows the Python modules resolved; validation, the
all-leap layout, and the xarray and CLI paths stay in Python, and the xarray
adapters reach the kernels through the same NumPy entry points. An API decay
constant whose type would promote the Python step beyond float64 (an extended
`np.longdouble`) keeps the Python recurrence.

Run Theory uses `runs::identify_runs` over `(steps, cells)` blocks.
Its flat outputs are ordered by cell and then by start.
The Python dispatch supplies one cell and constructs the existing `RunSet`.
Python retains option validation, masked-array conversion, period grouping, and xarray dispatch.
`summarize_runs`, `energy.energy_drought_events`, and `flood.flood_event_summary` inherit the kernel through the shared run layer.
`identify_runs_xarray` still calls once per cell; it does not send an entire Spatial Block to Rust.
`flood_events` retains its separate Python block scan and raw-severity metrics.

The run kernel preserves strict comparisons, NaN barriers, pooling before duration filtering, and first-occurrence peak ties.
It sums active deviations with `reduction::pairwise_sum`; pooled gaps affect duration but not magnitude.
Interarrival uses retained starts within each cell.
Python limits duration and gap options to equivalent bounds based on series length before converting to binding integers.
The binding copies the input before releasing the GIL.
The kernel reuses a buffer containing one run's active deviations.
The registry entry `runs_identify` checks both directions, with and without pooling, on signed daily values.
Its fixed corpus has zero measured deviation; this is not a universal error bound.

Dispatch takes the Rust path only for a
plain, aligned float64 `ndarray` whose fit parameters are aligned and one per
calendar step (and cell). Unaligned arrays, other dtypes, and caller-supplied
parameters that vary by year run the Python implementation. A mask is a
missing-value marker, so the seams that read it as one replace it with NaN
before this check, and the prepared plain float64 array may then use Rust: the
gamma transform (`transform_fitted_gamma` and the parameter resolver it calls),
the GLO transform (`transform_fitted_loglogistic`, whose fit and CDF may then run
natively), the GEV transform (`transform_fitted_gev`, whose fit may then run natively),
the sliding sum that prepares a scaled series, and PNP preparation. A
partially masked SPI/SPEI gamma transform therefore matches the same input
passed through `np.ma.filled(values, np.nan)`. Fully masked SPI/SPEI inputs
short-circuit before fitting or native calls, returning a `MaskedArray`, not a
filled plain NaN array. Existing preparation still applies: SPI flattens a 2-D
series, and SPEI forms its water-balance array, so input object identity is not
a general guarantee. A direct `transform_fitted_gamma` call returns the fully
masked input unchanged. The gamma parameter resolver fills even a
full mask with NaN, so a fully masked fit returns plain NaN parameters without
calling a kernel; supplied `alpha`/`beta` come back unchanged, and only the
computed `prob_zero` is NaN. A direct `gamma_parameters` call also returns plain
NaN parameters for a fully masked input, but retains Python's mask semantics for
a partial mask. Seams that do
not replace a mask keep their Python implementation when handed one: a direct
`gamma_parameters`, `loglogistic_parameters` or `gev_parameters` call, the Pearson Type III fit
and transform, PCI, whose dispatch checks the original 1-D input and requires a
plain 1-D array, and the fire recurrences, which apply the same guard to every
weather array and to the seed they resume from, as the flood kernels do to their
prepared series and the API seed. A layout the kernel cannot take unchanged (an
empty axis, a non-float64 or unaligned array, or, for the fire recurrences, a
time-first array whose spatial axes cannot be viewed as one cell axis without a
copy) stays in Python as well. The kernels take views of the prepared arrays, so
a broadcast month series or season mask is copied once, by the binding, rather
than first materialized in Python; that boundary copy is the native path's own
buffer and is not part of the `array_memory_mb` a recurrence reports, which
counts the one recorded history the kernel returns. The behavior-index kernels
take `(n, 1)` views of one flat block: a layout whose reshape would copy, such
as a transposed or partially broadcast array, keeps the Python expression.
The public entry points coerce inputs to float64 and broadcast them where
needed. These steps can preserve existing layouts; they do not guarantee
contiguous arrays. The dispatch checks strides before reshaping, so rejecting
a layout does not allocate a full-size copy. The flood kernels differ in
one respect: a time-last (transposed) array reshapes to a view, and a layout
that cannot merge without a copy, such as a regional slice of a larger grid or a
Fortran-ordered array, is copied once in Python and still runs natively, because
the Python path is roughly
three times slower than the kernel plus that copy (365-day PE over 400 cells).
The public flood entry points already hand the dispatch a C-contiguous array,
since their validation copies, so the policy matters to direct callers of
`flood._native`. A recurrence option wider than the binding's integer
parameters also keeps the recurrence on its Python steps rather than failing at
the boundary. In every family, a loaded extension that predates a kernel keeps
that computation on its Python path (`_native_backend.kernels`).
Native dispatch also requires NumPy floating-point errors to be ignored
(`np.errstate(all="ignore")`); policies that warn, raise, call, log, or print keep
the Python path. A warning filter that promotes `RuntimeWarning` (or a superclass)
to an exception also keeps Python, even under `all="ignore"`. Python 3.14
context-aware warnings conservatively keep the Python path. Default NumPy error
policies therefore use Python even when the extension is installed. NumPy's policy
is thread-local and process-local. Among the pools the library owns, the CLI's
(`_cli_transport`) passes the caller's policy to each worker, so an all-ignore CLI
run can reach eligible kernels when the other dispatch gates pass; the xarray API
never configures a user-owned scheduler
(ADR-0002), so `benchmarks/native_dispatch.py` documents the Dask opt-in instead.

For gamma calibration blocks, the contract is:

- For a plain (or NaN-normalized) calibration block, if any column has no
  positive value after zero replacement (only NaN, zero, or negative values),
  the **whole fit** stays in Python. Its `np.nanmean` emits
  `RuntimeWarning: Mean of empty slice` independently of `np.errstate`, so that
  warning and its promotion to an exception are preserved. A block passed as a
  `MaskedArray` is not normalized here: its masked reductions warn nothing and
  return masked parameters. Entirely missing inputs still return NaN parameters
  before fitting, without this warning. Callers with masked grids can filter it
  as [Masked grids](data_requirements.md#masked-grids) describes.
- Negatives are not removed or newly rejected. A block containing negatives may
  use the native fit only when every column also has a positive value and all
  floating-point errors are ignored. Under `invalid="warn"` or `invalid="raise"`,
  Python preserves `RuntimeWarning: invalid value encountered in log` or
  `FloatingPointError`, respectively.
- Constant and single-positive-value columns may use Rust under `all="ignore"`;
  their degenerate parameters and their transform results match Python.
  A Python fit does not prohibit later eligible native CDF/inverse-normal calls.
  Return values and `climate_indices` warnings match on both backends.

These rules retain existing behavior; [ADR-0017](adr/0017-rust-core-acceleration-backend.md)
records the decision. Direct extension
calls reject unaligned inputs and copy empty arrays without creating Rust views
of caller-owned storage. `tests/test_native_parity.py` (gamma),
`tests/test_native_parity_distributions.py` (Pearson Type III and GLO),
`tests/test_native_parity_beta.py` (the beta fit and CDF, including its shape range),
`tests/test_native_parity_fire.py` (the fire recurrences, which compare the
returned state as well), `tests/test_native_parity_palmer.py` (the Palmer
family, which also requires the backtracking's sign pattern to match exactly),
and `tests/test_native_parity_flood.py` (the flood family, including the
returned API state and a resumed run that is bitwise a single pass) explicitly
ignore floating-point errors and compare the
two paths at `rtol = atol = 1e-10` with matching NaN positions, and the
`python_backend` fixture in
`tests/conftest.py` pins any test to the Python reference. Its
`disable_native(monkeypatch, *families)` is the one hook behind that fixture:
it points the named families of `NATIVE_FAMILIES`, or every family, at their
Python implementations, and one family's switch never gates another's. The
consolidated suite in `tests/test_native_parity_registry.py` drives the same
comparison from one registry
(`tests/parity_registry.py`: Python entry point, dispatch module, expected
kernels, input family, tolerance), adds Hypothesis draws over lengths, NaN
patterns, zero runs, extreme magnitudes, and spatial shapes, after each entry's
input derivation. Palmer entries replace gaps and clip precipitation to [5, 300],
so their property cases cover lengths and bounded precipitation variation, not
gaps, zero runs, or extreme magnitudes. The suite also asserts the documented
dispatch decision for the input kinds below.
`tests/test_native_e2e_parity.py` extends the same comparison to the surfaces
that orchestrate the kernels: the xarray adapter, threaded and distributed Dask,
the CLI, and `fit_diagnostics`.

### Dispatch routing

Which path an input takes, and why. Every row is asserted by
`tests/test_native_parity_registry.py` against the documented behavior:

| Case | Path | Why |
|---|---|---|
| `one_dimensional_series` | Python | a one-dimensional series keeps `np.convolve`: the kernel's singleton pairwise order differs from convolution's, and the kernel is slower at every measured length |
| `plain_daily_series` | Rust | a plain, contiguous float64 ndarray is the kernel's own input|
| `strided` | Rust | a non-contiguous float64 rainfall series reaches the PCI dispatch guard unchanged, then is copied before the GIL is released |
| `float32` | Python | NumPy fits a float32 series in float32, so the fit stays where it was |
| `masked` | Python | a masked array is not a plain float64 ndarray |
| `year_varying_parameters` | Python CDF | only a caller can pass per-step parameters; the kernel takes one per calendar step |
| `overflowing_lmoment_block` | Python fit | an infinity makes the L-moments NaN, which the two fits report differently |
| `oversized_lmoment_block` | Python fit | a finite value above `1e100` exceeds the native L-moment safety bound |
| `beta_shape_above_limit` | Python CDF | a beta shape above `NATIVE_SHAPE_LIMIT` (1,000) is where the kernel's prefactor arithmetic leaves the contract; SciPy keeps the block and the inverse normal still runs natively |
| `beta_shape_below_floor` | Python CDF | a beta shape below `NATIVE_SHAPE_FLOOR` (0.05), zero and negative included, is below the grids that establish the kernel's contract; SciPy keeps the block and the inverse normal still runs natively |

`_distributions/gev.py` dispatches the GEV fit, and not its CDF (#1864). The fit takes the same gates as
the GLO fit, and a column that cannot be fitted keeps zeros and `valid == false`, as in Python. A Rust block CDF
measured slower than the NumPy one (8.5 to 8.6 ms against 5.0 ms on a (40, 12, 1000) block; a one-off measurement
of a prototype that is not in the tree), so `_distributions.gev.cdf` has no dispatcher and `spei_gev` in
`tests/parity_registry.py` lists no CDF kernel. The fit runs 17 to 21 times faster than Python on that
block, 13 times in one earlier, quieter run, and 130 to 155 times faster on one monthly series
(`benchmarks/README.md`, `Native GEV fit`), where `cargo bench -p climate-indices --bench kernels -- gev` times the
kernel alone.

`lmoments.samlmu_censored`, `lmoments.fit_zero_inflated`, and `lmoments.cdf_zero_inflated`
dispatch to the `samlmu_censored`, `zero_inflated_parameters`, and `zero_inflated_cdf` kernels
(#1866), on `(time, cells...)` blocks, as `lmoments.fit_censored` does below. The four share one
gate, `lmoments._native_kernel`: the first argument is a plain float64 ndarray with a time axis,
NumPy's floating-point errors are ignored with no `RuntimeWarning` filter set to error and
context-aware warnings off, and the loaded extension has the kernel. Float32, masked arrays,
lists, a non-ignoring error policy, and a stale extension stay in Python; a bad threshold,
distribution, or negative value raises the same error as before. The CDF takes one parameter per column: each of `p0`, `loc`, `scale`, and `shape`
must be a plain float64 ndarray with one value per column (a leading axis of 1, or none, is
broadcast). A Python float, a masked array, or a parameter that varies along time or does not
broadcast keeps the NumPy CDF, the rule `compute` applies to its CDFs. On `(40, cells)` blocks from
12 to 120,000 cells (Apple silicon, release build; `benchmarks/README.md`, `Censored L-moments and
zero-inflated helpers`) the fits run 1.8 to 46 times faster than Python and the censored L-moments
1.6 to 12 times. The CDF gains 2.0 to 2.6 times at 12 cells, 1.3 to 2.1 times at 120, and 1.0 to 1.1
times at 1,200; from 12,000 cells it runs at 1.1 times for Pearson III but 0.9 times for the GEV and
GLO, about 10% slower than NumPy. It has no size gate: a gate would add a constant that depends on
the machine, for a loss that small.

`lmoments.fit_censored` does dispatch its `"gev"` and `"glo"` fits of a plain float64
ndarray to the `fit_censored` kernel (#1787), one fit per cell of a `(time, cells...)`
block. `"pe3"`, masked arrays, other dtypes, and a non-ignoring floating-point error policy
stay in Python. On 100,000 cells of 40 values (Apple silicon, release build, best of five;
`benchmarks/README.md`, `Left-censored GEV and GLO fits`) the GLO fit runs 2.6 to 2.9 times
faster than Python at every censoring level. The GEV fit runs about 2.3 times faster with
nothing censored, but at parity (1.0 times) with 14% or 50% of the values censored, where its
root solve spends its time in an incomplete gamma that a rough check found no faster than SciPy's. Columns that
share a censored share reuse its constants, cubic-bridge coefficients, and bracket-endpoint values.

Gamma and Pearson Type III share one goodness-of-fit check, `compute._check_goodness_of_fit`,
for a single series and for a grid. It reads the CDF and the usability test from the family's
entry in `_distributions.FAMILIES`, and its sample from the helper that `fit_diagnostics` uses,
so a warning and `fit_diagnostics` make the same decision. They differ only where SciPy fails to
compute the CDF: the check skips that series without a warning, and `fit_diagnostics` raises.

The check has two steps. First it computes the KS D statistic of every fitted series at once.
For a single series, `gamma::gamma_ks_statistics` and `pearson::pearson_ks_statistics` batch the
sorted calibration CDFs and the statistics; they share a private sorting and D-statistic helper.
Gamma uses `special::igam(alpha, x / beta)`, not `gamma::gamma_cdf`, so negative
scaled arguments return NaN, as `scipy.special.gammainc` requires.
Grids, non-ignoring NumPy or SciPy special-function error policies, non-float64 arrays, masks,
Pearson III values above `1e100` in magnitude, and older extensions use one vectorized call of the
family's CDF instead.
Only a D statistic below the critical value by the full parity envelope
(`1e-10 * (1 + abs(critical))`, plus dtype epsilon) ends the test of a series there.

Second, every other series, including one whose statistic is NaN, is judged on the family's CDF:
the values of the vectorized call, or a call for that series where a KS kernel took the first step.
D is computed again from them. A series whose D is below the critical value by more than dtype epsilon
still passes without an exact p-value; `scipy.stats.kstest` decides the rest. The CDF is the Rust one
(`gamma::gamma_probabilities`, `pearson::pearson_cdf_block`) where the NumPy error policy lets the
extension run, and SciPy's elsewhere.

The CDF is always evaluated at float64. The sample keeps its own dtype, which sets the epsilon of both
steps and is what `kstest` receives, except that masked and `longdouble` samples become float64.
Python keeps validation, critical values, exact p-values, warnings, and logging.

Where SciPy computes the family's CDF, also because an older extension lacks the kernel, an error costs
only the warning, never the fit. An error of the extension propagates and is never retried, and so does
a KS kernel's result without one statistic per series.

### Parity tolerance

The empirical targeted tests compare the two paths exactly on their fixed inputs,
where the rank counts are integers and the inverse normal agrees bit for bit; the
registry's two entries are held to the contract below, whose largest measured
empirical deviation (2.220e-16, on the spatial block) comes from the inverse
normal rather than the ranking.

The contract is `rtol = atol = 1e-10` with matching NaN positions, per kernel,
and `scripts/native_parity_maxima.py` measures what each entry actually deviates
by on its family's fixed sample; the Hypothesis draws in the suite are held to
the same tolerance but are not part of the table. The `test-native` job records
the table in its summary once the consolidated suite passes, so the Linux x86-64
leg and a developer's machine both report their own numbers; the values below
are measured on macOS arm64
(`uv run python scripts/native_parity_maxima.py`, extension built):

| Entry | Kernels | Max absolute | Max relative |
| --- | --- | --- | --- |
| `aggregation_monthly` | `trailing_sum` | 0.000e+00 | 0.000e+00 |
| `aggregation_signed_monthly` | `trailing_sum` | 0.000e+00 | 0.000e+00 |
| `aggregation_signed_spatial_block` | `trailing_sum` | 0.000e+00 | 0.000e+00 |
| `aggregation_spatial_block` | `trailing_sum` | 0.000e+00 | 0.000e+00 |
| `compound_bootstrap` | `compound_resample_metrics` | 0.000e+00 | 0.000e+00 |
| `eddi` | `hastings_inverse_normal`, `tukey_probabilities` | 0.000e+00 | 0.000e+00 |
| `eddi_spatial_block` | `hastings_inverse_normal`, `trailing_sum`, `tukey_probabilities` | 0.000e+00 | 0.000e+00 |
| `empirical` | `empirical_transform` | 0.000e+00 | 0.000e+00 |
| `empirical_spatial_block` | `empirical_transform`, `trailing_sum` | 2.220e-16 | 2.479e-16 |
| `fire_behavior_indices` | `buildup_index`, `daily_severity_rating`, `drought_code`, `duff_moisture_code`, `ffmc`, `fwi`, `initial_spread_index` | 0.000e+00 | 0.000e+00 |
| `fire_drought_code` | `drought_code` | 0.000e+00 | 0.000e+00 |
| `fire_duff_moisture_code` | `duff_moisture_code` | 0.000e+00 | 0.000e+00 |
| `fire_ffmc` | `ffmc` | 0.000e+00 | 0.000e+00 |
| `fire_kbdi` | `kbdi` | 0.000e+00 | 0.000e+00 |
| `fire_overwinter_dc` | `overwinter_dc` | 0.000e+00 | 0.000e+00 |
| `fit_censored` | `fit_censored` | 9.943e-11 | 6.032e-11 |
| `fit_diagnostics` | `gamma_ks_statistics`, `gamma_parameters`, `gamma_probabilities` | 1.110e-14 | 3.480e-14 |
| `flood_api` | `antecedent_precipitation_index` | no finite comparison | no finite comparison |
| `flood_edi` | `edi`, `effective_precipitation` | 8.527e-14 | 7.883e-15 |
| `flood_flood_index` | `effective_precipitation`, `flood_index` | 2.220e-16 | 1.096e-15 |
| `flood_pe` | `effective_precipitation` | 4.547e-13 | 2.781e-16 |
| `gamma_ks_statistics` | `gamma_ks_statistics` | 0.000e+00 | 0.000e+00 |
| `hargreaves` | `hargreaves` | 4.441e-16 | 1.975e-16 |
| `palmer_pdsi` | `palmer_k_prime`, `palmer_pdi`, `palmer_raw_zindex`, `palmer_water_balance` | 0.000e+00 | 0.000e+00 |
| `palmer_scpdsi` | `palmer_raw_zindex`, `palmer_selfcal`, `palmer_water_balance` | 0.000e+00 | 0.000e+00 |
| `lmoments_censored` | `samlmu_censored` | 0.000e+00 | 0.000e+00 |
| `pci` | `pci` | 0.000e+00 | 0.000e+00 |
| `pearson_ks_statistics` | `pearson_ks_statistics` | 3.331e-16 | 1.830e-15 |
| `penman_monteith` | `fao56_eto` | 8.882e-16 | 4.337e-16 |
| `percentage_of_normal` | `pnp_normals`, `pnp_percentages` | 0.000e+00 | 0.000e+00 |
| `pm_eto_intermediates` | `pm_eto` | 0.000e+00 | 0.000e+00 |
| `runs_identify` | `identify_runs` | 0.000e+00 | 0.000e+00 |
| `spei_gamma` | `gamma_ks_statistics`, `gamma_parameters`, `gamma_probabilities`, `norm_ppf` | 2.220e-16 | 3.457e-16 |
| `spei_gev` | `gev_parameters`, `norm_ppf` | 2.220e-16 | 2.059e-16 |
| `spei_loglogistic` | `loglogistic_cdf`, `loglogistic_parameters`, `norm_ppf` | 1.110e-16 | 1.349e-16 |
| `spi_gamma` | `gamma_ks_statistics`, `gamma_parameters`, `gamma_probabilities`, `norm_ppf` | 1.998e-15 | 4.765e-14 |
| `spi_gamma_mean_zero` | `gamma_ks_statistics`, `gamma_parameters`, `gamma_probabilities`, `norm_ppf` | 1.998e-15 | 4.765e-14 |
| `spi_gamma_spatial_block` | `gamma_parameters`, `gamma_probabilities`, `norm_ppf`, `trailing_sum` | 7.105e-15 | 1.868e-13 |
| `spi_pearson` | `norm_ppf`, `pearson_cdf`, `pearson_ks_statistics`, `pearson_parameters` | 2.018e-13 | 1.602e-12 |
| `standardized_index_beta` | `beta_cdf`, `beta_parameters`, `norm_ppf` | 3.553e-15 | 1.341e-13 |
| `standardized_index_beta_spatial_block` | `beta_cdf`, `beta_parameters`, `norm_ppf` | 4.663e-15 | 1.219e-13 |
| `thornthwaite` | `thornthwaite` | 2.842e-14 | 2.208e-16 |
| `zero_inflated` | `zero_inflated_cdf`, `zero_inflated_parameters` | 1.421e-13 | 2.577e-14 |

The largest measured absolute deviation is 9.943e-11 (`fit_censored`), on a scale
of 47.9, so 2.1e-12 relative and about 50 times inside the `atol + rtol * |value|`
bound that the comparison applies. That fit solves a flat equation for the shape and
divides by it, so it carries the conditioning of the fit itself, not a kernel defect
(see `Measured accuracy` for `fit_censored`). The largest of the rest is 4.547e-13
(`flood_pe`), more than two orders of magnitude inside `atol`. The arm64 FMA behavior described above is why the
same entry can report a smaller deviation on an x86-64 leg, and why a deviation
recorded in CI is the evidence for the platform it ran on rather than a new
tolerance.

**Migration policy.** Port expensive numerical kernels, hot loops, and
algorithms that benefit materially from native execution. A port may also be
accepted for crate completeness when a Rust user cannot otherwise compute an
index family, even without a measured Python speedup; for 3.1.1 that exception
covers only the CFFWIS behavior indices and the overwinter Drought Code. Keep
in Python:
xarray orchestration, CF metadata, validation at the public API boundary,
provenance, the CLI, logging and warnings, file and network I/O, and all other
user-facing behavior. A port reproduces the Python numerics, including their
NaN, zero, and edge-case semantics; it does not improve or change them.

**Building.** Hatchling remains the PEP 517 backend, so the published sdist and
`py3-none-any` wheel are pure Python, install without a Rust toolchain, and run the
Python implementations. Developers with a Rust toolchain build the extension in place:

```bash
uv run maturin develop --release   # builds src/climate_indices/_native.*.so
uv run python -c "import climate_indices._native"
cargo test --workspace
```

`maturin develop` installs the package in editable mode and copies the compiled
extension into `src/climate_indices/`, where it stays importable after `uv sync`
reinstalls the project; delete the `_native.*` file to return to pure Python.

**Packaging.** maturin also builds the published binary wheels, and they ship in
the same release as the sdist and the pure wheel. They are abi3 (`abi3-py311`), so
one wheel per platform validates on every supported Python, and there are five:
manylinux_2_28 `x86_64` and `aarch64`, macOS arm64 and `x86_64`, and Windows
`x86_64`. pip prefers a matching platform wheel over `py3-none-any`; a platform
with neither installs the pure wheel and runs the Python implementations, which is
the supported install path without Rust — installing from source needs no
toolchain either, because hatchling never invokes `cargo`. musllinux is not
published. Which wheel is installed is visible from
`python -c "import climate_indices._native"`, and any `ImportError` from that
import falls back to Python rather than failing. The full comparison of the
options and the failure modes are in
[ADR-0018](adr/0018-optional-rust-packaging.md).

**Rust in CI.** `.github/workflows/unit-tests-workflow.yml` runs three jobs on
every event the workflow handles (pull request, push to `main`, merge group,
schedule, and manual dispatch), next to the pure-Python legs. Those legs install
no Rust toolchain, so they keep proving the fallback.

- `rust`: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets
  -- -D warnings`, `RUSTDOCFLAGS="-D warnings" cargo doc -p climate-indices
  --no-deps`, and `cargo test --workspace` (`PYO3_PYTHON` points the
  `climate-py` test binary at the project interpreter).
- `test-native`: `maturin develop --release`, then the same core pytest command
  as `test`, on legs of `test` (Python 3.11, 3.14 and 3.15 on Linux; 3.14, the newest Python
  whose dependencies all ship wheels, on macOS). It sets `CLIMATE_INDICES_REQUIRE_NATIVE=1`, which makes the native test
  modules raise on a missing extension instead of skipping, so a broken build
  cannot silently drop the parity suite. `tests/test_native_parity.py`,
  `tests/test_native_parity_distributions.py`,
  `tests/test_native_parity_fire.py`, and `tests/test_native_parity_palmer.py`
  have no other skip. The context-aware-warnings routing check (Python 3.14 and later) lives in
  `tests/test_native_backend.py` and skips on the 3.11 leg. It then runs the consolidated
  parity suite as a named step, so a leg that collected nothing from it fails visibly
  rather than passing silently, and writes the measured parity maxima
  (`scripts/native_parity_maxima.py`, the table above) into the job summary. Its 3.11
  and 3.14 legs also install the `aws` extra, so the raster tests in
  `tests/test_aws_ingest.py` run there.
- `native-wheel`: `maturin build --release` on Linux and macOS at Python 3.11 and
  3.14, plus a Windows smoke build on 3.14. Python 3.15 is not in this matrix yet. Each wheel is installed
  into a fresh venv and imported from outside the checkout. SPI must reach
  the bundled `gamma_parameters`, `gamma_probabilities`, and `norm_ppf` kernels, and a
  NetCDF4 file must survive a write and a read. The Linux 3.14 leg then installs its wheel alone
  on Python 3.15, from wheels only, repeats the file check there, and runs the command line with `--pack`.
  This validates the developer build; the published wheel matrix, its abi3 tag,
  and the installation checks for each artifact run in `.github/workflows/release.yml`
  ([ADR-0018](adr/0018-optional-rust-packaging.md)).

`rust-toolchain.toml` pins the compiler so a new stable clippy lint cannot fail
`-D warnings` on an unrelated change. The workspace uses edition 2024, so the
minimum supported Rust is 1.85. To bump the pin, change `channel`, run the clippy
command above, and fix any new lints in the same change.

## Source Code Organization

```
climate_indices/
├── src/climate_indices/          # Main package directory
│   ├── __init__.py               # Public API exports
│   ├── __main__.py               # Full-featured CLI entry point
│   ├── typed_public_api.py       # Statically typed API
│   ├── xarray_adapter.py         # Modern xarray interface
│   ├── validation.py             # Shared input validation facade
│   ├── drought/                  # Drought, Palmer, and PET ownership
│   │   ├── __init__.py           # Lazy typed facade, same objects as root
│   │   ├── indices.py            # Direct NumPy API
│   │   ├── palmer.py             # Palmer drought indices
│   │   ├── _palmer_common.py     # Shared private Palmer helpers
│   │   ├── _palmer_pdi.py        # Private PDSI recursion
│   │   ├── _palmer_selfcal.py    # Private self-calibrating core
│   │   ├── eto.py               # Thornthwaite and Hargreaves PET
│   │   └── pm_eto.py            # Penman-Monteith PET and input types
│   ├── indices.py                # Deprecated identity alias
│   ├── palmer.py                 # Deprecated identity alias
│   ├── eto.py                    # Deprecated identity alias
│   ├── pm_eto.py                 # Deprecated identity alias
│   ├── compute.py                # Shared computation algorithms
│   ├── lmoments.py               # L-moments for Pearson fitting
│   ├── utils.py                  # Utility functions
│   ├── logging_config.py         # Structured logging setup
│   ├── exceptions.py             # Exception hierarchy
│   └── performance.py            # Performance metrics
│
├── tests/                        # Test suite
│   ├── conftest.py               # Shared fixtures (session-scoped)
│   ├── test_indices.py           # Legacy API tests
│   ├── test_xarray_adapter.py    # Modern API tests
│   ├── test_validation.py        # Validation facade tests
│   ├── test_compute.py           # Computation tests
│   ├── test_property_based.py    # Property-based invariant tests
│   ├── test_backward_compat.py   # Backward compatibility suite
│   ├── test_exceptions.py        # Exception handling tests
│   ├── test_observability.py     # Logging behavior and lifecycle tests
│   ├── test_metadata_validation.py # CF metadata validation tests
│   ├── test_benchmark_*.py       # Performance regression tests
│   └── fixture/                  # Test data (numpy arrays, JSON)
│
├── docs/                         # Documentation
│   ├── conf.py                   # Sphinx configuration
│   ├── index.md                  # Main Sphinx doc (ReadTheDocs)
│   ├── reference.md              # API reference (autodoc)
│   ├── release-process.md        # Maintainer release runbook
│   └── *.md                      # AI-readable project docs
│
├── .github/workflows/            # CI/CD pipelines
│   ├── unit-tests-workflow.yml   # Test matrix (Python 3.11-3.15)
│   ├── release.yml               # Automated PyPI releases
│   └── benchmarks.yml            # Performance tracking
│
├── pyproject.toml                # PEP 517 build config + tool settings
├── uv.lock                       # Reproducible dependency lock
├── Dockerfile                    # Container image definition
├── README.md                     # GitHub landing page
└── CONTRIBUTING.md               # Development guidelines
```

### Critical Directories
- **`src/climate_indices/`**: Production code for the core indices and the fire subsystem
- **`tests/`**: Test suite and fixture data
- **`docs/`**: Sphinx + MyST Markdown project documentation
- **`.github/workflows/`**: CI/CD automation (3 workflows)

## Data Flow and Computation Patterns

### SPI/SPEI Computation Flow

```
┌─────────────────────────────────────────────────────────────────┐
│  User Input: xarray.DataArray or numpy.ndarray                 │
└───────────────────────┬─────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────────┐
│  Input Validation & Type Detection                              │
│  - Check time dimension exists and is monotonic                 │
│  - Validate calibration period length (≥30 years recommended)   │
│  - Check for excessive NaNs                                     │
│  - Detect input type (numpy vs xarray vs Dask)                 │
└───────────────────────┬─────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────────┐
│  Coordinate Alignment (xarray only)                             │
│  - Align precipitation and PET on time coordinate (SPEI)        │
│  - Warn if alignment drops time steps                           │
└───────────────────────┬─────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────────┐
│  Temporal Scaling (compute.prepare_scaled)                      │
│  - Rolling sum over N months/days                               │
│  - Handles NaN propagation                                      │
│  - Output: scaled_values (same shape as input)                  │
│  - Except an all-missing input: returned unreshaped, so a       │
│    2-D all-missing input comes back 1-D                         │
└───────────────────────┬─────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────────┐
│  Distribution Fitting (per calendar month/day)                  │
│  - Gamma: alpha, beta parameters (Thom 1958 closed form)        │
│  - Pearson: loc, scale, skew parameters (L-moments)             │
│  - Fit on calibration period only                               │
│  - Track probability of zero separately                         │
│  - One seam (compute.fit_and_standardize) normalizes fitting    │
│    parameters and dispatches on the distribution                │
│  - SPI falls back from a failed Pearson fit to gamma, SPEI      │
│    propagates the failure (fallback_to_gamma)                   │
└───────────────────────┬─────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────────┐
│  CDF Transformation                                             │
│  - Apply fitted CDF to scaled values                            │
│  - Transform to uniform [0,1] distribution                      │
│  - Uses scipy.stats.gamma or scipy.stats.pearson3              │
└───────────────────────┬─────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────────┐
│  Inverse Normal Transformation                                  │
│  - Apply scipy.stats.norm.ppf() to CDF values                   │
│  - Output: SPI/SPEI values (standard normal distribution)       │
│  - Handle edge cases (CDF=0 → -3.09, CDF=1 → 3.09)             │
└───────────────────────┬─────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────────┐
│  Output Formatting                                              │
│  - xarray: Preserve input structure + add CF metadata           │
│  - numpy: Return array with same shape as input                │
│  - Dask: Return lazy Dask array (compute on demand)            │
└─────────────────────────────────────────────────────────────────┘
```

### Parallelization Strategies

#### 1. CLI Multiprocessing (\_\_main\_\_.py)
```python
# Splits data across lat/lon dimensions
# Each worker processes a spatial subset
# Shared memory arrays for inputs/outputs, given to each worker by the initializer
# Pool size: CPU count - 1
# A worker that dies raises BrokenProcessPool
with ProcessPoolExecutor(
    max_workers=num_workers,
    initializer=_initialize_worker,
    initargs=(shared_store, float_error_policy, float_error_handler, log_config),
) as pool:
    for finished in as_completed([pool.submit(run_along_axis, item) for item in work_items]):
        finished.result()
```

#### 2. Dask Lazy Evaluation (xarray_adapter.py)
```python
# Dask-backed xarray processing
# Time dimension: single chunk (required)
# Spatial dimensions: chunked (e.g., 50x50 cells)
# Computation triggered by .compute() or .load()
result_da = xr.apply_ufunc(
    spi_computation_fn,
    precip_da,
    dask='parallelized',
    output_dtypes=[float]
)
```

## Testing Architecture

### Test Organization (66 Test Files)
```
tests/
├── conftest.py                      # Session-scoped fixtures
│
├── Core Functionality Tests
│   ├── test_indices.py              # Legacy numpy API tests
│   ├── test_compute.py              # Core algorithm tests
│   ├── test_xarray_adapter.py       # Modern API tests (EXPANDED)
│   ├── test_typed_public_api.py     # Strict typing tests (NEW)
│   └── test_eto.py                  # PET computation tests
│
├── Quality Assurance Tests
│   ├── test_backward_compat.py      # API stability tests
│   ├── test_xarray_equivalence.py   # numpy ↔ xarray parity
│   ├── test_property_based.py       # Hypothesis invariant tests
│   └── test_type_checking.py        # assert_type() checks for ty
│
├── Validation and Error Handling
│   ├── test_exceptions.py           # Exception hierarchy tests
│   ├── test_input_validation.py     # Input validation tests
│   ├── test_validation.py           # Validation facade tests
│   ├── test_metadata_validation.py  # CF metadata tests
│   ├── test_computation_errors.py   # Error condition tests
│   ├── test_data_quality_warnings.py # Warning behavior tests
│   └── test_input_type_detection.py # Type detection tests
│
├── Observability Tests
│   ├── test_observability.py        # Logging config, lifecycle events
│   └── test_performance_metrics.py  # Performance tracking tests
│
├── Performance Tests (Benchmarks)
│   ├── test_benchmark_overhead.py   # xarray vs numpy overhead
│   ├── test_benchmark_chunked.py    # Dask chunking strategies
│   ├── test_benchmark_fire.py       # Fire-index throughput, sizing, and guards
│   └── test_benchmark_memory.py     # Memory usage profiling
│
└── Regression Tests
    ├── test_palmer.py               # Palmer indices regression
    ├── test_utils.py                # Utility function tests
    └── test_zero_precipitation_fix.py # Specific bug fix test
```

### Test Fixtures (conftest.py)
**Session-scoped fixtures** for performance:
- **Numpy arrays**: `precips_mm_monthly`, `temps_celsius`, `pet_thornthwaite_mm`
- **xarray DataArrays**: `sample_monthly_precip_da`, `gridded_monthly_precip_3d`, `dask_monthly_precip_1d`
- **Edge case fixtures**: `zero_inflated_precip_da`, `leading_nan_block_da`, `non_monotonic_time_da`
- **Benchmark fixtures**: `bench_monthly_precip_np`, `bench_monthly_precip_da`, `bench_gridded_precip_da`
- **Constants**: `_CALIBRATION_YEAR_START_MONTHLY`, `_DATA_YEAR_START_MONTHLY`, `_LATITUDE_DEGREES`

### Test Coverage Targets
- **Overall**: >90% line coverage
- **Critical modules**: `compute.py`, `indices.py`, `xarray_adapter.py` → 100%
- **Exception paths**: All custom exceptions tested with context attributes
- **Property-based**: Mathematical invariants (e.g., SPI mean ≈ 0, std ≈ 1)

### Running Tests
```bash
# All tests (excluding benchmarks)
uv run pytest

# Include benchmarks
uv run pytest -m benchmark

# With coverage
uv run pytest --cov=src --cov-report=html

# Specific test file
uv run pytest tests/test_xarray_adapter.py -v

# Property-based tests only
uv run pytest tests/test_property_based.py
```

## Deployment and CI/CD

### GitHub Actions Workflows

#### 1. unit-tests-workflow.yml
**Trigger**: Pull request and push to main, merge group, weekly schedule, manual dispatch
```yaml
Matrix (core suite):
  test (every event):
    - ubuntu-latest: Python 3.11, 3.12, 3.13, 3.14, 3.15   # 3.15 builds pyyaml, numcodecs, h5py, lz4 from source
    - macos-latest: Python 3.14
  test-full (everything except pull requests):
    - macos-latest: Python 3.11
Steps:
  1. Checkout code
  2. Setup Python + uv
  3. uv sync --locked --dev --no-build   # wheels only (Linux 3.15: source builds, no --no-build)
  4. Run ty check    # Python 3.11 and 3.15 legs of test only (lint type-checks on 3.12)
  5. Run pytest -n auto
Rust jobs (every event; see "Rust in CI" under Optional Rust Backend):
  rust, test-native, native-wheel
```

#### 2. release.yml
**Trigger**: Git tag push (vX.Y.Z)
```yaml
Steps:
  1. Checkout code
  2. Build sdist and wheel (hatchling)
  3. Run twine package checks
  4. Publish to PyPI (trusted publishing via OIDC)
```

#### 3. benchmarks.yml
**Trigger**: Pull request to `main`, manual dispatch
```yaml
Steps:
  1. Checkout code
  2. Setup Python + uv
  3. uv sync --group dev
  4. Run pytest -m benchmark --benchmark-enable --benchmark-json   # without the flood file; pure-Python paths
  5. Install the Rust toolchain; maturin develop --release --locked
  6. Run the flood benchmarks (Rust against Python) with CLIMATE_INDICES_REQUIRE_NATIVE=1
  7. Upload benchmark artifacts
  8. Compare both result files against baseline when available
```

### Docker Container

**Base Image**: `python:3.14-slim`
**Build Strategy**: Multi-stage (builder + production)

```dockerfile
# Builder stage: Install dependencies
FROM python:3.14-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock hatch_build.py ./
COPY README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY docs/licensing.md ./docs/licensing.md
COPY src/ ./src/
RUN uv sync --frozen --no-dev

# Production stage: Copy venv + source
FROM python:3.14-slim
RUN apt-get update && apt-get install -y \
    libhdf5-dev libnetcdf-dev
COPY --from=builder /app/.venv /app/.venv
COPY src/ ./src/
USER climate  # Non-root user
ENTRYPOINT ["python", "-m", "climate_indices"]
```

**Usage**:
```bash
docker build -t climate_indices:X.Y.Z .
docker run -v "$(pwd)/data:/data" climate_indices:X.Y.Z \
    --index spi --periodicity monthly --scales 6 \
    --netcdf_precip /data/precip.nc --var_name_precip prcp \
    --calibration_start_year 1981 --calibration_end_year 2010 \
    --output_file_base /data/spi
```

### PyPI Distribution

**Package Name**: `climate_indices`
**Installation**: `pip install climate_indices` or `uv pip install climate_indices`
**Artifacts**:
- **Source distribution** (`climate_indices-X.Y.Z.tar.gz`)
- **Wheel** (`climate_indices-X.Y.Z-py3-none-any.whl`)

**Excludes from package** (`pyproject.toml`):
- `tests/`, `docs/`, `notebooks/`, `assets/`, `.github/`, `.venv/`, cache directories

## Key Design Decisions and Trade-offs

### 1. Dual API (numpy vs xarray)
**Decision**: Maintain both numpy and xarray APIs.

**Rationale**:
- **Numpy**: Minimal dependencies, direct array manipulation, backward compatibility
- **xarray**: Labeled dimensions, CF metadata, Dask integration, modern workflow

**Trade-off**: Code duplication risk mitigated by having xarray API call numpy implementation internally.

See [ADR-0001](adr/0001-dual-numpy-xarray-api.md).

### 2. Multiprocessing vs Dask
**Decision**: Use multiprocessing for the CLI's shared-memory indices (SPI, SPEI, PNP, PET, and Palmer), Dask in the xarray API. The other CLI indices call the xarray API, so they use Dask too.

**Rationale**:
- **Multiprocessing**: Predictable memory usage
- **Dask**: Lazy evaluation, better integration with xarray ecosystem, dynamic scheduling

**Trade-off**: Separate parallelization logic in the shared-memory and Dask paths.

See [ADR-0002](adr/0002-multiprocessing-cli-dask-xarray.md).

### 3. Time Dimension Chunking Constraint

**Decision**: For fitting and stateful indices, Dask arrays MUST have time as a single chunk. The two PET entry points are the exception: they accept a split `time` and rechunk it internally, because their kernels are period-based arithmetic rather than fits.

**Rationale**: Climate indices require access to full time series for distribution fitting.

**Enforcement**: `validation.validate_dask_chunks()` validates chunking on the adapter path and raises `CoordinateValidationError` if violated; the PET entry points skip it.

See [ADR-0003](adr/0003-dask-time-dimension-single-chunk.md) for the full rationale.

### 4. Exception Hierarchy with Context
**Decision**: Custom exceptions with context attributes instead of plain `ValueError`.

**Rationale**: AI agents and users need structured error information for debugging.

**Example**:
```python
raise DistributionFittingError(
    "Gamma fitting failed",
    distribution_name="gamma",
    input_shape=(480, 5, 6),
    parameters={"alpha": "NaN", "beta": "NaN"},
    suggestion="Try Pearson Type III distribution"
)
```

### 5. Property-Based Testing
**Decision**: Use Hypothesis for mathematical invariant testing.

**Rationale**: Traditional unit tests miss edge cases; property-based tests generate adversarial inputs.

**Example Properties**:
- SPI output has mean ≈ 0, standard deviation ≈ 1 over calibration period
- SPI is monotonic with respect to input precipitation
- PET is always non-negative

## Performance Considerations

### Bottlenecks
1. **Distribution fitting**: scipy.stats fitting functions (CPU-bound)
2. **CDF transformation**: scipy.stats.cdf() calls (CPU-bound)
3. **Temporal scaling**: Rolling sum over large arrays (memory-bound)
4. **I/O**: NetCDF reading for large gridded datasets (I/O-bound)

### Optimization Strategies
1. **Vectorization**: Numpy broadcasting instead of loops
2. **Shared memory**: CLI uses multiprocessing.Array for zero-copy
3. **Lazy evaluation**: Dask defers computation until .compute()
4. **Chunking**: Spatial chunks in Dask, single time chunk for fitting and stateful indices
5. **Caching**: Distribution fitting parameters can be fitted once and passed
   back in through the `fitting_params` argument of `indices.spi()`

### Benchmark Results (Typical)
| Operation | Input Size | Execution Time | Memory |
|-----------|-----------|----------------|--------|
| SPI-6 (numpy, 1D) | 480 months | ~50 ms | <10 MB |
| SPI-6 (xarray, 1D) | 480 months | ~60 ms | <15 MB |
| SPI-6 (xarray, 3D) | 480×20×20 | ~2 sec | ~100 MB |
| SPI-6 (Dask, 3D) | 480×100×100 | ~20 sec | ~500 MB |

## Security Considerations

### Input Validation
- **NetCDF files**: Dimension checks, coordinate validation
- **User inputs**: Scale range [1-72] monthly / [1-2196] daily, year validation
- **Path sanitization**: No path traversal in CLI file arguments

### Dependency Security
- **uv lock**: Pinned dependencies with checksums
- **GitHub Actions**: Pinned action versions with SHA hashes
- **Container**: Non-root user execution

### No Network Communication
Library has no network dependencies; all data is file-based.

---

**Next Steps**: See [development-guide.md](./development-guide.md) for setup instructions and [deployment-guide.md](./deployment-guide.md) for CI/CD details; the generated API reference is published in the [Sphinx reference page](./reference.md).

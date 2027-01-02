# climate_indices (core library)

A Python scientific computing library that turns raw climate observations (precipitation, temperature) into standardized drought and moisture indices — SPI, SPEI, PNP, EDDI, and the Palmer family — via distribution fitting and statistical transformation. It also computes fire-weather indices, namespaced under the `fire` module, and wind- and solar-resource proxies under `energy`.

## Application namespaces

`climate_indices.drought` owns the drought, Palmer, and PET implementations.
Its facade exposes the same typed NumPy/DataArray function objects as the package root,
including `standardized_index` and `fit_diagnostics`, plus `HumidityInputs` and `RadiationInputs`.
Generic standardization and PET remain here for now, even when other families use them.
Shared services such as `compute`, `vocabulary`, and `lmoments` stay at the root.

The canonical NumPy modules are `drought.indices` and `drought.palmer`.
The old public module paths emit deprecation warnings in 3.x and are removed in 4.0.0.
Old private `_palmer_*` paths have no aliases.
See [ADR-0027](../../docs/adr/0027-drought-namespace-and-module-migration.md) for all nine module moves and the identity-alias contract.
Application names determine ownership: KBDI stays in `fire`, and EDI stays in `flood`.

## Language

### Core concepts

**Timescale**:
The number of consecutive time steps (months, days, or hours) accumulated before an index is computed — e.g. a 6-month accumulation window produces "SPI-6." Public function parameters are spelled `scale` in code (`drought/indices.py`, `compute.py`, `typed_public_api.py`); use "Timescale" in prose and documentation.
_Avoid_: Scale (fine as a code identifier, not as prose)

**Periodicity**:
The calendar granularity of an input time series — `monthly` (12 values/year), `daily` (366 values/year, every year treated as a leap year), or `hourly` (8784 values/year on that same 366-day calendar, so a non-leap year carries 24 synthesized February 29 hours; only the empirical distribution standardizes it). Determines how values are reshaped and grouped by calendar position before fitting.
_Avoid_: frequency (that is the pandas/xarray cadence string the adapter infers, not the enum)

**Calibration Period**:
The fixed span of years whose data defines "normal" — the distribution parameters (or, for PNP, the simple average) are fit only on this window, and all years (including years outside it) are then standardized against it. Some xarray functions check for 30 years of non-NaN data in a single in-memory series that contains NaNs. See [Calibration period](../../docs/data_requirements.md#calibration-period) for the functions that apply the check. PNP, EDDI, SPAI, and the flood indices skip the check. Gridded and Dask-backed inputs also skip the check. So does a call whose `fitting_params` supply the whole fit. The Python API spells the boundary years `calibration_year_initial`/`calibration_year_final`; `drought.indices.percentage_of_normal` and the typed API also accept the older `calibration_start_year`/`calibration_end_year` keywords as deprecated aliases (removed in 4.0.0), and the `compute.py` internal helpers use that start/end spelling. The CLI's flags are `--calibration_start_year`/`--calibration_end_year` with `--calibration_year_initial`/`--calibration_year_final` aliases.
_Avoid_: Baseline period, reference period

**Distribution / Distribution Fitting**:
The statistical model — Gamma or Pearson Type III — chosen to represent a scaled variable's underlying distribution, so a raw value can be converted to a cumulative probability and then a standardized (z-score-like) index value. `standardized_index()` also takes the empirical (rank-based) distribution, which fits nothing: a value's probability is its plotting position `(1 + k) / (n + 2)` among the `n` valid Calibration Period values at its calendar step, `k` of them at or below it, and a step with fewer than ten is missing (#1168). It is the only distribution that accepts a signed series, with `clip_negatives=False` ([ADR-0019](../../docs/adr/0019-energy-module-api-and-aggregation.md)). The same surface takes the beta distribution, the bounded [0, 1] family: it fits the interior values by the method of moments and treats the exact 0s and 1s as point masses at the boundaries ([ADR-0024](../../docs/adr/0024-beta-distribution-for-bounded-series.md)). `spei()` alone also takes the log-logistic (generalized logistic, [ADR-0016](../../docs/adr/0016-log-logistic-distribution-for-spei.md)) and the `gev` (generalized extreme value, fitted by Hosking's L-moments, with its shape equal to SciPy's `genextreme` `c`; [ADR-0028](../../docs/adr/0028-distribution-suitability-contracts.md)); a step whose L-moments are invalid for either has no fit and is missing.
_Avoid_: pearson3 (this spelling only appears in test-fixture filenames, not in API/domain language)

**Distribution Family**:
One `Distribution`'s own math: its parameter names, how a Calibration Period sample fits them, its continuous CDF, inverse CDF and log-density, and which fitted parameters are usable. It holds no data. A fitted distribution is a family plus what was fitted over a Calibration Period, which `compute.FittedDistribution` holds: the fitted parameters or, for the empirical distribution, which has none, the Calibration Period sample itself. The families live in one private table, `climate_indices._distributions.FAMILIES`, so a `Distribution` member whose entry builds no fit cannot build one (#1832). SPAI's `t_location_scale` and `normal` are those members: their entries hold only their math (the CDF, the log-density and a fit of every column of a pooled block), so every surface that builds a `compute.FittedDistribution` or scores candidates rejects them (#1834). SPAI uses them to fit and standardize its pooled anomalies. `suitability.pit_uniformity()` accepts both families when the caller supplies probabilities; it does not fit a distribution.

**Boundary Mass**:
Probability held by exact boundary values: the Probability of Zero (gamma, Pearson Type III, beta) and the Probability of One (beta). A family's continuous CDF `F` covers the values between the boundaries, and the masses are mixed in as `p0 + (1 − p0 − p1)·F(x)` ([ADR-0015](../../docs/adr/0015-zero-handling-in-standardized-indices.md), [ADR-0024](../../docs/adr/0024-beta-distribution-for-bounded-series.md)).
_Avoid_: zero inflation (it names only the lower mass)

**Probability of Zero**:
The empirical fraction of zero-valued observations at a given calendar time step, tracked separately because precipitation (and P−PET series for SPEI) can be exactly zero, which the continuous Gamma/Pearson distributions can't represent directly. Mixed into the fitted CDF so zero-precipitation periods still get a well-defined standardized value. Both distributions count it over the Calibration Period's non-missing values ([ADR-0015](../../docs/adr/0015-zero-handling-in-standardized-indices.md)), and both read a caller's own value from `fitting_params["prob_zero"]`. A gamma step with no non-missing calibration value has no defined zero mass (NaN), and its zeros are NaN.

**Probability of One**:
The empirical fraction of observations equal to exactly 1 at a given calendar time step, the upper-boundary mirror of the Probability of Zero and the beta distribution's second point mass. The beta transform mixes both masses in as `p0 + (1 − p0 − p1)·F(x)` and reads this one from `fitting_params["prob_one"]`; a beta step with no non-missing calibration value has no defined mass at either boundary, and its boundary values are NaN (#1169, [ADR-0024](../../docs/adr/0024-beta-distribution-for-bounded-series.md)).
_Avoid_: upper mass (that is the mass itself, not its probability)

**Zero Handling**:
Where a zero accumulation is placed within the Probability of Zero `p0`, chosen by the keyword-only `zero_handling` of `spi()`, `standardized_index()`, and the gamma, Pearson, and beta transforms. `"classic"` (the default) scores a zero `Φ⁻¹(p0)`, the top of the zero mass, unless a Pearson Type III support-limit mask overrides it; `"center_of_mass"` scores it `Φ⁻¹(p0 / 2)` (Stagge et al., 2015); `"mean_zero"` scores it `−φ(Φ⁻¹(p0)) / p0` (Allen & Otero, 2024), the conditional mean of the zero mass. Only steps whose effective `p0` lies strictly between 0 and 1 move, so a Pearson step whose fit failed (fewer than four non-zero calibration values) keeps the classic score. The beta distribution applies the mode to both boundary masses, mirroring the upper placement about 1/2 ([ADR-0024](../../docs/adr/0024-beta-distribution-for-bounded-series.md)). In those three scores, Pearson Type III reads `m = p0 + (1 − p0)·F(0)` in place of `p0`, so its zero mass also holds any fitted probability below zero (`m = p0` without a usable fit). Whether a zero moves still depends on `p0` itself: a step with `0 < p0 < 1` moves even where `m = 1` (ADR-0015, decision 10). It is a transform choice, not a fit result, so it is never stored in `fitting_params`. SPEI (whose offset P − PET series has no physical zero mass) and EDDI (non-parametric, with no `p0`) do not take it.
_Avoid_: zero placement, zero method

**Aggregation**:
How each time step's Timescale window is combined before fitting, chosen by the keyword-only `aggregation` of `standardized_index()`: `"sum"` (the default, and what SPI and SPEI do) accumulates the window, `"mean"` averages it, which keeps a bounded series such as a capacity factor in its own range ([ADR-0019](../../docs/adr/0019-energy-module-api-and-aggregation.md)). A window holding a missing value is missing under either. Independent of the Distribution.
_Avoid_: Accumulation (the sum case only)

**Run (Run Theory)**
A maximal contiguous sequence of time steps on one side of a threshold, found by `runs.identify_runs()` and returned as a `RunSet`. A run's *duration* is its length in time steps, its *magnitude* the sum of absolute deviations from the threshold, its *intensity* the magnitude per time step, its *peak* the most extreme value on the run's side (minimum for below, maximum for above), and its *interarrival* the steps from one run's start to the next run's start. Direction is explicit (`"below"`/`"above"`), never inferred from the threshold's sign; NaN and masked values terminate a run. A drought event, a wet event, and a KBDI drought spell (``direction="above"``, since KBDI rises in drought) are all runs on different series.

**Pooling**:
Joining successive runs across at most `max_gap` non-missing steps, disabled by default. Missing values always separate events. Pooled duration includes the gaps, magnitude excludes them, and intensity divides magnitude by elapsed duration. Minimum-duration filtering follows pooling.

**Run Statistics**:
The events and period summaries that `runs.summarize_runs()` and `energy.energy_drought_events()` return as a `RunStatistics`. Each complete event belongs to its onset period. Summary *frequency* is event count divided by the period's non-NaN, unmasked input count, not a fraction of time in an event or an annual rate. Frequency is NaN without valid observations; count, total duration, and maximum magnitude are zero without events.
_Avoid_: Spell (the Palmer/KBDI-specific name for a run; keep it in those contexts, not for the generic primitive)

### Indices

**SPI (Standardized Precipitation Index)**:
A meteorological drought indicator that standardizes accumulated precipitation, at a chosen timescale, against its long-term calibration-period distribution.
_Avoid_: Precipitation index

**SPEI (Standardized Precipitation Evapotranspiration Index)**:
The same standardization methodology as SPI, but applied to accumulated (precipitation − PET) instead of precipitation alone — captures both moisture supply and atmospheric demand.

**PNP (Percentage of Normal Precipitation)**:
Each timescale-accumulated value divided by the average ("normal") value for that same calendar time step over the calibration period. The output is a dimensionless ratio: 1.0 means 100% of normal, and 0.5 means 50%. Not distribution-fitted or standardized — a simpler ratio-to-normal measure, distinct from SPI/SPEI.
_Avoid_: Percent of Normal Precipitation (this wording appears in the CF metadata registry's `long_name`; prefer "Percentage of Normal Precipitation" / PNP for consistency with the public API and function name)

**EDDI (Evaporative Demand Drought Index)**:
A non-parametric drought index (NOAA PSL methodology) built from accumulated PET: values are ranked within each calendar period of the calibration window, ranks become cumulative probabilities, and probabilities become z-scores.
EDDI is evaporative-demand drought (`climate_indices.drought.eddi`, also `climate_indices.eddi`); the distinct Effective Drought Index (EDI) uses effective precipitation in the flood family (`climate_indices.flood.edi`).

### Palmer family

**PDSI (Palmer Drought Severity Index)**:
The primary Palmer water-balance drought index — a recursive monthly severity measure derived from the Z-Index.

**PHDI (Palmer Hydrological Drought Index)**:
A Palmer-family index tracking established ("backed-out") drought or wet-spell severity, distinct from PDSI's more immediately responsive value; falls back to the PDSI value when no spell is established.

**PMDI (Palmer Modified Drought Index)**:
A Palmer-family index that is a probability-weighted blend of the incipient wet/dry indices and the established severity index, meant to respond faster than PHDI while being less erratic than PDSI alone.

**Palmer Z-Index**:
A monthly moisture-anomaly index — the weighted difference between actual precipitation and CAFEC precipitation — that drives the recursive PDSI/PHDI/PMDI calculations.
_Avoid_: Moisture anomaly index (informal synonym used in one comment; prefer Z-Index)

**scPDSI (Self-calibrated Palmer Drought Severity Index)**:
The Wells et al. (2004) self-calibrating variant of PDSI, which recalibrates duration factors and the K-prime (K′) climate characteristic per location instead of using fixed national constants. K-prime is distinct from the standard K-Factor defined below. It is available through the NumPy API as `drought.palmer.scpdsi()` and through the CLI's `--index palmers` path, which writes it as `<output_file_base>_scpdsi.nc` alongside the four standard outputs. It is experimental: a later release may change its results. It was written from the papers, and `docs/design/scpdsi-clean-room-spec.md` records the choices they leave open.

**CAFEC (Climatically Appropriate For Existing Conditions)**:
Per-calendar-month calibration coefficients (alpha, beta, gamma, delta) computed from calibration-period water-balance sums, representing the precipitation/moisture terms "appropriate" for that location's climate — actual conditions are compared against CAFEC to produce the Z-Index.

**Available Water Capacity (AWC)**:
A location's total soil moisture-holding capacity, in inches, split into a fixed top-layer capacity and a variable underlying-layer capacity. Supplied as an external input per location (e.g. per climate division), not computed.

**K-Factor (Climate Characteristic)**:
Monthly weighting factors that convert the raw CAFEC moisture departure into the Z-Index, calibrated to make Z-Index values comparable in severity across different climates.

**Duration Factors (m, b)** and the **duration-factor weighting fraction (c)**:
The slope and intercept of the line that maps a spell's accumulated Z-Index onto PDSI severity: Palmer's (1965) national defaults for standard PDSI, overridable through `pdsi()`'s `fitting_params`, and fitted per location by scPDSI. The same pair implies the duration-factor weighting fraction `c`, the share of previously accumulated severity each recursion carries forward (`c = b / (m + b)`, equivalently `1 - m / (m + b)`), while the current period's Z-Index enters divided by `m + b`. scPDSI's own code uses Palmer's equivalent pair p = `c` and q = `1 / (m + b)`. The expressions are not guaranteed bit-identical, so each recursion keeps its own. Distinct from the K-Factor weighting factors above, which weight the Z-Index rather than the accumulated severity.

### PET (Potential Evapotranspiration)

**PET (Potential Evapotranspiration)**:
The atmospheric moisture-demand quantity — how much water would evaporate/transpire under unlimited moisture availability — used as an input to SPEI and EDDI.

**Thornthwaite Method**:
Monthly PET estimated from mean air temperature and day length, via a temperature-derived heat index (Thornthwaite, 1948).

**Hargreaves Method**:
Daily PET estimated from min/max/mean temperature and extraterrestrial radiation (Hargreaves, 1985; FAO-56 eq. 52).

**Penman-Monteith Method**:
Daily PET (reference evapotranspiration, ETo) from the full FAO-56 energy-balance and aerodynamic equation, driven by temperature, humidity, wind speed, solar radiation, and elevation (Allen et al., 1998; FAO-56 eq. 6).

### Fire family

Fire-weather and fuel-dryness indices live in the namespaced `fire` package (`from climate_indices import fire`), never as unqualified package functions — see [ADR-0005](../../docs/adr/0005-fire-module-api.md) and the [fire subsystem design](../../docs/design/fire-subsystem.md).

**FFWI (Fosberg Fire Weather Index)**:
A dimensionless, weather-only, elementwise fire-weather index from temperature, relative humidity, and wind speed; computed by `fire.fosberg_ffwi()`.

**HDW (Hot-Dry-Windy Index)**:
The vapor pressure deficit times wind speed, maximized over the lowest 500 m above ground level of a vertical profile; computed by `fire.hot_dry_windy()` in hPa m s⁻¹.

**Haines Index (Lower Atmosphere Severity Index)**:
A dimensionless, state-free score in [2, 6] of one lower-atmosphere layer's stability and moisture — its lapse rate plus its dewpoint depression — computed by `fire.haines_index()` from the pressure levels its `variant` (`"low"`, `"mid"`, or `"high"`) names, or by `fire.haines_index_from_profile()`, which interpolates profiles to those levels and selects the variant from a terrain elevation field. Carries no wind term; HDW was developed in part to supply it.

**KBDI (Keetch-Byram Drought Index)**:
A daily recursive measure of cumulative moisture deficiency in deep duff and upper soil layers, on a 0–800 scale of hundredths of an inch (0–203.2 mm metric), from precipitation, daily maximum temperature, and mean annual precipitation; computed by `fire.kbdi()`. Moisture loss reverses only through net rain: consecutive rainy days form one wet spell, and only rain above its first 5.08 mm (0.20 in) reduces the index. A fire-danger index, not a standardized drought index like SPI or SPEI.

**FFMC (Fine Fuel Moisture Code)**:
The daily recursive moisture content of fine surface litter and other fine fuels, from noon temperature, relative humidity, 10 m wind speed, and 24-hour rain; computed by `fire.ffmc()`. A dimensionless code in [0, 101] and the base of the CFFWIS moisture codes.

**DMC (Duff Moisture Code)**:
The daily recursive moisture content of loosely compacted organic layers of moderate depth, from noon temperature, relative humidity, and 24-hour rain; computed by `fire.duff_moisture_code()`. Drying scales with the month- and latitude-dependent effective day length, and the dimensionless code is floored at zero with no upper bound.

**DC (Drought Code)**:
The daily recursive moisture content of deep, compact organic layers, from noon temperature and 24-hour rain; computed by `fire.drought_code()`. Potential evapotranspiration scales with the month- and latitude-dependent day length, and the dimensionless code is floored at zero with no upper bound. The CFFWIS component only, distinct from SPI, SPEI, PDSI, and the other drought indices.

**CFFWIS (Canadian Forest Fire Weather Index System)**:
The Canadian Forest Service's fire-weather system, computed by `fire.cffwis()`: the three moisture codes `fire.ffmc()` (FFMC), `fire.duff_moisture_code()` (DMC), and `fire.drought_code()` (DC), then the behavior indices ISI, BUI, FWI, and DSR. `fire.cffwis()` threads all three moisture codes through one daily pass and can return any requested subset of the seven outputs.

**ISI (Initial Spread Index)**:
A dimensionless, state-free CFFWIS behavior index of the expected rate of fire spread immediately after ignition, from FFMC and 10 m wind speed; computed by `fire.initial_spread_index()`.

**BUI (Buildup Index)**:
A dimensionless, state-free CFFWIS behavior index of the fuel available for spreading, from DMC and DC; computed by `fire.buildup_index()`.

**FWI (Canadian Fire Weather Index)**:
A dimensionless, state-free CFFWIS behavior index combining ISI and BUI; computed by `fire.cffwis_fwi()`. Distinct from the Fosberg Fire Weather Index (FFWI).

**DSR (Daily Severity Rating)**:
The `0.0272 * FWI ** 1.77` transform of the Canadian FWI that makes seasonal averaging meaningful; computed by `fire.daily_severity_rating()`.

### Power-system reliability

**Interruption Record**:
An event log of power losses, with event identifiers, start times, durations, and interrupted-customer counts.
Distinct events can overlap in time without being duplicates.

**Sustained Interruption**:
A power loss that lasts longer than the declared duration threshold, which defaults to five minutes.
A momentary interruption lasts at most that threshold, including exactly five minutes under the default convention.

**Grouped Momentary Event**:
One momentary interruption event assembled from the reclosing operations of one device within a grouping window.
Rows with no `device_id` column or a null device identifier group by time with other unknown-device rows.
This library convention can combine distinct unknown devices.
Its start is the first operation's start and its end is the latest operation's end, so its elapsed duration includes the gaps between operations and can exceed the classification threshold.
Its momentary classification comes from its member operations, not from that span.

**Served-Customer Count**:
The positive average number of customers served during a reporting period.
It is the denominator for customer-weighted reliability indices, not the sum of interrupted customers.

**Reporting Period**:
The explicit time interval over which reliability events and customer counts apply.
Its duration uses actual elapsed hours, not a fixed annual multiplier.

### Compound hazards

**Declared Hazard**:
A source with an explicit cadence, input scale, threshold, and direction.
`compound.harmonize()` accepts fitted probability values with strict comparisons or Boolean indicators with separate observation validity.
For physical indicators, the source manifest records the original threshold and comparator.
A declaration does not establish a valid distribution fit.

**Aligned Hazards**:
The `AlignedHazards` result stores Boolean exceedance and validity on a shared Gregorian cadence grid.
Unknown observations retain their positions and remain invalid, not non-occurrences.
Daily-to-monthly reduction applies `any` or `all` to indicators and requires every civil day to be observed.
The library never expands monthly values to days.

**Complete-Case Support**:
The dates where every source selected for a joint statistic is observed.
`n_valid`, all marginal counts, and the joint count use this same support.
The count unit is a cadence step, not a run or an independent event.

**Likelihood Multiplication Factor (LMF)**:
The observed joint frequency divided by the product of observed marginal frequencies on the same Complete-Case Support.
It is nonnegative. Positive marginals with no joint occurrence give zero; a zero marginal makes LMF undefined.
`LMF = 1` does not establish independence, and a pooled LMF is not an average of monthly LMFs.

**Eligible Anchor**:
An observed conditioning-source step whose complete inclusive target-response window is observed.
`conditional_probability()` counts at most one response per positive anchor and excludes incomplete or unknown horizons.
It describes a time-step association, not causality or an event-onset conversion probability.

**Compound Event Pair**:
Two source runs whose intervals overlap or whose sequential lag meets the declared window.
Concurrent pairs report the intersection; sequential pairs report `lag = B.start - A.end`, so adjacency has lag one.
Unknown bridges cannot establish sequential matches. Pair counts are not independent observations.

**Inference Support**:
Each cell's longest contiguous segment of complete observed calendar years, with the earliest segment selected on a tie.
`bootstrap_dependence()` reports its `estimate` on this monthly support and `full_record_estimate` on all eligible original observations.
Synthetic screening evidence has a narrow scope; see [VALIDATION.md](../../VALIDATION.md#compound-bootstrap-characterization).
Daily inference remains unsupported.

### Reliability family

Power-system distribution reliability indices computed from an interruption
event log and an average served-customer count, in the `reliability` package
(`from climate_indices import reliability`). These are distribution-reliability
indices, **not resilience metrics**: they measure past interruptions, not how a
system withstands a hazard. The EPRI Climate READi forward-looking metrics
(CORi, LORi, DORi) need fragility curves the library does not model
([ADR-0026](../../docs/adr/0026-reliability-module-api-and-conventions.md)).
See [the reliability algorithm reference](../../docs/algorithm_refs/reliability.md)
for equations and units.

**SAIFI (System Average Interruption Frequency Index)**:
Sustained customer interruptions per served customer per reporting period,
`CI / N_T`. A frequency, never per year.

**SAIDI (System Average Interruption Duration Index)**:
Sustained interruption minutes per served customer per reporting period,
`CMI / N_T`. Divide by 60 for `SAIDI_hours`.
_Avoid_: Average outage duration (ambiguous: CAIDI is the per-interruption average)

**CAIDI (Customer Average Interruption Duration Index)**:
`CMI / CI`, the customer-weighted average restoration time in minutes per
customer interruption. Independent of the served-customer count. NaN when no
sustained customer interruption exists.
_Avoid_: SAIDI per interruption (the identity is mathematical, not the definition)

**MAIFI_E (Momentary Average Interruption Event Frequency Index)**:
Momentary interruption events per served customer per reporting period.
Counts supplied rows as events and honours the caller-set
`momentary_event_excluded` flag. Distinct from MAIFI, the device-operation form.

**MAIFI (Momentary Average Interruption Frequency Index)**:
Device operations per served customer per reporting period, reported only when
the record supplies per-event `device_operations` and no momentary row leaves
it unknown.

**ASAI (Average Service Availability Index)**:
The dimensionless available fraction `1 - (SAIDI / 60) / H` in [0, 1], never a
percentage. `None` without a reporting period and NaN when interruption time
exceeds the reporting exposure.

**Customer Interruptions (CI)**:
The shared accumulator `CI = sum(N_i)` over sustained rows. Each row
contributes its own customer count; the library never deduplicates customers
or merges step-restoration rows.

**Customer Minutes Interrupted (CMI)**:
The shared accumulator `CMI = sum(r_i * N_i)` over sustained rows, in
customer-minutes. `SAIDI = CMI / N_T` and `CAIDI = CMI / CI`.

**Sustained Interruption**:
An interruption whose duration is strictly above the threshold (default five
minutes). Sustained rows feed SAIFI, SAIDI, CAIDI, ASAI, and `outage_count` by
default; `exclude_planned=True` removes planned sustained rows from all of
them.

**Momentary Interruption**:
An interruption whose duration is at or below the threshold, including zero
duration. Momentary rows feed MAIFI_E, MAIFI, and `momentary_outage_count`, and
contribute nothing to the sustained metrics.

**Reporting Period (Exposure)**:
The elapsed hours a result covers, supplied as `period_hours` or derived from
`period_start` and `period_end`. Actual hours, leap-aware and
daylight-saving-aware. Partial periods are never annualized, so results from
periods of different lengths are not comparable.

**Major Event Day**:
A day whose daily SAIDI strictly exceeds the IEEE 1366 threshold
`exp(alpha + 2.5 beta)`, fitted by `major_event_day_threshold()` to a
caller-supplied daily-SAIDI history of up to five years. An interruption
accrues to the day it begins. Removing Major Event Days is opt-in through
`major_event_threshold`; the default result is unfiltered, and filtered and
unfiltered results are not comparable.

### Statistics

**L-Moments**:
Linear-combination-of-order-statistics summary measures of a sample's location, scale, and skew — used here as a more robust alternative to conventional moments for fitting the Pearson Type III distribution.

### Gridded execution

**Spatial Block** (spelled time-major in code):
A gridded input array shaped `(time, *cells)` — the time axis first, every trailing axis an independent cell — that the fitting-based indices scale, fit, and transform in one pass. Any array with three or more dimensions is read this way; 1-D input stays a series and 2-D input stays the legacy `(years, periods)` layout. The one ambiguous shape is a block whose first cell axis is a calendar period length (12, 366, or 8784), which is indistinguishable from a `(years, periods, *cells)` array; that shape has to be declared with `spatial_time_major=True`, which `xarray_adapter` sets for every block it packs. See [ADR-0009](../../docs/adr/0009-spatial-block-declaration.md).
_Avoid_: time-major block (the code spelling, not the prose term)

**Spatial Kernel**:
An index whose NumPy core accepts a Spatial Block, declared per index with `spatial_kernel=True` at its adapter call site, or by an entry point that owns its `xr.apply_ufunc` call (`pet_thornthwaite`/`pet_hargreaves`, `pdsi`). Such an index runs one `xr.apply_ufunc` call per non-core block instead of one per grid cell; indices whose cores still loop over cells keep the Per-Cell Path.

**Per-Cell Path**:
The alternative dispatch, `xr.apply_ufunc(..., vectorize=True)`, which calls the kernel once per grid cell over 1-D time series. Still used for inputs with a single non-core dimension. scPDSI has no adapter entry point at all and stays on the per-location NumPy path ([ADR-0011](../../docs/adr/0011-palmer-spatial-block-and-per-location-scpdsi.md)).

### Input validation

**Input Type**:
The array backend a computation's inputs arrive in — NumPy-coercible (ndarray, list, tuple, scalars) or `xarray.DataArray` — classified by `validation.detect_input_type()` for adapter dispatch. Says nothing about how a dataset is stored.

**Dataset Layout**:
The storage layout a NetCDF dataset's data variables follow — `grid` (lat/lon), `divisions` (US climate division IDs), or `timeseries` — together with the dimension orders each one accepts: `validation.detect_dataset_layout()` classifies it and `validation.expected_dimensions()` reports the orders, including the time-free ones a per-location companion such as available water capacity uses. The CLI validates its inputs against this contract. Distinct from Input Type: a grid dataset read into NumPy arrays is still `InputType.NUMPY`. The CLI's shared-array transport copies values in storage order and its kernels index the time axis at a fixed position, so a `grid` data variable has to be stored `(lat, lon, time)` and a `divisions` data variable `(division, time)`. The layout contract is wider than the transport: it also accepts a time-major `grid` or `divisions` variable for the xarray-backed KBDI path, which never enters the transport.
_Avoid_: Input type (that term names the array backend above)

### Metadata & provenance

**Fixture Provenance**:
A schema-validated JSON record (source, URL, download date, checksum, tolerance) accompanying each external reference/validation dataset in `tests/fixture/`, proving the data hasn't silently changed since it was downloaded. A testing/QA concept, not something attached to library outputs.
_Avoid_: Provenance (ambiguous alone — see also Output Provenance)

**Output Provenance**:
This metadata records how an output was produced.
It includes `climate_indices_version`, `climate_indices_git_commit`, a CF-style `history` line, and the strict-JSON `climate_indices_provenance` record.
The record describes software identity, backend, effective parameters, input metadata, and upstream lineage (`climate_indices.provenance`, [provenance reference](../../docs/provenance.md), #1470).
Xarray DataArrays and CLI NetCDF variables store it per variable; compound-hazard Dataset routes store it only on the Dataset.
`read_provenance()` accepts a DataArray or Dataset and reads its own attributes.
For compound-hazard Dataset routes, use `read_provenance(result)`, not `read_provenance(result[variable])`.
Output Provenance concerns results, unlike Fixture Provenance and the Explorer's planned Output Provenance Manifest.
_Avoid_: Provenance (ambiguous alone — see also Fixture Provenance)

**CF Standard Name Omission**:
Policy: library adapters that use `CF_METADATA` set `standard_name` only when the CF standard name table defines that quantity. Today, only heating degree days, cooling degree days, and hub-height wind speed have registered standard names. Other registered outputs (SPI, SPEI, PDSI, etc.) omit `standard_name`; these adapters never inherit the input's name.

`build_output_attrs()` and the public `xarray_adapter` extension interface accept caller-supplied metadata without validating standard names. When `cf_metadata=None`, they preserve an input `standard_name`. These extension paths are outside the registry policy.

**CF Range Omission**:
Policy: `build_output_attrs()` never copies an input's `valid_min`, `valid_max`, `valid_range`, or `actual_range` to an output.
These attributes describe the input values. A CF reader can mask output values that fall outside the input's valid range.
Unlike `standard_name`, these attributes are omitted even when `cf_metadata=None`.
The output carries range attributes only when `cf_metadata` or the adapter declares them.
A range the caller declares in `cf_metadata` (`valid_min`, `valid_max` or `valid_range`) replaces the Declared Output Range; the decorator never merges the two.

**Declared Output Range**:
The `valid_min` and `valid_max` bounds the registry declares for an output, held in `cf_metadata_registry` (`_DECLARED_RANGES`, read through `declared_range`) and keyed by the output's `CF_METADATA` key. Each is a bound its kernel guarantees.
The xarray adapter, the CLI and the compound adapters all read this table, so one index carries one range on every surface. The CLI converts the bounds to storage units for packed NetCDF variables.
SPI, SPEI and SPAI are clipped to ±3.09 (probability scale 0 to 1, bounded scale -1 to 1). Thornthwaite PET and the compound likelihood multiplication factor have `valid_min` 0 and no maximum. The other compound frequencies span 0 to 1. PNP declares no range because the kernel can return negative ratios from signed precipitation.
A key absent from the table declares no range, which does not mean the kernel is unbounded: EDDI and `standardized_index` clip to ±3.09 but declare none. The Palmer outputs declare none, because NCEI's own values reach 13.79 (PDSI, PHDI, PMDI) and 19.74 (Z-index), and a CF reader honouring `valid_max` would mask them.
_Avoid_: valid range (an input's range is never an output's; see CF Range Omission)

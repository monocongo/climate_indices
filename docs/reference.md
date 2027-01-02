# Reference

API, command-line, formula, and error-lookup material. For background on the
indices themselves, see {doc}`explanation`.

```{contents}
:backlinks: none
:local: true
```

```{toctree}
:maxdepth: 1

algorithm-reference
provenance
rust-numerical-contract
data_requirements
error-reference
xarray_compatibility
research/nclimgrid-acquisition-and-redistribution
deprecations/index
release-notes-3.4.1
release-notes-3.4.0
release-notes-3.3.0
release-notes-3.2.0
release-notes-3.1.1
release-notes-3.1.0
release-notes-3.0.0
```

## Scientific validation and vocabulary

The validation record — what is verified against which reference, and the known
gaps — is in
[VALIDATION.md](https://github.com/monocongo/climate_indices/blob/main/VALIDATION.md).
The core-library vocabulary these pages and the code use is defined in
[src/climate_indices/CONTEXT.md](https://github.com/monocongo/climate_indices/blob/main/src/climate_indices/CONTEXT.md).

## Command-line interface

The installation provides the `climate_indices` command, with
`process_climate_indices` retained as an alias. It computes one or more climate
indices from gridded NetCDF datasets, single-location time-series NetCDF
datasets, and US climate division NetCDF datasets. Palmers and 'all' require
available water capacity, which is supported only for gridded and US climate
division data, so they cannot be computed from single-location time-series
input. (The separate `spi` script
was removed in 3.0.0 -- see
{doc}`deprecations/api-changes`.)

The command is run from a bash shell, i.e.

`$ climate_indices <options>`

The options are described below:

```{list-table}
:header-rows: 1
:widths: 30 70

* - Option
  - Description
* - index
  - Which of the climate indices to compute (required). Valid values are 'spi', 'spei', 'pnp', 'scaled', 'pet', 'palmers', 'kbdi', 'pe', 'edi', 'flood_index', 'api', 'hdd', 'cdd', 'edd', 'wind_profile', 'srepi', 'demand_index', 'srli', and 'all'. 'scaled' indicates all three scaled indices (SPI, SPEI, and PNP) and 'palmers' indicates all Palmer indices (PDSI, PHDI, PMDI, Z-Index, scPDSI). scPDSI is [experimental](algorithm_refs/palmer.md). KBDI and the flood indices (effective precipitation 'pe', the Effective Drought Index 'edi', the Flood Index 'flood_index', and the Antecedent Precipitation Index 'api') are only available via their own values, not 'all'. The flood indices show flood potential, not flooding. The heating, cooling, and energy degree days ('hdd', 'cdd', and 'edd') and the hub-height wind speed ('wind_profile') are also only available via their own values; {doc}`workflow-examples` shows the options they take.
* - periodicity
  - The periodicity of the input dataset files (required). Valid values are 'monthly', 'daily', and 'hourly'. Only 'srepi', 'demand_index', and 'srli' accept 'hourly'; they also accept 'monthly' and 'daily'. These three indices require their own **index** selection; 'all' excludes them.

    **NOTE**: SPI, SPEI (with a PET input), PNP, and KBDI accept daily inputs; KBDI, the flood indices, and the degree days ('hdd', 'cdd', and 'edd') require daily inputs. Palmers and 'all' require monthly inputs.
* - netcdf_precip
  - Input NetCDF file containing a precipitation dataset. Required when **index** is 'spi', 'spei', 'pnp', 'scaled', 'palmers', 'kbdi', 'pe', 'api', or 'all', and for 'edi' and 'flood_index' unless **netcdf_pe** is provided instead. Not applicable to the other indices. Requires the use of **var_name_precip** in conjunction so as to identify the NetCDF's precipitation variable.
* - var_name_precip
  - Name of the precipitation variable within the input precipitation NetCDF.
* - netcdf_temp
  - Input NetCDF file containing a temperature dataset, required for PET, KBDI, and the degree days ('hdd', 'cdd', and 'edd'). For KBDI this dataset must contain daily maximum temperature, and for the degree days daily mean temperature. If specified in conjunction with an index specification of SPEI, Palmers, 'scaled', or 'all' then PET will be computed and written as a side effect, since these indices require PET. This option is mutually exclusive with **netcdf_pet/var_name_pet**, as either temperature or PET is required as an input (but not both) when computing SPEI, Palmers, 'scaled', or 'all'. Requires the use of **var_name_temp** in conjunction so as to identify the NetCDF's temperature variable.
* - var_name_temp
  - Name of the temperature variable within the input temperature NetCDF.
* - netcdf_pet
  - Input NetCDF file containing a PET dataset. SPEI, Palmers, 'scaled', and 'all' require either this option or **netcdf_temp/var_name_temp** as a PET source, so the two are mutually exclusive (provide exactly one of them). Requires the use of **var_name_pet** in conjunction so as to identify the NetCDF's PET variable.
* - var_name_pet
  - Name of the PET variable within the input PET NetCDF.
* - netcdf_awc
  - Input NetCDF file containing available water capacity, required for Palmers and 'all'. Requires the use of **var_name_awc** in conjunction so as to identify the NetCDF's AWC variable.
* - var_name_awc
  - Name of the available water capacity variable within the input AWC NetCDF.
* - netcdf_pe
  - Input NetCDF file containing effective precipitation (PE), as written by **index** 'pe'. Applicable only when **index** is 'edi' or 'flood_index', which otherwise compute PE from **netcdf_precip** and write it as `<output_file_base>_pe.nc`. This option is mutually exclusive with **netcdf_precip**, since there is no way to determine which to use (provide exactly one of them). Requires the use of **var_name_pe** in conjunction so as to identify the NetCDF's PE variable.
* - var_name_pe
  - Name of the effective precipitation variable within the input PE NetCDF.
* - year_start_month
  - Calendar month (1-12) on which each year of annual maxima starts. Required when **index** is 'flood_index', and applicable only then.
* - api_k
  - Daily decay constant of the Antecedent Precipitation Index, strictly between 0 and 1. Required when **index** is 'api', and applicable only then.
* - kbdi_units
  - Units of the KBDI input and output values. Valid values are 'metric' (millimeters and degrees Celsius; default) and 'imperial' (inches and degrees Fahrenheit, with output in hundredths of an inch). Applicable only when **index** is 'kbdi'.
* - kbdi_initial
  - Initial KBDI value. Default value is 0.0. Applicable only when **index** is 'kbdi'.
* - chunksizes
  - Chunking of the written output file, not of the computation: 'none' (default) lets the writer choose the output layout, and 'input' uses the on-disk chunks of the first input variable that reports chunk sizes without being explicitly contiguous (for KBDI, PE, and API, the precipitation variable's chunks; for EDI and the Flood Index, the PE variable's). The copied chunks are reordered to the output's dimension order and trimmed to its shape, and are ignored, with a warning, when that variable's dimensions don't match the output's.
* - pack
  - EXPERIMENTAL, off by default. Writes each floating-point output variable zlib-compressed: as int16 with a 1e-4 **scale_factor** when every value lies within +/-3.2767, at most 5e-5 from the computed value, and as float32 otherwise, including a variable holding +/-inf. Without it the output keeps its default float64 encoding. A PET or PE file that a later index in the same run reads is written unpacked, so the flag never changes computed values. A Dask-backed output is computed twice, once to range its values and once to write them.
* - output_file_base
  - Base file name for all output files (required).

    Each computed index will have a corresponding output file whose name will begin with this base name plus the index's abbreviation plus a timescale (if applicable), connected with underscores, plus the '.nc' extension. For example for SPI at 3-month scale the resulting output files will be named **<output_file_base>_spi_gamma_03.nc** and **<output_file_base>_spi_pearson_03.nc**. A non-default **output_scale** adds its name to the file and variable, for example **<output_file_base>_spi_gamma_03_probability.nc**. Hourly energy outputs include **_hourly** after the Timescale, for example **<output_file_base>_srepi_24_hourly_probability.nc**. Daily and monthly energy output names remain unchanged.
* - scales
  - Timescales over which the PNP, SPI, SPEI, SREPI, standardized demand index, and SRLI values are computed. Required when the **index** argument is 'spi', 'spei', 'pnp', 'scaled', 'srepi', 'demand_index', 'srli', or 'all'. The **periodicity** option specifies whether Timescales count months, days, or hours. Only the three standardized energy indices accept hours.

    **NOTE**: When used for US climate divisions processing this option specifies month scales
* - output_scale
  - Output convention for the standardized SPI, SPEI, SREPI, demand index, and SRLI values, applicable only to these indices. 'normal' (default) writes standard-normal z-scores; 'probability' writes the fitted cumulative probability in [0, 1] without clipping; 'bounded' writes its 2p - 1 mapping in [-1, 1]. In a mixed pipeline such as 'all' the other outputs ignore it. Each scale writes its own output files and variable names (see **output_file_base**).
* - calibration_start_year
  - Initial year of the calibration period. Required when the **index** argument is 'spi', 'spei', 'pnp', 'palmers', 'scaled', or 'all'. Optional for 'edi', 'flood_index', 'srepi', 'demand_index', and 'srli', and inferred from the input when omitted: EDI starts in the first year of the record, the Flood Index in the second, since effective precipitation is undefined for a record's first 364 days, and the energy indices start in the first year of the input.
* - calibration_end_year
  - Final year of the calibration period (inclusive). Required when the **index** argument is 'spi', 'spei', 'pnp', 'palmers', 'scaled', or 'all'. Optional for 'edi', 'flood_index', 'srepi', 'demand_index', and 'srli', and inferred from the input when omitted: the energy indices end in the last year of the input, complete or not, and EDI in the last complete calendar year. For the Flood Index it is the start year of the last complete annual period, as set by **year_start_month**.
* - multiprocessing
  - Valid values are 'all' (uses all available CPUs), 'single' (uses a single CPU), or 'all_but_one' (uses all CPUs minus one, and at least one). Default value is 'all_but_one'.

    For 'spi', 'spei', 'pnp', 'pet', 'palmers', 'scaled', and 'all' this sets the number of worker processes, and the number of Dask workers that read the input. The other indices read and compute through Dask, so it sets only the number of Dask workers. Dask workers are threads by default.

    Worker processes are counted from all CPUs of the host. Dask workers are counted from the CPUs the command may use, so a container's CPU limit or a CPU affinity mask lowers only their number.

    A Dask worker count you configured, for example with the **DASK_NUM_WORKERS** environment variable, is kept under 'all_but_one' and overridden by 'single' and 'all'.
```

Copy-and-adapt invocations are in {doc}`workflow-examples`.

## Public API — Index Functions

:::{note} The NumPy overloads are stable. The DataArray index overloads in `typed_public_api` are **Stable from 3.1.0**, including Dataset-returning functions, with one exception: `spai()`, added in 3.2.0, is **Beta** on both its NumPy and DataArray routes and emits `BetaFeatureWarning`. See {doc}`xarray_migration` for details.
:::

### climate_indices.drought

The drought facade exposes the same typed NumPy/DataArray function objects as the package root.
Import the facade with `from climate_indices import drought`.
Call `drought.spi()`, `drought.spei()`, or another entry below.
`HumidityInputs` and `RadiationInputs` are also the same classes at both paths.
For direct NumPy implementations, use `climate_indices.drought.indices` or `climate_indices.drought.palmer`.

The old public module paths are deprecated in 3.x and removed in 4.0.0.
`climate_indices.self_calibration` is the exception: it is already removed.
See {doc}`deprecations/api-changes`.
KBDI stays in `fire`, and EDI stays in `flood`.

```{eval-rst}
.. automodule:: climate_indices.drought
   :members: spi, spei, spai, pdsi, eddi, percentage_of_normal, pet_thornthwaite, pet_hargreaves, pet_penman_monteith, pci, standardized_index, fit_diagnostics, HumidityInputs, RadiationInputs
   :imported-members:
   :no-index:
```

### climate_indices.typed_public_api

```{eval-rst}
.. automodule:: climate_indices.typed_public_api
   :members:
```

### climate_indices.energy

NumPy degree-day, wind-resource, PV-resource, standardized-index (SREPI, demand, SRLI),
and event-statistics proxies describe climate conditions, not actual generation or load.
`pv_capacity_factor()` uses the fixed Jerez configuration and accepts mean
radiation in W m⁻². Callers convert accumulated SSRD by dividing by the interval
duration in seconds. It has no xarray/Dask adapter, and neither does
`wind_capacity_factor()`: both take arrays and return arrays without metadata.
`energy_drought_events()` reports run metrics and period summaries through the
generic run-theory utility, and returns a Dataset of period summaries plus one run
structure per cell for a gridded DataArray. The DataArray route for
`energy_drought_events()` remains Beta. The energy index and diagnostic APIs
have stable DataArray support from 3.1.0
([#1166](https://github.com/monocongo/climate_indices/issues/1166),
[#1174](https://github.com/monocongo/climate_indices/issues/1174)).
See {doc}`energy_applications` for scope and validation limits.

Validation status of each shipped energy index. [VALIDATION.md](https://github.com/monocongo/climate_indices/blob/main/VALIDATION.md)
records the tolerances, evidence, and known gaps.

| Index | Validation status |
| --- | --- |
| `heating_degree_days`, `cooling_degree_days`, `energy_degree_days` | Exact reference for the published cooling example; specification-level for heating and energy degree days |
| `hub_height_wind_speed`, `wind_shear_exponent` | Independent-implementation comparison on synthetic inputs; not observed-wind validation |
| `wind_capacity_factor` | Regression only; specification-level (no external numeric curve adopted) |
| `pv_capacity_factor` | Independent-implementation comparison for the power/temperature term; specification-level for the thermal model and clipping |
| `srepi`, `standardized_demand_index` | Independent-implementation comparison against R `SEI` 0.2.0 |
| `srli`, `residual_load` | Independent-implementation comparison against R `SEI` 0.2.0; specification-level for the subtraction |
| `energy_drought_events` | Regression only; specification-level (no external event catalogue adopted) |

```{eval-rst}
.. automodule:: climate_indices.energy
   :members:
   :imported-members:
```

(reliability-event-contract)=
### climate_indices.reliability

The reliability package validates and classifies interruption records and computes
SAIFI, SAIDI, CAIDI, MAIFI_E, MAIFI, ASAI, and outage counts from the event records.
It runs a seeded Monte Carlo simulation of component failures into the same metric path.
[ADR-0026](adr/0026-reliability-module-api-and-conventions.md) fixes the conventions
for those later tickets.
Import it with `from climate_indices import reliability`.

`classify_interruptions(events, *, threshold_minutes=5.0)` accepts a DataFrame,
a column mapping, or a sequence of row mappings. It returns a new DataFrame
in input order. It never changes the caller's table or removes events.
Durations strictly above five minutes are sustained by default.
Durations at or below five minutes are momentary, including zero duration.
An explicit type remains unchanged; a contradiction emits one `ClimateIndicesWarning`.
If the type is absent or null, classification uses the duration unless `grouped_momentary_event` is `True`.
In that case, classification uses `momentary`.
A row flagged `grouped_momentary_event` is exempt from that warning, because its
duration is an event span rather than an operation duration.

| Field | Contract |
| --- | --- |
| `event_id` | A unique, non-null string or integer. Booleans are invalid. |
| `start_time` | A non-null timestamp. |
| `duration` or `end_time` | Supply at least one complete column. Durations are finite, nonnegative minutes. End times cannot precede start times. |
| `customers_interrupted` | A nonnegative integer within int64 bounds. Floating-point counts, numeric strings, and Booleans are rejected, not converted. |
| `interruption_type` | Optional `sustained` or `momentary`. |
| `planned` | Optional Boolean. Absent or null values become `False`. Planned events remain included. |
| `device_id`, `cause` | Optional strings. Null values remain unknown. |
| `device_operations` | Optional nonnegative int64 integers. Nulls remain unknown in a nullable `Int64` column. An absent column stays absent. |
| `momentary_event_excluded` | Optional Boolean. Absent or null values become `False`. No association with sustained events is inferred. |
| `grouped_momentary_event` | This optional Boolean flag identifies a row assembled by `group_momentary_events()`. Null values become `False` when the column is supplied. If the column is absent, classification treats the flag as `False` and leaves the column absent. A flagged row has an authoritative type and an elapsed sequence span as its duration. |
| `component_ids` | Optional lists of string identifiers. These labels do not resolve connectivity. Nulls remain unknown. |

Normalization returns float64 duration arrays and int64 customer-count arrays.
It preserves exact integer counts, including counts above the float64 exact-integer range.
Missing or masked required values are errors.
Missing optional values include `None`, `pd.NA`, `pd.NaT`, NaN, and masked values.
Optional Boolean nulls use the documented defaults, not inferred status.
For DataFrames with optional integer nulls, use pandas nullable `Int64` rather than floating-point columns.

Timezone-aware timestamps become UTC. Timezone-naive timestamps remain naive.
A table cannot mix the two. Timestamps must fit `datetime64[ns]`.
When both duration sources exist, their absolute difference cannot exceed `1e-9` minutes.
Durations must form representable timestamp intervals.
Positive-duration intervals use half-open bounds: touching endpoints do not overlap.
All overlaps produce one `OverlappingEventsWarning` from `climate_indices.exceptions`.
Zero-duration events remain in the table and do not overlap other intervals.

Invalid fields raise `InvalidArgumentError` from `climate_indices.exceptions`.
Its `argument_name` names the field, such as `event_id`, `duration`, or `start_time`.
Unknown columns, including simulation-only `failure_rate`, `repair_time`, and topology edges,
are rejected. Simulation inputs are not part of this deterministic contract; they belong
to `simulate_reliability()`, which produces the event log the contract consumes.
The shipped [JSON Schema](https://github.com/monocongo/climate_indices/blob/main/src/climate_indices/reliability/event_schema.json)
checks JSON record structure. Runtime validation also checks identifier uniqueness,
calendar validity, timezone awareness, interval consistency, and customer bounds.
JSON timestamps use ISO 8601 strings; Python inputs also accept pandas and datetime timestamps.
JSON Schema treats `1.0` as an integer, but runtime count validation requires integer values without a floating-point dtype.

The shared internal metric-input validator additionally requires positive, finite
`total_customers`: the average served-customer count over the reporting period.
It can be fractional. No event count can exceed it.
Classification alone has no served-customer input and therefore does not enforce that upper bound.
The internal reporting-period validator accepts positive `period_hours` or explicit
`period_start` and `period_end`. Bounds must have matching timezone awareness and positive elapsed time.
A complete 2023 period has 8760 hours; a complete 2024 period has 8784 hours.
Timezone-aware periods use actual elapsed hours, including daylight-saving changes.
If hours and bounds are both supplied, they must agree within `1e-9` hours.
Without either input, the period remains undefined. Event timestamps never determine it.
Both validators support `reliability_indices()`. Neither is an additional public function.

`group_momentary_events(events, *, window_minutes=5.0, threshold_minutes=5.0)`
collapses raw momentary operation rows into one event per device and window.
Each event is anchored at the start of its first operation on one `device_id`.
A later operation joins when it starts at most `window_minutes` after the anchor;
the window never moves forward from the latest operation, and operations on
different devices never join. Rows with no `device_id` group only with other such
rows, which is a library convention and can merge distinct unknown devices.
The window is separate from the sustained-interruption threshold.
Each grouped row keeps the anchor `event_id`, `start_time`, and `device_id`, takes
the latest `end_time` and the elapsed anchor-to-end `duration`, and carries the
group's common customer count. Its `duration` is the complete sequence interval,
so it includes the gaps between operations and can exceed the threshold. The
helper sets `grouped_momentary_event` True, so a later classification keeps the
momentary type without a contradiction warning. A caller-supplied row without
that flag still warns when an explicit type contradicts its duration. Supplied
`device_operations` are summed, and an absent column stays absent.
A group whose operation ends after the window raises `InvalidArgumentError` naming
`momentary_event`; it is never split or silently extended.
A group whose operations interrupt different customer counts raises
`InvalidArgumentError` naming `customers_interrupted`, because row totals cannot
recover the distinct customers of an event. Equal counts are accepted under a
stated same-customer assumption. A group that mixes `momentary_event_excluded`
values raises `InvalidArgumentError` naming that field.
The helper cannot tell a second operation from a new reclosing sequence, so it
suits raw operation logs, not records that already hold whole sequences.

`reliability_indices(events, total_customers=None, *, exclude_planned=False, threshold_minutes=5.0, period_hours=None, period_start=None, period_end=None, major_event_threshold=None)`
returns a frozen `ReliabilityResult` with `saifi`, `saidi`,
`customer_interruptions`, `customer_minutes_interrupted`, `outage_count`,
`maifi_e`, `maifi`, `momentary_outage_count`, `period_hours`,
`major_event_threshold`, and `major_event_days`.
It also exposes the read-only properties `caidi`, `asai`, and `undefined_metrics`.
SAIFI is `CI / N_T`, where `CI = sum(N_i)` over sustained interruptions.
Each sustained event row contributes its own `N_i`, so `CI` is additive across those
rows: two rows carrying the same customer count contribute twice.
SAIDI is `CMI / N_T`, where `CMI = sum(r_i * N_i)` over the same sustained rows and
`r_i` is the duration in minutes. `CMI` is total customer-minutes. SAIDI is
sustained interruption minutes per served customer for the period represented by
the supplied events and average customer count. Divide SAIDI by 60 to get
`SAIDI_hours`, the unit the ASAI relationship uses. A partial-period SAIDI is never annualized.
CAIDI (Customer Average Interruption Duration Index) is `CMI / CI`, in minutes per customer interruption.
It is independent of `total_customers` and represents the customer-weighted average restoration time.
For one sustained event with interrupted customers, CAIDI equals its duration up to product and division rounding.
CAIDI is the definitional accumulator ratio `CMI / CI`, which the library guarantees exactly, and which is exactly independent of `total_customers`.
The identity `CAIDI = SAIDI / SAIFI` is mathematical. Tests bound it within four float64 epsilons for the covered inputs; no general bound or bit-for-bit equality is promised, because SAIDI and SAIFI are rounded separately.
For example, a six-minute event affecting three customers with `total_customers=1000` gives CAIDI `6.0`.
The separately rounded ratio `SAIDI / SAIFI` gives `5.999999999999999`.

ASAI (Average Service Availability Index) is the dimensionless fraction
`1 - (SAIDI / 60) / H` when interruption time does not exceed the reporting exposure.
Under this condition, it is mathematically equivalent to `(N_T * H * 60 - CMI) / (N_T * H * 60)`.
Here, `H` is the supplied or derived `period_hours`. ASAI is not a percentage.

Without hours or explicit period bounds, ASAI is None and `undefined_metrics` includes `"asai"`.
The library never assumes 8760 hours or infers a period from event timestamps.
With a period and no sustained customer-minutes, ASAI is `1.0`.

If accumulated interruption minutes exceed the reporting exposure, ASAI is NaN and `undefined_metrics` includes `"asai"`.
A computed unavailable fraction up to `1 + math.ulp(1.0)` instead gives ASAI `0.0` to allow for rounding.
Here, `math.ulp(1.0)` is one floating-point step above 1.
Larger excesses remain undefined; the library does not clamp them to zero.
Overlapping events remain valid and contribute to the sustained accumulators; the library does not discard rows.

The result records elapsed hours in `period_hours`.
Bounds do not filter or clip events. Supply the log for the reporting period.
Partial periods use their exact elapsed hours, without annualization or extrapolation.
Results from periods of different lengths are not directly comparable.
The default applies no Major Event Day filter: `major_event_threshold` is None and `major_event_days` is empty.

`major_event_day_threshold(daily_saidi)` fits the IEEE 1366 Beta Method threshold
`T_MED = exp(alpha + 2.5 * beta)` to a Series or mapping from calendar day to daily SAIDI.
It returns a frozen `MajorEventDayThreshold` with `t_med`, `alpha`, `beta`,
`history_start`, `history_end`, `positive_days`, and `timezone`, in that
constructor order.
Zero days stay in the history interval but not in the logarithmic sample.
`alpha` and `beta` are the mean and sample standard deviation (`n - 1`) of the
natural logarithms of the positive days.
The history must cover every calendar day once, at most five years, with
finite, nonnegative values and at least two positive days.
A shorter history is accepted and recorded.
Violations raise `InvalidArgumentError` naming `daily_saidi`.
These rules are verified against IEEE Std 1366-2012; the 2022 text was not
available (ADR-0026, decision 7).

Passing the threshold as `major_event_threshold` opts in to filtering.
Daily SAIDI sums the sustained rows that SAIDI counts by start day, divided by
`total_customers`, so `threshold_minutes` and `exclude_planned` apply.
An interruption that spans midnight accrues to its start day.
A day whose daily SAIDI strictly exceeds `t_med` is a Major Event Day, and every
row that starts on it is removed before any metric is computed.
The result records the threshold and the excluded days in ascending order.
The reporting period is unchanged, so filtered ASAI uses the full `period_hours`.
Every row must start after `history_end`; a threshold applies to the next period.
A timezone-aware history assigns aware event times to days in its own timezone.
A naive history requires naive event times.
Filtered and unfiltered results describe different event sets and are not comparable.

The sustained metrics and ASAI share one sustained-row mask, so `exclude_planned` and
`threshold_minutes` have one meaning.
`maifi_e` is the momentary interruption event frequency
`sum(N_i) / N_T` over momentary rows, where an event flagged
`momentary_event_excluded` contributes nothing. It counts supplied rows as events;
the library never regroups a caller's rows. Use `group_momentary_events()` first
to turn a raw operation log into one row per event.
`maifi` is the device-operation frequency
`sum(device_operations_i * N_i) / N_T` over all momentary rows, including excluded
events. This library applies the exclusion to `maifi_e` only.
Including those operations in `maifi` is a library convention, not a verified IEEE requirement.
It is `None` when the input has no `device_operations` column or a momentary row
leaves its operation count unknown, because an operation frequency cannot be
recovered from an event count. It is `0.0` when the column is supplied and no
momentary row operates. Removing a Major Event Day can remove every momentary
row; `maifi` is then `0.0` rather than `None`, because the input supplied
operation data and the remaining rows hold no operations.

`outage_count` tallies sustained rows, not unique physical incidents or customers.
Each restoration-stage row has its own unique `event_id` and counts separately.
`momentary_outage_count` separately tallies momentary rows, including zero-duration
and zero-customer rows. It does not group rows or apply `momentary_event_excluded`,
which affects MAIFI_E only. It is independent of `exclude_planned`, because that
filter applies to sustained rows.
Momentary rows contribute nothing to SAIFI, SAIDI, or CAIDI. Planned sustained interruptions are included by default.
`exclude_planned=True` removes them and must be a Boolean.
`threshold_minutes` follows `classify_interruptions()`.
`total_customers` is required, positive, and may be fractional; an absent or invalid
value raises `InvalidArgumentError` naming `total_customers`.
An empty event log returns SAIFI, SAIDI, and `maifi_e` `0.0`,
`customer_interruptions` 0, `customer_minutes_interrupted` 0, and `outage_count` 0.
When `CI` is zero, CAIDI is NaN and `undefined_metrics` includes `"caidi"`.
This includes empty logs, momentary-only logs, and sustained rows with zero interrupted customers.
An explicitly sustained zero-duration event with interrupted customers instead gives CAIDI `0.0`.
`undefined_metrics` names each metric the input cannot determine, in the order
`caidi`, then `maifi`, then `asai`. Undefined metrics do not produce an additional warning.
The original three result fields retain their order; `maifi_e` and `maifi` follow
them with defaults, so existing positional calls stay valid.
`period_hours` and `momentary_outage_count` follow those with defaults.
If the constructor omits `customer_minutes_interrupted`, CAIDI remains NaN.
If the constructor supplies a period but omits SAIDI, ASAI is also NaN.
If a directly constructed result has a non-positive or non-finite `period_hours`, ASAI is NaN and `undefined_metrics` includes `"asai"`.
Equality and hashing preserve the legacy duration rules without a period.
With a period, an unset SAIDI remains distinct from zero because it changes ASAI.

`simulate_reliability(components, *, arrangement, total_customers, horizon_hours,
n_trials, seed=None, component_topology=None)` runs a seeded Monte Carlo simulation of
`components` and returns one `ReliabilityResult` per trial, ordered by trial index.
Every component starts operational at hour 0. A component fails after an exponential
wait with its constant `failure_rate` (failures per hour), then recovers after a draw
from its restoration distribution. All served customers are interrupted whenever the
system is down. SAIDI counts only system-down intervals longer than five minutes.
Intervals of five minutes or less contribute to MAIFI_E, not SAIDI, SAIFI, or
customer interruptions. A series system is down when any component is down.
A parallel system is down only when every component is down.
The system-down intervals are the union of the component down
intervals for a series arrangement and their intersection for a parallel
arrangement; each trial's system-down intervals form an event log that
`reliability_indices()` consumes, so the simulation uses the validated metric path and
cannot drift from the metric definitions. System-down intervals are clipped at the
horizon, so an outage that continues past it contributes only through the horizon.
The classifier uses the clipped duration.

Each component is a mapping with `component_id` (a non-empty unique string),
`failure_rate` (nonnegative failures per hour), `repair_time` (positive mean restoration
time in hours), an optional `repair_distribution` of `"fixed"`, `"exponential"`
(default), or `"lognormal"`, and `repair_sigma` (a positive log-scale shape, required
with the lognormal distribution and invalid otherwise). The fixed distribution uses
`repair_time` as the deterministic duration; the exponential uses it as the mean; the
lognormal uses it as the mean with log-scale median `repair_time * exp(-repair_sigma**2 / 2)`.
The lognormal scale must be representable as a positive float64 value.
An unrepresentable scale raises `InvalidArgumentError` naming `repair_sigma` before sampling.
A zero `failure_rate` component never fails, so it cannot bring a parallel system down.

`total_customers` must be a positive whole count within int64, because every simulated event
interrupts all of them. `horizon_hours` and `n_trials` must be positive, and a horizon
shorter than a year is never annualized. `seed` is a required nonnegative integer and
the only source of randomness. Omitting it or passing `None` raises `InvalidArgumentError` naming `seed`.

The library holds no module-level generator state, so identical seeds and arguments reproduce the tuple exactly.
Trials are sampled in order from one generator, so a shorter run is an exact prefix of a longer run with
the same seed. Supplying `component_topology` raises `InvalidArgumentError` naming that
field, because customer connectivity and network topology resolution are deferred
(ADR-0026). The same exception names any invalid component or envelope field.

The analytic SAIDI reference uses one initially operational component with exponential
failures and repairs. Its availability is
`P_up(t) = A + (1 - A) * exp(-(rate + repair_rate) * t)`, where
`A = repair_rate / (rate + repair_rate)`. The failure-onset intensity is
`rate * P_up(t)`. For an onset at `t`, let `R = horizon_hours - t`,
`m = repair_time`, and `d = 5 / 60` hours. When `R > d`, the expected sustained
contribution is `(d + m) * exp(-d / m) - m * exp(-R / m)` hours.
When `R <= d`, the contribution is zero. Integrating the onset intensity times
this contribution gives expected SAIDI after conversion to minutes.
This excludes momentary downtime, unlike an integral of all system downtime.

`tests/test_reliability_simulation.py` checks this independent analytic expectation
within three standard errors, with mean repairs above and below five minutes.

A second analytic reference checks two components in series with exponential failures and repairs.
It uses a continuous-time Markov chain, which describes transitions between component failure states.
The transient states have the first component down, the second down, or both down.
The reference integrates outage durations until both components recover, with the same five-minute threshold and horizon clipping.

A separate test checks that the standard error falls at the `1 / sqrt(n)` rate.
A larger trial count does not guarantee a closer trial mean on every run.
For multiple components, the tests check that parallel SAIDI never exceeds series
SAIDI for identical component histories. Interruption counts have no such ordering:
one long series outage can contain multiple separate parallel outages.
The tests also check each restoration distribution's realized mean through CAIDI
for long mean repairs, with a three-percent tolerance.

```{doctest}
>>> from climate_indices import reliability
>>> spec = [{"component_id": "c1", "failure_rate": 0.02, "repair_time": 4.0}]
>>> runs = reliability.simulate_reliability(
...     spec, arrangement="series", total_customers=100, horizon_hours=8760.0,
...     n_trials=3, seed=7)
>>> len(runs)
3
>>> runs == reliability.simulate_reliability(
...     spec, arrangement="series", total_customers=100, horizon_hours=8760.0,
...     n_trials=3, seed=7)
True
>>> fixed = [{"component_id": "c1", "failure_rate": 0.02, "repair_time": 4.0,
...           "repair_distribution": "fixed"},
...          {"component_id": "c2", "failure_rate": 0.01, "repair_time": 2.0,
...           "repair_distribution": "fixed"}]
>>> series = reliability.simulate_reliability(
...     fixed, arrangement="series", total_customers=100, horizon_hours=8760.0,
...     n_trials=10, seed=3)
>>> parallel = reliability.simulate_reliability(
...     fixed, arrangement="parallel", total_customers=100, horizon_hours=8760.0,
...     n_trials=10, seed=3)
>>> all(p.saidi <= s.saidi for s, p in zip(series, parallel, strict=True))
True
```

```{doctest}
>>> from climate_indices import reliability
>>> events = [{"event_id": "a", "start_time": "2024-01-01T00:00:00Z",
...            "duration": 5.0, "customers_interrupted": 10}]
>>> classified = reliability.classify_interruptions(events)
>>> classified["interruption_type"].tolist()
['momentary']
>>> str(classified["customers_interrupted"].to_numpy().dtype)
'int64'
```

```{doctest}
>>> from climate_indices import reliability
>>> sustained = [{"event_id": "s", "start_time": "2024-01-01T03:00:00Z",
...              "duration": 60.0, "customers_interrupted": 30}]
>>> result = reliability.reliability_indices(sustained, total_customers=100, period_hours=24)
>>> result.saifi, result.saidi
(0.3, 18.0)
>>> result.customer_interruptions, result.customer_minutes_interrupted, result.outage_count
(30, 1800.0, 1)
>>> result.saidi / 60
0.3
>>> result.caidi, result.asai, result.period_hours, result.undefined_metrics
(60.0, 0.9875, 24.0, ('maifi',))
>>> empty = reliability.reliability_indices([], total_customers=100)
>>> import math
>>> math.isnan(empty.caidi), empty.undefined_metrics
(True, ('caidi', 'maifi', 'asai'))
>>> empty.asai is None
True
>>> reliability.reliability_indices([], total_customers=100, period_hours=24).asai
1.0
```

```{doctest}
>>> import math
>>> import pandas as pd
>>> from climate_indices import reliability
>>> days = pd.date_range("2023-12-27", periods=5, freq="D")
>>> med = reliability.major_event_day_threshold(
...     pd.Series([0.0, math.exp(-1), 1.0, math.e, 0.0], index=days))
>>> round(med.t_med, 6), med.positive_days, str(med.history_end)
(12.182494, 3, '2023-12-31')
>>> events = [
...     {"event_id": "storm", "start_time": "2024-01-02T20:00:00", "duration": 600.0,
...      "customers_interrupted": 50},
...     {"event_id": "routine", "start_time": "2024-01-05T09:00:00", "duration": 60.0,
...      "customers_interrupted": 10},
... ]
>>> reliability.reliability_indices(events, total_customers=100).saidi
306.0
>>> filtered = reliability.reliability_indices(
...     events, total_customers=100, major_event_threshold=med)
>>> filtered.saidi, [str(day) for day in filtered.major_event_days]
(6.0, ['2024-01-02'])
```

```{doctest}
>>> from climate_indices import reliability
>>> momentary = [{"event_id": "m", "start_time": "2024-01-01T05:00:00Z",
...               "duration": 2.0, "customers_interrupted": 15, "device_operations": 2}]
>>> result = reliability.reliability_indices(momentary, total_customers=100)
>>> result.maifi_e, result.maifi
(0.15, 0.3)
>>> grouped = reliability.group_momentary_events([
...     {"event_id": "op-1", "start_time": "2024-01-01T00:00:00Z", "duration": 0.0, "customers_interrupted": 15},
...     {"event_id": "op-2", "start_time": "2024-01-01T00:04:00Z", "duration": 0.0, "customers_interrupted": 15},
... ])
>>> grouped["event_id"].tolist()
['op-1']
```

```{doctest}
>>> from climate_indices import reliability
>>> operations = [
...     {"event_id": "op-1", "start_time": "2024-01-01T00:00:00Z", "duration": 0.0,
...      "customers_interrupted": 15, "device_operations": 1},
...     {"event_id": "op-2", "start_time": "2024-01-01T00:03:00Z", "duration": 0.0,
...      "customers_interrupted": 15, "device_operations": 1},
... ]
>>> grouped = reliability.group_momentary_events(operations, threshold_minutes=1.0)
>>> bool(grouped["grouped_momentary_event"].iloc[0]), grouped["duration"].tolist()
(True, [3.0])
>>> result = reliability.reliability_indices(grouped, total_customers=100, threshold_minutes=1.0)
>>> result.maifi_e, result.maifi
(0.15, 0.3)
```

```{eval-rst}
.. automodule:: climate_indices.reliability
   :members:
   :imported-members:
```

### climate_indices.compound

Declared-input harmonization, frequency statistics, and run matching for compound-hazard
analysis: Boolean exceedance and validity on observed dates, never interpolated or averaged,
then marginal and joint counts, marginal and joint frequencies, the independence product, and
the likelihood multiplication factor (LMF) on one complete-case support. Marginals are observed
frequencies, so a zero marginal makes LMF undefined (`NaN`) rather than infinite, and
`LMF = 1` does not establish independence.
`conditional_probability()` conditions one named hazard on another over an inclusive
forward window and reports the conditional time-step frequency beside the
response-window frequency on the same eligible anchors; an unknown or incomplete
horizon is never counted as a non-response. `compound_events()` pairs concurrent or
sequential events and keeps their source runs and censoring. `bootstrap_dependence()`
adds monthly uncertainty intervals and local independence tests. Import the module
explicitly with `import climate_indices.compound as compound`; it is not re-exported
from the package root. `harmonize()`, `joint_statistics()`, `conditional_probability()`,
and `bootstrap_dependence()` also take xarray input on a beta route, described in
[Beta xarray route](#compound-xarray-route). `compound_events_xarray()` builds
[eager numeric event catalogs](#compound-event-catalog) from prepared subsets.
See [ADR-0022](adr/0022-compound-analysis-contracts.md) for the contracts.
Use {doc}`compound-hazards` for runnable input declarations, cadence reduction, lags, monthly inference, and the public-study reproduction.
The nine summer cases reproduce same-author counts and LMF, not independent validation or daily significance.

(compound-bootstrap-inference)=
#### Monthly bootstrap inference

:::{warning}
Synthetic characterization gives screening evidence for these intervals and p-values
only inside a measured scope, condition by condition rather than as one configuration.
At the default 1,999 resamples: 200-year records with the seasonal monthly
probabilities (0.35 to 0.55), source overlap of 1, 6, or 36 months, and independent
hazards. At 399 resamples: 200-year records with 1 to 30 months of overlap, conditional
lag windows of `(0, 0)`, `(0, 1)`, `(0, 3)`, and `(1, 3)` at 1- and 6-month overlap,
monthly probabilities of 0.30 to 0.60 (1- and 6-month overlap) or 0.70 to 0.80 (1-, 6-,
and 36-month overlap), hazards that correlate 0.5 at the same time with 1, 6, or 12
months of overlap, and 100-year records with the seasonal probabilities. The plan
crossed no two of those conditions. 36-month persistence at 399 resamples with
independent hazards, correlated 36-month persistence at the default resamples, monthly
probabilities near 0.20, and 60-year and 30-year records each failed a predeclared gate,
so do not read those results as nominal.
No independent-hazard case exceeded its per-month rejection band; the failures are
interval under-coverage and suppressed p-values where few effective blocks or
occurrences remain. See the
[validation record](https://github.com/monocongo/climate_indices/blob/main/VALIDATION.md#compound-bootstrap-characterization).
This is synthetic evidence, not an external validation of the method.
:::

The inference support is each cell's longest contiguous segment of complete
calendar years. A tie selects the earliest segment. Missing months split the
segment. `estimate` uses this segment; `full_record_estimate` uses all eligible
original observations. Partial boundary years enter only the latter estimate.
Conditional responses are computed before resampling, on the original calendar.
They never cross artificial block joins.

Non-circular moving blocks preserve calendar-month positions. The default length
is `ceil(Y ** (1/3))` years. An explicit `block_length_years` overrides it.
Paired channels supply percentile confidence intervals. Independent channel
samples supply the independence null. The default alternative, `"greater"`, tests
amplification. `"less"` tests suppression. Joint tests use
`p_joint - product(p_i)`; conditional tests use `P(R|A) - P(R)`.
Null comparisons include ties within `1e-12`, so floating-point rounding of equal
count ratios cannot break a tie, with `p=(1+extreme)/(1+B_valid)`.
All p-values are local and unadjusted. They do not establish field significance.

The defaults are 1,999 realizations per sampling method and a 95% interval using
`numpy.quantile(method="linear")`. Supply an integer `seed`. The local generator
uses the seed and support definition, not a cell's position or worker schedule.
The manifest records NumPy and SciPy versions. Cross-version bitwise identity
is not promised. `n_resamples` must be between 1 and 100,000 inclusive.
Larger requests raise `InvalidArgumentError` before computation. This bounds the
per-cell realization arrays to 19.2 MB; total work still grows with the cell and
year counts.

Inference requires 30 complete years, five nonoverlapping blocks, and ten
occurrences per channel within each reported group. An interval also requires
five observed successes. A null test instead requires five expected successes
under independence. Zero joint counts can support suppression tests, but cannot
produce a misleading zero-width interval. Each metric requires 95% valid
realizations. Inspect `quality_flags` when a bound or p-value is NaN.
Fewer than ten nonoverlapping blocks produces a warning on the NumPy route and for in-memory xarray
input; Dask input leaves it to `quality_flags`.

| Result fields | Numeric contract, shared by the NumPy and xarray routes |
| --- | --- |
| `estimate`, `full_record_estimate`, `confidence_low`, `confidence_high` | Float64, units `1`. Probability values range from 0 to 1. LMF is nonnegative without a universal maximum. |
| `p_value` | Float64, units `1`, local and unadjusted, range 0 to 1; finite values are never zero. |
| `n_valid`, `n_joint` | Int64 eligible-observation and observed-success counts on the inference segment, retained even when inference is suppressed. For conditional statistics these count eligible anchors and successful positive anchors. |
| `n_marginal` | Int64 per-channel occurrence counts with a leading source axis in `metadata["source_names"]` order. Conditional channels are the given hazard and its target response window. |
| `expected_null_successes` | Float64 expected successes under independence, exactly as tested by the null eligibility guard; NaN without eligible observations. |
| `n_interval_resamples`, `n_null_resamples` | Int64 counts of valid realizations; zero when a pre-sampling guard excludes the metric. |
| `n_years`, `block_length_years` | Int64 calendar-year counts, one per cell. |
| `inference_start`, `inference_end` | January and December month labels, one per cell, as `datetime64[D]` on the NumPy route and `datetime64[s]` on the xarray route; NaT without a complete year. |
| `quality_flags` | Int64 bit field. `metadata["quality_flags"]` supplies the masks and meanings. An interval flag does not automatically suppress a null test. |

Estimate, bound, p-value, support-count, expected-success, resample-count, and
flag arrays have shape `(12, *cells)` for monthly groups or `(*cells)` for pooled
groups. `n_marginal` adds a leading source axis.
All NumPy result arrays are read-only and the manifest is immutable; the xarray route returns writable
arrays and stores the manifest as a JSON string.
Daily inference raises `InvalidArgumentError`.

Each call logs `calculation_started` and then `calculation_completed`, or
`calculation_failed` for an error, under `index_type="compound_bootstrap_dependence"`.
The events carry the source count, statistic, grouping, seed, and resample count,
not caller-controlled source names. They describe the call, not scheduling, because
the NumPy route runs in the calling process; the xarray route's events are described
under [Beta xarray route](#compound-xarray-route).

Check sensitivity at `max(1, floor(L/2))`, `L`, and `2L` where support permits.
Do not choose a length by its smallest p-value. Synthetic characterization and
regression tests do not establish external scientific validation.
The reproducible configuration and measured results are
[`scripts/characterize_compound_bootstrap.py`](https://github.com/monocongo/climate_indices/blob/main/scripts/characterize_compound_bootstrap.py)
and
[`compound-bootstrap-characterization.json`](https://github.com/monocongo/climate_indices/blob/main/docs/design/compound-bootstrap-characterization.json).
The guards do not detect nonstationarity, long memory, or impact relevance.
The [worked guide](compound-hazards.md#run-a-seeded-monthly-bootstrap-example) includes a seeded example within the measured synthetic conditions.
The calibration measurements of [#1398](https://github.com/monocongo/climate_indices/issues/1398)
use the same script; their predeclared design, results, and maintainer decision are in
`docs/design/compound-bootstrap-calibration.md`.

(compound-xarray-route)=
#### Beta xarray route

Pass a mapping of `xarray.DataArray` to `harmonize()` to get a Dataset of `exceedance` and
`valid` with dimensions `(hazard, time, *spatial)`. Pass that Dataset to
`joint_statistics()`, `conditional_probability()`, or `bootstrap_dependence()` to get a
Dataset of the same fields, options, and results as the NumPy dataclass. The route is beta
under ADR-0012, so every call emits `BetaFeatureWarning`; the NumPy API is stable. It adds
labels, metadata, and a Dask contract, and runs the NumPy core on each spatial block, so
there is one scientific implementation. A single location still returns a Dataset.

DataArray `harmonize()` reads each source's dates from its `time_dim` coordinate (default
`"time"`) and layout from named dimensions, so it rejects the NumPy-only `time` and
`spatial_time_major` arguments, and a mapping that mixes DataArrays with NumPy arrays. The
dates must be real `datetime64` labels on a Gregorian calendar; a dimension-only time,
cftime, and non-Gregorian calendars are rejected, and no calendar is converted.

A source declared `"probability"` is rejected when its own metadata names another scale. The scale
comes from its `output_scale` attribute or, without one, from `parameters.output_scale` in its
[provenance record](provenance.md), which SPI, SPEI, and the other standardized indices write. A
malformed record is an error unless the attribute is set, because the record is then not read.
xarray can keep the record through arithmetic, so values that you converted to probabilities
yourself, such as `(bounded + 1) / 2`, can still name the old scale.
Declare the new one with `array.attrs["output_scale"] = "probability"`. A source with no recorded
scale is not checked: EDDI is always a z-score and records none, so do not declare it a probability.

Results follow the NumPy layout: `month` (coordinate 1 to 12) is omitted when pooled,
`hazard` labels marginal and per-channel values (for the bootstrap, the selected channels),
and spatial dimensions keep their input order and index coordinates, with their attributes.
Auxiliary and scalar (non-index) coordinates are not carried onto results: merging lazy ones
would compute them, and conflicting ones cannot be reconciled. Reattach what you need, for
example `result.assign_coords(lat2d=source.lat2d)`. Counts are `int64`, undefined
estimates are `NaN`, and `quality_flags` is a numeric bit field with CF `flag_masks` and
`flag_meanings`. Variables carry the registry's `long_name`, `units="1"`, and references,
probability bounds `[0, 1]`, and an LMF lower bound of 0 with no maximum. No `standard_name`
is set, and nothing is inherited from a source array's attributes. The Dataset attribute
`compound_manifest` is the versioned JSON choice manifest, equal to the NumPy result's
metadata, and the Dataset round-trips through NetCDF and Zarr.

:::{important}
Chunking contract. A Dask input must hold `time` (and, for the statistics routes, `hazard`)
in one chunk, every spatial dimension must be chunked identically across inputs, all inputs
must be Dask-backed or all in memory, and every spatial dimension needs coordinate labels.
Options, labels, and chunk shapes are validated when the call is made. Nothing is rechunked,
broadcast, loaded, or computed. A split chunk or a mismatch raises an error that names the
explicit `.chunk()` call to make.
:::

Value-dependent errors, such as a probability outside `[0, 1]`, surface when a lazy graph is
computed. The same rule governs warnings. In-memory input emits the NumPy support warnings
(a short record, sparse occurrences, a group below `min_samples`, a zero marginal, and the bootstrap's
limited-support warning). Dask input
does not, because a warning raised inside a task would repeat per tile with tile-local counts,
so read `quality_flags`. Warnings that depend only on dates and declarations, such as a missing
Calibration Period or `join="inner"` dropping boundaries, are raised at the call for both.

Each call logs `calculation_started` and then `calculation_completed`, or `calculation_failed`,
with `route="xarray"` and the same `index_type` as the NumPy route. `calculation_completed`
carries `evaluation="graph_construction"` for a lazy call: the graph was built and no worker has
computed anything, so a failure inside a task is never logged as `calculation_failed`. An
in-memory call logs `evaluation="eager"`. Bootstrap results do not depend on spatial tile
boundaries, and no route allocates a `(resample, time, cell)` array.

Measured peak memory per task (`scripts/measure_compound_xarray_memory.py`, report
[`compound-xarray-memory.json`](https://github.com/monocongo/climate_indices/blob/main/docs/design/compound-xarray-memory.json)):

| Stage | Fixed per task | Per cell | Measured / design budget, per cell | Cells in 1 GiB |
| --- | --- | --- | --- | --- |
| `harmonize`, daily, 3 sources, 100 years | 2.7 MiB | 2.40 MiB | 1.28 | about 420 |
| `joint_statistics`, same prepared Dataset | 1.4 MiB | 0.59 MiB | 0.32 | about 1,700 |
| `conditional_probability`, lag `(0, 30)` | 1.1 MiB | 0.70 MiB | 0.37 | about 1,470 |
| `bootstrap_dependence`, monthly, 100 years, 1,999 resamples | 0.9 MiB | 0.015 MiB | 0.20 | memory is not the limit |

The ADR-0022 planning budget understates `harmonize` by about 28%. The bootstrap reuses one
cell's realization arrays for every cell, so its memory is a fixed cost per task plus about 15 KiB
per cell, and its tile width is set by compute time, which was not characterized. The figures
are `tracemalloc` lower bounds from one machine; a manual peak-RSS check of `harmonize` gave about
20% more per cell. They scale linearly with the number of times and sources. Plan for at most
half the tabulated cells per task, after dividing a worker's memory by its concurrent tasks.

Agreement with the NumPy routes is interface equivalence, not external validation; see
[VALIDATION.md](https://github.com/monocongo/climate_indices/blob/main/VALIDATION.md).

(compound-event-catalog)=
#### Eager event catalogs (beta)

`compound_events_xarray(hazards, first=..., second=..., mode=..., min_duration=1)`
returns numeric event rows from a prepared Dataset. Select a bounded subset first.
If the subset is Dask-backed, explicitly compute it before calling this function:

```python
subset = hazards.sel(lat=slice(40, 42), lon=slice(10, 12)).compute()
catalog = compound.compound_events_xarray(
    subset, first="drought", second="heat", mode="sequential",
    lag_window=(1, 3), min_duration=2,
)
catalog.to_netcdf("compound-events.nc")
```

:::{warning}
The catalog is eager. It rejects Dask-backed variables and coordinates without
running tasks. Memory grows with the selected input and all matched pairs.
Sequential matching without a bounded lag window can produce a quadratic number
of pairs. A catalog is capped at 1,000,000 event rows, and a match that would
exceed the cap raises `InvalidArgumentError` before the rows that would overflow
it are allocated. The statistics tile-memory measurements above do not cover
catalogs.
:::

Both selected hazards must be observed at each step. An unknown step in either
source splits both run sequences. The function identifies runs of the prepared
Boolean indicators with threshold `0.5`, direction `"above"`, no gap pooling,
and the declared minimum duration. A third source does not affect this pair.
The existing NumPy matcher supplies all concurrent or sequential pairs and
boundary-censor flags; see [Compound Event Matching](algorithm-reference.md#compound-event-matching-concurrent-and-sequential).

Each `event` row has `cell_index`, `first_run_id`, `second_run_id`, inclusive
`start_index`/`end_index`, `start_time`/`end_time`, `overlap_duration`, `lag`,
and four source-boundary censor flags. Indices and IDs are zero-based. Duration
and lag count cadence steps (civil days or calendar months); adjacency has lag
one. Concurrent lag is `NaN`; sequential overlap duration is zero. Censor flags
are computed on the shared support, so a boundary is censored when the
neighbouring step is unknown in either selected source. The flags are `int8`,
with values 0 and 1 and CF-style `flag_values`/`flag_meanings`.

The `cell` lookup table retains spatial labels as coordinates over `cell`.
The prepared Dataset may hold more than two hazards; only the selected pair
enters the catalog and the shared support. Hazard labels must be unique, so a
selected name identifies exactly one source.
Cells follow the input spatial dimension order in C order; a single series has
one cell. Rows follow cell order, then first-source and second-source run order.
Run IDs identify retained runs within each cell after minimum-duration filtering.
Per-cell `n_valid`, `n_first_runs`, `n_second_runs`, `n_pairs`, and
`n_unknown_bridges` retain support and matching counts, even in cells without pairs.
Empty catalogs retain the cell table and numeric dtypes. Spatial dimension names
must not collide with catalog fields; rename conflicting dimensions first.
Object-valued and MultiIndex cell labels are unsupported; string labels are allowed.
Auxiliary and scalar coordinates are not retained.

The versioned `compound_manifest` JSON attribute records the complete prepared
source manifest, the selected names, run choices, matching rules, cadence, and
cell order. NetCDF and Zarr preserve the rows, labels, flags, and JSON choices.
The catalog contains no `RunSet` objects, invented `standard_name`, combined
severity score, or CF discrete-sampling-geometry `featureType` claim.
Every call emits `BetaFeatureWarning` and logs the eager lifecycle under
`index_type="compound_events_xarray"`.

Pair counts are not independent observations and must not feed a binomial
significance test. The tests establish interface equivalence with the NumPy
matcher, not external scientific validation. The [worked guide](compound-hazards.md)
keeps the public-study frequency reproduction separate from event matching and inference.

```{eval-rst}
.. automodule:: climate_indices.compound
   :members:
   :imported-members:
```

### climate_indices.suitability

**Beta.** Distribution-suitability assessment ({doc}`adr/0028-distribution-suitability-contracts`).
Import it explicitly: `import climate_indices.suitability as suitability`. It has no root
re-export, and its functions emit `BetaFeatureWarning`.

`compare_distributions` scores gamma, Pearson Type III and (for SPEI) log-logistic and GEV on one
shared calibration sample and reports log-likelihood, AIC, AICc, BIC and the best candidate per
calendar step and cell. The criteria are penalized likelihoods **at the library's own estimates**
(gamma by Thom's (1958) closed-form approximation, the others by L-moments), not at maximum-likelihood estimates, so a
ranking mixes distribution fit with estimator efficiency and is not textbook AIC. About 30 values
per calendar step discriminate weakly, so `delta_to_runner_up` is returned and no threshold is
applied. A sample value outside a candidate's fitted support gives zero likelihood, so that
candidate is reported as failed and does not rank; `best` can then have one eligible candidate
and `delta_to_runner_up` is NaN. The NumPy route and the xarray/Dask route are available now;
the other suitability tools are tracked in ADR-0028.

Goodness of fit (`gof`, on by default) answers a different question from the criteria: not which
candidate fits best, but whether it fits at all. Each candidate's probability integral transform over
the calibration values gives a Kolmogorov–Smirnov statistic and an Anderson–Darling statistic
(`GoodnessOfFit`). Gamma and Pearson Type III leave out exact zeros, because the zero mass is not part of the
continuous distribution tested; log-logistic and GEV, which have none, keep them. The **naive K–S p-value
is uncalibrated for estimated parameters**. In the synthetic gamma experiment it rejected 2 of 3,600 series
at a nominal 0.05. Anderson–Darling has no naive p-value. With `n_bootstrap`, the parametric bootstrap
draws samples of the observed size and missing-value pattern from each fitted mixed distribution (zero
mass included), refits each with the library's own estimator, and scores it. The p-value is
`(1 + #{statistic* >= statistic}) / (B_ok + 1)`
over the `B_ok` refits that succeeded; a refit that fails is counted in `bootstrap_failed_share` and left
out. The exceedance count includes floating-point ties. For a series with a p-value, `alpha` lies on its
grid when `(B_ok + 1) * alpha` is an integer. The actual rejection rate also depends on the probabilities of those
grid points. Pass the rounding unit of the prepared
sample as `resolution` if the record was rounded (the record's own unit for a summed window; for
`index="standardized_index"` with `aggregation="mean"`, that unit divided by the Timescale): without it a record
rounded to 10 mm was rejected in 24% of series at a nominal 5%. A unit
comparable to the mean of a zero-heavy record (35% zeros, unit 1 on a mean of 2.4) still leaves the bootstrap
anti-conservative, at about 8% (K-S) and 10% (A²), so treat its p-values there as screening evidence. For daily
input the calendar adapter fills February 29 of a common year with the mean of February 28 and March 1, but the
bootstrap draws every year from one fitted law, so the p-values (the naive K-S p-value too) at that day and the
next Timescale − 1 days are approximate. The same
`seed` gives the same bootstrap p-values for a cell alone, in a grid, or under any Dask chunking; the fitted
statistics agree to floating-point rounding. An unseeded call records its 128-bit seed as a decimal string in
`climate_indices_rng_seed`.
`rejection_share` reports the share of cells at or below `alpha`, and `bh_adjust=True` adds
Benjamini–Hochberg p-values across cells, whose assumptions spatial correlation weakens. A p-value of the
candidate that `best` selected is a post-selection statistic, not an ordinary test. The bootstrap costs
about `n_bootstrap` times the fits ({doc}`performance`), and p-values are invalid above a Timescale of 12
months (365 days), where consecutive years' windows overlap (the call warns).

An `xr.DataArray` input returns an `xr.Dataset`. Per-candidate variables (`log_likelihood`, `aic`,
`aicc`, `bic`, `n_parameters`, `fit_failed` and each fitted parameter, NaN where a family has no
such parameter) run over `(candidate, month | dayofyear, *cells)`. The per-step variables `n`,
`best` (the winning candidate's name, or `"none"` where no candidate is eligible) and
`delta_to_runner_up` run over `(month | dayofyear, *cells)`. The goodness-of-fit variables
(`ks_statistic`, `ks_p_value_naive`, `ad_statistic`, and with a bootstrap `ks_p_value_bootstrap`,
`ad_p_value_bootstrap` and `bootstrap_failed_share`) run over the per-candidate dimensions, the
Benjamini–Hochberg p-values `ks_p_value_bh` and `ad_p_value_bh` likewise, and `rejection_share` runs over
`(candidate, month | dayofyear, statistic)`; a series with no cell dimension has neither of the last two.
The Benjamini–Hochberg p-values need `bh_adjust=True`, and `ad_p_value_bh` also needs `n_bootstrap > 0`, because
Anderson–Darling has no naive p-value; with `n_bootstrap=0` only `ks_p_value_bh` is present. With `gof=()` the
Dataset has no goodness-of-fit variables, no `rejection_share` and no `climate_indices_gof_bootstrap_samples`.
Every variable carries the
ADR-0028 provenance attributes, including
`climate_indices_candidates`, `climate_indices_fitting_methods`, `climate_indices_criterion`,
`climate_indices_log_likelihood_at` and `climate_indices_gof_bootstrap_samples` (and
`climate_indices_rng_seed` with a bootstrap), and they survive a NetCDF round trip. Time must be a single
Dask chunk ([ADR-0003](adr/0003-dask-time-dimension-single-chunk.md)), and a Dask input stays lazy
until `.compute()`, so its fits and warnings also run then. A fully missing input is accepted and
scores as no usable fit (`n` is 0, `best` is `"none"`) instead of raising. An input dimension, or
a coordinate that does not span the time dimension, must not match an output name such as `n`,
`best`, `scale` or `candidate`, and an explicit `data_start_year` must match the time coordinate.
The example uses synthetic values to show the interface, not observations.

```{testcode}
import numpy as np
import pandas as pd
import xarray as xr

import climate_indices.suitability as suitability

rng = np.random.default_rng(1585)
time = pd.date_range("1950-01-01", periods=60 * 12, freq="MS")
precipitation = xr.DataArray(
    rng.gamma(2.0, 30.0, size=(len(time), 2, 2)),
    dims=("time", "lat", "lon"),
    coords={"time": time},
    attrs={"units": "mm"},
)
comparison = suitability.compare_distributions(precipitation, 3, index="spi")
assert list(comparison["candidate"].values) == ["pearson", "gamma"]
assert comparison["aicc"].dims == ("candidate", "month", "lat", "lon")
assert (comparison["best"] != "none").all()
assert set(np.unique(comparison["best"].values)) <= {"pearson", "gamma"}
assert comparison["best"].attrs["climate_indices_log_likelihood_at"] == "fitted_estimates"

# Goodness of fit uses the naive K-S p-value by default. The bootstrap accounts for refitting.
assert comparison["ks_p_value_naive"].dims == ("candidate", "month", "lat", "lon")
tested = suitability.compare_distributions(precipitation, 3, index="spi", n_bootstrap=19, seed=7, bh_adjust=True)
assert float(tested["ks_p_value_bootstrap"].min()) >= 1 / 20  # the floor is 1 / (B_ok + 1)
assert tested["rejection_share"].dims == ("candidate", "month", "statistic")
assert tested["ks_p_value_bh"].dims == tested["ks_statistic"].dims
assert tested["ks_statistic"].attrs["climate_indices_rng_seed"] == "7"
```

`drought_category` and `compare_categories` show whether the choice changes what managers see.
`drought_category` classifies normal-scale SPI/SPEI values into the six U.S. Drought Monitor
classes (none, D0 to D4; `output_scale="normal"` is required and the probability and bounded
scales raise). The edges are −0.5, −0.8, −1.3, −1.6 and −2.0, and each class includes its upper
edge, so −0.5 is D0 and −2.0 is D4. `compare_categories` takes two classifications and returns a
6×6 confusion matrix (reference class by alternative class), per-class counts, `share_changed`
and `share_changed_in_drought`, for NumPy arrays and for DataArrays, which reduce over the `dims`
you name and stay lazy under Dask. Both classifications must share their shape, dimensions and coordinates,
and the result's variable names are reserved. Pairs with a missing category are left out. A pair counts as in
drought when either classification is D0 to D4, so a change into or out of drought is never hidden.

`event_concordance` and `category_agreement` answer whether the choice changes agreement with something
observed independently. `event_concordance` takes two run sets from `climate_indices.runs.identify_runs` on
one shared validity mask, pairs them with `compound_events(mode="concurrent")`, and counts
reference-centrically: a hit is a reference event overlapped by at least one index event, a miss is a
reference event overlapped by none, and a false alarm is an index event overlapping no reference event.
POD, FAR and CSI follow from those counts, and each ratio is NaN only when its own denominator is empty, so
reference events without index events give POD and CSI of zero and leave only FAR NaN. Runs that touch the
record edge or an unknown step are counted as censored, because their physical onset or end is unknown; a
censored run still takes part in the counts like any other, so an event extending past the record can be
scored as a miss or a false alarm. Every ratio is a point estimate with no interval.
`category_agreement` returns the exact and within-one shares of two `drought_category` classifications over
the pairs where both are present, the two definitions the Earth Engine pilot uses. It rejects an xarray
`DataArray`, which would otherwise be compared position by position and lose its labels.

`pit_uniformity` takes an existing continuous probability-scale index and reports uniformity by
calendar step. It supports NumPy and xarray/Dask inputs, including SPAI. For an example using the
continuous part of a mixed CDF, see {doc}`checking-distribution-fit`.

A DataArray is rejected when its metadata names an output scale other than `"probability"`, under the
same {ref}`scale check <compound-xarray-route>` as compound `harmonize()`. Without an `output_scale`
attribute, a malformed provenance record is rejected too. NumPy input and a DataArray with no recorded
scale are checked only for the range `[0, 1]`, which a z-score can also lie in.

```{eval-rst}
.. automodule:: climate_indices.suitability
   :members:
```

## xarray Integration

:::{note} The DataArray index APIs and public adapter interface are **Stable from 3.1.0**. Compound Dataset routes and eager event catalogs remain **Beta**. See {doc}`xarray_migration` for stability guarantees.
:::

The Dask-backed SPI/SPEI workflow is demonstrated end to end in
[notebooks/zarr_dask_spi_spei.ipynb](https://github.com/monocongo/climate_indices/blob/main/notebooks/zarr_dask_spi_spei.ipynb);
{doc}`troubleshooting` covers its setup and failure modes.

### climate_indices.validation

```{eval-rst}
.. automodule:: climate_indices.validation
   :members:
   :exclude-members: InputType, GRID, DIVISIONS, TIMESERIES
```

```{eval-rst}
.. autoclass:: climate_indices.validation.InputType
   :members:
   :exclude-members: NUMPY, XARRAY
```

### climate_indices.xarray_adapter

```{eval-rst}
.. automodule:: climate_indices.xarray_adapter
   :members:
```

### climate_indices.provenance

The record each output variable carries; see {doc}`provenance`.

```{eval-rst}
.. automodule:: climate_indices.provenance
   :members: with_source, read_provenance, software_identity
```

## Core Computation Modules

### climate_indices.compute

```{eval-rst}
.. automodule:: climate_indices.compute
   :members:
   :exclude-members: DistributionFittingError, InsufficientDataError, PearsonFittingError
```

### climate_indices.drought.indices

```{eval-rst}
.. automodule:: climate_indices.drought.indices
   :members:
```

### climate_indices.drought.eto

```{eval-rst}
.. automodule:: climate_indices.drought.eto
   :members:
```

### climate_indices.drought.palmer

```{eval-rst}
.. automodule:: climate_indices.drought.palmer
   :members:
```

### climate_indices.lmoments

```{eval-rst}
.. automodule:: climate_indices.lmoments
   :members:
```

### climate_indices.runs

```{eval-rst}
.. automodule:: climate_indices.runs
   :members:
```

### climate_indices.utils

```{eval-rst}
.. automodule:: climate_indices.utils
   :members:
```

## Error Handling

### climate_indices.exceptions

```{eval-rst}
.. automodule:: climate_indices.exceptions
   :members:
   :special-members: __init__
```

## Observability

### climate_indices.logging_config

```{eval-rst}
.. automodule:: climate_indices.logging_config
   :members:
```

### climate_indices.performance

```{eval-rst}
.. automodule:: climate_indices.performance
   :members:
```


# Troubleshooting Guide

This guide helps you resolve common errors, warnings, and performance issues when using `climate_indices`. If you encounter a specific error message, look it up in {doc}`error-reference` to find its category and then the recipe below.

```{contents} On this page
:backlinks: none
:local: true
```

______________________________________________________________________

## Introduction

The `climate_indices` library includes comprehensive validation and error handling to catch data quality issues early. When an error occurs, the exception message typically includes:

- **What went wrong**: The specific validation that failed
- **Why it failed**: The underlying cause
- **How to fix it**: Actionable remediation steps

This guide organizes errors by category (input types, coordinates, distribution fitting, etc.) and provides working code examples for each resolution.

The shorter examples leave out these imports, and use names such as `precip_da` for your own data:

```python
import climate_indices
import xarray as xr
from climate_indices import compute
from climate_indices.drought import indices
```

**Related Documentation:**

- {doc}`xarray_migration` — Migration guide with additional xarray-specific pitfalls
- {doc}`algorithms` — Algorithm documentation with calibration guidance
- {doc}`error-reference` — Error and exception lookup, including the exception hierarchy

______________________________________________________________________

## Input Type Errors

### Passing pandas Series/DataFrame

:::{warning}
**Error:** `InputTypeError: Unsupported input type: pandas.core.series.Series. Accepted types: np.ndarray, list, tuple, int, float, np.integer, np.floating, xr.DataArray. Convert using data.to_numpy()`

**Cause:** You passed a pandas Series or DataFrame instead of a NumPy array or xarray DataArray.

**Solution:** Convert pandas objects to NumPy arrays using `.to_numpy()`:

```python
import numpy as np
import pandas as pd
from climate_indices import compute
from climate_indices.drought import indices

# WRONG: passing pandas Series
# import climate_indices
precip_series = pd.Series(np.random.default_rng(0).gamma(2.0, 25.0, size=372))
# result = climate_indices.spi(precip_series, ...)  # raises InputTypeError

# CORRECT: convert to numpy
precip_array = precip_series.to_numpy()
result = indices.spi(
    precip_array,
    scale=6,
    distribution=indices.Distribution.gamma,
    data_start_year=1980,
    calibration_year_initial=1980,
    calibration_year_final=2010,
    periodicity=compute.Periodicity.monthly,
)
```

Alternatively, convert pandas data to xarray for automatic parameter inference:

```python
import climate_indices
import pandas as pd
import xarray as xr
from climate_indices.drought import indices

# convert pandas Series to xarray DataArray
precip_da = xr.DataArray(
    precip_series.values,
    coords={"time": pd.date_range("1980-01", periods=len(precip_series), freq="MS")},
    dims=["time"],
)
result = climate_indices.spi(precip_da, scale=6, distribution=indices.Distribution.gamma)
```
:::

### Passing xr.Dataset instead of DataArray

:::{warning}
**Error:** `InputTypeError: Unsupported input type: xarray.core.dataset.Dataset. Accepted types: np.ndarray, list, tuple, int, float, np.integer, np.floating, xr.DataArray. xr.Dataset detected: Use ds['variable_name'] to select a DataArray`

**Cause:** You passed an `xr.Dataset` (collection of multiple variables) instead of an `xr.DataArray` (single variable).

**Solution:** Select a specific variable from the Dataset:

```python
import xarray as xr
import climate_indices
from climate_indices.drought import indices

# load NetCDF file (returns Dataset)
ds = xr.open_dataset("precipitation.nc")

# WRONG: passing Dataset
# result = climate_indices.spi(ds, ...)  # raises InputTypeError

# CORRECT: extract specific variable
precip_da = ds["precipitation"]
result = climate_indices.spi(precip_da, scale=6, distribution=indices.Distribution.gamma)
```
:::

**Cross-reference:** See {doc}`xarray_migration` Pitfall 6 for more on Dataset vs DataArray.

### Mixing NumPy/xarray inputs in multi-input functions

:::{warning}
**Error:** `TypeError: daily_tmin_celsius and daily_tmax_celsius must be the same type. Got tmin=NUMPY, tmax=XARRAY. Convert both to the same type (both numpy arrays or both xr.DataArray).`

**Cause:** For functions that accept multiple inputs (e.g., `pet_hargreaves` with tmin/tmax, `spei` with precipitation/PET), all inputs must be the same type.

**Solution:** Ensure all inputs are either NumPy arrays or xarray DataArrays:

```python
import numpy as np
import xarray as xr
from climate_indices.xarray_adapter import pet_hargreaves

tmin_array = np.array([10, 12, 15, ...])
tmax_da = xr.DataArray([20, 25, 28, ...], dims=["time"])

# WRONG: mixed types
# result = pet_hargreaves(tmin_array, tmax_da, latitude=40.0)  # TypeError

# CORRECT: convert tmin to DataArray
tmin_da = xr.DataArray(tmin_array, dims=["time"])
result = pet_hargreaves(tmin_da, tmax_da, latitude=40.0)

# OR: convert tmax to numpy
tmax_array = tmax_da.values
result_np = pet_hargreaves(tmin_array, tmax_array, latitude=40.0)
```
:::

______________________________________________________________________

## Coordinate and Dimension Errors

### Missing time dimension

:::{warning}
**Error:** `DimensionMismatchError: Time dimension 'time' not found in input. Available dimensions: ['date']. Use time_dim parameter to specify custom name.`

**Cause:** Your DataArray uses a different dimension name (e.g., `date`, `timestamp`, `t`), but the function expects `time` by default.

**Solution 1:** Rename the dimension to `time` before calling the function:

```python
# if your data uses "date" instead of "time"
da_renamed = da.rename({"date": "time"})
result = climate_indices.spi(da_renamed, scale=6, distribution=indices.Distribution.gamma)
```

**Solution 2:** Specify the custom dimension name with `time_dim` parameter (xarray functions only):

```python
from climate_indices.xarray_adapter import pet_thornthwaite

# temperature data with "date" dimension
result = pet_thornthwaite(temp_da, latitude=40.0, time_dim="date")
```
:::

**Cross-reference:** See {doc}`xarray_migration` Pitfall 1.

### Non-monotonic time coordinate

:::{warning}
**Error:** `CoordinateValidationError: Time coordinate is not monotonically increasing. Sort the data using data.sortby('time') before processing.`

**Cause:** Time values are not in chronological order (e.g., data was shuffled, merged from multiple sources, or loaded from unsorted files).

**Solution:** Sort by time coordinate before processing:

```python
da_sorted = da.sortby("time")
result = climate_indices.spi(da_sorted, scale=6, distribution=indices.Distribution.gamma)
```
:::

**Cross-reference:** See {doc}`xarray_migration` Pitfall 2.

### NaT (Not-a-Time) in timestamps

:::{warning}
**Error:** `CoordinateValidationError: Time coordinate is not monotonically increasing. Found NaT (Not-a-Time) or NaN values. Remove invalid timestamps before processing.`

**Cause:** The time coordinate contains `NaT` (Not-a-Time) or `NaN` values, which break monotonicity checks and distribution fitting.

**Solution:** Drop invalid timestamps:

```python
import pandas as pd

# identify and drop NaT values
valid_mask = pd.notna(da.time)
da_clean = da.isel(time=valid_mask)

result = climate_indices.spi(da_clean, scale=6, distribution=indices.Distribution.gamma)
```
:::

### Empty time coordinate

:::{warning}
**Error:** `CoordinateValidationError: Time coordinate is empty - cannot infer data_start_year`

**Cause:** The DataArray has zero time steps, possibly from aggressive filtering or incorrect slicing.

**Solution:** Check your data filtering logic:

```python
print(f"Time coordinate length: {len(da.time)}")

# if empty, check your slice/filter
da_sliced = da.sel(time=slice("1980", "2020"))
print(f"After slice: {len(da_sliced.time)} time steps")
```
:::

### Irregular time spacing

:::{warning}
**Error:** `CoordinateValidationError: Could not infer frequency from time coordinate - ensure regular spacing`

**Cause:** The time coordinate has irregular spacing (e.g., missing months, variable step sizes), preventing automatic frequency detection.

**Solution:** Resample to regular frequency or provide explicit parameters:

```python
# option 1: resample to regular monthly frequency
da_regular = da.resample(time="MS").mean(skipna=False)
result = climate_indices.spi(da_regular, scale=6, distribution=indices.Distribution.gamma)

# option 2: use the NumPy path with explicit periodicity (xarray requires regular spacing)
result_np = indices.spi(
    values_array,
    scale=6,
    distribution=indices.Distribution.gamma,
    data_start_year=1980,
    calibration_year_initial=1980,
    calibration_year_final=2010,
    periodicity=compute.Periodicity.monthly,  # explicit
)
```
:::

**Cross-reference:** See {doc}`xarray_migration` Pitfall 3.

### Unsupported frequency (weekly, twelve-hourly, quarterly)

:::{warning}
**Error:** `CoordinateValidationError: Unsupported frequency 'W' - only 'MS'/'ME'/'M' (monthly), 'D' (daily), and 'h' (hourly) supported`

**Cause:** Your data has weekly (`W`), twelve-hourly (`12h`), quarterly (`Q`), or annual (`A`) frequency. Among the standardized indices, only the empirical routes, such as `standardized_index()` and the energy indices, accept an hourly cadence; every other frequency must be resampled first.

**Solution:** Resample to a supported frequency:

```python
import pandas as pd
from climate_indices import spi
from climate_indices.drought.indices import Distribution

# weekly totals to months: spread each week evenly over its seven days, then sum by month
months = da.indexes["time"].to_period("M")
january = f"{months[0].year}-01-01"  # spi() needs monthly data that starts in January
days = pd.date_range(january, months[-1].end_time, freq="D")  # to the end of the last month
daily = (da / 7).reindex(time=days, method="bfill", tolerance=pd.Timedelta(days=6))
da_monthly = daily.resample(time="MS").sum(skipna=False)
result = spi(da_monthly, scale=6, distribution=Distribution.gamma)
```

Weeks do not divide into months. If you sum the weeks directly, each whole week goes to
one month, so a month gets four or five weeks, whatever its length. The recipe assumes
that:

- the values are weekly totals;
- each date is the last day of its week, at 00:00. If the dates mark the first day, use
  `method="ffill"`. The wrong method moves the rain by six days without an error.

Rain does not fall evenly within a week, so some error remains, and it is largest at short
scales. Use daily or monthly source data if you can.

```python
# twelve-hourly to daily (e.g., for temperature, use mean)
da_daily = da.resample(time="D").mean(skipna=False)
```

xarray skips NaN by default. Without `skipna=False`, `sum()` gives a month with some
missing values a total that is too low, and a month with only missing values zero,
which SPI reads as a month with no rain. `mean()` gives a day with one missing value
the other value alone, which can be too high or too low. In the weekly recipe, a month
also becomes NaN if a week is absent from the file or the record does not cover the whole
month. In the twelve-hourly recipe, nothing shows that one of the two rows of a day is
absent, so check that the time axis is complete before you resample. See
[Finite missing-value codes](data_requirements.md#finite-missing-value-codes).

**Note:** Choose aggregation method based on variable type, and pass `skipna=False` to each:

- Precipitation: `sum()`
- Temperature: `mean()`. For weekly means, stop the weekly recipe at `da_monthly`. Use `da` in
  place of `da / 7`, and `mean(skipna=False)` in place of `sum(skipna=False)`.
- PET: `sum()` (for monthly) or `mean()` (for daily)
:::

**Cross-reference:** See {doc}`xarray_migration` Pitfall 3.

### Latitude out of range / NaN

:::{warning}
**Error:** `ValueError: latitude must be within [-90, 90]. Got 120.50. Check that latitude uses decimal degrees, not radians.`

**Cause:** Latitude value is outside the valid range [-90, 90], possibly because coordinates are in radians instead of degrees.

**Solution:** Convert radians to degrees if needed:

```python
import numpy as np
from climate_indices.xarray_adapter import pet_thornthwaite

# if latitude is in radians
lat_radians = 0.698  # example
lat_degrees = np.degrees(lat_radians)

result = pet_thornthwaite(temp_da, latitude=lat_degrees)
```

Or check for data entry errors:

```python
# verify latitude coordinate
print(f"Latitude range: [{da.lat.min().values}, {da.lat.max().values}]")

# fix if latitude and longitude are swapped
if da.lat.max() > 90:
    da_corrected = da.rename({"lat": "lon", "lon": "lat"})
```
:::

:::{warning}
**Error:** `ValueError: latitude is NaN. Provide a valid latitude value within [-90, 90].`

**Cause:** The latitude parameter contains `NaN` values.

**Solution:** Provide valid latitude values:

```python
from climate_indices.xarray_adapter import pet_thornthwaite

# fill missing latitude with interpolation or drop
lat_filled = da.lat.interpolate_na(dim="lat")
result = pet_thornthwaite(temp_da, latitude=lat_filled)
```
:::

______________________________________________________________________

## Input Shape Errors

### Undeclared three-dimensional input

:::{warning}
**Error:** `DataShapeError: Invalid shape of input array: (480, 5, 6) -- only 1-D and 2-D arrays are supported, or a three-or-more-dimensional time-major block declared with spatial_time_major=True`

**Cause:** A three-or-more-dimensional NumPy array was passed without declaring that it is a time-major block. 3.0.0 reads 3-D input as a `(time, *cells)` block, where every trailing axis is an independent cell to be scaled, fitted, and transformed in one pass, and the reading has to be declared because nothing inside an `ndarray` says which axis is time.

`indices.eddi` and `indices.percentage_of_normal` reject **every** undeclared 3-D input, because their dimension errors are pinned to `DataShapeError` rather than to `ValueError`. The fitting-based kernels (`indices.spi`, `indices.spei`, `compute.prepare_scaled`) accept an undeclared block and reject only the ambiguous shape below.

**Solution:** Pass `spatial_time_major=True`, or reshape to a 1-D or 2-D series:

```python
import numpy as np
from climate_indices.drought import indices
from climate_indices.compute import Periodicity

# (time, lat, lon) for a 40-year monthly grid: 480 timesteps, 5 latitudes, 6 longitudes
values = np.load("monthly_precip.npy")

# CORRECT: declare the time-major reading
result = indices.percentage_of_normal(
    values, 3, 1981, 1981, 2010, Periodicity.monthly,
    spatial_time_major=True,
)

result = indices.eddi(
    values, 3, 1981, 1981, 2010, Periodicity.monthly,
    spatial_time_major=True,
)
```
:::

### Ambiguous gridded shape (first cell axis is a calendar period length)

:::{warning}
**Error:** `ValueError: Invalid shape of input array: (30, 12, 2) -- a (time, *cells) block whose first cell axis is a calendar period length is ambiguous with a (years, periods, *cells) array; declare it with spatial_time_major=True`

**Cause:** A `(time, *cells)` block whose first cell axis is a calendar period length (12, 366, or 8784) is structurally identical to a `(years, periods, *cells)` array. Reading one as the other returns plausible numbers rather than failing, so `indices.spi`, `indices.spei`, and `compute.prepare_scaled` refuse the shape until the caller says which reading is meant.

**Solution:** Reorder the cell axes so the first one is not 12, 366, or 8784, or declare the block:

```python
from climate_indices.drought import indices
from climate_indices.compute import Periodicity
from climate_indices.drought.indices import Distribution

# WRONG: (30, 12, 2) is ambiguous -- 30 years of 12 months, or 30 timesteps of 12 cells
# result = indices.spi(values, scale=3, ..., periodicity=Periodicity.monthly)

# CORRECT: declare the time-major reading
result = indices.spi(
    values,
    scale=3,
    distribution=Distribution.gamma,
    data_start_year=1981,
    calibration_year_initial=1981,
    calibration_year_final=2010,
    periodicity=Periodicity.monthly,
    spatial_time_major=True,
)
```
:::

______________________________________________________________________

## Data Sufficiency Errors

### Time series too short for scale

:::{warning}
**Error:** `InsufficientDataError: Insufficient data for scale=12: 8 time steps available, but at least 12 required.`

**Cause:** Your time series has fewer time steps than the requested scale. For example, requesting SPI-12 (12-month scale) requires at least 12 time steps.

**Solution:** Use a smaller scale or extend your time series:

```python
# check available time steps
print(f"Available time steps: {len(da.time)}")

# use smaller scale
result = climate_indices.spi(da, scale=3, distribution=indices.Distribution.gamma)

# OR extend time series if more data is available
da_extended = xr.open_dataarray("extended_data.nc")
```
:::

### Calibration period reversed or outside the record

:::{warning}
**Error:** `CalibrationPeriodError: Invalid calibration period: calibration start year (1950) is before data start year (1990)`

**Cause:** EDDI, Palmer and `percentage_of_normal()` reject a calibration period that the record does not cover. SPI, SPEI and `standardized_index()` do not raise: they use years that the record has, and emit [CalibrationPeriodClampedWarning](#calibrationperiodclampedwarning). With a complete `fitting_params` set they fit nothing and emit no such warning, and the xarray result's metadata keeps the years you asked for, which need not be the years the parameters came from. The exception is a complete Pearson Type III set that is unusable for most values: SPI and `standardized_index()` fall back to a gamma fit, which does warn. A gamma set is complete only with `prob_zero`, and a beta set only with `prob_zero` and `prob_one`. If `alpha` and `beta` are supplied without them, those probabilities are counted over the clamped years, and the gamma and beta paths emit the warning.

All of them raise `CalibrationPeriodError` for a reversed period, whose initial year is after its final year. The standardized energy indices, `energy.srepi()`, `energy.srli()` and `energy.standardized_demand_index()`, treat both cases as `standardized_index()` does.

**Solution:** Use calibration years inside the record, in order:

```python
import climate_indices

# check data time range
print(f"Data range: {pet_da.time.min().values} to {pet_da.time.max().values}")

# adjust calibration years
result = climate_indices.eddi(
    pet_da,
    scale=6,
    calibration_year_initial=1990,  # within data range
    calibration_year_final=2020,
)

# OR let the time coordinate set them
result = climate_indices.eddi(pet_da, scale=6)
```
:::

### Insufficient non-NaN data

:::{warning}
**Error:** `InsufficientDataError: Insufficient non-NaN data in calibration period (1980-2010). Found 245 non-NaN values (20.4 effective years), but at least 30 years of non-NaN data required for reliable distribution fitting.`

**Cause:** Your data contains too many NaN values within the calibration period, leaving fewer than 30 years of valid observations for distribution fitting. This check applies to a single-series (1-D) in-memory input; gridded in-memory and Dask-backed inputs are not preflighted, so a grid with sparse cells fits from the values that remain instead of raising. It does not run when `fitting_params` supplies the whole fit, which for Pearson Type III means a usable fit at every calendar step; see [Calibration period](data_requirements.md#calibration-period).

**Solution 1:** Extend the calibration period to include more data:

```python
# option 1: extend calibration period if you have more data
result = climate_indices.spi(
    precip_da,
    scale=6,
    distribution=indices.Distribution.gamma,
    calibration_year_initial=1950,  # earlier start
    calibration_year_final=2020,    # later end
)
```

**Solution 2:** Use only the dense portion of your dataset:

```python
# option 2: use period with fewer NaN values
dense_period = precip_da.sel(time=slice("1990", "2020"))
result = climate_indices.spi(dense_period, scale=6, distribution=indices.Distribution.gamma)
```

**Solution 3:** Fill NaN values (use with caution):

```python
# option 3: interpolate or fill NaN (affects statistical properties!)
precip_filled = precip_da.interpolate_na(dim="time", method="linear")
result = climate_indices.spi(precip_filled, scale=6, distribution=indices.Distribution.gamma)
```
:::

**Cross-reference:** See {doc}`xarray_migration` Pitfall 7 and {doc}`algorithms` for calibration guidance.

### Too few non-zero values for Pearson

:::{warning}
**Error:** `InsufficientDataError: Pearson Type III requires at least 4 non-zero values for L-moments computation. Found 2 non-zero values.`

**Cause:** Pearson Type III distribution uses L-moments fitting, which requires at least 4 non-zero values. This typically occurs with sparse precipitation data or very short time series.

**Solution:** Switch to Gamma distribution or extend your time series:

```python
# option 1: use Gamma distribution (more robust for sparse data)
result = climate_indices.spi(
    precip_da,
    scale=6,
    distribution=indices.Distribution.gamma,  # instead of pearson
    calibration_year_initial=1980,
    calibration_year_final=2010,
)

# option 2: extend time series to get more non-zero values
extended_da = xr.concat([precip_da, additional_data], dim="time")
result = climate_indices.spi(extended_da, scale=6, distribution=indices.Distribution.pearson)
```
:::

______________________________________________________________________

## Distribution Fitting Failures

### Gamma distribution fitting failed

:::{warning}
**Error:** `DistributionFittingError: Gamma CDF failed during distribution fitting`

**Cause:** The Gamma distribution could not fit your data, typically due to:

- All-zero or all-NaN values in the calibration period
- Extreme outliers causing numerical instability
- Non-positive values (Gamma requires positive data)

**Solution 1:** Try Pearson Type III distribution (more robust):

```python
import climate_indices
from climate_indices.drought import indices

# switch to Pearson distribution
result = climate_indices.spi(
    precip_da,
    scale=6,
    distribution=indices.Distribution.pearson,  # instead of gamma
    calibration_year_initial=1980,
    calibration_year_final=2010,
)
```

**Solution 2:** Inspect and clean your data:

```python
# check for problematic values
print(f"Min: {precip_da.min().values}, Max: {precip_da.max().values}")
print(f"NaN count: {precip_da.isnull().sum().values}")
print(f"Zero count: {(precip_da == 0).sum().values}")

# remove outliers using quantile clipping (clip preserves NaN values)
q99 = precip_da.quantile(0.99)
precip_clipped = precip_da.clip(max=q99)
result = climate_indices.spi(precip_clipped, scale=6, distribution=indices.Distribution.gamma)
```
:::

### Pearson Type III fitting failed

:::{warning}
**Error:** `PearsonFittingError: Pearson Type III distribution fitting failed during L-moments computation`

**Cause:** L-moments fitting failed, typically due to:

- Insufficient non-zero values (< 4)
- Skewness values outside valid range
- Numerical instability with extreme data

**Solution:** Switch to the Gamma distribution (it uses Thom's (1958) closed-form approximation instead of L-moments):

```python
# fallback to Gamma distribution
result = climate_indices.spi(
    precip_da,
    scale=6,
    distribution=indices.Distribution.gamma,  # more robust
    calibration_year_initial=1980,
    calibration_year_final=2010,
)
```

`climate_indices.spi()` refits the entire series with Gamma and logs a `distribution_fallback` warning if Pearson fitting raises `DistributionFittingError` or the transform loses more than 50% of valid values (a single failed calendar period alone does not trigger fallback). `climate_indices.spei()` disables automatic fallback, and CDF failures raise `DistributionFittingError` with a suggestion:

```python
from climate_indices.exceptions import DistributionFittingError

try:
    result = climate_indices.spei(precip_da, pet_da, scale=6, distribution=indices.Distribution.pearson)
except DistributionFittingError as e:
    if e.suggestion:
        print(f"Suggestion: {e.suggestion}")
        # e.g., "Try using gamma distribution instead"
```
:::

### Normal distribution PPF failed

:::{warning}
**Error:** `DistributionFittingError: Normal PPF failed during standardization`

**Cause:** The final standardization step (converting fitted distribution to Z-scores) failed, typically due to numerical issues with extreme probability values.

**Solution:** This error is rare and usually indicates severe data quality issues:

```python
# inspect probability values
import numpy as np

# check for extreme values
print(f"Data range: [{precip_da.min().values}, {precip_da.max().values}]")
print(f"Std dev: {precip_da.std().values}")

# remove extreme outliers
mean = precip_da.mean()
std = precip_da.std()
precip_filtered = precip_da.where(
    (precip_da >= mean - 5 * std) & (precip_da <= mean + 5 * std)
)
result = climate_indices.spi(precip_filtered, scale=6, distribution=indices.Distribution.gamma)
```
:::

### Programmatic error inspection

`DistributionFittingError` instances raised during CDF or inverse-normal transforms include structured metadata for programmatic handling (`PearsonFittingError` subclasses `DistributionFittingError` and records `underlying_error`; `climate_indices.spi()` falls back to Gamma when a Pearson fit raises or loses more than 50% of valid values, whereas `climate_indices.spei()` disables fallback):

```python
import climate_indices
from climate_indices.drought import indices
from climate_indices.exceptions import DistributionFittingError

try:
    result = climate_indices.spei(
        precip_da,
        pet_da,
        scale=6,
        distribution=indices.Distribution.pearson,
        calibration_year_initial=1980,
        calibration_year_final=2010,
    )
except DistributionFittingError as e:
    print(f"Distribution: {e.distribution_name}")  # e.g., "pearson3" on CDF failure
    print(f"Input shape: {e.input_shape}")         # e.g., (480,)
    print(f"Suggestion: {e.suggestion}")           # e.g., "Try using gamma distribution instead"
    print(f"Underlying: {e.underlying_error}")     # original exception

    # retry with Gamma distribution
    result = climate_indices.spei(
        precip_da,
        pet_da,
        scale=6,
        distribution=indices.Distribution.gamma,
        calibration_year_initial=1980,
        calibration_year_final=2010,
    )
```

**Cross-reference:** See {doc}`algorithms` for detailed distribution fitting guidance.

______________________________________________________________________

## Argument Validation Errors

### Invalid scale (outside the periodicity's range)

:::{warning}
**Error (monthly):** `InvalidArgumentError: Invalid scale argument: 100. Scale must be an integer in the range [1, 72]. Common scales: 1 (monthly), 3 (seasonal), 6 (half-year), 12 (annual).`

**Error (daily):** `InvalidArgumentError: Invalid scale argument: 2197. Scale must be an integer in the range [1, 2196]. Common scales: 1 (daily), 7 (weekly), 30 (monthly), 90 (seasonal), 365 (annual).`

**Error (hourly):** `InvalidArgumentError: Invalid scale argument: 52705. Scale must be an integer in the range [1, 52704]. Common scales: 24 (daily), 168 (weekly), 720 (monthly), 2160 (seasonal), 8760 (annual, 8784 in the 366-day layout).`

**Cause:** The `scale` parameter is outside the valid range (1-72 for monthly data, 1-2196 for daily data, 1-52704 for hourly data) or is not an integer.

**Solution:** Use a valid scale value:

```python
# WRONG: scale too large for monthly data
# result = climate_indices.spi(precip_da, scale=100, ...)  # raises InvalidArgumentError

# CORRECT: use valid scale
result = climate_indices.spi(precip_da, scale=12, distribution=indices.Distribution.gamma)

# common monthly scales
spi_1 = climate_indices.spi(precip_da, scale=1, distribution=indices.Distribution.gamma)    # 1-month
spi_3 = climate_indices.spi(precip_da, scale=3, distribution=indices.Distribution.gamma)    # 3-month (seasonal)
spi_6 = climate_indices.spi(precip_da, scale=6, distribution=indices.Distribution.gamma)    # 6-month
spi_12 = climate_indices.spi(precip_da, scale=12, distribution=indices.Distribution.gamma)  # 12-month (annual)

# daily scales are counted in days (1-2196) and need daily data
spi_90 = climate_indices.spi(
    daily_precip_da, scale=90, distribution=indices.Distribution.gamma, periodicity=compute.Periodicity.daily
)  # 90-day
```
:::

### Invalid distribution

:::{warning}
**Error:** `InvalidArgumentError: Unsupported distribution: gamma_str. Supported distributions: gamma, pearson. Use indices.Distribution.gamma or indices.Distribution.pearson.`

**Cause:** The `distribution` parameter is not a valid `Distribution` enum member (e.g., you passed a string instead of the enum).

**Solution:** Use the `Distribution` enum:

```python
import climate_indices
from climate_indices.drought import indices

# WRONG: using string
# result = climate_indices.spi(precip_da, scale=6, distribution="gamma")  # raises InvalidArgumentError

# CORRECT: use enum
result = climate_indices.spi(
    precip_da,
    scale=6,
    distribution=indices.Distribution.gamma,  # enum member
    calibration_year_initial=1980,
    calibration_year_final=2010,
)

# available distributions
gamma_result = climate_indices.spi(precip_da, scale=6, distribution=indices.Distribution.gamma)
pearson_result = climate_indices.spi(precip_da, scale=6, distribution=indices.Distribution.pearson)
```
:::

### Invalid periodicity

:::{warning}
**Error:** `PeriodicityError: Invalid periodicity argument: weekly. Periodicity must be a Periodicity enum member. Supported values: monthly, daily, hourly. Use compute.Periodicity.monthly, compute.Periodicity.daily, or compute.Periodicity.hourly.`

**Cause:** The `periodicity` parameter is not a valid `Periodicity` enum member.

**Solution:** Use the `Periodicity` enum:

```python
from climate_indices import compute
from climate_indices.drought import indices

# WRONG: using string
# result = indices.spi(values, scale=6, periodicity="monthly", ...)  # raises PeriodicityError

# CORRECT: use enum (required on the NumPy path; xarray infers it automatically)
result = indices.spi(
    values_array,
    scale=6,
    distribution=indices.Distribution.gamma,
    data_start_year=1980,
    calibration_year_initial=1980,
    calibration_year_final=2010,
    periodicity=compute.Periodicity.monthly,  # enum member
)

# for daily data
result_daily = indices.spi(
    daily_values,
    scale=30,
    distribution=indices.Distribution.gamma,
    data_start_year=1980,
    calibration_year_initial=1980,
    calibration_year_final=2010,
    periodicity=compute.Periodicity.daily,
)
```

**Note:** When using xarray inputs, periodicity is automatically inferred from the time coordinate frequency.
:::

______________________________________________________________________

## Dask and Chunking Issues

### Multi-chunked time dimension

:::{warning}
**Error:** `CoordinateValidationError: Dimension 'time' is split across 4 chunks. Climate index computation requires this dimension in a single chunk. Rechunk using: data = data.chunk({'time': -1})`

**Cause:** Your Dask-backed DataArray has the time dimension split into multiple chunks. SPI/SPEI require the full time series for distribution fitting, so the time dimension must be in a single chunk.

**Solution:** Rechunk the time dimension to a single chunk while keeping spatial dimensions chunked:

```python
import xarray as xr
import climate_indices
from climate_indices.drought import indices

# load Dask-backed data
da = xr.open_mfdataset("precip_*.nc", chunks={"time": 120, "lat": 10, "lon": 10})["precipitation"]

# WRONG: time is chunked into multiple chunks
# result = climate_indices.spi(da, scale=6, ...)  # raises CoordinateValidationError

# CORRECT: rechunk time to single chunk, keep spatial chunks
da_rechunked = da.chunk({"time": -1, "lat": 10, "lon": 10})
result = climate_indices.spi(da_rechunked, scale=6, distribution=indices.Distribution.gamma)
```

**Performance tip:** Use `time=-1` to consolidate all time steps into a single chunk, and adjust spatial chunks to balance memory usage vs. parallelism. Materialize the result with `scheduler="processes"` so the CPU-bound blocks run in parallel across worker processes rather than serially under the default threaded scheduler; see the Operational Guidance section of [xarray_compatibility.md](https://github.com/monocongo/climate_indices/blob/main/docs/xarray_compatibility.md#operational-guidance).
:::

**Cross-reference:** See {doc}`xarray_migration` Pitfall 5.

### No overlapping time steps after alignment

:::{warning}
**Error:** `CoordinateValidationError: Input alignment resulted in empty intersection on 'time' coordinate. Primary input and secondary inputs have no overlapping time steps. Check that your input time ranges overlap.`

**Cause:** For multi-input functions (e.g., `spei` with precipitation and PET), the inputs have no overlapping time steps after alignment.

**Solution:** Ensure inputs cover the same time range:

```python
import xarray as xr
import climate_indices
from climate_indices.drought import indices

# check time ranges
print(f"Precip: {precip_da.time.min().values} to {precip_da.time.max().values}")
print(f"PET: {pet_da.time.min().values} to {pet_da.time.max().values}")

# WRONG: no overlap
# precip: 1980-2000, PET: 2010-2020
# result = climate_indices.spei(precip_da, pet_da, scale=6, ...)  # raises CoordinateValidationError

# CORRECT: ensure overlap
common_start = max(precip_da.time.min().values, pet_da.time.min().values)
common_end = min(precip_da.time.max().values, pet_da.time.max().values)

precip_aligned = precip_da.sel(time=slice(common_start, common_end))
pet_aligned = pet_da.sel(time=slice(common_start, common_end))

result = climate_indices.spei(
    precip_aligned,
    pet_aligned,
    scale=6,
    distribution=indices.Distribution.gamma,
)
```
:::

______________________________________________________________________

## NetCDF File Errors

### No module named 'h5py'

:::{warning}
**Error:** `ImportError: No module named 'h5py', backend not available. Please install 'h5py' into your Python environment.`

**Cause:** `h5netcdf` 1.8.0 made `h5py` an optional extra, and `climate-indices` 3.4.1 and earlier do
not require it themselves. A new installation then has no HDF5 library, so it cannot open or write
NetCDF4 files, and the command line cannot write any output. Computing indices on arrays already in
memory is not affected.

**Solution:** Use a release after 3.4.1, or install the library yourself (with `uv pip` in a uv environment):

```bash
pip install h5py
```

On Python 3.15, `h5py` has no prebuilt wheels yet, so install `netCDF4` instead:

```bash
pip install netCDF4
```

On macOS 14 or earlier and on musl Linux (Alpine), `netCDF4` has no wheel either and builds from source. Install
the [HDF5 and netCDF C libraries](development-guide.md#system-dependencies-for-netcdf-support) first, or use Python 3.14.

With 3.4.1 and earlier, `netCDF4` alone does not cover the command-line options `--pack` and
`--chunksizes input`, which need `h5py`.

On Python 3.15, any release gives the same error when your own call names `engine="h5netcdf"` and `h5py`
is not installed. Use `engine="netcdf4"` there.

Pinning `h5netcdf<1.8` does not help. On Python 3.14 and earlier it brings `h5py` back, but recent `xarray`
releases then fail with `'Variable' object has no attribute 'filters'`.
:::

______________________________________________________________________

## Notebook and Prepared-Input Workflow

The xarray/Dask tutorial
[notebooks/zarr_dask_spi_spei.ipynb](https://github.com/monocongo/climate_indices/blob/main/notebooks/zarr_dask_spi_spei.ipynb)
runs against a prepared sample store instead of ad-hoc inputs, so its failures
are mostly setup problems. Check this section before changing the notebook.

### Running the tutorial

One command prepares the pinned sample inputs (cached after the first run) and
executes the notebook from a fresh kernel:

```bash
bash scripts/smoke_e2e_notebook.sh
```

Interactively, run `uv sync --group dev` first, then **Restart Kernel → Run
All**. The smoke command executes into a scratch directory, so it never
overwrites the committed notebook.

### Missing prepared inputs

:::{warning}
**Error:** `FileNotFoundError: Prepared inputs not found: ../data/e2e/current. Generate them once with: uv run --group dev scripts/prepare_e2e_inputs.py`

**Cause:** `data/e2e/` is gitignored and no generation has been published
yet, or `CLIMATE_INDICES_E2E_DATA` points at a directory without a
`current` entry.

**Solution:** From the repository root:

```bash
uv run --group dev scripts/prepare_e2e_inputs.py
```

Then restart the kernel and rerun. The default `../data/e2e` resolves
against the kernel's working directory, which is `notebooks/` for the
documented launch commands; a kernel started elsewhere moves that default.
`CLIMATE_INDICES_E2E_DATA` overrides it (the test suite uses that
override), so set it to an absolute path when running from another
directory.
:::

### Input preparation and checksum failures

The preparation script downloads about 15 MB of pinned source NetCDF and
verifies each file's SHA-256 before use, so a stale or corrupted cache fails
loudly instead of feeding wrong values into the tutorial. Reruns need no
network access once `data/e2e/source/` is populated; delete that directory
and rerun when a checksum error names a file you did not modify. See
{doc}`research/nclimgrid-acquisition-and-redistribution`
for the source provenance and attribution constraints.

### Input contract mismatches

The notebook validates the prepared store before calculating, and each failure
names the contract it enforces:

- **Coordinates:** precipitation and PET must be exactly aligned before SPEI;
  partial overlap is not enough. See
  [Coordinate and Dimension Errors](#coordinate-and-dimension-errors) and
  {doc}`xarray_migration`.
- **Units:** inputs must be monthly totals in millimeters declared as
  `units == "mm"`. Relabeling the attribute is not a conversion; convert the
  values upstream instead.
- **Calibration Period:** `data_start_year` and the calibration years in the
  notebook's `pipeline_config` must match the prepared store and its
  `manifest.json`. See
  [Calibration period reversed or outside the record](#calibration-period-reversed-or-outside-the-record)
  and [ShortCalibrationWarning](#shortcalibrationwarning).
- **Missing data:** missing values must be `NaN`, missingness must match
  between precipitation and PET, and no cell may be partially missing across
  the time series, because distribution fitting needs one complete series per
  location. See [Insufficient non-NaN data](#insufficient-non-nan-data).
- **All-NaN results:** an all-NaN cell means the location never had enough
  valid data to fit; the notebook's guard treats those cells as unavailable
  instead of failing the whole grid.

### Time chunking

:::{warning}
**Error:** `CoordinateValidationError: Prepared store must keep time as a single chunk.`

**Cause:** spatial chunks parallelize independently, but distribution
fitting needs each location's full series, so `time` must be one chunk in
both the prepared store and the calculation input. See
[Multi-chunked time dimension](#multi-chunked-time-dimension) and
[docs/adr/0003-dask-time-dimension-single-chunk.md](https://github.com/monocongo/climate_indices/blob/main/docs/adr/0003-dask-time-dimension-single-chunk.md).

**Solution:** rechunk with `ds.chunk({"time": -1})` before calculating
(as the notebook does) and rewrite persistent stores with the complete
`time` dimension in a single chunk. Spatial chunk sizes are free to vary.
:::

### Apparent lack of parallelism

Dask parallelizes over spatial chunks, not over time. A grid no larger than
one spatial chunk produces a single task no matter how many workers exist; the
tutorial's 38x87 grid with 10x10 chunks yields roughly 40 spatial blocks, and
worker count alone is not evidence of parallelism. Inspect the chunk layout and
task graph (the notebook does) and expect scheduling overhead, not a speedup,
for a small sample. See [Dask and Chunking Issues](#dask-and-chunking-issues) and
[Performance Tuning](#performance-tuning).

### Optional dependencies

The notebook disables the Dask dashboard so the optional `bokeh` dependency
stays optional, and its plot cells need `matplotlib` from the `dev` group.
A minimum-dependency environment can execute the calculation cells without
plots, which is what `tests/test_e2e_with_dask.py` does against a synthetic
store.

______________________________________________________________________

## Warnings (Non-Fatal)

Warnings indicate potential data quality issues but do not prevent computation. You can choose to address them or suppress them if they're expected for your use case.

### ShortCalibrationWarning

**Warning:** `ShortCalibrationWarning: Calibration period is 25 years, shorter than the recommended minimum of 30 years. Distribution parameters may be less stable.`

**Cause:** Your calibration period is shorter than 30 years, which may not capture the full range of climate variability. `scpdsi()` issues this warning below 25 years instead: Wells et al. (2004) used stations with at least 25 complete years.

**Impact:** Distribution parameters may be less stable, affecting the reliability of standardized indices.

**Solution 1:** Extend the calibration period:

```python
# extend to at least 30 years
result = climate_indices.spi(
    precip_da,
    scale=6,
    distribution=indices.Distribution.gamma,
    calibration_year_initial=1980,
    calibration_year_final=2010,  # 31 years
)
```

**Solution 2:** Suppress if intentional (e.g., short historical record):

```python
import warnings
import climate_indices
from climate_indices.drought import indices
from climate_indices.exceptions import ShortCalibrationWarning

# suppress specific warning
warnings.filterwarnings("ignore", category=ShortCalibrationWarning)

result = climate_indices.spi(
    precip_da,
    scale=6,
    distribution=indices.Distribution.gamma,
    calibration_year_initial=1995,
    calibration_year_final=2020,  # 26 years - will warn but proceed
)
```

### CalibrationPeriodClampedWarning

**Warning:** `CalibrationPeriodClampedWarning: Calibration period 1981-2010 is not covered by the record, so the fit used 1990-2020 instead.`

When only a boundary mass was counted, the message ends `so the zero mass was counted over 1990-2020 instead.` for gamma, and `so each missing boundary mass was counted over 1990-2020 instead.` for beta.

**Cause:** The requested calibration years are not all inside the input's years. The gamma, Pearson Type III, log-logistic, GEV and beta fits, the empirical ranking and SPAI clamp such a window: a window that starts inside the record and ends one year past it keeps its start and is cut at the last year, and any other window the record does not cover is replaced by the whole record. The same clamping applies when `fitting_params` supplies the gamma or beta `alpha` and `beta` but not `prob_zero`, or for beta not `prob_one`. Nothing is fitted then, but each missing mass is counted over the clamped years.

**Impact:** The result is valid, but the fit, or each missing boundary mass, comes from the years the warning names, not the years you asked for. Supplied `alpha` and `beta` are used unchanged. The xarray result's `calibration_year_initial` and `calibration_year_final` attributes hold the years used, and the warning's `requested_years` and `effective_years` attributes hold both windows.

**Solution:** Request a window inside the record, or accept the years the warning names:

```python
result = climate_indices.spi(
    precip_da,
    scale=6,
    distribution=indices.Distribution.gamma,
    calibration_year_initial=1990,  # the record's first year
    calibration_year_final=2020,  # the record's last year
)
```

If you supply `alpha` and `beta`, add the masses that belong to them to `fitting_params`: `prob_zero` for gamma, and `prob_zero` and `prob_one` for beta. A complete set counts nothing from the record, so it emits no warning.

### MissingDataWarning

**Warning:** `MissingDataWarning: Calibration period has 25% missing data (threshold: 20%). Distribution fitting may be less reliable.`

**Cause:** More than 20% of values in the calibration period are NaN, which can affect distribution parameter estimates.

**Impact:** Distribution fitting may be less reliable, potentially affecting index values.

**Solution 1:** Fill or interpolate missing values (use with caution):

```python
# interpolate missing values
precip_filled = precip_da.interpolate_na(dim="time", method="linear", limit=3)
result = climate_indices.spi(precip_filled, scale=6, distribution=indices.Distribution.gamma)
```

**Solution 2:** Use a different calibration period with less missing data:

```python
# assess missing data by period
for start_year in range(1950, 2000, 10):
    end_year = start_year + 30
    period_data = precip_da.sel(time=slice(str(start_year), str(end_year)))
    missing_pct = period_data.isnull().mean().values * 100
    print(f"{start_year}-{end_year}: {missing_pct:.1f}% missing")

# use period with lowest missing data
```

**Solution 3:** Suppress if expected:

```python
import warnings
from climate_indices.exceptions import MissingDataWarning

warnings.filterwarnings("ignore", category=MissingDataWarning)
```

### GoodnessOfFitWarning

**Warning:** `GoodnessOfFitWarning: Fitted gamma distribution shows poor fit quality for 120 out of 480 time steps (Kolmogorov-Smirnov p-value < 0.05). Index values may be less reliable for these periods.`

**Cause:** Kolmogorov-Smirnov goodness-of-fit tests indicate the fitted distribution doesn't adequately represent the empirical data for some time steps.

**Impact:** Index values may be less reliable for time steps with poor fit.

**Solution 1:** Try a different distribution:

```python
# if Gamma shows poor fit, try Pearson
result = climate_indices.spi(
    precip_da,
    scale=6,
    distribution=indices.Distribution.pearson,  # instead of gamma
    calibration_year_initial=1980,
    calibration_year_final=2010,
)
```

**Solution 2:** Inspect and address data quality:

```python
# check for outliers or anomalous periods
precip_da.plot()

# remove outliers
q01, q99 = precip_da.quantile([0.01, 0.99])
precip_clipped = precip_da.clip(min=q01, max=q99)
```

**Solution 3:** Suppress if acceptable:

```python
import warnings
from climate_indices.exceptions import GoodnessOfFitWarning

warnings.filterwarnings("ignore", category=GoodnessOfFitWarning)
```

### InputAlignmentWarning

**Warning:** `InputAlignmentWarning: Input alignment dropped 12 time step(s) from primary input. Original size: 492, aligned size: 480. Computation will use only the intersection of input time ranges.`

**Cause:** When aligning multiple inputs (e.g., precipitation and PET for SPEI), some time steps were dropped because they don't exist in all inputs.

**Impact:** Computation uses only the intersection of input time ranges, potentially reducing the output time series length.

**Solution 1:** Ensure inputs have identical time coordinates before calling the function:

```python
# align time coordinates explicitly without silently dropping spatial grid cells
precip_aligned, pet_aligned = xr.align(
    precip_da,
    pet_da,
    join="inner",
    exclude=[d for d in precip_da.dims if d != "time"],
)

print(f"Precip: {len(precip_aligned.time)} time steps")
print(f"PET: {len(pet_aligned.time)} time steps")

result = climate_indices.spei(precip_aligned, pet_aligned, scale=6, distribution=indices.Distribution.gamma)
```

**Solution 2:** Suppress if expected (e.g., intentionally using different time ranges):

```python
import warnings
from climate_indices.exceptions import InputAlignmentWarning

warnings.filterwarnings("ignore", category=InputAlignmentWarning)
```

### Suppressing all library warnings

To suppress all `climate_indices` warnings at once, filter by the base warning class:

```python
import warnings
import climate_indices
from climate_indices.drought import indices
from climate_indices.exceptions import ClimateIndicesWarning

# suppress all library warnings
warnings.filterwarnings("ignore", category=ClimateIndicesWarning)

# now all ShortCalibrationWarning, MissingDataWarning, etc. are suppressed
result = climate_indices.spi(precip_da, scale=6, distribution=indices.Distribution.gamma)
```

______________________________________________________________________

## Performance Tuning

### When to use Dask

Use Dask-backed xarray DataArrays when your dataset doesn't fit in memory or when you need parallel computation across spatial dimensions.

**Use Dask when:**

- Dataset size > available RAM (e.g., global gridded data at fine resolution)
- Computing indices for large spatial grids (e.g., 1000+ grid points)
- Processing multiple files that together exceed memory

**Example:**

```python
import xarray as xr
import climate_indices
from climate_indices.drought import indices

# load large dataset with Dask chunking, then consolidate time across files into one chunk
da = xr.open_mfdataset(
    "precip_*.nc",
    chunks={"lat": 50, "lon": 50},
    parallel=True,
)["precipitation"].chunk({"time": -1})

# compute SPI in parallel across spatial chunks
result = climate_indices.spi(da, scale=6, distribution=indices.Distribution.gamma)

# write to disk (triggers computation)
result.to_netcdf("spi_6.nc")
```

**Don't use Dask when:**

- Working with 1-D time series (single location)
- Small grids (< 100 spatial points)
- Dataset fits comfortably in memory (< 50% of available RAM)

### Chunking strategy

For climate indices, the optimal chunking strategy is:

- **Time dimension:** Single chunk (`time=-1`) — required for distribution fitting
- **Spatial dimensions:** Chunked for parallelism (`lat=10-100`, `lon=10-100`)

**Example:**

```python
# good chunking for climate indices
da_chunked = da.chunk({"time": -1, "lat": 50, "lon": 50})

# bad chunking: time split across chunks
# da_bad = da.chunk({"time": 120, "lat": 50, "lon": 50})  # will raise error
```

**Chunk size guidelines:**

- Budget the fit's peak working set, not just the raw input block: for a
  480-step monthly gamma/Pearson fit the working set is roughly 16x the
  block's own float64 bytes, since the fitting path holds block-sized
  temporaries alongside the input.
- Keep a block's working set under roughly 100 MB: about 1,600 cells on a
  480-step monthly grid, or a ~7x7 block on daily grids (up to 366 steps per
  cell-year).
- Example: `480 * 8 * 20 * 20 = 1.5 MB` raw per block, about 24 MB of
  working set (good); the same grid in 50x50 blocks costs ~150 MB of working
  set, which exceeds the guidance above.

See {doc}`xarray_compatibility` for the measured working-set figures.

### Memory management

For large datasets, manage memory carefully to avoid crashes:

**Strategy 1:** Write results to disk incrementally:

```python
import climate_indices
import xarray as xr
from climate_indices.drought import indices

# process each variable separately; consolidate time across files into one chunk
ds = xr.open_mfdataset("data_*.nc", chunks={"lat": 50, "lon": 50}).chunk({"time": -1})

spi_3 = climate_indices.spi(ds["precipitation"], scale=3, distribution=indices.Distribution.gamma)
spi_3.to_netcdf("output/spi_3.nc")  # write and free memory
del spi_3

spi_6 = climate_indices.spi(ds["precipitation"], scale=6, distribution=indices.Distribution.gamma)
spi_6.to_netcdf("output/spi_6.nc")
del spi_6
```

**Strategy 2:** Monitor memory usage:

```python
import climate_indices
import psutil
from climate_indices.drought import indices

def check_memory():
    mem = psutil.virtual_memory()
    print(f"Memory: {mem.percent}% used ({mem.available / 1e9:.1f} GB available)")

check_memory()
result = climate_indices.spi(large_da, scale=6, distribution=indices.Distribution.gamma)
check_memory()
```

**Strategy 3:** Lazy evaluation with `.persist()`:

```python
# compute and cache in distributed memory (if using Dask cluster)
da_persisted = da.persist()

# now subsequent operations are fast
spi_3 = climate_indices.spi(da_persisted, scale=3, distribution=indices.Distribution.gamma)
spi_6 = climate_indices.spi(da_persisted, scale=6, distribution=indices.Distribution.gamma)
```

### CLI --chunksizes option

The `process_climate_indices` CLI's `--chunksizes` option controls how the
**output file** is chunked; it does not change the compute chunking. It accepts
exactly two values:

- `none` (default): the writer chooses the output layout
- `input`: copy the first eligible input variable's on-disk chunks to the output, trimmed to the output's shape (`kbdi` copies the precipitation variable's chunks)

```bash
# default: writer-chosen output chunking
process_climate_indices --index spi --periodicity monthly --netcdf_precip precip.nc \
    --var_name_precip precipitation --output_file_base spi \
    --scales 3 --calibration_start_year 1981 --calibration_end_year 2010

# match the input file's on-disk chunking
process_climate_indices --index spi --periodicity monthly --netcdf_precip precip.nc \
    --var_name_precip precipitation --output_file_base spi_input_chunks \
    --scales 3 --calibration_start_year 1981 --calibration_end_year 2010 \
    --chunksizes input
```

A coordinate of the output, such as `time`, keeps the zlib compression that it has in the input. A
coordinate that the input compresses with zstd, szip, bzip2 or blosc can be written without compression,
because the output writer does not support every filter. This depends on the installed libraries and on
the options. The values of the coordinate do not change.

The command line opens the input files itself, so rechunking a dataset in Python
does not affect it. To change how the computation is chunked, use the Python API
and rechunk the input before the call (e.g.
`ds.chunk({"time": -1, "lat": 20, "lon": 20})`) per the chunk size guidelines
above.

### When NOT to use Dask

Dask adds overhead, so avoid it for small datasets:

```python
import xarray as xr
import climate_indices
from climate_indices.drought import indices

# small 1-D time series: use in-memory (no chunks)
precip_small = xr.open_dataarray("station_precip.nc")  # no chunks= argument

# this will use fast in-memory computation
result = climate_indices.spi(precip_small, scale=6, distribution=indices.Distribution.gamma)

# for small grids, load into memory explicitly
precip_grid = xr.open_dataarray("regional_precip.nc", chunks={"time": -1, "lat": 10, "lon": 10})
precip_in_memory = precip_grid.compute()  # load to memory

# now compute without Dask overhead
result = climate_indices.spi(precip_in_memory, scale=6, distribution=indices.Distribution.gamma)
```

______________________________________________________________________

## Logging and Debugging

### Enable DEBUG logging

Enable detailed logging to diagnose issues:

```{testsetup} troubleshooting-logging
import logging

_root = logging.getLogger()
_previous_level = _root.level
_previous_handlers = _root.handlers[:]
import numpy as np
import pandas as pd
import xarray as xr

rng = np.random.default_rng(42)
time = pd.date_range("1990-01-01", periods=360, freq="MS")
precip_da = xr.DataArray(
    rng.gamma(2.0, 30.0, size=time.size),
    coords={"time": time},
    dims=("time",),
    attrs={"units": "mm/month"},
)
```

```{testcode} troubleshooting-logging
from climate_indices import configure_logging, spi
from climate_indices.drought.indices import Distribution

# enable DEBUG level (default is INFO)
configure_logging(log_level="DEBUG")

# now all operations will log detailed information
result = spi(precip_da, scale=6, distribution=Distribution.gamma)
```

```{testcode} troubleshooting-logging
:hide:

import logging

_root_logger = logging.getLogger()
assert _root_logger.level == logging.DEBUG
assert type(_root_logger.handlers[-1].formatter.processors[-1]).__name__ == "ConsoleRenderer"
```

```{testcleanup} troubleshooting-logging
from climate_indices.logging_config import _reset_logging_for_testing

_root.handlers = _previous_handlers
_root.setLevel(_previous_level)
_reset_logging_for_testing()
```

Only the first `configure_logging()` call in a process has an effect. To change both settings,
pass them together: `configure_logging(log_format="json", log_level="DEBUG")`.

**Using the environment variable**

The CLI reads `CLIMATE_INDICES_LOG_LEVEL` on startup. In a Python script, call
`configure_logging()` without a `log_level` argument to use this setting.

```bash
# set log level via environment variable
export CLIMATE_INDICES_LOG_LEVEL=DEBUG

# run your Python script
python my_script.py
```

### JSON log format

For production environments or log aggregation (e.g., Elasticsearch, Splunk), use JSON format:

```{testsetup} troubleshooting-logging-json
import logging

_root = logging.getLogger()
_previous_level = _root.level
_previous_handlers = _root.handlers[:]
```

```{testcode} troubleshooting-logging-json
from climate_indices import configure_logging

# emit structured JSON logs
configure_logging(log_format="json", log_level="INFO")

# logs are now JSON-formatted, e.g.:
# {"event": "xarray_adapter_completed", "function_name": "spi", "input_shape": [480], ...}
```

```{testcode} troubleshooting-logging-json
:hide:

import logging

_root_logger = logging.getLogger()
assert _root_logger.level == logging.INFO
assert type(_root_logger.handlers[-1].formatter.processors[-1]).__name__ == "JSONRenderer"
```

```{testcleanup} troubleshooting-logging-json
from climate_indices.logging_config import _reset_logging_for_testing

_root.handlers = _previous_handlers
_root.setLevel(_previous_level)
_reset_logging_for_testing()
```

### Key logging events

The library emits structured log events for important operations:

```{list-table}
:header-rows: 1
:widths: 30 70
* - Event
  - Description
* - `parameters_inferred`
  - Temporal parameters inferred from time coordinate
* - `nan_detected_in_input`
  - NaN values found in input data
* - `input_alignment_dropped_data`
  - Time steps dropped during multi-input alignment
* - `calculation_started`
  - Climate index calculation started
* - `calculation_completed`
  - Climate index calculation completed successfully
* - `calculation_failed`
  - Climate index calculation failed with error
* - `distribution_fallback`
  - A Pearson Type III fit failed and another distribution was used instead (gamma for SPI,
    normal for SPAI), with `from_distribution`, `to_distribution`, `reason`, and `context` fields
* - `time_dimension_missing`
  - Time dimension not found in DataArray
* - `time_coordinate_not_monotonic`
  - Time coordinate is not monotonically increasing
* - `multi_chunked_dimension`
  - Dimension required in a single chunk split across multiple Dask chunks
* - `insufficient_data_for_scale`
  - Time series too short for requested scale
```

**Example DEBUG output:**

```text
2026-02-10T15:30:45.123Z event='parameters_inferred' function_name='spi' data_start_year='1980' periodicity='monthly' calibration_year_initial='1980' calibration_year_final='2020'
2026-02-10T15:30:45.234Z event='nan_detected_in_input' function_name='spi' nan_count=45 nan_ratio=0.0938 total_values=480
2026-02-10T15:30:48.567Z event='xarray_adapter_completed' function_name='spi' input_shape=(480,) output_shape=(480,) inferred_params=True
```

______________________________________________________________________

## Getting Help

If this guide doesn't resolve your issue:

**Report a bug or request help:**

- GitHub Issues: <https://github.com/monocongo/climate_indices/issues>

- Search existing issues first: <https://github.com/monocongo/climate_indices/issues?q=is%3Aissue>

- When reporting, include:

  - Full error message and traceback
  - Minimal code example that reproduces the issue
  - Data characteristics (shape, time range, frequency)
  - Library version: `python -c "import climate_indices; print(climate_indices.__version__)"`

**Contributing:**

- Contributing guidelines: <https://github.com/monocongo/climate_indices/blob/main/CONTRIBUTING.md>
- Pull requests welcome for bug fixes and documentation improvements

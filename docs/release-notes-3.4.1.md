# climate_indices 3.4.1 release notes

The release date is 2026-12-26. This patch fixes input checks, fitting warnings
and citation metadata. Index values change in two cases only, where 3.4.0
computed wrong numbers: a masked or negative available water capacity in the
Palmer indices, and years in a narrow NumPy integer type that overflowed. Some
calls now raise an error or succeed for the first time. See the
[upgrade guidance](deprecations/api-changes.md#upgrade-considerations-for-341)
and the [full changelog](https://github.com/monocongo/climate_indices/blob/main/CHANGELOG.md).

## Palmer indices

`pdsi()` and `scpdsi()` now treat a masked or negative available water
capacity (AWC), such as a -9999 missing code, as missing. 3.4.0 computed
plausible but wrong values for it with no warning. In a `pdsi()` grid, the
affected cells are now NaN and a warning counts them. For a single location,
the call raises `ConvergenceError`, or `compute()` raises it on Dask input. A
location with no precipitation data is still NaN, with no error or warning
about its AWC.

The documentation now says that the PDSI and PHDI of the latest months are
provisional: they can change when later months are added to the record.

## Calibration and fitting

Calibration years and a `data_start_year` in a narrow NumPy integer type, such
as `np.int16`, now give the same result as Python integers. In 3.4.0 they could
overflow, so `percentage_of_normal()`, `flood_index()` and `scpdsi()` could use
the wrong years. An 8-bit `data_start_year` could also affect SPI, SPEI, SPAI,
the other standardized indices, `fit_diagnostics()` and
`suitability.pit_uniformity()`.

For a single in-memory xarray series with missing values, the 30-year
sample check now counts observations in the years the fit actually uses.
`spi()` and `spei()` on daily data, and `standardized_index()`,
`energy.srepi()`, `energy.srli()` and `energy.standardized_demand_index()` on
daily or hourly data, can also warn when the first input has no observed
February 29 in the Calibration Period. In that case the fit uses interpolated
values for that day in common years and missing values in leap years.

Pearson Type III, log-logistic and GEV fits now exclude grid cells missing
throughout the record from the fit failure rate. A cell with observations
only outside the Calibration Period still counts as a failed fit.

## Fire weather and antecedent precipitation

KBDI and the Canadian Fire Weather Index System functions now accept empty
spatial grids and handle narrow NumPy integers such as `np.int8(30)` for
`spin_up` like Python integers. KBDI, CFFWIS and the Antecedent Precipitation
Index also handle a zero-length time axis on Dask input. For CFFWIS, keep
the latitude coordinate in a single chunk when using an empty time axis.

## Citation and source archives

The citation metadata corrects the author's ORCID iD. The GitHub source
archive includes the NetCDF data for `example_data/example_nclimgrid_lowres.nc`,
so the file opens without a separate Git LFS download.

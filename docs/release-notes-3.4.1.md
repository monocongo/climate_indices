# climate_indices 3.4.1 release notes

The release date is 2026-12-26. This patch fixes input checks, fitting warnings
and citation metadata. Index values stay the same wherever both 3.4.0 and
3.4.1 compute them. Some calls now raise an error or succeed for the first
time. See the [upgrade guidance](deprecations/api-changes.md#upgrade-considerations-for-341)
and the [full changelog](https://github.com/monocongo/climate_indices/blob/main/CHANGELOG.md).

## Calibration and fitting

For a single in-memory xarray series with missing values, the 30-year
sample check now counts observations in the years the fit actually uses.
When fitting daily or hourly data, `spi()`, `spei()` and `standardized_index()`
can also warn when the first input has no observed February 29 in the
Calibration Period. In that case the fit uses interpolated values for
that day in common years and missing values in leap years.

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
archive includes the NetCDF data for `example_data/example_nclimgrid_lowres.nc`
so the example works without a separate Git LFS download.

# climate_indices 3.4.0 release notes

Released 2026-12-14. It rewrites the L-moment estimators, adds censored
and zero-inflated fits, moves more kernels to Rust, and marks the
self-calibrating Palmer index experimental. See the
[full changelog](https://github.com/monocongo/climate_indices/blob/main/CHANGELOG.md)
and {doc}`the migration guide <deprecations/api-changes>`.

## Refit saved Pearson Type III parameters

Pearson Type III fits now solve the gamma shape against its incomplete-beta
relation instead of a rational approximation, on both the Python and Rust
backends. SPI, SPEI and SPAI values fitted to Pearson Type III change. Skewness
moves by up to about 1.5e-5, relative. The committed 6-month SPI scores move by
up to 4.3e-5, and SPEI values in a synthetic 40-year monthly series moved by up
to 1.7e-4. Supply newly fitted parameters in place of saved ones.

Pearson Type III SPI zeros and traces also change in calendar steps whose
probability of zero `p0` is above 0 and whose fitted distribution has mass below
zero: they now score from `p0 + (1 - p0) F(0)` and rise. See the
*Numerical changes* section of the changelog for every output that moves.

## L-moments, censored and zero-inflated fits

`climate_indices.lmoments` is a clean-room rewrite from Hosking and Wallis
(1997) and now exposes the sample L-moments, estimators and CDFs. It also fits
left-censored samples (GEV, GLO and Pearson Type III) and zero-inflated
mixtures. See [the reference](reference.md#climate_indiceslmoments).

With the Rust extension and `np.errstate(all="ignore")`, the censored and
zero-inflated helpers, the beta fit and CDF, and the GEV fit can run in Rust.
NumPy's default error policy stays in Python, except in the `suitability` CDF and
bootstrap-refit calls. The `fit_censored` Pearson Type III fit always runs in
Python.

## The self-calibrating Palmer index is experimental

`scpdsi()` was written with reference to GPL-3 source, and the licence terms of
this implementation are undetermined. Its results and its licence status may
change in any release. PDSI, PHDI, PMDI and the Z-index are unaffected. See
[Palmer provenance](licensing.md#palmer-provenance). `THIRD_PARTY_NOTICES.md` and
the crate `LICENSE` carry the same notice.

## Check output attributes and missing-data handling

Each declared output range is now defined once. CLI Palmer outputs no longer
carry `valid_min` and `valid_max`, PNP no longer declares `valid_min: 0`, CLI
Thornthwaite PET loses its upper bound, and xarray SPEI and Thornthwaite PET
gain bounds. Computed xarray outputs no longer copy the input's valid range. See
[Output range metadata](deprecations/api-changes.md#output-range-metadata).

`standardized_output_bounds()` and `spi_output_attributes()` in
`climate_indices.cf_metadata_registry` are deprecated and will be removed in
4.0.0; see [CF range helpers](deprecations/api-changes.md#cf-range-helpers-deprecated-in-340).

`pdsi()` no longer returns 0.00 where it cannot compute PDSI. A location's record
ends at its first missing month, and a location that cannot be calibrated raises
`ConvergenceError` or is NaN in a spatial block.

On a masked grid, a gamma fit can warn `Mean of empty slice` for cells with no
data. [Masked grids](data_requirements.md#masked-grids) gives the supported
warning filter and its limits.

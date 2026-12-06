//! Pearson Type III kernels behind SPI and SPEI when fitted to Pearson Type III.
//!
//! Provenance: the L-moment fit is a Rust rendering of `climate_indices.lmoments.pelpe3`,
//! itself a clean-room implementation of the Pearson type III section of Appendix A in
//! J. R. M. Hosking and J. R. Wallis, *Regional Frequency Analysis: An Approach Based
//! on L-Moments* (Cambridge University Press, 1997). No GPL source was consulted.
//! The CDF follows `scipy.stats.pearson3` (Vogel and McMartin, 1991).
//!
//! The Python implementations in `climate_indices.compute` and
//! `climate_indices.lmoments` stay the reference oracle;
//! `tests/test_native_parity_distributions.py` checks these kernels against them at
//! `rtol = atol = 1e-10`. Calibration-period selection, the fallback to gamma,
//! goodness-of-fit checks, support-limit masks, zero placement, output scales,
//! warnings, and logging all stay in Python.

use std::f64::consts::PI;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Zip};

use crate::ClimateError;
use crate::gamma::{gamma_cdf, gamma_sf};
use crate::lmoments::{sample_lmoments, usable};
use crate::special::{find_root, incbet, ndtr, poch};

/// `|tau_3|` at or below which the fit is the normal distribution.
const NORMAL_LIMIT: f64 = 1e-8;

/// Gamma shape from which the large-shape expansion replaces the incomplete-beta root.
const ASYMPTOTIC_SHAPE: f64 = 1000.0;

/// `1 - |tau_3|` below which the series in that gap replaces the incomplete-beta root.
const SERIES_GAP: f64 = 1e-3;

/// Gamma shape over the gap, in ascending powers of the gap, as
/// `lmoments._PE3_SERIES_COEFFICIENTS`.
const SERIES_COEFFICIENTS: [f64; 6] = [
    0.360_673_760_222_240_85,
    0.410_039_468_331_394_8,
    0.473_694_484_613_908_3,
    0.548_158_691_499_311_7,
    0.631_558_408_343_533,
    0.722_618_214_989_627_7,
];

/// Fewest non-zero values a column needs for a Pearson Type III fit.
const MIN_NON_ZERO_VALUES: usize = 4;

/// SciPy's brute-force divide between the normal and Pearson Type III CDF.
const NORMAL_TRANSITION_SKEW: f64 = 0.000_016;

/// Pearson Type III fit of every column of a calibration block.
///
/// A column that cannot be fitted has `valid == false` and zero parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct PearsonFit {
    /// Probability of Zero per calibration column.
    pub probabilities_of_zero: Array1<f64>,
    /// Location per column, in the input's units.
    pub locs: Array1<f64>,
    /// Scale per column, in the input's units.
    pub scales: Array1<f64>,
    /// Dimensionless skewness per column.
    pub skews: Array1<f64>,
    /// Whether each column has a usable fit.
    pub valid: Array1<bool>,
}

/// Probability of zero and L-moment Pearson Type III `(loc, scale, skew)` of one column.
fn fit_column(column: ArrayView1<'_, f64>, sorted: &mut Vec<f64>) -> Option<[f64; 4]> {
    let mut zeros = 0_usize;
    let mut non_missing = 0_usize;
    for &x in column {
        if !x.is_nan() {
            non_missing += 1;
            if x == 0.0 {
                zeros += 1;
            }
        }
    }
    if non_missing - zeros < MIN_NON_ZERO_VALUES {
        return None;
    }
    let probability_of_zero = if zeros > 0 {
        zeros as f64 / non_missing as f64
    } else {
        0.0
    };

    let [loc, scale, skew] = pelpe3(sample_lmoments(
        column.iter().filter(|&&x| x != 0.0),
        sorted,
    )?);
    // NaN where the L-moments were unusable
    (scale.is_finite() && scale > 0.0 && skew.is_finite()).then_some([
        probability_of_zero,
        loc,
        scale,
        skew,
    ])
}

/// `[mean, standard deviation, skewness]` from `[lambda_1, lambda_2, tau_3]`, as
/// `lmoments.pelpe3`; all NaN where the L-moments are not [`usable`].
pub(crate) fn pelpe3(moments: [f64; 3]) -> [f64; 3] {
    if !usable(moments) {
        return [f64::NAN; 3];
    }
    let [loc, second, skewness] = moments;
    let t3 = skewness.abs();
    if t3 <= NORMAL_LIMIT {
        return [loc, second * PI.sqrt(), 0.0];
    }
    let shape = gamma_shape(t3);
    // poch(a, 1/2) = Gamma(a + 1/2) / Gamma(a), accurate where a difference of lgam cancels
    let scale = second * (PI.sqrt() * (shape.sqrt() / poch(shape, 0.5)));
    [loc, scale, 2.0_f64.copysign(skewness) / shape.sqrt()]
}

/// Rational approximation of the gamma shape with L-skewness `t3`; good to about 3e-5.
fn start_shape(t3: f64) -> f64 {
    if t3 < 0.333_333_333 {
        let z = 3.0 * PI * (t3 * t3);
        (1.0 + 0.2906 * z) / (z + 0.1882 * (z * z) + 0.0442 * z.powf(3.0))
    } else {
        let z = 1.0 - t3;
        (0.36067 * z - 0.59567 * (z * z) + 0.25361 * z.powf(3.0))
            / (1.0 - 2.78861 * z + 2.56096 * (z * z) - 0.77045 * z.powf(3.0))
    }
}

/// Gamma shape whose L-skewness is `t3`, for `0 < t3 < 1`, as `lmoments._pe3_gamma_shape`.
fn gamma_shape(t3: f64) -> f64 {
    // Near unit L-skewness, the incomplete beta loses the gap to 2/3. Sum the series in that gap.
    let gap = 1.0 - t3;
    if gap < SERIES_GAP {
        // Horner in the order of NumPy's polyval, without mul_add, so both backends agree
        return gap
            * SERIES_COEFFICIENTS
                .iter()
                .rev()
                .fold(0.0, |sum, &term| sum * gap + term);
    }
    // inverse of tau_3 = (1 + 11/216/a - 0.026138/a^2 ...) / sqrt(3 pi a)
    let leading = 1.0 / (3.0 * PI * (t3 * t3));
    if leading >= ASYMPTOTIC_SHAPE {
        return leading + 11.0 / 108.0 - 0.060_056_6 / leading;
    }
    let start = start_shape(t3);
    find_root(
        |a| 6.0 * incbet(a, 2.0 * a, 1.0 / 3.0) - 3.0 - t3,
        0.9 * start,
        1.1 * start,
    )
    // a failed solve keeps the rational start, as lmoments._pe3_gamma_shape does
    .unwrap_or(start)
}

/// L-moment Pearson Type III parameters and probability of zero for each column.
///
/// # Numerical contract
///
/// - Python source: `compute._pearson_parameters_spatial` with
///   `lmoments.fit_spatial` (`lmoments.pelpe3`), which `compute.calculate_time_step_params`
///   mirrors one time step at a time.
/// - Inputs: `calibration`, shaped (years, columns), one column per calendar step
///   (and grid cell), already restricted to the calibration years.
/// - Outputs: a [`PearsonFit`] with one value per column.
/// - Zero semantics: zeros count toward the probability of zero, `zeros /
///   non-missing`, but are excluded from the continuous L-moment sample, as in Python.
/// - NaN semantics: NaN is missing. A column with fewer than four non-zero
///   values, fewer than four non-missing values, a non-positive second
///   L-moment, or `|tau_3| >= 1` (or a NaN there) is invalid.
/// - Numerics: for `|tau_3| <= 1e-8` the fit is the normal distribution, a zero
///   skew and `scale = lambda_2 * sqrt(pi)`. Otherwise the gamma shape `a` solves
///   `6 I_{1/3}(a, 2a) - 3 = |tau_3|` from a rational start; from `a = 1000` a
///   large-shape expansion replaces the root, and within 1e-3 of unit L-skewness
///   a series of `a` in `1 - |tau_3|` does. `skew` is `2 / sqrt(a)` with the sign
///   of `tau_3`, and `gamma(a + 1/2) / gamma(a)` in `scale` is Cephes `poch`, which
///   keeps a large `a` accurate. The incomplete beta is Cephes `incbet` where
///   Python calls `scipy.special.betainc`, so roots agree to rounding, not to the ulp.
///
/// The fit uses sample L-moments and the Pearson type III estimate of Hosking and
/// Wallis (1997), Appendix A.
/// Values, locations, and scales share units, usually mm; skews and zero masses are dimensionless.
/// Calendar columns follow [`crate`]; the caller selects the Calibration Period.
/// Invalid columns, including empty and constant columns, retain zero parameters
/// and zero probability of zero, with `valid == false`. No gamma fallback occurs here.
/// See the `Measured accuracy` section in [`crate`], entry `spi_pearson` in
/// `tests/parity_registry.py`. It measures a complete workflow, not isolated fits.
pub fn pearson_parameters(calibration: ArrayView2<'_, f64>) -> PearsonFit {
    let columns = calibration.ncols();
    let mut fit = PearsonFit {
        probabilities_of_zero: Array1::zeros(columns),
        locs: Array1::zeros(columns),
        scales: Array1::zeros(columns),
        skews: Array1::zeros(columns),
        valid: Array1::from_elem(columns, false),
    };
    let mut sorted = Vec::with_capacity(calibration.nrows());
    Zip::from(&mut fit.probabilities_of_zero)
        .and(&mut fit.locs)
        .and(&mut fit.scales)
        .and(&mut fit.skews)
        .and(&mut fit.valid)
        .and(calibration.columns())
        .for_each(|p0, loc, scale, skew, valid, column| {
            if let Some(parameters) = fit_column(column, &mut sorted) {
                [*p0, *loc, *scale, *skew] = parameters;
                *valid = true;
            }
        });
    fit
}

/// `scipy.stats.pearson3.cdf(x, skew, loc=loc, scale=scale)`, including its argument handling.
///
/// # Numerical contract
///
/// NaN when the skew is not finite, the scale is not positive, or the
/// standardized value is NaN; 1 at +inf and 0 at -inf; the normal CDF when
/// `|skew| < 1.6e-5`; otherwise the gamma CDF (positive skew) or survival
/// function (negative skew) of `beta * (z - zeta)` with shape `alpha = beta^2`.
/// This is the Vogel and McMartin (1991) parameterization used by SciPy 1.17.0.
/// `x`, `loc`, and `scale` share units; `skew` and the probability are dimensionless.
/// This scalar function has no calendar interpretation or discrete zero mass.
/// Zero is an ordinary value. The gamma support limits return 0 or 1.
/// See the `Measured accuracy` section in [`crate`], entry `spi_pearson` in
/// `tests/parity_registry.py`. It measures a complete workflow, not this isolated CDF.
pub fn pearson_cdf(x: f64, skew: f64, loc: f64, scale: f64) -> f64 {
    let z = (x - loc) / scale;
    if !(skew.is_finite() && scale > 0.0) || z.is_nan() {
        return f64::NAN;
    }
    if z == f64::INFINITY {
        return 1.0;
    }
    if z == f64::NEG_INFINITY {
        return 0.0;
    }
    if skew.abs() < NORMAL_TRANSITION_SKEW {
        return ndtr(z);
    }
    let beta = 2.0 / skew;
    let alpha = beta * beta;
    let zeta = 0.0 - alpha / beta;
    let transformed = beta * (z - zeta);
    if skew > 0.0 {
        gamma_cdf(transformed, alpha, 1.0)
    } else {
        gamma_sf(transformed, alpha)
    }
}

/// Pearson Type III CDF of each value, one `(skew, loc, scale)` per column.
///
/// # Numerical contract
///
/// - Python source: the `scipy.stats.pearson3.cdf` call in `compute._pearson_fit`.
/// - Inputs: `values` shaped (years, columns); `skews`, `locs`, and `scales`
///   with one value per column.
/// - Outputs: the CDF shaped like `values`, before Python applies the zero,
///   trace, and support-limit masks and the probability of zero.
/// - Zero semantics: a zero is an ordinary value here; its zero mass is applied
///   by Python afterwards.
/// - NaN semantics: a NaN value, and every value under a parameter set whose
///   skew is not finite or whose scale is not positive (or NaN), is NaN.
/// - Invalid input: that is the only handling; nothing is rejected, as in SciPy.
///
/// Returns [`ClimateError::ShapeMismatch`] when a parameter's length is not the
/// number of columns.
///
/// Each element uses [`pearson_cdf`], including its normal limit and gamma support limits.
/// Values, locations, and scales share units; skews and outputs are dimensionless.
/// Calendar columns follow [`crate`]; no calendar selection or zero-mass mixing occurs here.
/// See the `Measured accuracy` section in [`crate`], entry `spi_pearson` in
/// `tests/parity_registry.py`. It measures a complete workflow, not this isolated block CDF.
pub fn pearson_cdf_block(
    values: ArrayView2<'_, f64>,
    skews: ArrayView1<'_, f64>,
    locs: ArrayView1<'_, f64>,
    scales: ArrayView1<'_, f64>,
) -> Result<Array2<f64>, ClimateError> {
    let columns = values.ncols();
    for (argument, parameter) in [("skews", &skews), ("locs", &locs), ("scales", &scales)] {
        if parameter.len() != columns {
            return Err(ClimateError::ShapeMismatch {
                argument,
                expected: columns,
                actual: parameter.len(),
            });
        }
    }

    let mut cdf = Array2::<f64>::zeros(values.raw_dim());
    Zip::from(cdf.columns_mut())
        .and(values.columns())
        .and(&skews)
        .and(&locs)
        .and(&scales)
        .for_each(|mut out, column, &skew, &loc, &scale| {
            Zip::from(&mut out)
                .and(&column)
                .for_each(|p, &x| *p = pearson_cdf(x, skew, loc, scale));
        });
    Ok(cdf)
}

/// KS D per calibration column, excluding zeros and NaNs as Python's Pearson
/// goodness-of-fit check does. Warning thresholds and exact p-values stay in Python.
///
/// # Numerical contract
///
/// The two-sided, one-sample Kolmogorov-Smirnov statistic is
/// `max_i(i/n - F(x_i), F(x_i) - (i-1)/n)` for sorted retained values.
/// `F` is [`pearson_cdf`]. Inputs have shape `(years, columns)`, with one
/// skew, location, and scale per column; the output has one dimensionless D per column.
/// Values, locations, and scales share units; skews are dimensionless.
/// Calendar columns follow [`crate`]; the caller selects the Calibration Period.
/// Zeros and NaNs are excluded. An empty retained sample returns NaN.
/// Non-finite parameters, a non-positive scale, or a NaN CDF also return NaN.
/// Constant non-zero samples still produce D; no fit or p-value is computed.
/// Parameter-length mismatches return [`ClimateError::ShapeMismatch`].
/// See the `Measured accuracy` section in [`crate`], entry `pearson_ks_statistics`
/// in `tests/parity_registry.py`. This measures the diagnostic pathway with
/// supplied parameters, not parameter fitting or the full SPI workflow.
pub fn pearson_ks_statistics(
    values: ArrayView2<'_, f64>,
    skews: ArrayView1<'_, f64>,
    locs: ArrayView1<'_, f64>,
    scales: ArrayView1<'_, f64>,
) -> Result<Array1<f64>, ClimateError> {
    let columns = values.ncols();
    for (argument, parameter) in [("skews", &skews), ("locs", &locs), ("scales", &scales)] {
        if parameter.len() != columns {
            return Err(ClimateError::ShapeMismatch {
                argument,
                expected: columns,
                actual: parameter.len(),
            });
        }
    }
    let mut result = Array1::from_elem(columns, f64::NAN);
    let mut sorted = Vec::with_capacity(values.nrows());
    for column in 0..columns {
        let (skew, loc, scale) = (skews[column], locs[column], scales[column]);
        if !(skew.is_finite() && loc.is_finite() && scale.is_finite() && scale > 0.0) {
            continue;
        }
        sorted.clear();
        sorted.extend(
            values
                .column(column)
                .iter()
                .copied()
                .filter(|x| !x.is_nan() && *x != 0.0),
        );
        result[column] =
            crate::ks::d_statistic(&mut sorted, |value| pearson_cdf(value, skew, loc, scale));
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ks_filters_missing_and_zero_values_and_validates_shapes() {
        let values = ndarray::array![[1.0, 0.0], [f64::NAN, 0.0], [0.0, f64::NAN]];
        let skews = ndarray::array![0.0, 0.0];
        let locs = ndarray::array![1.0, 1.0];
        let scales = ndarray::array![1.0, 1.0];
        let d =
            pearson_ks_statistics(values.view(), skews.view(), locs.view(), scales.view()).unwrap();
        assert_eq!(d[0], 0.5);
        assert!(d[1].is_nan());
        let short = ndarray::array![0.0];
        assert!(
            pearson_ks_statistics(values.view(), short.view(), locs.view(), scales.view()).is_err()
        );
    }
    use ndarray::array;

    #[test]
    fn ks_of_a_column_with_an_unusable_parameter_is_nan_for_that_column_only() {
        // every column holds 0.5, 1, 2
        let values = ndarray::Array2::from_shape_fn((3, 5), |(row, _)| [0.5, 1.0, 2.0][row]);
        let skews = array![0.0, 0.0, 0.0, 0.0, f64::NAN];
        // With a finite skew and a positive scale, an infinite location puts every value
        // at CDF 0 (D = 1) and an infinite scale at CDF 1/2 (D = 1/2), so only the guard
        // keeps those two columns NaN. A zero scale and a NaN skew are NaN through
        // `pearson_cdf` as well: those columns pin the documented contract, not the guard
        let locs = array![1.0, f64::INFINITY, 1.0, 1.0, 1.0];
        let scales = array![1.0, 1.0, f64::INFINITY, 0.0, 1.0];
        let d =
            pearson_ks_statistics(values.view(), skews.view(), locs.view(), scales.view()).unwrap();
        // N(1, 1) puts 0.5 at z = -0.5, and the largest gap is its CDF, ndtr(-0.5)
        assert!((d[0] - 0.308_537_538_725_986_94).abs() < 1e-14, "{d:?}");
        assert!(d.iter().skip(1).all(|x| x.is_nan()), "{d:?}");
    }

    #[test]
    fn fit_of_a_symmetric_sample_has_zero_skew() {
        // 1..=7 has tau_3 = 0, so scale = lambda_2 * sqrt(pi)
        let sample = array![[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0]];
        let fit = pearson_parameters(sample.view());
        assert!(fit.valid[0]);
        assert_eq!(fit.skews[0], 0.0);
        assert_eq!(fit.locs[0], 4.0);
        assert!((fit.scales[0] - 1.333_333_333_333_333_3 * PI.sqrt()).abs() < 1e-14);
    }

    #[test]
    fn fit_reports_zero_mass_and_rejects_too_few_non_zero_values() {
        let sample = array![
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 1.0],
            [3.0, 3.0],
            [5.0, 4.0],
            [4.0, 9.0]
        ];
        let fit = pearson_parameters(sample.view());
        assert_eq!(fit.probabilities_of_zero[0], 0.0);
        assert!(
            !fit.valid[0],
            "three non-zero values is below the minimum of four"
        );
        assert!(fit.valid[1]);
        assert_eq!(fit.probabilities_of_zero[1], 2.0 / 6.0);
        // invalid columns keep zero parameters
        assert_eq!((fit.locs[0], fit.scales[0], fit.skews[0]), (0.0, 0.0, 0.0));
    }

    #[test]
    fn fit_excludes_the_zero_mass_from_the_continuous_sample() {
        let sample = array![
            [0.0, 0.0],
            [-0.0, 0.0],
            [f64::NAN, f64::NAN],
            [1.0, 2.0],
            [2.0, 2.0],
            [3.0, 2.0],
            [4.0, 2.0],
        ];
        let fit = pearson_parameters(sample.view());
        assert!(fit.valid[0]);
        assert_eq!(fit.probabilities_of_zero[0], 2.0 / 6.0);
        assert_eq!(fit.locs[0], 2.5);
        assert_eq!(fit.skews[0], 0.0);
        // The symmetric sample 1..=4 has lambda_2 = 5/6.
        assert!((fit.scales[0] - 5.0 / 6.0 * PI.sqrt()).abs() < 1e-14);
        assert!(!fit.valid[1], "the non-zero sample is constant");
        assert_eq!(fit.probabilities_of_zero[1], 0.0);
        assert_eq!((fit.locs[1], fit.scales[1], fit.skews[1]), (0.0, 0.0, 0.0));
    }

    #[test]
    fn fit_of_a_skewed_sample_ignores_its_zero_mass_and_missing_values() {
        // The same skewed column as `fit_matches_the_python_oracle_on_each_branch`,
        // with exact zeros and a NaN added: the zero mass changes, the fit does not.
        // The reference values are that test's independent oracle values, and
        // loc is the mean of the retained values, 102 / 10.
        let sample = array![
            [0.0],
            [-0.0],
            [f64::NAN],
            [1.0],
            [1.0],
            [1.0],
            [2.0],
            [2.0],
            [3.0],
            [4.0],
            [8.0],
            [20.0],
            [60.0]
        ];
        let fit = pearson_parameters(sample.view());
        assert!(fit.valid[0]);
        assert_eq!(fit.probabilities_of_zero[0], 2.0 / 12.0);
        let expected = [
            ("loc", fit.locs[0], 10.2),
            ("scale", fit.scales[0], 26.672_385_148_393_24),
            ("skew", fit.skews[0], 5.910_598_965_306_007),
        ];
        for (name, actual, wanted) in expected {
            assert!(
                (actual - wanted).abs() <= 1e-13 * wanted.abs(),
                "{name} = {actual:e}, expected {wanted:e}"
            );
        }
    }

    #[test]
    fn fit_rejects_a_column_with_too_few_non_missing_values() {
        let sample = array![[1.0], [f64::NAN], [2.0], [3.0], [f64::NAN], [f64::NAN]];
        assert!(!pearson_parameters(sample.view()).valid[0]);
    }

    // Reference values from climate_indices.lmoments.fit (the Python oracle) and
    // scipy.stats.pearson3.cdf 1.17.0, on samples chosen to take each branch of the
    // estimate: tau_3 < 1/3, tau_3 >= 1/3, and a negative skew.
    #[test]
    fn fit_matches_the_python_oracle_on_each_branch() {
        let sample = array![
            [12.0, 1.0, 99.0],
            [15.5, 1.0, 99.0],
            [9.1, 1.0, 99.0],
            [30.2, 2.0, 98.0],
            [22.4, 2.0, 98.0],
            [18.8, 3.0, 97.0],
            [11.3, 4.0, 96.0],
            [40.7, 8.0, 92.0],
            [25.0, 20.0, 80.0],
            [14.2, 60.0, 40.0],
        ];
        let expected = [
            // (loc, scale, skew)
            (19.92, 10.997_738_692_995_553, 1.728_923_439_940_455),
            (10.2, 26.672_385_148_393_24, 5.910_598_965_306_007),
            (89.8, 26.672_385_148_393_47, -5.910_598_965_306_071),
        ];
        let fit = pearson_parameters(sample.view());
        for (column, (loc, scale, skew)) in expected.into_iter().enumerate() {
            assert!(fit.valid[column]);
            assert_eq!(fit.probabilities_of_zero[column], 0.0);
            for (name, actual, wanted) in [
                ("loc", fit.locs[column], loc),
                ("scale", fit.scales[column], scale),
                ("skew", fit.skews[column], skew),
            ] {
                assert!(
                    (actual - wanted).abs() <= 1e-13 * wanted.abs(),
                    "column {column} {name} = {actual:e}, expected {wanted:e}"
                );
            }
        }
    }

    #[test]
    fn gamma_shape_near_unit_l_skewness_matches_high_precision() {
        // (tau_3, shape, relative tolerance): shapes at these exact doubles, inverted
        // from mpmath.betainc at 90 digits, as in tests/test_lmoments.py
        let cases = [
            (1.0 - 1e-14, 3.603_854_816_791_824e-15, 1e-13),
            (1.0 - 5e-9, 1.803_368_800_402_269_3e-9, 1e-13),
            (1.0 - 2e-8, 7.213_475_364_663_753e-9, 1e-13),
            (0.999_999_989, 3.967_411_419_981_863_4e-9, 1e-13),
            (1.0 - 1e-6, 3.606_741_702_725_543e-7, 1e-13),
            (0.999_98, 7.213_639_224_029_007e-6, 1e-13),
            (0.999_01, 0.000_357_469_362_455_391_9, 1e-13),
            // the root side of the series switch, where the incomplete beta cancels
            (0.998_99, 0.000_364_699_267_705_073_83, 1e-11),
        ];
        for (t3, wanted, tolerance) in cases {
            let actual = gamma_shape(t3);
            assert!(
                (actual - wanted).abs() <= tolerance * wanted,
                "gamma_shape({t3}) = {actual:e}, expected {wanted:e}"
            );
        }
    }

    #[test]
    fn gamma_shape_for_moderate_l_skewness_matches_the_root() {
        // the rational start for tau_3 >= 1/3 is good to about 2e-5, and the root finder
        // brackets it by 10 percent. A wrong coefficient misses the root and the start
        // comes back: 0.18 for tau_3 = 0.5. The references are SciPy brentq roots of
        // 6 I_{1/3}(a, 2a) - 3 = tau_3, which agree across brackets to 1e-14
        let cases = [
            (0.4, 0.688_910_574_093_76),
            (0.5, 0.421_828_528_099_88),
            (0.6, 0.266_084_449_013_84),
        ];
        for (t3, wanted) in cases {
            let actual = gamma_shape(t3);
            assert!(
                (actual - wanted).abs() <= 1e-11 * wanted,
                "gamma_shape({t3}) = {actual:e}, expected {wanted:e}"
            );
        }
    }

    #[test]
    fn gamma_shape_below_one_percent_l_skewness_is_the_large_shape_expansion() {
        // 1 / (3 pi t3^2) = 4244 is past the switch at 1000, so the large-shape expansion
        // answers. It is plain arithmetic, the same doubles as lmoments._pe3_gamma_shape,
        // so this pins each term: flipping the sign of the last one moves the value by 6.7e-9
        let t3 = 0.005;
        let actual = gamma_shape(t3);
        let expansion = 4_244.233_653_485_225;
        let tolerance = 1e-14 * expansion;
        assert!(
            (actual - expansion).abs() <= tolerance,
            "gamma_shape({t3}) = {actual:e}, expected {expansion:e}"
        );
        // the branch is pinned only if the root-finding path it replaces falls outside
        // that tolerance, so solve with the bracket gamma_shape would use and measure it:
        // it lands 6.7e-8 away (relative 1.6e-11), about 1500 times the 4.2e-11 tolerance
        let start = start_shape(t3);
        let root_path = find_root(
            |a| 6.0 * incbet(a, 2.0 * a, 1.0 / 3.0) - 3.0 - t3,
            0.9 * start,
            1.1 * start,
        )
        .unwrap();
        let gap = (root_path - expansion).abs();
        assert!(
            gap > 100.0 * tolerance,
            "root path {root_path:e} is {gap:e} from the expansion, {:.1}x the tolerance",
            gap / tolerance
        );
        // and the expansion is the right answer: the root of 6 I_{1/3}(a, 2a) - 3 = t3
        // from SciPy's betainc and brentq, which depends on the bracket at about 1e-9
        let root = 4_244.233_653_542_101;
        assert!(
            (actual - root).abs() <= 1e-9 * root,
            "{actual:e} != {root:e}"
        );
    }

    #[test]
    fn fit_rejects_a_column_whose_scale_overflows() {
        // tau_3 is 1 - 1.4e-13, a gamma shape of 4.9e-14, and a scale of about
        // lambda_2 / sqrt(shape) = 5e301 * 4.5e6, past f64::MAX; every sum stays finite.
        // `lmoments.fit_spatial` marks the same column invalid
        let sample = array![[2e302], [2e302], [2e302 * (1.0 + 1e-13)], [4e302]];
        let moments = sample_lmoments(sample.iter(), &mut Vec::new()).unwrap();
        let [_, scale, skew] = pelpe3(moments);
        assert_eq!(scale, f64::INFINITY);
        assert!(skew.is_finite());

        let fit = pearson_parameters(sample.view());
        assert!(!fit.valid[0]);
        assert_eq!(
            (
                fit.probabilities_of_zero[0],
                fit.locs[0],
                fit.scales[0],
                fit.skews[0]
            ),
            (0.0, 0.0, 0.0, 0.0)
        );
    }

    #[test]
    fn fit_keeps_a_tiny_but_non_zero_skew() {
        // tau_3 is about 1.6e-4: above the 1e-8 normal limit, where alpha is about
        // 1.2e6, so the large-shape expansion applies and poch takes its asymptotic
        // branch; reference from climate_indices.lmoments.fit
        let fit = pearson_parameters(array![[1.0], [2.0], [3.0], [4.001]].view());
        assert!(fit.valid[0]);
        assert!(fit.skews[0] > 0.0, "skew = {}", fit.skews[0]);
        assert!((fit.scales[0] - 1.477_488_145_779_573).abs() <= 1e-13 * 1.477_488_145_779_573);
    }

    #[test]
    fn cdf_matches_scipy_for_both_skew_signs() {
        // (x, skew, loc, scale, scipy.stats.pearson3.cdf)
        let cases = [
            (1.0, 0.8, 3.0, 2.0, 0.149_591_916_675_002_43),
            (4.0, 0.8, 3.0, 2.0, 0.726_357_546_160_562_9),
            (9.0, 0.8, 3.0, 2.0, 0.991_621_686_655_470_5),
            (-3.0, -0.8, 3.0, 2.0, 0.008_378_313_344_529_589),
            (4.0, -0.8, 3.0, 2.0, 0.656_058_361_824_302_2),
            (1.0, 1.5, 3.0, 2.0, 0.108_815_120_615_328_28),
            (9.0, 1.5, 3.0, 2.0, 0.985_210_904_298_800_1),
            (-3.0, -1.5, 3.0, 2.0, 0.014_789_095_701_199_942),
            (4.0, -1.5, 3.0, 2.0, 0.625_760_220_566_874_7),
            // at and beyond the support limit
            (-3.0, 0.8, 3.0, 2.0, 0.0),
            (9.0, -0.8, 3.0, 2.0, 1.0),
        ];
        for (x, skew, loc, scale, expected) in cases {
            let actual = pearson_cdf(x, skew, loc, scale);
            assert!(
                (actual - expected).abs() <= 1e-14 * expected,
                "pearson_cdf({x}, {skew}, {loc}, {scale}) = {actual:e}, expected {expected:e}"
            );
        }
    }

    #[test]
    fn cdf_mirrors_scipy_argument_handling() {
        assert!(pearson_cdf(1.0, f64::NAN, 0.0, 1.0).is_nan());
        assert!(pearson_cdf(1.0, f64::INFINITY, 0.0, 1.0).is_nan());
        assert!(pearson_cdf(1.0, 1.0, 0.0, 0.0).is_nan());
        assert!(pearson_cdf(1.0, 1.0, 0.0, -1.0).is_nan());
        assert!(pearson_cdf(f64::NAN, 1.0, 0.0, 1.0).is_nan());
        assert_eq!(pearson_cdf(f64::INFINITY, 1.0, 0.0, 1.0), 1.0);
        assert_eq!(pearson_cdf(f64::NEG_INFINITY, -1.0, 0.0, 1.0), 0.0);
        // a near-zero skew is the normal CDF
        assert_eq!(pearson_cdf(0.0, 1e-6, 0.0, 1.0), 0.5);
    }

    #[test]
    fn cdf_at_the_transition_skew_is_still_the_pearson_cdf() {
        // SciPy switches to the normal CDF below |skew| = 1.6e-5, not at it, and
        // there the two differ by 1.06e-6 at the location. References are
        // scipy.stats.pearson3.cdf 1.17.0 at x = 0, loc = 0, scale = 1
        let positive = pearson_cdf(0.0, NORMAL_TRANSITION_SKEW, 0.0, 1.0);
        assert!(
            (positive - 0.500_001_063_846_081_1).abs() < 1e-12,
            "{positive:e}"
        );
        let negative = pearson_cdf(0.0, -NORMAL_TRANSITION_SKEW, 0.0, 1.0);
        assert!(
            (negative - 0.499_998_936_153_918_94).abs() < 1e-12,
            "{negative:e}"
        );
    }

    #[test]
    fn cdf_of_opposite_skews_reflects_about_the_location() {
        let positive = pearson_cdf(0.7, 0.8, 0.0, 1.0);
        let negative = pearson_cdf(-0.7, -0.8, 0.0, 1.0);
        assert!((positive + negative - 1.0).abs() < 1e-15);
    }

    #[test]
    fn cdf_block_rejects_a_parameter_of_the_wrong_length() {
        let error = pearson_cdf_block(
            array![[1.0, 2.0]].view(),
            array![1.0, 1.0].view(),
            array![0.0].view(),
            array![1.0, 1.0].view(),
        )
        .unwrap_err();
        assert_eq!(
            error,
            ClimateError::ShapeMismatch {
                argument: "locs",
                expected: 2,
                actual: 1
            }
        );
    }
}

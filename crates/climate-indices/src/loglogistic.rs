//! Generalized logistic (log-logistic, GLO) kernels behind SPEI's reference distribution.
//!
//! Reference: the generalized logistic section of Appendix A in J. R. M. Hosking and
//! J. R. Wallis, *Regional Frequency Analysis: An Approach Based on L-Moments*
//! (Cambridge University Press, 1997). Vicente-Serrano, Beguería, and López-Moreno
//! (2010) define SPEI on it; ADR-0016 records the choice.
//!
//! Provenance: the L-moment fit is a Rust rendering of `climate_indices.lmoments.pelglo`
//! (with the `|k| <= 1e-6` zero-shape cutoff of `lmoments._glo_unrefined`, used by
//! `lmoments.fit_glo` and `fit_glo_spatial`), itself a clean-room implementation of the
//! generalized logistic section of Appendix A in Hosking and Wallis (1997). No GPL source
//! was consulted. The CDF follows `_distributions.loglogistic.transform`, keeping its own `1e-6`
//! small-shape cutoff (`_distributions.loglogistic.SHAPE_TOLERANCE`).
//!
//! The Python implementations in `climate_indices.compute` and
//! `climate_indices.lmoments` stay the reference oracle;
//! `tests/test_native_parity_distributions.py` checks these kernels against them at
//! `rtol = atol = 1e-10`. Calibration-period selection, validity masking of the
//! fitted parameters, output scales, warnings, and logging stay in Python.

use std::f64::consts::PI;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Zip};

use crate::ClimateError;
use crate::lmoments::{sample_lmoments, usable};

/// A shape of at most this magnitude is the ordinary logistic, as in `lmoments._glo_unrefined`.
const SHAPE_TOLERANCE: f64 = 1e-6;

/// `|k|` below which the generalized logistic location term uses its series.
const GLO_SERIES_LIMIT: f64 = 1e-3;

/// GLO fit of every column of a calibration block.
///
/// A column that cannot be fitted has `valid == false` and zero parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct LogLogisticFit {
    /// Location per calibration column, in the input's units.
    pub locs: Array1<f64>,
    /// Scale per calibration column, in the input's units.
    pub scales: Array1<f64>,
    /// Dimensionless generalized-logistic shape per calibration column.
    pub shapes: Array1<f64>,
    /// Whether each column has a usable fit.
    pub valid: Array1<bool>,
}

/// `sin(pi x) / (pi x)`, one at zero, as `numpy.sinc`.
fn sinc(x: f64) -> f64 {
    let y = PI * x;
    if y == 0.0 { 1.0 } else { y.sin() / y }
}

/// `[location, scale, shape]` of the generalized logistic distribution from
/// `[lambda_1, lambda_2, tau_3]`, as `lmoments.pelglo`; all NaN where unusable.
pub(crate) fn pelglo(moments: [f64; 3]) -> [f64; 3] {
    if !usable(moments) {
        return [f64::NAN; 3];
    }
    let [l1, l2, t3] = moments;
    let k = -t3;
    let magnitude = k.abs();
    // reflect sin(pi |k|) about pi / 2 to retain the distance to unit shape
    let gap = 1.0 - magnitude;
    let reflection = if magnitude > 0.5 {
        gap / magnitude
    } else {
        1.0
    };
    let scale = l2 * (sinc(magnitude.min(gap)) * reflection);
    // (l2 - scale) / k cancels for small k; the series for the correction does not
    let correction = if magnitude < GLO_SERIES_LIMIT {
        let angle = PI * k;
        scale
            * (PI
                * (angle / 6.0 + 7.0 * angle.powf(3.0) / 360.0 + 31.0 * angle.powf(5.0) / 15120.0))
    } else {
        (l2 - scale) / k
    };
    [l1 + correction, scale, k]
}

/// `(loc, scale, shape)` of one column from its L-moments, as `lmoments._glo_unrefined`.
fn fit_column(column: ArrayView1<'_, f64>, sorted: &mut Vec<f64>) -> Option<[f64; 3]> {
    let moments = sample_lmoments(column, sorted)?;
    if usable(moments) && moments[2].abs() <= SHAPE_TOLERANCE {
        return Some([moments[0], moments[1], 0.0]);
    }
    let [loc, scale, shape] = pelglo(moments);
    (loc.is_finite() && scale.is_finite() && scale > 0.0 && shape.is_finite())
        .then_some([loc, scale, shape])
}

/// L-moment GLO location, scale, and shape for each column.
///
/// # Numerical contract
///
/// - Python source: `lmoments.fit_glo_spatial`, which `lmoments.fit_glo` mirrors
///   one time step at a time, via `_distributions.loglogistic.fit_spatial`.
/// - Inputs: `calibration`, shaped (years, columns), one column per calendar step
///   (and grid cell), already restricted to the calibration years.
/// - Outputs: a [`LogLogisticFit`] with one value per column.
/// - Zero semantics: every value takes part in the fit, zeros included; unlike
///   gamma and Pearson Type III there is no separate zero mass.
/// - NaN semantics: NaN is missing. A column with fewer than four non-missing
///   values, a non-finite `lambda_1` or `lambda_2`, a non-positive second
///   L-moment, `|shape| >= 1` (or a NaN there), a non-finite fitted location,
///   scale, or shape, or a non-positive scale is invalid. Zero and negative
///   locations and shapes are valid.
/// - Numerics: `shape = -tau_3`; a shape of at most 1e-6 in magnitude is
///   exactly zero (the ordinary logistic), otherwise `pelglo` computes
///   `scale = lambda_2 * sin(shape pi) / (shape pi)` via reflected `sinc` and
///   evaluates the location correction by series below `|shape| < 1e-3`.
///
/// The fit uses sample L-moments and the generalized logistic estimate of Hosking
/// and Wallis (1997), Appendix A.
/// Values, locations, and scales share units, usually mm; shapes are dimensionless.
/// Calendar columns follow [`crate`]; the caller selects the Calibration Period.
/// Invalid columns, including empty and constant columns, retain zero parameters
/// and `valid == false`. Negative values are ordinary sample values.
/// See the `Measured accuracy` section in [`crate`], entry `spei_loglogistic`
/// in `tests/parity_registry.py`. It measures a complete workflow, not isolated fits.
///
/// # Example
///
/// ```
/// use climate_indices::loglogistic::loglogistic_parameters;
/// use ndarray::array;
///
/// let sample_mm = array![[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0]];
/// let fit = loglogistic_parameters(sample_mm.view());
/// assert!(fit.valid[0]);
/// assert_eq!(fit.locs[0], 4.0);
/// ```
pub fn loglogistic_parameters(calibration: ArrayView2<'_, f64>) -> LogLogisticFit {
    let columns = calibration.ncols();
    let mut fit = LogLogisticFit {
        locs: Array1::zeros(columns),
        scales: Array1::zeros(columns),
        shapes: Array1::zeros(columns),
        valid: Array1::from_elem(columns, false),
    };
    let mut sorted = Vec::with_capacity(calibration.nrows());
    Zip::from(&mut fit.locs)
        .and(&mut fit.scales)
        .and(&mut fit.shapes)
        .and(&mut fit.valid)
        .and(calibration.columns())
        .for_each(|loc, scale, shape, valid, column| {
            if let Some(parameters) = fit_column(column, &mut sorted) {
                [*loc, *scale, *shape] = parameters;
                *valid = true;
            }
        });
    fit
}

/// Generalized logistic CDF, `cdfglo`, clipped to [0, 1].
///
/// # Numerical contract
///
/// With `z = (x - loc) / scale`: `F = 1 / (1 + exp(-y))`, where `y = z` for a
/// shape of at most 1e-6 in magnitude, else `y = -ln(max(0, 1 - shape * z)) / shape`.
/// A NaN input gives NaN. This is the bare formula: the caller decides which
/// parameter sets are valid, as `_distributions.loglogistic.transform` does.
/// This is the Hosking and Wallis (1997) distribution function, with the fit's
/// small-shape limit.
/// `x`, `loc`, and `scale` share units; `shape` and the probability are dimensionless.
/// This scalar function has no calendar interpretation or discrete zero mass.
/// Zero is an ordinary value. For positive scale and `|shape| > 1e-6`, crossing
/// the finite support gives 1 for positive shape and 0 for negative shape.
/// Non-positive scales are not rejected; zero scale follows IEEE division,
/// including NaN when `x == loc`. NaN values or parameters propagate.
/// See the `Measured accuracy` section in [`crate`], entry `spei_loglogistic`
/// in `tests/parity_registry.py`. It measures a complete workflow, not this isolated CDF.
pub fn loglogistic_cdf(x: f64, loc: f64, scale: f64, shape: f64) -> f64 {
    let z = (x - loc) / scale;
    let y = if shape.abs() <= SHAPE_TOLERANCE {
        z
    } else {
        // f64::max would drop a NaN, which np.maximum propagates
        let argument = 1.0 - shape * z;
        let argument = if argument.is_nan() {
            argument
        } else {
            argument.max(0.0)
        };
        -argument.ln() / shape
    };
    (1.0 / (1.0 + (-y).exp())).clamp(0.0, 1.0)
}

/// GLO CDF of each value, one `(loc, scale, shape)` per column.
///
/// # Numerical contract
///
/// - Python source: the probability step of `_distributions.loglogistic.transform`.
/// - Inputs: `values` shaped (years, columns); `locs`, `scales`, and `shapes`
///   with one value per column.
/// - Outputs: probabilities shaped like `values`, before Python masks the
///   positions whose parameters are invalid and maps to the output scale.
/// - Zero semantics: a zero is an ordinary value; the GLO has no zero mass.
/// - NaN semantics: a NaN value or parameter gives NaN. A finite value beyond
///   the fitted support gives exactly 0 or 1.
/// - Invalid input: parameters are not validated here (a non-positive scale or
///   `|shape| >= 1` still evaluates the formula); Python masks those positions.
///
/// Returns [`ClimateError::ShapeMismatch`] when a parameter's length is not the
/// number of columns.
///
/// Each element uses [`loglogistic_cdf`], including its small-shape
/// limit and unvalidated scale arithmetic. No fit-validity mask is applied.
/// Values, locations, and scales share units; shapes and outputs are dimensionless.
/// Calendar columns follow [`crate`]; no calendar selection occurs here.
/// See the `Measured accuracy` section in [`crate`], entry `spei_loglogistic`
/// in `tests/parity_registry.py`. It measures a complete workflow, not this isolated block CDF.
///
/// # Example
///
/// ```
/// use climate_indices::loglogistic::{loglogistic_cdf_block, loglogistic_parameters};
/// use ndarray::array;
///
/// let sample_mm = array![[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0]];
/// let fit = loglogistic_parameters(sample_mm.view());
/// let probabilities = loglogistic_cdf_block(
///     sample_mm.view(),
///     fit.locs.view(),
///     fit.scales.view(),
///     fit.shapes.view(),
/// )?;
/// assert!(probabilities[[3, 0]] > 0.0 && probabilities[[3, 0]] < 1.0);
/// # Ok::<(), climate_indices::ClimateError>(())
/// ```
pub fn loglogistic_cdf_block(
    values: ArrayView2<'_, f64>,
    locs: ArrayView1<'_, f64>,
    scales: ArrayView1<'_, f64>,
    shapes: ArrayView1<'_, f64>,
) -> Result<Array2<f64>, ClimateError> {
    let columns = values.ncols();
    for (argument, parameter) in [("locs", &locs), ("scales", &scales), ("shapes", &shapes)] {
        if parameter.len() != columns {
            return Err(ClimateError::ShapeMismatch {
                argument,
                expected: columns,
                actual: parameter.len(),
            });
        }
    }

    let mut probabilities = Array2::<f64>::zeros(values.raw_dim());
    Zip::from(probabilities.columns_mut())
        .and(values.columns())
        .and(&locs)
        .and(&scales)
        .and(&shapes)
        .for_each(|mut out, column, &loc, &scale, &shape| {
            Zip::from(&mut out)
                .and(&column)
                .for_each(|p, &x| *p = loglogistic_cdf(x, loc, scale, shape));
        });
    Ok(probabilities)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
            "{actual} != {expected}"
        );
    }

    #[test]
    fn pelglo_matches_closed_forms_and_edge_branches() {
        assert_eq!(pelglo([5.0, 2.0, 0.0]), [5.0, 2.0, 0.0]);
        // sin(pi / 2) / (pi / 2) = 2 / pi, and xi = lambda_1 + (lambda_2 - alpha) / k
        let [xi, alpha, k] = pelglo([5.0, 2.0, -0.5]);
        assert_close(k, 0.5, 0.0);
        assert_close(alpha, 4.0 / PI, 1e-15);
        assert_close(xi, 5.0 + (2.0 - 4.0 / PI) / 0.5, 1e-15);
        // the series joins the direct correction at its limit on both signs
        for sign in [-1.0, 1.0] {
            let t3 = sign * GLO_SERIES_LIMIT * (1.0 - 1e-9);
            let [xi, alpha, k] = pelglo([0.0, 1.0, t3]);
            // (lambda_2 - alpha) / k cancels about six digits at |k| = 1e-3
            assert_close(xi, (1.0 - alpha) / k, 1e-9);
        }
        // reflected sinc retains precision near |k| = 1: for an exact dyadic gap = 2^-40,
        // sin(pi * (1 - gap)) / (pi * (1 - gap)) = gap / (1 - gap) * (1 - O(gap^2))
        for sign in [-1.0, 1.0] {
            let gap = 2.0_f64.powi(-40);
            let t3 = sign * (1.0 - gap);
            let [_, alpha, k] = pelglo([0.0, 1.0, t3]);
            let expected_scale = gap / (1.0 - gap);
            assert_eq!(k, -t3);
            // O(gap^2) ~ 8e-25 is below float64 rounding; relative tolerance of 1e-14 checks reflection
            assert!(
                (alpha - expected_scale).abs() <= 1e-14 * expected_scale,
                "alpha={alpha:e}, expected={expected_scale:e}"
            );
        }
        // unusable L-moments return all NaN
        for moments in [
            [f64::NAN, 1.0, 0.0],
            [f64::INFINITY, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, -1.0],
            [1.0, 1.0, f64::NAN],
        ] {
            assert!(pelglo(moments).iter().all(|x| x.is_nan()), "{moments:?}");
        }
    }

    #[test]
    fn fit_of_a_symmetric_sample_is_the_ordinary_logistic() {
        // tau_3 = 0, so shape = 0 and (loc, scale) = (lambda_1, lambda_2)
        let sample = array![[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0]];
        let fit = loglogistic_parameters(sample.view());
        assert!(fit.valid[0]);
        assert_eq!(fit.shapes[0], 0.0);
        assert_eq!(fit.locs[0], 4.0);
        assert!((fit.scales[0] - 4.0 / 3.0).abs() < 1e-14);
    }

    #[test]
    fn fit_zeroes_negligible_shape_and_uses_series_just_above_cutoff() {
        // Raising the last element of a centered ramp 1..=60 by b gives |tau_3| ~ 1.64e-3 * b / step.
        let mut below_cutoff = Array1::from_shape_fn(60, |i| ((i + 1) as f64 - 30.5) * 1e4);
        below_cutoff[59] += 3.0; // |tau_3| ~ 4.9e-7 <= 1e-6
        let mut above_cutoff = Array1::from_shape_fn(60, |i| ((i + 1) as f64 - 30.5) * 1e4);
        above_cutoff[59] += 20.0; // |tau_3| ~ 3.3e-6, inside |k| < 1e-3 series

        let mut block = Array2::zeros((60, 2));
        block.column_mut(0).assign(&below_cutoff);
        block.column_mut(1).assign(&above_cutoff);

        let fit = loglogistic_parameters(block.view());
        assert!(fit.valid[0] && fit.valid[1]);
        // Column 0 is zeroed to the ordinary logistic.
        let [l1_0, l2_0, t3_0] = sample_lmoments(below_cutoff.iter(), &mut Vec::new()).unwrap();
        assert!(t3_0.abs() > 0.0 && t3_0.abs() <= SHAPE_TOLERANCE);
        assert_eq!(fit.shapes[0], 0.0);
        assert_eq!(fit.locs[0], l1_0);
        assert_eq!(fit.scales[0], l2_0);
        // Column 1 matches the first-order location expansion l1 + scale * (pi^2 / 6) * k
        // to O(k^3) ~ 1e-16 * scale, well inside 1e-12 relative to l2.
        let [l1_1, l2_1, t3_1] = sample_lmoments(above_cutoff.iter(), &mut Vec::new()).unwrap();
        assert!(t3_1.abs() > SHAPE_TOLERANCE && t3_1.abs() < GLO_SERIES_LIMIT);
        let k = -t3_1;
        let expected_loc = l1_1 + fit.scales[1] * (PI * PI / 6.0) * k;
        assert_eq!(fit.shapes[1], k);
        assert!(
            (fit.locs[1] - expected_loc).abs() <= 1e-12 * l2_1,
            "loc={} != expected={expected_loc}",
            fit.locs[1]
        );
    }

    #[test]
    fn fit_keeps_zeros_and_rejects_a_short_column() {
        let sample = array![
            [0.0, 1.0],
            [0.0, 2.0],
            [1.0, f64::NAN],
            [4.0, 3.0],
            [9.0, f64::NAN]
        ];
        let fit = loglogistic_parameters(sample.view());
        assert!(fit.valid[0], "zeros are ordinary values in a GLO fit");
        assert!(
            !fit.valid[1],
            "three non-missing values is below the minimum"
        );
        assert_eq!((fit.locs[1], fit.scales[1], fit.shapes[1]), (0.0, 0.0, 0.0));
    }

    // Reference values from climate_indices.lmoments.fit_glo (the Python oracle) on
    // the samples pearson.rs uses: tau_3 < 1/3, tau_3 >= 1/3, and a negative skew.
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
            // (loc, scale, shape)
            (
                17.346_295_894_276_206,
                4.921_322_708_270_736,
                -0.287_872_841_444_269,
            ),
            (
                2.809_361_769_423_021_3,
                2.175_845_858_244_121_4,
                -0.766_997_167_138_809_2,
            ),
            (
                97.190_638_230_577,
                2.175_845_858_244_097_4,
                0.766_997_167_138_811_5,
            ),
        ];
        let fit = loglogistic_parameters(sample.view());
        for (column, (loc, scale, shape)) in expected.into_iter().enumerate() {
            assert!(fit.valid[column]);
            for (name, actual, wanted) in [
                ("loc", fit.locs[column], loc),
                ("scale", fit.scales[column], scale),
                ("shape", fit.shapes[column], shape),
            ] {
                assert!(
                    (actual - wanted).abs() <= 1e-13 * wanted.abs(),
                    "column {column} {name} = {actual:e}, expected {wanted:e}"
                );
            }
        }
    }

    #[test]
    fn cdf_matches_the_numpy_formula() {
        // (x, loc, scale, shape, _distributions.loglogistic.transform's probability)
        let cases = [
            (
                1.0,
                2.809_361_769_423_021_3,
                2.175_845_858_244_121_4,
                -0.766_997_167_138_809_2,
                0.210_136_047_689_925_94,
            ),
            (
                10.0,
                2.809_361_769_423_021_3,
                2.175_845_858_244_121_4,
                -0.766_997_167_138_809_2,
                0.838_378_299_114_486_9,
            ),
            (
                95.0,
                97.190_638_230_577,
                2.175_845_858_244_097_4,
                0.766_997_167_138_811_5,
                0.321_679_750_448_014_45,
            ),
            (
                17.0,
                17.346_295_894_276_206,
                4.921_322_708_270_736,
                -0.287_872_841_444_269,
                0.482_235_257_835_268_7,
            ),
            (5.0, 0.0, 2.0, 0.0, 0.924_141_819_978_756_6),
        ];
        for (x, loc, scale, shape, expected) in cases {
            let actual = loglogistic_cdf(x, loc, scale, shape);
            assert!(
                (actual - expected).abs() <= 1e-14 * expected,
                "loglogistic_cdf({x}, {loc}, {scale}, {shape}) = {actual:e}, expected {expected:e}"
            );
        }
    }

    #[test]
    fn cdf_is_the_logistic_at_zero_shape_and_clips_beyond_the_support() {
        assert_eq!(loglogistic_cdf(2.0, 2.0, 3.0, 0.0), 0.5);
        // shape 0.5, scale 1: the support ends at z = 2
        assert_eq!(loglogistic_cdf(3.0, 0.0, 1.0, 0.5), 1.0);
        assert_eq!(loglogistic_cdf(-3.0, 0.0, 1.0, -0.5), 0.0);
        assert!(loglogistic_cdf(f64::NAN, 0.0, 1.0, 0.5).is_nan());
    }

    #[test]
    fn cdf_block_rejects_a_parameter_of_the_wrong_length() {
        let error = loglogistic_cdf_block(
            array![[1.0, 2.0]].view(),
            array![0.0, 0.0].view(),
            array![1.0, 1.0].view(),
            array![0.1].view(),
        )
        .unwrap_err();
        assert_eq!(
            error,
            ClimateError::ShapeMismatch {
                argument: "shapes",
                expected: 2,
                actual: 1
            }
        );
    }
}

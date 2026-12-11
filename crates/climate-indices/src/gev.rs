//! Generalized extreme-value (GEV) fit behind SPEI's GEV reference distribution.
//!
//! Reference: the generalized extreme-value section of Appendix A in J. R. M. Hosking
//! and J. R. Wallis, *Regional Frequency Analysis: An Approach Based on L-Moments*
//! (Cambridge University Press, 1997). The shape `k` is Hosking's, which is SciPy's
//! `genextreme` shape `c`.
//!
//! Provenance: the L-moment fit is a Rust rendering of `climate_indices.lmoments.pelgev`
//! and `lmoments.fit_gev_spatial` (which `lmoments.fit_gev` mirrors one series at a
//! time), themselves a clean-room implementation of the generalized extreme-value
//! section of Appendix A in Hosking and Wallis (1997). No GPL source was consulted.
//!
//! There is no CDF kernel here for SPEI: a block CDF in Rust measured slower than the
//! NumPy `_distributions.gev` CDF it would mirror (8.5 to 8.6 ms against 5.0 ms on a
//! (40, 12, 1000) block on Apple silicon, release build), so Python keeps
//! the CDF. [`zero_inflated`](crate::zero_inflated) has its own mixture CDF and
//! reuses the crate-private `pelgev` and `reduced_variate`.
//!
//! The Python implementations in `climate_indices._distributions.gev` and
//! `climate_indices.lmoments` stay the reference oracle;
//! `tests/test_native_parity_gev.py` checks the fit against them at
//! `rtol = atol = 1e-10`, plus a `1e-14 |lambda_1|` cancellation floor on the
//! location near unit L-skewness (see `gev_parameters`). Calibration-period selection, validity masking of the
//! fitted parameters, output scales, warnings, and logging stay in Python.

use std::f64::consts::LN_2;
use std::sync::LazyLock;

use ndarray::{Array1, ArrayView1, ArrayView2, Zip};

use crate::lmoments::{sample_lmoments, usable};
use crate::special::{EULER, gamma, zeta};

/// GEV fit of every column of a calibration block.
///
/// A column that cannot be fitted has `valid == false` and zero parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct GevFit {
    /// Location per calibration column, in the input's units.
    pub locs: Array1<f64>,
    /// Scale per calibration column, in the input's units.
    pub scales: Array1<f64>,
    /// Dimensionless Hosking shape `k` per calibration column.
    pub shapes: Array1<f64>,
    /// Whether each column has a usable fit.
    pub valid: Array1<bool>,
}

/// `|k|` below which `(1 - Gamma(1 + k)) / k` uses its series.
const GAMMA_SERIES_LIMIT: f64 = 1e-2;

/// `(exp(x) - 1) / x` with its limit at zero, as `scipy.special.exprel`.
fn exprel(x: f64) -> f64 {
    if x.abs() < 1e-16 {
        1.0
    } else if x > 717.0 {
        f64::INFINITY
    } else {
        x.exp_m1() / x
    }
}

/// The generalized extreme-value shape `k > -1` solving
/// `(1 - 3^-k) / (1 - 2^-k) = (3 + t3) / 2` by Newton-Raphson, as
/// `lmoments._gev_shape`, for `|t3| < 1`.
fn gev_shape(t3: f64) -> f64 {
    let ln_3 = 3.0_f64.ln();
    let c = 2.0 / (3.0 + t3) - LN_2 / ln_3;
    let mut k = 7.8590 * c + 2.9554 * (c * c);
    let delta = ln_3 - LN_2;
    for _ in 0..100 {
        // exprel carries the k -> 0 limit
        let denominator = LN_2 * exprel(-k * LN_2);
        let ratio = ln_3 * exprel(-k * ln_3) / denominator;
        let log_slope = if k.abs() < 1e-6 {
            (LN_2 - ln_3) / 2.0
        } else {
            ln_3 / (k * ln_3).exp_m1() - LN_2 / (k * LN_2).exp_m1()
        };
        // the ratio falls from 2 to 1: work with the gap to each limit for tail precision
        let residual = if k < -0.5 {
            let d = k + 1.0;
            let upper_gap =
                (4.0 * (-d * LN_2).exp_m1() - 3.0 * (-d * ln_3).exp_m1()) / (-k * LN_2).exp_m1();
            (1.0 - t3) / 2.0 - upper_gap
        } else {
            let lower_gap = (-k * LN_2).exp() * delta * exprel(-k * delta) / denominator;
            lower_gap - (1.0 + t3) / 2.0
        };
        let mut updated = k - residual / (ratio * log_slope);
        if updated <= -1.0 {
            // halve the distance to -1, stopping at the next float above it
            updated = ((k - 1.0) / 2.0).max(-1.0 + f64::EPSILON / 2.0);
        }
        // at float noise of the root the iterate oscillates between two neighbors
        let moved = (updated - k).abs() > 1e-15 * k.abs().max(1.0);
        k = updated;
        if !moved {
            break;
        }
    }
    k
}

/// `(1 - Gamma(1 + k)) / k`, the Euler constant at `k = 0`.
fn gamma_term(k: f64) -> f64 {
    if k.abs() >= GAMMA_SERIES_LIMIT {
        return (1.0 - gamma(1.0 + k)) / k;
    }
    // ln Gamma(1 + k) / k = -euler + sum over n >= 2 of -zeta(n) (-k)^(n - 1) / n
    static ZETA_VALUES: LazyLock<[f64; 8]> =
        LazyLock::new(|| std::array::from_fn(|i| zeta((i + 2) as f64, 1.0)));
    let sum: f64 = (2..10)
        .map(f64::from)
        .zip(*ZETA_VALUES)
        .map(|(n, zeta_n)| zeta_n * (-k).powf(n - 1.0) / n)
        .sum();
    let log_over_k = -EULER - sum;
    -log_over_k * exprel(k * log_over_k)
}

/// `[location, scale, shape]` of the generalized extreme-value distribution from
/// `[lambda_1, lambda_2, tau_3]`, as `lmoments.pelgev`; all NaN where unusable.
pub(crate) fn pelgev(moments: [f64; 3]) -> [f64; 3] {
    if !usable(moments) {
        return [f64::NAN; 3];
    }
    let [l1, l2, t3] = moments;
    let k = gev_shape(t3);
    // k / (1 - 2^-k) = 1 / (ln 2 exprel(-k ln 2))
    let scale = l2 / (LN_2 * exprel(-k * LN_2) * gamma(1.0 + k));
    [l1 - scale * gamma_term(k), scale, k]
}

/// `-ln(1 - k (x - loc) / scale) / k`, infinite outside the support and
/// `(x - loc) / scale` at `k = 0`, as `lmoments._reduced_variate`.
pub(crate) fn reduced_variate(x: f64, loc: f64, scale: f64, shape: f64) -> f64 {
    let scale = if scale > 0.0 { scale } else { f64::NAN };
    let delta = x - loc;
    let z = if delta.is_infinite() && x.is_finite() && loc.is_finite() {
        x / scale - loc / scale
    } else {
        delta / scale
    };
    let argument = -shape * z;
    // the limit, where the logarithm would lose the shape factor to rounding
    if shape == 0.0 || argument.abs() < f64::EPSILON / 2.0 {
        return z;
    }
    // f64::max would drop a NaN, which np.maximum propagates
    let argument = if argument.is_nan() {
        argument
    } else {
        argument.max(-1.0)
    };
    -argument.ln_1p() / shape
}

/// `(loc, scale, shape)` of one column from its L-moments, as `lmoments._fit_cells`
/// applies `pelgev`.
fn fit_column(column: ArrayView1<'_, f64>, sorted: &mut Vec<f64>) -> Option<[f64; 3]> {
    let moments = sample_lmoments(column, sorted)?;
    let [loc, scale, shape] = pelgev(moments);
    (loc.is_finite() && scale.is_finite() && scale > 0.0 && shape.is_finite())
        .then_some([loc, scale, shape])
}

/// L-moment GEV location, scale, and shape for each column.
///
/// # Numerical contract
///
/// - Python source: `lmoments.fit_gev_spatial`, which `lmoments.fit_gev` mirrors
///   one time step at a time, via `_distributions.gev.fit_parameters`.
/// - Inputs: `calibration`, shaped (years, columns), one column per calendar step
///   (and grid cell), already restricted to the calibration years.
/// - Outputs: a [`GevFit`] with one value per column.
/// - Zero semantics: every value takes part in the fit, zeros included; the GEV
///   has no separate zero mass.
/// - NaN semantics: NaN is missing. A column with fewer than four non-missing
///   values, a constant column, a non-finite `lambda_1` or `lambda_2`, a
///   non-positive second L-moment, `|tau_3| >= 1`, a non-finite fitted location,
///   scale, or shape, or a non-positive scale is invalid. Zero and negative
///   locations and shapes are valid.
/// - Numerics: the sample L-moments are uncentered, with Python's operation order.
///   The shape solves `(1 - 3^-k) / (1 - 2^-k) = (3 + tau_3) / 2` by Newton-Raphson
///   from Hosking's starting value, with `Gamma(1 + k)` evaluated by the Cephes
///   `Gamma` that `scipy.special.gamma` evaluates. Then
///   `scale = lambda_2 k / ((1 - 2^-k) Gamma(1 + k))` and
///   `loc = lambda_1 - scale (1 - Gamma(1 + k)) / k`, with the Euler-constant limit
///   at `k = 0` and a series for the location term below `|k| < 1e-2`.
/// - Cancellation: `loc` subtracts two terms of the size of `lambda_1`, and near
///   unit L-skewness `Gamma(1 + k)` reaches `1e11`, so a rounding difference in
///   `Gamma` or in the powers behind `k` is amplified in `loc`. Both backends use
///   the Cephes `Gamma`, and on Apple silicon `loc`, `scale`, and `shape` were
///   bitwise identical to the NumPy fit on the 26-column L-skewness sweep of
///   `tests/test_native_parity_gev.py`, which reaches `1 - 1e-11`. Another
///   platform's `pow` and `exp` may differ in the last ulp, so that test keeps a
///   floor of `1e-14 |lambda_1|` on `loc`, which this platform does not spend.
///   `tests/parity_registry.py` measures the workflow, whose location error stays
///   inside `rtol = atol = 1e-10`.
///
/// The fit uses sample L-moments and the generalized extreme-value estimate of
/// Hosking and Wallis (1997), Appendix A.
/// Values, locations, and scales share units, usually mm; shapes are dimensionless.
/// Calendar columns follow [`crate`]; the caller selects the Calibration Period.
/// Invalid columns, including empty and constant columns, retain zero parameters
/// and `valid == false`. Negative values are ordinary sample values.
/// See the `Measured accuracy` section in [`crate`], entry `spei_gev`
/// in `tests/parity_registry.py`. It measures a complete workflow, not isolated fits.
///
/// # Example
///
/// ```
/// use climate_indices::gev::gev_parameters;
/// use ndarray::array;
///
/// let sample_mm = array![[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0]];
/// let fit = gev_parameters(sample_mm.view());
/// assert!(fit.valid[0]);
/// // a symmetric sample is less skewed than the Gumbel, so the upper end is finite
/// assert!(fit.shapes[0] > 0.0);
/// ```
pub fn gev_parameters(calibration: ArrayView2<'_, f64>) -> GevFit {
    let columns = calibration.ncols();
    let mut fit = GevFit {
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

#[cfg(test)]
mod tests {
    use ndarray::{Array2, array};

    use super::*;

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
            "{actual} != {expected}"
        );
    }

    #[test]
    fn gev_at_the_gumbel_l_skewness_is_the_gumbel_fit() {
        // Gumbel: tau_3 = 2 log2(3) - 3, alpha = lambda_2 / ln 2, xi = lambda_1 - euler alpha
        let [xi, alpha, k] = pelgev([5.0, 2.0, 2.0 * 3.0_f64.log2() - 3.0]);
        // the shape is solved to rounding; a unit slope carries that into xi and alpha
        assert_close(k, 0.0, 1e-14);
        assert_close(alpha, 2.0 / LN_2, 1e-13);
        assert_close(xi, 5.0 - EULER * 2.0 / LN_2, 1e-13);
    }

    #[test]
    fn gev_shape_satisfies_its_defining_ratio_on_both_branches() {
        for t3 in [-0.9, -0.3, 0.1, 0.4, 0.6, 0.95] {
            let k = gev_shape(t3);
            let ratio = (1.0 - 3.0_f64.powf(-k)) / (1.0 - 2.0_f64.powf(-k));
            // the direct formula loses a few digits to cancellation at these shapes
            assert_close(ratio, (3.0 + t3) / 2.0, 1e-13);
        }
        assert!(gev_shape(0.6) < -0.5);
        assert!(gev_shape(1.0 - 1e-12) > -1.0);
    }

    #[test]
    fn gev_location_term_series_meets_the_direct_formula() {
        for k in [
            GAMMA_SERIES_LIMIT * (1.0 - 1e-9),
            -GAMMA_SERIES_LIMIT * (1.0 - 1e-9),
        ] {
            // the direct formula cancels two digits at |k| = 1e-2
            assert_close(gamma_term(k), (1.0 - gamma(1.0 + k)) / k, 1e-12);
        }
        assert_close(gamma_term(0.0), EULER, 1e-15);
    }

    // Reference values from climate_indices.lmoments.fit_gev (the Python oracle) on
    // the samples pearson.rs and loglogistic.rs use: a mild negative shape, a
    // lower-bound-hugging one near -1, and a large positive shape.
    const ORACLE_SAMPLE: [[f64; 3]; 10] = [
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
    // (loc, scale, shape) of each column
    const ORACLE_FITS: [[f64; 3]; 3] = [
        [
            14.618_385_408_948_113,
            6.750_834_570_207_083,
            -0.175_600_165_404_592_33,
        ],
        [
            1.880_953_818_238_131_3,
            2.220_759_041_005_773_6,
            -0.764_632_208_460_797_4,
        ],
        [
            96.949_636_015_374_8,
            5.665_588_272_798_065,
            2.761_798_335_481_688_4,
        ],
    ];

    #[test]
    fn fit_matches_the_python_oracle_on_each_branch() {
        let sample = Array2::from_shape_fn((10, 3), |(i, j)| ORACLE_SAMPLE[i][j]);
        let fit = gev_parameters(sample.view());
        for (column, wanted) in ORACLE_FITS.into_iter().enumerate() {
            assert!(fit.valid[column]);
            for (name, actual, wanted) in [
                ("loc", fit.locs[column], wanted[0]),
                ("scale", fit.scales[column], wanted[1]),
                ("shape", fit.shapes[column], wanted[2]),
            ] {
                // a shared Newton stop
                assert!(
                    (actual - wanted).abs() <= 1e-12 * wanted.abs(),
                    "column {column} {name} = {actual:e}, expected {wanted:e}"
                );
            }
        }
    }

    #[test]
    fn zeros_are_ordinary_sample_values() {
        // the fit is pelgev of the sample L-moments with the zeros counted in
        let sample = array![[0.0], [0.0], [1.0], [4.0], [9.0], [20.0]];
        let fit = gev_parameters(sample.view());
        assert!(fit.valid[0], "zeros take part in a GEV fit");
        let [l1, l2, t3] = sample_lmoments(sample.iter(), &mut Vec::new()).unwrap();
        let [loc, scale, shape] = pelgev([l1, l2, t3]);
        assert_eq!(
            [fit.locs[0], fit.scales[0], fit.shapes[0]],
            [loc, scale, shape]
        );
    }

    #[test]
    fn nan_is_missing_so_a_gapped_column_fits_like_its_observations() {
        let observed = [3.0, 9.5, 4.2, 11.0, 7.7, 5.1, 14.0];
        let mut gapped = Array2::from_elem((10, 1), f64::NAN);
        for (i, x) in observed.iter().enumerate() {
            gapped[[i + (i > 2) as usize, 0]] = *x;
        }
        let compact = Array2::from_shape_fn((7, 1), |(i, _)| observed[i]);
        assert_eq!(
            gev_parameters(gapped.view()),
            gev_parameters(compact.view())
        );
    }

    #[test]
    fn unusable_columns_get_zero_parameters_and_are_marked_invalid() {
        let nan = f64::NAN;
        // columns: constant; constant with zeros of both signs; three observations;
        // an infinity; tau_3 = 1; tau_3 = -1; and one usable column
        let block = array![
            [5.0, 0.0, 1.0, 7.0, 0.0, 0.0, 2.0],
            [5.0, -0.0, 2.0, 7.0, 0.0, 1.0, 3.0],
            [5.0, 0.0, 3.0, 7.0, 0.0, 1.0, 5.0],
            [5.0, -0.0, nan, 7.0, 1.0, 1.0, 9.0],
            [5.0, 0.0, nan, f64::INFINITY, nan, nan, 17.0],
        ];
        let fit = gev_parameters(block.view());
        assert_eq!(
            fit.valid.to_vec(),
            [false, false, false, false, false, false, true]
        );
        for column in 0..6 {
            assert_eq!(
                (fit.locs[column], fit.scales[column], fit.shapes[column]),
                (0.0, 0.0, 0.0),
                "column {column}"
            );
        }
        assert!(fit.scales[6] > 0.0);
    }

    #[test]
    fn a_block_without_columns_or_rows_has_nothing_to_fit() {
        assert_eq!(
            gev_parameters(Array2::<f64>::zeros((5, 0)).view())
                .valid
                .len(),
            0
        );
        let fit = gev_parameters(Array2::<f64>::zeros((0, 2)).view());
        assert_eq!(fit.valid.to_vec(), [false, false]);
    }
}

//! Zero-inflated Pearson Type III, generalized extreme-value and generalized logistic
//! distributions, fitted by L-moments.
//!
//! The mixture is `H(x) = p0 + (1 - p0) F(x)`, with `p0` the probability of zero and
//! `F` fitted to the positive values alone (H. C. S. Thom, *Some Methods of
//! Climatological Analysis*, WMO Technical Note 81, 1966; J. H. Stagge et al.,
//! *International Journal of Climatology* 35 (2015) 4027-4040).
//!
//! Provenance: a Rust rendering of `climate_indices.lmoments.fit_zero_inflated`,
//! `cdf_zero_inflated`, `pelgev`, `pelglo`, `cdfgev`, and `cdfglo`, themselves a
//! clean-room implementation of the generalized extreme-value and generalized logistic
//! sections of Appendix A in J. R. M. Hosking and J. R. Wallis, *Regional Frequency
//! Analysis: An Approach Based on L-Moments* (Cambridge University Press, 1997). The
//! Pearson Type III estimate and CDF are those of [`pearson`](crate::pearson). No GPL
//! source was consulted.
//!
//! The generalized logistic here is `lmoments.pelglo` and `cdfglo`. The
//! [`loglogistic`](crate::loglogistic) kernels behind SPEI keep their own wider
//! zero-shape cutoff.
//!
//! The Python implementations stay the reference oracle;
//! `tests/test_native_parity_distributions.py` checks these kernels against them at
//! `rtol = atol = 1e-10`.

use std::f64::consts::{LN_2, PI};
use std::sync::LazyLock;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Zip};

use crate::ClimateError;
use crate::lmoments::{centered_lmoments, usable};
use crate::pearson::{pearson_cdf, pelpe3};
use crate::special::{EULER, lgam, zeta};

/// `|k|` below which `(1 - Gamma(1 + k)) / k` uses its series.
const GAMMA_SERIES_LIMIT: f64 = 1e-2;

/// `|k|` below which the generalized logistic location term uses its series.
const GLO_SERIES_LIMIT: f64 = 1e-3;

/// The continuous part of a zero-inflated distribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Distribution {
    /// Pearson Type III: mean, standard deviation, and skewness.
    Pe3,
    /// Generalized extreme-value: location, scale, and Hosking's shape `k`.
    Gev,
    /// Generalized logistic: location, scale, and Hosking's shape `k`.
    Glo,
}

/// Zero-inflated fit of every column of a block.
///
/// A column that cannot be fitted has NaN location, scale, and shape.
#[derive(Debug, Clone, PartialEq)]
pub struct ZeroInflatedFit {
    /// Probability of zero per column; NaN for a column without observations.
    pub probabilities_of_zero: Array1<f64>,
    /// Location per column (the mean for Pearson Type III), in the input's units.
    pub locs: Array1<f64>,
    /// Scale per column (the standard deviation for Pearson Type III), in the input's units.
    pub scales: Array1<f64>,
    /// Dimensionless shape per column (the skewness for Pearson Type III).
    pub shapes: Array1<f64>,
}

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

/// `Gamma(x)` for `x > 0`.
fn gamma(x: f64) -> f64 {
    lgam(x).exp()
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
fn pelgev(moments: [f64; 3]) -> [f64; 3] {
    if !usable(moments) {
        return [f64::NAN; 3];
    }
    let [l1, l2, t3] = moments;
    let k = gev_shape(t3);
    // k / (1 - 2^-k) = 1 / (ln 2 exprel(-k ln 2))
    let scale = l2 / (LN_2 * exprel(-k * LN_2) * gamma(1.0 + k));
    [l1 - scale * gamma_term(k), scale, k]
}

/// `sin(pi x) / (pi x)`, one at zero, as `numpy.sinc`.
fn sinc(x: f64) -> f64 {
    let y = PI * x;
    if y == 0.0 { 1.0 } else { y.sin() / y }
}

/// `[location, scale, shape]` of the generalized logistic distribution from
/// `[lambda_1, lambda_2, tau_3]`, as `lmoments.pelglo`; all NaN where unusable.
fn pelglo(moments: [f64; 3]) -> [f64; 3] {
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

/// `-ln(1 - k (x - loc) / scale) / k`, infinite outside the support and
/// `(x - loc) / scale` at `k = 0`, as `lmoments._reduced_variate`.
fn reduced_variate(x: f64, loc: f64, scale: f64, shape: f64) -> f64 {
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

/// The mixture CDF at one value under one parameter set, as `lmoments.cdf_zero_inflated`.
fn mixture_cdf(
    distribution: Distribution,
    x: f64,
    zero_mass: f64,
    [loc, scale, shape]: [f64; 3],
) -> f64 {
    if x.is_nan() || !(0.0..=1.0).contains(&zero_mass) {
        return f64::NAN;
    }
    if x < 0.0 {
        return 0.0;
    }
    // an all-zero series has no continuous part
    if zero_mass == 1.0 {
        return 1.0;
    }
    if !(loc.is_finite() && scale.is_finite() && shape.is_finite() && scale > 0.0) {
        return if x == 0.0 { zero_mass } else { f64::NAN };
    }
    let continuous = match distribution {
        Distribution::Pe3 => pearson_cdf(x, shape, loc, scale),
        Distribution::Gev => (-(-reduced_variate(x, loc, scale, shape)).exp()).exp(),
        Distribution::Glo => 1.0 / (1.0 + (-reduced_variate(x, loc, scale, shape)).exp()),
    };
    // without a usable fit there is no F(0) to add to the point mass
    let continuous = if x == 0.0 && continuous.is_nan() {
        0.0
    } else {
        continuous
    };
    zero_mass + (1.0 - zero_mass) * continuous
}

/// Probability of zero and L-moment parameters of the positive values of each column.
///
/// # Numerical contract
///
/// - Python source: `lmoments.fit_zero_inflated`.
/// - Inputs: `values` shaped (time, cells), non-negative, one column per series.
/// - Outputs: a [`ZeroInflatedFit`] with one value per column.
/// - Zero semantics: `p0` is `zeros / non-missing`; zeros of either sign are
///   excluded from the L-moment sample.
/// - NaN semantics: NaN is missing. A column without observations has a NaN `p0`.
/// - Invalid input: location, scale, and shape are NaN where fewer than four positive
///   values remain, they are constant or include an infinity, `lambda_2 <= 0`, or
///   `|tau_3| >= 1`. `p0` is still reported.
/// - Numerics: L-moments use centered sums. Pearson Type III is the estimate of
///   [`pearson_parameters`](crate::pearson::pearson_parameters). The generalized
///   extreme-value shape solves its L-skewness equation by Newton-Raphson, with
///   `Gamma(1 + k)` evaluated as `exp(lgam(1 + k))` where Python calls
///   `scipy.special.gamma`. The generalized logistic treats no shape as zero.
///
/// Returns [`ClimateError::InvalidInput`] when any value is negative.
/// Values, locations, and scales share units; shapes and `p0` are dimensionless.
/// Calendar columns follow [`crate`]; no calendar selection occurs here.
/// See the `Measured accuracy` section in [`crate`], entry `zero_inflated`
/// in `tests/parity_registry.py`. It measures the fits and CDFs together.
///
/// # Example
///
/// ```
/// use climate_indices::zero_inflated::{Distribution, zero_inflated_cdf, zero_inflated_parameters};
/// use ndarray::array;
///
/// let rain_mm = array![[0.0], [1.0], [2.0], [3.0], [5.0]];
/// let fit = zero_inflated_parameters(rain_mm.view(), Distribution::Gev)?;
/// assert_eq!(fit.probabilities_of_zero[0], 0.2);
/// let probabilities = zero_inflated_cdf(
///     rain_mm.view(),
///     fit.probabilities_of_zero.view(),
///     fit.locs.view(),
///     fit.scales.view(),
///     fit.shapes.view(),
///     Distribution::Gev,
/// )?;
/// // this fit reaches below zero, and the mass there joins the point mass
/// assert!(probabilities[[0, 0]] > 0.2 && probabilities[[0, 0]] < probabilities[[1, 0]]);
/// assert!(probabilities[[4, 0]] > 0.2 && probabilities[[4, 0]] < 1.0);
/// # Ok::<(), climate_indices::ClimateError>(())
/// ```
pub fn zero_inflated_parameters(
    values: ArrayView2<'_, f64>,
    distribution: Distribution,
) -> Result<ZeroInflatedFit, ClimateError> {
    if values.iter().any(|&x| x < 0.0) {
        return Err(ClimateError::InvalidInput {
            message: "A zero-inflated series cannot hold negative values",
        });
    }
    let columns = values.ncols();
    let mut fit = ZeroInflatedFit {
        probabilities_of_zero: Array1::zeros(columns),
        locs: Array1::zeros(columns),
        scales: Array1::zeros(columns),
        shapes: Array1::zeros(columns),
    };
    let mut sorted = Vec::with_capacity(values.nrows());
    Zip::from(&mut fit.probabilities_of_zero)
        .and(&mut fit.locs)
        .and(&mut fit.scales)
        .and(&mut fit.shapes)
        .and(values.columns())
        .for_each(|p0, loc, scale, shape, column| {
            let (mut observed, mut zeros) = (0, 0);
            // Count observations in the same pass that collects the positive sample.
            let positive = column.iter().filter(|&&x| {
                let zero = x == 0.0;
                observed += usize::from(!x.is_nan());
                zeros += usize::from(zero);
                !zero
            });
            let moments = centered_lmoments(positive, None, &mut sorted);
            // 0 / 0 is the NaN of a column without observations
            *p0 = zeros as f64 / observed as f64;
            [*loc, *scale, *shape] = match distribution {
                Distribution::Pe3 => pelpe3(moments),
                Distribution::Gev => pelgev(moments),
                Distribution::Glo => pelglo(moments),
            };
        });
    Ok(fit)
}

/// Zero-inflated CDF of each value, one `(p0, loc, scale, shape)` per column.
///
/// # Numerical contract
///
/// - Python source: `lmoments.cdf_zero_inflated`.
/// - Inputs: `values` shaped (time, cells); `probabilities_of_zero`, `locs`,
///   `scales`, and `shapes` with one value per column.
/// - Outputs: non-exceedance probabilities shaped like `values`: 0 below zero and
///   `p0 + (1 - p0) F(x)` from zero up.
/// - Zero semantics: zero of either sign. `F` is not truncated there: where the
///   fitted support reaches below zero, the mass below it joins the point mass, so
///   `H(0) = p0 + (1 - p0) F(0)` exceeds `p0`.
/// - NaN semantics: NaN for a NaN value, and for `p0` missing or outside [0, 1].
/// - Invalid input: above zero, unusable parameters give NaN unless `p0` is 1; at
///   zero they leave `p0`. Nonfinite parameters and nonpositive scales are unusable.
/// - Numerics: Pearson Type III is [`pearson_cdf`]. The generalized extreme-value
///   and logistic variate is `-ln_1p(-k z) / k`, or `z` where `|k z|` is below half
///   the float64 epsilon.
///
/// Returns [`ClimateError::ShapeMismatch`] when a parameter's length is not the
/// number of columns.
/// Values, locations, and scales share units; shapes and probabilities are dimensionless.
/// Calendar columns follow [`crate`]; no calendar selection occurs here.
/// See the `Measured accuracy` section in [`crate`], entry `zero_inflated`
/// in `tests/parity_registry.py`. It measures the fits and CDFs together.
pub fn zero_inflated_cdf(
    values: ArrayView2<'_, f64>,
    probabilities_of_zero: ArrayView1<'_, f64>,
    locs: ArrayView1<'_, f64>,
    scales: ArrayView1<'_, f64>,
    shapes: ArrayView1<'_, f64>,
    distribution: Distribution,
) -> Result<Array2<f64>, ClimateError> {
    let columns = values.ncols();
    for (argument, parameter) in [
        ("probabilities_of_zero", &probabilities_of_zero),
        ("locs", &locs),
        ("scales", &scales),
        ("shapes", &shapes),
    ] {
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
        .and(&probabilities_of_zero)
        .and(&locs)
        .and(&scales)
        .and(&shapes)
        .for_each(|mut out, column, &p0, &loc, &scale, &shape| {
            let parameters = [loc, scale, shape];
            let mut at_zero = None;
            Zip::from(&mut out)
                .and(&column)
                .for_each(|probability, &x| {
                    *probability = if x == 0.0 {
                        *at_zero
                            .get_or_insert_with(|| mixture_cdf(distribution, 0.0, p0, parameters))
                    } else {
                        mixture_cdf(distribution, x, p0, parameters)
                    };
                });
        });
    Ok(probabilities)
}

#[cfg(test)]
mod tests {
    use ndarray::{array, aview1};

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

    #[test]
    fn glo_parameters_match_their_closed_forms() {
        assert_eq!(pelglo([5.0, 2.0, 0.0]), [5.0, 2.0, 0.0]);
        // sin(pi / 2) / (pi / 2) = 2 / pi, and xi = lambda_1 + (lambda_2 - alpha) / k
        let [xi, alpha, k] = pelglo([5.0, 2.0, -0.5]);
        assert_close(k, 0.5, 0.0);
        assert_close(alpha, 4.0 / PI, 1e-15);
        assert_close(xi, 5.0 + (2.0 - 4.0 / PI) / 0.5, 1e-15);
        // the series joins the direct correction at its limit
        let t3 = GLO_SERIES_LIMIT * (1.0 - 1e-9);
        let [xi, alpha, k] = pelglo([0.0, 1.0, -t3]);
        // (lambda_2 - alpha) / k cancels about six digits at |k| = 1e-3
        assert_close(xi, (1.0 - alpha) / k, 1e-9);
    }

    #[test]
    fn pe3_with_no_l_skewness_is_normal() {
        let [mu, sigma, gamma] = pelpe3([5.0, 2.0, 0.0]);
        assert_eq!([mu, gamma], [5.0, 0.0]);
        assert_close(sigma, 2.0 * PI.sqrt(), 1e-15);
    }

    #[test]
    fn unusable_l_moments_give_nan_parameters() {
        for moments in [
            [f64::NAN, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, -1.0],
        ] {
            for estimate in [pelpe3(moments), pelgev(moments), pelglo(moments)] {
                assert!(estimate.iter().all(|x| x.is_nan()), "{moments:?}");
            }
        }
    }

    #[test]
    fn cdfs_take_their_known_values_at_the_location() {
        let at_location = |distribution| mixture_cdf(distribution, 3.0, 0.0, [3.0, 2.0, 0.0]);
        assert_close(at_location(Distribution::Gev), (-1.0_f64).exp(), 1e-15);
        assert_close(at_location(Distribution::Glo), 0.5, 1e-15);
        assert_close(at_location(Distribution::Pe3), 0.5, 1e-15);
    }

    #[test]
    fn the_mixture_holds_its_point_mass_and_support() {
        let usable = [3.0, 2.0, 0.2];
        let cdf = |x, p0| mixture_cdf(Distribution::Gev, x, p0, usable);
        assert_eq!(cdf(-1.0, 0.3), 0.0);
        // The support extends below zero, so F(0) joins the point mass.
        let below_zero = mixture_cdf(Distribution::Gev, 0.0, 0.0, usable);
        assert!(below_zero > 0.0);
        assert_close(cdf(0.0, 0.3), 0.3 + 0.7 * below_zero, 1e-15);
        assert_eq!(cdf(-0.0, 0.3), cdf(0.0, 0.3));
        // beyond the upper bound loc + scale / k = 13
        assert_eq!(cdf(14.0, 0.3), 1.0);
        for p0 in [f64::NAN, -0.1, 1.1] {
            assert!(cdf(1.0, p0).is_nan());
        }
        assert!(cdf(f64::NAN, 0.3).is_nan());
        let unusable = [f64::NAN; 3];
        assert_eq!(mixture_cdf(Distribution::Glo, 1.0, 1.0, unusable), 1.0);
        assert_eq!(mixture_cdf(Distribution::Glo, 0.0, 0.3, unusable), 0.3);
        assert!(mixture_cdf(Distribution::Glo, 1.0, 0.3, unusable).is_nan());
        assert!(mixture_cdf(Distribution::Gev, 1.0, 0.3, [3.0, 0.0, 0.2]).is_nan());
    }

    #[test]
    fn a_column_reports_its_zero_mass_even_without_a_fit() {
        let values = array![
            [0.0, f64::NAN],
            [-0.0, f64::NAN],
            [1.0, f64::NAN],
            [2.0, f64::NAN],
        ];
        let fit = zero_inflated_parameters(values.view(), Distribution::Glo).unwrap();
        assert_eq!(fit.probabilities_of_zero[0], 0.5);
        assert!(fit.probabilities_of_zero[1].is_nan());
        assert!(fit.locs.iter().all(|x| x.is_nan()));
    }

    #[test]
    fn invalid_arguments_are_errors() {
        let values = array![[1.0], [-1.0]];
        assert!(matches!(
            zero_inflated_parameters(values.view(), Distribution::Pe3),
            Err(ClimateError::InvalidInput { .. })
        ));
        let one = aview1(&[1.0]);
        let two = aview1(&[1.0, 2.0]);
        assert!(matches!(
            zero_inflated_cdf(values.view(), one, one, two, one, Distribution::Pe3),
            Err(ClimateError::ShapeMismatch {
                argument: "scales",
                ..
            })
        ));
    }
}

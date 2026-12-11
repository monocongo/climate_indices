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
//! Pearson Type III estimate and CDF are those of [`pearson`](crate::pearson), the
//! generalized extreme-value estimate and reduced variate are those of
//! [`gev`](crate::gev), and the generalized logistic estimate is that of
//! [`loglogistic`](crate::loglogistic). No GPL source was consulted.
//!
//! The generalized logistic here is `lmoments.pelglo` and `cdfglo`. The
//! [`loglogistic`](crate::loglogistic) kernels behind SPEI add the `|k| <= 1e-6`
//! zero-shape cutoff of `lmoments._glo_unrefined`.
//!
//! The Python implementations stay the reference oracle;
//! `tests/test_native_parity_distributions.py` checks these kernels against them at
//! `rtol = atol = 1e-10`.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Zip};

use crate::ClimateError;
use crate::gev::{pelgev, reduced_variate};
use crate::lmoments::centered_lmoments;
use crate::loglogistic::pelglo;
use crate::pearson::{pearson_cdf, pelpe3};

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
    use std::f64::consts::PI;

    use ndarray::{array, aview1};

    use super::*;

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
            "{actual} != {expected}"
        );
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

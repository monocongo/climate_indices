//! Generalized extreme-value (GEV) estimation and distribution function.
//!
//! Reference: the generalized extreme-value section of Appendix A in J. R. M. Hosking
//! and J. R. Wallis, *Regional Frequency Analysis: An Approach Based on L-Moments*
//! (Cambridge University Press, 1997).
//!
//! Provenance: a Rust rendering of `climate_indices.lmoments.pelgev`, itself a
//! clean-room implementation of the generalized extreme-value section of Appendix A in
//! Hosking and Wallis (1997). No GPL source was consulted.
//!
//! The Python implementations stay the reference oracle;
//! `tests/test_native_parity_distributions.py` checks these kernels against them at
//! `rtol = atol = 1e-10`.

use std::f64::consts::LN_2;
use std::sync::LazyLock;

use crate::lmoments::usable;
use crate::special::{EULER, lgam, zeta};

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

#[cfg(test)]
mod tests {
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
}

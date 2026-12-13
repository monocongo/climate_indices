//! Chandrupatla's bracketing root finder, for one scalar root.
//!
//! Ported from `scipy/optimize/_chandrupatla.py` and the iteration order of
//! `scipy/_lib/_elementwise_iterative_method.py` in SciPy 1.17.1, with the
//! default tolerances `scipy.optimize.elementwise.find_root` applies, so the
//! iterates match SciPy's. T. R. Chandrupatla (1997), Advances in Engineering
//! Software 28(3), 145-149.
//!
//! Licensing: SciPy's BSD-3-Clause text is retained in this crate's LICENSE.
//! Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.

/// `4 * tiny`, SciPy's default `xatol`.
const X_ABSOLUTE: f64 = 4.0 * f64::MIN_POSITIVE;
/// `4 * eps`, SciPy's default `xrtol`.
const X_RELATIVE: f64 = 4.0 * f64::EPSILON;
/// `log2(max) - log2(tiny)`, SciPy's default `maxiter`.
const MAX_ITERATIONS: usize = 2046;

/// `numpy.sign`: zero for zero, NaN for NaN.
fn sign(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x.signum() }
}

/// The root of `f` between `x1` and `x2` with pre-evaluated endpoint values `f1 = f(x1)`
/// and `f2 = f(x2)`, or `None` where SciPy reports failure: an invalid bracket, a
/// non-finite value, or no convergence.
pub(crate) fn find_root_with_values(
    mut f: impl FnMut(f64) -> f64,
    mut x1: f64,
    mut f1: f64,
    mut x2: f64,
    mut f2: f64,
) -> Option<f64> {
    let mut t = 0.5;
    for iteration in 0..=MAX_ITERATIONS {
        // termination, in SciPy's order
        let (xmin, fmin) = if f1.abs() < f2.abs() {
            (x1, f1)
        } else {
            (x2, f2)
        };
        if fmin.abs() <= f64::MIN_POSITIVE {
            return Some(xmin);
        }
        // `sign` of a NaN equals nothing, itself included, as in NumPy
        if sign(f1) == sign(f2)
            || !(x1.is_finite() && x2.is_finite())
            || (f1.is_nan() && f2.is_nan())
        {
            return None;
        }
        let width = (x2 - x1).abs();
        let tolerance = xmin.abs() * X_RELATIVE + X_ABSOLUTE;
        if width < tolerance {
            return Some(xmin);
        }
        if iteration == MAX_ITERATIONS {
            break;
        }

        let x = x1 + t * (x2 - x1);
        let fx = f(x);
        let (x3, f3);
        if sign(fx) == sign(f1) {
            (x3, f3) = (x1, f1);
        } else {
            (x3, f3) = (x2, f2);
            (x2, f2) = (x1, f1);
        }
        (x1, f1) = (x, fx);

        // the next step: inverse quadratic interpolation where it is safe, else bisection;
        // SciPy checks termination first, but this only feeds the next iteration
        let xi = (x1 - x2) / (x3 - x2);
        let phi = (f1 - f2) / (f3 - f2);
        let alpha = (x3 - x1) / (x2 - x1);
        t = if 1.0 - (1.0 - xi).sqrt() < phi && phi < xi.sqrt() {
            f1 / (f1 - f2) * f3 / (f3 - f2) - alpha * f1 / (f3 - f1) * f2 / (f2 - f3)
        } else {
            0.5
        };
        let next_xmin = if f1.abs() < f2.abs() { x1 } else { x2 };
        let limit = 0.5 * (next_xmin.abs() * X_RELATIVE + X_ABSOLUTE) / (x2 - x1).abs();
        // numpy.clip: the upper bound wins over the lower one, and NaN propagates
        if !t.is_nan() {
            t = t.max(limit).min(1.0 - limit);
        }
    }
    None
}

/// The root of `f` between `x1` and `x2`, or `None` where SciPy reports failure:
/// an invalid bracket, a non-finite value, or no convergence.
pub(crate) fn find_root(mut f: impl FnMut(f64) -> f64, x1: f64, x2: f64) -> Option<f64> {
    let (f1, f2) = (f(x1), f(x2));
    find_root_with_values(f, x1, f1, x2, f2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_a_bracketed_root_and_rejects_an_invalid_bracket() {
        // the example in SciPy's docstring
        let root = find_root(|x| x * x * x - 2.0 * x - 5.0, 0.0, 3.0).unwrap();
        assert!((root - 2.094_551_481_542_326_5).abs() < 1e-15);
        assert_eq!(find_root(|x| x, 1.0, 2.0), None);
        assert_eq!(find_root(|_| f64::NAN, 1.0, 2.0), None);
        assert_eq!(find_root(|x| x - 1.0, 1.0, 2.0), Some(1.0));
    }
}

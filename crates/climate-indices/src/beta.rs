//! Beta distribution kernels behind the standardized indices on bounded series (ADR-0024).
//!
//! Reference: the method of moments for the beta distribution, and its regularized
//! incomplete beta CDF, `I_x(a, b)`. The fit mirrors `_distributions.beta.fit_parameters`
//! and the CDF mirrors `_distributions.beta.cdf`, which is `scipy.stats.beta.cdf` of the value
//! clipped to [0, 1]. SciPy evaluates Boost's `ibeta`; this crate evaluates its Cephes `incbet`
//! port, with a longer continued fraction (see `special::beta` and the *Beta CDF* section of
//! `NUMERICS.md`), so the two agree to 1e-10 for both shapes from 0.05 to 1000 and not beyond.
//!
//! The Python implementations in `climate_indices._distributions.beta` stay the reference
//! oracle; `tests/test_native_parity_beta.py` checks these kernels against them at
//! `rtol = atol = 1e-10`. Calibration-period selection, the support check, the boundary-mass
//! mixing, output scales, warnings, and logging stay in Python.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Zip};

use crate::ClimateError;
use crate::reduction::pairwise_sum;
use crate::special::incbet;

/// Beta fit of every column of a calibration block.
///
/// A column without a usable fit has NaN shapes. The two masses are NaN only where a column has
/// no non-missing value.
#[derive(Debug, Clone, PartialEq)]
pub struct BetaFit {
    /// First shape parameter per calibration column, dimensionless.
    pub alphas: Array1<f64>,
    /// Second shape parameter per calibration column, dimensionless.
    pub betas: Array1<f64>,
    /// Fraction of each column's non-missing values equal to 0.
    pub prob_zero: Array1<f64>,
    /// Fraction of each column's non-missing values equal to 1.
    pub prob_one: Array1<f64>,
}

/// NumPy's `sum(axis=0)` of the per-row `term` of one column, in the order NumPy reduces it.
///
/// A block of one column reduces pairwise; a wider block accumulates row by row.
fn column_sum(rows: usize, columns: usize, term: impl Fn(usize) -> f64 + Copy) -> f64 {
    if columns == 1 {
        pairwise_sum(0..rows, term)
    } else {
        (0..rows)
            .map(term)
            .reduce(|sum, value| sum + value)
            .unwrap_or(0.0)
    }
}

/// `[alpha, beta, prob_zero, prob_one]` of one column, as `_distributions.beta.fit_parameters`.
fn fit_column(column: ArrayView1<'_, f64>, columns: usize) -> [f64; 4] {
    let rows = column.len();
    let (mut present, mut zeros, mut ones, mut interior) = (0_usize, 0_usize, 0_usize, 0_usize);
    for &value in &column {
        if value.is_nan() {
            continue;
        }
        present += 1;
        zeros += usize::from(value == 0.0);
        ones += usize::from(value == 1.0);
        interior += usize::from(value > 0.0 && value < 1.0);
    }
    let mass = |count: usize| {
        if present > 0 {
            count as f64 / present as f64
        } else {
            f64::NAN
        }
    };

    // only the strict interior carries the shapes; the sums read every row, with 0 where a row is not
    // interior, so the pairwise grouping keeps NumPy's positions
    let is_interior = |value: f64| value > 0.0 && value < 1.0;
    let sum = column_sum(rows, columns, |row| {
        let value = column[row];
        if is_interior(value) { value } else { 0.0 }
    });
    let mean = sum / interior.max(1) as f64;
    let sum_of_squares = column_sum(rows, columns, |row| {
        let value = column[row];
        let deviation = if is_interior(value) {
            value - mean
        } else {
            0.0
        };
        deviation * deviation
    });
    // a column with fewer than two interior values has no sample variance
    let variance = if interior > 1 {
        sum_of_squares / (interior - 1) as f64
    } else {
        f64::NAN
    };

    let common = mean * (1.0 - mean) / variance - 1.0;
    let (alpha, beta) = (mean * common, (1.0 - mean) * common);
    let usable = alpha.is_finite() && beta.is_finite() && alpha > 0.0 && beta > 0.0;
    let (alpha, beta) = if usable {
        (alpha, beta)
    } else {
        (f64::NAN, f64::NAN)
    };
    [alpha, beta, mass(zeros), mass(ones)]
}

/// Method-of-moments beta shapes and the two boundary masses of each column.
///
/// # Numerical contract
///
/// - Python source: `_distributions.beta.fit_parameters`.
/// - Inputs: `calibration`, shaped (years, columns), one column per calendar step (and grid cell),
///   already restricted to the calibration years and checked to lie in [0, 1].
/// - Outputs: a [`BetaFit`] with one value per column.
/// - Zero and one semantics: an exact 0 and an exact 1 are the two point masses, counted by equality,
///   and take no part in the shapes; a value a few ulps inside a boundary is an interior observation.
/// - NaN semantics: NaN is missing, excluded from the masses' denominator and from the moments. A column
///   without a non-missing value has NaN masses. A column with fewer than two interior values, a
///   non-positive or non-finite shape from the moments, or a zero interior variance has NaN shapes.
/// - Numerics: `common = mean (1 - mean) / variance - 1`, `alpha = mean common`, `beta = (1 - mean) common`,
///   with the interior mean and the sample (`ddof = 1`) variance. NumPy reduces a block of one column
///   pairwise and a wider block row by row; the sums keep that order for a C-ordered block, which is the only
///   layout the Python dispatch passes here. NumPy reduces a Fortran-ordered or transposed block column by
///   column, which differs in the last few bits (1.4e-15 relative in the shapes, at most, measured) and, for a
///   constant step whose variance is rounding noise, in whether the step has a fit at all, so such a block
///   keeps the NumPy fit.
///
/// Values and shapes are dimensionless. Calendar columns follow [`crate`]; the caller selects the
/// Calibration Period and rejects a value outside [0, 1].
/// See the `Measured accuracy` section in [`crate`], entry `standardized_index_beta`
/// in `tests/parity_registry.py`.
///
/// # Example
///
/// ```
/// use climate_indices::beta::beta_parameters;
/// use ndarray::array;
///
/// let sample = array![[0.2], [0.4], [0.5], [0.6], [0.8], [0.0], [1.0]];
/// let fit = beta_parameters(sample.view());
/// // the interior mean is 0.5 and its sample variance 0.05, so both shapes are 2
/// assert!((fit.alphas[0] - 2.0).abs() < 1e-12 && (fit.betas[0] - 2.0).abs() < 1e-12);
/// assert_eq!((fit.prob_zero[0], fit.prob_one[0]), (1.0 / 7.0, 1.0 / 7.0));
/// ```
pub fn beta_parameters(calibration: ArrayView2<'_, f64>) -> BetaFit {
    let columns = calibration.ncols();
    let mut fit = BetaFit {
        alphas: Array1::zeros(columns),
        betas: Array1::zeros(columns),
        prob_zero: Array1::zeros(columns),
        prob_one: Array1::zeros(columns),
    };
    Zip::from(&mut fit.alphas)
        .and(&mut fit.betas)
        .and(&mut fit.prob_zero)
        .and(&mut fit.prob_one)
        .and(calibration.columns())
        .for_each(|alpha, beta, prob_zero, prob_one, column| {
            [*alpha, *beta, *prob_zero, *prob_one] = fit_column(column, columns);
        });
    fit
}

/// Beta CDF of one value, clipped onto [0, 1] first, as `scipy.stats.beta.cdf`.
///
/// # Numerical contract
///
/// `I_x(alpha, beta)` of `x` clamped to [0, 1], by the crate's Cephes `incbet`. A NaN value, a NaN or
/// non-positive shape gives NaN; 0 gives 0 and 1 gives 1. A result below the smallest normal number
/// is flushed to 0, and a result within rounding of 1 is exactly 1, so the inverse normal of a saturated
/// probability is infinite where SciPy's is; SciPy keeps a denormal at some points that this flushes
/// (`NUMERICS.md`, *Beta CDF*, *Saturation*). This is the bare CDF: the caller places the boundary masses,
/// as `_distributions.beta.transform` does.
/// It matches SciPy's Boost `ibeta` to `rtol = atol = 1e-10` for both shapes from 0.05 to 1000 (at most
/// 1.8e-12, and 3.7e-11 after the inverse normal and the +-3.09 clip, over the probe grids). Above
/// 1000 the error grows to 2e-8 at 1e6. Below 0.05 the probe grids stop: a quantile scan finds nothing
/// outside 1e-10 down to a shape of 1e-3, but the continued fraction then needs more than the crate's
/// 5,000 terms and the CDF is 9.4e-8 off at (`alpha` 1000, `beta` 1e-4). The Python dispatch keeps SciPy
/// outside the range (`NUMERICS.md`, *Beta CDF*).
/// `x` and the probability are dimensionless.
/// See the `Measured accuracy` section in [`crate`], entry `standardized_index_beta`
/// in `tests/parity_registry.py`. It measures a complete workflow, not this isolated CDF.
pub fn beta_cdf(x: f64, alpha: f64, beta: f64) -> f64 {
    let probability = incbet(alpha, beta, x.clamp(0.0, 1.0));
    // a NaN compares false and passes through
    if probability < f64::MIN_POSITIVE {
        0.0
    } else {
        probability
    }
}

/// Beta CDF of each value, one `(alpha, beta)` per column.
///
/// # Numerical contract
///
/// - Python source: `_distributions.beta.cdf`, the interior step of `_distributions.beta.transform`.
/// - Inputs: `values` shaped (years, columns); `alphas` and `betas` with one value per column.
/// - Outputs: probabilities shaped like `values`, before Python places the boundary masses and maps
///   to the output scale.
/// - Zero and one semantics: a value at or below 0 gives 0 and a value at or above 1 gives 1, as the
///   support clip does; Python overrides those positions with the boundary masses.
/// - NaN semantics: a NaN value, or a NaN or non-positive shape, gives NaN.
///
/// Returns [`ClimateError::ShapeMismatch`] when a parameter's length is not the number of columns.
///
/// Each element uses [`beta_cdf`], including its accuracy limit for large shapes.
/// Values and probabilities are dimensionless. Calendar columns follow [`crate`]; no calendar
/// selection occurs here.
/// See the `Measured accuracy` section in [`crate`], entry `standardized_index_beta`
/// in `tests/parity_registry.py`.
///
/// # Example
///
/// ```
/// use climate_indices::beta::beta_cdf_block;
/// use ndarray::array;
///
/// let values = array![[0.0, 0.5], [0.5, 0.5], [1.0, 0.5]];
/// let (alphas, betas) = (array![2.0, 2.0], array![2.0, 2.0]);
/// let probabilities = beta_cdf_block(values.view(), alphas.view(), betas.view())?;
/// assert_eq!((probabilities[[0, 0]], probabilities[[2, 0]]), (0.0, 1.0));
/// assert!((probabilities[[1, 0]] - 0.5).abs() < 1e-14);
/// # Ok::<(), climate_indices::ClimateError>(())
/// ```
pub fn beta_cdf_block(
    values: ArrayView2<'_, f64>,
    alphas: ArrayView1<'_, f64>,
    betas: ArrayView1<'_, f64>,
) -> Result<Array2<f64>, ClimateError> {
    let columns = values.ncols();
    for (argument, parameter) in [("alphas", &alphas), ("betas", &betas)] {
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
        .and(&alphas)
        .and(&betas)
        .for_each(|mut out, column, &alpha, &beta| {
            Zip::from(&mut out)
                .and(&column)
                .for_each(|p, &x| *p = beta_cdf(x, alpha, beta));
        });
    Ok(probabilities)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn fit_matches_the_closed_form_and_counts_the_masses() {
        // the interior 0.2 0.4 0.5 0.6 0.8 has mean 0.5 and sample variance 0.05
        let sample = array![[0.2], [0.4], [0.5], [0.6], [0.8], [0.0], [1.0], [f64::NAN]];
        let fit = beta_parameters(sample.view());
        assert!((fit.alphas[0] - 2.0).abs() < 1e-12);
        assert!((fit.betas[0] - 2.0).abs() < 1e-12);
        // the masses divide by the seven non-missing values
        assert_eq!(fit.prob_zero[0], 1.0 / 7.0);
        assert_eq!(fit.prob_one[0], 1.0 / 7.0);
    }

    #[test]
    fn a_value_inside_a_boundary_is_interior_not_a_mass() {
        let inside = f64::from_bits(1.0_f64.to_bits() - 1);
        let sample = array![[0.5], [0.25], [inside], [f64::MIN_POSITIVE]];
        let fit = beta_parameters(sample.view());
        assert_eq!((fit.prob_zero[0], fit.prob_one[0]), (0.0, 0.0));
        // all four values are interior, so the moments give positive shapes (mean 0.4375, variance 0.182)
        assert!(fit.alphas[0] > 0.0 && fit.alphas[0].is_finite());
        assert!(fit.betas[0] > 0.0 && fit.betas[0].is_finite());
    }

    #[test]
    fn columns_without_a_fit_report_nan_shapes_and_keep_their_masses() {
        // all 0, all 1, one interior value, no value, a spread past mean (1 - mean), and a constant
        let sample = array![
            [0.0, 1.0, 0.0, f64::NAN, 0.01, 0.4],
            [0.0, 1.0, 0.5, f64::NAN, 0.99, 0.4],
            [0.0, 1.0, 1.0, f64::NAN, 0.01, 0.4],
            [0.0, 1.0, 1.0, f64::NAN, 0.99, 0.4]
        ];
        let fit = beta_parameters(sample.view());
        for column in 0..6 {
            assert!(
                fit.alphas[column].is_nan() && fit.betas[column].is_nan(),
                "{column}"
            );
        }
        assert_eq!((fit.prob_zero[0], fit.prob_one[0]), (1.0, 0.0));
        assert_eq!((fit.prob_zero[1], fit.prob_one[1]), (0.0, 1.0));
        assert_eq!((fit.prob_zero[2], fit.prob_one[2]), (0.25, 0.5));
        assert!(fit.prob_zero[3].is_nan() && fit.prob_one[3].is_nan());
    }

    #[test]
    fn a_single_column_sums_pairwise_and_a_wide_block_row_by_row() {
        // 1e16 + 1 + ... + 1 - 1e16: NumPy's pairwise lanes keep the six ones, a left-to-right fold loses them
        let terms = [1e16, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1e16];
        assert_eq!(column_sum(8, 1, |row| terms[row]), 4.0);
        assert_eq!(column_sum(8, 2, |row| terms[row]), 0.0);
        // an empty sum is zero; its sign is no part of the contract (NumPy's reduction gives +0.0,
        // `pairwise_sum` -0.0) and never reaches an output, since an empty column has a NaN variance
        assert_eq!(column_sum(0, 1, |_| unreachable!()), 0.0);
        assert_eq!(column_sum(0, 2, |_| unreachable!()), 0.0);
    }

    #[test]
    fn cdf_pins_its_boundaries_and_propagates_missing_values() {
        let (alphas, betas) = (
            array![2.0, 0.5, f64::NAN, 2.0, 0.0],
            array![3.0, 0.5, 1.0, f64::NAN, 1.0],
        );
        let values = array![
            [-1.0, 0.0, 0.5, 0.5, 0.5],
            [0.0, 1.0, 0.5, 0.5, 0.5],
            [1.0, 2.0, 0.5, 0.5, 0.5],
            [f64::NAN, f64::INFINITY, f64::NAN, 0.5, 0.5]
        ];
        let p = beta_cdf_block(values.view(), alphas.view(), betas.view()).unwrap();
        assert_eq!([p[[0, 0]], p[[1, 0]], p[[2, 0]]], [0.0, 0.0, 1.0]);
        assert!(p[[3, 0]].is_nan());
        assert_eq!(
            [p[[0, 1]], p[[1, 1]], p[[2, 1]], p[[3, 1]]],
            [0.0, 1.0, 1.0, 1.0]
        );
        // a NaN shape, and a zero shape, leave the whole column NaN
        for column in 2..5 {
            assert!((0..4).all(|row| p[[row, column]].is_nan()), "{column}");
        }
    }

    #[test]
    fn cdf_matches_closed_forms() {
        // I_x(1, 1) = x, I_x(2, 1) = x^2, and I_x(1, 2) = 1 - (1 - x)^2
        let values = array![[0.25, 0.25, 0.25], [0.7, 0.7, 0.7]];
        let (alphas, betas) = (array![1.0, 2.0, 1.0], array![1.0, 1.0, 2.0]);
        let p = beta_cdf_block(values.view(), alphas.view(), betas.view()).unwrap();
        for (row, x) in [0.25_f64, 0.7].into_iter().enumerate() {
            assert!((p[[row, 0]] - x).abs() < 1e-15);
            assert!((p[[row, 1]] - x * x).abs() < 1e-15);
            assert!((p[[row, 2]] - (1.0 - (1.0 - x) * (1.0 - x))).abs() < 1e-15);
        }
    }

    // the pair #1432 named: SciPy's Boost gives 0.11644987161819538, Cephes with 300 terms 0.1164498713579
    #[test]
    fn cdf_holds_the_extreme_pair_of_issue_1432() {
        let p = beta_cdf(0.99987, 397.2, 0.05);
        assert!((p - 0.116_449_871_618_195_4).abs() < 1e-13, "{p:e}");
    }

    // SciPy's Boost `ibeta` gives exactly 1 at 0.99999 and 0 at 1e-160, where the CDF is a denormal, so
    // both inverse normals are infinite; Cephes's `1 - MACHEP` guard and the denormal made them finite
    #[test]
    fn cdf_saturates_to_exactly_one_and_zero_as_scipy_does() {
        assert_eq!(beta_cdf(0.99999, 2.0, 5.0), 1.0);
        assert_eq!(beta_cdf(1e-160, 2.0, 5.0), 0.0);
        assert!(beta_cdf(f64::NAN, 2.0, 5.0).is_nan());
    }

    #[test]
    fn cdf_rejects_a_parameter_of_the_wrong_length() {
        let values = Array2::<f64>::zeros((3, 2));
        let error =
            beta_cdf_block(values.view(), array![1.0].view(), array![1.0, 1.0].view()).unwrap_err();
        assert!(matches!(
            error,
            ClimateError::ShapeMismatch {
                argument: "alphas",
                expected: 2,
                actual: 1
            }
        ));
    }
}

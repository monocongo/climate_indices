//! Sample L-moments, the input to the distribution fits, and their left-censored form.
//!
//! Provenance: a Rust rendering of `climate_indices.lmoments._raw_moments`, itself a
//! clean-room implementation of the unbiased probability-weighted moment estimators in
//! Appendix A of J. R. M. Hosking and J. R. Wallis, *Regional Frequency Analysis: An
//! Approach Based on L-Moments* (Cambridge University Press, 1997). The censored form
//! uses the partial probability-weighted moments of Q. J. Wang, *Journal of Hydrology*
//! 120 (1990) 103-114, as `lmoments.samlmu_censored` does. No GPL source was consulted.
//!
//! The Python implementation stays the reference oracle;
//! `tests/test_native_parity_distributions.py` checks these kernels against it at
//! `rtol = atol = 1e-10`.

use ndarray::{Array2, ArrayView2, Zip};

use crate::ClimateError;

/// Fewest non-missing values a sample needs for L-moments, `MIN_VALUES_FOR_LMOMENTS`.
pub(crate) const MIN_VALUES: usize = 4;

/// Whether an estimator can take `[lambda_1, lambda_2, tau_3]`, as `lmoments._screen`:
/// finite `lambda_1` and `lambda_2`, `lambda_2 > 0`, and `|tau_3| < 1`.
pub(crate) fn usable([l1, l2, t3]: [f64; 3]) -> bool {
    l1.is_finite() && l2.is_finite() && l2 > 0.0 && t3.abs() < 1.0
}

/// The first two sample L-moments and the L-skewness of one column, or `None`
/// when the column cannot supply them.
///
/// - Python source: `lmoments._raw_moments` without centering, as the cell-axis fits
///   call it.
/// - Inputs: one calibration column, zeros and negatives included, and a
///   scratch buffer the caller reuses across columns, so a block of columns
///   allocates once.
/// - Outputs: `[lambda_1, lambda_2, tau_3]`, with `tau_3 = lambda_3 / lambda_2`.
/// - Zero semantics: zeros are ordinary sample values here. The Pearson Type III
///   caller excludes them and applies its separate zero mass and minimum non-zero count.
/// - NaN semantics: NaN is missing and excluded.
/// - Short series / invalid input: fewer than [`MIN_VALUES`] non-missing
///   values, a constant sample (checked by its equal endpoints, since a
///   non-representable constant leaves a rounding residue in the sums), or a
///   zero `lambda_2`, gives `None`; Python marks those cells invalid.
/// - Numerics: the values are sorted ascending and the weighted sums accumulate in
///   rank order, uncompensated, with Python's operation order. An infinite value
///   gives non-finite L-moments, which the fits reject.
pub(crate) fn sample_lmoments<'a>(
    column: impl IntoIterator<Item = &'a f64>,
    sorted: &mut Vec<f64>,
) -> Option<[f64; 3]> {
    sorted.clear();
    sorted.extend(column.into_iter().copied().filter(|x| !x.is_nan()));
    if sorted.len() < MIN_VALUES {
        return None;
    }
    sorted.sort_unstable_by(f64::total_cmp);
    if sorted.first() == sorted.last() {
        return None;
    }

    let [b0, l2, t3] = combined_moments(sorted, 0.0);
    (l2 != 0.0).then_some([b0, l2, t3])
}

/// `[b0, lambda_2, tau_3]` of at least [`MIN_VALUES`] values in rank order, less `offset`.
///
/// The sums accumulate in rank order, uncompensated, with Python's operation order.
fn combined_moments(ranked: &[f64], offset: f64) -> [f64; 3] {
    // sums of x_(j), j x_(j), and j (j - 1) x_(j) over the zero-based ranks j
    let [mut b0, mut b1, mut b2] = [0.0_f64; 3];
    for (index, &value) in ranked.iter().enumerate() {
        let rank = index as f64;
        let value = value - offset;
        b0 += value;
        let term = value * rank;
        b1 += term;
        b2 += term * (rank - 1.0);
    }

    // the unbiased probability-weighted moments
    let n = ranked.len() as f64;
    let pairs = n * (n - 1.0);
    b0 /= n;
    b1 /= pairs;
    b2 /= pairs * (n - 2.0);

    // Hosking's SAMLMR combination
    let l2 = 2.0 * b1 - b0;
    [b0, l2, (b0 - 6.0 * b1 + 6.0 * b2) / l2]
}

/// `[lambda_1, lambda_2, tau_3]` of one column from centered sums, left-censored at
/// `threshold` when there is one, as `lmoments._screened_moments`.
///
/// All three are NaN for fewer than [`MIN_VALUES`] non-missing values, non-finite
/// moments, or an unusable `lambda_2`: zero for a censored sample, zero or less
/// otherwise.
pub(crate) fn centered_lmoments<'a>(
    column: impl IntoIterator<Item = &'a f64>,
    threshold: Option<f64>,
    sorted: &mut Vec<f64>,
) -> [f64; 3] {
    const NONE: [f64; 3] = [f64::NAN; 3];
    sorted.clear();
    sorted.extend(column.into_iter().copied().filter(|x| !x.is_nan()));
    if sorted.len() < MIN_VALUES {
        return NONE;
    }
    sorted.sort_unstable_by(f64::total_cmp);
    let (lowest, highest) = if let Some(threshold) = threshold {
        // Censor after sorting to retain the original ranks. The zeros can move out of order.
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        for value in sorted.iter_mut() {
            if value.is_finite() && *value <= threshold {
                *value = 0.0;
            }
            low = low.min(*value);
            high = high.max(*value);
        }
        (low, high)
    } else {
        (sorted[0], sorted[sorted.len() - 1])
    };
    // a constant sample has no spread; its sums can carry a rounding residue
    if lowest == highest {
        return NONE;
    }
    // center towards zero to preserve small spreads without increasing any magnitude
    let offset = if lowest > 0.0 {
        lowest
    } else if highest < 0.0 {
        highest
    } else {
        0.0
    };
    let [b0, l2, t3] = combined_moments(sorted, offset);
    let l1 = b0 + offset;
    // zeros ranked below negative survivors can give a censored series a negative lambda_2
    let has_scale = if threshold.is_some() {
        l2 != 0.0
    } else {
        l2 > 0.0
    };
    if has_scale && l1.is_finite() && l2.is_finite() && t3.is_finite() {
        [l1, l2, t3]
    } else {
        NONE
    }
}

/// Partial sample L-moments of each column, left-censored at `threshold`.
///
/// # Numerical contract
///
/// - Python source: `lmoments.samlmu_censored` on float64 values.
/// - Inputs: `values` shaped (time, cells); `threshold`, one finite bound for every
///   column, in the input's units.
/// - Outputs: shape (3, cells) holding the partial `lambda_1`, `lambda_2`, and
///   `tau_3`.
/// - Censoring: an observation at or below the threshold keeps its rank, one of the
///   lowest, and contributes zero. With a negative threshold the surviving negative
///   values rank above those zeros, so the partial `lambda_2` can be negative. With
///   nothing censored the results equal the sample L-moments; otherwise they are not
///   the L-moments of a distribution and no estimator may take them.
/// - NaN semantics: NaN is missing and excluded.
/// - Invalid input: all three are NaN for a column with fewer than four non-missing
///   values (censored ones included), an infinite observation, non-finite moments,
///   or a partial `lambda_2` of zero, as when every value is censored.
/// - Numerics: sums are centered towards zero and accumulate in rank order,
///   uncompensated, with Python's operation order.
///
/// Returns [`ClimateError::InvalidInput`] when the threshold is not finite.
/// `lambda_1` and `lambda_2` have the input's units; `tau_3` is dimensionless.
/// Calendar columns follow [`crate`]; no calendar selection occurs here.
/// See the `Measured accuracy` section in [`crate`], entry `lmoments_censored`
/// in `tests/parity_registry.py`.
///
/// # Example
///
/// ```
/// use climate_indices::lmoments::censored_lmoments;
/// use ndarray::array;
///
/// let flow = array![[1.0], [2.0], [3.0], [4.0], [5.0]];
/// let moments = censored_lmoments(flow.view(), 2.0)?;
/// assert!((moments[[0, 0]] - 2.4).abs() < 1e-14);
/// # Ok::<(), climate_indices::ClimateError>(())
/// ```
pub fn censored_lmoments(
    values: ArrayView2<'_, f64>,
    threshold: f64,
) -> Result<Array2<f64>, ClimateError> {
    if !threshold.is_finite() {
        return Err(ClimateError::InvalidInput {
            message: "The censoring threshold must be finite",
        });
    }
    let mut moments = Array2::<f64>::zeros((3, values.ncols()));
    let mut sorted = Vec::with_capacity(values.nrows());
    Zip::from(moments.columns_mut())
        .and(values.columns())
        .for_each(|mut out, column| {
            let [l1, l2, t3] = centered_lmoments(column, Some(threshold), &mut sorted);
            out[0] = l1;
            out[1] = l2;
            out[2] = t3;
        });
    Ok(moments)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_a_hand_computed_sample() {
        // 1..=5: lambda_1 = 3, lambda_2 = 1, lambda_3 = 0
        let [l1, l2, t3] = sample_lmoments(&[3.0, 1.0, 5.0, 2.0, 4.0], &mut Vec::new()).unwrap();
        assert!((l1 - 3.0).abs() < 1e-15);
        assert!((l2 - 1.0).abs() < 1e-15);
        assert!(t3.abs() < 1e-15);
    }

    #[test]
    fn missing_values_are_excluded_and_short_samples_have_none() {
        // one buffer across samples, as a block fit reuses it across columns
        let mut sorted = Vec::new();
        let with_gaps = [f64::NAN, 2.0, 1.0, f64::NAN, 3.0, 4.0];
        assert_eq!(
            sample_lmoments(&with_gaps, &mut sorted),
            sample_lmoments(&[1.0, 2.0, 3.0, 4.0], &mut sorted)
        );
        assert!(sample_lmoments(&[1.0, 2.0, 3.0, f64::NAN], &mut sorted).is_none());
    }

    #[test]
    fn a_constant_sample_has_none() {
        assert!(sample_lmoments(&[2.0; 6], &mut Vec::new()).is_none());
    }

    #[test]
    fn a_constant_sample_with_a_rounding_residue_has_none() {
        // 990.1 is not exactly representable: the weighted sums leave a positive residue
        assert!(sample_lmoments(&[990.1; 30], &mut Vec::new()).is_none());
    }

    fn assert_close(actual: [f64; 3], expected: [f64; 3]) {
        for (a, e) in actual.into_iter().zip(expected) {
            // a handful of operations on values below 10
            assert!((a - e).abs() < 1e-14, "{actual:?} != {expected:?}");
        }
    }

    #[test]
    fn censored_values_keep_their_rank_and_count_as_zero() {
        // sorted and censored at 2: 0, 0, 3, 4, 5, so b0 = 12/5, b1 = 38/20, b2 = 90/60
        let column = [4.0, 1.0, 5.0, 2.0, 3.0];
        let moments = centered_lmoments(&column, Some(2.0), &mut Vec::new());
        assert_close(moments, [2.4, 1.4, 0.0]);
    }

    #[test]
    fn a_negative_threshold_can_leave_a_negative_partial_scale() {
        // 0, -0.5, -0.4, -0.3, -0.2: b0 = -0.28, b1 = -0.15, b2 = -5.2 / 60
        let column = [-5.0, -0.5, -0.4, -0.3, -0.2];
        let [l1, l2, _] = centered_lmoments(&column, Some(-1.0), &mut Vec::new());
        assert!((l1 + 0.28).abs() < 1e-15);
        assert!((l2 + 0.02).abs() < 1e-15);
    }

    #[test]
    fn a_sample_away_from_zero_is_centered_on_its_nearest_extreme() {
        // Nothing is censored. Relative to the base, the positive sample has b0 = 31/5,
        // b1 = 98/20 and b2 = 248/60. Thus lambda_1 = base + 6.2, lambda_2 = 3.6 and
        // tau_3 = 4/9. Without centering, rounding at 1e9 exceeds the tolerance for
        // lambda_2 and tau_3.
        const BASE: f64 = 1e9;
        let check = |moments: [f64; 3], sign: f64| {
            // lambda_1 is a double near 1e9, good to 1.2e-7
            assert!(
                (moments[0] - sign * (BASE + 6.2)).abs() < 1e-6,
                "{moments:?}"
            );
            assert_close([0.0, moments[1], sign * moments[2]], [0.0, 3.6, 4.0 / 9.0]);
        };
        let positive = [16.0, 1.0, 8.0, 2.0, 4.0].map(|x| BASE + x);
        check(
            centered_lmoments(&positive, Some(0.5), &mut Vec::new()),
            1.0,
        );
        // the mirror is centered on its highest value, -(BASE + 1)
        let negative = positive.map(|x| -x);
        check(
            centered_lmoments(&negative, Some(-1e12), &mut Vec::new()),
            -1.0,
        );
    }

    #[test]
    fn a_column_with_only_a_non_finite_skewness_is_all_nan() {
        // the rank-weighted sum behind tau_3 overflows (1.5 * f64::MAX) while the sums
        // behind lambda_1 and lambda_2 (about f64::MAX / 4 and 0.75 * f64::MAX) do not
        let column = [1.0, 2.0, 3.0, f64::MAX / 4.0];
        let mut sorted = Vec::new();
        let moments = centered_lmoments(&column, Some(0.5), &mut sorted);
        assert!(moments.iter().all(|x| x.is_nan()), "{moments:?}");
        // The next column must not inherit values from the failed column.
        let moments = centered_lmoments(&[1.0, 2.0, 3.0, 4.0], Some(0.5), &mut sorted);
        assert_close(moments, [2.5, 5.0 / 6.0, 0.0]);
    }

    #[test]
    fn unusable_censored_columns_are_all_nan() {
        let mut sorted = Vec::new();
        for column in [
            [1.0, 2.0, 3.0, 4.0],
            [1.0, 2.0, 3.0, f64::NAN],
            [1.0, 12.0, 13.0, f64::INFINITY],
            [1.0, 12.0, 13.0, f64::NEG_INFINITY],
        ] {
            let moments = centered_lmoments(&column, Some(5.0), &mut sorted);
            assert!(moments.iter().all(|x| x.is_nan()), "{column:?}");
        }
    }

    #[test]
    fn a_non_finite_threshold_is_an_error() {
        let values = ndarray::array![[1.0], [2.0]];
        for threshold in [f64::NAN, f64::INFINITY] {
            assert!(matches!(
                censored_lmoments(values.view(), threshold),
                Err(ClimateError::InvalidInput { .. })
            ));
        }
    }
}

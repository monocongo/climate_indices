//! Sample L-moments, the input to the Pearson Type III and generalized logistic fits.
//!
//! Provenance: a Rust rendering of `climate_indices.lmoments._raw_moments`, itself a
//! clean-room implementation of the unbiased probability-weighted moment estimators in
//! Appendix A of J. R. M. Hosking and J. R. Wallis, *Regional Frequency Analysis: An
//! Approach Based on L-Moments* (Cambridge University Press, 1997). No GPL source was
//! consulted.
//!
//! The Python implementation stays the reference oracle;
//! `tests/test_native_parity_distributions.py` checks these kernels against it at
//! `rtol = atol = 1e-10`.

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

    // sums of x_(j), j x_(j), and j (j - 1) x_(j) over the zero-based ranks j
    let [mut b0, mut b1, mut b2] = [0.0_f64; 3];
    for (index, &value) in sorted.iter().enumerate() {
        let rank = index as f64;
        b0 += value;
        let term = value * rank;
        b1 += term;
        b2 += term * (rank - 1.0);
    }

    // the unbiased probability-weighted moments
    let n = sorted.len() as f64;
    let pairs = n * (n - 1.0);
    b0 /= n;
    b1 /= pairs;
    b2 /= pairs * (n - 2.0);

    let l2 = 2.0 * b1 - b0;
    (l2 != 0.0).then(|| [b0, l2, (b0 - 6.0 * b1 + 6.0 * b2) / l2])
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
}

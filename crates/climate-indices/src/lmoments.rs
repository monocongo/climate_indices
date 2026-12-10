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

use std::collections::HashMap;
use std::f64::consts::LN_2;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Zip};

use crate::ClimateError;
use crate::special::{beta, find_root_with_values, igam, incbetc, lgam};

/// Fewest non-missing values a sample needs for L-moments, `MIN_VALUES_FOR_LMOMENTS`.
pub(crate) const MIN_VALUES: usize = 4;

/// `|k|` below which the censored-fit weights, `0/0` at `k = 0`, use the cubic
/// through `k = -2h, -h, h, 2h`, as `lmoments._CENSORED_SERIES_LIMIT`.
const CENSORED_SERIES_LIMIT: f64 = 1e-3;
/// Lower end of the censored-fit shape bracket, short of `-1` where the mean diverges.
const CENSORED_SHAPE_FLOOR: f64 = -1.0 + 1e-9;
/// Censored share above which a censored fit is refused because the weights cancel.
const CENSORED_SHARE_LIMIT: f64 = 0.999;
/// Natural logarithm of 3, shared by the GEV upper-integral prefactors.
const LN_3: f64 = 1.098_612_288_668_109_8;
/// Cap on per-call distinct-share cache entries to bound memory on long series.
const MAX_SHARE_CACHE_ENTRIES: usize = 256;
/// Distribution family supported by [`fit_censored`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CensoredDistribution {
    /// Generalized extreme-value: location `xi`, scale `alpha`, and Hosking's shape `k` in `(-1, 10)`.
    Gev,
    /// Generalized logistic: location `xi`, scale `alpha`, and Hosking's shape `k` in `(-1, 1)`.
    Glo,
}

impl CensoredDistribution {
    fn bracket(self) -> (f64, f64) {
        match self {
            Self::Gev => (CENSORED_SHAPE_FLOOR, 10.0),
            Self::Glo => (CENSORED_SHAPE_FLOOR, -CENSORED_SHAPE_FLOOR),
        }
    }
}

/// Left-censored L-moment fit of every column of a block.
///
/// A column that cannot be fitted has NaN location, scale, and shape.
#[derive(Debug, Clone, PartialEq)]
pub struct CensoredFit {
    /// Location `xi` per column, in the input's units.
    pub locs: Array1<f64>,
    /// Scale `alpha` per column, in the input's units.
    pub scales: Array1<f64>,
    /// Dimensionless Hosking shape `k` per column.
    pub shapes: Array1<f64>,
}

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

/// `[b0, lambda_2, tau_3]` of ranked values starting at zero-based rank `start_rank`
/// out of `total` observations (with any leading `start_rank` censored zeros contributing
/// nothing when `offset == 0.0`), less `offset`.
///
/// The sums accumulate in rank order, uncompensated, with Python's operation order.
fn combined_moments_from_rank(
    ranked: &[f64],
    start_rank: usize,
    total: usize,
    offset: f64,
) -> [f64; 3] {
    // sums of x_(j), j x_(j), and j (j - 1) x_(j) over the zero-based ranks j
    let [mut b0, mut b1, mut b2] = [0.0_f64; 3];
    for (offset_index, &value) in ranked.iter().enumerate() {
        let rank = (start_rank + offset_index) as f64;
        let value = value - offset;
        b0 += value;
        let term = value * rank;
        b1 += term;
        b2 += term * (rank - 1.0);
    }

    // the unbiased probability-weighted moments
    let n = total as f64;
    let pairs = n * (n - 1.0);
    b0 /= n;
    b1 /= pairs;
    b2 /= pairs * (n - 2.0);

    // Hosking's SAMLMR combination
    let l2 = 2.0 * b1 - b0;
    [b0, l2, (b0 - 6.0 * b1 + 6.0 * b2) / l2]
}

/// `[b0, lambda_2, tau_3]` of at least [`MIN_VALUES`] values in rank order, less `offset`.
fn combined_moments(ranked: &[f64], offset: f64) -> [f64; 3] {
    combined_moments_from_rank(ranked, 0, ranked.len(), offset)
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

/// `A_r`, the integral of `F^r` over `share < F < 1`, for `r = 0, 1, 2`.
fn indicator_moments(log_share: f64) -> [f64; 3] {
    [
        -(log_share).exp_m1(),
        -(2.0 * log_share).exp_m1() / 2.0,
        -(3.0 * log_share).exp_m1() / 3.0,
    ]
}

/// Per-share cached constants, cubic-bridge coefficients, and bracket-endpoint ratios, shared by
/// every column of a block with the same censored share, for [`fit_censored`].
struct ShareCache {
    distribution: CensoredDistribution,
    share: f64,
    indicator: [f64; 3],
    gev_limits: [f64; 3],
    /// Horner coefficients `[c0, c1, c2, c3]` per weight `(E1, E2, H0)` for `|k| < h`.
    cubic: Option<[[f64; 4]; 3]>,
    /// Pre-evaluated `E2 / E1` at the full bracket endpoints `(lower, upper)`.
    endpoint_ratios: (f64, f64),
}

impl ShareCache {
    fn new(share: f64, distribution: CensoredDistribution) -> Self {
        let log_share = share.ln();
        let mut cache = Self {
            distribution,
            share,
            indicator: indicator_moments(log_share),
            gev_limits: [-log_share, -2.0 * log_share, -3.0 * log_share],
            cubic: None,
            endpoint_ratios: (f64::NAN, f64::NAN),
        };
        let (lower, upper) = distribution.bracket();
        let [e1_lo, e2_lo, _] = cache.direct_weights(lower);
        let [e1_hi, e2_hi, _] = cache.direct_weights(upper);
        cache.endpoint_ratios = (e2_lo / e1_lo, e2_hi / e1_hi);
        cache
    }

    /// Direct closed-form weights `[E1, E2, H0]`, undefined at `shape == 0`.
    fn direct_weights(&self, shape: f64) -> [f64; 3] {
        let [a0, a1, a2] = self.indicator;
        let [c0, c1, c2] = match self.distribution {
            CensoredDistribution::Gev => {
                let order_shape = 1.0 + shape;
                let log_gamma = lgam(order_shape);
                let log_orders = [0.0, LN_2, LN_3];
                std::array::from_fn(|order| {
                    let complete = (log_gamma - order_shape * log_orders[order]).exp();
                    complete * igam(order_shape, self.gev_limits[order])
                })
            }
            CensoredDistribution::Glo => {
                let second = 1.0 + shape;
                std::array::from_fn(|order| {
                    let first = (order + 1) as f64 - shape;
                    beta(first, second) * incbetc(first, second, self.share)
                })
            }
        };
        [
            (c0 * a1 - c1 * a0) / shape,
            (c0 * a2 - c2 * a0) / shape,
            (a0 - c0) / shape,
        ]
    }

    /// Shape-dependent weights `[E1, E2, H0]`, using the four-node cubic bridge across `|k| < 1e-3`.
    fn weights(&mut self, shape: f64) -> [f64; 3] {
        if shape.abs() >= CENSORED_SERIES_LIMIT {
            return self.direct_weights(shape);
        }
        let coefficients = match self.cubic {
            Some(coefficients) => coefficients,
            None => {
                let step = CENSORED_SERIES_LIMIT;
                let far_low = self.direct_weights(-2.0 * step);
                let low = self.direct_weights(-step);
                let high = self.direct_weights(step);
                let far_high = self.direct_weights(2.0 * step);
                let coefficients = std::array::from_fn(|i| {
                    let inner_even = (low[i] + high[i]) / 2.0;
                    let outer_even = (far_low[i] + far_high[i]) / 2.0;
                    let inner_odd = (high[i] - low[i]) / 2.0;
                    let outer_odd = (far_high[i] - far_low[i]) / 2.0;
                    let quadratic = (outer_even - inner_even) / 3.0;
                    let cubic = (outer_odd - 2.0 * inner_odd) / 6.0;
                    [inner_even - quadratic, inner_odd - cubic, quadratic, cubic]
                });
                self.cubic = Some(coefficients);
                coefficients
            }
        };
        let t = shape / CENSORED_SERIES_LIMIT;
        std::array::from_fn(|i| {
            let [c0, c1, c2, c3] = coefficients[i];
            c0 + t * (c1 + t * (c2 + t * c3))
        })
    }

    /// Solve `E2(k) / E1(k) = target` and return `(shape, E1, H0)` if a root exists.
    fn solve(&mut self, target: f64) -> Option<(f64, f64, f64)> {
        let (x1, x2) = self.distribution.bracket();
        let (r1, r2) = self.endpoint_ratios;
        let mut last_pair = [(f64::NAN, [f64::NAN; 3]); 2];
        let mut slot = 0_usize;
        let shape = find_root_with_values(
            |k| {
                let w = self.weights(k);
                last_pair[slot] = (k, w);
                slot ^= 1;
                w[1] / w[0] - target
            },
            x1,
            r1 - target,
            x2,
            r2 - target,
        )?;
        let [e1, _, h0] = if last_pair[0].0 == shape {
            last_pair[0].1
        } else if last_pair[1].0 == shape {
            last_pair[1].1
        } else {
            self.weights(shape)
        };
        Some((shape, e1, h0))
    }
}

/// Fit one column of left-censored observations to a GEV or GLO distribution.
fn fit_censored_column(
    column: ArrayView1<'_, f64>,
    threshold: f64,
    distribution: CensoredDistribution,
    sorted: &mut Vec<f64>,
    caches: &mut HashMap<u64, ShareCache>,
) -> [f64; 3] {
    const NONE: [f64; 3] = [f64::NAN; 3];

    sorted.clear();
    let mut censored_count = 0_usize;
    for &value in column {
        if value.is_nan() {
            continue;
        }
        if !value.is_finite() {
            return NONE;
        }
        if value <= threshold {
            censored_count += 1;
        } else {
            sorted.push(value);
        }
    }
    let uncensored_count = sorted.len();
    if uncensored_count < MIN_VALUES {
        return NONE;
    }
    let observed = censored_count + uncensored_count;
    let share = censored_count as f64 / observed as f64;
    if share > CENSORED_SHARE_LIMIT {
        return NONE;
    }

    // Shift uncensored values by the threshold only when at least one observation was censored.
    let origin = if censored_count > 0 { threshold } else { 0.0 };
    let mut above_min = f64::INFINITY;
    let mut above_max = f64::NEG_INFINITY;
    for value in sorted.iter_mut() {
        let shifted = *value - origin;
        if !shifted.is_finite() {
            return NONE;
        }
        above_min = above_min.min(shifted);
        above_max = above_max.max(shifted);
        *value = shifted;
    }
    // every shifted value is finite here, so `>=` is exactly `!(<)`
    if above_min >= above_max {
        return NONE;
    }

    sorted.sort_unstable_by(f64::total_cmp);
    // When censored_count > 0, the censored zeros occupy ranks 0..censored_count and
    // lowest == 0.0 while highest > 0.0, so the centering offset is 0.0 and those zeros
    // contribute nothing to the rank-weighted sums.
    let offset = if censored_count > 0 {
        0.0
    } else if sorted[0] > 0.0 {
        sorted[0]
    } else if sorted[uncensored_count - 1] < 0.0 {
        sorted[uncensored_count - 1]
    } else {
        0.0
    };
    let [b0, l2, t3] = combined_moments_from_rank(sorted, censored_count, observed, offset);
    let l1 = b0 + offset;
    if !(l2 > 0.0 && l1.is_finite() && l2.is_finite() && t3.is_finite()) {
        return NONE;
    }

    let key = share.to_bits();
    let mut uncached;
    let cache = if let Some(entry) = caches.get_mut(&key) {
        entry
    } else if caches.len() < MAX_SHARE_CACHE_ENTRIES {
        caches
            .entry(key)
            .or_insert_with(|| ShareCache::new(share, distribution))
    } else {
        uncached = ShareCache::new(share, distribution);
        &mut uncached
    };
    let a0 = cache.indicator[0];
    let difference = a0 * (l2 - share * l1) / 2.0;
    let target = a0 * ((t3 + 3.0) * l2 - 2.0 * share * (1.0 + share) * l1) / 6.0 / difference;
    if !(difference > 0.0 && target.is_finite()) {
        return NONE;
    }

    let Some((shape, e1, h0)) = cache.solve(target) else {
        return NONE;
    };
    let scale = difference / e1;
    let loc = origin + (l1 - scale * h0) / a0;
    if shape.is_finite() && loc.is_finite() && scale.is_finite() && scale > 0.0 {
        [loc, scale, shape]
    } else {
        NONE
    }
}

/// Fit a GEV or GLO distribution to each column of a left-censored block.
///
/// # Numerical contract
///
/// - Python source: `lmoments.fit_censored` for `"gev"` and `"glo"` on float64 values.
/// - Inputs: `values` shaped `(time, cells)`; `threshold`, one finite censoring bound
///   shared by all columns, in the input's units; `distribution`, [`CensoredDistribution::Gev`]
///   or [`CensoredDistribution::Glo`].
/// - Outputs: a [`CensoredFit`] holding `locs`, `scales`, and `shapes`, one value per column.
/// - Censoring: observations at or below `threshold` are censored; partial probability-weighted
///   moments of the excess above `threshold` (or raw values when nothing is censored) are
///   matched to their population values with the observed censored share as `F(threshold)`.
/// - NaN semantics: NaN is missing and excluded.
/// - Invalid columns: all three parameters are NaN for a column with fewer than four values
///   strictly above `threshold`, no spread above `threshold`, an infinite observation or
///   overflowing excess, a censored share above `0.999`, no shape in the bracket (`(-1, 10)`
///   for GEV, `(-1, 1)` for GLO), a non-finite fitted parameter, or a non-positive scale.
/// - Numerics: the shape root is solved by Chandrupatla's method ([`crate::special`]); within
///   `|k| < 1e-3`, the `0/0` weights are evaluated from the four-node cubic through
///   `k = -2e-3, -1e-3, 1e-3, 2e-3`.
///
/// Returns [`ClimateError::InvalidInput`] when `threshold` is not finite.
/// Values, `threshold`, `locs`, and `scales` share units; `shapes` are dimensionless.
/// Calendar columns follow [`crate`]; no calendar selection occurs here.
/// See the `Measured accuracy` section in [`crate`], entry `fit_censored`
/// in `tests/parity_registry.py`.
///
/// # Example
///
/// ```
/// use climate_indices::lmoments::{CensoredDistribution, fit_censored};
/// use ndarray::array;
///
/// let sample = array![[0.0], [0.0], [1.0], [2.0], [3.5], [5.0], [8.0], [13.0]];
/// let fit = fit_censored(sample.view(), 0.0, CensoredDistribution::Gev)?;
/// assert!(fit.locs[0].is_finite() && fit.scales[0] > 0.0 && fit.shapes[0].is_finite());
/// # Ok::<(), climate_indices::ClimateError>(())
/// ```
pub fn fit_censored(
    values: ArrayView2<'_, f64>,
    threshold: f64,
    distribution: CensoredDistribution,
) -> Result<CensoredFit, ClimateError> {
    if !threshold.is_finite() {
        return Err(ClimateError::InvalidInput {
            message: "The censoring threshold must be finite",
        });
    }
    let columns = values.ncols();
    let mut fit = CensoredFit {
        locs: Array1::zeros(columns),
        scales: Array1::zeros(columns),
        shapes: Array1::zeros(columns),
    };
    let mut sorted = Vec::with_capacity(values.nrows());
    let mut caches = HashMap::new();
    Zip::from(&mut fit.locs)
        .and(&mut fit.scales)
        .and(&mut fit.shapes)
        .and(values.columns())
        .for_each(|loc, scale, shape, column| {
            [*loc, *scale, *shape] =
                fit_censored_column(column, threshold, distribution, &mut sorted, &mut caches);
        });
    Ok(fit)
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

    /// Nine values: `zeros` zeros, which a threshold of 0 censors, then the first `9 - zeros` of a rising tail, scaled.
    fn censored_column(zeros: usize, scale: f64) -> Vec<f64> {
        const TAIL: [f64; 8] = [1.0, 2.0, 3.5, 5.0, 8.0, 13.0, 21.0, 34.0];
        let mut values = vec![0.0; zeros];
        values.extend(TAIL.iter().take(9 - zeros).map(|value| value * scale));
        values
    }

    fn block_of(columns: &[Vec<f64>]) -> Array2<f64> {
        Array2::from_shape_fn((columns[0].len(), columns.len()), |(row, column)| {
            columns[column][row]
        })
    }

    #[test]
    fn a_censored_fit_does_not_depend_on_its_neighbouring_columns() {
        // columns 0, 1, and 3 share a censored share, so they share one cache entry
        let columns = [
            censored_column(2, 1.0),
            censored_column(2, 1.7),
            censored_column(3, 1.0),
            censored_column(2, 0.4),
            censored_column(1, 2.5),
        ];
        for distribution in [CensoredDistribution::Gev, CensoredDistribution::Glo] {
            let together = fit_censored(block_of(&columns).view(), 0.0, distribution).unwrap();
            assert!(
                together.scales.iter().all(|scale| *scale > 0.0),
                "{distribution:?}"
            );
            for (index, column) in columns.iter().enumerate() {
                let alone = fit_censored(
                    block_of(std::slice::from_ref(column)).view(),
                    0.0,
                    distribution,
                )
                .unwrap();
                // bit for bit: a shared cache reuses values and never changes them
                assert_eq!(
                    [
                        together.locs[index],
                        together.scales[index],
                        together.shapes[index]
                    ]
                    .map(f64::to_bits),
                    [alone.locs[0], alone.scales[0], alone.shapes[0]].map(f64::to_bits),
                    "{distribution:?} column {index}"
                );
            }
        }
    }

    #[test]
    fn a_censored_fit_is_the_same_once_the_share_cache_is_full() {
        // each column censors a different number of its 400 rows, so each has its own share:
        // the first `MAX_SHARE_CACHE_ENTRIES` fill the cache and every later one takes the
        // uncached path
        const ROWS: usize = 400;
        let columns: Vec<Vec<f64>> = (0..=MAX_SHARE_CACHE_ENTRIES + 80)
            .map(|zeros| {
                let mut values = vec![0.0; zeros];
                values.extend(
                    (0..ROWS - zeros)
                        .map(|row| 1.0 + 0.1 * row as f64 + ((row * 37 + 11) % 17) as f64 * 0.25),
                );
                values
            })
            .collect();
        for distribution in [CensoredDistribution::Gev, CensoredDistribution::Glo] {
            let together = fit_censored(block_of(&columns).view(), 0.0, distribution).unwrap();
            let fitted = together.scales.iter().filter(|scale| **scale > 0.0).count();
            assert!(
                fitted > MAX_SHARE_CACHE_ENTRIES,
                "{distribution:?}: only {fitted} columns fitted, so the cache never filled"
            );
            for (index, column) in columns.iter().enumerate() {
                let alone = fit_censored(
                    block_of(std::slice::from_ref(column)).view(),
                    0.0,
                    distribution,
                )
                .unwrap();
                assert_eq!(
                    [
                        together.locs[index],
                        together.scales[index],
                        together.shapes[index]
                    ]
                    .map(f64::to_bits),
                    [alone.locs[0], alone.scales[0], alone.shapes[0]].map(f64::to_bits),
                    "{distribution:?} column {index}"
                );
            }
        }
    }

    #[test]
    fn censored_columns_that_cannot_be_fitted_are_all_nan() {
        const ROWS: usize = 4005;
        let mut three_above = vec![0.0; ROWS];
        three_above[..3].copy_from_slice(&[1.0, 2.0, 3.0]);
        let mut over_the_share_limit = vec![0.0; ROWS];
        over_the_share_limit[..4].copy_from_slice(&[1.0, 2.0, 3.5, 6.0]);
        let columns = [
            three_above,
            vec![5.0; ROWS],
            over_the_share_limit,
            vec![f64::NAN; ROWS],
        ];
        for distribution in [CensoredDistribution::Gev, CensoredDistribution::Glo] {
            let fit = fit_censored(block_of(&columns).view(), 0.0, distribution).unwrap();
            for index in 0..columns.len() {
                assert!(
                    [fit.locs[index], fit.scales[index], fit.shapes[index]]
                        .iter()
                        .all(|value| value.is_nan()),
                    "{distribution:?} column {index}"
                );
            }
        }
    }

    #[test]
    fn a_non_finite_threshold_is_an_error_for_a_censored_fit() {
        let values = ndarray::array![[1.0], [2.0]];
        for threshold in [f64::NAN, f64::INFINITY] {
            assert!(matches!(
                fit_censored(values.view(), threshold, CensoredDistribution::Gev),
                Err(ClimateError::InvalidInput { .. })
            ));
        }
    }
}

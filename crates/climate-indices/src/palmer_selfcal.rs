//! Self-calibrating Palmer Drought Severity Index: the index from monthly moisture anomalies.
//!
//! This module is a port of `climate_indices.drought._palmer_selfcal`, which was written from
//! Wells et al. (2004), Palmer (1965) and `docs/design/scpdsi-clean-room-spec.md` without
//! consulting other implementations of the index. Only Step 10 of that specification is
//! ported, as [`index_from_anomalies`]; the rest of the Python module is not.
//!
//! A comment that names a step or an `OC-` id refers to Section 4 or Section 5 of that
//! specification.

use std::{iter, mem};

use ndarray::{Array1, ArrayView1};

/// Weights of the recursion `X_i = p X_(i-1) + q Z_i`: p and q of each kind of spell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DurationFactors {
    /// Weight of the previous index value in a drought.
    pub p_dry: f64,
    /// Weight of the current anomaly in a drought.
    pub q_dry: f64,
    /// Weight of the previous index value in a wet spell.
    pub p_wet: f64,
    /// Weight of the current anomaly in a wet spell.
    pub q_wet: f64,
}

/// Result of Step 10 for one anomaly series. A missing month is NaN in every array.
#[derive(Debug, Clone, PartialEq)]
pub struct IndexSeries {
    /// Reported index value X, after all revisions by later months.
    pub x: Array1<f64>,
    /// Severity X1 of a wet spell that is becoming established, as computed in each month.
    pub x1: Array1<f64>,
    /// Severity X2 of a drought that is becoming established, as computed in each month.
    pub x2: Array1<f64>,
    /// Severity X3 of the established spell, as computed in each month; zero when none is
    /// established.
    pub x3: Array1<f64>,
    /// Percentage P_e that the established spell has ended, 0 to 100.
    pub probability: Array1<f64>,
}

/// Sub-step 10.8 for one month that is in no established spell, with the earlier months that
/// still wait.
fn settle(month: usize, x1s: &[f64], x2s: &[f64], xs: &mut [f64], waiting: &mut Vec<usize>) {
    let wet = x1s[month];
    let dry = x2s[month];
    if wet != 0.0 && dry != 0.0 {
        waiting.push(month); // waits for a month in which one candidate returns to zero
        return;
    }
    xs[month] = wet + dry; // the candidate that is not zero; 0 when both are (OC-21 case 1)
    for &earlier in waiting.iter() {
        if wet != 0.0 {
            xs[earlier] = x1s[earlier];
        } else if dry != 0.0 {
            xs[earlier] = x2s[earlier];
        } else if x1s[earlier] > -x2s[earlier] {
            // OC-21 case 2: own candidate of larger absolute value, X2 on a tie
            xs[earlier] = x1s[earlier];
        } else {
            xs[earlier] = x2s[earlier];
        }
    }
    waiting.clear();
}

/// Compute the index from a series of moisture anomalies (Step 10, sub-steps 10.1 to 10.9).
///
/// Returns the reported index X and the monthly values of X1, X2, X3 and P_e, each of the
/// length of `anomalies`.
///
/// # Numerical contract
///
/// `anomalies` holds the moisture anomaly Z of each month, an index number without unit.
/// `factors` gives the dry pair to X2 and to X3 in a drought, and the wet pair to X1 and to
/// X3 in a wet spell (OC-11, OC-14). All values are IEEE 754 doubles and nothing is rounded
/// (OC-28). Every expression keeps the operation order of the Python reference and uses no
/// fused multiply-add, so that the results equal the reference bit for bit, the sign of zero
/// included. The recursion of X1 gives its value when that is above zero and positive zero
/// otherwise; the recursion of X2 gives its value when that is below zero and positive zero
/// otherwise, as Python's `max(0.0, a)` and `min(0.0, a)` give. In a month in which an
/// established spell continues (10.5, 10.7(i)), both are set to positive zero after the
/// recursion, and that zero is returned. A spell is established at `X1 >= 1` or `X2 <= -1`,
/// the wet spell first (OC-41), only in a month before which no spell was established
/// (10.3) or in which the established spell ends (10.7(iii)); X1 and X2 of that month are
/// returned as computed, and zero is carried to the next month (OC-21 case 4). In an
/// undecided month (10.7(ii)) no spell is established, even with a candidate at or beyond
/// its threshold: X1 and X2 are returned as computed and carried on. The offset
/// `0.5 * (1 - p) / q` of the effective wetness and dryness is not rounded (OC-31). P_e is 0
/// when no spell was established at the end of the previous month (OC-43) and when the
/// established spell continues, 100 in the month in which a spell ends, and between the two
/// in an undecided month. X1, X2, X3 and P_e are the values computed in each month; only X is
/// revised by later months. Work is one pass over the months, and after the five output
/// arrays the only allocation is growth of the list of waiting months.
///
/// See the Measured accuracy section in [`crate`] for `palmer_scpdsi` in
/// `tests/parity_registry.py`. These are pathway measurements, not isolated
/// helper error guarantees.
///
/// # Preconditions and edge cases
///
/// The factors are not checked. Each p must lie strictly between 0 and 1 and each q must be
/// positive and finite; with other factors the function still returns and does not panic,
/// but the values have no meaning, and where Python raises `ZeroDivisionError` (for example
/// with a q of zero) the IEEE 754 quotient is used. A month whose anomaly is NaN or infinite
/// is a gap: it is NaN in every array, the months before it are closed as at the end of a
/// record, and the months after it start again from the starting state (OC-27). A month
/// still undecided at the end of a record takes its own X3 while an ending period is open,
/// and otherwise its own candidate of larger absolute value, X2 on a tie (OC-20 (a), OC-37,
/// OC-42). Finite anomalies large enough to overflow give infinite or NaN results, as in
/// Python. An empty series returns five empty arrays. Strided views are supported.
///
/// ```
/// use climate_indices::palmer_selfcal::{DurationFactors, index_from_anomalies};
/// use ndarray::array;
///
/// let factors = DurationFactors {
///     p_dry: 0.5,
///     q_dry: 0.5,
///     p_wet: 0.5,
///     q_wet: 0.5,
/// };
/// let z = array![1.0, 2.0, 1.0];
/// let series = index_from_anomalies(z.view(), &factors);
/// // The second month establishes a wet spell, which continues in X3. In the third month
/// // the recursion of X1 gives 0.5, and the continuing spell sets X1 to zero.
/// assert_eq!(series.x1, array![0.5, 1.25, 0.0]);
/// assert_eq!(series.x, array![0.5, 1.25, 1.125]);
/// ```
pub fn index_from_anomalies(
    anomalies: ArrayView1<'_, f64>,
    factors: &DurationFactors,
) -> IndexSeries {
    // 10.6, OC-15 (b), OC-31: not rounded
    let offset_dry = 0.5 * (1.0 - factors.p_dry) / factors.q_dry;
    let offset_wet = 0.5 * (1.0 - factors.p_wet) / factors.q_wet;
    let mut xs = vec![f64::NAN; anomalies.len()];
    let mut x1s = xs.clone();
    let mut x2s = xs.clone();
    let mut x3s = xs.clone();
    let mut probabilities = xs.clone();
    // 10.1, OC-22
    let (mut x1, mut x2, mut x3, mut v) = (0.0, 0.0, 0.0, 0.0);
    // months whose X is not yet assigned
    let mut waiting: Vec<usize> = Vec::new();
    // the months that waited when a spell ended, so that the month loop makes no new list
    let mut ended: Vec<usize> = Vec::new();
    // the NaN at the end closes the last run like a gap
    let months = anomalies.iter().copied().chain(iter::once(f64::NAN));
    for (month, z) in months.enumerate() {
        if !z.is_finite() {
            // OC-27 rule 3
            for &earlier in &waiting {
                // 10.9, OC-20 (a), OC-37
                // OC-42: a month of an ending period that closed at 100 percent has X3 = 0;
                // the candidates decide
                if x3 != 0.0 {
                    // an ending period is open
                    xs[earlier] = x3s[earlier];
                } else if x1s[earlier] > -x2s[earlier] {
                    xs[earlier] = x1s[earlier];
                } else {
                    xs[earlier] = x2s[earlier];
                }
            }
            waiting.clear();
            (x1, x2, x3, v) = (0.0, 0.0, 0.0, 0.0); // 10.1
            continue;
        }
        // 10.2, OC-11, OC-12. As Python's `max(0.0, a)` and `min(0.0, a)`: a tie, and a NaN,
        // give the 0.0 of the first argument.
        let wet = factors.p_wet * x1 + factors.q_wet * z;
        x1 = if wet > 0.0 { wet } else { 0.0 };
        let dry = factors.p_dry * x2 + factors.q_dry * z;
        x2 = if dry < 0.0 { dry } else { 0.0 };
        // OC-43: P_e is 0 when no spell was established at the end of the previous month
        let mut probability = 0.0;
        if x3 != 0.0 {
            // a spell was established at the end of the previous month
            // OC-14: the pair of the kind of spell
            let (p, q, offset, sign) = if x3 < 0.0 {
                (factors.p_dry, factors.q_dry, offset_dry, -1.0)
            } else {
                (factors.p_wet, factors.q_wet, offset_wet, 1.0)
            };
            // 10.6: V_(i-1) + U_i; V is zero while no ending period is open
            let w = v + (z - sign * offset);
            let required = (sign * 0.5 - p * x3) / q + v; // 10.6, OC-33: Q = Z_e + V_(i-1)
            x3 = p * x3 + q * z; // 10.4
            if sign * w >= 0.0 {
                // 10.5 when no ending period opens, else 10.7(i); OC-16, OC-17
                v = 0.0;
                (x1, x2) = (0.0, 0.0);
                for &earlier in &waiting {
                    xs[earlier] = x3s[earlier];
                }
                waiting.clear();
                xs[month] = x3;
            } else if sign * w <= sign * required {
                // 10.7(iii), OC-17: the spell has ended
                probability = 100.0;
                v = 0.0;
                x3 = 0.0;
                // OC-21 case 3: first 10.8 for the earlier months, in time order
                mem::swap(&mut ended, &mut waiting);
                for &earlier in &ended {
                    settle(earlier, &x1s, &x2s, &mut xs, &mut waiting);
                }
                ended.clear();
            } else {
                // 10.7(ii): undecided
                v = w;
                probability = 100.0 * w / required;
                waiting.push(month);
            }
        }
        x1s[month] = x1;
        x2s[month] = x2;
        if x3 == 0.0 {
            // no spell before this month (10.3), or the spell ended in it (10.7(iii))
            // OC-41: at 10.7(iii) both candidates can be beyond their thresholds; the wet
            // spell is tested first
            if x1 >= 1.0 || x2 <= -1.0 {
                // 10.3 (a) and (b), OC-13, OC-18
                let own = if x1 >= 1.0 { &x1s } else { &x2s };
                x3 = own[month];
                for &earlier in &waiting {
                    // OC-21 case 3
                    xs[earlier] = own[earlier];
                }
                waiting.clear();
                xs[month] = x3;
                (x1, x2) = (0.0, 0.0); // OC-21 case 4
            } else {
                // 10.3 (c)
                settle(month, &x1s, &x2s, &mut xs, &mut waiting);
            }
        }
        x3s[month] = x3;
        probabilities[month] = probability;
    }
    IndexSeries {
        x: Array1::from_vec(xs),
        x1: Array1::from_vec(x1s),
        x2: Array1::from_vec(x2s),
        x3: Array1::from_vec(x3s),
        probability: Array1::from_vec(probabilities),
    }
}

// The reference values are outputs of `index_from_anomalies` in the Python module
// `_palmer_selfcal` for the Z and the factors shown, with 17 significant digits. The case
// `palmer` has the factors `PALMER`, and the case `asymmetric` has those in its test.
#[cfg(test)]
#[allow(clippy::excessive_precision)]
mod tests {
    use super::*;
    use ndarray::{Axis, Slice, aview1};

    /// Palmer's factors, for both kinds of spell.
    const PALMER: DurationFactors = DurationFactors {
        p_dry: 0.897,
        q_dry: 1.0 / 3.0,
        p_wet: 0.897,
        q_wet: 1.0 / 3.0,
    };

    /// Factors with which the arithmetic of a short series is exact in binary.
    const HALVES: DurationFactors = DurationFactors {
        p_dry: 0.5,
        q_dry: 0.5,
        p_wet: 0.5,
        q_wet: 0.5,
    };

    /// Printed Z of Palmer's Table 12, western Kansas, April 1888 to July 1891.
    #[rustfmt::skip]
    const TABLE_12_Z: [f64; 40] = [
        3.13, 1.20, -0.73, 0.41, 2.21, -2.11, 0.69, -0.57, -1.06, // 1888, from April
        1.86, -0.26, 0.70, 0.58, 0.77, 1.05, 0.37, -0.05, -2.04, 2.06, 0.35, -1.79, // 1889
        0.26, -0.57, -1.77, 2.42, -2.86, -2.92, -3.66, -1.63, -1.37, -0.93, -0.35, -1.45, // 1890
        1.86, -0.75, 3.20, -0.43, 1.92, 3.93, 4.22, // 1891, to July
    ];

    /// Printed X of the same 40 months.
    #[rustfmt::skip]
    const TABLE_12_X: [f64; 40] = [
        1.28, 1.55, 1.15, 1.17, 1.79, -0.70, -0.40, -0.55, -0.84, // 1888, from April
        0.62, 0.47, 0.65, 0.77, 0.95, 1.10, 1.11, -0.02, -0.70, 0.69, 0.74, -0.60, // 1889
        -0.45, -0.59, -1.12, 0.81, -0.95, -1.79, -2.83, -3.08, -3.22, -3.20, -2.99, -3.16, // 1890
        0.62, 0.31, 1.35, 1.07, 1.60, 2.75, 4.21, // 1891, to July
    ];

    /// Rows of Table 12, counted from April 1888 as 0, whose printed X cannot be met within
    /// 0.04, each with the X that Palmer's arithmetic in two decimals gives from the printed
    /// Z once the error named at the entry is corrected. The error is in the row itself in
    /// June 1889 and in July 1891. The columns of July 1889 agree with its printed X: its
    /// error is the X of June, from which the row starts.
    #[rustfmt::skip]
    static TABLE_12_EXCEPTIONS: [(usize, f64); 3] = [
        // June 1889: the row prints X1 = 1.10 for the X1 of May, 0.95, plus its change, 0.25.
        (14, 1.20),
        // July 1889: the 1.10 of June is carried on. From 1.20, -0.12 + 0.12 leaves 1.20,
        // where the row prints 1.11.
        (15, 1.20),
        // July 1891: the row prints Z / 3 = 1.74 for Z = 4.22, which gives 1.41, and its X
        // follows the 1.74. From 2.75, -0.28 + 1.41 gives 3.88, where the row prints 4.21.
        (39, 3.88),
    ];

    /// Python reference, case `asymmetric`: Z of months 0 to 51. The wet spell of months 2 to
    /// 23 ends in month 29, where a drought begins that ends in month 51.
    #[rustfmt::skip]
    const ASYMMETRIC_Z: [f64; 52] = [
        0.5, 2.25, 0.75, 2.5, 1.0, 2.75, 1.25, 3.0, 1.5, 3.25, 1.75, 3.5,
        2.0, 0.5, 2.25, 0.75, 2.5, 1.0, 2.75, 1.25, 3.0, 1.5, 3.25, 1.75,
        -0.5, -2.0, -3.5, -1.75, -3.25, -1.5, -3.0, -1.25, -2.75, -1.0, -2.5, -0.75,
        -2.25, -0.5, -2.0, -3.5, -1.75, -3.25, -1.5, -3.0, -1.25, -2.75, -1.0, -2.5,
        3.25, 1.75, 3.5, 2.0,
    ];

    /// Python reference, case `asymmetric`: X of months 0 to 51.
    #[rustfmt::skip]
    const ASYMMETRIC_X: [f64; 52] = [
        0.17999999999999999, 0.9738, 1.156158, 1.9521037800000001,
        2.1364144398000002, 2.9341371402180005, 3.1200647975983804, 3.9192589658145263,
        4.1065256588912185, 4.9069383495910088, 5.0953138981278183, 5.8967356472963148,
        6.0860294390396463, 5.7182867895260783, 6.0136409784687306, 5.7424132904065459,
        6.125596094269957, 5.934292445785661, 6.3902061256649523, 6.2650875743551069,
        6.7812296926631479, 6.7109190203234652, 7.2769363084943537, 7.2520120407298618,
        -0.14499999999999999, -0.70760000000000001, -1.6376879999999998, -1.9486654399999996,
        -2.6573255871999999, -2.7734465167360001, -3.3106329347276802, -3.2758569825603585,
        -3.6802541446531154, -3.5286236472947414, -3.8301888096193726, -3.5880661524650477,
        -3.8099982141692417, -3.4977984284689327, -3.6580626170526611, -4.2340951030063421,
        -4.2335036906455814, -4.6679832477681114, -4.5428252580359381, -4.8676862270716255,
        -4.6460638798230303, -4.8860362142442666, -4.5897118685349545, -4.7639464443107595,
        1.1699999999999999, 1.6947000000000001, 2.8021770000000004, 3.26998107,
    ];

    /// Python reference, case `asymmetric`: month, X3 and P_e of the undecided months among
    /// months 0 to 51. In months 24 to 28 the wet spell is ending and X2 runs with the dry
    /// pair (OC-11). In months 48 to 50 the drought is ending: its X3, its offset and its
    /// Z_e have the dry pair (OC-14).
    #[rustfmt::skip]
    const ASYMMETRIC_UNDECIDED: [(usize, f64, f64); 8] = [
        (24, 6.419330957064175, 3.6889291888548463),
        (25, 5.1215911709283999, 17.784672335383437),
        (26, 3.4006479655448443, 44.557500635888076),
        (27, 2.4645896486458083, 60.741293511666228),
        (28, 1.0727765802676856, 88.801154239361196),
        (48, -3.2497728709934686, 27.151297724381362),
        (49, -2.3523001264742525, 46.69422540950621),
        (50, -1.0550241112973422, 84.2350219695346),
    ];

    /// Python reference, case `palmer`: Z of months 0 to 14. The wet spell of months 2 to 4
    /// ends in month 7, where a drought begins that ends in month 14.
    #[rustfmt::skip]
    const PALMER_Z: [f64; 15] = [
        0.0, 0.0, 4.0, 3.0, 2.0, -0.2, -1.0, -4.0, -3.0, -2.0, 0.2, 1.0, 0.0, 0.0, 4.0,
    ];

    /// Python reference, case `palmer`: X of months 0 to 14.
    #[rustfmt::skip]
    const PALMER_X: [f64; 15] = [
        0.0, 0.0, 1.3333333333333333, 2.1959999999999997, 2.6364786666666666,
        -0.066666666666666666, -0.39313333333333333, -1.6859739333333332,
        -2.5123186182000001, -2.9202164671920667,
        0.066666666666666666, 0.39313333333333333, 0.35264060000000003, 0.31631861820000001,
        1.6170711338587334,
    ];

    /// Python reference, case `palmer`: X3 of months 0 to 14.
    #[rustfmt::skip]
    const PALMER_X3: [f64; 15] = [
        0.0, 0.0, 1.3333333333333333, 2.1959999999999997, 2.6364786666666666,
        2.2982546973333333, 1.7282011301746667, -1.6859739333333332,
        -2.5123186182000001, -2.9202164671920667,
        -2.552767504404617, -1.9564991181176083, -1.7549797089514947, -1.5742167989294908,
        1.6170711338587334,
    ];

    /// Bit-for-bit equality of every month, where NaN matches NaN.
    fn assert_same(actual: &Array1<f64>, expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (month, (a, e)) in actual.iter().zip(expected).enumerate() {
            let same = a.to_bits() == e.to_bits() || (a.is_nan() && e.is_nan());
            assert!(same, "month {month}: {a:?} is not {e:?}");
        }
    }

    #[test]
    fn table_12_of_palmer_is_reproduced_to_the_rounding_of_the_print() {
        // March 1888 precedes the table. Its Z of 0.81 gives the X1 of 0.27 from which the
        // first row starts (specification, Section 6, check 8).
        let z = Array1::from_iter(iter::once(0.81).chain(TABLE_12_Z));
        let series = index_from_anomalies(z.view(), &PALMER);
        assert_eq!(series.x.len(), 41);
        assert!((series.x1[0] - 0.27).abs() < 1e-12);
        for (row, &printed) in TABLE_12_X.iter().enumerate() {
            let x = series.x[row + 1];
            let exception = TABLE_12_EXCEPTIONS.iter().find(|entry| entry.0 == row);
            if let Some(&(_, recomputed)) = exception {
                assert!((x - printed).abs() > 0.04, "row {row} needs no entry");
                assert!((x - recomputed).abs() <= 0.04, "row {row}: {x}");
            } else {
                assert!((x - printed).abs() <= 0.04, "row {row}: {x}");
            }
        }
    }

    #[test]
    fn first_52_months_of_the_asymmetric_reference_match_bit_for_bit() {
        let factors = DurationFactors {
            p_dry: 0.88,
            q_dry: 0.29,
            p_wet: 0.91,
            q_wet: 0.36,
        };
        let series = index_from_anomalies(aview1(&ASYMMETRIC_Z), &factors);
        // In the reference, X1 is X in months 0 to 2 and 48 to 51, and X2 is X in months 24
        // to 29; both are 0 in their other months. Outside the undecided months, X3 is 0 in
        // months 0 and 1 and X after them, and P_e is 100 in months 29 and 51, where a spell
        // ends, and 0 in the others.
        let mut x1 = [0.0; 52];
        x1[..3].copy_from_slice(&ASYMMETRIC_X[..3]);
        x1[48..].copy_from_slice(&ASYMMETRIC_X[48..]);
        let mut x2 = [0.0; 52];
        x2[24..30].copy_from_slice(&ASYMMETRIC_X[24..30]);
        let mut x3 = ASYMMETRIC_X;
        x3[..2].fill(0.0);
        let mut probability = [0.0; 52];
        probability[29] = 100.0;
        probability[51] = 100.0;
        for (month, own_x3, percent) in ASYMMETRIC_UNDECIDED {
            x3[month] = own_x3;
            probability[month] = percent;
        }
        assert_same(&series.x, &ASYMMETRIC_X);
        assert_same(&series.x1, &x1);
        assert_same(&series.x2, &x2);
        assert_same(&series.x3, &x3);
        assert_same(&series.probability, &probability);
    }

    #[test]
    fn the_wet_spell_is_established_when_both_candidates_are_beyond_their_thresholds() {
        // In exact arithmetic, with each p between 0 and 1 and each q positive, no month
        // has `X1 >= 1` and `X2 <= -1` at the test of OC-41. With no spell before the month,
        // both candidates start inside their thresholds, and one anomaly cannot take X1 up
        // to 1 and X2 down to -1. While a wet spell stands, X1 is at most X3, and the spell
        // ends only when the recursion of X3 gives at most 1 - p / 2; a drought is the
        // mirror image. So this input is derived from the rounding of the two sums with V:
        // p and q are 0.5, the offset is 0.5, and V is so large that a sum with it loses 3.
        let big = (1_u64 << 55) as f64; // 2^55: doubles are 8 apart above it and 4 below it
        // Month 0, Z = 2^56 + 16: X1 = 2^55 + 8 establishes a wet spell.
        // Month 1, Z = -2^55: W = U_d = -2^55 - 0.5 rounds to -2^55. Q = Z_e is
        // (0.5 - (2^54 + 4)) / 0.5, which rounds to -(2^55 + 8) and is below W, so the month
        // is undecided: V = W, P_e = 100 W / Q, X2 = -2^54 and X3 = (2^54 + 4) - 2^54 = 4.
        // Month 2, Z = 2: X1 = 1 and X2 = -2^53 + 1. W = V + 1.5 and Q = -3 + V both round
        // to -2^55, so `W <= Q`: the wet spell ends at 100 percent, month 1 takes its X2 by
        // 10.8, and both candidates are beyond their thresholds. The wet spell is
        // established (OC-41). With the drought tested first, X and X3 would be -2^53 + 1.
        let z = [2.0 * big + 16.0, -big, 2.0];
        let series = index_from_anomalies(aview1(&z), &HALVES);
        assert_same(&series.x, &[big + 8.0, -big / 2.0, 1.0]);
        assert_same(&series.x1, &[big + 8.0, 0.0, 1.0]);
        assert_same(&series.x2, &[0.0, -big / 2.0, 1.0 - big / 4.0]);
        assert_same(&series.x3, &[big + 8.0, 4.0, 1.0]);
        let undecided = 100.0 * -big / -(big + 8.0);
        assert!(undecided < 100.0);
        assert_same(&series.probability, &[0.0, undecided, 100.0]);
    }

    #[test]
    fn an_empty_series_returns_five_empty_arrays() {
        let series = index_from_anomalies(aview1::<f64>(&[]), &PALMER);
        assert!(series.x.is_empty());
        assert!(series.x1.is_empty());
        assert!(series.x2.is_empty());
        assert!(series.x3.is_empty());
        assert!(series.probability.is_empty());
    }

    #[test]
    fn a_gap_closes_the_months_before_it_and_the_months_after_it_start_again() {
        for gap in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            // Months 0 to 6 of the case `palmer`, the gap, and its months 5 to 7 again.
            let mut z = PALMER_Z[..7].to_vec();
            z.push(gap);
            z.extend_from_slice(&PALMER_Z[5..8]);
            // Months 5 and 6 wait in an open ending period and take their X3. After the gap
            // no wet spell stands, so the same anomalies are the start of a drought, as in
            // months 17 to 19 of the reference.
            let mut x = PALMER_X3[..7].to_vec();
            x.push(f64::NAN);
            x.extend_from_slice(&PALMER_X[5..8]);
            let series = index_from_anomalies(aview1(&z), &PALMER);
            assert_same(&series.x, &x);
            assert!(series.x1[7].is_nan() && series.x2[7].is_nan());
            assert!(series.x3[7].is_nan() && series.probability[7].is_nan());
            assert_eq!(series.x3[8], 0.0);
            assert_eq!(series.x3[10], x[10]);
            assert_eq!(series.probability[10], 0.0);
        }
    }

    #[test]
    fn months_undecided_at_the_end_take_x3_or_the_larger_candidate() {
        // An ending period is open at the end: months 5 and 6 take their X3, where the
        // reference gives them X2 because its month 7 ends the wet spell.
        let series = index_from_anomalies(aview1(&PALMER_Z[..7]), &PALMER);
        assert_same(&series.x, &PALMER_X3[..7]);
        assert_same(&series.x3, &PALMER_X3[..7]);
        assert_eq!(series.x2[5], PALMER_X[5]);
        assert_eq!(series.x2[6], PALMER_X[6]);
        assert_eq!(series.probability[5], 6.3362814619279915);
        assert_eq!(series.probability[6], 29.945803510157472);
        // No spell, and both candidates of the last month are not zero: X1 is 0.375 plus
        // half the last anomaly and X2 is half the last anomaly. The larger absolute value
        // is reported, X2 on a tie.
        for (last, x) in [(-0.5, -0.25), (-0.375, -0.1875), (-0.25, 0.25)] {
            let series = index_from_anomalies(aview1(&[1.5, last]), &HALVES);
            assert_same(&series.x, &[0.75, x]);
            assert_same(&series.x3, &[0.0, 0.0]);
        }
    }

    #[test]
    fn strided_views_give_the_result_of_a_contiguous_view() {
        let contiguous = index_from_anomalies(aview1(&PALMER_Z), &PALMER);
        assert_same(&contiguous.x, &PALMER_X);
        assert_same(&contiguous.x3, &PALMER_X3);
        let padded = Array1::from_iter(PALMER_Z.iter().flat_map(|&z| [z, f64::NAN]));
        let every_second = padded.slice_axis(Axis(0), Slice::new(0, None, 2));
        assert_eq!(index_from_anomalies(every_second, &PALMER), contiguous);
        let backwards = Array1::from_iter(PALMER_Z.iter().rev().copied());
        let reversed = backwards.slice_axis(Axis(0), Slice::new(0, None, -1));
        assert_eq!(index_from_anomalies(reversed, &PALMER), contiguous);
    }
}

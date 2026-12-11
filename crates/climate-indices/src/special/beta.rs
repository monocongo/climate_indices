//! The regularized incomplete beta integral, Cephes `incbet`.
//!
//! Ported line by line from `include/xsf/cephes/{incbet,beta,gamma,rgamma,chbevl}.h`
//! at the xsf revision the parent module names, for positive arguments only: the
//! domain-error, negative-argument, and reflection branches are not ported.
//! `scipy.special.betainc` evaluates Boost's `ibeta`, not this routine, so the two
//! agree to rounding rather than to the ulp.
//!
//! Three departures from `incbet.h`. Where Cephes resorts to logarithms, it takes
//! `x^a (1-x)^b / Beta(a, b)` from differences of `lgam`, which cancel and lose
//! three to four digits for `a` near 1000. [`ln_power_term`] writes the same
//! quantity through the parent module's Lanczos sum, as Boost's `ibeta` does.
//! Each continued fraction sums up to [`MAX_FRACTION_TERMS`] terms where
//! Cephes stops at 300, which left a corner of large `a` and small `b` unconverged
//! and off by up to 9e-10 (#1432; `NUMERICS.md`). And where the integral `t` that
//! is subtracted from 1 is at most `MACHEP`, Cephes returns `1 - MACHEP` however small
//! `t` is, one ulp below the 1 that the rounded `1 - t` gives and that Boost's `ibeta`
//! returns; the inverse normal turns that ulp into a finite score. This port returns `1 - t`.

// incbet.h and beta.h read as their C originals
#![allow(clippy::excessive_precision)]

use std::f64::consts::E;

use super::{LANCZOS_G, MACHEP, MAXLOG, SQRT_2PI, lanczos_sum_expg_scaled, lgam, polevl};

/// Largest argument with a finite gamma function, Cephes `MAXGAM`.
const MAXGAM: f64 = 171.624_376_956_302_725;
/// log(2**-1075), the value xsf's `MINLOG` carries.
const MINLOG: f64 = -7.451_332_191_019_412_076_235E2;

// gamma.h: Gamma

const GAMMA_P: [f64; 7] = [
    1.601_195_224_767_518_614_07E-4,
    1.191_351_470_065_863_849_13E-3,
    1.042_137_975_617_615_699_35E-2,
    4.763_678_004_571_372_314_64E-2,
    2.074_482_276_484_359_751_50E-1,
    4.942_148_268_014_970_997_53E-1,
    9.999_999_999_999_999_967_96E-1,
];
const GAMMA_Q: [f64; 8] = [
    -2.315_818_733_241_201_298_19E-5,
    5.396_055_804_933_033_978_42E-4,
    -4.456_419_138_517_972_404_94E-3,
    1.181_397_852_220_604_355_52E-2,
    3.582_363_986_054_986_533_73E-2,
    -2.345_917_957_182_433_485_68E-1,
    7.143_049_170_302_730_740_85E-2,
    1.000_000_000_000_000_003_20,
];
const GAMMA_STIR: [f64; 5] = [
    7.873_113_957_930_936_283_97E-4,
    -2.295_499_616_133_781_263_80E-4,
    -2.681_326_178_057_812_328_25E-3,
    3.472_222_216_054_586_673_10E-3,
    8.333_333_333_334_822_571_26E-2,
];
const MAXSTIR: f64 = 143.016_08;

/// Gamma function by Stirling's formula, for `x > 33`.
fn stirf(x: f64) -> f64 {
    if x >= MAXGAM {
        return f64::INFINITY;
    }
    let w = 1.0 / x;
    let w = 1.0 + w * polevl(w, &GAMMA_STIR, 4);
    let y = x.exp();
    let y = if x > MAXSTIR {
        // avoids overflow in pow()
        let v = x.powf(0.5 * x - 0.25);
        v * (v / y)
    } else {
        x.powf(x - 0.5) / y
    };
    SQRT_2PI * y * w
}

/// Cephes `Gamma` of a positive argument, re-exported as `special::gamma` because
/// `scipy.special.gamma` evaluates this routine.
pub(crate) fn gamma(mut x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    if x > 33.0 {
        return stirf(x);
    }
    let mut z = 1.0;
    while x >= 3.0 {
        x -= 1.0;
        z *= x;
    }
    while x < 2.0 {
        if x < 1.0e-9 {
            return z / ((1.0 + 0.577_215_664_901_532_9 * x) * x);
        }
        z /= x;
        x += 1.0;
    }
    if x == 2.0 {
        return z;
    }
    x -= 2.0;
    z * polevl(x, &GAMMA_P, 6) / polevl(x, &GAMMA_Q, 7)
}

// rgamma.h and chbevl.h

const RGAMMA_R: [f64; 16] = [
    3.131_734_582_312_300_000_00E-17,
    -6.707_186_064_779_080_000_00E-16,
    2.200_390_781_722_595_500_00E-15,
    2.476_916_303_482_541_326_00E-13,
    -6.600_741_004_112_951_974_40E-12,
    5.138_501_863_242_269_787_80E-11,
    1.089_653_864_544_186_620_84E-9,
    -3.339_646_306_868_369_425_56E-8,
    2.689_759_964_405_954_836_19E-7,
    2.960_011_775_188_016_966_39E-6,
    -8.048_141_249_784_711_428_52E-5,
    4.166_091_387_096_888_647_14E-4,
    5.065_798_640_286_087_250_80E-3,
    -6.419_254_361_091_588_228_10E-2,
    -4.985_587_286_840_035_947_85E-3,
    1.275_460_156_105_239_510_63E-1,
];

fn chbevl(x: f64, coef: &[f64]) -> f64 {
    let (mut b0, mut b1, mut b2) = (coef[0], 0.0, 0.0);
    for &c in &coef[1..] {
        b2 = b1;
        b1 = b0;
        b0 = x * b1 - b2 + c;
    }
    0.5 * (b0 - b2)
}

/// Cephes `rgamma`, `1 / Gamma(x)`, of a positive argument.
fn rgamma(x: f64) -> f64 {
    if x > 4.0 {
        return 1.0 / gamma(x);
    }
    let mut z = 1.0;
    let mut w = x;
    while w > 1.0 {
        w -= 1.0;
        z *= w;
    }
    if w == 1.0 {
        return 1.0 / z;
    }
    w * (1.0 + chbevl(4.0 * w - 2.0, &RGAMMA_R)) / z
}

// beta.h

const BETA_ASYMP_FACTOR: f64 = 1e6;

/// `log Beta(a, b)` for `a` much larger than `b`.
fn lbeta_asymp(a: f64, b: f64) -> f64 {
    let mut r = lgam(b);
    r -= b * a.ln();
    r += b * (1.0 - b) / (2.0 * a);
    r += b * (1.0 - b) * (1.0 - 2.0 * b) / (12.0 * a * a);
    r += -b * b * (1.0 - b) * (1.0 - b) / (12.0 * a * a * a);
    r
}

/// `(a, b)` ordered so that `a >= b`.
fn descending(a: f64, b: f64) -> (f64, f64) {
    if a < b { (b, a) } else { (a, b) }
}

/// `Beta(a, b)` from the three reciprocal and direct gamma values.
fn beta_from_gammas(a: f64, b: f64) -> f64 {
    let y = rgamma(a + b);
    let a = gamma(a);
    let b = gamma(b);
    if y.is_infinite() {
        return f64::INFINITY;
    }
    if ((a * y).abs() - 1.0).abs() > ((b * y).abs() - 1.0).abs() {
        b * y * a
    } else {
        a * y * b
    }
}

/// Cephes `beta` of positive arguments.
pub(crate) fn beta(a: f64, b: f64) -> f64 {
    let (a, b) = descending(a, b);
    if a > BETA_ASYMP_FACTOR * b && a > BETA_ASYMP_FACTOR {
        return lbeta_asymp(a, b).exp();
    }
    let y = a + b;
    if y > MAXGAM || a > MAXGAM {
        let y = lgam(a) + (lgam(b) - lgam(y));
        return if y > MAXLOG { f64::INFINITY } else { y.exp() };
    }
    beta_from_gammas(a, b)
}

/// Cephes `lbeta` of positive arguments.
fn lbeta(a: f64, b: f64) -> f64 {
    let (a, b) = descending(a, b);
    if a > BETA_ASYMP_FACTOR * b && a > BETA_ASYMP_FACTOR {
        return lbeta_asymp(a, b);
    }
    let y = a + b;
    if y > MAXGAM || a > MAXGAM {
        return lgam(a) + (lgam(b) - lgam(y));
    }
    beta_from_gammas(a, b).ln()
}

/// `ln(x^a y^b / Beta(a, b))` for `y = 1 - x`, from the Lanczos form
/// `Gamma(z) = (zgh / e)^(z - 1/2) S(z)` with `zgh = z + g - 1/2`.
fn ln_power_term(a: f64, b: f64, x: f64, y: f64) -> f64 {
    let c = a + b;
    let agh = a + LANCZOS_G - 0.5;
    let bgh = b + LANCZOS_G - 0.5;
    let cgh = c + LANCZOS_G - 0.5;
    let sums =
        lanczos_sum_expg_scaled(c) / (lanczos_sum_expg_scaled(a) * lanczos_sum_expg_scaled(b));
    // `x cgh / agh` and `y cgh / bgh` are near 1 at the mean: keep their offsets from 1
    (sums * (agh * bgh / (cgh * E)).sqrt()).ln()
        + a * ((x * b - y * agh) / agh).ln_1p()
        + b * ((y * a - x * bgh) / bgh).ln_1p()
}

// incbet.h

const BIG: f64 = 4.503_599_627_370_496e15;
const BIG_INVERSE: f64 = 2.220_446_049_250_313_080_85e-16;

/// Most terms a continued fraction sums before it returns its last value.
///
/// Cephes stops at 300. With `x` near 1 and a small `b`, the fraction needs more terms as `b` shrinks and
/// `a` grows: 343 at (100, 0.05), 723 at (1000, 0.05), 1,341 at (1000, 0.02), 2,092 at (1000, 0.01) and
/// over 22,000 at (1000, 1e-4). Where it stops early the unconverged value is off by up to 9e-10 (4.5e-9 after
/// the inverse normal) at 300 terms for `a` from 300 to 500 and `b` from 0.05 to 0.07, and by 1.9e-11 to
/// 3.9e-6 at 1,000 terms at the six points of `incbet_converges_where_a_limit_of_1000_terms_stops` (#1432).
/// 5,000 is 6.9 times the largest count in the probe for shapes from 0.05 to 1000, and 2.4 times the
/// measured count at (1000, 0.01). The fraction stops early when it reaches its convergence threshold.
/// A quantile scan finds the CDF within 7e-13 of SciPy's down to
/// `b = 1e-3`, and it is not enough below that: 9.4e-8 off at (1000, 1e-4), so use SciPy there.
const MAX_FRACTION_TERMS: usize = 5000;

/// Power series for the incomplete beta integral, for a small `b * x`.
fn pseries(a: f64, b: f64, x: f64) -> f64 {
    let ai = 1.0 / a;
    let mut u = (1.0 - b) * x;
    let mut v = u / (a + 1.0);
    let t1 = v;
    let mut t = u;
    let mut n = 2.0;
    let mut s = 0.0;
    let z = MACHEP * ai;
    while v.abs() > z {
        u = (n - b) * x / n;
        t *= u;
        v = t / (a + n);
        s += v;
        n += 1.0;
    }
    s += t1;
    s += ai;

    let u = a * x.ln();
    if a + b < MAXGAM && u.abs() < MAXLOG {
        let t = 1.0 / beta(a, b);
        return (s * t) * x.powf(a);
    }
    let t = -lbeta(a, b) + u + s.ln();
    if t < MINLOG { 0.0 } else { t.exp() }
}

/// One of the two continued fractions: `step` advances the four coefficients that
/// are not shared, which is all that distinguishes `incbcf` from `incbd`.
fn continued_fraction(mut k: [f64; 8], increments: [f64; 8], x: f64) -> f64 {
    let (mut pkm2, mut qkm2, mut pkm1, mut qkm1) = (0.0_f64, 1.0_f64, 1.0_f64, 1.0_f64);
    let mut ans = 1.0_f64;
    let mut r = 1.0_f64;
    let thresh = 3.0 * MACHEP;
    for _ in 0..MAX_FRACTION_TERMS {
        let [k1, k2, k3, k4, k5, k6, k7, k8] = k;
        let mut pk = 0.0;
        let mut qk = 0.0;
        for xk in [-(x * k1 * k2) / (k3 * k4), (x * k5 * k6) / (k7 * k8)] {
            pk = pkm1 + pkm2 * xk;
            qk = qkm1 + qkm2 * xk;
            pkm2 = pkm1;
            pkm1 = pk;
            qkm2 = qkm1;
            qkm1 = qk;
        }
        if qk != 0.0 {
            r = pk / qk;
        }
        let t = if r != 0.0 {
            let t = ((ans - r) / r).abs();
            ans = r;
            t
        } else {
            1.0
        };
        if t < thresh {
            break;
        }
        for (value, increment) in k.iter_mut().zip(increments) {
            *value += increment;
        }
        if qk.abs() + pk.abs() > BIG {
            pkm2 *= BIG_INVERSE;
            pkm1 *= BIG_INVERSE;
            qkm2 *= BIG_INVERSE;
            qkm1 *= BIG_INVERSE;
        }
        if qk.abs() < BIG_INVERSE || pk.abs() < BIG_INVERSE {
            pkm2 *= BIG;
            pkm1 *= BIG;
            qkm2 *= BIG;
            qkm1 *= BIG;
        }
    }
    ans
}

/// Continued fraction expansion #1.
fn incbcf(a: f64, b: f64, x: f64) -> f64 {
    continued_fraction(
        [a, a + b, a, a + 1.0, 1.0, b - 1.0, a + 1.0, a + 2.0],
        [1.0, 1.0, 2.0, 2.0, 1.0, -1.0, 2.0, 2.0],
        x,
    )
}

/// Continued fraction expansion #2.
fn incbd(a: f64, b: f64, x: f64) -> f64 {
    continued_fraction(
        [a, b - 1.0, a, a + 1.0, 1.0, a + b, a + 1.0, a + 2.0],
        [1.0, -1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0],
        x / (1.0 - x),
    )
}

/// `I_x(a, b)` by whichever continued fraction converges faster, times the prefactor
/// `x^a (1-x)^b Gamma(a+b) / (a Gamma(a) Gamma(b))`; `xc` is `1 - x`.
fn incbet_fraction(a: f64, b: f64, x: f64, xc: f64) -> f64 {
    // choose the expansion with the better convergence
    let w = if x * (a + b - 2.0) - (a - 1.0) < 0.0 {
        incbcf(a, b, x)
    } else {
        incbd(a, b, x) / xc
    };
    let y = a * x.ln();
    let t = b * xc.ln();
    if a + b < MAXGAM && y.abs() < MAXLOG && t.abs() < MAXLOG {
        let mut t = xc.powf(b);
        t *= x.powf(a);
        t /= a;
        t *= w;
        t * (1.0 / beta(a, b))
    } else {
        let y = ln_power_term(a, b, x, xc) + (w / a).ln();
        if y < MINLOG { 0.0 } else { y.exp() }
    }
}

/// Regularized incomplete beta integral `I_x(a, b)` or its complement `1 - I_x(a, b)`.
fn incbet_impl(aa: f64, bb: f64, xx: f64, complement: bool) -> f64 {
    if !(aa > 0.0 && bb > 0.0 && (0.0..=1.0).contains(&xx)) {
        return f64::NAN;
    }
    if xx == 0.0 {
        return if complement { 1.0 } else { 0.0 };
    }
    if xx == 1.0 {
        return if complement { 0.0 } else { 1.0 };
    }
    let w = 1.0 - xx;
    if !complement && bb * xx <= 1.0 && xx <= 0.95 {
        return pseries(aa, bb, xx);
    }
    if complement && aa * w <= 1.0 && w <= 0.95 {
        return pseries(bb, aa, w);
    }
    // reverse a and b if x is greater than the mean
    let reversed = xx > aa / (aa + bb);
    let (a, b, x, xc) = if reversed {
        (bb, aa, w, xx)
    } else {
        (aa, bb, xx, w)
    };
    let t = if (reversed || complement) && b * x <= 1.0 && x <= 0.95 {
        pseries(a, b, x)
    } else {
        incbet_fraction(a, b, x, xc)
    };
    if reversed == complement { t } else { 1.0 - t }
}

/// Regularized incomplete beta integral of positive `a` and `b`, for `0 <= x <= 1`;
/// NaN outside that domain.
pub(crate) fn incbet(aa: f64, bb: f64, xx: f64) -> f64 {
    incbet_impl(aa, bb, xx, false)
}

/// Upper regularized incomplete beta integral `1 - I_x(a, b)` of positive `a` and `b`,
/// for `0 <= x <= 1`; NaN outside that domain.
///
/// A tiny upper tail keeps its relative accuracy where `x` exceeds the mean `a / (a + b)`
/// or the direct series for `I_(1-x)(b, a)` applies. Otherwise the result is `1 - I_x(a, b)`,
/// accurate to about 1e-16 absolute, which matters only when `a` is so small, below about
/// 1e-8, that `I_x(a, b)` is within rounding of 1 at an `x` below that mean.
pub(crate) fn incbetc(aa: f64, bb: f64, xx: f64) -> f64 {
    incbet_impl(aa, bb, xx, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    // (a, b, x, I_x(a, b)) from mpmath at 50 digits
    #[test]
    fn incbet_matches_high_precision_references_on_each_branch() {
        let third = 1.0 / 3.0;
        for (a, b, x, expected) in [
            (3.6e-9, 7.2e-9, third, 0.666_666_665_003_113_4),
            (0.5, 1.0, third, 0.577_350_269_189_625_7),
            (10.0, 20.0, third, 0.517_250_563_357_317_1),
            // either side of a + b = MAXGAM, where the prefactor changes form
            (57.0, 114.0, third, 0.507_197_142_329_666_4),
            (58.0, 116.0, third, 0.507_134_720_403_002_8),
            (100.0, 200.0, third, 0.505_431_667_293_797_1),
            (1000.0, 2000.0, third, 0.501_716_861_614_644_3),
            (1100.0, 2200.0, third, 0.501_636_955_749_755_5),
            (2.0, 3.0, 0.9, 0.9963),
            (200.0, 50.0, 0.75, 0.028_690_132_045_521_965),
        ] {
            let actual = incbet(a, b, x);
            assert!(
                (actual - expected).abs() <= 5e-14 * expected,
                "incbet({a}, {b}, {x}) = {actual:e}, expected {expected:e}"
            );
        }
    }

    // (a, b, x, I_x(a, b)) from mpmath at 50 digits, where the continued fraction needs 400 to 500
    // terms: Cephes's 300 leaves these off by 1e-11 to 9e-10, SciPy's Boost `ibeta` is exact to 1e-16
    #[test]
    fn incbet_converges_where_cephes_stops_at_300_terms() {
        for (a, b, x, expected) in [
            (397.2, 0.05, 0.99987, 0.116_449_871_618_195_4),
            (500.0, 0.05, 0.999_899_7, 0.117_668_304_943_353_3),
            (500.0, 0.0555, 0.99988, 0.121_671_288_273_097_08),
            (350.0, 0.05, 0.9998, 0.103_671_794_961_642_98),
            (300.0, 0.07, 0.9996, 0.112_759_518_476_432_24),
        ] {
            let actual = incbet(a, b, x);
            assert!(
                (actual - expected).abs() <= 1e-13,
                "incbet({a}, {b}, {x}) = {actual:e}, expected {expected:e}"
            );
        }
    }

    // (a, b, x, I_x(a, b)) from mpmath at 60 digits, deeper in the same corner: a limit of 1,000 terms
    // leaves these off by 1.9e-11, 2.9e-8, 2.2e-7, 3.9e-6, 1.7e-7 and 4.2e-11 in turn, and 5,000 closes
    // every one to under 1e-13
    #[test]
    fn incbet_converges_where_a_limit_of_1000_terms_stops() {
        for (a, b, x, expected) in [
            (1000.0, 0.01, 0.999_985, 0.035_802_871_114_432_217),
            (1000.0, 0.005, 0.999_994, 0.022_489_921_840_772_392),
            (1000.0, 0.003, 0.999_996, 0.014_743_793_186_834_82),
            (1000.0, 0.002, 0.999_998, 0.011_219_640_795_950_147),
            (500.0, 0.002, 0.999_994_8, 0.010_702_828_320_784_53),
            (300.0, 0.005, 0.99998, 0.022_495_531_730_764_463),
        ] {
            let actual = incbet(a, b, x);
            assert!(
                (actual - expected).abs() <= 1e-12,
                "incbet({a}, {b}, {x}) = {actual:e}, expected {expected:e}"
            );
        }
    }

    #[test]
    fn incbet_handles_its_endpoints_and_domain() {
        assert_eq!(incbet(2.0, 3.0, 0.0), 0.0);
        assert_eq!(incbet(2.0, 3.0, 1.0), 1.0);
        for (a, b, x) in [(0.0, 1.0, 0.5), (1.0, 1.0, 1.5), (1.0, 1.0, f64::NAN)] {
            assert!(incbet(a, b, x).is_nan());
        }
    }

    #[test]
    fn incbetc_keeps_relative_accuracy_in_tiny_upper_tails() {
        // I_x(1, b) = 1 - (1 - x)^b, so the upper integral is (1 - x)^b; 1 - incbet would
        // return nothing but rounding noise for the 2^-60 case. b = 200 with x = 0.01 reaches
        // the continued fraction on swapped arguments with a + b past MAXGAM.
        for (b, x) in [
            (40.0, 0.05),
            (40.0, 0.3),
            (60.0, 0.5),
            (3.0, 0.9),
            (200.0, 0.01),
            (200.0, 0.001),
        ] {
            let expected = (1.0_f64 - x).powf(b);
            let actual = incbetc(1.0, b, x);
            assert!(
                (actual - expected).abs() <= 1e-12 * expected,
                "incbetc(1, {b}, {x}) = {actual:e}, expected {expected:e}"
            );
        }
    }

    #[test]
    fn incbetc_matches_a_closed_form_across_every_branch() {
        // I_x(2, 3) = 6x^2 - 8x^3 + 3x^4. Across 0 < x < 1 this takes the direct series on swapped
        // arguments (x >= 0.5), the series then the complement (x below the mean 0.4 with
        // 3x <= 1), the continued fraction then the complement (0.34 < x < 0.4), and the
        // reversed continued fraction (0.4 < x < 0.5).
        for step in 1..100 {
            let x = f64::from(step) / 100.0;
            let expected = 1.0 - x * x * (6.0 - 8.0 * x + 3.0 * x * x);
            let actual = incbetc(2.0, 3.0, x);
            assert!(
                (actual - expected).abs() <= 1e-14,
                "incbetc(2, 3, {x}) = {actual:e}, expected {expected:e}"
            );
        }
    }

    #[test]
    fn incbetc_rounds_to_one_inside_the_support() {
        // I_x(50, 1) = x^50, so 1 - I_0.1 rounds to exactly one.
        assert_eq!(incbetc(50.0, 1.0, 0.1), 1.0);
    }

    #[test]
    fn incbetc_handles_its_endpoints_and_domain() {
        assert_eq!(incbetc(2.0, 3.0, 0.0), 1.0);
        assert_eq!(incbetc(2.0, 3.0, 1.0), 0.0);
        for (a, b, x) in [(0.0, 1.0, 0.5), (1.0, 1.0, 1.5), (1.0, 1.0, f64::NAN)] {
            assert!(incbetc(a, b, x).is_nan());
        }
    }
}

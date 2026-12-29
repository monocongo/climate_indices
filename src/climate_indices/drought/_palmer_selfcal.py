"""Self-calibrating Palmer Drought Severity Index (SC-PDSI) for one location, from monthly moisture departures.

Written from Wells et al. (2004), Palmer (1965) and ``docs/design/scpdsi-clean-room-spec.md``, without consulting
other implementations of the index.

A comment that names a step or an ``OC-`` id refers to Section 4 or Section 5 of that specification.
"""

import enum
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from numpy.lib.stride_tricks import sliding_window_view

_LENGTHS = (3, 6, 9, 12, 18, 24, 30, 36, 42, 48)  # Step 4, OC-05: interval lengths in months
_CLASS_LIMITS = np.array([0.5, 1.0, 2.0, 3.0, 4.0])  # Step 14, OC-26


class SelfCalStatus(enum.IntFlag):
    """Conditions of the data met during the calculation (specification, Section 5.1). Zero means no flag."""

    INVALID_MEANS = 1
    KPRIME_UNDEFINED = 2
    KPRIME_NONPOSITIVE = 4
    NO_DEPARTURES = 8
    TOO_SHORT = 16
    FEWER_LENGTHS = 32
    FACTORS_BORROWED_DRY = 64
    FACTORS_BORROWED_WET = 128
    NO_DURATION_FACTORS = 256
    NO_RECALIBRATION_DRY = 512
    NO_RECALIBRATION_WET = 1024
    HAS_GAPS = 2048
    SHORT_CALIBRATION = 4096


class DurationFactors(NamedTuple):
    """Weights of the recursion ``X_i = p X_(i-1) + q Z_i``, one pair for dry and one for wet spells.

    Attributes:
        p_dry: Weight of the previous index value in a drought.
        q_dry: Weight of the current anomaly in a drought.
        p_wet: Weight of the previous index value in a wet spell.
        q_wet: Weight of the current anomaly in a wet spell.
    """

    p_dry: float
    q_dry: float
    p_wet: float
    q_wet: float


class IndexSeries(NamedTuple):
    """Result of Step 10 for one anomaly series. A missing month is NaN in every array.

    Attributes:
        x: Reported index value, after all revisions by later months.
        x1: Severity of a wet spell that is becoming established, as computed in each month.
        x2: Severity of a drought that is becoming established, as computed in each month.
        x3: Severity of the established spell, as computed in each month; zero when none is established.
        probability: Percentage P_e that the established spell has ended, 0 to 100.
    """

    x: npt.NDArray[np.float64]
    x1: npt.NDArray[np.float64]
    x2: npt.NDArray[np.float64]
    x3: npt.NDArray[np.float64]
    probability: npt.NDArray[np.float64]


@dataclass(frozen=True)
class SelfCalibratedPalmer:
    """Result of the self-calibrating Palmer index for one location.

    Attributes:
        x: SC-PDSI value of each month, from the final pass (Step 13).
        x1: Wet candidate index of each month, from the final pass.
        x2: Dry candidate index of each month, from the final pass.
        x3: Index of the established spell in each month, from the final pass.
        probability: Percentage P_e that the established spell has ended, from the final pass.
        z: Final moisture anomaly of each month (Step 12).
        severity_class: Class code of each month, 0 (extreme drought) to 10 (extreme wet spell), -1 when missing.
        k_prime: Second approximation of the climatic characteristic, 12 values, January first.
        duration_factors: The duration factors used in both passes.
        percentile_low: 2nd percentile of the first-pass index.
        percentile_high: 98th percentile of the first-pass index.
        status: Flags for the conditions of the data that were met.
    """

    x: npt.NDArray[np.float64]
    x1: npt.NDArray[np.float64]
    x2: npt.NDArray[np.float64]
    x3: npt.NDArray[np.float64]
    probability: npt.NDArray[np.float64]
    z: npt.NDArray[np.float64]
    severity_class: npt.NDArray[np.int8]
    k_prime: npt.NDArray[np.float64]
    duration_factors: DurationFactors
    percentile_low: float
    percentile_high: float
    status: SelfCalStatus


def _settle(*, month: int, x1s: list[float], x2s: list[float], xs: list[float], waiting: list[int]) -> None:
    """Sub-step 10.8 for one month that is in no established spell, with the earlier months that still wait."""
    wet = x1s[month]
    dry = x2s[month]
    if wet != 0.0 and dry != 0.0:  # NOSONAR (S1244) 10.2 holds a candidate at exactly 0.0 (OC-12)
        waiting.append(month)  # waits for a month in which one candidate returns to zero
        return
    xs[month] = wet + dry  # the candidate that is not zero; 0 when both are (OC-21 case 1)
    for earlier in waiting:
        if wet != 0.0:  # NOSONAR (S1244) exactly 0.0, as above
            xs[earlier] = x1s[earlier]
        elif dry != 0.0:  # NOSONAR (S1244) exactly 0.0, as above
            xs[earlier] = x2s[earlier]
        else:  # OC-21 case 2: own candidate of larger absolute value, X2 on a tie
            xs[earlier] = x1s[earlier] if x1s[earlier] > -x2s[earlier] else x2s[earlier]
    waiting.clear()


def index_from_anomalies(anomalies: npt.NDArray[np.float64], *, duration_factors: DurationFactors) -> IndexSeries:
    """Compute the index from a series of moisture anomalies (Step 10, sub-steps 10.1 to 10.9).

    A month whose anomaly is NaN or infinite is a gap: the months before it are closed as at the end of a record,
    and the months after it start again from the starting state (OC-27).

    Args:
        anomalies: Moisture anomaly Z of each month, 1-D.
        duration_factors: The duration factors. They are not checked: each p must lie strictly between 0 and 1
            and each q must be positive and finite.

    Returns:
        The reported index X and the monthly values of X1, X2, X3 and P_e, each of the input length.
    """
    p_dry, q_dry, p_wet, q_wet = (float(value) for value in duration_factors)
    offset_dry = 0.5 * (1.0 - p_dry) / q_dry  # 10.6, OC-15 (b), OC-31: not rounded
    offset_wet = 0.5 * (1.0 - p_wet) / q_wet
    series: list[float] = np.asarray(anomalies, dtype=np.float64).tolist()
    xs = [math.nan] * len(series)
    x1s = xs.copy()
    x2s = xs.copy()
    x3s = xs.copy()
    probabilities = xs.copy()
    x1 = x2 = x3 = v = 0.0  # 10.1, OC-22
    waiting: list[int] = []  # months whose X is not yet assigned
    for month, z in enumerate([*series, math.nan]):  # the NaN at the end closes the last run like a gap
        if not math.isfinite(z):  # OC-27 rule 3
            for earlier in waiting:  # 10.9, OC-20 (a), OC-37
                # OC-42: a month of an ending period that closed at 100 percent has X3 = 0; the candidates decide
                if x3 != 0.0:  # NOSONAR (S1244) an ending period is open; without a spell X3 is assigned 0.0
                    xs[earlier] = x3s[earlier]
                else:
                    xs[earlier] = x1s[earlier] if x1s[earlier] > -x2s[earlier] else x2s[earlier]
            waiting.clear()
            x1 = x2 = x3 = v = 0.0  # 10.1
            continue
        x1 = max(0.0, p_wet * x1 + q_wet * z)  # 10.2, OC-11, OC-12
        x2 = min(0.0, p_dry * x2 + q_dry * z)
        # OC-43: P_e is 0 when no spell was established at the end of the previous month
        probability = 0.0
        if x3 != 0.0:  # NOSONAR (S1244) a spell was established at the end of the previous month, else assigned 0.0
            if x3 < 0.0:  # OC-14: the pair of the kind of spell
                p, q, offset, sign = p_dry, q_dry, offset_dry, -1.0
            else:
                p, q, offset, sign = p_wet, q_wet, offset_wet, 1.0
            w = v + (z - sign * offset)  # 10.6: V_(i-1) + U_i; V is zero while no ending period is open
            required = (sign * 0.5 - p * x3) / q + v  # 10.6, OC-33: Q = Z_e + V_(i-1)
            x3 = p * x3 + q * z  # 10.4
            if sign * w >= 0.0:  # 10.5 when no ending period opens, else 10.7(i); OC-16, OC-17
                v = 0.0
                x1 = x2 = 0.0
                for earlier in waiting:
                    xs[earlier] = x3s[earlier]
                waiting.clear()
                xs[month] = x3
            elif sign * w <= sign * required:  # 10.7(iii), OC-17: the spell has ended
                probability = 100.0
                v = 0.0
                x3 = 0.0
                ended, waiting = waiting, []
                for earlier in ended:  # OC-21 case 3: first 10.8 for the earlier months, in time order
                    _settle(month=earlier, x1s=x1s, x2s=x2s, xs=xs, waiting=waiting)
            else:  # 10.7(ii): undecided
                v = w
                probability = 100.0 * w / required
                waiting.append(month)
        x1s[month] = x1
        x2s[month] = x2
        if x3 == 0.0:  # NOSONAR (S1244) no spell before this month (10.3), or the spell ended in it (10.7(iii))
            # OC-41: at 10.7(iii) both candidates can be beyond their thresholds; the wet spell is tested first
            if x1 >= 1.0 or x2 <= -1.0:  # 10.3 (a) and (b), OC-13, OC-18
                own = x1s if x1 >= 1.0 else x2s
                x3 = own[month]
                for earlier in waiting:  # OC-21 case 3
                    xs[earlier] = own[earlier]
                waiting.clear()
                xs[month] = x3
                x1 = x2 = 0.0  # OC-21 case 4
            else:  # 10.3 (c)
                _settle(month=month, x1s=x1s, x2s=x2s, xs=xs, waiting=waiting)
        x3s[month] = x3
        probabilities[month] = probability
    return IndexSeries(
        x=np.array(xs), x1=np.array(x1s), x2=np.array(x2s), x3=np.array(x3s), probability=np.array(probabilities)
    )


def _side_factors(
    *, lengths: npt.NDArray[np.float64], extremes: npt.NDArray[np.float64], sign: float
) -> tuple[float, float] | None:
    """Steps 6 to 9 for one sign (-1 dry, +1 wet): the pair (p, q), or None when the side is degenerate."""
    kept = lengths.size
    while True:
        t = lengths[:kept]
        s = extremes[:kept]
        dt = t - t.mean()
        ds = s - s.mean()
        stt = float(dt @ dt)
        sts = float(dt @ ds)
        spread = math.sqrt(stt * float(ds @ ds))
        # Step 6, OC-07, OC-34: signed Pearson test; an undefined correlation does not meet the threshold
        if kept == 4 or (spread > 0.0 and sign * sts / spread >= 0.85):
            break
        kept -= 1  # discard the longest interval
    slope = sts / stt  # Step 7, OC-35
    shifted = s - slope * t
    intercept = float(shifted.min() if sign < 0.0 else shifted.max())  # Step 8, OC-08
    if not (sign * slope > 0.0 and sign * intercept > 0.0):  # OC-09 tests 3 and 4
        return None
    p, q = 1.0 - slope / (slope + intercept), 4.0 * sign / (slope + intercept)  # Step 9, C = 4 * sign
    if not (0.0 < p < 1.0 and 0.0 < q < math.inf):  # OC-09 test 5: the computed values, no tolerance
        return None
    return p, q


def _percentile(*, ordered: npt.NDArray[np.float64], fraction: float) -> float:
    """OC-23: the value at rank ``n * fraction + 0.5`` of sorted values, interpolated between ranks."""
    rank = ordered.size * fraction + 0.5
    if rank <= 1.0:
        return float(ordered[0])
    if rank >= ordered.size:
        return float(ordered[-1])
    k = math.floor(rank)
    return float(ordered[k - 1] + (rank - k) * (ordered[k] - ordered[k - 1]))


def _classify(x: npt.NDArray[np.float64]) -> npt.NDArray[np.int8]:
    """Step 14, OC-26: class codes 0 (extreme drought) to 10 (extreme wet spell), -1 for a missing month."""
    wet = np.searchsorted(_CLASS_LIMITS, x, side="right")  # wet limits at or below X
    dry = np.searchsorted(_CLASS_LIMITS, -x, side="right")  # dry limits at or above X
    return np.where(np.isnan(x), -1, 5 + wet - dry).astype(np.int8)


def _failed(*, size: int, flag: SelfCalStatus) -> SelfCalibratedPalmer:
    """A location that fails (Section 5.1): every result is NaN and the class is the missing code."""
    # OC-44: only the flag that names the failure is returned, not the flags set before it
    blank = np.full((6, size), np.nan)
    return SelfCalibratedPalmer(
        x=blank[0],
        x1=blank[1],
        x2=blank[2],
        x3=blank[3],
        probability=blank[4],
        z=blank[5],
        severity_class=np.full(size, -1, dtype=np.int8),
        k_prime=np.full(12, np.nan),
        duration_factors=DurationFactors(p_dry=math.nan, q_dry=math.nan, p_wet=math.nan, q_wet=math.nan),
        percentile_low=math.nan,
        percentile_high=math.nan,
        status=flag,
    )


def self_calibrated_palmer(
    departures: npt.NDArray[np.float64],
    *,
    start_month: int,
    mean_pet: npt.NDArray[np.float64],
    mean_recharge: npt.NDArray[np.float64],
    mean_runoff: npt.NDArray[np.float64],
    mean_precip: npt.NDArray[np.float64],
    mean_loss: npt.NDArray[np.float64],
    calibration: tuple[int, int] | None = None,
    duration_factors: DurationFactors | None = None,
    recursion: Callable[..., IndexSeries] | None = None,
) -> SelfCalibratedPalmer:
    """Compute the self-calibrating Palmer Drought Severity Index for one location (Steps 1 to 14).

    A property of the data never raises: it sets a flag in ``status``, and a location that cannot be computed is
    returned with every result NaN. The caller must compute the five means over the calibration interval.

    Args:
        departures: Moisture departure d of each month in inches, 1-D. NaN or infinite marks a missing month.
        start_month: Calendar month of ``departures[0]``, 1 (January) to 12 (OC-36).
        mean_pet: Mean potential evapotranspiration of each calendar month in inches, 12 values, January first.
        mean_recharge: Mean recharge of each calendar month, as ``mean_pet``.
        mean_runoff: Mean runoff of each calendar month, as ``mean_pet``.
        mean_precip: Mean precipitation of each calendar month, as ``mean_pet``.
        mean_loss: Mean soil-moisture loss of each calendar month, as ``mean_pet``.
        calibration: First and last position of the calibration interval, 0-based and both inclusive. ``None`` is
            the whole record (OC-02).
        duration_factors: Duration factors to use in both passes. When given, none are calculated (Steps 4 to 9).
            The minimum record still applies: a location without it fails with ``TOO_SHORT`` (OC-38).
        recursion: What runs Step 10 in both passes, called as ``index_from_anomalies``. ``None`` is that function.

    Returns:
        The index, its intermediate series, the final anomaly, the classes and the calibration results.

    Raises:
        ValueError: If an array has the wrong shape, ``start_month`` is outside 1 to 12, the calibration interval
            is reversed or outside the record, a supplied p is not strictly between 0 and 1, or a supplied q is
            not positive and finite.
    """
    d = np.asarray(departures, dtype=np.float64)
    if d.ndim != 1 or d.size == 0:
        raise ValueError(f"departures must be 1-D and not empty, received shape {d.shape}")
    if not 1 <= start_month <= 12:
        raise ValueError(f"start_month must be 1 to 12, received {start_month}")
    means = {
        "mean_pet": mean_pet,
        "mean_recharge": mean_recharge,
        "mean_runoff": mean_runoff,
        "mean_precip": mean_precip,
        "mean_loss": mean_loss,
    }
    for name, values in means.items():
        if np.shape(values) != (12,):
            raise ValueError(f"{name} must hold 12 values, received shape {np.shape(values)}")
    first, last = (0, d.size - 1) if calibration is None else calibration
    if not 0 <= first <= last < d.size:
        raise ValueError(f"calibration must satisfy 0 <= first <= last < {d.size}, received {calibration}")
    if duration_factors is not None and not (
        0.0 < duration_factors.p_dry < 1.0
        and 0.0 < duration_factors.p_wet < 1.0
        and 0.0 < duration_factors.q_dry < math.inf
        and 0.0 < duration_factors.q_wet < math.inf
    ):
        raise ValueError(f"each p must be between 0 and 1 and each q positive and finite, received {duration_factors}")

    with np.errstate(all="ignore"):  # the function does not warn, whatever the data
        table = np.array(list(means.values()), dtype=np.float64)
        if not np.all((table >= 0.0) & (table < np.inf)):  # OC-04 test 1
            return _failed(size=d.size, flag=SelfCalStatus.INVALID_MEANS)
        pet, recharge, runoff, precip, loss = table

        month = (np.arange(d.size) + start_month - 1) % 12  # OC-36: calendar month, 0 is January
        span = slice(first, last + 1)  # OC-02
        known = np.isfinite(d[span])
        count = np.bincount(month[span][known], minlength=12)
        total = np.bincount(month[span][known], weights=np.abs(d[span][known]), minlength=12)
        d_bar = total / np.maximum(count, 1)  # Step 1, OC-01
        supply = precip + loss
        defined = (count > 0) & (d_bar != 0.0) & (supply != 0.0)  # NOSONAR (S1244) OC-04 test 2: exact comparisons
        k_prime = np.full(12, np.nan)
        demand = (pet + recharge + runoff)[defined]
        k_prime[defined] = 1.5 * np.log10((demand / supply[defined] + 2.8) / d_bar[defined]) + 0.5  # Step 2
        if np.any(k_prime[defined] <= 0.0):  # OC-04 test 3
            return _failed(size=d.size, flag=SelfCalStatus.KPRIME_NONPOSITIVE)
        if not defined.any():  # OC-04 test 4
            return _failed(size=d.size, flag=SelfCalStatus.NO_DEPARTURES)

        k_month = k_prime[month]
        undefined = np.isnan(k_month)
        missing = ~np.isfinite(d) | (undefined & (d != 0.0))  # NOSONAR (S1244) OC-27; OC-04 test 2 for d != 0, exact
        z_first = np.where(missing, np.nan, d) * np.where(undefined, 0.0, k_month)  # Step 3; OC-04 test 2 for d == 0
        status = SelfCalStatus(0)
        if not defined.all():
            status |= SelfCalStatus.KPRIME_UNDEFINED
        # OC-45: the months that OC-04 test 2 treats as missing count as missing for the next two flags
        if missing.any():  # OC-27 rule 4
            status |= SelfCalStatus.HAS_GAPS
        if np.count_nonzero(~missing[span]) < 300:  # OC-38
            status |= SelfCalStatus.SHORT_CALIBRATION

        points: list[tuple[int, float, float]] = []
        for length in _LENGTHS:  # Step 4, OC-05
            if length > last - first + 1:
                break
            sums = sliding_window_view(z_first[span], length).sum(axis=1)  # Step 5, OC-06, OC-02
            sums = sums[np.isfinite(sums)]  # OC-27 rule 2: windows of consecutive non-missing months
            if sums.size:
                points.append((length, float(sums.min()), float(sums.max())))
        if len(points) < 4:  # OC-09 test 2, OC-38: the minimum record, also when the factors are supplied
            return _failed(size=d.size, flag=SelfCalStatus.TOO_SHORT)

        factors = duration_factors
        if factors is None:  # Steps 6 to 9
            if len(points) < len(_LENGTHS):  # OC-09 test 1
                status |= SelfCalStatus.FEWER_LENGTHS
            lengths, driest, wettest = np.array(points, dtype=np.float64).T
            dry = _side_factors(lengths=lengths, extremes=driest, sign=-1.0)
            wet = _side_factors(lengths=lengths, extremes=wettest, sign=1.0)
            # OC-46: each "borrowed" flag names the side that borrows
            if dry is None:  # OC-09 test 6
                if wet is None:
                    return _failed(size=d.size, flag=SelfCalStatus.NO_DURATION_FACTORS)
                status |= SelfCalStatus.FACTORS_BORROWED_DRY
                dry = wet
            elif wet is None:
                status |= SelfCalStatus.FACTORS_BORROWED_WET
                wet = dry
            factors = DurationFactors(p_dry=dry[0], q_dry=dry[1], p_wet=wet[0], q_wet=wet[1])

        recurse = index_from_anomalies if recursion is None else recursion
        first_pass = recurse(anomalies=z_first, duration_factors=factors)  # Step 10
        ordered = np.sort(first_pass.x[span][~missing[span]])  # Step 11, OC-24
        low = _percentile(ordered=ordered, fraction=0.02)
        high = _percentile(ordered=ordered, fraction=0.98)
        ratio_dry = ratio_wet = 1.0
        if low <= -0.5:  # OC-25
            ratio_dry = -4.0 / low
        else:
            status |= SelfCalStatus.NO_RECALIBRATION_DRY
        if high >= 0.5:
            ratio_wet = 4.0 / high
        else:
            status |= SelfCalStatus.NO_RECALIBRATION_WET
        z = z_first * np.where(d < 0.0, ratio_dry, ratio_wet)  # Step 12
        final = recurse(anomalies=z, duration_factors=factors)  # Step 13, OC-10

    return SelfCalibratedPalmer(
        x=final.x,
        x1=final.x1,
        x2=final.x2,
        x3=final.x3,
        probability=final.probability,
        z=z,
        severity_class=_classify(final.x),  # Step 14
        k_prime=k_prime,
        duration_factors=factors,
        percentile_low=low,
        percentile_high=high,
        status=status,
    )

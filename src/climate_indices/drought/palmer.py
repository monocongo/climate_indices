"""Compute palmer drought indices"""

import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import Any, NamedTuple, cast

import numpy as np
from structlog.stdlib import BoundLogger

from climate_indices import _native_backend, compute, utils
from climate_indices._calibration_period import resolve_calibration_period
from climate_indices.drought import _palmer_pdi, _palmer_wells, self_calibration
from climate_indices.drought._palmer_common import _py_max, _py_min
from climate_indices.drought._palmer_duration import DurationFactors
from climate_indices.drought._palmer_pdi import PdiDurationFactors
from climate_indices.exceptions import ConvergenceError, MissingDataWarning
from climate_indices.logging_config import get_logger

_logger = get_logger(__name__)

# this family's switch on the optional Rust kernels (climate_indices._native_backend);
# None runs every Palmer stage below on its Python implementation
_native = _native_backend.EXTENSION

# declare the function names that should be included in the public API for this module
__all__ = ["pdsi", "scpdsi"]

AWCTOP = 1.0


class _PalmerResult(NamedTuple):
    """Output of a prepared Palmer calculation: the four indices and their parameters.

    ``pdsi`` is the index the calculation produced: PDSI for :func:`pdsi`,
    scPDSI for :func:`scpdsi`. The standard path derives the PMDI through the
    statement recursion (``wplm``); scPDSI takes it from the Wells recursion
    (``pmdi``).
    """

    pdsi: np.ndarray
    phdi: np.ndarray
    pmdi: np.ndarray
    zindex: np.ndarray
    params: dict[str, Any] | None


@dataclass
class _PalmerPrepared:
    """The Palmer inputs, water balance, and calibration results shared by both indices.

    Written by ``_prepare_palmer_data`` (plus the index-specific K-factor stage)
    and read-only afterwards except for ``pdsi()``'s duration-factor override, so
    no recursion stage can overwrite an input.
    """

    # input record and calibration configuration
    precips: np.ndarray
    pet: np.ndarray
    awc: float | np.ndarray
    awc_bot: float | np.ndarray
    n_years: int
    n_calb_years: int
    calibration_year_initial_idx: int
    calibration_year_final_idx: int
    calibrate: bool

    # the trailing cell axis: n_cells == 1 and cell_shape == () for a single
    # location (1-D or (years, 12) input); n_cells == prod(cell_shape) for a
    # spatial_time_major block. precips/pet/awc and every array below always
    # carry this axis, so the recursion has one code path for both.
    n_cells: int
    cell_shape: tuple[int, ...]

    # water balance: monthly arrays and calibration-period monthly sums
    spdat: np.ndarray
    pldat: np.ndarray
    prdat: np.ndarray
    rdat: np.ndarray
    tldat: np.ndarray
    etdat: np.ndarray
    rodat: np.ndarray
    sssdat: np.ndarray
    ssudat: np.ndarray
    psum: np.ndarray
    spsum: np.ndarray
    petsum: np.ndarray
    plsum: np.ndarray
    prsum: np.ndarray
    rsum: np.ndarray
    tlsum: np.ndarray
    etsum: np.ndarray
    rosum: np.ndarray

    # CAFEC coefficients, moisture-demand ratio, and Z-index weighting factors
    alpha: np.ndarray
    beta: np.ndarray
    gamma: np.ndarray
    delta: np.ndarray
    trat: np.ndarray
    ak: np.ndarray

    # duration factors
    wetm: float
    wetb: float
    drym: float
    dryb: float


def _get_awc_bot(awc: float | np.ndarray) -> float | np.ndarray:
    """
    Calculate available water capcity in bottom layer

    :param awc: available water capacity (total), in inches
    :return available water capacity (under layer), in inches
    :rtype: float | np.ndarray
    """
    return _py_max(awc - AWCTOP, 0.0)


def _calc_potential_loss(
    pet: float | np.ndarray,
    ss: float | np.ndarray,
    su: float | np.ndarray,
    awc: float | np.ndarray,
) -> float | np.ndarray:
    """
    Calculate potential loss

    :param pet: potential evapotranspiration
    :param ss: surface layer water content, in inches
    :param su: under layer water content, in inches
    :param awc: available water capacity (total), in inches
    :return potential loss
    :rtype: float | np.ndarray
    """
    awc_bot = _get_awc_bot(awc)
    candidate = _py_min(ss + su, ((pet - ss) * su) / (awc_bot + AWCTOP) + ss)
    return np.where(ss >= pet, pet, candidate)


def _calc_recharge(
    p: float | np.ndarray,
    pet: float | np.ndarray,
    ss: float | np.ndarray,
    su: float | np.ndarray,
    awc: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate recharge, runoff, residual moisture, loss
    to both surface and under layers

    Depends on the starting moisture content and values of
    precipitation and evaporation.

    Every branch below is elementwise on ``p``/``pet``/``ss``/``su`` -- both
    the "precipitation exceeds PET" and "PET exceeds precipitation" arms, and
    their nested sub-branches, are computed for every cell and combined with
    ``np.where`` rather than taken by a Python ``if``, so the same code path
    handles a single location (0-d/scalar arrays) and a block of cells.

    :param p: preciptiation, in inches
    :param pet: potential evapotranspiration
    :param ss: surface layer water content, in inches
    :param su: under layer water content, in inches
    :param awc: available water capacity (total), in inches
    :return a tuple of arrays
        - et: evapotranspiration
        - tl: total loss
        - r: recharge
        - ro: runoff
        - sss: surface layer water content, in inches
        - ssu: under layer water content, in inches
    """
    awc_bot = _get_awc_bot(awc)
    p = np.asarray(p, dtype=float)
    pet = np.asarray(pet, dtype=float)
    ss = np.asarray(ss, dtype=float)
    su = np.asarray(su, dtype=float)

    # --- precipitation exceeds potential evaporation ---
    excess = p - pet
    rs = AWCTOP - ss
    both_layers_take_it_all = (excess - rs) < (awc_bot - su)
    ru_both = excess - rs
    ru_runoff = awc_bot - su
    ru = np.where(both_layers_take_it_all, ru_both, ru_runoff)
    ro_recharge_case = np.where(both_layers_take_it_all, 0.0, excess - rs - ru)

    under_recharged = excess > (AWCTOP - ss)
    r_recharge_case = np.where(under_recharged, rs + ru, excess)
    sss_recharge_case = np.where(under_recharged, AWCTOP, ss + excess)
    ssu_recharge_case = np.where(under_recharged, su + ru, su)
    ro_recharge_case = np.where(under_recharged, ro_recharge_case, 0.0)
    et_recharge_case = pet
    tl_recharge_case = np.zeros_like(p)

    # --- evaporation exceeds precipitation ---
    deficit = pet - p
    sl_both = ss
    ul_both = _py_min(su, (deficit - sl_both) * su / (awc_bot + AWCTOP))
    surface_only = ss >= deficit
    sl = np.where(surface_only, deficit, sl_both)
    ul = np.where(surface_only, 0.0, ul_both)
    sss_evap_case = np.where(surface_only, ss - sl, 0.0)
    ssu_evap_case = np.where(surface_only, su, su - ul)
    tl_evap_case = sl + ul
    et_evap_case = p + sl + ul
    r_evap_case = np.zeros_like(p)
    ro_evap_case = np.zeros_like(p)

    precip_exceeds = p >= pet
    et = np.where(precip_exceeds, et_recharge_case, et_evap_case)
    tl = np.where(precip_exceeds, tl_recharge_case, tl_evap_case)
    r = np.where(precip_exceeds, r_recharge_case, r_evap_case)
    ro = np.where(precip_exceeds, ro_recharge_case, ro_evap_case)
    sss = np.where(precip_exceeds, sss_recharge_case, sss_evap_case)
    ssu = np.where(precip_exceeds, ssu_recharge_case, ssu_evap_case)

    return et, tl, r, ro, sss, ssu


def _calc_cafec_ratio(
    numerator: np.ndarray,
    denominator: np.ndarray,
    both_zero: float = 1.0,
) -> np.ndarray:
    """
    Calculate a CAFEC coefficient as the ratio of two summed water balance terms

    :param numerator: the numerator sums
    :param denominator: the denominator sums
    :param both_zero: value to use when the numerator and denominator are both zero
    :return the per-month ratios
    :rtype: np.ndarray
    """
    # Exact zero is the reference's "this month contributed nothing to the
    # calibration sums" sentinel, not a float-equality accident: a tolerance
    # would replace the reference's substitution -- both_zero when both sums
    # vanish (1.0 for alpha/beta/gamma, 0.0 for delta), 0.0 when only the
    # denominator does -- with arithmetic on near-zero denominators.
    den_nonzero = denominator != 0  # NOSONAR
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = numerator / denominator
    return np.where(den_nonzero, ratio, np.where(numerator == 0, both_zero, 0.0))  # NOSONAR


def _palmer_native(kernel: str, *arrays: np.ndarray) -> ModuleType | None:
    """The Rust extension when it has ``kernel`` and takes every array as it is, else None.

    An extension built before the Palmer kernels keeps the Python path.
    """
    native = _native_backend.kernels(_native, kernel)
    if native is None or not _native_backend.takes(*arrays):
        return None
    return native


def _native_awc(awc: float | np.ndarray, n_cells: int) -> np.ndarray | None:
    """One AWC per cell for the water-balance kernel, or None to stay in Python.

    A scalar AWC enters the Python arithmetic as float64 only when it is a Python
    ``int``/``float`` or an ``np.float64`` (a ``bool``, ``np.float32``, or other
    NumPy scalar keeps its own type promotion), and it is handed over as a
    zero-stride view. An array AWC must already be one plain float64 value per cell,
    or a 0-d one; any other shape keeps the broadcasting, and the errors, of the
    Python path.
    """
    if type(awc) in (int, float, np.float64):
        return np.broadcast_to(np.float64(awc), (n_cells,))
    if isinstance(awc, np.ndarray) and awc.shape in ((), (n_cells,)) and _native_backend.plain_float64(awc):
        return np.broadcast_to(awc, (n_cells,))
    return None


# the water balance's monthly and calibration-sum fields, which
# scripts/prepare_rust_palmer_fixtures.py also reads
_WATER_BALANCE_MONTHLY = ("spdat", "pldat", "prdat", "rdat", "tldat", "etdat", "rodat", "sssdat", "ssudat")
_WATER_BALANCE_SUMS = ("psum", "spsum", "petsum", "plsum", "prsum", "rsum", "tlsum", "etsum", "rosum")


def _native_water_balances(prepared: _PalmerPrepared) -> bool:
    """Run the water balance with the Rust kernel; False when Python must run it."""
    native = _palmer_native("palmer_water_balance", prepared.precips, prepared.pet)
    awc = _native_awc(prepared.awc, prepared.n_cells)
    if native is None or awc is None:
        return False
    # The kernel replaces these buffers; release them before allocating its outputs.
    for name in _WATER_BALANCE_MONTHLY:
        setattr(prepared, name, np.empty((0, 12, prepared.n_cells)))
    # unpacked into the fields in the kernel's return order, so the type checker
    # checks every target instead of trusting a list of attribute names
    (
        (
            prepared.spdat,
            prepared.pldat,
            prepared.prdat,
            prepared.rdat,
            prepared.tldat,
            prepared.etdat,
            prepared.rodat,
            prepared.sssdat,
            prepared.ssudat,
        ),
        (
            prepared.psum,
            prepared.spsum,
            prepared.petsum,
            prepared.plsum,
            prepared.prsum,
            prepared.rsum,
            prepared.tlsum,
            prepared.etsum,
            prepared.rosum,
        ),
    ) = native.palmer_water_balance(
        prepared.precips,
        prepared.pet,
        awc,
        prepared.calibration_year_initial_idx,
        prepared.calibration_year_final_idx,
    )
    return True


def _native_cafec_arrays(
    prepared: _PalmerPrepared, kernel: str, *extra: np.ndarray
) -> tuple[ModuleType, tuple[np.ndarray, ...]] | None:
    """The extension and the CAFEC-precipitation operands, or None to stay in Python.

    A complete caller-supplied coefficient set is ``(12,)`` and shared by every
    cell; it reaches the kernel as a zero-stride ``(12, n_cells)`` view, which is
    what Python's ``alpha[month] * pet[year, month]`` broadcasting reads.
    """
    coefficients = (prepared.alpha, prepared.beta, prepared.gamma, prepared.delta)
    monthly = (prepared.precips, prepared.pet, prepared.prdat, prepared.spdat, prepared.pldat)
    native = _palmer_native(kernel, *monthly, *coefficients, *extra)
    if native is None:
        return None
    shape = (12, prepared.n_cells)
    columns = tuple(np.broadcast_to(c[:, np.newaxis], shape) if c.ndim == 1 else c for c in coefficients)
    if any(c.shape != shape for c in columns):
        return None
    return native, (*monthly, *columns)


def _calc_water_balances(prepared: _PalmerPrepared) -> None:
    """
    Perform water balance calculations

    :param prepared: the prepared Palmer inputs
    """
    if _native_water_balances(prepared):
        return
    ss: float | np.ndarray = AWCTOP
    su = prepared.awc_bot
    for year in range(prepared.n_years):
        for month in range(12):
            p = prepared.precips[year, month]
            pet = prepared.pet[year, month]
            sp = ss + su
            pr = prepared.awc_bot + AWCTOP - sp

            # Get potential loss
            pl = _calc_potential_loss(pet, ss, su, prepared.awc)

            # Calculate recharge, runoff, residual moisture, loss to both
            # surface and under layers, depending on starting moisture
            # content and values of precipitation and evaporation
            et, tl, r, ro, sss, ssu = _calc_recharge(p, pet, ss, su, prepared.awc)

            # update sums
            if prepared.calibration_year_initial_idx <= year <= prepared.calibration_year_final_idx:
                prepared.psum[month] += p
                prepared.spsum[month] += sp
                prepared.petsum[month] += pet
                prepared.plsum[month] += pl
                prepared.prsum[month] += pr
                prepared.rsum[month] += r
                prepared.tlsum[month] += tl
                prepared.etsum[month] += et
                prepared.rosum[month] += ro

            # set data
            prepared.spdat[year, month] = sp
            prepared.pldat[year, month] = pl
            prepared.prdat[year, month] = pr
            prepared.rdat[year, month] = r
            prepared.tldat[year, month] = tl
            prepared.etdat[year, month] = et
            prepared.rodat[year, month] = ro
            prepared.sssdat[year, month] = sss
            prepared.ssudat[year, month] = ssu

            # update soil moisture
            ss = sss
            su = ssu


def _calc_cafec_coefficients(prepared: _PalmerPrepared) -> None:
    """
    Calculate CAFEC Coefficients

    :param prepared: the prepared Palmer inputs
    """
    prepared.alpha = _calc_cafec_ratio(prepared.etsum, prepared.petsum)
    prepared.beta = _calc_cafec_ratio(prepared.rsum, prepared.prsum)
    prepared.gamma = _calc_cafec_ratio(prepared.rosum, prepared.spsum)
    prepared.delta = _calc_cafec_ratio(prepared.tlsum, prepared.plsum, both_zero=0.0)


def _calc_zindex_factors(prepared: _PalmerPrepared) -> None:
    """
    Calculate Z-Index weighting factors (variable AK)

    trat is the 'T' ratio of average moisture demand
    to average moisture supply in month M

    :param prepared: the prepared Palmer inputs
    """
    prepared.trat = (prepared.petsum + prepared.rsum + prepared.rosum) / (prepared.psum + prepared.tlsum)


def _calc_k_prime_and_dbar(prepared: _PalmerPrepared) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate monthly mean absolute departures (dbar) and raw K-prime factors

    :param prepared: the prepared Palmer inputs
    """
    dispatch = _native_cafec_arrays(prepared, "palmer_k_prime", prepared.trat)
    if dispatch is not None:
        native, operands = dispatch
        dbar, k_prime = native.palmer_k_prime(
            *operands, prepared.trat, prepared.calibration_year_initial_idx, prepared.calibration_year_final_idx
        )
        return dbar, k_prime

    sabsd = np.zeros((12, prepared.n_cells))
    for year in range(prepared.calibration_year_initial_idx, prepared.calibration_year_final_idx + 1):
        for month in range(12):
            phat = (
                prepared.alpha[month] * prepared.pet[year, month]
                + prepared.beta[month] * prepared.prdat[year, month]
                + prepared.gamma[month] * prepared.spdat[year, month]
                - prepared.delta[month] * prepared.pldat[year, month]
            )
            sabsd[month] += np.abs(prepared.precips[year, month] - phat)

    dbar = sabsd / prepared.n_calb_years
    return dbar, 1.5 * np.log10((prepared.trat + 2.8) / dbar) + 0.5


def _calc_kfactors(prepared: _PalmerPrepared) -> None:
    """
    Calculate K Factors

    Reread monthly parameters for calculation of the 'K' monthly
    weighting factors used in z-index calculation

    :param prepared: the prepared Palmer inputs
    """
    dbar, akhat = _calc_k_prime_and_dbar(prepared)
    # Reduce over the calendar-month axis only: each cell is normalized
    # independently, never pooled with its neighbours. Summing axis 0 of the
    # (12, n_cells) array directly would use numpy's strided-reduction path,
    # which associates differently -- by up to 1 ULP -- from the pairwise
    # summation numpy uses for a standalone contiguous (12,) array (the
    # legacy per-location shape); the recursion branches on exact float
    # comparisons, so that ULP can cascade into a different result. Reducing
    # a C-contiguous (n_cells, 12) transpose puts the sum on the fast,
    # contiguous axis instead, reproducing the per-location value exactly.
    swtd = np.sum(np.ascontiguousarray((dbar * akhat).T), axis=-1)
    prepared.ak = 17.67 * akhat / swtd


def _calc_scpdsi_k_factors(prepared: _PalmerPrepared) -> None:
    """Calculate the unnormalized monthly K-prime factors for scPDSI."""
    with np.errstate(divide="ignore", invalid="ignore"):
        _, k_prime = _calc_k_prime_and_dbar(prepared)
    if not np.all(np.isfinite(k_prime)):
        raise ConvergenceError(
            "scPDSI K-prime calibration produced non-finite values",
            algorithm="scPDSI K-prime calibration",
        )
    prepared.ak = k_prime


def _calc_cafec_zindex(prepared: _PalmerPrepared, z: np.ndarray, year: int, month: int) -> float:
    """
    Calculate one month's CAFEC (climatically appropriate for existing
    conditions) precipitation and raw Z-index, writing the Z-index into the
    precomputed series.

    The standard PDSI recursion and the scPDSI recursion consume the same Z
    series; only the recurrences downstream of it differ.

    :param prepared: the prepared Palmer inputs
    :param z: the Z-index series to write into, shape (n_years, 12, n_cells)
    :param year: row index into the monthly arrays
    :param month: month index, 0 = January
    :return the CAFEC precipitation value, returned so tests can pin its exact
            term grouping
    :rtype: float
    """
    cafec: float = (
        prepared.alpha[month] * prepared.pet[year, month]
        + prepared.beta[month] * prepared.prdat[year, month]
        + prepared.gamma[month] * prepared.spdat[year, month]
        - prepared.delta[month] * prepared.pldat[year, month]
    )
    z[year, month] = prepared.ak[month] * (prepared.precips[year, month] - cafec)
    return cafec


def _calc_raw_zindex(prepared: _PalmerPrepared) -> np.ndarray:
    """Calculate the K-factor-weighted Z-index series for the entire record."""
    dispatch = _native_cafec_arrays(prepared, "palmer_raw_zindex", prepared.ak)
    if dispatch is not None:
        native, operands = dispatch
        native_z: np.ndarray = native.palmer_raw_zindex(*operands, prepared.ak)
        return native_z

    z = np.full((prepared.n_years, 12, prepared.n_cells), np.nan)
    for year in range(prepared.n_years):
        for month in range(12):
            _calc_cafec_zindex(prepared, z, year, month)
    return z


def _calibration_values(prepared: _PalmerPrepared, values: np.ndarray) -> np.ndarray:
    """Return the flattened inclusive calibration-period portion of an array."""
    first = prepared.calibration_year_initial_idx * 12
    final = (prepared.calibration_year_final_idx + 1) * 12
    return np.asarray(values).reshape(-1)[first:final]


def _rescale_scpdsi_zindex(z_values: np.ndarray, dry_percentile: float, wet_percentile: float) -> np.ndarray:
    """Apply one sign-specific, cumulative scPDSI Z-index rescaling pass."""
    if (
        not np.isfinite(dry_percentile)
        or dry_percentile >= 0.0
        or not np.isfinite(wet_percentile)
        or wet_percentile <= 0.0
    ):
        raise ConvergenceError(
            "scPDSI calibration produced invalid dry/wet percentile anchors",
            algorithm="scPDSI percentile calibration",
        )

    dry_ratio = -4.0 / dry_percentile
    wet_ratio = 4.0 / wet_percentile
    if not np.isfinite(dry_ratio) or not np.isfinite(wet_ratio):
        raise ConvergenceError(
            "scPDSI percentile rescaling produced non-finite ratios",
            algorithm="scPDSI percentile calibration",
        )
    return np.where(z_values < 0.0, z_values * dry_ratio, z_values * wet_ratio)


def _reshape_palmer_input(values: np.ndarray, spatial_time_major: bool) -> tuple[np.ndarray, tuple[int, ...]]:
    """
    Reshape a Palmer input to (years, 12, n_cells).

    A single location (1-D or (years, 12) input) is reshaped exactly as
    before and given a trailing cell axis of length 1, so the recursion has
    one code path for a single location and a spatial block. Three or more
    dimensions are read as a time-major ``(time, *cells)`` block per
    ADR-0009 -- ``compute.prepare_input_shape`` raises for an undeclared
    ambiguous shape -- with its trailing cell dimensions flattened to
    ``n_cells`` and folded onto a (years, 12) axis by
    ``compute.reshape_time_major``, the same helper ``eto.py`` reuses for
    its own spatial block.

    :param values: the input array
    :param spatial_time_major: declares an ambiguous 3+-D block as time-major
    :return: the reshaped array and the original cell_shape (() for a single location)
    """
    values = np.asarray(values)
    if values.ndim <= 2:
        reshaped = utils.reshape_to_2d(values, 12)
        return reshaped.reshape(*reshaped.shape, 1), ()
    block = compute.prepare_input_shape(values, spatial_time_major)
    cell_shape = block.shape[1:]
    n_cells = int(np.prod(cell_shape))
    flat = block.reshape(block.shape[0], n_cells)
    folded = compute.reshape_time_major(flat, compute.Periodicity.monthly)
    return folded, cell_shape


def _reshape_palmer_awc(awc: float | np.ndarray, cell_shape: tuple[int, ...], n_cells: int) -> float | np.ndarray:
    """Flatten a per-cell AWC to (n_cells,); a scalar AWC passes through unchanged."""
    if cell_shape == ():
        return awc
    return np.broadcast_to(np.asarray(awc, dtype=float), cell_shape).reshape(n_cells)


def _trim_time_major(values: np.ndarray, original_length: int) -> np.ndarray:
    """
    Fold a (years, 12, n_cells) recursion output back to (time, n_cells),
    dropping the calendar padding ``_reshape_palmer_input`` may have added.

    The recursion state always carries a cell axis (n_cells == 1 for a single
    location), so this fold is unconditional.

    :param values: a recursion output array, shape (years, 12, n_cells)
    :param original_length: the un-padded time length to trim to
    """
    return values.reshape(-1, values.shape[-1])[:original_length]


def _validate_fitting_params(prepared: _PalmerPrepared, fitting_params: dict[str, Any] | None) -> None:
    """
    Validate the fitting parameters

    :param prepared: the prepared Palmer inputs
    :param fitting_params: dictionary of the fitted parameters
    """
    if fitting_params is None:
        prepared.calibrate = True
        return

    # each coefficient must be a numeric one-dimensional vector with exactly one
    # value per month; anything else (missing, non-numeric, or two-dimensional)
    # leaves the calibration flag set so the coefficients are fitted from data
    names = ("alpha", "beta", "gamma", "delta")
    coefficients: list[np.ndarray] = []
    for name in names:
        supplied = fitting_params.get(name)
        # np.asarray drops a mask and exposes the backing values underneath, so a
        # masked coefficient is missing data, not a number (see _fill_masked_with_nan);
        # reject it like any other malformed set rather than adopt the backing values
        if np.ma.isMaskedArray(supplied) and np.ma.is_masked(supplied):
            break
        try:
            values = np.asarray(supplied, dtype=float)
        except (TypeError, ValueError):
            break
        if values.shape != (12,):
            break
        coefficients.append(values)

    prepared.calibrate = len(coefficients) != len(names)
    if not prepared.calibrate:
        prepared.alpha = coefficients[0]
        prepared.beta = coefficients[1]
        prepared.gamma = coefficients[2]
        prepared.delta = coefficients[3]


def _initialize_prepared(
    precips: np.ndarray,
    pet: np.ndarray,
    awc: float | np.ndarray,
    data_start_year: int,
    calibration_year_initial: int,
    calibration_year_final: int,
    fitting_params: dict[str, Any] | None = None,
    spatial_time_major: bool = False,
) -> _PalmerPrepared:
    """
    Initialize the prepared inputs

    :param precips: time series of monthly precipitation values, in inches,
        or a time-major (time, *cells) spatial block
    :param pet: time series of monthly PET values, in inches, matching precips' shape
    :param awc: available water capacity (soil constant), in inches; a scalar
        or an array broadcastable to the block's cell shape
    :param data_start_year: initial year of the input precipitation and PET datasets,
                            both of which are assumed to start in January of this year
    :param calibration_year_initial: initial year of the calibration period
    :param calibration_year_final: final year of the calibration period
    :param fitting_params: dictionary of the fitted parameters
    :param spatial_time_major: declares an ambiguous 3+-D precips/pet as a
        time-major spatial block per ADR-0009
    :return the initialized prepared inputs
    :rtype: _PalmerPrepared
    """
    # reshape precipitation and PET to (years, 12, n_cells); n_cells == 1 and
    # cell_shape == () for a single location
    precips, cell_shape = _reshape_palmer_input(precips, spatial_time_major)
    pet, _ = _reshape_palmer_input(pet, spatial_time_major)
    n_years = int(precips.shape[0])
    n_cells = int(precips.shape[2])
    awc = _reshape_palmer_awc(awc, cell_shape, n_cells)
    # a calibration period the record does not cover is an error, not clamped
    period = resolve_calibration_period(
        data_start_year, n_years, calibration_year_initial, calibration_year_final, policy="reject"
    )

    # duration factors default to Palmer's fixed national values; the standard PDSI
    # recursion reads them through _palmer_pdi.calculate. scPDSI does not override
    # these fields: it passes its per-location fitted factors straight to
    # _palmer_wells.calculate. ``calibrate`` is settled by _validate_fitting_params,
    # and the CAFEC coefficients, moisture-demand ratio, and Z-index factors are
    # filled by the stage that owns them before anything reads them.
    duration_factors = DurationFactors.from_defaults()
    prepared = _PalmerPrepared(
        precips=precips,
        pet=pet,
        awc=awc,
        awc_bot=_get_awc_bot(awc),
        n_years=n_years,
        n_calb_years=period.n_years,
        calibration_year_initial_idx=period.start_index,
        calibration_year_final_idx=period.end_index,
        calibrate=True,
        n_cells=n_cells,
        cell_shape=cell_shape,
        spdat=np.full((n_years, 12, n_cells), np.nan),
        pldat=np.full((n_years, 12, n_cells), np.nan),
        prdat=np.full((n_years, 12, n_cells), np.nan),
        rdat=np.full((n_years, 12, n_cells), np.nan),
        tldat=np.full((n_years, 12, n_cells), np.nan),
        etdat=np.full((n_years, 12, n_cells), np.nan),
        rodat=np.full((n_years, 12, n_cells), np.nan),
        sssdat=np.full((n_years, 12, n_cells), np.nan),
        ssudat=np.full((n_years, 12, n_cells), np.nan),
        psum=np.zeros((12, n_cells)),
        spsum=np.zeros((12, n_cells)),
        petsum=np.zeros((12, n_cells)),
        plsum=np.zeros((12, n_cells)),
        prsum=np.zeros((12, n_cells)),
        rsum=np.zeros((12, n_cells)),
        tlsum=np.zeros((12, n_cells)),
        etsum=np.zeros((12, n_cells)),
        rosum=np.zeros((12, n_cells)),
        alpha=np.full((12, n_cells), np.nan),
        beta=np.full((12, n_cells), np.nan),
        gamma=np.full((12, n_cells), np.nan),
        delta=np.full((12, n_cells), np.nan),
        trat=np.full((12, n_cells), np.nan),
        ak=np.full((12, n_cells), np.nan),
        wetm=duration_factors.wetm,
        wetb=duration_factors.wetb,
        drym=duration_factors.drym,
        dryb=duration_factors.dryb,
    )

    _validate_fitting_params(prepared, fitting_params)

    return prepared


def _bind_palmer_log(
    index_type: str,
    precips: np.ndarray,
    awc: float | np.ndarray,
    data_start_year: int,
    calibration_year_initial: int,
    calibration_year_final: int,
) -> BoundLogger:
    """Bind the structured context shared by Palmer calculations."""
    return _logger.bind(
        index_type=index_type,
        awc=awc,
        data_start_year=data_start_year,
        calibration_year_initial=calibration_year_initial,
        calibration_year_final=calibration_year_final,
        input_shape=precips.shape,
        input_elements=precips.size,
    )


_DURATION_FACTOR_PARAM_NAMES = ("wetm", "wetb", "drym", "dryb")


def _duration_factor_override(fitting_params: dict[str, Any] | None) -> PdiDurationFactors | None:
    """
    Read the optional duration-factor override from the caller's fitting parameters.

    ``pdsi()`` accepts the same ``wetm``/``wetb``/``drym``/``dryb`` keys scPDSI returns,
    so a caller can run the standard recursion with custom duration factors instead of
    Palmer's fixed national constants. Supplying only some of the four is a caller
    error rather than a silent partial default. Only the standard-PDSI path resolves
    an override: scPDSI's duration factors are always self-calibrated, and it ignores
    these keys.

    :param fitting_params: the caller's fitting parameters, if any
    :return: the validated override, or None when no duration factors were supplied
    :raises ValueError: if only some of the four keys were supplied, or a supplied
        value is not a finite scalar
    :raises ConvergenceError: if the override does not yield contracting ``pdi.f``
        recurrence coefficients, per :meth:`PdiDurationFactors.from_fitted`
    """
    if fitting_params is None:
        return None
    supplied = [name for name in _DURATION_FACTOR_PARAM_NAMES if name in fitting_params]
    if not supplied:
        return None
    missing = [name for name in _DURATION_FACTOR_PARAM_NAMES if name not in fitting_params]
    if missing:
        raise ValueError(
            f"duration-factor override requires all of wetm, wetb, drym, and dryb; missing: {', '.join(missing)}"
        )
    values = []
    for name in _DURATION_FACTOR_PARAM_NAMES:
        supplied = fitting_params[name]
        # np.asarray drops a mask and exposes the backing values underneath, so a
        # masked factor is missing data, not a number (see _fill_masked_with_nan).
        # isMaskedArray first: is_masked reads a bare ``_mask`` attribute off any
        # object and would raise AttributeError on a non-masked one.
        if np.ma.isMaskedArray(supplied) and np.ma.is_masked(supplied):
            raise ValueError(f"duration-factor override {name} must be a finite scalar")
        try:
            value = np.asarray(supplied, dtype=float)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"duration-factor override {name} must be a finite scalar") from error
        if value.ndim != 0 or not np.isfinite(value):
            raise ValueError(f"duration-factor override {name} must be a finite scalar")
        values.append(float(value))
    try:
        return PdiDurationFactors.from_fitted(*values)
    except ConvergenceError as error:
        # the pattern-matching validation names the pdi.f lineage; attribute the
        # failure to this pdsi-only override
        raise ConvergenceError(
            f"invalid duration-factor override for the standard PDSI recursion: {error}",
            algorithm="PDSI duration-factor override",
            underlying_error=error,
        ) from error


def _prepare_palmer_data(
    precips: np.ndarray,
    pet: np.ndarray,
    awc: float | np.ndarray,
    data_start_year: int,
    calibration_year_initial: int,
    calibration_year_final: int,
    fitting_params: dict[str, Any] | None,
    log: BoundLogger,
    spatial_time_major: bool = False,
) -> tuple[_PalmerPrepared, int]:
    """Validate inputs and run the water-balance/CAFEC stages shared by Palmer indices."""
    if np.any(precips < 0.0):
        log.warning("negative_values_clipped", field="precips")
        precips = np.clip(precips, a_min=0.0, a_max=None)

    # for a spatial block, "original length" is the time axis alone, not
    # every cell's worth of it
    original_length = precips.shape[0] if precips.ndim > 2 else precips.size
    prepared = _initialize_prepared(
        precips=precips,
        pet=pet,
        awc=awc,
        data_start_year=data_start_year,
        calibration_year_initial=calibration_year_initial,
        calibration_year_final=calibration_year_final,
        fitting_params=fitting_params,
        spatial_time_major=spatial_time_major,
    )
    # _initialize_prepared can only set Palmer's fixed defaults, and scPDSI
    # bypasses these fields entirely (it passes its fitted factors straight to
    # _palmer_wells.calculate), so a pdsi()-only override is applied by
    # _palmer_calculation once this stage has finished validating its inputs.
    _calc_water_balances(prepared)
    if prepared.calibrate:
        _calc_cafec_coefficients(prepared)
    return prepared, cast("int", original_length)


def _palmer_cafec_params(prepared: _PalmerPrepared) -> dict[str, Any]:
    """
    The alpha/beta/gamma/delta CAFEC parameters, in the caller's shape.

    ``prepared.alpha`` etc. are always 1-D ``(12,)`` when the caller supplied
    a complete, valid set of ``alpha``/``beta``/``gamma``/``delta`` coefficients
    (they are the caller's own arrays, shared across every cell) and otherwise
    ``(12, n_cells)``, which is reshaped to
    ``(12, *cell_shape)`` for a spatial block or squeezed back to ``(12,)``
    for a single location, matching :func:`pdsi`'s pre-existing contract.
    """
    alpha, beta, gamma, delta = prepared.alpha, prepared.beta, prepared.gamma, prepared.delta
    if alpha.ndim == 1:
        return {"alpha": alpha, "beta": beta, "gamma": gamma, "delta": delta}
    if prepared.cell_shape:
        return {
            "alpha": alpha.reshape(12, *prepared.cell_shape),
            "beta": beta.reshape(12, *prepared.cell_shape),
            "gamma": gamma.reshape(12, *prepared.cell_shape),
            "delta": delta.reshape(12, *prepared.cell_shape),
        }
    return {"alpha": alpha[:, 0], "beta": beta[:, 0], "gamma": gamma[:, 0], "delta": delta[:, 0]}


def _pdi_recursion(z: np.ndarray, factors: PdiDurationFactors, n_months: int | None = None) -> _palmer_pdi.PdiResult:
    """The ``pdi.f`` recursion, on the Rust kernel when it can take the Z series.

    The Python path reports invalid shapes and month counts. The Rust kernel does
    not reject infinities, so the dispatch checks the real months before it calls
    the kernel. If it finds an infinity, the Python path raises ConvergenceError.

    ``n_months`` is the count of real months at the start of ``z``: a record that ends
    before December is padded to whole years, and the recursion stops at its last real
    month, as ``pdi.f`` does, so the padding never enters it. The padded months of the
    result are NaN. ``None`` runs every month. A non-integer ``n_months`` raises
    TypeError and an out-of-range value raises ValueError, from either path.
    """
    native = _palmer_native("palmer_pdi", z)
    if native is None or z.ndim != 3 or z.shape[1] != 12:
        return _palmer_pdi.calculate(z, factors, n_months=n_months)
    total_months = z.shape[0] * 12
    real_months = _palmer_pdi._real_months(n_months, total_months)
    flat = z.reshape(total_months, z.shape[-1])
    real = flat[:real_months]
    if np.isinf(real).any():
        return _palmer_pdi.calculate(z, factors, n_months=real_months)
    outputs = list(native.palmer_pdi(real, factors.wetm, factors.wetb, factors.drym, factors.dryb))
    if real_months != total_months:
        # Release each native output before allocating the next padded output.
        for i in range(len(outputs)):
            full = np.empty(flat.shape)
            full[real_months:] = np.nan
            full[:real_months] = outputs[i]
            outputs[i] = full
    pdsi, phdi, pmdi = (values.reshape(z.shape) for values in outputs)
    return _palmer_pdi.PdiResult(pdsi=pdsi, phdi=phdi, pmdi=pmdi)


def _wells_recursion(z_values: np.ndarray, factors: DurationFactors) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The Wells recursion's (PDSI, PHDI, PMDI), on the Rust kernel when it can take the Z series.

    An infinite Z value keeps the Python path, which raises its ConvergenceError; the
    kernel's own abatement failure raises the same error the Python path raises.
    """
    native = _palmer_native("palmer_wells", z_values)
    if native is None or z_values.ndim != 1 or np.any(np.isinf(z_values)):
        result = _palmer_wells.calculate(z_values, factors=factors)
        return result.pdsi, result.phdi, result.pmdi
    with _native_backend.converging(native, "scPDSI Wells recursion"):
        pdsi, phdi, pmdi = native.palmer_wells(
            z_values,
            factors.wetm,
            factors.wetb,
            factors.drym,
            factors.dryb,
            factors.wet_denominator,
            factors.dry_denominator,
            factors.wetc,
            factors.dryc,
            factors.dry_spell_c,
        )
    return pdsi, phdi, pmdi


def _scpdsi_duration_factors(calibration_z: np.ndarray, sign: int) -> tuple[float, float]:
    """One spell side's scPDSI duration factors, on the Rust kernel when it can take them.

    An invalid sign and a record too short to fill the longest rolling window keep
    the Python path, which raises its InvalidArgumentError or InsufficientDataError;
    the kernel's regression failures raise the ConvergenceError the Python path raises.
    """
    native = _palmer_native("scpdsi_duration_factors", calibration_z)
    longest = max(self_calibration.DURATION_FACTOR_WINDOW_LENGTHS)
    if (
        native is None
        or sign not in (self_calibration.WET_SIGN, self_calibration.DRY_SIGN)
        or calibration_z.ndim != 1
        or np.count_nonzero(~np.isnan(calibration_z)) < longest
    ):
        return self_calibration.duration_factors(calibration_z, sign)
    with _native_backend.converging(native, "scPDSI duration-factor least squares"):
        m, b = native.scpdsi_duration_factors(calibration_z, sign)
    return cast("tuple[float, float]", (m, b))


def _record_ends(prepared: _PalmerPrepared, z: np.ndarray, original_length: int) -> np.ndarray:
    """Each cell's record length: its first non-finite Z, else ``original_length``.

    A missing month ends a cell's record. The water balance does not carry NaN
    forward (its ``np.where`` branches drain the soil instead), so nothing from
    that month on is computable. ``pdi.f`` defines no gap rule: it requires
    serially complete input. A cell whose record ends before the calibration
    period does cannot be calibrated and gets length 0: a single location
    raises, a spatial block leaves that cell missing and warns.
    """
    unusable = ~np.isfinite(z.reshape(-1, z.shape[-1])[:original_length])
    ends = np.where(unusable.any(axis=0), unusable.argmax(axis=0), original_length)
    calibration_end = (prepared.calibration_year_final_idx + 1) * 12
    # K is checked directly: an infinite factor can leave some months' Z finite
    # (a calibration period that outruns the record leaves K non-finite through the NaN padding)
    uncalibrated = ~np.isfinite(prepared.ak).all(axis=0) | (ends < min(calibration_end, original_length))
    ends = np.where(uncalibrated, 0, ends)
    no_data = np.isnan(prepared.precips).all(axis=(0, 1))

    if not prepared.cell_shape:
        if uncalibrated[0]:
            # real months only: the calendar padding of a partial last year is NaN too
            missing = (np.isnan(prepared.precips) | np.isnan(prepared.pet)).reshape(-1)[:original_length]
            missing = missing[:calibration_end]
            if missing.any():
                reason = (
                    f"month index {int(missing.argmax())} is missing, and calibration needs complete "
                    f"data from the start of the record through month index {calibration_end - 1}"
                )
            elif calibration_end > original_length:
                reason = (
                    f"the final calibration year is incomplete (the record ends at month index "
                    f"{original_length - 1}); end the calibration period at the last complete year"
                )
            else:
                reason = (
                    "the K factors are not finite (for example, a calendar month with zero "
                    "departure across the calibration period)"
                )
            raise ConvergenceError(f"PDSI calibration failed: {reason}", algorithm="PDSI calibration")
        return ends

    failed = int(np.count_nonzero(uncalibrated & ~no_data))
    truncated = int(np.count_nonzero((ends > 0) & (ends < original_length)))
    if failed or truncated:
        warnings.warn(
            f"pdsi: {failed} cell(s) cannot be calibrated and are all NaN; {truncated} cell(s) "
            "are NaN from their first missing month onward",
            MissingDataWarning,
            # the caller of pdsi()
            stacklevel=5,
        )
    return ends


def _calculate_pdsi_prepared(prepared: _PalmerPrepared, original_length: int) -> _PalmerResult:
    """Complete standard PDSI after the shared Palmer preparation stages."""
    # An uncalibratable cell can divide by zero; _record_ends reports it.
    with np.errstate(divide="ignore", invalid="ignore"):
        _calc_zindex_factors(prepared)
        _calc_kfactors(prepared)
    z = _calc_raw_zindex(prepared)
    factors = PdiDurationFactors.from_fitted(prepared.wetm, prepared.wetb, prepared.drym, prepared.dryb)
    ends = _record_ends(prepared, z, original_length)
    flat_z = z.reshape(-1, z.shape[-1])
    flat_z[np.arange(flat_z.shape[0])[:, None] >= ends] = np.nan

    if np.all(ends == original_length):
        recursion = _pdi_recursion(z, factors, n_months=original_length)
    elif np.any(ends) and _palmer_native("palmer_pdi", z) is None:
        recursion = _palmer_pdi.calculate(z, factors, n_months=int(ends.max()), record_ends=ends)
    else:
        outputs = tuple(np.full(z.shape, np.nan) for _ in range(3))
        # The native kernel takes one record length per call.
        for end in np.unique(ends[ends > 0]):
            cells = ends == end
            n_years = (int(end) + 11) // 12
            part = _pdi_recursion(np.ascontiguousarray(z[:n_years, ..., cells]), factors, n_months=int(end))
            for output, values in zip(outputs, (part.pdsi, part.phdi, part.pmdi), strict=True):
                output[:n_years, ..., cells] = values
        recursion = _palmer_pdi.PdiResult(*outputs)

    pdsi_result = _trim_time_major(recursion.pdsi, original_length)
    phdi = _trim_time_major(recursion.phdi, original_length)
    wplm = _trim_time_major(recursion.pmdi, original_length)
    z = _trim_time_major(z, original_length)
    if prepared.cell_shape:
        pdsi_result = pdsi_result.reshape(original_length, *prepared.cell_shape)
        phdi = phdi.reshape(original_length, *prepared.cell_shape)
        wplm = wplm.reshape(original_length, *prepared.cell_shape)
        z = z.reshape(original_length, *prepared.cell_shape)
    else:
        pdsi_result = pdsi_result[:, 0]
        phdi = phdi[:, 0]
        wplm = wplm[:, 0]
        z = z[:, 0]
    params = _palmer_cafec_params(prepared)
    params.update(wetm=prepared.wetm, wetb=prepared.wetb, drym=prepared.drym, dryb=prepared.dryb)
    return _PalmerResult(pdsi_result, phdi, wplm, z, params)


def _calculate_scpdsi_prepared(prepared: _PalmerPrepared, original_length: int) -> _PalmerResult:
    """Complete self-calibrating PDSI after shared Palmer preparation."""
    _calc_zindex_factors(prepared)
    _calc_scpdsi_k_factors(prepared)
    z = _calc_raw_zindex(prepared)
    z_values = z.reshape(-1)
    calibration_z = _calibration_values(prepared, z_values)
    wetm, wetb = _scpdsi_duration_factors(calibration_z, self_calibration.WET_SIGN)
    drym, dryb = _scpdsi_duration_factors(calibration_z, self_calibration.DRY_SIGN)
    factors = DurationFactors.from_fitted(wetm, wetb, drym, dryb)

    pdsi, phdi, pmdi = _wells_recursion(z_values, factors)
    # a fixed three rescaling passes, not an iteration to a fixed point; reported
    # in the result parameters so callers and tests can pin the count
    rescale_passes = 3
    for _ in range(rescale_passes):
        calibration_pdsi = _calibration_values(prepared, pdsi)
        dry_percentile = self_calibration.nan_safe_percentile(calibration_pdsi, 0.02)
        wet_percentile = self_calibration.nan_safe_percentile(calibration_pdsi, 0.98)
        z_values = _rescale_scpdsi_zindex(z_values, dry_percentile, wet_percentile)
        pdsi, phdi, pmdi = _wells_recursion(z_values, factors)

    params: dict[str, Any] = _palmer_cafec_params(prepared)
    params.update(wetm=wetm, wetb=wetb, drym=drym, dryb=dryb, rescale_passes=rescale_passes)
    return _PalmerResult(
        pdsi[:original_length],
        phdi[:original_length],
        pmdi[:original_length],
        z_values[:original_length],
        params,
    )


def _fill_masked_with_nan(values: np.ndarray) -> np.ndarray:
    """
    Replace a masked array with a plain float array whose masked elements are NaN.

    The reshaper and the recursion call ``np.asarray``, which drops a mask and
    exposes the backing values underneath, so a masked grid cell would be
    computed from -- and publish -- the data the caller marked missing.
    Converting once at the shared calculation entry makes a masked element
    indistinguishable from NaN input everywhere downstream, including the
    per-cell all-missing test.

    :param values: the input array
    :return: the input unchanged, or the masked input's data with NaN under its mask
    """
    if not np.ma.isMaskedArray(values):
        return values
    return np.ma.filled(values.astype(float), np.nan)


def _missing_awc_as_nan(awc: float | np.ndarray) -> float | np.ndarray:
    """
    Replace a masked or negative AWC with NaN; return any other AWC unchanged.

    ``_get_awc_bot`` clamps the lower layer at zero, so a missing code such as
    -9999 would otherwise be computed as a 1-inch soil. A valid AWC comes back as
    the same object because the native dispatch reads its type (``_native_awc``).
    """
    if isinstance(awc, np.ndarray) and np.ma.is_masked(awc):
        awc = _fill_masked_with_nan(awc)
    negative = np.asarray(awc) < 0
    return np.where(negative, np.nan, awc) if negative.any() else awc


def _palmer_calculation(
    index_type: str,
    calculate_prepared: Callable[[_PalmerPrepared, int], _PalmerResult],
    precips: np.ndarray,
    pet: np.ndarray,
    awc: float | np.ndarray,
    data_start_year: int,
    calibration_year_initial: int,
    calibration_year_final: int,
    fitting_params: dict[str, Any] | None,
    spatial_time_major: bool = False,
    use_fitting_duration_factors: bool = False,
) -> _PalmerResult:
    """Run validation, shared setup, logging, and one Palmer calculation."""
    log = _bind_palmer_log(
        index_type,
        precips,
        awc,
        data_start_year,
        calibration_year_initial,
        calibration_year_final,
    )
    log.info("calculation_started")
    t0 = time.perf_counter()

    try:
        # equal element counts are not enough to pair a spatial block: (time, 2, 3)
        # and (time, 3, 2) have the same size but flatten their cells in different
        # spatial order, and a block's time axis is not recoverable from size alone.
        # 1-D and 2-D input stays interchangeable -- (time,) and (years, 12) are the
        # same series folded the same way.
        precips_shape = np.shape(precips)
        pet_shape = np.shape(pet)
        if precips_shape != pet_shape and (precips.size != pet.size or len(precips_shape) > 2 or len(pet_shape) > 2):
            message = "Incompatible precipitation and PET arrays"
            log.error("validation_failed", reason=message)
            raise ValueError(message)

        precips = _fill_masked_with_nan(precips)
        pet = _fill_masked_with_nan(pet)

        if np.any(np.isinf(precips)) or np.any(np.isinf(pet)):
            message = "precipitation and PET arrays cannot contain infinite values"
            log.error("validation_failed", reason=message)
            raise ValueError(message)

        all_missing = np.all(np.isnan(precips))
        if all_missing:
            reshaped, _ = _reshape_palmer_input(precips, spatial_time_major)
            # validation only: an all-missing input has nothing to slice
            resolve_calibration_period(
                data_start_year,
                int(reshaped.shape[0]),
                calibration_year_initial,
                calibration_year_final,
                policy="reject",
            )
            duration_ms = (time.perf_counter() - t0) * 1000.0
            log.info(
                "calculation_completed",
                duration_ms=round(duration_ms, 2),
                result="all_missing",
            )
            return _PalmerResult(precips, precips, precips, precips, None)

        awc = _missing_awc_as_nan(awc)
        prepared, original_length = _prepare_palmer_data(
            precips,
            pet,
            awc,
            data_start_year,
            calibration_year_initial,
            calibration_year_final,
            fitting_params,
            log,
            spatial_time_major=spatial_time_major,
        )
        duration_factors = None
        if use_fitting_duration_factors:
            # resolved inside the try (so a malformed override emits the same
            # calculation_started/calculation_failed lifecycle as other input errors)
            # and after _prepare_palmer_data (so it cannot mask an input error or turn
            # the all-missing return below into a raise), but before the recursion,
            # the only reader of these fields.
            duration_factors = _duration_factor_override(fitting_params)
            if duration_factors is not None:
                prepared.wetm = duration_factors.wetm
                prepared.wetb = duration_factors.wetb
                prepared.drym = duration_factors.drym
                prepared.dryb = duration_factors.dryb
        # a spatial block marks its own cells without an AWC; see _record_ends
        if not prepared.cell_shape and np.isnan(prepared.awc_bot).any():
            raise ConvergenceError(
                "Palmer calibration failed: the AWC is missing (masked, NaN, or negative)",
                algorithm="Palmer calibration",
            )
        result = calculate_prepared(prepared, original_length)
        duration_ms = (time.perf_counter() - t0) * 1000.0
        log.info(
            "calculation_completed",
            duration_ms=round(duration_ms, 2),
            output_elements=result.pdsi.size,
        )
        return result
    except Exception:
        duration_ms = (time.perf_counter() - t0) * 1000.0
        log.error("calculation_failed", duration_ms=round(duration_ms, 2))
        raise


def pdsi(
    precips: np.ndarray,
    pet: np.ndarray,
    awc: float | np.ndarray,
    data_start_year: int,
    calibration_year_initial: int,
    calibration_year_final: int,
    fitting_params: dict[str, Any] | None = None,
    spatial_time_major: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any] | None]:
    """
    Compute the Palmer Drought Severity Index (PDSI),
    Palmer Hydrological Drought Index (PHDI),
    Palmer Modified Drought Index (PMDI), and
    Palmer Z-Index.

    The PDSI and PHDI of the latest months are provisional: while a spell is
    undecided at the end of the record, they can change when later months are
    added. NCEI's product also rewrites some months that are already resolved,
    usually near the end of the record, so its values can differ there
    (ADR-0030).

    Args:
        precips: Time series of monthly precipitation values, in inches, or
            a time-major spatial block with shape ``(time, *cells)`` and three
            or more dimensions, per ADR-0009 and ADR-0011. A block whose first
            cell axis is a calendar period length (12 or 366) is ambiguous
            with a ``(years, periods, *cells)`` array and requires
            ``spatial_time_major=True``.
        pet: Time series of monthly PET values, in inches, matching precips'
            shape.
        awc: Available water capacity (soil constant), in inches. A scalar,
            or an array broadcastable to precips' cell shape for a spatial
            block. A masked, NaN, or negative value means the AWC is missing;
            a value from 0 to 1 acts as 1 inch, the surface layer's capacity.
        data_start_year: Initial year of the input precipitation and PET
            datasets, both of which are assumed to start in January of this
            year.
        calibration_year_initial: Initial year of the calibration period.
        calibration_year_final: Final year of the calibration period.
        fitting_params: Dictionary of the fitted parameters. For a spatial
            block, each coefficient is still (12,), shared across every cell.
            Supplying all four of ``wetm``, ``wetb``, ``drym``, and ``dryb``
            overrides Palmer's fixed national duration factors with those
            scalars (validated against the ``pdi.f`` recurrence terms, narrower
            than scPDSI's factor validation); supplying
            only some of the four raises :class:`ValueError`. An override
            produces PDSI with caller-supplied duration factors, not Palmer's
            (1965) standard index and not scPDSI: the CAFEC
            ``alpha``/``beta``/``gamma``/``delta`` coefficients stay fitted
            from the record unless a complete, valid set is supplied alongside
            (a partial set is discarded and all four are re-fitted), and this
            repository's external validation covers the default-factor runs.
            :func:`scpdsi` returns the four keys in its parameter dictionary
            and ignores them on input; it calibrates them against its own
            K-prime Z series and then rescales that series around the fitted
            factors, so feeding that dictionary back here applies factors
            fitted for that recursion rather than the national defaults.
        spatial_time_major: Declares a three-or-more-dimensional precips/pet
            as a time-major spatial block, per ADR-0009.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any] | None]:
            A five-item tuple containing NumPy arrays of PDSI, PHDI, PMDI, and
            Z-Index values, respectively, and a dictionary containing the
            fitted ``alpha``, ``beta``, ``gamma``, and ``delta`` parameters
            plus the effective ``wetm``, ``wetb``, ``drym``, and ``dryb``
            duration factors (Palmer's defaults unless overridden). Passing
            that dictionary back as ``fitting_params`` reproduces the run; a
            spatial block's returned coefficient arrays are re-fit rather
            than reused, which is numerically equivalent.
            For all-missing input, the parameter dictionary is ``None``. A
            spatial block's outputs keep precips' cell shape, and the
            parameter arrays gain the same trailing shape unless a complete,
            valid set of ``alpha``/``beta``/``gamma``/``delta`` coefficients was
            supplied in ``fitting_params``.

    Raises:
        ValueError: If ``precips`` and ``pet`` have incompatible shapes, if a
            2-D array's second dimension is not 12, if a spatial block's shape
            is ambiguous, if ``awc`` is not broadcastable to a block's cell
            shape, if either data array contains infinite values, or if the
            calibration period is not an inclusive interval
            within the input data years; and, for input that is not all-missing,
            if only some of the ``wetm``/``wetb``/``drym``/``dryb`` override keys
            were supplied or a supplied value is not a finite scalar.
        ConvergenceError: If a supplied duration-factor override does not
            yield contracting recurrence coefficients, or if a single location
            cannot be calibrated: a month is missing before the calibration
            period ends, the AWC is missing, or a K factor is not finite
            (never raised for all-missing input, which returns the NaN arrays
            and ``None`` parameters described above).

    Missing data:
        The first missing precipitation or PET month ends a location's record.
        If it falls after the calibration period, the months before it are
        computed as for a record that ends there, and all four outputs are NaN
        from it onward. A location without an AWC cannot be calibrated. A
        spatial block does not raise for a location that cannot be
        calibrated: that cell is NaN in all four outputs and a
        :class:`~climate_indices.exceptions.MissingDataWarning` gives two
        counts: cells that cannot be calibrated (excluding cells with no
        precipitation at all) and cells cut short after the calibration period.
        The counts are per call, and Python's default warning filter shows a
        repeated message once. A single series cut short does not warn. A
        calibration period that ends in a partial final year cannot be calibrated.
    """

    # _palmer_calculation emits calculation_started, calculation_completed,
    # and calculation_failed lifecycle events for this public entry point.
    return _palmer_calculation(
        "pdsi",
        _calculate_pdsi_prepared,
        precips,
        pet,
        awc,
        data_start_year,
        calibration_year_initial,
        calibration_year_final,
        fitting_params,
        spatial_time_major=spatial_time_major,
        use_fitting_duration_factors=True,
    )


def scpdsi(
    precips: np.ndarray,
    pet: np.ndarray,
    awc: float,
    data_start_year: int,
    calibration_year_initial: int,
    calibration_year_final: int,
    fitting_params: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any] | None]:
    """Compute self-calibrating Palmer drought indices.

    **Experimental.** The self-calibrating path was written with reference to
    GPL-3 source, its licence terms are undetermined, and a later release may
    rewrite it and change its results. See
    https://github.com/monocongo/climate_indices/blob/main/docs/licensing.md#palmer-provenance

    The water balance and CAFEC coefficients are shared with :func:`pdsi`.
    Duration factors, K-prime factors, and percentile scaling are calibrated
    from the requested calibration period, while the resulting factors are
    applied to the full monthly record.

    Args:
        precips: Monthly precipitation values in inches.
        pet: Monthly potential evapotranspiration values in inches.
        awc: Available water capacity in inches. A masked, NaN, or negative
            value means the AWC is missing; a value from 0 to 1 acts as 1 inch,
            the surface layer's capacity.
        data_start_year: First calendar year represented by the inputs, which
            are assumed to begin in January.
        calibration_year_initial: First year of the inclusive calibration
            period.
        calibration_year_final: Final year of the inclusive calibration period.
        fitting_params: Optional CAFEC coefficients to reuse. Valid ``alpha``,
            ``beta``, ``gamma``, and ``delta`` arrays follow :func:`pdsi`'s
            behavior; duration factors are always recalibrated, so the
            ``wetm``/``wetb``/``drym``/``dryb`` override keys :func:`pdsi`
            accepts are ignored here.

    Returns:
        A tuple containing scPDSI, scPHDI, scPMDI, the cumulatively calibrated
        Z-index, and fitted parameters. The parameter dictionary contains
        ``alpha``, ``beta``, ``gamma``, ``delta``, ``wetm``, ``wetb``,
        ``drym``, ``dryb``, and ``rescale_passes`` (the fixed count of Z-index
        rescaling passes). All-missing input returns four same-length
        missing arrays and ``None``.

    Raises:
        ValueError: If precipitation and PET have different numbers of
            elements, if a 2-D array's second dimension is not 12, if either
            contains infinite values, if the calibration period is not an
            inclusive interval within the input data years, or if precips/pet
            is a spatial block (three or more dimensions).
            scPDSI runs the Wells backtracking recursion once per cell plus
            per-location duration-factor fits, so it stays on the
            per-location path -- see ADR-0011 -- while :func:`pdsi` vectorizes
            across a block's cells.
        InsufficientDataError: If the calibration period cannot supply a
            complete duration-factor fitting window.
        ConvergenceError: If the AWC is missing, or if a numerical calibration
            stage produces unusable factors, percentile anchors, or recurrence
            denominators. The duration-factor fit must yield contracting
            recurrence coefficients; a short or climatologically skewed
            calibration period can pull a fitted slope non-positive and trigger
            this (see
            :func:`climate_indices.drought.self_calibration.duration_factors`).
    """
    if np.ndim(precips) > 2 or np.ndim(pet) > 2:
        raise ValueError(
            "scpdsi() does not support a spatial block (three or more dimensions); "
            "self-calibrating PDSI runs per location -- see ADR-0011. Use pdsi() "
            "with spatial_time_major=True for vectorized gridded PDSI."
        )
    return _palmer_calculation(
        "scpdsi",
        _calculate_scpdsi_prepared,
        precips,
        pet,
        awc,
        data_start_year,
        calibration_year_initial,
        calibration_year_final,
        fitting_params,
    )

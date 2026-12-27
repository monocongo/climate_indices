"""Public-contract and regression tests for :func:`palmer.scpdsi`.

``tests/test_palmer_selfcal.py`` checks the core against the papers. These tests check what ``scpdsi()``
adds: the water balance in front of it, PHDI and PMDI, the parameters, errors and warnings.
"""

import inspect
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from climate_indices.drought import _palmer_selfcal, palmer
from climate_indices.drought._palmer_selfcal import SelfCalStatus
from climate_indices.exceptions import ClimateIndicesWarning, ConvergenceError, ShortCalibrationWarning

_FIXTURE_ROOT = Path(__file__).parent / "fixture"
_PALMER_ROOT = _FIXTURE_ROOT / "palmer"
_SNAPSHOT = _FIXTURE_ROOT / "palmer_selfcal" / "scpdsi_snapshot.npz"
_DIFFERENCES = Path(__file__).parents[1] / "docs/research/reference-papers/scpdsi-cleanroom-differences.json"
_OUTPUTS = ("scpdsi", "scphdi", "scpmdi", "sczindex")


def _call(inputs: dict[str, tuple[np.ndarray, np.ndarray, float]], division: str = "0101", fitting_params=None):
    precips, pet, awc = inputs[division]
    return palmer.scpdsi(precips, pet, awc, 1895, 1931, 1990, fitting_params)


def test_public_signature_matches_pdsi_and_is_exported():
    """scpdsi() intentionally omits pdsi()'s spatial_time_major.

    scpdsi() runs its recursion and its duration-factor fits per cell, so it stays on the per-location path
    (ADR-0011) while pdsi() vectorizes across a spatial block's cells --
    including AWC, which pdsi() accepts as a scalar or a per-cell array and
    scpdsi() keeps scalar-only. Every parameter name, position, and default
    must still match exactly; only these two annotations may differ.
    """
    assert "scpdsi" in palmer.__all__
    pdsi_params = inspect.signature(palmer.pdsi).parameters
    scpdsi_params = inspect.signature(palmer.scpdsi).parameters
    assert set(pdsi_params) - set(scpdsi_params) == {"spatial_time_major"}
    shared = [name for name in pdsi_params if name != "spatial_time_major"]
    assert shared == list(scpdsi_params)
    for name in shared:
        pdsi_param = pdsi_params[name]
        scpdsi_param = scpdsi_params[name]
        assert pdsi_param.default == scpdsi_param.default
        assert pdsi_param.kind == scpdsi_param.kind
        if name != "awc":
            assert pdsi_param.annotation == scpdsi_param.annotation


def test_all_missing_input_returns_four_same_length_missing_arrays_and_no_params():
    precips = np.full(13, np.nan)
    pet = np.full(13, np.nan)

    scpdsi, scphdi, scpmdi, sczindex, params = palmer.scpdsi(precips, pet, 5.0, 2000, 2000, 2000)

    for values in (scpdsi, scphdi, scpmdi, sczindex):
        assert values.shape == precips.shape
        assert np.isnan(values).all()
    assert params is None


def test_mismatched_inputs_raise_the_same_error_as_pdsi():
    with pytest.raises(ValueError, match="Incompatible precipitation and PET arrays"):
        palmer.scpdsi(np.ones(60), np.ones(59), 5.0, 2000, 2000, 2004)


@pytest.mark.parametrize("function", [palmer.pdsi, palmer.scpdsi])
def test_mismatched_inputs_raise_before_the_all_missing_fast_path(function):
    with pytest.raises(ValueError, match="Incompatible precipitation and PET arrays"):
        function(np.full(60, np.nan), np.ones(59), 5.0, 2000, 2000, 2004)


@pytest.mark.parametrize(
    ("calibration_year_initial", "calibration_year_final"),
    [(1894, 1990), (1931, 2023), (1990, 1931)],
)
def test_invalid_calibration_period_raises_value_error(
    calibration_year_initial, calibration_year_final, palmer_division_inputs
):
    precips, pet, awc = palmer_division_inputs["0101"]

    with pytest.raises(ValueError, match="calibration period"):
        palmer.scpdsi(
            precips,
            pet,
            awc,
            1895,
            calibration_year_initial,
            calibration_year_final,
        )


@pytest.mark.parametrize(
    ("calibration_year_initial", "calibration_year_final"),
    [(1999, 2000), (2000, 2001), (2000, 1999)],
)
def test_all_missing_input_still_validates_the_calibration_period(calibration_year_initial, calibration_year_final):
    precips = np.full(12, np.nan)
    pet = np.full(12, np.nan)

    with pytest.raises(ValueError, match="calibration period"):
        palmer.scpdsi(
            precips,
            pet,
            5.0,
            2000,
            calibration_year_initial,
            calibration_year_final,
        )


@pytest.mark.parametrize("function", [palmer.pdsi, palmer.scpdsi])
def test_negative_precipitation_is_clipped_even_when_other_values_are_missing(function, palmer_division_inputs):
    precips, pet, awc = palmer_division_inputs["0101"]
    mixed = precips.copy()
    mixed[-2] = -10.0
    mixed[-1] = np.nan
    expected_input = mixed.copy()
    expected_input[-2] = 0.0

    actual = function(mixed, pet, awc, 1895, 1931, 1990)
    expected = function(expected_input, pet, awc, 1895, 1931, 1990)

    for actual_values, expected_values in zip(actual[:4], expected[:4], strict=True):
        np.testing.assert_allclose(actual_values, expected_values, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("function", [palmer.pdsi, palmer.scpdsi])
def test_infinite_inputs_are_rejected(function, palmer_division_inputs):
    # copy: the shared session fixture must not carry the injected infinity forward
    precips, pet, awc = palmer_division_inputs["0101"]
    precips = precips.copy()
    precips[-1] = np.inf

    with pytest.raises(ValueError, match="infinite"):
        function(precips, pet, awc, 1895, 1931, 1990)


@pytest.mark.parametrize("function", [palmer.pdsi, palmer.scpdsi])
def test_data_after_the_calibration_period_never_changes_the_fitted_parameters(function):
    """Issue #544: ``calibration_year_final`` bounds the calibration, not the recursion.

    The reporter doubled every value after 2005 and saw earlier PDSI values change. For
    both functions the fitted parameters must be identical. For ``pdsi()`` the Z-index
    is identical too, and the earlier change this seeded draw produces is the spell still
    open at the last calibration month, which the Palmer recursion backtracks with later
    data by design: one block of months that ends exactly at the boundary. (The
    end-of-record flush rewrites only months still pending, so it cannot move months
    outside that block; see ``docs/algorithm_refs/palmer.md``.)
    ``scpdsi()`` is excluded from
    those two checks because its rescaling anchors are percentiles of the
    calibration-window PDSI, which includes that open spell, so later data can rescale
    earlier months (see ``docs/algorithm_refs/palmer.md``).
    """
    start, final = 1990, 2005
    months = (2010 - start + 1) * 12
    boundary = (final + 1 - start) * 12
    rng = np.random.default_rng(544)
    boundary_changes = 0

    # only a few of these series end with a spell still open at the boundary
    # (series 42 and 43 of this seeded draw), so the count below guards the block check
    for _ in range(45):
        precips = rng.random(months)
        pet = rng.random(months)
        later_precips, later_pet = precips.copy(), pet.copy()
        later_precips[boundary:] *= 2
        later_pet[boundary:] *= 2

        *baseline, baseline_params = function(precips, pet, 50.0, start, start, final)
        *later, later_params = function(later_precips, later_pet, 50.0, start, start, final)

        assert baseline_params.keys() == later_params.keys()
        for key in baseline_params:
            np.testing.assert_array_equal(np.asarray(baseline_params[key]), np.asarray(later_params[key]), err_msg=key)

        if function is not palmer.pdsi:
            continue

        # the Z-index is the last of the four outputs and has no backtracking
        np.testing.assert_array_equal(baseline[3][:boundary], later[3][:boundary])

        for before, after in zip(baseline[:3], later[:3], strict=True):
            changed = np.flatnonzero(before[:boundary] != after[:boundary])
            if changed.size:
                boundary_changes += 1
                assert changed[-1] == boundary - 1
                assert np.all(np.diff(changed) == 1)

    # the seeded draw reaches the backtracked spell, so the guard above is not vacuous
    # (in this draw only PDSI changes before the boundary, so the block assertions run for PDSI
    # alone; PHDI and PMDI are not pinned, see docs/algorithm_refs/palmer.md)
    if function is palmer.pdsi:
        assert boundary_changes > 0


def test_supplied_cafec_coefficients_are_reused_but_duration_factors_are_recalibrated(palmer_division_inputs):
    _, _, _, _, standard_params = _call(palmer_division_inputs)
    assert standard_params is not None
    supplied = dict(standard_params)
    supplied.update(wetm=-99.0, wetb=-99.0, drym=-99.0, dryb=-99.0)

    *_, params = _call(palmer_division_inputs, fitting_params=supplied)

    assert params is not None
    for name in ("alpha", "beta", "gamma", "delta"):
        np.testing.assert_array_equal(params[name], standard_params[name])
    for name in ("wetm", "wetb", "drym", "dryb"):
        assert params[name] == standard_params[name] > 0.0


def test_snapshot_of_the_public_outputs(palmer_division_inputs):
    """The outputs of three divisions, as this implementation first gave them: a regression check, not a validation."""
    with np.load(_SNAPSHOT) as snapshot:
        divisions = sorted({key.split(".")[0] for key in snapshot.files})
        assert len(divisions) == 3
        for division in divisions:
            *outputs, params = _call(palmer_division_inputs, division)
            for name, actual in zip(_OUTPUTS, outputs, strict=True):
                expected = snapshot[f"{division}.{name}"]
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8, err_msg=f"{division} {name}")
            assert params is not None
            factors = [params[name] for name in ("wetm", "wetb", "drym", "dryb")]
            np.testing.assert_allclose(factors, snapshot[f"{division}.scdurfact"], rtol=1e-10)


def test_index_is_the_core_applied_to_the_moisture_departures(palmer_division_inputs):
    """scpdsi() hands the core d = P - P-hat and the five means, and reports one rescaling pass."""
    precips, pet, awc = palmer_division_inputs["0405"]
    scpdsi, scphdi, scpmdi, sczindex, params = _call(palmer_division_inputs, "0405")
    assert params is not None
    assert params["rescale_passes"] == 1

    prepared, _ = palmer._prepare_palmer_data(precips, pet, awc, 1895, 1931, 1990, None, palmer._logger)
    cafec = (
        prepared.alpha * prepared.pet
        + prepared.beta * prepared.prdat
        + prepared.gamma * prepared.spdat
        - prepared.delta * prepared.pldat
    )
    window = slice(36, 96)
    core = _palmer_selfcal.self_calibrated_palmer(
        (prepared.precips - cafec).reshape(-1),
        start_month=1,
        calibration=(432, 1151),
        mean_pet=prepared.pet[window].mean(axis=0)[:, 0],
        mean_recharge=prepared.rdat[window].mean(axis=0)[:, 0],
        mean_runoff=prepared.rodat[window].mean(axis=0)[:, 0],
        mean_precip=prepared.precips[window].mean(axis=0)[:, 0],
        mean_loss=prepared.tldat[window].mean(axis=0)[:, 0],
    )
    np.testing.assert_allclose(sczindex, core.z, rtol=0, atol=1e-9)
    np.testing.assert_allclose(scpdsi, core.x, rtol=0, atol=1e-9)

    # PHDI is the established spell, or the PDSI when there is none
    established = core.x3 != 0.0
    assert 0 < established.sum() < established.size
    np.testing.assert_allclose(scphdi[established], core.x3[established], rtol=0, atol=1e-9)
    np.testing.assert_array_equal(scphdi[~established], scpdsi[~established])
    # PMDI is the spell itself when it is certain, and lies between it and the opposite candidate when it is not
    certain = established & np.isin(core.probability, (0.0, 100.0))
    np.testing.assert_allclose(scpmdi[certain], core.x3[certain], rtol=0, atol=1e-9)
    open_drought = (core.x3 < 0.0) & (core.probability > 0.0) & (core.probability < 100.0)
    assert open_drought.any()
    weight = core.probability[open_drought] / 100.0
    expected = (1.0 - weight) * core.x3[open_drought] + weight * core.x1[open_drought]
    np.testing.assert_allclose(scpmdi[open_drought], expected, rtol=0, atol=1e-9)

    # m and b of the parameters are the core's p and q: p = b / (m + b), q = 1 / (m + b)
    for kind in ("wet", "dry"):
        m, b = params[f"{kind}m"], params[f"{kind}b"]
        assert b / (m + b) == pytest.approx(getattr(core.duration_factors, f"p_{kind}"), rel=1e-9)
        assert 1.0 / (m + b) == pytest.approx(getattr(core.duration_factors, f"q_{kind}"), rel=1e-9)


def test_every_status_flag_raises_warns_or_is_documented():
    for flag in SelfCalStatus:
        if flag in palmer._SELFCAL_FAILURES:
            with pytest.raises(ConvergenceError, match="scPDSI calibration failed"):
                palmer._report_selfcal_status(flag, calibration_years=24)
        elif flag in palmer._SELFCAL_SUBSTITUTIONS or flag is SelfCalStatus.SHORT_CALIBRATION:
            with pytest.warns(ClimateIndicesWarning, match="scpdsi: "):
                palmer._report_selfcal_status(flag, calibration_years=24)
        else:
            assert flag is SelfCalStatus.HAS_GAPS
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                palmer._report_selfcal_status(flag, calibration_years=60)


@pytest.mark.parametrize(
    ("depth", "reason"),
    [
        (lambda values: values * 25.4, "K-prime factor is not positive"),  # millimeters taken for inches
        (np.zeros_like, "no calendar month has a moisture departure"),
    ],
    ids=["departures-too-large", "no-departures"],
)
def test_location_that_cannot_be_calibrated_raises(palmer_division_inputs, depth, reason):
    precips, pet, awc = palmer_division_inputs["0101"]
    precips, pet = depth(precips), depth(pet)
    with pytest.raises(ConvergenceError, match=reason):
        palmer.scpdsi(precips, pet, awc, 1895, 1931, 1990)


def test_missing_month_in_the_calibration_period_raises(palmer_division_inputs):
    precips, pet, awc = palmer_division_inputs["0101"]
    precips = precips.copy()
    precips[600] = np.nan
    with pytest.raises(ConvergenceError, match="missing month"):
        palmer.scpdsi(precips, pet, awc, 1895, 1931, 1990)


def test_months_after_a_later_gap_are_computed(palmer_division_inputs):
    precips, pet, awc = palmer_division_inputs["0101"]
    precips = precips.copy()
    precips[1300:1303] = np.nan
    for values in palmer.scpdsi(precips, pet, awc, 1895, 1931, 1990)[:4]:
        assert np.flatnonzero(np.isnan(values)).tolist() == [1300, 1301, 1302]


def test_short_calibration_period_warns_at_the_caller(palmer_division_inputs):
    """Three years cannot hold the longest intervals of the duration-factor fit; before #1765 this raised."""
    precips, pet, awc = palmer_division_inputs["4406"]
    with pytest.warns(ClimateIndicesWarning, match="too short for the longest") as caught:
        scpdsi = palmer.scpdsi(precips, pet, awc, 1895, 1931, 1933)[0]
    assert np.isfinite(scpdsi).all()
    assert [warning.category for warning in caught] == [ClimateIndicesWarning, ShortCalibrationWarning]
    assert {Path(warning.filename) for warning in caught} == {Path(__file__)}


def test_calibration_period_under_25_years_warns(palmer_division_inputs):
    """Wells et al. (2004) used stations with at least 25 complete years: 24 years warn and 25 do not."""
    precips, pet, awc = palmer_division_inputs["0101"]
    with pytest.warns(ClimateIndicesWarning) as caught:
        palmer.scpdsi(precips, pet, awc, 1895, 1931, 1954)
    (warning,) = caught
    assert isinstance(warning.message, ShortCalibrationWarning)
    assert warning.message.actual_years == 24
    assert warning.message.required_years == 25
    assert Path(warning.filename) == Path(__file__)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        palmer.scpdsi(precips, pet, awc, 1895, 1931, 1955)


@pytest.mark.validation
def test_differences_from_the_previous_arrays_are_the_recorded_ones(palmer_division_dirs, palmer_scpdsi_results):
    """All 344 divisions against ``tests/fixture/palmer/*/sc*.npy``, by the record of #1765.

    Those arrays come from a build of the reference C++ and are a baseline, not the truth. The record says how far
    and why this implementation differs from them; this test keeps the shipped function equal to the measured one.
    """
    assert len(palmer_division_dirs) == 344
    record = json.loads(_DIFFERENCES.read_text())["new_against_baseline"]
    for position, name in enumerate(_OUTPUTS):
        baseline = np.stack([np.load(directory / f"{name}.npy") for directory in palmer_division_dirs])
        actual = np.stack([palmer_scpdsi_results[directory.name][position] for directory in palmer_division_dirs])
        size = np.abs(actual - baseline)
        found = {"median": np.median(size), "p95": np.percentile(size, 95), "max": size.max()}
        for statistic, value in found.items():
            assert value == pytest.approx(record[name][statistic], abs=1e-6), f"{name} {statistic}"

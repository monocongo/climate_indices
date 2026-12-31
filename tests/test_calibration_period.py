"""Tests for Calibration Period resolution (#1214)."""

from __future__ import annotations

import functools
import inspect
import json
import warnings

import dask
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import climate_indices as ci
from climate_indices import _calibration_period, compute, energy, flood, suitability, typed_public_api
from climate_indices._calibration_period import (
    CalibrationPeriod,
    CalibrationPeriodError,
    kernel_calibration,
    resolve_calibration_period,
)
from climate_indices._distributions import beta, gamma
from climate_indices.drought import indices, palmer
from climate_indices.energy import _residual_load, _standardized
from climate_indices.exceptions import (
    CalibrationPeriodClampedWarning,
    ClimateIndicesWarning,
    InputTypeError,
    InsufficientDataError,
    InvalidArgumentError,
    PeriodicityError,
    ShortCalibrationWarning,
)
from climate_indices.flood import _xarray as flood_xarray
from climate_indices.flood._edi import edi as _numpy_edi
from climate_indices.flood._if import flood_index as _numpy_flood_index
from climate_indices.xarray_adapter import INFER_TIME_PARAMETERS, _window_check_kind, xarray_adapter

MONTHLY = compute.Periodicity.monthly
DAILY = compute.Periodicity.daily

# reversed windows against a 1981-2009 record: inside it, straddling its start, straddling
# its end, before it and after it
REVERSED_WINDOWS = [(2005, 2002), (1990, 1970), (2020, 2000), (1975, 1970), (2020, 2010)]


def _record(n_years: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).gamma(2.0, 30.0, size=n_years * 12)


def _short_calibration_warnings(caught: list[warnings.WarningMessage]) -> list[warnings.WarningMessage]:
    return [w for w in caught if issubclass(w.category, ShortCalibrationWarning)]


class TestCoordinateInference:
    @pytest.mark.parametrize("frequency", ["MS", "ME", "D", "h"])
    def test_endpoints_include_partial_calendar_years(self, frequency):
        # xr.date_range maps ME to the legacy M alias on pandas < 2.2
        time = xr.date_range("2000-01-01", "2004-06-15", freq=frequency)
        assert CalibrationPeriod.infer_years(time.values) == (2000, 2004)

    @pytest.mark.parametrize("year_start_month", range(1, 13))
    @pytest.mark.parametrize("day_offset", [-1, 0, 1])
    def test_complete_annual_periods_use_their_start_year(self, year_start_month, day_offset):
        boundary = pd.Timestamp(2004, year_start_month, 1) - pd.Timedelta(days=1)
        last = boundary + pd.Timedelta(days=day_offset)
        time = pd.date_range("2000-01-01", last, freq="D")
        expected_end = 2002 if day_offset < 0 else 2003
        assert CalibrationPeriod.infer_years(time.values, complete_years=True, year_start_month=year_start_month) == (
            2000,
            expected_end,
        )

    def test_no_complete_year_preserves_bounds_for_kernel_validation(self):
        time = pd.date_range("2000-01-01", "2000-02-29", freq="D")
        assert CalibrationPeriod.infer_years(time.values, complete_years=True) == (2000, 1999)
        assert CalibrationPeriod.infer_years(time.values, complete_years=True, year_start_month=7) == (2000, 1998)

    def test_single_timestamp_has_endpoint_years(self):
        time = pd.DatetimeIndex(["2000-02-29"])
        assert CalibrationPeriod.infer_years(time.values) == (2000, 2000)


class TestCalibrationSample:
    def test_thirty_year_boundary_counts_only_non_nan_calibration_samples(self):
        from climate_indices.exceptions import InsufficientDataError

        time = pd.date_range("1980-01-01", "2020-12-01", freq="MS")
        values = np.ones(time.size)
        values[0] = np.nan  # a missing value outside the window does not count
        period = resolve_calibration_period(1980, 41, 1991, 2020, policy="clamp")
        period.validate_non_nan_sample_size(time.values, values)
        values[-1] = np.nan
        with pytest.raises(InsufficientDataError, match="359 non-NaN values") as caught:
            period.validate_non_nan_sample_size(time.values, values)
        assert caught.value.required_count == 360

    @pytest.mark.parametrize("n_years", [5, 30])
    @pytest.mark.parametrize("index", ["eddi", "percentage_of_normal"])
    def test_indices_without_a_fit_skip_the_fitting_preflight(self, index, n_years):
        data = _monthly_precip(1991, n_years)
        data[5] = np.nan
        final_year = 1991 + n_years - 1
        calls = {
            "eddi": (ci.eddi, indices.eddi),
            "percentage_of_normal": (ci.percentage_of_normal, indices.percentage_of_normal),
        }
        xarray_call, numpy_call = calls[index]

        result = xarray_call(data, 1, calibration_year_initial=1991, calibration_year_final=final_year)

        np.testing.assert_array_equal(result.values, numpy_call(data.values, 1, 1991, 1991, final_year, MONTHLY))
        assert np.count_nonzero(np.isfinite(result.values)) == data.size - 1

    def test_spi_keeps_the_fitting_preflight(self):
        from climate_indices.exceptions import InsufficientDataError

        data = _monthly_precip(1991, 30)
        data[5] = np.nan

        with pytest.raises(InsufficientDataError, match="359 non-NaN values") as caught:
            ci.spi(data, 1, GAMMA, calibration_year_initial=1991, calibration_year_final=2020)
        assert caught.value.required_count == 360


class TestClamp:
    def resolve(self, start: int, end: int):
        # a 29-year record, 1981-2009
        return resolve_calibration_period(1981, 29, start, end, policy="clamp")

    def test_exact_fit_is_kept(self):
        period = self.resolve(1981, 2009)
        assert (period.start_year, period.end_year, period.n_years) == (1981, 2009, 29)
        assert (period.start_index, period.end_index) == (0, 28)

    def test_window_inside_record_is_kept(self):
        period = self.resolve(1985, 1995)
        assert (period.start_year, period.end_year, period.n_years) == (1985, 1995, 11)
        assert period.rows == slice(4, 15)

    @pytest.mark.parametrize(
        "window", [(1981, 2010), (1981, 2030), (1970, 2000), (1970, 2030), (2020, 2030), (2010, 2010)]
    )
    def test_window_the_record_does_not_cover_is_clamped_to_the_true_record(self, window):
        # the last data year is 2009, so the record holds 29 years, not 30
        period = self.resolve(*window)
        assert (period.start_year, period.end_year, period.n_years) == (1981, 2009, 29)
        assert period.rows == slice(0, 29)

    def test_window_one_year_past_the_record_keeps_its_start(self):
        # long-standing behaviour: only the phantom year is dropped, not the start
        period = self.resolve(1985, 2010)
        assert (period.start_year, period.end_year, period.n_years) == (1985, 2009, 25)
        assert period.rows == slice(4, 29)

    def test_window_two_years_past_the_record_falls_back_to_the_whole_record(self):
        period = self.resolve(1985, 2011)
        assert (period.start_year, period.end_year) == (1981, 2009)

    @pytest.mark.parametrize("window", REVERSED_WINDOWS)
    def test_reversed_window_raises_wherever_it_lies(self, window):
        # it used to select no rows inside the record and, ending before the record,
        # wrap to some other rows (#1231)
        with pytest.raises(CalibrationPeriodError, match="initial year"):
            self.resolve(*window)

    def test_single_year_window_is_kept(self):
        period = self.resolve(1985, 1985)
        assert (period.n_years, period.rows) == (1, slice(4, 5))


class TestReject:
    def resolve(self, start: int, end: int):
        return resolve_calibration_period(2000, 10, start, end, policy="reject")

    def test_window_the_record_covers_resolves(self):
        period = self.resolve(2000, 2009)
        assert (period.start_year, period.end_year, period.start_index, period.end_index) == (2000, 2009, 0, 9)

    @pytest.mark.parametrize(
        ("window", "argument_name", "message"),
        [
            ((2005, 2002), "calibration_year_initial", "initial year"),
            ((1999, 2005), "calibration_year_initial", "calibration start year"),
            ((2002, 2010), "calibration_year_final", "calibration end year"),
        ],
    )
    def test_window_the_record_does_not_cover_raises(self, window, argument_name, message):
        with pytest.raises(CalibrationPeriodError, match=message) as excinfo:
            self.resolve(*window)
        assert excinfo.value.argument_name == argument_name

    def test_error_keeps_both_contracts(self):
        # EDDI has always raised InvalidArgumentError and Palmer ValueError
        with pytest.raises(CalibrationPeriodError) as excinfo:
            self.resolve(1999, 2005)
        assert isinstance(excinfo.value, InvalidArgumentError)
        assert isinstance(excinfo.value, ValueError)


class TestThroughIndices:
    """The same edge cases through the public entry points."""

    @pytest.mark.parametrize("distribution", [indices.Distribution.gamma, indices.Distribution.pearson])
    @pytest.mark.parametrize("window", [(1981, 2009), (1981, 2010), (1981, 2030), (1970, 2009)])
    def test_spi_short_calibration_warning_counts_the_true_record(self, distribution, window):
        # 29 years of data: a window running past the record used to be widened one
        # year beyond it, and that phantom year hid the short-calibration warning
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            indices.spi(_record(29), 1, distribution, 1981, *window, MONTHLY)
        assert len(_short_calibration_warnings(caught)) == 1

    @pytest.mark.parametrize("distribution", [indices.Distribution.gamma, indices.Distribution.pearson])
    def test_spi_window_one_year_past_the_record_keeps_its_start(self, distribution):
        # the WMO 1981-2010 window on a record ending in 2009 fits 1981-2009, not the
        # whole 1976-2009 record; the phantom 2010 must not change that fit
        values = _record(34)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            past = indices.spi(values, 3, distribution, 1976, 1981, 2010, MONTHLY)
        cut = indices.spi(values, 3, distribution, 1976, 1981, 2009, MONTHLY)
        whole = indices.spi(values, 3, distribution, 1976, 1976, 2009, MONTHLY)
        np.testing.assert_array_equal(past, cut)
        assert not np.array_equal(past, whole, equal_nan=True)
        # 1981-2009 is 29 years
        assert len(_short_calibration_warnings(caught)) == 1

    def test_spi_covering_thirty_year_record_does_not_warn(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            indices.spi(_record(30), 1, indices.Distribution.gamma, 1981, 1981, 2040, MONTHLY)
        assert _short_calibration_warnings(caught) == []

    # a window starting before the record catches a site that slices by raw year
    # offsets, since a negative start index wraps; numpy clips one past the end, so
    # a window that only runs past the record cannot tell
    @pytest.mark.parametrize("distribution", [indices.Distribution.gamma, indices.Distribution.pearson])
    @pytest.mark.parametrize("window", [(1970, 2015), (1981, 2050)])
    def test_spi_window_outside_the_record_equals_the_whole_record(self, distribution, window):
        values = _record(35)
        outside = indices.spi(values, 3, distribution, 1981, *window, MONTHLY)
        whole = indices.spi(values, 3, distribution, 1981, 1981, 2015, MONTHLY)
        np.testing.assert_array_equal(outside, whole)

    @pytest.mark.parametrize("distribution", [indices.Distribution.gamma, indices.Distribution.pearson])
    @pytest.mark.parametrize("window", [(1970, 2015), (1981, 2050)])
    def test_fit_diagnostics_window_outside_the_record_equals_the_whole_record(self, distribution, window):
        values = _record(35)
        outside = indices.fit_diagnostics(values, 3, distribution, 1981, *window, MONTHLY)
        whole = indices.fit_diagnostics(values, 3, distribution, 1981, 1981, 2015, MONTHLY)
        assert outside.n_valid.tolist() == whole.n_valid.tolist()
        np.testing.assert_array_equal(outside.ks_statistic, whole.ks_statistic)

    def test_transform_fitted_gamma_zero_mass_ignores_a_window_before_the_record(self):
        values = _record(35, seed=3)
        values[::7] = 0.0
        alphas, betas = np.full(12, 2.0), np.full(12, 30.0)
        whole = compute.transform_fitted_gamma(values, 1981, 1981, 2015, MONTHLY, alphas=alphas, betas=betas)
        before = compute.transform_fitted_gamma(values, 1981, 1970, 2015, MONTHLY, alphas=alphas, betas=betas)
        np.testing.assert_array_equal(before, whole)

    def test_eddi_rejects_a_window_one_year_past_the_record(self):
        pet = np.full(10 * 12, 100.0)
        with pytest.raises(InvalidArgumentError, match="calibration end year"):
            indices.eddi(pet, 1, 2000, 2000, 2010, MONTHLY)

    @pytest.mark.parametrize("distribution", [indices.Distribution.gamma, indices.Distribution.pearson])
    @pytest.mark.parametrize("window", REVERSED_WINDOWS)
    def test_spi_rejects_a_reversed_window(self, distribution, window):
        # the Pearson to gamma fallback must not swallow it
        values = _record(29)
        with pytest.raises(CalibrationPeriodError, match="initial year"):
            indices.spi(values, 1, distribution, 1981, *window, MONTHLY)

    @pytest.mark.parametrize("distribution", [indices.Distribution.gamma, indices.Distribution.pearson])
    @pytest.mark.parametrize("window", REVERSED_WINDOWS)
    def test_fit_diagnostics_rejects_a_reversed_window(self, distribution, window):
        values = _record(29)
        with pytest.raises(CalibrationPeriodError, match="initial year"):
            indices.fit_diagnostics(values, 1, distribution, 1981, *window, MONTHLY)

    @pytest.mark.parametrize("window", REVERSED_WINDOWS)
    def test_transform_fitted_gamma_rejects_a_reversed_window(self, window):
        values = _record(29, seed=3)
        values[::7] = 0.0
        with pytest.raises(CalibrationPeriodError, match="initial year"):
            compute.transform_fitted_gamma(
                values, 1981, *window, MONTHLY, alphas=np.full(12, 2.0), betas=np.full(12, 30.0)
            )

    @pytest.mark.parametrize("window", REVERSED_WINDOWS)
    def test_spi_rejects_a_reversed_window_with_saved_fitting_parameters(self, window):
        # a complete supplied parameter set skips the transforms' own resolver calls
        values = _record(29, seed=3)
        values[::7] = 0.0
        fitting_params = {
            "alpha": np.full(12, 2.0),
            "beta": np.full(12, 30.0),
            "prob_zero": np.zeros(12),
        }
        with pytest.raises(CalibrationPeriodError, match="initial year"):
            indices.spi(values, 1, indices.Distribution.gamma, 1981, *window, MONTHLY, fitting_params=fitting_params)

    @pytest.mark.parametrize("distribution", [indices.Distribution.gamma, indices.Distribution.pearson])
    @pytest.mark.parametrize("window", REVERSED_WINDOWS)
    def test_spei_rejects_a_reversed_window(self, distribution, window):
        values = _record(29)
        pet = _record(29, seed=1) / 2
        with pytest.raises(CalibrationPeriodError, match="initial year"):
            indices.spei(values, pet, 1, distribution, MONTHLY, 1981, *window)

    @pytest.mark.parametrize("window", REVERSED_WINDOWS)
    def test_eddi_rejects_a_reversed_window(self, window):
        with pytest.raises(CalibrationPeriodError, match="initial year"):
            indices.eddi(np.full(29 * 12, 100.0), 1, 1981, *window, MONTHLY)


class TestPercentageOfNormalWindow:
    """Percentage of normal rejects a window its record does not cover (#1230)."""

    @pytest.mark.parametrize("window", [(2000, 2009), (2003, 2007), (2009, 2009)])
    def test_monthly_window_the_record_covers_resolves(self, window):
        result = indices.percentage_of_normal(_record(10), 1, 2000, *window, MONTHLY)
        assert np.isfinite(result).all()

    @pytest.mark.parametrize(
        "window",
        [
            (1999, 2005),  # starts before the record
            (2005, 2012),  # partly past it: it used to average the years that exist
            (2010, 2012),  # wholly past it: it used to be all-NaN
            (2000, 2012),  # longer than the record
            (2005, 2002),  # reversed: it used to be all-NaN
        ],
    )
    def test_monthly_window_the_record_does_not_cover_raises(self, window):
        values = _record(10)
        with pytest.raises(CalibrationPeriodError):
            indices.percentage_of_normal(values, 1, 2000, *window, MONTHLY)

    @pytest.mark.parametrize("window", [(2005, 2002), (2010, 2012)])
    def test_all_missing_input_still_rejects_an_invalid_window(self, window):
        values = np.ma.masked_all((10, 12))
        with pytest.raises(CalibrationPeriodError):
            indices.percentage_of_normal(values, 1, 2000, *window, MONTHLY)

    def test_a_trailing_partial_year_counts_as_a_record_year(self):
        # 121 months from 2000 reach into 2010
        values = np.random.default_rng(0).gamma(2.0, 30.0, size=121)
        assert np.isfinite(indices.percentage_of_normal(values, 1, 2000, 2000, 2010, MONTHLY)).all()
        with pytest.raises(CalibrationPeriodError):
            indices.percentage_of_normal(values, 1, 2000, 2000, 2011, MONTHLY)

    @pytest.mark.parametrize("window", [(2000, 2002), (2001, 2002)])
    def test_daily_window_the_record_covers_resolves(self, window):
        # 1096 Gregorian days: 2000 (leap), 2001 and 2002
        values = np.random.default_rng(1).gamma(2.0, 3.0, size=1096)
        assert np.isfinite(indices.percentage_of_normal(values, 1, 2000, *window, DAILY)).any()

    @pytest.mark.parametrize("window", [(2000, 2003), (1999, 2001), (2002, 2000), (2003, 2004)])
    def test_daily_window_the_record_does_not_cover_raises(self, window):
        # (2000, 2003) used to pass a check that counted 12 steps per year
        values = np.random.default_rng(1).gamma(2.0, 3.0, size=1096)
        with pytest.raises(CalibrationPeriodError):
            indices.percentage_of_normal(values, 1, 2000, *window, DAILY)


def _clamped_warnings(caught: list[warnings.WarningMessage]) -> list[CalibrationPeriodClampedWarning]:
    return [w.message for w in caught if issubclass(w.category, CalibrationPeriodClampedWarning)]


def _monthly_precip(first_year: int, n_years: int) -> xr.DataArray:
    time = pd.date_range(f"{first_year}-01-01", periods=n_years * 12, freq="MS")
    return xr.DataArray(
        _record(n_years),
        coords={"time": time},
        dims=("time",),
        name="precipitation",
        attrs={"units": "mm/month"},
    )


class TestReportsTheWindowUsed:
    """A clamped window is announced, and the metadata names the years the fit used (#1050)."""

    @pytest.mark.parametrize("distribution", [indices.Distribution.gamma, indices.Distribution.pearson])
    @pytest.mark.parametrize(
        ("data_start", "n_years", "window", "used"),
        [
            (1990, 31, (1981, 2010), (1990, 2020)),  # starts before the record
            (1976, 34, (1981, 2010), (1981, 2009)),  # ends one year past it, keeps its start
            (1990, 31, (1981, 2040), (1990, 2020)),  # neither end covered
        ],
    )
    def test_spi_warns_once_when_the_window_is_clamped(self, distribution, data_start, n_years, window, used):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            indices.spi(_record(n_years), 3, distribution, data_start, *window, MONTHLY)
        (warning,) = _clamped_warnings(caught)
        assert (warning.requested_years, warning.effective_years) == (window, used)
        assert f"{window[0]}-{window[1]}" in str(warning)
        assert f"{used[0]}-{used[1]}" in str(warning)

    def test_a_direct_gamma_fit_warns_in_the_callers_file(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            compute.gamma_parameters(_record(31), 1990, 1981, 2010, MONTHLY)
        (warning,) = [w for w in caught if issubclass(w.category, CalibrationPeriodClampedWarning)]
        assert warning.filename == __file__

    def test_spei_warns_when_the_window_is_clamped(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            indices.spei(_record(31), _record(31, 1) * 0.5, 3, indices.Distribution.gamma, MONTHLY, 1990, 1981, 2010)
        assert len(_clamped_warnings(caught)) == 1

    @pytest.mark.parametrize("distribution", [indices.Distribution.gamma, indices.Distribution.pearson])
    @pytest.mark.parametrize("window", [(1990, 2020), (1995, 2015)])
    def test_spi_is_silent_when_the_record_covers_the_window(self, distribution, window):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            indices.spi(_record(31), 3, distribution, 1990, *window, MONTHLY)
        assert _clamped_warnings(caught) == []

    def test_xarray_spi_attrs_report_the_window_used(self):
        # the #1050 reproduction
        precip = _monthly_precip(1990, 31)
        requested = ci.spi(
            precip,
            scale=6,
            distribution=indices.Distribution.gamma,
            calibration_year_initial=1981,
            calibration_year_final=2010,
        )
        explicit = ci.spi(
            precip,
            scale=6,
            distribution=indices.Distribution.gamma,
            calibration_year_initial=1990,
            calibration_year_final=2020,
        )
        assert (requested.attrs["calibration_year_initial"], requested.attrs["calibration_year_final"]) == (1990, 2020)
        np.testing.assert_array_equal(requested.values, explicit.values)

    def test_xarray_spi_attrs_keep_a_window_the_record_covers(self):
        result = ci.spi(
            _monthly_precip(1990, 31),
            scale=6,
            distribution=indices.Distribution.gamma,
            calibration_year_initial=1995,
            calibration_year_final=2015,
        )
        assert (result.attrs["calibration_year_initial"], result.attrs["calibration_year_final"]) == (1995, 2015)

    def test_xarray_spi_attrs_keep_the_requested_window_for_supplied_parameters(self):
        # a complete parameter set is never fitted, so no record year was used to fit it
        alphas, betas = compute.gamma_parameters(_record(31), 1990, 1990, 2020, MONTHLY)
        result = ci.spi(
            _monthly_precip(1990, 31),
            scale=1,
            distribution=indices.Distribution.gamma,
            calibration_year_initial=1981,
            calibration_year_final=2010,
            fitting_params={"alpha": alphas, "beta": betas, "prob_zero": np.zeros(12)},
        )
        assert (result.attrs["calibration_year_initial"], result.attrs["calibration_year_final"]) == (1981, 2010)

    def test_xarray_spi_attrs_clamp_against_an_explicit_data_start_year(self):
        # the fit reads the record as starting in 1980, so 1981-2010 is covered and not clamped
        result = ci.spi(
            _monthly_precip(1990, 31),
            scale=6,
            distribution=indices.Distribution.gamma,
            data_start_year=1980,
            calibration_year_initial=1981,
            calibration_year_final=2010,
        )
        assert (result.attrs["calibration_year_initial"], result.attrs["calibration_year_final"]) == (1981, 2010)

    @pytest.mark.parametrize("supplied", [False, True], ids=["fitted", "supplied"])
    @pytest.mark.parametrize("chunked", [False, True], ids=["eager", "dask"])
    def test_fit_diagnostics_reports_the_window_used(self, chunked, supplied):
        # the diagnostics are computed on the window's values even when no parameter is fitted
        data = _monthly_precip(1990, 31)
        fitting_params = {"alpha": np.full(12, 2.0), "beta": np.full(12, 30.0), "prob_zero": np.zeros(12)}
        result = ci.fit_diagnostics(
            data.chunk() if chunked else data,
            1,
            indices.Distribution.gamma,
            calibration_year_initial=1981,
            calibration_year_final=2010,
            fitting_params=fitting_params if supplied else None,
        )
        assert int(result["n_valid"][0]) == 31
        for variable in result.values():
            attrs = variable.attrs
            assert (attrs["calibration_year_initial"], attrs["calibration_year_final"]) == (1990, 2020)
            parameters = json.loads(attrs["climate_indices_provenance"])["parameters"]
            assert (parameters["calibration_year_initial"], parameters["calibration_year_final"]) == (1990, 2020)

    @pytest.mark.parametrize(
        ("data_start_year", "requested", "used"),
        [
            pytest.param(None, (1995, 2010), (1995, 2010), id="covered"),
            pytest.param(None, (1995, 2021), (1995, 2020), id="one-year-past"),
            pytest.param(1980, (1981, 2010), (1981, 2010), id="shifted-start"),
            pytest.param(np.int8(1), (1, 32), (1, 31), id="int8-start"),
        ],
    )
    def test_fit_diagnostics_reports_the_years_it_reads(self, data_start_year, requested, used):
        result = ci.fit_diagnostics(
            _monthly_precip(1990, 31),
            1,
            indices.Distribution.gamma,
            data_start_year=data_start_year,
            calibration_year_initial=requested[0],
            calibration_year_final=requested[1],
        )
        assert int(result["n_valid"][0]) == used[1] - used[0] + 1
        attrs = result["alpha"].attrs
        labelled = (attrs["calibration_year_initial"], attrs["calibration_year_final"])
        assert labelled == used
        parameters = json.loads(attrs["climate_indices_provenance"])["parameters"]
        recorded = (parameters["calibration_year_initial"], parameters["calibration_year_final"])
        assert recorded == used

    def test_xarray_sample_size_check_reads_the_window_the_fit_uses(self):
        # 1981-2010 selects only 21 of this record's years, but the fit clamps to all 31 and
        # a single missing month leaves them well above the 30-year minimum
        precip = _monthly_precip(1990, 31)
        precip[100] = np.nan
        result = ci.spi(
            precip,
            scale=6,
            distribution=indices.Distribution.gamma,
            calibration_year_initial=1981,
            calibration_year_final=2010,
        )
        assert result.attrs["calibration_year_initial"] == 1990


def _missing() -> np.ndarray:
    """An all-missing 1981-2009 monthly record."""
    return np.full(29 * 12, np.nan)


GAMMA, PEARSON = indices.Distribution.gamma, indices.Distribution.pearson

# every index that takes a Calibration Period, called on an all-missing record. The fits
# clamp a window the record does not cover; the ranking and Palmer indices reject it.
CLAMPING_INDICES = {
    "spi-gamma": lambda window: indices.spi(_missing(), 1, GAMMA, 1981, *window, MONTHLY),
    "spi-pearson": lambda window: indices.spi(_missing(), 1, PEARSON, 1981, *window, MONTHLY),
    "spei": lambda window: indices.spei(_missing(), _missing(), 1, GAMMA, MONTHLY, 1981, *window),
    "standardized_index": lambda window: indices.standardized_index(_missing(), 1, GAMMA, 1981, *window, MONTHLY),
    "fit_diagnostics": lambda window: indices.fit_diagnostics(_missing(), 1, GAMMA, 1981, *window, MONTHLY),
}
REJECTING_INDICES = {
    "eddi": lambda window: indices.eddi(_missing(), 1, 1981, *window, MONTHLY),
    "percentage_of_normal": lambda window: indices.percentage_of_normal(_missing(), 1, 1981, *window, MONTHLY),
    "pdsi": lambda window: palmer.pdsi(_missing(), _missing(), 5.0, 1981, *window),
    "scpdsi": lambda window: palmer.scpdsi(_missing(), _missing(), 5.0, 1981, *window),
}
ALL_INDICES = CLAMPING_INDICES | REJECTING_INDICES


class TestAllMissingInput:
    """A window is checked before an all-missing input is returned, so it is rejected whatever the values."""

    @pytest.mark.parametrize("window", REVERSED_WINDOWS)
    @pytest.mark.parametrize("call", ALL_INDICES.values(), ids=ALL_INDICES.keys())
    def test_a_reversed_window_raises(self, call, window):
        with pytest.raises(CalibrationPeriodError, match="initial year"):
            call(window)

    @pytest.mark.parametrize("window", [(1970, 2030), (2010, 2012), (1975, 1980)])
    @pytest.mark.parametrize("call", REJECTING_INDICES.values(), ids=REJECTING_INDICES.keys())
    def test_a_window_the_record_does_not_cover_raises_where_the_index_rejects_it(self, call, window):
        with pytest.raises(CalibrationPeriodError):
            call(window)

    @pytest.mark.parametrize("window", [(1970, 2030), (2010, 2012), (1975, 1980)])
    @pytest.mark.parametrize("call", CLAMPING_INDICES.values(), ids=CLAMPING_INDICES.keys())
    def test_a_window_the_record_does_not_cover_still_clamps_where_the_index_clamps_it(self, call, window):
        call(window)

    @pytest.mark.parametrize(
        "name", ["spi-gamma", "spi-pearson", "spei", "standardized_index", "eddi", "percentage_of_normal"]
    )
    def test_a_window_the_record_covers_returns_the_missing_input(self, name):
        result = ALL_INDICES[name]((1981, 2009))
        assert result.shape == (29 * 12,)
        assert np.isnan(result).all()

    @pytest.mark.parametrize(
        "values",
        [
            np.full((29, 12), np.nan),  # folded to (years, periods)
            np.ma.masked_all(29 * 12),  # masked rather than NaN
        ],
        ids=["folded", "masked"],
    )
    @pytest.mark.parametrize("index", ["spi", "eddi", "percentage_of_normal"])
    def test_a_reversed_window_raises_for_a_folded_or_masked_input(self, index, values):
        window = (1990, 1985)
        calls = {
            "spi": lambda: indices.spi(values, 1, GAMMA, 1981, *window, MONTHLY),
            "eddi": lambda: indices.eddi(values, 1, 1981, *window, MONTHLY),
            "percentage_of_normal": lambda: indices.percentage_of_normal(values, 1, 1981, *window, MONTHLY),
        }
        with pytest.raises(CalibrationPeriodError, match="initial year"):
            calls[index]()

    @pytest.mark.parametrize("window", [(1990, 1985), (1970, 2030)])
    def test_a_time_major_block_is_measured_on_its_time_axis(self, window):
        block = np.full((29 * 12, 3, 2), np.nan)
        # a block's first axis is time, not years: its 348 steps are 29 years
        covered = indices.eddi(block, 1, 1981, 1981, 2009, MONTHLY, spatial_time_major=True)
        assert covered.shape == block.shape
        with pytest.raises(CalibrationPeriodError):
            indices.eddi(block, 1, 1981, *window, MONTHLY, spatial_time_major=True)
        with pytest.raises(CalibrationPeriodError, match="initial year"):
            indices.spi(block, 1, GAMMA, 1981, 1990, 1985, MONTHLY, spatial_time_major=True)

    def test_a_trailing_partial_year_counts_as_a_record_year(self):
        # 121 months from 2000 reach into 2010
        partial = np.full(121, np.nan)
        indices.eddi(partial, 1, 2000, 2000, 2010, MONTHLY)
        with pytest.raises(CalibrationPeriodError):
            indices.eddi(partial, 1, 2000, 2000, 2011, MONTHLY)


def _forbid_compute(*_: object, **__: object) -> None:
    raise AssertionError("the Dask graph was evaluated by the call")


def _lazy(data: xr.DataArray) -> xr.DataArray:
    return data.chunk({dim: -1 if dim == "time" else 1 for dim in data.dims})


def _record_grid(end: str, frequency: str, cells: dict[str, int]) -> xr.DataArray:
    """A record from 2000-01-01 to ``end`` over the given cell dimensions."""
    time = pd.date_range("2000-01-01", end, freq=frequency)
    values = np.random.default_rng(0).gamma(2.0, 30.0, size=(time.size, *cells.values()))
    return xr.DataArray(values, coords={"time": time}, dims=("time", *cells), attrs={"units": "mm"})


class TestLazyInputRejectsAtTheCall:
    """An index that rejects an uncovered window does so at the call on Dask input too (#1969)."""

    INDICES = [ci.eddi, ci.percentage_of_normal]
    LAYOUTS = [{}, {"x": 2}, {"lat": 2, "lon": 2}]

    @pytest.mark.parametrize("cells", LAYOUTS, ids=["series", "x", "lat-lon"])
    @pytest.mark.parametrize(
        ("end", "frequency", "arguments"),
        [
            ("2009-12-31", "MS", {"calibration_year_initial": 1990, "calibration_year_final": 2005}),
            ("2009-12-31", "MS", {"calibration_year_initial": 2002, "calibration_year_final": 2010}),
            ("2009-12-31", "MS", {"calibration_year_initial": 2005, "calibration_year_final": 2002}),
            # the kernel numbers the record 1980-1989, so the coordinate's own years do not cover it
            (
                "2009-12-31",
                "MS",
                {"data_start_year": 1980, "calibration_year_initial": 2002, "calibration_year_final": 2005},
            ),
            ("2002-12-31", "D", {"calibration_year_initial": 1999, "calibration_year_final": 2001}),
            ("2002-12-31", "D", {"calibration_year_initial": 2001, "calibration_year_final": 2003}),
        ],
        ids=["before", "past the end", "reversed", "shifted start", "daily before", "daily past the end"],
    )
    @pytest.mark.parametrize("index", INDICES)
    def test_the_error_is_the_eager_one_and_nothing_is_computed(self, index, end, frequency, arguments, cells):
        data = _record_grid(end, frequency, cells)
        chunked = _lazy(data)
        with pytest.raises(CalibrationPeriodError) as eager:
            index(data, 3, **arguments)
        with dask.config.set(scheduler=_forbid_compute), pytest.raises(CalibrationPeriodError) as lazy:
            index(chunked, 3, **arguments)
        assert str(lazy.value) == str(eager.value)
        assert lazy.value.argument_name == eager.value.argument_name

    @pytest.mark.parametrize("index", INDICES)
    def test_positional_years_are_checked(self, index):
        data = _lazy(_record_grid("2009-12-31", "MS", {"x": 2}))
        with pytest.raises(CalibrationPeriodError, match="calibration start year"):
            index(data, 3, 2000, 1990, 2005)

    def test_the_deprecated_percentage_of_normal_keywords_are_checked(self):
        data = _lazy(_record_grid("2009-12-31", "MS", {"x": 2}))
        with pytest.warns(DeprecationWarning), pytest.raises(CalibrationPeriodError, match="calibration start year"):
            ci.percentage_of_normal(data, 3, calibration_start_year=1990, calibration_end_year=2005)

    @pytest.mark.parametrize(
        ("end", "frequency", "arguments", "years"),
        [
            ("2009-12-31", "MS", {}, (2000, 2009)),
            ("2009-12-31", "MS", {"calibration_year_initial": 2002, "calibration_year_final": 2005}, (2002, 2005)),
            # a partial final year counts as a record year. The daily record's 1098 days fill only three
            # 366-day years, and the calendar conversion pads its two days of 2003 to a fourth.
            ("2010-01-31", "MS", {"calibration_year_initial": 2000, "calibration_year_final": 2010}, (2000, 2010)),
            ("2003-01-02", "D", {"calibration_year_initial": 2000, "calibration_year_final": 2003}, (2000, 2003)),
        ],
        ids=["inferred", "inside", "partial final year", "daily partial final year"],
    )
    @pytest.mark.parametrize("index", INDICES)
    def test_a_window_the_record_covers_keeps_its_years_and_values(self, index, end, frequency, arguments, years):
        data = _record_grid(end, frequency, {"lat": 2, "lon": 2})
        with dask.config.set(scheduler=_forbid_compute):
            lazy = index(_lazy(data), 3, **arguments)
        assert lazy.attrs["calibration_year_initial"] == years[0]
        assert lazy.attrs["calibration_year_final"] == years[1]
        np.testing.assert_array_equal(lazy.transpose(*data.dims).values, index(data, 3, **arguments).values)

    @pytest.mark.parametrize("index", INDICES)
    def test_a_grid_without_cells_agrees_with_eager_input(self, index):
        window = {"calibration_year_initial": 1990, "calibration_year_final": 2005}
        # the kernel runs once per cell here, so without a cell nothing rejects the window
        no_cells = _record_grid("2009-12-31", "MS", {"x": 0})
        for data in (no_cells, _lazy(no_cells)):
            assert index(data, 3, **window).compute().shape == (120, 0)
        # a spatial block goes to the kernel whole, even when it is empty
        empty_block = _record_grid("2009-12-31", "MS", {"lat": 0, "lon": 2})
        for data in (empty_block, _lazy(empty_block)):
            with pytest.raises(CalibrationPeriodError, match="calibration start year"):
                index(data, 3, **window)

    @pytest.mark.parametrize("kernel", [indices.eddi, indices.percentage_of_normal])
    def test_an_empty_block_has_no_cells_for_a_per_cell_registration(self, kernel):
        # a bare registration runs the kernel once per cell at any rank, so an empty block never reaches it
        index = xarray_adapter()(kernel)
        empty_block = _record_grid("2009-12-31", "MS", {"lat": 0, "lon": 2})
        for data in (empty_block, _lazy(empty_block)):
            assert index(data, 3, 2000, 1990, 2005, MONTHLY).compute().shape == (120, 0, 2)

    @pytest.mark.parametrize(
        ("arguments", "expected"),
        [
            ((3, 2000, 1990, 2005, "monthly"), PeriodicityError),
            ((0, 2000, 1990, 2005, MONTHLY), InvalidArgumentError),
            ((3, None, 2005, 2002, MONTHLY), CalibrationPeriodError),
            ((3, None, 2002, 2005, MONTHLY), TypeError),
        ],
        ids=["periodicity", "scale before window", "reversed, no start year", "no start year"],
    )
    @pytest.mark.parametrize("kernel", [indices.eddi, indices.percentage_of_normal])
    def test_a_custom_registration_raises_the_eager_error(self, kernel, arguments, expected):
        # a bare registration declares no validators, so the kernel's own argument checks decide
        index = xarray_adapter()(kernel)
        data = _record_grid("2009-12-31", "MS", {"x": 2})
        chunked = _lazy(data)
        with pytest.raises(expected) as eager:
            index(data, *arguments)
        with dask.config.set(scheduler=_forbid_compute), pytest.raises(expected) as lazy:
            index(chunked, *arguments)
        # raises() accepts a subclass, and two of the expected types derive from a third
        assert eager.type is lazy.type is expected
        assert str(lazy.value) == str(eager.value)

    def test_an_empty_series_is_not_a_grid_without_cells(self):
        # the series is still one call to the kernel, which rejects the reversed window
        index = xarray_adapter()(indices.eddi)
        data = _record_grid("2009-12-31", "MS", {}).isel(time=slice(0))
        for empty in (data, data.chunk()):
            with pytest.raises(CalibrationPeriodError, match="initial year"):
                index(empty, 3, 2000, 2005, 2002, MONTHLY)

    def test_a_missing_argument_is_left_to_the_kernel(self):
        index = xarray_adapter()(indices.eddi)
        data = _record_grid("2009-12-31", "MS", {"x": 2})
        lazy = index(_lazy(data), 3)
        with pytest.raises(TypeError, match="missing"):
            lazy.compute()

    def test_a_missing_time_dimension_is_left_to_xarray(self):
        # without inference nothing has checked the dimension; the KeyError of a sizes lookup is not a ValueError
        index = xarray_adapter(infer_params=False)(indices.eddi)
        data = xr.DataArray(np.ones(24), dims=("x",)).chunk()
        with pytest.raises(ValueError) as error:
            index(data, 3, 2000, 2000, 2001, MONTHLY)
        # a dimension read as empty would raise this subclass instead
        assert not isinstance(error.value, CalibrationPeriodError)

    @pytest.mark.filterwarnings("ignore::climate_indices.exceptions.BetaFeatureWarning")
    @pytest.mark.parametrize("name", ["spi", "spei", "spai"])
    def test_a_clamping_index_still_reports_the_clamped_years(self, name):
        data = _lazy(_record_grid("2009-12-31", "MS", {"x": 2}))
        window = {"calibration_year_initial": 1990, "calibration_year_final": 2005}
        calls = {
            "spi": lambda: ci.spi(data, 3, GAMMA, **window),
            "spei": lambda: ci.spei(data, data / 2, 3, GAMMA, **window),
            "spai": lambda: ci.spai(data, 3, PEARSON, **window),
        }
        with dask.config.set(scheduler=_forbid_compute):
            result = calls[name]()
        assert (result.attrs["calibration_year_initial"], result.attrs["calibration_year_final"]) == (2000, 2009)


# every public function that fits a distribution to a Calibration Period, on values in (0, 1)
FITTED = {
    "spi": lambda data, **window: ci.spi(data, 3, GAMMA, **window),
    "spei": lambda data, **window: ci.spei(data, data / 2, 3, GAMMA, **window),
    "spai": lambda data, **window: ci.spai(data, 3, PEARSON, **window),
    "standardized_index": lambda data, **window: ci.standardized_index(data, 3, GAMMA, **window),
    "srli": lambda data, **window: energy.srli(data, 3, **window),
    "srepi": lambda data, **window: energy.srepi(data, 3, **window),
    "standardized_demand_index": lambda data, **window: energy.standardized_demand_index(data, 3, **window),
    "fit_diagnostics": lambda data, **window: ci.fit_diagnostics(data, 3, GAMMA, **window),
    "compare_distributions": lambda data, **window: suitability.compare_distributions(data, 3, index="spi", **window),
}
UNFITTED = {
    "eddi": lambda data, **window: ci.eddi(data, 3, **window),
    "percentage_of_normal": lambda data, **window: ci.percentage_of_normal(data, 3, **window),
}


def _share_grid(end: str, frequency: str, cells: dict[str, int]) -> xr.DataArray:
    data = _record_grid(end, frequency, cells)
    return data / (data.max() + 1.0) if data.size else data


def _window(initial: int, final: int) -> dict[str, int]:
    return {"calibration_year_initial": initial, "calibration_year_final": final}


def _reported_years(result: xr.DataArray | xr.Dataset) -> tuple[int, int]:
    output = next(iter(result.data_vars.values())) if isinstance(result, xr.Dataset) else result
    return int(output.attrs["calibration_year_initial"]), int(output.attrs["calibration_year_final"])


@pytest.mark.filterwarnings("ignore::climate_indices.exceptions.ClimateIndicesWarning")
class TestLazyFittedInputRejectsAtTheCall:
    """An index that fits a distribution rejects a reversed window at the call on Dask input too (#1975)."""

    @staticmethod
    def _assert_same_error(call, data, **window):
        with pytest.raises(CalibrationPeriodError) as eager:
            call(data, **window)
        chunked = _lazy(data)
        with dask.config.set(scheduler=_forbid_compute), pytest.raises(CalibrationPeriodError) as lazy:
            call(chunked, **window)
        assert str(lazy.value) == str(eager.value)
        assert lazy.value.argument_name == eager.value.argument_name

    @pytest.mark.parametrize("cells", [{}, {"x": 2}, {"lat": 2, "lon": 2}], ids=["series", "x", "lat-lon"])
    @pytest.mark.parametrize("window", [(2005, 2002), (2005, 1990), (2020, 2008), (1995, 1990), (2020, 2015)])
    @pytest.mark.parametrize("name", FITTED)
    def test_the_error_is_the_eager_one_and_nothing_is_computed(self, name, window, cells):
        self._assert_same_error(FITTED[name], _share_grid("2009-12-31", "MS", cells), **_window(*window))

    @pytest.mark.parametrize("name", FITTED)
    def test_daily_input(self, name):
        self._assert_same_error(FITTED[name], _share_grid("2003-01-02", "D", {"x": 2}), **_window(2002, 2001))

    def test_hourly_input(self):
        def call(data, **window):
            return ci.standardized_index(data, 3, indices.Distribution.empirical, **window)

        self._assert_same_error(call, _share_grid("2001-12-31 23:00", "h", {}), **_window(2001, 2000))

    @pytest.mark.parametrize("window", [(2005, 2002), (2020, 2008)])
    @pytest.mark.parametrize("name", FITTED)
    def test_a_series_with_missing_values(self, name, window):
        # the window comes before the 30-year sample check that an in-memory series with NaNs gets
        data = _share_grid("2009-12-31", "MS", {})
        data[5] = np.nan
        self._assert_same_error(FITTED[name], data, **_window(*window))

    def test_a_daily_series_with_missing_values(self):
        data = _share_grid("2003-01-02", "D", {})
        data[5] = np.nan
        self._assert_same_error(FITTED["spi"], data, **_window(2002, 2001))

    def test_supplied_parameters_do_not_bypass_the_check(self):
        parameters = {name: np.full(12, 0.5) for name in ("alpha", "beta", "prob_zero")}

        def call(data, **window):
            return ci.spi(data, 3, GAMMA, fitting_params=parameters, **window)

        self._assert_same_error(call, _share_grid("2009-12-31", "MS", {"x": 2}), **_window(2005, 2002))

    def test_incomplete_spai_parameters_do_not_hide_the_window(self):
        def call(data, **window):
            return ci.spai(data, 3, PEARSON, fitting_params={}, **window)

        data = _share_grid("2009-12-31", "MS", {"x": 2})
        for values in (data, data * np.nan):
            self._assert_same_error(call, values, **_window(2005, 2002))

    @pytest.mark.parametrize("cells", [{}, {"x": 2}], ids=["series", "x"])
    @pytest.mark.parametrize(
        "call",
        [
            lambda data, **window: ci.spi(data, 732, GAMMA, **window),
            lambda data, **window: ci.fit_diagnostics(data, 732, GAMMA, **window),
            lambda data, **window: suitability.compare_distributions(data, 732, index="spi", **window),
        ],
        ids=["spi", "fit_diagnostics", "compare_distributions"],
    )
    def test_the_record_is_measured_after_the_calendar_conversion(self, call, cells):
        # the 731 days become 732 steps, so this scale fits the record and only the window is wrong
        data = _share_grid("2001-12-31", "D", cells)
        assert data.sizes["time"] == 731
        data[5] = np.nan
        self._assert_same_error(call, data, **_window(2001, 2000))

    @pytest.mark.parametrize(
        ("kernel", "distribution", "end", "frequency", "argument"),
        [
            (indices.spi, GAMMA, "2001-12-31 23:00", "h", "periodicity"),
            (indices.spi, indices.Distribution.empirical, "2001-12-31 23:00", "h", "periodicity"),
            (indices.standardized_index, GAMMA, "2001-12-31 23:00", "h", None),
            (indices.spi, indices.Distribution.beta, "2009-12-31", "MS", "distribution"),
            (indices.standardized_index, indices.Distribution.gev, "2009-12-31", "MS", "distribution"),
        ],
        ids=["spi hourly", "spi hourly empirical", "standardized_index hourly gamma", "spi beta", "standardized gev"],
    )
    def test_a_custom_registration_raises_the_eager_error(self, kernel, distribution, end, frequency, argument):
        # without declared validators, the kernel's own checks run first: periodicity, scale, distribution, window
        index = xarray_adapter(inferred_parameters=INFER_TIME_PARAMETERS)(kernel)
        data = _share_grid(end, frequency, {"x": 2})
        chunked = _lazy(data)
        window = _window(2001, 2000)
        with pytest.raises(InvalidArgumentError) as eager:
            index(data, 3, distribution, **window)
        with dask.config.set(scheduler=_forbid_compute), pytest.raises(InvalidArgumentError) as lazy:
            index(chunked, 3, distribution, **window)
        assert not isinstance(eager.value, CalibrationPeriodError)
        assert (type(lazy.value), str(lazy.value)) == (type(eager.value), str(eager.value))
        assert lazy.value.argument_name == eager.value.argument_name
        if argument is not None:
            assert lazy.value.argument_name == argument

    @pytest.mark.parametrize(
        ("kernel", "distribution", "option"),
        [
            (indices.spi, GAMMA, {"output_scale": "bad"}),
            (indices.spi, GAMMA, {"zero_handling": "bad"}),
            (indices.spei, GAMMA, {"output_scale": "bad"}),
            (indices._spai, PEARSON, {"output_scale": "bad"}),
            (indices.standardized_index, GAMMA, {"pool_window_days": 1}),
            (indices.standardized_index, GAMMA, {"aggregation": "bad"}),
            (indices.standardized_index, indices.Distribution.empirical, {"fitting_params": {"alpha": 1.0}}),
        ],
    )
    def test_a_custom_registration_reports_a_bad_option_first(self, kernel, distribution, option):
        index = xarray_adapter(inferred_parameters=INFER_TIME_PARAMETERS)(kernel)
        data = _share_grid("2009-12-31", "MS", {"x": 2})
        inputs = (data, data / 2) if kernel is indices.spei else (data,)
        chunked = [_lazy(values) for values in inputs]
        window = _window(2005, 2002)
        with pytest.raises((InvalidArgumentError, ValueError)) as eager:
            index(*inputs, 3, distribution, **option, **window)
        with dask.config.set(scheduler=_forbid_compute), pytest.raises((InvalidArgumentError, ValueError)) as lazy:
            index(*chunked, 3, distribution, **option, **window)
        assert not isinstance(eager.value, CalibrationPeriodError)
        assert (type(lazy.value), str(lazy.value)) == (type(eager.value), str(eager.value))

    def test_a_custom_registration_checks_pooling_against_the_scale(self):
        index = xarray_adapter(inferred_parameters=INFER_TIME_PARAMETERS)(indices.standardized_index)
        data = _share_grid("2001-12-31 23:00", "h", {"x": 1})
        chunked = _lazy(data)
        arguments = {"distribution": indices.Distribution.empirical, "pool_window_days": 1, **_window(2001, 2000)}
        # a scale of 72 hours holds out more days around 29 February than one day of pooling can replace
        with pytest.raises(InvalidArgumentError) as eager:
            index(data, 72, **arguments)
        with dask.config.set(scheduler=_forbid_compute), pytest.raises(InvalidArgumentError) as lazy:
            index(chunked, 72, **arguments)
        assert lazy.value.argument_name == eager.value.argument_name == "pool_window_days"
        assert str(lazy.value) == str(eager.value)

    def test_a_custom_registration_reports_a_short_record_first(self):
        # without a declared timescale parameter, only the kernel checks the record's length
        index = xarray_adapter(inferred_parameters=INFER_TIME_PARAMETERS)(indices.spi)
        data = _share_grid("2000-12-31", "MS", {"x": 2})
        chunked = _lazy(data)
        window = _window(2001, 2000)
        with pytest.raises(InsufficientDataError) as eager:
            index(data, 24, GAMMA, **window)
        with dask.config.set(scheduler=_forbid_compute), pytest.raises(InsufficientDataError) as lazy:
            index(chunked, 24, GAMMA, **window)
        assert str(lazy.value) == str(eager.value)

    @pytest.mark.parametrize("window", [(2005, 2002), (2002, 2005)], ids=["reversed", "valid"])
    @pytest.mark.parametrize("cells", [{}, {"x": 2}], ids=["series", "x"])
    def test_a_missing_input_is_left_to_the_kernel(self, cells, window):
        index = xarray_adapter(inferred_parameters=INFER_TIME_PARAMETERS)(indices.spei)
        data = _share_grid("2009-12-31", "MS", cells)
        data[5] = np.nan  # an in-memory series with NaNs also has its 30-year sample checked
        window = _window(*window)

        def run(grid):
            return index(grid, scale=3, distribution=GAMMA, **window).compute()

        for grid in (data, _lazy(data)):
            with pytest.raises(TypeError, match="pet_mm"):
                run(grid)

    @pytest.mark.parametrize("window", [(2005, 2002), (2002, 2005)], ids=["reversed", "valid"])
    @pytest.mark.parametrize(
        ("scale", "distribution", "argument"),
        [(3, indices.Distribution.beta, "distribution"), (3, "gamma", "distribution"), (0, "gamma", "scale")],
        ids=["beta", "a string", "a string and a bad scale"],
    )
    def test_diagnostics_report_a_bad_argument_first(self, scale, distribution, argument, window):
        data = _share_grid("2009-12-31", "MS", {"x": 2})
        chunked = _lazy(data)
        arguments = _window(*window)
        with pytest.raises(InvalidArgumentError) as eager:
            ci.fit_diagnostics(data, scale, distribution, **arguments)
        with dask.config.set(scheduler=_forbid_compute), pytest.raises(InvalidArgumentError) as lazy:
            ci.fit_diagnostics(chunked, scale, distribution, **arguments)
        assert lazy.value.argument_name == eager.value.argument_name == argument
        assert str(lazy.value) == str(eager.value)

    def test_a_lazy_secondary_input_is_enough(self):
        data = _share_grid("2009-12-31", "MS", {"x": 2})
        chunked = _lazy(data)
        for call in (
            lambda pet: ci.spei(data, pet, 3, GAMMA, **_window(2005, 2002)),
            lambda pet: suitability.compare_distributions(data, 3, index="spei", pet_mm=pet, **_window(2005, 2002)),
        ):
            with (
                dask.config.set(scheduler=_forbid_compute),
                pytest.raises(CalibrationPeriodError, match="initial year"),
            ):
                call(chunked)

    @pytest.mark.parametrize(
        "name", [name for name in FITTED if name not in ("fit_diagnostics", "compare_distributions")]
    )
    def test_a_grid_without_cells_agrees_with_eager_input(self, name):
        # the kernel runs once per cell here, so without a cell nothing rejects the window
        data = _share_grid("2009-12-31", "MS", {"x": 0})
        for grid in (data, _lazy(data)):
            assert FITTED[name](grid, **_window(2005, 2002)).compute().sizes["x"] == 0

    def test_diagnostics_without_cells_agree_with_eager_input(self):
        # no window makes this call succeed, so the reversed one must not change its error
        data = _share_grid("2009-12-31", "MS", {"x": 0})
        window = _window(2005, 2002)

        def run(grid):
            return ci.fit_diagnostics(grid, 3, GAMMA, **window).compute()

        for grid in (data, _lazy(data)):
            with pytest.raises(ValueError, match="size 0 inputs"):
                run(grid)


@pytest.mark.filterwarnings("ignore::climate_indices.exceptions.ClimateIndicesWarning")
class TestLabelsMatchTheKernel:
    """An output is labelled with the years its kernel resolves, on eager and Dask input (#1050, #1975)."""

    @staticmethod
    def _record_resolved_years(monkeypatch) -> set[tuple[int, int]]:
        resolved: set[tuple[int, int]] = set()

        def recording(*args, **kwargs):
            period = resolve_calibration_period(*args, **kwargs)
            resolved.add((period.start_year, period.end_year))
            return period

        # the kernels' modules, not the adapter's: its own resolutions are what is being tested
        for module in (_calibration_period, compute, indices, suitability, gamma, beta):
            monkeypatch.setattr(module, "resolve_calibration_period", recording)
        return resolved

    @pytest.mark.parametrize(("end", "frequency"), [("2009-12-31", "MS"), ("2010-01-31", "MS"), ("2004-01-02", "D")])
    @pytest.mark.parametrize("window", ["inferred", "inside", "one past the end", "before"])
    @pytest.mark.parametrize("name", [*FITTED, *UNFITTED])
    def test_labels_are_the_resolved_years(self, monkeypatch, name, window, end, frequency):
        if name in UNFITTED and window in ("one past the end", "before"):
            pytest.skip("a window the record does not cover is an error here")
        data = _share_grid(end, frequency, {"x": 2})
        last = int(data.time.dt.year[-1])
        arguments = {
            "inferred": {},
            "inside": _window(2001, last - 1),
            "one past the end": _window(2001, last + 1),
            "before": _window(1990, last - 1),
        }[window]
        call = {**FITTED, **UNFITTED}[name]
        resolved = self._record_resolved_years(monkeypatch)
        eager = call(data, **arguments)
        assert resolved == {_reported_years(eager)}
        with dask.config.set(scheduler=_forbid_compute):
            lazy = call(_lazy(data), **arguments)
        assert _reported_years(lazy) == _reported_years(eager)
        # the years above came from the eager run and the call; the blocks resolve their own when they run
        resolved.clear()
        with dask.config.set(scheduler="synchronous"):
            lazy.compute()
        assert resolved == {_reported_years(lazy)}


@pytest.mark.parametrize(
    "kernel",
    [
        wrapped.__wrapped__
        for module in (typed_public_api, _standardized, _residual_load, flood_xarray)
        for name, wrapped in vars(module).items()
        if name.startswith("_wrapped_") and "calibration_year_initial" in inspect.signature(wrapped).parameters
    ],
    ids=lambda kernel: kernel.__name__,
)
def test_every_shipped_kernel_with_a_calibration_period_has_a_window_check(kernel):
    # a new index that states no policy would label Dask output with a reversed window again
    assert _window_check_kind(kernel) is not None


class TestCustomKernelsStateNoPolicy:
    """A kernel registered by a caller keeps its labels and its errors (ADR-0012, #1975)."""

    REGISTRATION = {
        "calculation_metadata_keys": ["calibration_year_initial", "calibration_year_final"],
        "inferred_parameters": INFER_TIME_PARAMETERS,
    }

    def test_a_reversed_window_is_the_kernels_own_business(self):
        @xarray_adapter(**self.REGISTRATION)
        def southern_season(
            values, scale, data_start_year, calibration_year_initial, calibration_year_final, periodicity
        ):
            return values * scale

        data = _record_grid("2009-12-31", "MS", {"x": 2})
        for grid in (data, _lazy(data)):
            result = southern_season(grid, 2, **_window(2005, 2002))
            assert _reported_years(result) == (2005, 2002)
            np.testing.assert_array_equal(result.transpose(*data.dims).values, data.values * 2)

    def test_a_series_with_missing_values_keeps_the_sample_error(self):
        @xarray_adapter(**self.REGISTRATION)
        def southern_season(
            values, scale, data_start_year, calibration_year_initial, calibration_year_final, periodicity
        ):
            return values * scale

        data = _record_grid("2009-12-31", "MS", {})
        data[5] = np.nan
        window = _window(2005, 2002)
        with pytest.raises(InsufficientDataError, match="contains no data points"):
            southern_season(data, 2, **window)

    def test_a_wrapper_that_supplies_an_argument_keeps_the_sample_error(self):
        @functools.wraps(indices.spi)
        def gamma_spi(values, scale, **kwargs):
            return indices.spi(values, scale, GAMMA, **kwargs)

        # the copied signature makes ``distribution`` look missing, but the call is complete
        index = xarray_adapter(**self.REGISTRATION)(gamma_spi)
        data = _record_grid("2009-12-31", "MS", {})
        data[5] = np.nan
        window = _window(2002, 2005)
        with pytest.raises(InsufficientDataError, match="Insufficient non-NaN data"):
            index(data, 3, **window)

    def test_a_wrapped_library_kernel_raises_when_it_runs(self):
        @functools.wraps(indices.spi)
        def wrapped(*args, **kwargs):
            return indices.spi(*args, **kwargs)

        assert kernel_calibration(indices.spi).policy == "clamp"
        assert kernel_calibration(wrapped) is None
        index = xarray_adapter(**self.REGISTRATION)(wrapped)
        data = _record_grid("2009-12-31", "MS", {"x": 2})
        lazy = index(_lazy(data), 3, GAMMA, **_window(2005, 2002))
        with pytest.raises(CalibrationPeriodError, match="initial year"):
            lazy.compute()


class TestLazyFloodInputRejectsAtTheCall:
    """Flood indices reject an invalid Calibration Period at the call on Dask input too (#1976)."""

    LAYOUTS = [{}, {"x": 2}, {"lat": 2, "lon": 2}]

    @pytest.mark.parametrize("cells", LAYOUTS, ids=["series", "x", "lat-lon"])
    @pytest.mark.parametrize(
        "arguments",
        [
            {"calibration_year_initial": 1990, "calibration_year_final": 2008},
            {"calibration_year_initial": 2005, "calibration_year_final": 2015},
            {"calibration_year_initial": 2008, "calibration_year_final": 2002},
            {"calibration_year_initial": 2005, "calibration_year_final": 2005},
            {"data_start_year": 1980, "calibration_year_initial": 2002, "calibration_year_final": 2005},
        ],
        ids=["before", "past the end", "reversed", "one year", "shifted start"],
    )
    @pytest.mark.parametrize(
        ("index", "extra"),
        [
            pytest.param(flood.edi, {}, id="edi"),
            pytest.param(flood.flood_index, {"year_start_month": 1}, id="flood_index-jan"),
            pytest.param(flood.flood_index, {"year_start_month": 7}, id="flood_index-jul"),
        ],
    )
    def test_the_error_is_the_eager_one_and_nothing_is_computed(self, index, extra, arguments, cells):
        data = _record_grid("2009-12-31", "D", cells)
        chunked = _lazy(data)
        with pytest.raises(InvalidArgumentError) as eager:
            index(data, **extra, **arguments)
        with dask.config.set(scheduler=_forbid_compute), pytest.raises(InvalidArgumentError) as lazy:
            index(chunked, **extra, **arguments)
        assert str(lazy.value) == str(eager.value)
        assert lazy.value.argument_name == eager.value.argument_name

    def test_june_30_record_with_year_start_month_7(self):
        data = _record_grid("2009-06-30", "D", {"x": 2})
        chunked = _lazy(data)

        # flood_index(year_start_month=7) rejects 2002-2009 because the 2009 period is incomplete
        with pytest.raises(InvalidArgumentError) as eager:
            flood.flood_index(data, year_start_month=7, calibration_year_initial=2002, calibration_year_final=2009)
        with dask.config.set(scheduler=_forbid_compute), pytest.raises(InvalidArgumentError) as lazy:
            flood.flood_index(chunked, year_start_month=7, calibration_year_initial=2002, calibration_year_final=2009)
        assert str(lazy.value) == str(eager.value)
        assert lazy.value.argument_name == eager.value.argument_name

        # 2002-2008 is complete for year_start_month=7 and still computes
        with dask.config.set(scheduler=_forbid_compute):
            lazy_if = flood.flood_index(
                chunked, year_start_month=7, calibration_year_initial=2002, calibration_year_final=2008
            )
        assert (lazy_if.attrs["calibration_year_initial"], lazy_if.attrs["calibration_year_final"]) == (2002, 2008)
        eager_if = flood.flood_index(
            data, year_start_month=7, calibration_year_initial=2002, calibration_year_final=2008
        )
        np.testing.assert_allclose(lazy_if.values, eager_if.values, equal_nan=True)

        # edi() pads the partial final year to 366 days, so 2002-2009 is accepted and still computes
        with dask.config.set(scheduler=_forbid_compute):
            lazy_edi = flood.edi(chunked, calibration_year_initial=2002, calibration_year_final=2009)
        assert (lazy_edi.attrs["calibration_year_initial"], lazy_edi.attrs["calibration_year_final"]) == (2002, 2009)
        eager_edi = flood.edi(data, calibration_year_initial=2002, calibration_year_final=2009)
        np.testing.assert_allclose(lazy_edi.values, eager_edi.values, equal_nan=True)

    @pytest.mark.parametrize(
        ("index", "extra", "arguments", "years"),
        [
            pytest.param(flood.edi, {}, {}, (2000, 2009), id="edi-inferred"),
            pytest.param(
                flood.edi,
                {},
                {"calibration_year_initial": 2002, "calibration_year_final": 2005},
                (2002, 2005),
                id="edi-inside",
            ),
            pytest.param(flood.flood_index, {"year_start_month": 1}, {}, (2001, 2009), id="flood_index-jan-inferred"),
            pytest.param(flood.flood_index, {"year_start_month": 7}, {}, (2001, 2008), id="flood_index-jul-inferred"),
            pytest.param(
                flood.flood_index,
                {"year_start_month": 7},
                {"calibration_year_initial": 2002, "calibration_year_final": 2005},
                (2002, 2005),
                id="flood_index-jul-inside",
            ),
        ],
    )
    def test_a_window_the_record_covers_keeps_its_years_and_values(self, index, extra, arguments, years):
        data = _record_grid("2009-12-31", "D", {"lat": 2, "lon": 2})
        with dask.config.set(scheduler=_forbid_compute):
            lazy = index(_lazy(data), **extra, **arguments)
        assert lazy.attrs["calibration_year_initial"] == years[0]
        assert lazy.attrs["calibration_year_final"] == years[1]
        np.testing.assert_allclose(
            lazy.transpose(*data.dims).values, index(data, **extra, **arguments).values, equal_nan=True
        )

    @pytest.mark.parametrize(
        ("index", "extra"),
        [
            pytest.param(flood.edi, {}, id="edi"),
            pytest.param(flood.flood_index, {"year_start_month": 1}, id="flood_index"),
        ],
    )
    def test_a_grid_without_cells_agrees_with_eager_input(self, index, extra):
        window = {"calibration_year_initial": 1990, "calibration_year_final": 2005}
        no_cells = _record_grid("2009-12-31", "D", {"x": 0})
        for data in (no_cells, _lazy(no_cells)):
            assert index(data, **extra, **window).compute().shape == (no_cells.sizes["time"], 0)
        empty_block = _record_grid("2009-12-31", "D", {"lat": 0, "lon": 2})
        for data in (empty_block, _lazy(empty_block)):
            with pytest.raises(InvalidArgumentError, match="Calibration Period"):
                index(data, **extra, **window)

    @pytest.mark.parametrize(
        ("kernel", "args", "kwargs"),
        [
            pytest.param(_numpy_edi, (2000, 1990, 2005), {"duration": 0}, id="edi-duration-before-window"),
            pytest.param(_numpy_edi, (2000, 2000.5, 2005), {}, id="edi-non-integer-year"),
            pytest.param(_numpy_flood_index, (2000, 1990, 2005), {"year_start_month": 0}, id="if-month-before-window"),
            pytest.param(_numpy_flood_index, (2000, 2000.5, 2005), {"year_start_month": 1}, id="if-non-integer-year"),
        ],
    )
    def test_a_custom_registration_raises_the_eager_error(self, kernel, args, kwargs):
        index = xarray_adapter()(kernel)
        data = _record_grid("2009-12-31", "D", {"x": 2})
        chunked = _lazy(data)
        with pytest.raises(InvalidArgumentError) as eager:
            index(data, *args, **kwargs)
        with dask.config.set(scheduler=_forbid_compute), pytest.raises(InvalidArgumentError) as lazy:
            index(chunked, *args, **kwargs)
        assert str(lazy.value) == str(eager.value)
        assert lazy.value.argument_name == eager.value.argument_name

    @pytest.mark.parametrize("kernel", [_numpy_edi, _numpy_flood_index], ids=["edi", "flood_index"])
    def test_a_missing_argument_is_left_to_the_kernel(self, kernel):
        index = xarray_adapter()(kernel)
        data = _record_grid("2009-12-31", "D", {"x": 2})
        lazy = index(_lazy(data), 2000)
        with pytest.raises(TypeError, match="missing"):
            lazy.compute()

    @pytest.mark.parametrize(
        ("index", "extra"),
        [
            pytest.param(flood.edi, {}, id="edi"),
            pytest.param(flood.flood_index, {"year_start_month": 7}, id="flood_index-jul"),
        ],
    )
    def test_spatial_first_dask_layout_rejects_at_the_call(self, index, extra):
        data = _record_grid("2009-12-31", "D", {"lat": 2, "lon": 2}).transpose("lat", "lon", "time")
        chunked = _lazy(data)
        window = {"calibration_year_initial": 1990, "calibration_year_final": 2008}
        with pytest.raises(InvalidArgumentError) as eager:
            index(data, **extra, **window)
        with dask.config.set(scheduler=_forbid_compute), pytest.raises(InvalidArgumentError) as lazy:
            index(chunked, **extra, **window)
        assert str(lazy.value) == str(eager.value)
        assert lazy.value.argument_name == eager.value.argument_name

    @pytest.mark.parametrize(
        ("index", "extra"),
        [
            pytest.param(flood.edi, {}, id="edi"),
            pytest.param(flood.flood_index, {"year_start_month": 1}, id="flood_index"),
        ],
    )
    def test_invalid_pe_values_and_invalid_window_raises_window_error_on_dask(self, index, extra):
        data = _record_grid("2009-12-31", "D", {"x": 2}) * -1.0
        chunked = _lazy(data)
        window = {"calibration_year_initial": 1990, "calibration_year_final": 2005}
        with pytest.raises(InvalidArgumentError, match="non-negative"):
            index(data, **extra, **window)
        with (
            dask.config.set(scheduler=_forbid_compute),
            pytest.raises(InvalidArgumentError, match="Calibration Period"),
        ):
            index(chunked, **extra, **window)

    @pytest.mark.parametrize(
        ("kernel", "args", "kwargs"),
        [
            pytest.param(_numpy_edi, (2000, 1990, 2005), {}, id="edi"),
            pytest.param(_numpy_flood_index, (2000, 1990, 2005), {"year_start_month": 1}, id="flood_index"),
        ],
    )
    def test_an_empty_block_has_no_cells_for_a_per_cell_registration(self, kernel, args, kwargs):
        index = xarray_adapter()(kernel)
        empty_block = _record_grid("2009-12-31", "D", {"lat": 0, "lon": 2})
        for data in (empty_block, _lazy(empty_block)):
            assert index(data, *args, **kwargs).compute().shape == (empty_block.sizes["time"], 0, 2)

    def test_additional_input_name_does_not_skip_lazy_validation(self):
        index = xarray_adapter(additional_input_names=["duration"])(_numpy_edi)
        data = _record_grid("2009-12-31", "D", {"x": 2})
        chunked = _lazy(data)
        with pytest.raises(InvalidArgumentError) as eager:
            index(data, 2000, 1999, 2001, duration=365)
        with dask.config.set(scheduler=_forbid_compute), pytest.raises(InvalidArgumentError) as lazy:
            index(chunked, 2000, 1999, 2001, duration=365)
        assert str(lazy.value) == str(eager.value)
        assert lazy.value.argument_name == eager.value.argument_name

    @pytest.mark.parametrize(
        ("kernel", "kwargs"),
        [
            pytest.param(_numpy_edi, {}, id="edi"),
            pytest.param(_numpy_flood_index, {"year_start_month": 1}, id="flood_index"),
        ],
    )
    @pytest.mark.parametrize(
        "values",
        [
            pytest.param(pd.date_range("2000-01-01", "2009-12-31", freq="D").values, id="datetime64"),
            pytest.param(np.full(3653, "wet"), id="string"),
        ],
    )
    def test_bare_registration_checks_non_numeric_dtype_before_window_on_dask(self, kernel, kwargs, values):
        index = xarray_adapter()(kernel)
        times = pd.date_range("2000-01-01", "2009-12-31", freq="D")
        data = xr.DataArray(values, dims=("time",), coords={"time": times})
        chunked = _lazy(data)
        with pytest.raises(InputTypeError) as eager:
            index(data, 2000, 1990, 2005, **kwargs)
        with dask.config.set(scheduler=_forbid_compute), pytest.raises(InputTypeError) as lazy:
            index(chunked, 2000, 1990, 2005, **kwargs)
        assert str(lazy.value) == str(eager.value)

    def test_invalid_duration_object_or_oversized_int_raises_invalid_argument_error(self):
        class _BrokenStr:
            def __str__(self) -> str:
                raise RuntimeError("boom")

        class _BrokenInt(int):
            def __str__(self) -> str:
                raise RuntimeError("boom")

        data = _record_grid("2009-12-31", "D", {"x": 2})
        chunked = _lazy(data)
        for bad_duration in (-(10**5000), _BrokenStr(), _BrokenInt(0)):
            with pytest.raises(InvalidArgumentError, match="duration must be a positive integer"):
                flood.edi(data, duration=bad_duration)  # type: ignore[arg-type]
            with (
                dask.config.set(scheduler=_forbid_compute),
                pytest.raises(InvalidArgumentError, match="duration must be a positive integer"),
            ):
                flood.edi(chunked, duration=bad_duration)  # type: ignore[arg-type]
        with pytest.raises(InvalidArgumentError) as complex_err:
            flood.edi(chunked, duration=1 + 2j)  # type: ignore[arg-type]
        assert complex_err.value.argument_value == "(1+2j)"


class TestNarrowIntegerYears:
    """Years in a narrow NumPy integer type give the result that Python integers give.

    A row index in the caller's type overflows once it is multiplied by the months or days
    in a year, and then selects the wrong calibration rows.
    """

    @pytest.mark.parametrize("policy", ["clamp", "reject"])
    @pytest.mark.parametrize(
        ("width", "years"),
        [
            pytest.param(np.int16, (1895, 126, 1991, 2020), id="int16"),
            pytest.param(np.int8, (100, 31, 100, 127), id="int8-record-ends-past-the-type"),
            pytest.param(np.uint8, (1, 300, 1, 40), id="uint8-record-longer-than-the-type"),
        ],
    )
    def test_the_period_holds_python_integers(self, width, years, policy):
        start, n_years, initial, final = years
        period = resolve_calibration_period(width(start), n_years, width(initial), width(final), policy=policy)
        assert period == resolve_calibration_period(start, n_years, initial, final, policy=policy)
        assert {type(period.start_year), type(period.end_year), type(period.start_index)} == {int}

    def test_an_uncovered_window_is_clamped_or_rejected(self):
        """The record's last year, 130, does not fit the caller's type."""
        years = (np.int8(100), 31, np.int8(90), np.int8(120))
        period = resolve_calibration_period(*years, policy="clamp")
        assert (period.start_year, period.end_year, period.start_index) == (100, 130, 0)
        with pytest.raises(
            CalibrationPeriodError, match=r"calibration start year \(90\) is before data start year \(100\)"
        ):
            resolve_calibration_period(*years, policy="reject")

    @pytest.mark.parametrize(
        ("width", "periodicity", "n_years", "years"),
        [
            pytest.param(np.int16, DAILY, 126, (1895, 1991, 2020), id="daily-int16"),
            pytest.param(np.int8, MONTHLY, 31, (1, 1, 31), id="monthly-int8"),
        ],
    )
    def test_percentage_of_normal_averages_the_same_rows(self, width, periodicity, n_years, years):
        values = np.random.default_rng(0).gamma(2.0, 30.0, size=n_years * periodicity.period_length)
        narrow = indices.percentage_of_normal(values, 1, *(width(year) for year in years), periodicity)
        np.testing.assert_array_equal(narrow, indices.percentage_of_normal(values, 1, *years, periodicity))

    def test_percentage_of_normal_averages_the_same_rows_for_zero_dimensional_years(self):
        years = (1895, 1991, 2020)
        values = np.random.default_rng(0).gamma(2.0, 30.0, size=126 * DAILY.period_length)
        # the form that a scalar NetCDF variable's ``.values`` has
        narrow = indices.percentage_of_normal(values, 1, *(np.array(year, dtype=np.int16) for year in years), DAILY)
        np.testing.assert_array_equal(narrow, indices.percentage_of_normal(values, 1, *years, DAILY))

    def test_scpdsi_calibrates_on_the_same_rows(self):
        precips, pet = _record(31) / 25.4, _record(31, seed=1) / 25.4
        narrow = palmer.scpdsi(precips, pet, 5.0, *(np.int8(year) for year in (1, 1, 31)))
        plain = palmer.scpdsi(precips, pet, 5.0, 1, 1, 31)
        np.testing.assert_equal(narrow, plain)

    def test_xarray_labels_a_record_longer_than_the_type(self):
        time = pd.date_range("1800-01-01", periods=200 * 12, freq="MS")
        precips = xr.DataArray(_record(200), coords={"time": time}, dims="time", attrs={"units": "mm"})
        result = ci.spi(
            precips,
            1,
            indices.Distribution.gamma,
            data_start_year=np.int8(1),
            calibration_year_initial=1,
            calibration_year_final=100,
        )
        assert (result.attrs["calibration_year_initial"], result.attrs["calibration_year_final"]) == (1, 100)


class TestCountsTheMassOverClampedYears:
    """Supplied shapes without a boundary mass warn that the mass, not a fit, used other years (#1980)."""

    SHAPES = {"alpha": np.full(12, 2.0), "beta": np.full(12, 3.0)}
    MASSES = {"prob_zero": np.zeros(12), "prob_one": np.zeros(12)}

    def _library_warnings(self, distribution, fitting_params, window=(1981, 2010), kind="numpy"):
        # 1990-2009 is shorter than the recommended 30 years, so a fit would add a ShortCalibrationWarning
        values = np.random.default_rng(0).uniform(0.1, 0.9, 20 * 12)
        if kind != "numpy":
            time = pd.date_range("1990-01-01", periods=values.size, freq="MS")
            values = xr.DataArray(values, coords={"time": time}, dims=("time",), attrs={"units": "1"})
        if kind == "dask":
            values = values.chunk()
        with warnings.catch_warnings(record=True) as caught, dask.config.set(scheduler="synchronous"):
            warnings.simplefilter("always")
            np.asarray(ci.standardized_index(values, 1, distribution, 1990, *window, MONTHLY, fitting_params))
        return [w.message for w in caught if issubclass(w.category, ClimateIndicesWarning)]

    @pytest.mark.parametrize("kind", ["numpy", "eager", "dask"])
    @pytest.mark.parametrize(
        ("distribution", "masses", "counted"),
        [
            pytest.param(indices.Distribution.gamma, (), "the zero mass was counted over", id="gamma"),
            pytest.param(indices.Distribution.beta, (), "each missing boundary mass was counted over", id="beta"),
            pytest.param(
                indices.Distribution.beta,
                ("prob_zero",),
                "each missing boundary mass was counted over",
                id="beta-prob-zero",
            ),
            pytest.param(
                indices.Distribution.beta,
                ("prob_one",),
                "each missing boundary mass was counted over",
                id="beta-prob-one",
            ),
        ],
    )
    def test_warns_once_that_the_mass_used_other_years(self, distribution, masses, counted, kind):
        fitting_params = self.SHAPES | {name: self.MASSES[name] for name in masses}
        (warning,) = self._library_warnings(distribution, fitting_params, kind=kind)
        assert isinstance(warning, CalibrationPeriodClampedWarning)
        assert (warning.requested_years, warning.effective_years) == ((1981, 2010), (1990, 2009))
        assert str(warning) == (
            f"Calibration period 1981-2010 is not covered by the record, so {counted} 1990-2009 instead."
        )

    @pytest.mark.parametrize("kind", ["numpy", "eager", "dask"])
    @pytest.mark.parametrize(
        ("distribution", "masses"),
        [(indices.Distribution.gamma, ("prob_zero",)), (indices.Distribution.beta, ("prob_zero", "prob_one"))],
    )
    def test_is_silent_for_a_complete_set(self, distribution, masses, kind):
        fitting_params = self.SHAPES | {name: self.MASSES[name] for name in masses}
        assert self._library_warnings(distribution, fitting_params, kind=kind) == []

    @pytest.mark.parametrize("distribution", [indices.Distribution.gamma, indices.Distribution.beta])
    @pytest.mark.parametrize(
        ("window", "used"),
        [
            ((1981, 2009), (1990, 2009)),  # only the start is not covered
            ((1995, 2010), (1995, 2009)),  # ends one year past the record, keeps its start
            ((1995, 2015), (1990, 2009)),  # ends further past it, so the whole record is used
        ],
    )
    def test_names_the_years_the_mass_was_counted_over(self, distribution, window, used):
        (warning,) = self._library_warnings(distribution, self.SHAPES, window=window)
        assert (warning.requested_years, warning.effective_years) == (window, used)

    @pytest.mark.parametrize("window", [(1990, 2009), (1995, 2005)])
    @pytest.mark.parametrize("distribution", [indices.Distribution.gamma, indices.Distribution.beta])
    def test_is_silent_when_the_record_covers_the_window(self, distribution, window):
        assert self._library_warnings(distribution, self.SHAPES, window=window) == []

    @pytest.mark.parametrize("distribution", [indices.Distribution.gamma, indices.Distribution.beta])
    def test_is_silent_when_fit_warnings_are_suppressed(self, distribution):
        with compute._fit_warnings_suppressed():
            assert self._library_warnings(distribution, self.SHAPES) == []

    @pytest.mark.parametrize("distribution", [indices.Distribution.gamma, indices.Distribution.beta])
    def test_a_fit_still_warns_once_and_says_so(self, distribution):
        caught = self._library_warnings(distribution, None)
        (warning,) = [w for w in caught if isinstance(w, CalibrationPeriodClampedWarning)]
        assert "so the fit used 1990-2009 instead." in str(warning)

"""Hand-calculated period summaries for generic run-theory events, and their gridded counterparts."""

import datetime as dt
from collections.abc import Callable, Iterator
from dataclasses import fields

import dask
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climate_indices import energy, flood, runs
from climate_indices.exceptions import DataShapeError, InputTypeError, InvalidArgumentError
from tests import conftest


def test_period_summaries_assign_complete_events_to_onset_period() -> None:
    values = [-2, 0, -3, -4, 0, -2, np.nan, 0, -3, 0, np.nan, np.nan]
    periods = [2020, 2020, 2020, 2021, 2021, 2021, 2021, 2022, 2022, 2022, 2023, 2023]

    result = runs.summarize_runs(values, periods=periods, max_gap=1)

    np.testing.assert_array_equal(result.events.start_index, [0, 8])
    np.testing.assert_array_equal(result.events.end_index, [5, 8])
    np.testing.assert_array_equal(result.period, [2020, 2021, 2022, 2023])
    np.testing.assert_array_equal(result.count, [1, 0, 1, 0])
    np.testing.assert_array_equal(result.total_duration, [6, 0, 1, 0])
    np.testing.assert_array_equal(result.valid_count, [3, 3, 3, 0])
    # These integer deviations are exact in float64.
    np.testing.assert_allclose(result.max_magnitude, [7, 0, 2, 0], rtol=0, atol=0)
    np.testing.assert_allclose(result.frequency, [1 / 3, 0, 1 / 3, np.nan], rtol=0, atol=0)


@pytest.mark.parametrize("values", [[], [np.nan], np.ma.masked_array([0, 0], mask=True)])
def test_no_observations_have_zero_counts_and_undefined_frequency(values: np.ndarray) -> None:
    result = runs.summarize_runs(values)
    assert len(result.events) == 0
    np.testing.assert_array_equal(result.period, [0])
    np.testing.assert_array_equal(result.count, [0])
    np.testing.assert_array_equal(result.total_duration, [0])
    np.testing.assert_array_equal(result.max_magnitude, [0.0])
    np.testing.assert_array_equal(result.valid_count, [0])
    assert np.isnan(result.frequency[0])
    assert result.period.dtype == np.int64


def test_infinite_values_are_frequency_observations() -> None:
    result = runs.summarize_runs([np.inf, -2, np.nan, 0])
    np.testing.assert_array_equal(result.valid_count, [3])
    np.testing.assert_array_equal(result.frequency, [1 / 3])


@pytest.mark.parametrize("min_duration, count, duration, maximum", [(1, 2, 2, 3), (2, 0, 0, 0)])
def test_summaries_use_retained_events_and_all_observed_steps(
    min_duration: int, count: int, duration: int, maximum: int
) -> None:
    result = runs.summarize_runs([-2, 0, -4, np.nan], min_duration=min_duration)
    np.testing.assert_array_equal(result.count, [count])
    np.testing.assert_array_equal(result.total_duration, [duration])
    np.testing.assert_array_equal(result.max_magnitude, [maximum])
    np.testing.assert_array_equal(result.valid_count, [3])
    np.testing.assert_array_equal(result.frequency, [count / 3])
    for array in (result.count, result.total_duration, result.valid_count):
        assert array.dtype == np.int64
    assert result.max_magnitude.dtype == np.float64
    assert result.frequency.dtype == np.float64


@pytest.mark.parametrize(
    "periods",
    [
        np.array([2, 2, 1]),
        np.array(["b", "b", "a"]),
        np.array([b"b", b"b", b"a"]),
        np.array(["2021-01", "2021-01", "2020-01"], dtype="datetime64[M]"),
        np.array([2, 2, 1], dtype="timedelta64[D]"),
        np.ma.array([2, 2, 1], mask=False),
    ],
)
def test_period_labels_keep_dtype_and_sort_unique_groups(periods: np.ndarray) -> None:
    result = runs.summarize_runs([-2, 0, -3], periods=periods)
    np.testing.assert_array_equal(result.period, np.sort(np.unique(periods)))
    assert result.period.dtype == periods.dtype
    np.testing.assert_array_equal(result.count, [1, 1])
    np.testing.assert_array_equal(result.max_magnitude, [2.0, 1.0])
    np.testing.assert_array_equal(result.frequency, [1.0, 0.5])


def test_repeated_period_labels_form_one_group_without_splitting_runs() -> None:
    result = runs.summarize_runs([-2, -3, -4], periods=[2, 1, 2])
    np.testing.assert_array_equal(result.events.duration, [3])
    np.testing.assert_array_equal(result.count, [0, 1])
    np.testing.assert_array_equal(result.total_duration, [0, 3])
    np.testing.assert_array_equal(result.valid_count, [1, 2])


@pytest.mark.parametrize("periods", [[], np.ma.array([], dtype=np.float64)])
def test_explicit_empty_periods_produce_empty_summary_arrays(periods: np.ndarray) -> None:
    result = runs.summarize_runs([], periods=periods)
    for array in (result.period, result.count, result.total_duration, result.max_magnitude, result.frequency):
        assert array.size == 0


def test_masked_values_are_not_frequency_observations() -> None:
    values = np.ma.array([-2, -100, 0, np.nan], mask=[False, True, False, False])
    result = runs.summarize_runs(values, max_gap=4)
    np.testing.assert_array_equal(result.valid_count, [2])
    np.testing.assert_array_equal(result.count, [1])
    np.testing.assert_array_equal(result.frequency, [0.5])


@pytest.mark.parametrize("values", [1, [[-2, -3]]])
def test_summary_rejects_non_series_inputs(values: np.ndarray) -> None:
    with pytest.raises(DataShapeError, match="one-dimensional"):
        runs.summarize_runs(values)


@pytest.mark.parametrize("periods", [2020, [2020], [[2020, 2021]]])
def test_period_shape_must_match_values(periods: np.ndarray) -> None:
    with pytest.raises(DataShapeError, match="periods"):
        runs.summarize_runs([-2, -3], periods=periods)


@pytest.mark.parametrize(
    "periods",
    [
        [np.nan, 1],
        [np.inf, 1],
        np.array(["NaT", "2000"], dtype="datetime64[Y]"),
        np.array(["NaT", "1"], dtype="timedelta64[D]"),
        np.ma.array([0, 1], mask=[False, True]),
    ],
)
def test_period_labels_cannot_be_missing_or_infinite(periods: np.ndarray) -> None:
    with pytest.raises(InvalidArgumentError, match="periods"):
        runs.summarize_runs([-2, -3], periods=periods)


def test_mixed_string_and_nan_labels_are_an_ordinary_nan_label() -> None:
    # NumPy turns the NaN into the text "nan" before summarize_runs sees it.
    result = runs.summarize_runs([-2, -3], periods=np.array(["2020", np.nan]))

    assert result.period.tolist() == ["2020", "nan"]


@pytest.mark.parametrize("periods", [[1j, 2j], np.array([None, 1], dtype=object)])
def test_period_labels_reject_unsupported_dtypes(periods: np.ndarray) -> None:
    with pytest.raises(InputTypeError, match="periods"):
        runs.summarize_runs([-2, -3], periods=periods)


# Nine days with the year changing after the fourth. Every finite value and threshold
# is a multiple of 0.5, so the deviation sums are exact in float64.
_GRID_DATES = pd.date_range("2000-12-28", periods=9, freq="D")
_GRID_SERIES = {
    # the first run starts in 2000 and has most of its magnitude in 2001
    "crosses_year": [0.0, 0.0, 2.0, 1.5, 4.0, 3.5, 0.0, 2.5, 0.0],
    # one-step gaps that only max_gap closes, and a value equal to the threshold
    "gaps": [3.0, 0.5, 2.0, 0.0, 0.0, 1.5, 1.0, 5.0, 2.0],
    # no valid step in 2001, so that year's frequency is undefined
    "missing_year": [2.0, 3.0, np.nan, 1.5, np.nan, np.nan, np.nan, np.nan, np.nan],
    "no_events": [0.0, 1.0, 0.5, -2.0, 0.0, 1.0, 0.0, -3.0, 0.5],
    # an infinite step: an observation for energy, a separator for flood
    "infinite": [2.0, 2.0, np.inf, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    # events only at a negative threshold, so their flood peaks are negative
    "negative_peaks": [-2.5, -1.5, -4.0, -4.0, -4.0, -2.0, -4.0, -4.0, -4.0],
}


def _run_grid(sign: float, lazy: bool) -> xr.DataArray:
    """Stack the series into a (time, site) grid, negated for runs below a threshold."""
    values = sign * np.array(list(_GRID_SERIES.values())).T
    grid = xr.DataArray(values, dims=("time", "site"), coords={"time": _GRID_DATES, "site": list(_GRID_SERIES)})
    return grid.chunk({"time": -1, "site": 1}) if lazy else grid


@pytest.fixture(params=["python", "rust"])
def check_grid_scan(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[], None]]:
    """Run a grid comparison on each run scan; the default NumPy error policy only reaches Python.

    Yields a check to call before any series reference is computed, while only the grid can
    have reached the extension.
    """
    if request.param == "python":
        monkeypatch.setattr(runs, "_native", None)
        yield lambda: None
        return
    recorder = conftest.NativeRecorder(conftest.import_native())
    monkeypatch.setattr(runs, "_native", recorder)

    def grid_reached_the_extension() -> None:
        assert recorder.calls == {"identify_runs"}

    # not every supported Dask and NumPy pair carries the error policy into worker threads
    with conftest.native_errstate(["identify_runs"]), dask.config.set(scheduler="synchronous"):
        yield grid_reached_the_extension


def _computed(result: object, lazy: bool) -> xr.Dataset:
    """Require every gridded variable to be lazy exactly when the input is, then compute."""
    assert isinstance(result, xr.Dataset)
    for name, variable in result.data_vars.items():
        assert (variable.chunks is not None) is lazy, name
    return result.compute()


def _assert_cell_matches_series(
    result: xr.Dataset, site: str, expected: runs.RunStatistics, summary_fields: dict[str, np.ndarray]
) -> None:
    """Compare one grid cell with its one-dimensional result, including dtypes and NaN positions.

    Dimension order is read from the whole result, since selecting a cell would hide it.
    """
    cell = result.sel(site=site)
    assert set(cell.data_vars) == {*summary_fields, "events"}
    assert result["events"].dims == ("site",)
    np.testing.assert_array_equal(cell["period"].values, expected.period)
    assert cell["period"].dtype == expected.period.dtype
    for name, values in summary_fields.items():
        assert result[name].dims == ("period", "site"), name
        np.testing.assert_array_equal(cell[name].values, values, err_msg=name)
        assert cell[name].dtype == values.dtype, name
    events = cell["events"].item()
    assert isinstance(events, runs.RunSet)
    for field in fields(runs.RunSet):
        actual, reference = getattr(events, field.name), getattr(expected.events, field.name)
        np.testing.assert_array_equal(actual, reference, err_msg=field.name)
        assert actual.dtype == reference.dtype, field.name


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("min_duration, max_gap", [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("direction, threshold", [("below", -1.0), ("above", 1.0)])
def test_gridded_energy_events_match_the_one_dimensional_summary(
    direction: runs.Direction,
    threshold: float,
    min_duration: int,
    max_gap: int,
    lazy: bool,
    check_grid_scan: Callable[[], None],
) -> None:
    grid = _run_grid(-1.0 if direction == "below" else 1.0, lazy)
    # supplied labels, split where the calendar year changes: no calendar yields them
    # and they are not in sorted order, so the grid has to carry them through
    periods = np.repeat(["wet", "dry"], [4, 5])

    result = energy.energy_drought_events(
        grid, threshold=threshold, direction=direction, min_duration=min_duration, max_gap=max_gap, periods=periods
    )

    result = _computed(result, lazy)
    check_grid_scan()
    for site in _GRID_SERIES:
        expected = runs.summarize_runs(
            grid.sel(site=site).values,
            periods=periods,
            threshold=threshold,
            direction=direction,
            min_duration=min_duration,
            max_gap=max_gap,
        )
        names = ("count", "total_duration", "max_magnitude", "valid_count", "frequency")
        _assert_cell_matches_series(result, site, expected, {name: getattr(expected, name) for name in names})


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("first", [dt.datetime(2023, 1, 1), dt.timedelta(days=1)])
def test_gridded_energy_normalizes_python_time_labels(first: dt.datetime | dt.timedelta, lazy: bool) -> None:
    """Xarray supplies the datetime or timedelta resolution for Python objects."""
    second = first + dt.timedelta(microseconds=3)
    grid = xr.DataArray([[0.0, -2.0, -2.0, 0.0, -3.0, 0.0]], dims=("site", "time"))
    if lazy:
        grid = grid.chunk({"time": -1})

    result = energy.energy_drought_events(grid, periods=[second, second, first, first, first, second])

    result = _computed(result, lazy)
    expected = xr.DataArray([first, second], dims="period")
    assert result["period"].dtype == expected.dtype
    np.testing.assert_array_equal(result["period"].values, expected.values)
    np.testing.assert_array_equal(result["count"].values, [[1], [1]])
    np.testing.assert_array_equal(result["total_duration"].values, [[1], [2]])


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("dtype", ["datetime64[ps]", "timedelta64[ps]"])
def test_gridded_energy_merges_periods_that_xarray_makes_equal(dtype: str, lazy: bool) -> None:
    """Labels that xarray converts to one nanosecond value form one period."""
    periods = np.array([0, 0, 1, 1, 1000, 1000], dtype=np.int64).astype(dtype)
    grid = xr.DataArray([[0.0, -2.0, -2.0, 0.0, -3.0, 0.0]], dims=("site", "time"))
    if lazy:
        grid = grid.chunk({"time": -1})

    result = _computed(energy.energy_drought_events(grid, periods=periods), lazy)

    np.testing.assert_array_equal(result["period"].values, periods[[0, 4]])
    np.testing.assert_array_equal(result["count"].values, [[1], [1]])
    np.testing.assert_array_equal(result["total_duration"].values, [[2], [1]])
    np.testing.assert_array_equal(result["valid_count"].values, [[4], [2]])


def test_gridded_energy_preserves_spatial_chunks_with_repeated_periods() -> None:
    """Non-adjacent steps sharing a label use the same group across uneven cell chunks."""
    grid = xr.DataArray(np.broadcast_to([0.0, -2.0, 0.0, -3.0], (3, 5, 4)), dims=("row", "column", "time")).chunk(
        {"row": 2, "column": 3, "time": -1}
    )

    result = energy.energy_drought_events(grid, periods=[2, 1, 2, 1])

    assert isinstance(result, xr.Dataset)
    assert result["count"].dims == ("period", "row", "column")
    assert result["events"].dims == ("row", "column")
    for dim in ("row", "column"):
        assert result.chunksizes[dim] == grid.chunksizes[dim]
    np.testing.assert_array_equal(result["period"].values, [1, 2])
    counts = result["count"].compute()
    np.testing.assert_array_equal(counts.sel(period=1).values, 2)
    np.testing.assert_array_equal(counts.sel(period=2).values, 0)


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize(
    "periods, error",
    [
        ([np.nan, 1], InvalidArgumentError),
        ([np.inf, 1], InvalidArgumentError),
        (np.array(["NaT", "2000"], dtype="datetime64[Y]"), InvalidArgumentError),
        (np.array(["NaT", "1"], dtype="timedelta64[D]"), InvalidArgumentError),
        ([1j, 2j], InputTypeError),
        (np.array([1, 2], dtype=object), InputTypeError),
    ],
)
def test_gridded_energy_rejects_the_labels_that_a_series_rejects(
    periods: np.ndarray, error: type[Exception], lazy: bool
) -> None:
    grid = xr.DataArray([[-2.0, -3.0]], dims=("site", "time"))
    if lazy:
        grid = grid.chunk({"time": -1})

    def summarize() -> None:
        energy.energy_drought_events(grid, periods=periods).compute()

    # an eager grid raises at the call and a lazy one at compute; either step may raise here
    with pytest.raises(error, match="periods"):
        summarize()


@pytest.mark.parametrize("lazy", [False, True])
def test_gridded_energy_groups_its_labels_once_for_all_cells(lazy: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    unique = np.unique
    monkeypatch.setattr(np, "unique", lambda *args, **kwargs: calls.append(1) or unique(*args, **kwargs))

    def grouping_calls(grid: xr.DataArray) -> int:
        calls.clear()
        _computed(energy.energy_drought_events(grid, periods=_GRID_DATES.year.to_numpy()), lazy)
        return len(calls)

    grid = _run_grid(-1.0, lazy)
    assert grouping_calls(grid) == grouping_calls(grid.isel(site=[0])) > 0


def test_lazy_energy_grid_accepts_a_time_axis_longer_than_the_configured_chunk() -> None:
    """Dask splits NumPy arguments at its configured size, here two steps, but not the grid's own chunks."""
    grid = _run_grid(-1.0, lazy=True)
    periods = _GRID_DATES.year.to_numpy()

    with dask.config.set({"array.chunk-size": "16B"}):
        result = _computed(energy.energy_drought_events(grid, periods=periods), lazy=True)

    expected = _computed(energy.energy_drought_events(grid.compute(), periods=periods), lazy=False)
    assert expected["count"].sum() > 0
    for name in ("period", "count", "total_duration", "max_magnitude", "valid_count", "frequency"):
        np.testing.assert_array_equal(result[name].values, expected[name].values, err_msg=name)


def test_grid_summary_does_not_rechunk_a_split_time_axis() -> None:
    """The shared helper leaves the time axis alone, whatever its caller checked."""
    grid = _run_grid(-1.0, lazy=True).chunk({"time": 4})

    with pytest.raises(ValueError, match="multiple chunks"):
        runs._summarize_grid(
            grid,
            None,
            threshold=-1.0,
            direction="below",
            min_duration=1,
            max_gap=0,
            time_dim="time",
            summary_metadata={},
        )


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("min_duration", [1, 2])
@pytest.mark.parametrize("threshold", [1.0, -3.0])
@pytest.mark.parametrize("year_start_month", [1, 10])
def test_gridded_flood_summary_matches_the_one_dimensional_summary(
    year_start_month: int, threshold: float, min_duration: int, lazy: bool, check_grid_scan: Callable[[], None]
) -> None:
    # a non-default time dimension, so the gridded path has to forward time_dim
    grid = _run_grid(1.0, lazy).rename(time="day")
    # hydrological years; under an October start all nine days belong to 2000
    years = np.where(_GRID_DATES.month >= year_start_month, _GRID_DATES.year, _GRID_DATES.year - 1).astype(np.int64)

    result = flood.flood_event_summary(
        grid,
        year_start_month=year_start_month,
        threshold=threshold,
        min_duration=min_duration,
        time_dim="day",
    )

    result = _computed(result, lazy)
    check_grid_scan()
    for site in _GRID_SERIES:
        values = grid.sel(site=site).values
        # flood treats a non-finite day as missing; energy keeps an infinity as an observation
        series = np.where(np.isfinite(values), values, np.nan)
        expected = runs.summarize_runs(
            series, periods=years, threshold=threshold, direction="above", min_duration=min_duration
        )
        # RunStatistics has no peak summary, so group the reference events by onset year here.
        onset_years = years[expected.events.start_index]
        year_peaks = [expected.events.peak_value[onset_years == year] for year in expected.period]
        # zero only where no event starts, so a negative peak survives
        max_peak = np.array([peaks.max() if peaks.size else 0.0 for peaks in year_peaks])
        _assert_cell_matches_series(
            result,
            site,
            expected,
            {
                "count": expected.count,
                "total_duration": expected.total_duration,
                "max_severity": expected.max_magnitude,
                "max_peak": max_peak,
                "valid_count": expected.valid_count,
                "frequency": expected.frequency,
            },
        )


@pytest.mark.parametrize("lazy", [False, True])
def test_gridded_variables_carry_their_family_names_options_and_input_attributes(lazy: bool) -> None:
    grid = _run_grid(1.0, lazy).assign_attrs(institution="test lab")
    energy_options = {"threshold": 1.0, "direction": "above", "min_duration": 2, "max_gap": 1}
    flood_options = {"threshold": 1.0, "min_duration": 2}
    cases = [
        (
            energy.energy_drought_events(grid, **energy_options),
            energy_options,
            {
                "count": "Energy Drought Event Count",
                "total_duration": "Energy Drought Event Total Duration",
                "max_magnitude": "Energy Drought Event Maximum Magnitude",
                "valid_count": "Valid Input Step Count",
                "frequency": "Energy Drought Event Frequency",
            },
        ),
        (
            flood.flood_event_summary(grid, year_start_month=1, **flood_options),
            flood_options,
            {
                "count": "Flood Event Count",
                "total_duration": "Flood Event Total Duration",
                "max_severity": "Flood Event Maximum Severity",
                "max_peak": "Flood Event Maximum Peak",
                "valid_count": "Valid Input Step Count",
                "frequency": "Flood Event Frequency",
            },
        ),
    ]

    for result, options, long_names in cases:
        assert isinstance(result, xr.Dataset)
        # whether xarray also copies the input's attributes onto events depends on its version
        assert {key: value for key, value in result["events"].attrs.items() if key != "institution"} == options
        for name, long_name in long_names.items():
            # the version, provenance, and history entries vary from run to run
            stable = {
                key: value
                for key, value in result[name].attrs.items()
                if key != "history" and not key.startswith("climate_indices_")
            }
            assert stable == {"institution": "test lab", "long_name": long_name, "units": "1", **options}, name


def test_flood_raw_severity_differs_from_the_maximum_deviation_sum_per_onset_period() -> None:
    values = [2, 3, 0]

    events = flood.flood_events(values, threshold=1)
    summary = flood.flood_event_summary(values, periods=[2000, 2001, 2001], threshold=1)

    # raw index values, 2 + 3, with an exclusive end
    np.testing.assert_array_equal(events.severity, [5.0])
    np.testing.assert_array_equal(events.end, [2])
    # deviations above the threshold, 1 + 2, all in the onset year, with an inclusive end
    assert isinstance(summary, flood.FloodStatistics)
    np.testing.assert_array_equal(summary.period, [2000, 2001])
    np.testing.assert_array_equal(summary.max_severity, [3.0, 0.0])
    np.testing.assert_array_equal(summary.events.end_index, [1])


def test_energy_max_magnitude_sums_deviations_below_its_threshold_per_onset_period() -> None:
    result = energy.energy_drought_events(
        [-2, -3, 0, -1.5], periods=[2020, 2021, 2021, 2021], threshold=-0.5, direction="below"
    )

    assert isinstance(result, runs.RunStatistics)
    np.testing.assert_array_equal(result.events.end_index, [1, 3])
    np.testing.assert_array_equal(result.count, [1, 1])
    np.testing.assert_array_equal(result.total_duration, [2, 1])
    # 1.5 + 2.5 for the run that starts in 2020, and 1.0 for the run in 2021
    np.testing.assert_array_equal(result.max_magnitude, [4.0, 1.0])

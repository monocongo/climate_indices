"""Tests for the shared stateful-recurrence xarray adapter (#1222)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from climate_indices._stateful_xarray import StatefulAlignment, stateful_recurrence_xarray, time_first_block
from climate_indices.exceptions import CoordinateValidationError, InputAlignmentWarning
from climate_indices.xarray_adapter import _wrap_spatial


def _kernel(values: np.ndarray, *state: np.ndarray, offset: float = 1.0, spin_up: int = 0) -> np.ndarray:
    """A fake recurrence: add ``offset`` to every day, plus any supplied state."""
    total = np.moveaxis(values, -1, 0) + offset
    if state:
        total = total + state[0]
    return np.moveaxis(total[spin_up:], 0, -1)


def _time_series(periods: int = 6, cells: int = 3) -> xr.DataArray:
    dates = pd.date_range("2001-01-01", periods=periods)
    return xr.DataArray(
        np.arange(float(periods * cells)).reshape(periods, cells),
        dims=["time", "cell"],
        coords={
            "time": ("time", dates, {"long_name": "observation time"}),
            "cell": np.arange(cells),
        },
    )


def test_time_first_block_of_a_time_first_input_is_a_view() -> None:
    values = np.arange(24.0).reshape(4, 2, 3)
    # apply_ufunc hands a kernel a (time, lat, lon) input with time moved last
    block = np.moveaxis(values, 0, -1)
    moved = time_first_block(block)
    assert moved.flags.c_contiguous
    assert np.shares_memory(moved, values)
    np.testing.assert_array_equal(moved, values)


def test_time_first_block_of_a_time_last_input_is_copied_into_c_order() -> None:
    block = np.arange(24.0).reshape(2, 3, 4)
    moved = time_first_block(block)
    assert moved.shape == (4, 2, 3)
    assert moved.flags.c_contiguous
    assert not np.shares_memory(moved, block)
    np.testing.assert_array_equal(moved, np.moveaxis(block, -1, 0))


def test_time_first_block_of_an_unaligned_input_is_copied() -> None:
    buffer = np.empty(4 * np.dtype(float).itemsize + 1, dtype=np.uint8)
    values = buffer[1:].view(float).reshape(2, 2)
    values[:] = [[1.0, 2.0], [3.0, 4.0]]
    assert not values.flags.aligned

    moved = time_first_block(values.T)

    assert moved.flags.aligned
    assert moved.flags.c_contiguous
    np.testing.assert_array_equal(moved, values)


def test_run_is_eager_preserves_time_attributes_and_extra_coordinates() -> None:
    data = _time_series().assign_coords(
        doy=("time", np.arange(6), {"long_name": "day of year"}),
        elevation=("cell", [100, 200, 300]),
    )
    result = stateful_recurrence_xarray(
        [("values", data)],
        _kernel,
        time_dim="time",
        spin_up=2,
        output_core_dims=["time"],
        output_dtypes=[float],
        index_display_name="Fake",
        kernel_kwargs={"offset": 1.0, "spin_up": 2},
    )
    (values,) = result.outputs
    assert values.dims == ("time", "cell")
    assert values.time.attrs == {"long_name": "observation time"}
    assert values.doy.attrs == {"long_name": "day of year"}
    np.testing.assert_array_equal(values.doy, data.doy.isel(time=slice(2, None)))
    assert values.sizes["time"] == 4
    np.testing.assert_array_equal(values.values, data.values[2:] + 1.0)
    for name in ("doy", "elevation"):
        assert not np.shares_memory(values.coords[name].values, data.coords[name].values)


def test_aligned_time_first_inputs_reach_the_kernel_without_a_copy() -> None:
    first = _time_series()
    second = _time_series() * 2.0
    originals = (first.values.copy(), second.values.copy())
    blocks: list[tuple[np.ndarray, np.ndarray]] = []

    def kernel(first_block: np.ndarray, second_block: np.ndarray) -> np.ndarray:
        blocks.append((first_block, second_block))
        total: np.ndarray = first_block + second_block
        return total

    result = stateful_recurrence_xarray(
        [("first", first), ("second", second)],
        kernel,
        time_dim="time",
        spin_up=0,
        output_core_dims=["time"],
        output_dtypes=[float],
        index_display_name="Fake",
    )
    ((first_block, second_block),) = blocks
    assert np.shares_memory(first_block, first.values)
    assert np.shares_memory(second_block, second.values)
    (values,) = result.outputs
    np.testing.assert_array_equal(values.values, originals[0] + originals[1])
    np.testing.assert_array_equal(first.values, originals[0])
    np.testing.assert_array_equal(second.values, originals[1])


def test_input_shortened_by_the_join_pairs_the_shared_days_and_is_left_unchanged() -> None:
    longer = _time_series(periods=6)
    shorter = _time_series(periods=4).assign_coords(time=longer.time.isel(time=slice(2, None)))
    original_longer, original_shorter = longer.values.copy(), shorter.values.copy()

    def kernel(longer_block: np.ndarray, shorter_block: np.ndarray) -> np.ndarray:
        total: np.ndarray = longer_block + shorter_block
        return total

    with pytest.warns(InputAlignmentWarning):
        result = stateful_recurrence_xarray(
            [("longer", longer), ("shorter", shorter)],
            kernel,
            time_dim="time",
            spin_up=0,
            output_core_dims=["time"],
            output_dtypes=[float],
            index_display_name="Fake",
        )
    (values,) = result.outputs
    assert values.sizes["time"] == 4
    np.testing.assert_array_equal(values.time, longer.time.isel(time=slice(2, None)))
    np.testing.assert_array_equal(values.values, original_longer[2:] + original_shorter)
    np.testing.assert_array_equal(longer.values, original_longer)
    np.testing.assert_array_equal(shorter.values, original_shorter)


def test_spatial_chunks_stay_lazy_and_are_chunked_to_the_primary_input() -> None:
    data = _time_series().chunk({"time": -1, "cell": 1})
    operand = _wrap_spatial(np.zeros(3), (3,), ("cell",), chunks={"cell": (1, 1, 1)})
    assert operand.chunks is not None
    result = stateful_recurrence_xarray(
        [("values", data)],
        _kernel,
        time_dim="time",
        spin_up=0,
        output_core_dims=["time"],
        output_dtypes=[float],
        index_display_name="Fake",
        build_extra_inputs=lambda alignment: [(operand, None)],
    )
    (values,) = result.outputs
    assert values.chunks is not None
    np.testing.assert_array_equal(values.values, data.values + 1.0)


def test_static_operand_receives_the_weather_chunk_targets() -> None:
    data = _time_series().chunk({"time": -1, "cell": 1})
    captured: list[StatefulAlignment] = []

    def build(alignment: StatefulAlignment) -> list[tuple[xr.DataArray, None]]:
        captured.append(alignment)
        operand = _wrap_spatial(
            np.zeros(3), alignment.spatial_shape, alignment.spatial_dims, chunks=alignment.spatial_chunks
        )
        assert operand.chunks is not None
        return [(operand, None)]

    stateful_recurrence_xarray(
        [("values", data)],
        _kernel,
        time_dim="time",
        spin_up=0,
        output_core_dims=["time"],
        output_dtypes=[float],
        index_display_name="Fake",
        build_extra_inputs=build,
    )
    assert captured[0].spatial_chunks == {"cell": (1, 1, 1)}


def _pair_kernel(values: np.ndarray, other: np.ndarray, offset: float = 1.0) -> np.ndarray:
    """A two-input fake recurrence: it reads the second input only to keep apply_ufunc happy."""
    del other
    return np.moveaxis(np.moveaxis(values, -1, 0) + offset, 0, -1)


def test_alignment_drops_only_warns_for_time_and_errors_for_space() -> None:
    values = _time_series()
    shorter = values.isel(time=slice(1, None))
    with pytest.warns(InputAlignmentWarning):
        result = stateful_recurrence_xarray(
            [("values", values), ("shorter", shorter)],
            _pair_kernel,
            time_dim="time",
            spin_up=0,
            output_core_dims=["time"],
            output_dtypes=[float],
            index_display_name="Fake",
        )
    assert result.outputs[0].sizes["time"] == 5

    disjoint_cells = values.assign_coords(cell=[1, 2, 3])
    with pytest.raises(CoordinateValidationError) as lost:
        stateful_recurrence_xarray(
            [("values", values), ("disjoint", disjoint_cells)],
            _pair_kernel,
            time_dim="time",
            spin_up=0,
            output_core_dims=["time"],
            output_dtypes=[float],
            index_display_name="Fake",
        )
    assert lost.value.reason == "non_time_alignment_dropped_coordinates"


def test_empty_time_intersection_raises() -> None:
    values = _time_series()
    disjoint_time = values.assign_coords(time=pd.date_range("2002-01-01", periods=6))
    with pytest.raises(CoordinateValidationError) as empty:
        stateful_recurrence_xarray(
            [("values", values), ("other", disjoint_time)],
            _kernel,
            time_dim="time",
            spin_up=0,
            output_core_dims=["time"],
            output_dtypes=[float],
            index_display_name="Fake",
        )
    assert empty.value.reason == "empty_intersection_after_alignment"


def test_already_empty_input_returns_an_empty_result() -> None:
    empty = xr.DataArray(
        np.empty((0, 3)),
        dims=["time", "cell"],
        coords={"time": pd.DatetimeIndex([]), "cell": [0, 1, 2]},
    )
    result = stateful_recurrence_xarray(
        [("values", empty)],
        _kernel,
        time_dim="time",
        spin_up=0,
        output_core_dims=["time"],
        output_dtypes=[float],
        index_display_name="Fake",
    )
    (values,) = result.outputs
    assert values.sizes["time"] == 0
    assert values.dims == ("time", "cell")


@pytest.mark.parametrize("shape", [(0,), (0, 3), (0, 0), (0, 3, 0)])
def test_dask_zero_time_empty_inputs_return_empty_result(shape: tuple[int, ...]) -> None:
    dims = ("time",) if len(shape) == 1 else (("time", "lat") if len(shape) == 2 else ("time", "lat", "lon"))
    empty = xr.DataArray(np.empty(shape), dims=dims).chunk({"time": -1})
    result = stateful_recurrence_xarray(
        [("values", empty)],
        _kernel,
        time_dim="time",
        spin_up=0,
        output_core_dims=["time"],
        output_dtypes=[float],
        index_display_name="Fake",
    )
    (values,) = result.outputs
    assert values.dims == dims
    assert values.compute().shape == shape


def test_dask_zero_time_unifies_spatial_chunks_with_eager_extra() -> None:
    first = xr.DataArray(np.empty((0, 4, 0)), dims=("time", "lat", "lon")).chunk({"time": -1, "lat": 2})
    second = xr.DataArray(np.empty((0, 4, 0)), dims=("time", "lat", "lon")).chunk({"time": -1, "lat": 1})
    eager_extra = xr.DataArray(np.zeros((4, 0)), dims=("lat", "lon"))

    def kernel(a: np.ndarray, b: np.ndarray, extra: np.ndarray) -> np.ndarray:
        return a + b + extra[..., np.newaxis]

    result = stateful_recurrence_xarray(
        [("first", first), ("second", second)],
        kernel,
        time_dim="time",
        spin_up=0,
        output_core_dims=["time"],
        output_dtypes=[float],
        index_display_name="Fake",
        build_extra_inputs=lambda alignment: [(eager_extra, None)],
    )
    (values,) = result.outputs
    assert values.dims == ("time", "lat", "lon")
    assert values.compute().shape == (0, 4, 0)


def test_extra_time_series_must_match_the_aligned_time_length() -> None:
    values = _time_series()
    with pytest.raises(CoordinateValidationError) as mismatch:
        stateful_recurrence_xarray(
            [("values", values)],
            _kernel,
            time_dim="time",
            spin_up=0,
            output_core_dims=["time"],
            output_dtypes=[float],
            index_display_name="Fake",
            build_extra_inputs=lambda alignment: [(xr.DataArray(np.zeros(3, dtype=np.int64), dims=["time"]), "time")],
        )
    assert mismatch.value.reason == "extra_input_time_length_mismatch"


def test_state_outputs_are_returned_eagerly() -> None:
    data = _time_series()
    result = stateful_recurrence_xarray(
        [("values", data)],
        _state_kernel,
        time_dim="time",
        spin_up=1,
        output_core_dims=["time", None],
        output_dtypes=[float, float],
        index_display_name="Fake",
        kernel_kwargs={"spin_up": 1},
    )
    values, final = result.outputs
    np.testing.assert_array_equal(final.values, data.values[-1] + 5.0)
    assert values.dims == ("time", "cell")


def _state_kernel(values: np.ndarray, spin_up: int = 0) -> tuple[np.ndarray, np.ndarray]:
    time_first = np.moveaxis(values, -1, 0)
    trimmed = time_first[spin_up:]
    return np.moveaxis(trimmed + 5.0, 0, -1), time_first[-1] + 5.0

"""Unit tests for the CLI's single output module and shared unit normalization."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
from decimal import Decimal
from pathlib import Path

import dask
import numpy as np
import pytest
import xarray as xr

from climate_indices import _cli_output
from climate_indices._units import _convert_precipitation_units, _convert_temperature_units
from climate_indices.exceptions import InvalidArgumentError


def _precip(units: str) -> xr.DataArray:
    return xr.DataArray(np.array([30.0, 60.0]), dims=("time",), attrs={"units": units})


@pytest.mark.parametrize("units", ["mm", "millimeters", "mm/month", "mm month-1"])
def test_monthly_depth_units_are_accepted(units: str) -> None:
    result = _convert_precipitation_units(_precip(units), "mm", monthly=True)
    np.testing.assert_array_equal(result.values, [30.0, 60.0])


@pytest.mark.parametrize("units", ["mm/day", "mm day-1", "kg m-2 s-1"])
def test_a_rate_is_rejected_for_a_monthly_depth(units: str) -> None:
    data = _precip(units)
    with pytest.raises(InvalidArgumentError, match="per-day rate"):
        _convert_precipitation_units(data, "mm", monthly=True)


@pytest.mark.parametrize("units", ["mm/month", "mm month-1"])
def test_a_monthly_depth_is_rejected_for_a_daily_series(units: str) -> None:
    data = _precip(units)
    with pytest.raises(InvalidArgumentError, match="Unsupported precipitation units"):
        _convert_precipitation_units(data, "mm")


_ARG = "precipitation.attrs['units']"
_ANNUAL_VALID = "An annual total (mm, inch) or a per-year rate (mm year-1, inch year-1)"
_MONTHLY_VALID = "mm / mm month-1, inch(es)"
_DEFAULT_VALID = "mm / mm day-1, inch(es), or kg m-2 s-1"
_NOT_A_STRING_VALID = "A CF units string, or no units attribute at all"


def _annual_rate_failure(raw: str) -> tuple[str, str, str, str]:
    return (f"mean_annual_precipitation cannot use precipitation rate units: {raw!r}.", _ARG, raw, _ANNUAL_VALID)


def _monthly_rate_failure(raw: str) -> tuple[str, str, str, str]:
    return (
        f"{_ARG} is a per-day rate, not a monthly depth: {raw!r}.",
        _ARG,
        raw,
        "A monthly depth (mm, inch, mm month-1)",
    )


def _unsupported_failure(raw: str, valid: str) -> tuple[str, str, str, str]:
    return (f"Unsupported precipitation units attribute: {raw!r}.", _ARG, raw, valid)


@pytest.mark.parametrize(
    ("units", "flags", "expected"),
    [
        (42, {}, (f"Unsupported {_ARG}: 42 is not a CF units string.", _ARG, "42", _NOT_A_STRING_VALID)),
        # repr and str differ, so a str() in the non-string check would show
        (
            Decimal("1"),
            {},
            (f"Unsupported {_ARG}: Decimal('1') is not a CF units string.", _ARG, "Decimal('1')", _NOT_A_STRING_VALID),
        ),
        (
            ["mm"],
            {"annual": True},
            (f"Unsupported {_ARG}: ['mm'] is not a CF units string.", _ARG, "['mm']", _NOT_A_STRING_VALID),
        ),
        ("kg m-2 s-1", {"annual": True}, _annual_rate_failure("kg m-2 s-1")),
        ("mm/day", {"annual": True}, _annual_rate_failure("mm/day")),
        ("kg m-2 s-1", {"monthly": True}, _monthly_rate_failure("kg m-2 s-1")),
        ("mm day-1", {"monthly": True}, _monthly_rate_failure("mm day-1")),
        # the message and field keep the spelling as written, not its normalized form
        ("  MM/Day ", {"annual": True}, _annual_rate_failure("  MM/Day ")),
        ("Kg/M2/S", {"monthly": True}, _monthly_rate_failure("Kg/M2/S")),
        # annual is checked before monthly when both are declared
        ("mm/day", {"annual": True, "monthly": True}, _annual_rate_failure("mm/day")),
        # an empty attribute is a wrong unit, not an absent one
        ("", {}, _unsupported_failure("", _DEFAULT_VALID)),
        ("Furlongs", {}, _unsupported_failure("Furlongs", _DEFAULT_VALID)),
        ("Furlongs", {"annual": True}, _unsupported_failure("Furlongs", _ANNUAL_VALID)),
        ("Furlongs", {"monthly": True}, _unsupported_failure("Furlongs", _MONTHLY_VALID)),
        ("Furlongs", {"annual": True, "monthly": True}, _unsupported_failure("Furlongs", _ANNUAL_VALID)),
        # each spelling family is accepted only under its own flag
        ("mm year-1", {}, _unsupported_failure("mm year-1", _DEFAULT_VALID)),
        ("inch yr-1", {"monthly": True}, _unsupported_failure("inch yr-1", _MONTHLY_VALID)),
        ("mm/month", {"annual": True}, _unsupported_failure("mm/month", _ANNUAL_VALID)),
    ],
)
def test_precipitation_unit_failures_keep_type_message_and_fields(
    units: object, flags: dict[str, bool], expected: tuple[str, str, str, str]
) -> None:
    data = xr.DataArray(np.array([30.0, 60.0]), dims=("time",), attrs={"units": units})
    with pytest.raises(InvalidArgumentError) as caught:
        _convert_precipitation_units(data, "mm", **flags)
    error = caught.value
    assert type(error) is InvalidArgumentError
    actual = (str(error), error.argument_name, error.argument_value, error.valid_values)
    assert actual == expected


@pytest.mark.parametrize(
    ("units", "flags"),
    [("Furlongs", {}), ("mm/day", {"annual": True}), ("mm/day", {"monthly": True})],
)
def test_precipitation_unit_failures_stringify_a_str_subclass_attribute(units: str, flags: dict[str, bool]) -> None:
    """``argument_value`` is documented as stringified, so a numpy string attribute must not leak through as-is."""
    data = xr.DataArray(np.array([1.0]), dims=("time",), attrs={"units": np.str_(units)})
    with pytest.raises(InvalidArgumentError) as caught:
        _convert_precipitation_units(data, "mm", **flags)
    assert caught.value.argument_value == units
    assert type(caught.value.argument_value) is str


@pytest.mark.parametrize(
    ("units", "flags", "message"),
    [
        ("Furlongs", {}, "Unsupported precipitation units attribute: 'Furlongs'."),
        ("mm/day", {"annual": True}, "mean_annual_precipitation cannot use precipitation rate units: 'mm/day'."),
        ("mm/day", {"monthly": True}, "pet.attrs['units'] is a per-day rate, not a monthly depth: 'mm/day'."),
    ],
)
def test_precipitation_unit_failure_names_the_callers_argument(
    units: str, flags: dict[str, bool], message: str
) -> None:
    data = xr.DataArray(np.array([1.0]), dims=("time",), attrs={"units": units})
    with pytest.raises(InvalidArgumentError) as caught:
        _convert_precipitation_units(data, "mm", argument_name="pet.attrs['units']", **flags)
    assert str(caught.value) == message
    assert caught.value.argument_name == "pet.attrs['units']"


@pytest.mark.parametrize(
    ("units", "flags", "target", "values", "expected"),
    [
        # CF flux is kg m-2 s-1 == mm s-1, scaled to a daily depth
        ("kg m-2 s-1", {}, "mm", [1.0e-5, 2.0e-5], [0.864, 1.728]),
        ("Kg/M2/S ", {}, "mm", [1.0e-5], [0.864]),
        ("mm/day", {}, "mm", [3.0], [3.0]),
        ("mm year-1", {"annual": True}, "mm", [800.0], [800.0]),
        ("inch yr-1", {"annual": True}, "mm", [10.0], [254.0]),
        ("mm/month", {"monthly": True}, "mm", [30.0], [30.0]),
        ("inch yr-1", {"annual": True, "monthly": True}, "mm", [10.0], [254.0]),
        ("mm/month", {"annual": True, "monthly": True}, "mm", [30.0], [30.0]),
        ("inches", {}, "mm", [2.0], [50.8]),
        ("mm", {}, "inch", [25.4], [1.0]),
        ("inch", {}, "inch", [2.0], [2.0]),
        ("kg m-2 s-1", {}, "inch", [25.4 / 86400.0], [1.0]),
    ],
)
def test_precipitation_conversions_keep_their_values(
    units: str, flags: dict[str, bool], target: str, values: list[float], expected: list[float]
) -> None:
    data = xr.DataArray(np.array(values), dims=("time",), attrs={"units": units})
    result = _convert_precipitation_units(data, target, **flags)  # type: ignore[arg-type]
    # one multiply or divide per value, so the only error is rounding of the constant
    np.testing.assert_allclose(result.values, expected, rtol=1e-12)


def test_absent_precipitation_units_are_trusted_to_match_the_target() -> None:
    data = xr.DataArray(np.array([7.0]), dims=("time",))
    np.testing.assert_array_equal(_convert_precipitation_units(data, "inch").values, [7.0])


@pytest.mark.parametrize(
    ("units", "expected"),
    [
        (
            42,
            ("Unsupported maximum_temperature.attrs['units']: 42 is not a CF units string.", "42", _NOT_A_STRING_VALID),
        ),
        ("", ("Unsupported temperature units attribute: ''.", "", "K, kelvin, C/celsius, or F/fahrenheit")),
        (
            "rankine",
            ("Unsupported temperature units attribute: 'rankine'.", "rankine", "K, kelvin, C/celsius, or F/fahrenheit"),
        ),
    ],
)
def test_temperature_unit_failures_keep_type_message_and_fields(units: object, expected: tuple[str, str, str]) -> None:
    data = xr.DataArray(np.array([20.0]), dims=("time",), attrs={"units": units})
    with pytest.raises(InvalidArgumentError) as caught:
        _convert_temperature_units(data, "celsius")
    error = caught.value
    assert type(error) is InvalidArgumentError
    actual = (str(error), error.argument_value, error.valid_values)
    assert actual == expected
    assert error.argument_name == "maximum_temperature.attrs['units']"


def test_atomic_write_cleans_up_the_temporary_file_on_failure(monkeypatch, tmp_path) -> None:
    target = tmp_path / "out.nc"
    target.write_text("previous")

    def fail(self, path, **kwargs):
        Path(path).write_text("partial")
        raise RuntimeError("write failed")

    monkeypatch.setattr(xr.DataArray, "to_netcdf", fail)
    data = _precip("mm")
    with pytest.raises(RuntimeError, match="write failed"):
        _cli_output.write_netcdf_atomic(data, str(target))

    assert target.read_text() == "previous"
    assert list(tmp_path.glob("out.nc.*.tmp")) == []


def test_atomic_write_uses_a_unique_temporary_file(monkeypatch, tmp_path) -> None:
    target = tmp_path / "out.nc"
    seen: list[str] = []

    def record(self, path, **kwargs):
        seen.append(str(path))
        Path(path).write_text("written")

    monkeypatch.setattr(xr.DataArray, "to_netcdf", record)
    data = _precip("mm")
    _cli_output.write_netcdf_atomic(data, str(target))
    _cli_output.write_netcdf_atomic(data, str(target))

    assert len(set(seen)) == 2
    assert all(path != str(target) for path in seen)


def test_build_index_attrs_drops_input_cell_methods() -> None:
    source = xr.DataArray(
        np.array([1.0]),
        dims=("time",),
        attrs={"units": "mm", "cell_methods": "time: sum"},
    )
    attrs = _cli_output.build_index_attrs(source, "spi", index_name="SPI")
    assert "cell_methods" not in attrs


@pytest.mark.parametrize(
    ("cf_key", "declared"),
    [("spi", {"valid_min": -3.09, "valid_max": 3.09}), ("pdsi", {})],
    ids=["registry_range", "no_range"],
)
def test_build_index_attrs_carries_the_registry_range_never_the_inputs(cf_key: str, declared: dict[str, float]) -> None:
    source = xr.DataArray(
        np.array([1.0]),
        dims=("time",),
        attrs={
            "units": "mm",
            "valid_min": 0.0,
            "valid_max": 500.0,
            "valid_range": [0.0, 500.0],
            "actual_range": [0.0, 10.0],
        },
    )
    attrs = _cli_output.build_index_attrs(source, cf_key, index_name=cf_key.upper())
    assert {
        key: attrs[key] for key in ("valid_min", "valid_max", "valid_range", "actual_range") if key in attrs
    } == declared


_SCALE = 1e-4


def _grid(values: np.ndarray, name: str = "z") -> xr.Dataset:
    return xr.Dataset({name: (("lat", "lon", "time"), values)})


def _write_packed(dataset: xr.Dataset, path: Path) -> xr.Dataset:
    """Write ``dataset`` with packing on, then reopen it fully loaded."""
    _cli_output.write_netcdf_atomic(dataset, str(path), engine="h5netcdf", pack=True)
    with xr.open_dataset(path, engine="h5netcdf") as written:
        return written.load()


def test_packing_without_an_engine_uses_h5netcdf(tmp_path, monkeypatch) -> None:
    # xarray < 2026 picks scipy when netCDF4 is absent, and scipy rejects zlib/complevel.
    engines = []
    to_netcdf = xr.Dataset.to_netcdf

    def spy(self, *args, **kwargs):
        engines.append(kwargs.get("engine"))
        return to_netcdf(self, *args, **kwargs)

    monkeypatch.setattr(xr.Dataset, "to_netcdf", spy)
    _cli_output.write_netcdf_atomic(_grid(np.zeros((2, 3, 24))), str(tmp_path / "o.nc"), pack=True)
    assert engines == ["h5netcdf"]


def test_hdf5_engine_falls_back_to_netcdf4_without_h5py(tmp_path, monkeypatch) -> None:
    pytest.importorskip("h5py")
    assert _cli_output.hdf5_engine() == "h5netcdf"
    monkeypatch.setitem(sys.modules, "h5py", None)
    monkeypatch.setitem(sys.modules, "netCDF4", None)
    assert _cli_output.hdf5_engine() == "h5netcdf"
    # installed counts even if it does not import: the writer then reports why
    monkeypatch.delitem(sys.modules, "netCDF4")
    (tmp_path / "netCDF4.py").write_text("raise ImportError('libnetcdf.so: cannot open shared object file')\n")
    monkeypatch.syspath_prepend(tmp_path)
    assert _cli_output.hdf5_engine() == "netcdf4"


def test_hdf5_engine_skips_an_h5py_that_does_not_import(tmp_path, monkeypatch) -> None:
    # e.g. a source build whose HDF5 library is gone: installed, but unusable
    (tmp_path / "h5py.py").write_text("raise ImportError('libhdf5.so: cannot open shared object file')\n")
    (tmp_path / "netCDF4.py").touch()
    monkeypatch.delitem(sys.modules, "h5py", raising=False)
    monkeypatch.delitem(sys.modules, "netCDF4", raising=False)
    monkeypatch.syspath_prepend(tmp_path)
    assert _cli_output.hdf5_engine() == "netcdf4"


def test_packed_chunks_round_trip_through_netcdf4(tmp_path, monkeypatch) -> None:
    # Python 3.15 installs netCDF4 instead of h5py (#2044)
    pytest.importorskip("netCDF4")
    monkeypatch.setitem(sys.modules, "h5py", None)
    values = np.random.default_rng(0).uniform(-3.0, 3.0, (2, 3, 24))
    values[0, 0, :4] = np.nan
    dataset = _grid(values)
    dataset["z"].encoding["chunksizes"] = (1, 3, 12)
    path = tmp_path / "o.nc"
    _cli_output.write_netcdf_atomic(dataset, str(path), pack=True)
    with xr.open_dataset(path, engine="netcdf4") as written:
        assert written["z"].encoding["dtype"] == np.dtype("int16")
        assert written["z"].encoding["chunksizes"] == (1, 3, 12)
        np.testing.assert_allclose(written["z"].values, values, rtol=0, atol=_SCALE / 2 + 1e-12)


def test_in_range_values_pack_to_int16_within_half_a_step(tmp_path) -> None:
    rng = np.random.default_rng(0)
    values = rng.uniform(-3.09, 3.09, (2, 3, 24))
    values[0, 0, :4] = np.nan
    dataset = _grid(values)
    dataset["z"].attrs["valid_range"] = [-3.09, 3.09]
    dataset["empty"] = (("lat", "lon", "time"), np.full((2, 3, 24), np.nan))

    encoding = _cli_output.choose_netcdf_encoding(dataset)
    assert encoding["z"] == {
        "dtype": "int16",
        "scale_factor": _SCALE,
        "add_offset": 0.0,
        "_FillValue": -32768,
        "zlib": True,
        "complevel": 4,
    }
    assert encoding["empty"]["dtype"] == "int16"

    written = _write_packed(dataset, tmp_path / "packed.nc")
    assert written["z"].encoding["dtype"] == np.dtype("int16")
    np.testing.assert_array_equal(written["z"].attrs["valid_range"], [-30900, 30900])
    assert written["z"].attrs["valid_range"].dtype == np.dtype("int16")
    assert dataset["z"].attrs["valid_range"] == [-3.09, 3.09]
    np.testing.assert_array_equal(np.isnan(written["z"].values), np.isnan(values))
    assert np.nanmax(np.abs(written["z"].values - values)) <= _SCALE / 2 + 1e-12
    assert np.isnan(written["empty"].values).all()


def test_an_empty_variable_packs_to_int16(tmp_path) -> None:
    dataset = _grid(np.empty((0, 3, 24)))

    assert _cli_output.choose_netcdf_encoding(dataset)["z"]["dtype"] == "int16"
    assert _write_packed(dataset, tmp_path / "packed.nc")["z"].shape == (0, 3, 24)


def test_a_value_beyond_the_int16_range_falls_back_to_exact_float32(tmp_path) -> None:
    values = np.random.default_rng(1).uniform(-1.0, 1.0, (2, 3, 24))
    values[1, 2, 5] = 3.5
    dataset = _grid(values)
    dataset["z"].attrs["valid_min"] = -1.0

    assert _cli_output.choose_netcdf_encoding(dataset)["z"] == {
        "dtype": "float32",
        "_FillValue": np.nan,
        "zlib": True,
        "complevel": 4,
    }
    written = _write_packed(dataset, tmp_path / "wide.nc")
    assert written["z"].dtype == np.dtype("float32")
    assert np.asarray(written["z"].attrs["valid_min"]).dtype == np.dtype("float32")
    assert written["z"].attrs["valid_min"] == -1.0
    assert type(dataset["z"].attrs["valid_min"]) is float
    np.testing.assert_array_equal(written["z"].values, values.astype("float32"))


def test_the_limit_is_32767_steps_inclusive() -> None:
    limit = 32767 * _SCALE
    assert _cli_output.choose_netcdf_encoding(_grid(np.full((1, 1, 2), limit)))["z"]["dtype"] == "int16"
    assert _cli_output.choose_netcdf_encoding(_grid(np.full((1, 1, 2), limit + 1e-3)))["z"]["dtype"] == "float32"
    assert _cli_output.choose_netcdf_encoding(_grid(np.full((1, 1, 2), -limit)))["z"]["dtype"] == "int16"


def test_an_infinite_value_forces_float32(tmp_path) -> None:
    values = np.random.default_rng(2).uniform(-1.0, 1.0, (2, 3, 24))
    values[0, 1, 3] = np.inf
    values[1, 0, 7] = -np.inf
    dataset = _grid(values)

    assert _cli_output.choose_netcdf_encoding(dataset)["z"]["dtype"] == "float32"
    written = _write_packed(dataset, tmp_path / "inf.nc")
    np.testing.assert_array_equal(written["z"].values, values.astype("float32"))


def test_the_scale_and_complevel_are_parameters() -> None:
    dataset = _grid(np.full((1, 1, 2), 2.0))
    assert _cli_output.choose_netcdf_encoding(dataset, scale=1e-3, complevel=1)["z"] == {
        "dtype": "int16",
        "scale_factor": 1e-3,
        "add_offset": 0.0,
        "_FillValue": -32768,
        "zlib": True,
        "complevel": 1,
    }
    # 2.0 no longer fits a 1e-5 step: 32767 * 1e-5 = 0.32767
    assert _cli_output.choose_netcdf_encoding(dataset, scale=1e-5)["z"]["dtype"] == "float32"


def test_a_stale_packed_encoding_never_leaks_into_the_output(tmp_path) -> None:
    source = tmp_path / "packed_input.nc"
    _write_packed(_grid(np.full((2, 3, 24), 1.0)), source)
    with xr.open_dataset(source, engine="h5netcdf") as opened:
        dataset = opened.load()
    assert dataset["z"].encoding["dtype"] == np.dtype("int16")
    assert dataset["z"].encoding["scale_factor"] == _SCALE

    # an int16 write at the inherited 1e-4 step would wrap 5.0 -> 50000
    dataset["z"].values[0, 0, 0] = 5.0
    written = _write_packed(dataset, tmp_path / "widened.nc")

    assert written["z"].encoding["dtype"] == np.dtype("float32")
    assert "scale_factor" not in written["z"].encoding
    np.testing.assert_array_equal(written["z"].values, dataset["z"].values.astype("float32"))


def test_packing_clears_conflicting_keys_from_the_variables_own_encoding() -> None:
    dataset = _grid(np.full((1, 1, 2), 1.0))
    dataset["z"].encoding.update(
        {"dtype": "int16", "scale_factor": 0.5, "add_offset": 3.0, "_FillValue": -1, "missing_value": -1, "units": "x"}
    )
    _cli_output.choose_netcdf_encoding(dataset)
    assert dataset["z"].encoding == {"units": "x"}


def test_dask_chunking_is_kept_in_the_written_file(tmp_path) -> None:
    values = np.random.default_rng(3).uniform(-1.0, 1.0, (2, 4, 30))
    dataset = _grid(values).chunk({"lat": 1, "lon": 2, "time": -1})

    assert _cli_output.choose_netcdf_encoding(dataset)["z"]["chunksizes"] == (1, 2, 30)
    written = _write_packed(dataset, tmp_path / "chunked.nc")
    assert written["z"].encoding["chunksizes"] == (1, 2, 30)


def test_a_copied_input_chunk_encoding_wins_and_is_clamped_to_the_shape() -> None:
    dataset = _grid(np.zeros((2, 4, 30))).chunk({"lat": 1, "lon": 2, "time": -1})
    dataset["z"].encoding["chunksizes"] = (2, 3, 1000)
    assert _cli_output.choose_netcdf_encoding(dataset)["z"]["chunksizes"] == (2, 3, 30)


def test_an_unchunked_variable_gets_no_chunksizes() -> None:
    assert "chunksizes" not in _cli_output.choose_netcdf_encoding(_grid(np.zeros((2, 4, 30))))["z"]


def test_every_variable_is_ranged_in_a_single_dask_pass() -> None:
    dataset = _grid(np.ones((2, 4, 30)))
    dataset["w"] = (("lat", "lon", "time"), np.full((2, 4, 30), 9.0))
    dataset = dataset.chunk({"lat": 1, "lon": 2, "time": -1})
    calls: list[int] = []

    def counting_get(graph, keys, **kwargs):
        calls.append(1)
        return dask.get(graph, keys, **kwargs)

    with dask.config.set(scheduler=counting_get):
        encoding = _cli_output.choose_netcdf_encoding(dataset)

    assert len(calls) == 1
    assert (encoding["z"]["dtype"], encoding["w"]["dtype"]) == ("int16", "float32")


def test_packing_is_logged(caplog) -> None:
    dataset = _grid(np.ones((1, 1, 2)))
    dataset["w"] = (("lat", "lon", "time"), np.full((1, 1, 2), 9.0))
    with caplog.at_level("INFO", logger=_cli_output.__name__):
        _cli_output.choose_netcdf_encoding(dataset)
    events = [
        record.msg
        for record in caplog.records
        if isinstance(record.msg, dict) and record.msg.get("event") == "netcdf_packing"
    ]
    assert [(event["int16"], event["float32"]) for event in events] == [(["z"], ["w"])]


def test_writing_without_packing_keeps_the_default_encoding(tmp_path) -> None:
    values = np.random.default_rng(4).uniform(-1.0, 1.0, (2, 3, 24))
    path = tmp_path / "plain.nc"
    _cli_output.write_netcdf_atomic(_grid(values), str(path), engine="h5netcdf")
    with xr.open_dataset(path, engine="h5netcdf", mask_and_scale=False) as written:
        assert written["z"].dtype == np.dtype("float64")
        np.testing.assert_array_equal(written["z"].values, values)


@pytest.mark.parametrize(
    "filters",
    [
        {"szip": {"coding": "nn", "pixels_per_block": 8}},
        {"bzip2": True, "complevel": 4},
        {"blosc": {"compressor": "blosc_lz4", "shuffle": 1}, "complevel": 4},
        {"zstd": True, "complevel": 4},
        # read with h5netcdf through an HDF5 plugin
        {"compression": "unknown", "compression_opts": None, "zstd": True, "complevel": 4},
        # read with h5netcdf by xarray 2025.8, which sets no flags
        {"compression": "szip", "compression_opts": ("nn", 8)},
    ],
    ids=["szip", "bzip2", "blosc", "zstd", "plugin", "szip-h5py"],
)
@pytest.mark.parametrize("pack", [False, True])
@pytest.mark.parametrize("as_dataarray", [False, True], ids=["dataset", "dataarray"])
def test_a_coordinate_filter_that_h5netcdf_cannot_write_is_dropped(tmp_path, filters, pack, as_dataarray) -> None:
    # the encoding that xarray reads from the input, as the output's coordinate inherits it
    pytest.importorskip("h5py")
    inherited = {"zlib": False, "shuffle": True, "chunksizes": (12,), **filters}
    grid = _grid(np.zeros((2, 3, 24))).assign_coords(time=np.arange(24))
    grid = grid["z"] if as_dataarray else grid
    grid["time"].encoding.update(inherited)
    path = tmp_path / "o.nc"
    _cli_output.write_netcdf_atomic(grid, str(path), engine="h5netcdf", pack=pack)
    with xr.open_dataset(path, engine="h5netcdf") as written:
        encoding = written["time"].encoding
        assert encoding["chunksizes"] == (12,)
        assert encoding["shuffle"]
        assert not any(encoding.get(name) for name in ("zlib", "szip", "bzip2", "blosc", "zstd", "compression"))
        np.testing.assert_array_equal(written["time"].values, grid["time"].values)
    assert grid["time"].encoding.items() >= inherited.items()  # the caller's object is left alone


@pytest.mark.parametrize(
    ("filters", "engine", "kept"),
    [
        ({"zstd": True}, "netcdf4", True),
        ({"bzip2": True}, "netcdf4", True),
        ({"zstd": True}, "h5netcdf", False),
        ({"blosc": {"compressor": "blosc_lz4", "shuffle": 1}}, "netcdf4", False),
        ({"blosc": {"compressor": "blosc_lz4", "shuffle": 1}}, None, False),
        # what h5py 3.16 reports for blosc: no flag is set
        ({"blosc": False, "compression": "unknown", "compression_opts": None}, "netcdf4", False),
        ({"compression": "szip", "compression_opts": ("nn", 8)}, "netcdf4", True),
        ({"compression": "szip", "compression_opts": ("nn", 8)}, "h5netcdf", False),
        ({"compression": "lzf", "compression_opts": None}, "h5netcdf", True),
    ],
)
def test_only_compression_that_the_engine_cannot_write_is_dropped(filters, engine, kept) -> None:
    inherited = {**filters, "complevel": 4, "shuffle": True, "chunksizes": (12,)}
    grid = _grid(np.zeros((2, 3, 24))).assign_coords(time=np.arange(24))
    grid["time"].encoding.update(inherited)
    _cli_output._drop_unwritable_compression(grid, engine)
    assert grid["time"].encoding == (inherited if kept else {"shuffle": True, "chunksizes": (12,)})


@pytest.mark.parametrize("has_netcdf4", [False, True])
def test_without_an_engine_the_compression_depends_on_the_writer_that_xarray_picks(monkeypatch, has_netcdf4) -> None:
    spec = importlib.machinery.ModuleSpec("netCDF4", None) if has_netcdf4 else None
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec)
    grid = _grid(np.zeros((2, 3, 24))).assign_coords(time=np.arange(24))
    grid["time"].encoding.update(zstd=True, complevel=4)
    _cli_output._drop_unwritable_compression(grid, None)
    assert grid["time"].encoding == ({"zstd": True, "complevel": 4} if has_netcdf4 else {})


@pytest.mark.parametrize("pack", [False, True])
def test_a_zlib_coordinate_stays_compressed(tmp_path, pack) -> None:
    pytest.importorskip("h5py")
    grid = _grid(np.zeros((2, 3, 24))).assign_coords(time=np.arange(24))
    grid["time"].encoding.update(zlib=True, complevel=5, chunksizes=(12,))
    path = tmp_path / "o.nc"
    _cli_output.write_netcdf_atomic(grid, str(path), engine="h5netcdf", pack=pack)
    with xr.open_dataset(path, engine="h5netcdf") as written:
        assert written["time"].encoding["zlib"]
        assert written["time"].encoding["complevel"] == 5


def test_default_engine_writes_netcdf4(tmp_path) -> None:
    """The default engine must write NetCDF4, not SciPy's NetCDF3 fallback (#2053)."""
    path = tmp_path / "default.nc"
    _cli_output.write_netcdf_atomic(_grid(np.zeros((2, 3, 24))), str(path))
    assert path.read_bytes().startswith(b"\x89HDF\r\n\x1a\n")

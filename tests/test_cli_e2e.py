"""End-to-end tests for the ``climate_indices`` command-line interface.

Each test drives ``__main__.main()`` with real netCDF files written under
``tmp_path`` -- no subprocess and no monkeypatched ``xarray.open_dataset`` --
so argument parsing, input-type detection, file I/O, and index dispatch run
the way a user invokes them. Expected values come from calling the library
functions directly on the same fixture arrays, so a dispatch or reshape
mistake cannot pass by comparing the CLI against itself.

Two tests of how ``__main__.py`` is started are exceptions. The ``python -m`` test
needs a new interpreter, so it starts a subprocess, and it compares the output
with an in-process run, which the other tests compare with the library. The test
of a file run by its path reads only the ``--help`` text.

The Palmers test is the end-to-end regression guard for the historical
``--index palmers`` dispatch bug documented in ``tests/test_main_palmers.py``:
before the fix, ``_parallel_process()`` raised ``ValueError`` for every CLI
Palmers invocation and wrote no output.
"""

import inspect
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from climate_indices import compute, utils
from climate_indices.__main__ import _SPI_DISTRIBUTIONS, _same_cells, main
from climate_indices.cf_metadata_registry import CF_METADATA
from climate_indices.drought import indices, palmer
from climate_indices.exceptions import InvalidArgumentError
from climate_indices.provenance import PROVENANCE_ATTR, read_provenance

# the fixture data starts in January of this year (see tests/conftest.py)
_DATA_START_YEAR = 1895
_CALIBRATION_START_YEAR = 1981
_CALIBRATION_END_YEAR = 2010
_DIVISION = "0101"
_LATITUDES = [25.0, 35.0]
_LONGITUDES = [250.0, 260.0]
# float32 rounds all of these except 40.25, so a float32 file holds slightly different coordinates
_FINE_LATITUDES = np.array([40.05, 40.15, 40.25])
_FINE_LONGITUDES = np.array([-99.95, -99.85])
# about 10 m apart, so neighboring cells differ by less than np.allclose's default relative tolerance
_TEN_METER_LATITUDES = np.array([40.0, 40.0001, 40.0002])
_TEN_METER_LONGITUDES = np.array([-100.0, -99.9999])

# Runs the package as "python -m climate_indices" does, but always with two spawn workers:
# fork workers inherit "__main__", and a one-CPU host uses no worker, so both hide the hang.
_MODULE_LAUNCHER = """
import multiprocessing
import runpy

multiprocessing.set_start_method("spawn")
multiprocessing.cpu_count = lambda: 2
runpy.run_module("climate_indices", run_name="__main__", alter_sys=True)
"""


def _months(periods: int):
    return xr.date_range(f"{_DATA_START_YEAR}-01-01", periods=periods, freq="MS")


def _write_timeseries(path, values, var_name="precip", units="mm") -> None:
    values = np.asarray(values, dtype=float).reshape(-1)
    xr.Dataset(
        {var_name: ("time", values, {"units": units})},
        coords={"time": _months(values.size)},
    ).to_netcdf(path)


def _write_divisions(path, values, var_name="precip", units="mm") -> None:
    values = np.asarray(values, dtype=float).reshape(1, -1)
    xr.Dataset(
        {
            var_name: (("division", "time"), values, {"units": units}),
            # the CLI reads a per-division latitude variable from divisions input
            "lat": (("division",), [_LATITUDES[0]]),
        },
        coords={"division": [_DIVISION], "time": _months(values.shape[-1])},
    ).to_netcdf(path)


def _write_grid(path, values, var_name="precip", units="mm", lat=_LATITUDES, lon=_LONGITUDES) -> None:
    values = np.asarray(values, dtype=float)
    xr.Dataset(
        {var_name: (("lat", "lon", "time"), values, {"units": units})},
        coords={"lat": lat, "lon": lon, "time": _months(values.shape[-1])},
    ).to_netcdf(path)


def _write_time_major_grid(path, values, var_name="precip", units="mm") -> None:
    values = np.asarray(values, dtype=float)
    xr.Dataset(
        {var_name: (("time", "lat", "lon"), values, {"units": units})},
        coords={"time": _months(values.shape[0]), "lat": _LATITUDES, "lon": _LONGITUDES},
    ).to_netcdf(path)


def _write_time_major_divisions(path, values, var_name="precip", units="mm") -> None:
    values = np.asarray(values, dtype=float).reshape(-1, 1)
    xr.Dataset(
        {
            var_name: (("time", "division"), values, {"units": units}),
            "lat": (("division",), [_LATITUDES[0]]),
        },
        coords={"time": _months(values.shape[0]), "division": [_DIVISION]},
    ).to_netcdf(path)


def _common_arguments(index, precip_path, output_base) -> list[str]:
    return [
        "--index",
        index,
        "--periodicity",
        "monthly",
        "--calibration_start_year",
        str(_CALIBRATION_START_YEAR),
        "--calibration_end_year",
        str(_CALIBRATION_END_YEAR),
        "--netcdf_precip",
        str(precip_path),
        "--var_name_precip",
        "precip",
        "--output_file_base",
        str(output_base),
        "--multiprocessing",
        "single",
    ]


def _spi_arguments(precip_path, output_base, scales=("6",)) -> list[str]:
    return [*_common_arguments("spi", precip_path, output_base), "--scales", *scales]


def _run_daily_spi(precip_path, output_base, scale="30") -> None:
    main(
        [
            "--index",
            "spi",
            "--periodicity",
            "daily",
            "--calibration_start_year",
            "1981",
            "--calibration_end_year",
            "2010",
            "--netcdf_precip",
            str(precip_path),
            "--var_name_precip",
            "precip",
            "--output_file_base",
            str(output_base),
            "--multiprocessing",
            "single",
            "--scales",
            scale,
        ]
    )


def test_timeseries_spi_matches_in_process_computation(tmp_path, precips_mm_monthly):
    values = precips_mm_monthly.reshape(-1)
    precip_path = tmp_path / "precip.nc"
    _write_timeseries(precip_path, values)
    output_base = tmp_path / "spi_timeseries"

    main(_spi_arguments(precip_path, output_base))

    expected = indices.spi(
        values=values,
        scale=6,
        distribution=indices.Distribution.gamma,
        data_start_year=_DATA_START_YEAR,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
        periodicity=compute.Periodicity.monthly,
    )
    with xr.open_dataset(tmp_path / "spi_timeseries_spi_gamma_06.nc") as dataset:
        np.testing.assert_allclose(dataset["spi_gamma_06"].values, expected, equal_nan=True)


def test_module_entry_point_finishes_with_worker_processes(tmp_path, precips_mm_monthly):
    """``python -m climate_indices`` sends its workers functions that they can import.

    Before the fix, a spawn or forkserver worker could not find the index function in
    its own ``__main__``, so the task was lost and the command waited forever.
    """
    values = precips_mm_monthly.reshape(-1)
    grid = np.stack([values, values[::-1], values * 2.0, values + 1.0]).reshape(2, 2, -1)
    precip_path = tmp_path / "precip.nc"
    _write_grid(precip_path, grid)
    main(_spi_arguments(precip_path, tmp_path / "single"))

    arguments = _spi_arguments(precip_path, tmp_path / "module")
    arguments[arguments.index("single")] = "all"
    # A file instead of a pipe: after a timeout, leftover workers would keep a pipe open.
    log_path = tmp_path / "module.log"
    with log_path.open("wb") as log:
        try:
            returncode = subprocess.run(
                [sys.executable, "-c", _MODULE_LAUNCHER, *arguments],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=180,
                check=False,
            ).returncode
        except subprocess.TimeoutExpired:
            returncode = None

    assert returncode == 0, f"{returncode=}\n{log_path.read_text(errors='replace')[-4000:]}"
    for distribution in _SPI_DISTRIBUTIONS:
        name = f"spi_{distribution.value}_06"
        with (
            xr.open_dataset(tmp_path / f"single_{name}.nc") as single,
            xr.open_dataset(tmp_path / f"module_{name}.nc") as module,
        ):
            np.testing.assert_array_equal(module[name].values, single[name].values)


def test_file_run_by_its_path_keeps_its_own_main(tmp_path, monkeypatch, capsys):
    """Running a copy of ``__main__.py`` by its path runs that copy, not the installed package."""
    source = Path(inspect.getfile(main)).read_text(encoding="utf-8")
    edited = source.replace("argparse.ArgumentParser()", 'argparse.ArgumentParser(prog="edited-copy")')
    assert edited != source
    copy = tmp_path / "__main__.py"
    copy.write_text(edited, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [str(copy), "--help"])

    with pytest.raises(SystemExit):
        runpy.run_path(str(copy), run_name="__main__")

    assert "edited-copy" in capsys.readouterr().out


def test_pack_flag_is_opt_in_and_packs_spi_to_int16(tmp_path, precips_mm_monthly):
    values = precips_mm_monthly.reshape(-1)
    precip_path = tmp_path / "precip.nc"
    _write_timeseries(precip_path, values)

    main(_spi_arguments(precip_path, tmp_path / "plain"))
    main([*_spi_arguments(precip_path, tmp_path / "packed"), "--pack"])

    with xr.open_dataset(tmp_path / "plain_spi_gamma_06.nc", mask_and_scale=False) as plain:
        assert plain["spi_gamma_06"].dtype == np.dtype("float64")
    with xr.open_dataset(tmp_path / "packed_spi_gamma_06.nc", mask_and_scale=False) as raw:
        variable = raw["spi_gamma_06"]
        assert variable.dtype == np.dtype("int16")
        assert (variable.attrs["valid_min"], variable.attrs["valid_max"]) == (-30900, 30900)
    with (
        xr.open_dataset(tmp_path / "plain_spi_gamma_06.nc") as plain,
        xr.open_dataset(tmp_path / "packed_spi_gamma_06.nc") as packed,
    ):
        np.testing.assert_allclose(packed["spi_gamma_06"].values, plain["spi_gamma_06"].values, atol=5e-5 + 1e-12)
        # history and the provenance record are stamped to the second, and the two
        # runs can straddle a second boundary
        changed = {"history", PROVENANCE_ATTR, "valid_min", "valid_max"}
        assert {k: v for k, v in packed["spi_gamma_06"].attrs.items() if k not in changed} == {
            k: v for k, v in plain["spi_gamma_06"].attrs.items() if k not in changed
        }


@pytest.mark.parametrize("compression", ["zstd", "szip", "blosc_lz4"])
@pytest.mark.parametrize(
    ("option", "h5py_imports"),
    [
        ([], True),
        (["--pack"], True),
        (["--pack"], False),
        (["--chunksizes", "input"], True),
        (["--chunksizes", "input"], False),
    ],
    ids=["none", "pack", "pack-no-h5py", "chunksizes", "chunksizes-no-h5py"],
)
def test_a_compressed_time_coordinate_of_the_input_does_not_stop_the_write(
    tmp_path, monkeypatch, precips_mm_monthly, option, compression, h5py_imports
):
    """The output inherits the input's filter, which the output writer may not support (#2054)."""
    netcdf4 = pytest.importorskip("netCDF4")
    if h5py_imports:
        pytest.importorskip("h5py")
    else:
        # as on Python 3.15, where the installed writer is netCDF4
        monkeypatch.setattr("climate_indices.__main__.hdf5_engine", lambda: "netcdf4")
        monkeypatch.setattr("climate_indices._cli_output.hdf5_engine", lambda: "netcdf4")
    filter_name = compression.partition("_")[0]
    with netcdf4.Dataset(tmp_path / "probe.nc", "w") as probe:
        if not getattr(probe, f"has_{filter_name}_filter")():
            pytest.skip(f"this netCDF4 cannot write {compression}")
    values = precips_mm_monthly.reshape(-1)
    plain_path, precip_path = tmp_path / "plain.nc", tmp_path / "precip.nc"
    _write_timeseries(plain_path, values)
    encoding = {"time": {"compression": compression}, "precip": {"chunksizes": (120,)}}
    with xr.open_dataset(plain_path) as plain:
        plain.to_netcdf(precip_path, engine="netcdf4", encoding=encoding)
    with xr.open_dataset(precip_path, engine="netcdf4") as precip:
        assert precip["time"].encoding[filter_name]

    main([*_spi_arguments(plain_path, tmp_path / "expected"), *option])
    main([*_spi_arguments(precip_path, tmp_path / "filtered"), *option])

    with (
        xr.open_dataset(tmp_path / "expected_spi_gamma_06.nc") as expected,
        xr.open_dataset(tmp_path / "filtered_spi_gamma_06.nc") as filtered,
    ):
        xr.testing.assert_equal(filtered, expected)


# the CLI must not call the deprecated spi_output_attributes on its own SPI path
@pytest.mark.filterwarnings("error::climate_indices.exceptions.ClimateIndicesDeprecationWarning")
@pytest.mark.parametrize("mode", ["classic", "center_of_mass", "mean_zero"])
def test_spi_zero_handling_flag_writes_values_and_metadata(tmp_path, precips_mm_monthly, mode):
    values = precips_mm_monthly.reshape(-1).copy()
    values[::5] = 0.0
    precip_path = tmp_path / "precip.nc"
    _write_timeseries(precip_path, values)
    main([*_spi_arguments(precip_path, tmp_path / "spi", scales=("1",)), "--zero_handling", mode])

    for distribution in _SPI_DISTRIBUTIONS:
        expected = indices.spi(
            values,
            1,
            distribution,
            _DATA_START_YEAR,
            _CALIBRATION_START_YEAR,
            _CALIBRATION_END_YEAR,
            compute.Periodicity.monthly,
            zero_handling=mode,
        )
        name = f"spi_{distribution.value}_01"
        with xr.open_dataset(tmp_path / f"spi_{name}.nc") as dataset:
            output = dataset[name]
            np.testing.assert_allclose(output.values, expected, equal_nan=True)
            assert output.attrs["zero_handling"] == mode
            assert "McKee" in output.attrs["references"]
            if mode != "classic":
                assert ("Stagge" if mode == "center_of_mass" else "Allen") in output.attrs["references"]


def test_zero_handling_help_and_spei_rejection(tmp_path, precips_mm_monthly, capsys):
    with pytest.raises(SystemExit, match="0"):
        main(["--help"])
    assert "--zero_handling {classic,center_of_mass,mean_zero}" in capsys.readouterr().out

    precip_path = tmp_path / "precip.nc"
    _write_timeseries(precip_path, precips_mm_monthly)
    arguments = [*_common_arguments("spei", precip_path, tmp_path / "spei"), "--scales", "1"]
    with pytest.raises(ValueError, match="--zero_handling is not supported for SPEI"):
        main([*arguments, "--zero_handling", "mean_zero"])


@pytest.mark.parametrize(
    ("output_scale", "valid_min", "valid_max"),
    [("probability", 0.0, 1.0), ("bounded", -1.0, 1.0)],
)
def test_timeseries_spi_output_scale(tmp_path, precips_mm_monthly, output_scale, valid_min, valid_max):
    """--output_scale writes the requested scale, its metadata, and its own output name."""
    values = precips_mm_monthly.reshape(-1).copy()
    values.reshape(-1, 12)[::5, :6] = 0.0
    precip_path = tmp_path / "precip.nc"
    _write_timeseries(precip_path, values)
    output_base = tmp_path / "spi_scaled"

    main([*_spi_arguments(precip_path, output_base), "--output_scale", output_scale, "--zero_handling", "mean_zero"])

    expected = indices.spi(
        values=values,
        scale=6,
        distribution=indices.Distribution.gamma,
        data_start_year=_DATA_START_YEAR,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
        periodicity=compute.Periodicity.monthly,
        output_scale=output_scale,
        zero_handling="mean_zero",
    )
    var_name = f"spi_gamma_06_{output_scale}"
    with xr.open_dataset(tmp_path / f"spi_scaled_{var_name}.nc") as dataset:
        written = dataset[var_name]
        np.testing.assert_allclose(written.values, expected, equal_nan=True)
        assert written.attrs["units"] == "1"
        assert written.attrs["valid_min"] == valid_min
        assert written.attrs["valid_max"] == valid_max
        assert written.attrs["climate_indices_variant"] == output_scale
        assert output_scale.replace("_", " ") in written.attrs["long_name"]
        assert written.attrs["zero_handling"] == "mean_zero"
        assert "Allen" in written.attrs["references"]


def test_output_scale_is_rejected_for_a_non_standardized_index(tmp_path, precips_mm_monthly):
    values = precips_mm_monthly.reshape(-1)
    precip_path = tmp_path / "precip.nc"
    _write_timeseries(precip_path, values)

    arguments = [
        *_common_arguments("pnp", precip_path, tmp_path / "pnp"),
        "--scales",
        "6",
        "--output_scale",
        "probability",
    ]
    with pytest.raises(ValueError, match="--output_scale"):
        main(arguments)


def test_gridded_spi_matches_in_process_computation(tmp_path, precips_mm_monthly):
    values = precips_mm_monthly.reshape(-1)
    # offset each grid cell's seasonal cycle so a mis-indexed cell cannot match
    grid = np.stack([np.roll(values, (i * 2 + j) * 3) for i in range(len(_LATITUDES)) for j in range(len(_LONGITUDES))])
    grid = grid.reshape(len(_LATITUDES), len(_LONGITUDES), values.size)
    precip_path = tmp_path / "precip_grid.nc"
    _write_grid(precip_path, grid)
    output_base = tmp_path / "spi_grid"

    main(_spi_arguments(precip_path, output_base))

    with xr.open_dataset(tmp_path / "spi_grid_spi_gamma_06.nc") as dataset:
        written = dataset["spi_gamma_06"].values
        assert written.shape == grid.shape
        np.testing.assert_array_equal(dataset["lat"].values, _LATITUDES)
        np.testing.assert_array_equal(dataset["lon"].values, _LONGITUDES)
        for i in range(len(_LATITUDES)):
            for j in range(len(_LONGITUDES)):
                expected = indices.spi(
                    values=grid[i, j],
                    scale=6,
                    distribution=indices.Distribution.gamma,
                    data_start_year=_DATA_START_YEAR,
                    calibration_year_initial=_CALIBRATION_START_YEAR,
                    calibration_year_final=_CALIBRATION_END_YEAR,
                    periodicity=compute.Periodicity.monthly,
                )
                np.testing.assert_allclose(written[i, j], expected, equal_nan=True, err_msg=f"cell ({i}, {j})")


def test_time_major_gridded_input_is_canonicalized(tmp_path, precips_mm_monthly):
    """
    A grid stored time-first is transposed to the canonical time-last order.

    The shared-array transport stores every time-carrying variable time-last,
    so a time-major input is transposed before the kernels index its time axis,
    and the written output is time-last.
    """
    values = precips_mm_monthly.reshape(-1)
    cells = np.stack([values] * (len(_LATITUDES) * len(_LONGITUDES)), axis=-1)
    precip_path = tmp_path / "precip_time_major.nc"
    _write_time_major_grid(precip_path, cells.reshape(values.size, len(_LATITUDES), len(_LONGITUDES)))

    main(_spi_arguments(precip_path, tmp_path / "spi_time_major"))

    with xr.open_dataset(tmp_path / "spi_time_major_spi_gamma_06.nc") as dataset:
        written = dataset["spi_gamma_06"].values

    assert written.shape == (len(_LATITUDES), len(_LONGITUDES), values.size)
    expected = indices.spi(
        values=values,
        scale=6,
        distribution=indices.Distribution.gamma,
        data_start_year=_DATA_START_YEAR,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
        periodicity=compute.Periodicity.monthly,
    )
    for i in range(len(_LATITUDES)):
        for j in range(len(_LONGITUDES)):
            np.testing.assert_allclose(written[i, j], expected, equal_nan=True, err_msg=f"cell ({i}, {j})")


def test_time_major_divisions_input_is_canonicalized(tmp_path, precips_mm_monthly):
    """A divisions variable stored time-first is transposed and standardized correctly."""
    values = precips_mm_monthly.reshape(-1)
    precip_path = tmp_path / "precip_time_major.nc"
    _write_time_major_divisions(precip_path, values)

    main(_spi_arguments(precip_path, tmp_path / "spi_time_major_divisions"))

    with xr.open_dataset(tmp_path / "spi_time_major_divisions_spi_gamma_06.nc") as dataset:
        written = dataset["spi_gamma_06"].values

    expected = indices.spi(
        values=values,
        scale=6,
        distribution=indices.Distribution.gamma,
        data_start_year=_DATA_START_YEAR,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
        periodicity=compute.Periodicity.monthly,
    )
    assert written.shape == (1, values.size)
    np.testing.assert_allclose(written[0], expected, equal_nan=True)


def test_mixed_order_divisions_companion_is_canonicalized(tmp_path, precips_mm_monthly, pet_thornthwaite_mm):
    """
    A time-major PET companion and a time-last precipitation variable still compute.

    Both are canonicalized to time-last before the shared arrays are filled, so
    mixed-order inputs no longer zip positionally against each other.
    """
    precips = precips_mm_monthly.reshape(-1)
    pet = pet_thornthwaite_mm.reshape(-1)
    precip_path = tmp_path / "precip.nc"
    pet_last = tmp_path / "pet.nc"
    pet_major = tmp_path / "pet_time_major.nc"
    _write_divisions(precip_path, precips)
    _write_divisions(pet_last, pet, var_name="pet")
    _write_time_major_divisions(pet_major, pet, var_name="pet")

    def _run_spei(pet_path, output_base):
        main(
            [
                *_common_arguments("spei", precip_path, output_base),
                "--scales",
                "6",
                "--netcdf_pet",
                str(pet_path),
                "--var_name_pet",
                "pet",
            ]
        )
        with xr.open_dataset(f"{output_base}_spei_gamma_06.nc") as dataset:
            return dataset["spei_gamma_06"].values

    time_last = _run_spei(pet_last, tmp_path / "spei_last")
    time_major = _run_spei(pet_major, tmp_path / "spei_major")
    np.testing.assert_allclose(time_major, time_last, equal_nan=True)


def test_spei_uses_provided_pet_file_and_matches_in_process_computation(
    tmp_path, precips_mm_monthly, pet_thornthwaite_mm
):
    precips = precips_mm_monthly.reshape(-1)
    pet = pet_thornthwaite_mm.reshape(-1)
    precip_path = tmp_path / "precip.nc"
    pet_path = tmp_path / "pet.nc"
    output_base = tmp_path / "spei_divisions"

    # a divisions dataset is used because the grid/divisions dispatch covers
    # the two-array worker path the timeseries shape does not
    _write_divisions(precip_path, precips)
    _write_divisions(pet_path, pet, var_name="pet")
    main(
        [
            *_common_arguments("spei", precip_path, output_base),
            "--scales",
            "6",
            "--netcdf_pet",
            str(pet_path),
            "--var_name_pet",
            "pet",
        ]
    )

    expected = indices.spei(
        precips_mm=precips,
        pet_mm=pet,
        scale=6,
        distribution=indices.Distribution.gamma,
        data_start_year=_DATA_START_YEAR,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
        periodicity=compute.Periodicity.monthly,
    )
    with xr.open_dataset(tmp_path / "spei_divisions_spei_gamma_06.nc") as dataset:
        np.testing.assert_allclose(dataset["spei_gamma_06"].values[0], expected, equal_nan=True)


@pytest.mark.parametrize("pack", [False, True])
@pytest.mark.parametrize(
    ("output_scale", "valid_min", "valid_max"),
    [("probability", 0.0, 1.0), ("bounded", -1.0, 1.0)],
)
def test_spei_output_scale_declares_its_own_range(
    tmp_path, precips_mm_monthly, pet_thornthwaite_mm, output_scale, valid_min, valid_max, pack
):
    precip_path = tmp_path / "precip.nc"
    pet_path = tmp_path / "pet.nc"
    _write_divisions(precip_path, precips_mm_monthly.reshape(-1))
    _write_divisions(pet_path, pet_thornthwaite_mm.reshape(-1), var_name="pet")

    main(
        [
            *_common_arguments("spei", precip_path, tmp_path / "spei_scaled"),
            *("--scales", "6", "--netcdf_pet", str(pet_path), "--var_name_pet", "pet"),
            *("--output_scale", output_scale),
            *(["--pack"] if pack else []),
        ]
    )

    var_name = f"spei_gamma_06_{output_scale}"
    with xr.open_dataset(tmp_path / f"spei_scaled_{var_name}.nc", mask_and_scale=False) as dataset:
        variable = dataset[var_name]
        attrs = variable.attrs
        assert attrs["climate_indices_variant"] == output_scale
        if pack:
            assert variable.dtype == np.dtype("int16")
            assert np.asarray(attrs["valid_min"]).dtype == variable.dtype
            assert np.asarray(attrs["valid_max"]).dtype == variable.dtype
            assert (attrs["valid_min"], attrs["valid_max"]) == (valid_min * 10000, valid_max * 10000)
            stored = variable.values[variable.values != attrs["_FillValue"]]
            assert 1 < stored.max() <= attrs["valid_max"]
            assert stored.min() >= attrs["valid_min"]
        else:
            assert (attrs["valid_min"], attrs["valid_max"]) == (valid_min, valid_max)


@pytest.mark.parametrize("pack_output", [False, True])
def test_spei_with_temperature_input_computes_and_consumes_pet(
    tmp_path, precips_mm_monthly, temps_celsius, pack_output
):
    """A temperature-only SPEI run writes PET as a side effect and consumes it.

    With --pack that PET file stays unpacked, so only the SPEI file is quantized.
    """
    precips = precips_mm_monthly.reshape(-1)
    temps = temps_celsius.reshape(-1)
    precip_path = tmp_path / "precip.nc"
    temp_path = tmp_path / "temp.nc"
    output_base = tmp_path / "spei_temp_only"

    _write_divisions(precip_path, precips)
    _write_divisions(temp_path, temps, var_name="temp", units="degrees_celsius")
    main(
        [
            *_common_arguments("spei", precip_path, output_base),
            "--scales",
            "6",
            "--netcdf_temp",
            str(temp_path),
            "--var_name_temp",
            "temp",
            *(["--pack"] if pack_output else []),
        ]
    )

    pet_path = tmp_path / "spei_temp_only_pet_thornthwaite.nc"
    assert pet_path.exists()
    with xr.open_dataset(pet_path) as dataset:
        assert dataset["pet_thornthwaite"].encoding["dtype"] == np.dtype("float64")
        pet = dataset["pet_thornthwaite"].values[0]
        # Thornthwaite is never negative and has no physical maximum
        assert dataset["pet_thornthwaite"].attrs["valid_min"] == 0.0
        assert "valid_max" not in dataset["pet_thornthwaite"].attrs

    expected = indices.spei(
        precips_mm=precips,
        pet_mm=pet,
        scale=6,
        distribution=indices.Distribution.gamma,
        data_start_year=_DATA_START_YEAR,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
        periodicity=compute.Periodicity.monthly,
    )
    with xr.open_dataset(tmp_path / "spei_temp_only_spei_gamma_06.nc") as dataset:
        written = dataset["spei_gamma_06"]
        assert written.encoding["dtype"] == np.dtype("int16" if pack_output else "float64")
        np.testing.assert_allclose(written.values[0], expected, atol=5e-5 + 1e-12 if pack_output else 0, equal_nan=True)
        entry = CF_METADATA["spei"]
        assert written.attrs["long_name"] == entry["long_name"]
        assert written.attrs["units"] == entry["units"]
        assert written.attrs["valid_min"] == (-30900 if pack_output else -3.09)
        assert written.attrs["valid_max"] == (30900 if pack_output else 3.09)


def _fine_grid(values, first_factor, last_factor):
    """Scale a series differently in every cell of the fine grid, so a misplaced row cannot match."""
    shape = (_FINE_LATITUDES.size, _FINE_LONGITUDES.size, 1)
    return values.reshape(-1) * np.linspace(first_factor, last_factor, shape[0] * shape[1]).reshape(shape)


def _spei_arguments(precip_path, output_base, kind, companion_path) -> list[str]:
    return [
        *_common_arguments("spei", precip_path, output_base),
        *("--scales", "6", f"--netcdf_{kind}", str(companion_path), f"--var_name_{kind}", kind),
    ]


def _assert_spei_on_grid(path, precips, pet, lat, lon) -> None:
    """Compare a gridded SPEI-6 file with the library's values, and its coordinates with those given."""
    with xr.open_dataset(path) as dataset:
        np.testing.assert_array_equal(dataset["lat"].values, lat)
        np.testing.assert_array_equal(dataset["lon"].values, lon)
        written = dataset["spei_gamma_06"].transpose("lat", "lon", "time").values
    for cell in np.ndindex(written.shape[:2]):
        expected = indices.spei(
            precips_mm=precips[cell],
            pet_mm=pet[cell],
            scale=6,
            distribution=indices.Distribution.gamma,
            data_start_year=_DATA_START_YEAR,
            calibration_year_initial=_CALIBRATION_START_YEAR,
            calibration_year_final=_CALIBRATION_END_YEAR,
            periodicity=compute.Periodicity.monthly,
        )
        np.testing.assert_allclose(written[cell], expected, equal_nan=True, err_msg=f"cell {cell}")


@pytest.mark.parametrize("descending", [False, True], ids=["ascending", "descending"])
@pytest.mark.parametrize("rounded_dims", [("lat",), ("lon",), ("lat", "lon")], ids="-".join)
@pytest.mark.parametrize(("rounded_file", "rounding"), [("pet", "float32"), ("pet", "shifted"), ("precip", "float32")])
def test_spei_uses_the_precipitation_grid_when_coordinates_differ_by_rounding(
    tmp_path, precips_mm_monthly, pet_thornthwaite_mm, rounded_file, rounding, rounded_dims, descending
):
    """Validation accepts such files, so the computation must not treat them as two grids (#2100)."""
    precips = _fine_grid(precips_mm_monthly, 0.8, 1.2)
    pet = _fine_grid(pet_thornthwaite_mm, 1.3, 0.7)
    exact = {"lat": _FINE_LATITUDES[::-1] if descending else _FINE_LATITUDES, "lon": _FINE_LONGITUDES}
    rounded = {
        dim: values.astype("float32") if rounding == "float32" else values + 1e-6
        for dim, values in exact.items()
        if dim in rounded_dims
    }
    coords = {"precip": exact, "pet": exact} | {rounded_file: exact | rounded}
    _write_grid(tmp_path / "precip.nc", precips, **coords["precip"])
    _write_grid(tmp_path / "pet.nc", pet, var_name="pet", **coords["pet"])

    main(_spei_arguments(tmp_path / "precip.nc", tmp_path / "out", "pet", tmp_path / "pet.nc"))

    _assert_spei_on_grid(tmp_path / "out_spei_gamma_06.nc", precips, pet, **coords["precip"])


def test_spei_provenance_records_each_file_with_its_own_coordinates(tmp_path, precips_mm_monthly, pet_thornthwaite_mm):
    """The PET values move to the precipitation grid, but the record describes the file as it was read."""
    rounded = {"lat": _FINE_LATITUDES.astype("float32"), "lon": _FINE_LONGITUDES.astype("float32")}
    precips = _fine_grid(precips_mm_monthly, 0.8, 1.2)
    _write_grid(tmp_path / "precip.nc", precips, lat=_FINE_LATITUDES, lon=_FINE_LONGITUDES)
    _write_grid(tmp_path / "pet.nc", _fine_grid(pet_thornthwaite_mm, 1.3, 0.7), var_name="pet", **rounded)

    main(_spei_arguments(tmp_path / "precip.nc", tmp_path / "out", "pet", tmp_path / "pet.nc"))

    with xr.open_dataset(tmp_path / "out_spei_gamma_06.nc") as dataset:
        record = read_provenance(dataset["spei_gamma_06"])
    assert record is not None
    recorded = {entry["role"]: entry["coordinates"] for entry in record["inputs"]}
    for role, coords in (("precipitation", {"lat": _FINE_LATITUDES, "lon": _FINE_LONGITUDES}), ("pet", rounded)):
        for dim, values in coords.items():
            ends = (recorded[role][dim]["first"], recorded[role][dim]["last"])
            assert ends == (float(values[0]), float(values[-1])), f"{role} {dim}"


def test_spei_from_a_temperature_file_whose_coordinates_differ_by_rounding(tmp_path, precips_mm_monthly, temps_celsius):
    """The PET file written first keeps the temperature file's coordinates, so SPEI meets the difference."""
    precips = _fine_grid(precips_mm_monthly, 0.8, 1.2)
    _write_grid(tmp_path / "precip.nc", precips, lat=_FINE_LATITUDES, lon=_FINE_LONGITUDES)
    _write_grid(
        tmp_path / "temp.nc",
        _fine_grid(temps_celsius, 1.1, 0.9),
        var_name="temp",
        units="degrees_celsius",
        lat=_FINE_LATITUDES.astype("float32"),
        lon=_FINE_LONGITUDES.astype("float32"),
    )

    main(_spei_arguments(tmp_path / "precip.nc", tmp_path / "out", "temp", tmp_path / "temp.nc"))

    with xr.open_dataset(tmp_path / "out_pet_thornthwaite.nc") as dataset:
        pet = dataset["pet_thornthwaite"].transpose("lat", "lon", "time").values
    _assert_spei_on_grid(tmp_path / "out_spei_gamma_06.nc", precips, pet, _FINE_LATITUDES, _FINE_LONGITUDES)


def test_spei_ignores_an_unused_dimension_whose_length_differs_between_the_files(
    tmp_path, precips_mm_monthly, pet_thornthwaite_mm
):
    """Only the grid is taken from the precipitation file; other dimensions may still differ."""
    precips = _fine_grid(precips_mm_monthly, 0.8, 1.2)
    pet = _fine_grid(pet_thornthwaite_mm, 1.3, 0.7)
    _write_grid(tmp_path / "precip.nc", precips, lat=_FINE_LATITUDES, lon=_FINE_LONGITUDES)
    _write_grid(tmp_path / "pet.nc", pet, var_name="pet", lat=_FINE_LATITUDES.astype("float32"), lon=_FINE_LONGITUDES)
    for name, levels in (("precip", 3), ("pet", 5)):
        unused = xr.Dataset({f"{name}_levels": ("level", np.zeros(levels))}, coords={"level": np.arange(levels)})
        unused.to_netcdf(tmp_path / f"{name}.nc", mode="a")

    main(_spei_arguments(tmp_path / "precip.nc", tmp_path / "out", "pet", tmp_path / "pet.nc"))

    _assert_spei_on_grid(tmp_path / "out_spei_gamma_06.nc", precips, pet, _FINE_LATITUDES, _FINE_LONGITUDES)


def test_spei_adds_no_coordinates_to_a_grid_that_stores_none(tmp_path, precips_mm_monthly, pet_thornthwaite_mm):
    for name, values in (("precip", precips_mm_monthly), ("pet", pet_thornthwaite_mm)):
        grid = np.tile(values.reshape(-1), (3, 2, 1))
        xr.Dataset(
            {name: (("lat", "lon", "time"), grid, {"units": "mm"})}, coords={"time": _months(grid.shape[-1])}
        ).to_netcdf(tmp_path / f"{name}.nc")

    main(_spei_arguments(tmp_path / "precip.nc", tmp_path / "out", "pet", tmp_path / "pet.nc"))

    with xr.open_dataset(tmp_path / "out_spei_gamma_06.nc") as dataset:
        assert set(dataset.coords) == {"time"}
        assert dataset["spei_gamma_06"].notnull().any("time").all()


@pytest.mark.parametrize(
    ("shifted", "message"), [("lat", "non-matching latitudes"), ("lon", "non-matching longitudes")]
)
def test_a_pet_grid_shifted_by_half_a_cell_is_rejected(
    tmp_path, precips_mm_monthly, pet_thornthwaite_mm, shifted, message
):
    """The precipitation grid replaces the PET grid, so validation must stop a grid that really differs."""
    coords = {"lat": _FINE_LATITUDES, "lon": _FINE_LONGITUDES}
    _write_grid(tmp_path / "precip.nc", _fine_grid(precips_mm_monthly, 0.8, 1.2), **coords)
    coords[shifted] = coords[shifted] + 0.05
    _write_grid(tmp_path / "pet.nc", _fine_grid(pet_thornthwaite_mm, 1.3, 0.7), var_name="pet", **coords)
    arguments = _spei_arguments(tmp_path / "precip.nc", tmp_path / "out", "pet", tmp_path / "pet.nc")

    with pytest.raises(ValueError, match=message):
        main(arguments)

    assert not list(tmp_path.glob("out*"))


@pytest.mark.parametrize(
    "displace", [lambda values: values + 0.0001, lambda values: values[::-1]], ids=["shift", "flip"]
)
@pytest.mark.parametrize(
    ("displaced", "message"), [("lat", "non-matching latitudes"), ("lon", "non-matching longitudes")]
)
def test_a_pet_grid_displaced_by_whole_cells_is_rejected_on_a_very_fine_grid(
    tmp_path, precips_mm_monthly, pet_thornthwaite_mm, displaced, message, displace
):
    """Inputs are paired by position, so a file whose rows are other cells must not pass as rounding."""
    coords = {"lat": _TEN_METER_LATITUDES, "lon": _TEN_METER_LONGITUDES}
    _write_grid(tmp_path / "precip.nc", _fine_grid(precips_mm_monthly, 0.8, 1.2), **coords)
    coords[displaced] = displace(coords[displaced])
    _write_grid(tmp_path / "pet.nc", _fine_grid(pet_thornthwaite_mm, 1.3, 0.7), var_name="pet", **coords)
    arguments = _spei_arguments(tmp_path / "precip.nc", tmp_path / "out", "pet", tmp_path / "pet.nc")

    with pytest.raises(ValueError, match=message):
        main(arguments)

    assert not list(tmp_path.glob("out*"))


@pytest.mark.parametrize(
    ("reference", "other", "expected"),
    [
        pytest.param(40.05 + 0.1 * np.arange(50), np.float32, True, id="float32-0.1deg"),
        pytest.param(40.05 + np.arange(50) / 120, np.float32, True, id="float32-30arcsec"),
        pytest.param(-99.95 + 0.0005 * np.arange(50), np.float32, True, id="float32-0.0005deg"),
        pytest.param(-99.95 + 0.0001 * np.arange(50), np.float32, True, id="float32-0.0001deg"),
        pytest.param(np.array([40.05]), np.float32, True, id="float32-single"),
        pytest.param(np.array([40.05, 40.15]), lambda values: values[:1], False, id="fewer-cells"),
        pytest.param(np.array([40.05]), lambda values: np.repeat(values, 2), False, id="more-cells"),
    ],
)
def test_same_cells_accepts_rounding_only(reference, other, expected):
    other = other(reference)
    assert _same_cells(reference=reference, other=other) is expected
    # either file may be the rounded one
    assert _same_cells(reference=other, other=reference) is expected


def _length_in(values_inches, units):
    """Express values known in inches under the given length unit label."""
    return values_inches if units in ("inches", None) else values_inches * 25.4


@pytest.mark.parametrize("precip_units", ["mm", "inches"])
@pytest.mark.parametrize("awc_units", ["mm", "millimeters", "inches", None])
def test_palmers_writes_all_five_outputs_matching_in_process_computation(
    tmp_path, precips_mm_monthly, pet_thornthwaite_mm, palmer_awcs, precip_units, awc_units
):
    precips = precips_mm_monthly.reshape(-1)
    pet = pet_thornthwaite_mm.reshape(-1)
    awc = palmer_awcs[_DIVISION]
    precip_path = tmp_path / "precip.nc"
    pet_path = tmp_path / "pet.nc"
    awc_path = tmp_path / "awc.nc"
    # both labelings describe the same physical inputs, so the computed indices
    # must match the in-process computation on the inches palmer.pdsi() takes
    _write_divisions(precip_path, _length_in(precips / 25.4, precip_units), units=precip_units)
    _write_divisions(pet_path, _length_in(pet / 25.4, precip_units), var_name="pet", units=precip_units)
    awc_attrs = {} if awc_units is None else {"units": awc_units}
    xr.Dataset(
        {"awc": ("division", np.array([_length_in(awc, awc_units)]), awc_attrs)},
        coords={"division": [_DIVISION]},
    ).to_netcdf(awc_path)
    output_base = tmp_path / "palmers"

    main(
        [
            *_common_arguments("palmers", precip_path, output_base),
            "--netcdf_pet",
            str(pet_path),
            "--var_name_pet",
            "pet",
            "--netcdf_awc",
            str(awc_path),
            "--var_name_awc",
            "awc",
        ]
    )

    expected_pdsi, expected_phdi, expected_pmdi, expected_zindex, _ = palmer.pdsi(
        precips / 25.4,
        pet / 25.4,
        awc,
        _DATA_START_YEAR,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_END_YEAR,
    )
    expected_scpdsi = palmer.scpdsi(
        precips / 25.4,
        pet / 25.4,
        awc,
        _DATA_START_YEAR,
        _CALIBRATION_START_YEAR,
        _CALIBRATION_END_YEAR,
    )[0]
    registry_keys = {"pdsi": "pdsi", "phdi": "phdi", "pmdi": "pmdi", "zindex": "z_index"}
    for variable_name, expected in [
        ("pdsi", expected_pdsi),
        ("phdi", expected_phdi),
        ("pmdi", expected_pmdi),
        ("zindex", expected_zindex),
        ("scpdsi", expected_scpdsi),
    ]:
        with xr.open_dataset(tmp_path / f"palmers_{variable_name}.nc") as dataset:
            written = dataset[variable_name]
            np.testing.assert_allclose(written.values[0], expected, equal_nan=True)
            if variable_name in registry_keys:
                entry = CF_METADATA[registry_keys[variable_name]]
                assert written.attrs["long_name"] == entry["long_name"]
                assert written.attrs["units"] == entry["units"]
                assert written.attrs["references"] == entry["references"]

    # No Palmer output declares a valid range: NCEI's own PDSI/PHDI/PMDI reach 13.79 and its
    # Z-index 19.74, so a CF reader honouring valid_max would mask the wettest months.
    for variable_name in ("pdsi", "phdi", "pmdi", "zindex", "scpdsi"):
        with xr.open_dataset(tmp_path / f"palmers_{variable_name}.nc") as dataset:
            assert not {"valid_min", "valid_max", "valid_range"} & dataset[variable_name].attrs.keys()

    with xr.open_dataset(tmp_path / "palmers_scpdsi.nc") as dataset:
        attrs = dataset["scpdsi"].attrs
        entry = CF_METADATA["scpdsi"]
        assert attrs["long_name"] == entry["long_name"]
        assert attrs["units"] == entry["units"]
        assert attrs["references"] == entry["references"]
        assert attrs["description"] == entry["description"]
        assert attrs["climate_indices_version"]
        assert "scPDSI" in attrs["history"]

    # the CLI exposes all five Palmer outputs, including the self-calibrating scPDSI
    assert {path.name for path in tmp_path.glob("palmers_*.nc")} == {
        "palmers_pdsi.nc",
        "palmers_phdi.nc",
        "palmers_pmdi.nc",
        "palmers_zindex.nc",
        "palmers_scpdsi.nc",
    }


def test_palmers_leaves_a_grid_cell_with_an_undeclared_awc_fill_value_missing(
    tmp_path, precips_mm_monthly, pet_thornthwaite_mm, palmer_awcs
):
    """An AWC file whose -9999 is not declared as ``_FillValue`` reaches the kernel as a number."""
    precips = precips_mm_monthly.reshape(-1) / 25.4
    pet = pet_thornthwaite_mm.reshape(-1) / 25.4
    awc = palmer_awcs[_DIVISION]
    precip_path = tmp_path / "precip.nc"
    pet_path = tmp_path / "pet.nc"
    awc_path = tmp_path / "awc.nc"
    _write_grid(precip_path, np.tile(precips, (2, 2, 1)), units="inches")
    _write_grid(pet_path, np.tile(pet, (2, 2, 1)), var_name="pet", units="inches")
    xr.Dataset(
        {"awc": (("lat", "lon"), [[awc, -9999.0], [awc, awc]], {"units": "inches"})},
        coords={"lat": _LATITUDES, "lon": _LONGITUDES},
    ).to_netcdf(awc_path, encoding={"awc": {"_FillValue": None}})

    main(
        [
            *_common_arguments("palmers", precip_path, tmp_path / "palmers"),
            "--netcdf_pet",
            str(pet_path),
            "--var_name_pet",
            "pet",
            "--netcdf_awc",
            str(awc_path),
            "--var_name_awc",
            "awc",
        ]
    )

    years = (_DATA_START_YEAR, _CALIBRATION_START_YEAR, _CALIBRATION_END_YEAR)
    for variable_name, expected in [
        ("pdsi", palmer.pdsi(precips, pet, awc, *years)[0]),
        ("scpdsi", palmer.scpdsi(precips, pet, awc, *years)[0]),
    ]:
        with xr.open_dataset(tmp_path / f"palmers_{variable_name}.nc") as dataset:
            written = dataset[variable_name].transpose("lat", "lon", "time").values
        # only the months the record has not reached yet
        np.testing.assert_array_equal(np.isnan(expected), np.isnan(precips))
        assert np.isnan(written[0, 1]).all()
        for lat, lon in ((0, 0), (1, 0), (1, 1)):
            np.testing.assert_allclose(written[lat, lon], expected, equal_nan=True)


def test_palmers_uses_the_precipitation_grid_when_coordinates_differ_by_rounding(
    tmp_path, precips_mm_monthly, pet_thornthwaite_mm, palmer_awcs
):
    """PET and AWC files with float32 coordinates used to stop the run on a reshape error (#2100)."""
    precips = _fine_grid(precips_mm_monthly, 0.8, 1.2) / 25.4
    pet = _fine_grid(pet_thornthwaite_mm, 1.3, 0.7) / 25.4
    awc = palmer_awcs[_DIVISION] * np.linspace(0.6, 1.4, 6).reshape(3, 2)
    rounded = {"lat": _FINE_LATITUDES.astype("float32"), "lon": _FINE_LONGITUDES.astype("float32")}
    awc_path = tmp_path / "awc.nc"
    _write_grid(tmp_path / "precip.nc", precips, units="inches", lat=_FINE_LATITUDES, lon=_FINE_LONGITUDES)
    _write_grid(tmp_path / "pet.nc", pet, var_name="pet", units="inches", **rounded)
    xr.Dataset({"awc": (("lat", "lon"), awc, {"units": "inches"})}, coords=rounded).to_netcdf(awc_path)

    main(
        [
            *_common_arguments("palmers", tmp_path / "precip.nc", tmp_path / "palmers"),
            *("--netcdf_pet", str(tmp_path / "pet.nc"), "--var_name_pet", "pet"),
            *("--netcdf_awc", str(awc_path), "--var_name_awc", "awc"),
        ]
    )

    years = (_DATA_START_YEAR, _CALIBRATION_START_YEAR, _CALIBRATION_END_YEAR)
    for variable_name, compute_index in (("pdsi", palmer.pdsi), ("scpdsi", palmer.scpdsi)):
        with xr.open_dataset(tmp_path / f"palmers_{variable_name}.nc") as dataset:
            np.testing.assert_array_equal(dataset["lat"].values, _FINE_LATITUDES)
            np.testing.assert_array_equal(dataset["lon"].values, _FINE_LONGITUDES)
            written = dataset[variable_name].transpose("lat", "lon", "time").values
        for cell in np.ndindex(awc.shape):
            expected = compute_index(precips[cell], pet[cell], awc[cell], *years)[0]
            np.testing.assert_allclose(written[cell], expected, equal_nan=True, err_msg=f"{variable_name} cell {cell}")


def test_palmers_rejects_an_awc_grid_shifted_by_one_cell_on_a_very_fine_grid(
    tmp_path, precips_mm_monthly, pet_thornthwaite_mm
):
    """AWC is read by position, so a shifted file would give each cell its neighbor's capacity."""
    coords = {"lat": _TEN_METER_LATITUDES, "lon": _TEN_METER_LONGITUDES}
    _write_grid(tmp_path / "precip.nc", _fine_grid(precips_mm_monthly, 0.8, 1.2), **coords)
    _write_grid(tmp_path / "pet.nc", _fine_grid(pet_thornthwaite_mm, 1.3, 0.7), var_name="pet", **coords)
    shifted = coords | {"lat": _TEN_METER_LATITUDES + 0.0001}
    awc = xr.Dataset({"awc": (("lat", "lon"), np.full((3, 2), 5.0), {"units": "inches"})}, coords=shifted)
    awc.to_netcdf(tmp_path / "awc.nc")
    arguments = [
        *_common_arguments("palmers", tmp_path / "precip.nc", tmp_path / "palmers"),
        *("--netcdf_pet", str(tmp_path / "pet.nc"), "--var_name_pet", "pet"),
        *("--netcdf_awc", str(tmp_path / "awc.nc"), "--var_name_awc", "awc"),
    ]

    with pytest.raises(ValueError, match="Precipitation and AWC variables contain non-matching latitudes"):
        main(arguments)

    assert not list(tmp_path.glob("palmers*"))


def test_palmers_rejects_an_awc_variable_with_unsupported_units(
    tmp_path, precips_mm_monthly, pet_thornthwaite_mm, palmer_awcs
):
    precip_path = tmp_path / "precip.nc"
    pet_path = tmp_path / "pet.nc"
    awc_path = tmp_path / "awc.nc"
    _write_divisions(precip_path, precips_mm_monthly.reshape(-1))
    _write_divisions(pet_path, pet_thornthwaite_mm.reshape(-1), var_name="pet")
    xr.Dataset(
        {"awc": ("division", np.array([palmer_awcs[_DIVISION]]), {"units": "kg m-2"})},
        coords={"division": [_DIVISION]},
    ).to_netcdf(awc_path)

    arguments = [
        *_common_arguments("palmers", precip_path, tmp_path / "palmers"),
        "--netcdf_pet",
        str(pet_path),
        "--var_name_pet",
        "pet",
        "--netcdf_awc",
        str(awc_path),
        "--var_name_awc",
        "awc",
    ]

    with pytest.raises(ValueError, match="Unsupported available water capacity units"):
        main(arguments)

    assert not list(tmp_path.glob("palmers_*"))


@pytest.mark.parametrize("rate_units", ["mm/day", "mm day-1", "kg m-2 s-1"])
@pytest.mark.parametrize("rate_variable", ["precip", "pet"])
def test_palmers_rejects_a_daily_rate_label(
    tmp_path, precips_mm_monthly, pet_thornthwaite_mm, palmer_awcs, rate_variable, rate_units
):
    """A per-day rate is not the monthly depth Palmer takes, whichever input carries it."""
    precip_path = tmp_path / "precip.nc"
    pet_path = tmp_path / "pet.nc"
    awc_path = tmp_path / "awc.nc"
    precip_units = rate_units if rate_variable == "precip" else "mm"
    pet_units = rate_units if rate_variable == "pet" else "mm"
    _write_divisions(precip_path, precips_mm_monthly.reshape(-1), units=precip_units)
    _write_divisions(pet_path, pet_thornthwaite_mm.reshape(-1), var_name="pet", units=pet_units)
    xr.Dataset(
        {"awc": ("division", np.array([palmer_awcs[_DIVISION]]), {"units": "inches"})},
        coords={"division": [_DIVISION]},
    ).to_netcdf(awc_path)

    arguments = [
        *_common_arguments("palmers", precip_path, tmp_path / "palmers"),
        "--netcdf_pet",
        str(pet_path),
        "--var_name_pet",
        "pet",
        "--netcdf_awc",
        str(awc_path),
        "--var_name_awc",
        "awc",
    ]

    with pytest.raises(InvalidArgumentError, match="per-day rate"):
        main(arguments)

    assert not list(tmp_path.glob("palmers_*"))


_REQUIRED_CALIBRATION_INDICES = ("spi", "spei", "pnp", "palmers", "all", "scaled")
_CALIBRATION_YEAR_CASES = (
    pytest.param(
        (), "Missing the required --calibration_start_year and --calibration_end_year arguments", id="no-years"
    ),
    pytest.param(
        ("--calibration_start_year", str(_CALIBRATION_START_YEAR)),
        "Missing the required --calibration_end_year argument",
        id="only-start-year",
    ),
    pytest.param(
        ("--calibration_end_year", str(_CALIBRATION_END_YEAR)),
        "Missing the required --calibration_start_year argument",
        id="only-end-year",
    ),
)


@pytest.fixture
def calibration_input_files(tmp_path, precips_mm_monthly, pet_thornthwaite_mm, palmer_awcs):
    precip_path = tmp_path / "precip.nc"
    pet_path = tmp_path / "pet.nc"
    awc_path = tmp_path / "awc.nc"
    _write_divisions(precip_path, precips_mm_monthly.reshape(-1))
    _write_divisions(pet_path, pet_thornthwaite_mm.reshape(-1), var_name="pet")
    xr.Dataset(
        {"awc": ("division", [palmer_awcs[_DIVISION]])},
        coords={"division": [_DIVISION]},
    ).to_netcdf(awc_path)
    return precip_path, pet_path, awc_path


def _calibration_test_arguments(index, precip_path, pet_path, awc_path, output_base, years):
    arguments = [
        "--index",
        index,
        "--periodicity",
        "monthly",
        "--netcdf_precip",
        str(precip_path),
        "--var_name_precip",
        "precip",
        "--output_file_base",
        str(output_base),
        "--multiprocessing",
        "single",
        *years,
    ]
    if index in ("spi", "spei", "pnp", "all", "scaled"):
        arguments += ["--scales", "1"]
    if index in ("spei", "palmers", "all", "scaled"):
        arguments += ["--netcdf_pet", str(pet_path), "--var_name_pet", "pet"]
    if index in ("palmers", "all"):
        arguments += ["--netcdf_awc", str(awc_path), "--var_name_awc", "awc"]
    return arguments


@pytest.mark.parametrize("index", _REQUIRED_CALIBRATION_INDICES)
@pytest.mark.parametrize(("years", "message"), _CALIBRATION_YEAR_CASES)
def test_required_calibration_years_are_checked_before_computation(
    tmp_path, calibration_input_files, index, years, message
):
    """Indices that need a calibration period name the missing year flags instead of raising TypeError."""
    precip_path, pet_path, awc_path = calibration_input_files
    output_base = tmp_path / "out"
    arguments = _calibration_test_arguments(index, precip_path, pet_path, awc_path, output_base, years)

    with pytest.raises(ValueError) as error:
        main(arguments)

    assert str(error.value) == message
    assert not list(tmp_path.glob("out*"))


def test_missing_calibration_years_are_reported_before_input_is_opened(tmp_path):
    """A missing calibration year is reported without opening the input path."""
    arguments = [
        "--index",
        "spi",
        "--periodicity",
        "monthly",
        "--netcdf_precip",
        str(tmp_path / "does_not_exist.nc"),
        "--var_name_precip",
        "precip",
        "--output_file_base",
        str(tmp_path / "out"),
        "--scales",
        "1",
    ]

    with pytest.raises(ValueError) as error:
        main(arguments)

    assert str(error.value) == "Missing the required --calibration_start_year and --calibration_end_year arguments"
    assert not list(tmp_path.glob("out*"))


def test_invalid_scale_raises_and_writes_no_output(tmp_path, precips_mm_monthly):
    precip_path = tmp_path / "precip.nc"
    _write_timeseries(precip_path, precips_mm_monthly.reshape(-1))
    output_base = tmp_path / "no_output"

    arguments = _spi_arguments(precip_path, output_base, scales=("-6",))

    with pytest.raises(ValueError, match="negative scale"):
        main(arguments)

    assert not list(tmp_path.glob("no_output*"))


def test_output_carries_cf_metadata_and_coordinates(tmp_path, precips_mm_monthly):
    precip_path = tmp_path / "precip.nc"
    _write_divisions(precip_path, precips_mm_monthly)
    output_base = tmp_path / "spi_metadata"

    main(_spi_arguments(precip_path, output_base))

    # the CLI computes every distribution, so both output files must exist
    assert (tmp_path / "spi_metadata_spi_pearson_06.nc").is_file()

    with xr.open_dataset(tmp_path / "spi_metadata_spi_gamma_06.nc") as dataset:
        variable = dataset["spi_gamma_06"]
        assert list(dataset.data_vars) == ["spi_gamma_06"]
        assert variable.dims == ("division", "time")
        entry = CF_METADATA["spi"]
        assert variable.attrs["long_name"] == entry["long_name"]
        assert variable.attrs["units"] == entry["units"]
        assert variable.attrs["references"].startswith(entry["references"])
        assert variable.attrs["climate_indices_version"]
        assert "SPI" in variable.attrs["history"]
        assert variable.attrs["scale"] == 6
        assert variable.attrs["distribution"] == "gamma"
        assert variable.attrs["valid_min"] == -3.09
        assert variable.attrs["valid_max"] == 3.09
        assert variable.attrs["zero_handling"] == "classic"
        assert dataset["division"].values.tolist() == [_DIVISION]
        np.testing.assert_array_equal(dataset["time"].values, _months(precips_mm_monthly.size).values)


def test_pnp_matches_in_process_computation(tmp_path, precips_mm_monthly):
    values = precips_mm_monthly.reshape(-1)
    precip_path = tmp_path / "precip.nc"
    _write_timeseries(precip_path, values)
    output_base = tmp_path / "pnp_timeseries"

    main([*_common_arguments("pnp", precip_path, output_base), "--scales", "6"])

    expected = indices.percentage_of_normal(
        values,
        scale=6,
        data_start_year=_DATA_START_YEAR,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
        periodicity=compute.Periodicity.monthly,
    )
    with xr.open_dataset(tmp_path / "pnp_timeseries_pnp_06.nc") as dataset:
        written = dataset["pnp_06"]
        np.testing.assert_allclose(written.values, expected, equal_nan=True)
        assert written.attrs["long_name"] == CF_METADATA["pnp"]["long_name"]
        assert written.attrs["units"] == CF_METADATA["pnp"]["units"]


@pytest.mark.parametrize(
    "pack, peak, dtype", [(False, 20.0, "float64"), (True, 20.0, "int16"), (True, 20000.0, "float32")]
)
def test_pnp_ratio_metadata_and_packing(tmp_path: Path, pack: bool, peak: float, dtype: str) -> None:
    """CLI metadata does not mask ratios that the kernel preserves."""
    values = np.full((2011 - _DATA_START_YEAR + 1) * 12, 10.0)
    values[-5:] = [-5.0, 0.0, 5.0, 10.0, peak]
    precip_path = tmp_path / "precip.nc"
    _write_timeseries(precip_path, values)
    arguments = [*_common_arguments("pnp", precip_path, tmp_path / "ratios"), "--scales", "1"]
    if pack:
        arguments.append("--pack")
    main(arguments)

    with xr.open_dataset(tmp_path / "ratios_pnp_01.nc") as dataset:
        written = dataset["pnp_01"]
        # These ratios are exactly representable in every selected encoding.
        np.testing.assert_array_equal(written.values[-5:], [-0.5, 0.0, 0.5, 1.0, peak / 10.0])
        assert written.attrs["units"] == "1"
        assert "ratio; 1 = 100%" in written.attrs["long_name"]
        assert not {"valid_min", "valid_max", "valid_range"} & written.attrs.keys()
        assert written.encoding["dtype"] == np.dtype(dtype)


def test_all_runs_each_index_into_its_own_output(tmp_path, precips_mm_monthly, pet_thornthwaite_mm, palmer_awcs):
    """`all` runs SPI, SPEI, PNP, and Palmers, skipping PET when one is provided."""
    precips = precips_mm_monthly.reshape(-1)
    pet = pet_thornthwaite_mm.reshape(-1)
    precip_path = tmp_path / "precip.nc"
    pet_path = tmp_path / "pet.nc"
    awc_path = tmp_path / "awc.nc"
    _write_divisions(precip_path, precips)
    _write_divisions(pet_path, pet, var_name="pet")
    xr.Dataset(
        {"awc": ("division", [palmer_awcs[_DIVISION]])},
        coords={"division": [_DIVISION]},
    ).to_netcdf(awc_path)
    output_base = tmp_path / "all"

    main(
        [
            *_common_arguments("all", precip_path, output_base),
            "--scales",
            "1",
            "--netcdf_pet",
            str(pet_path),
            "--var_name_pet",
            "pet",
            "--netcdf_awc",
            str(awc_path),
            "--var_name_awc",
            "awc",
        ]
    )

    # SPI and SPEI run once per scale and distribution, PNP once per scale, and
    # Palmers once into its five outputs; no PET file is written because the
    # provided PET input is used instead
    assert {path.name for path in tmp_path.glob("all_*.nc")} == {
        "all_spi_gamma_01.nc",
        "all_spi_pearson_01.nc",
        "all_spei_gamma_01.nc",
        "all_spei_gev_01.nc",
        "all_spei_loglogistic_01.nc",
        "all_spei_pearson_01.nc",
        "all_pnp_01.nc",
        "all_pdsi.nc",
        "all_phdi.nc",
        "all_pmdi.nc",
        "all_zindex.nc",
        "all_scpdsi.nc",
    }

    # the gev output is a fitted index, not an empty field
    with xr.open_dataset(tmp_path / "all_spei_gev_01.nc") as gev:
        assert np.isfinite(gev["spei_gev_01"].values).any()

    expected_pnp = indices.percentage_of_normal(
        precips,
        scale=1,
        data_start_year=_DATA_START_YEAR,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
        periodicity=compute.Periodicity.monthly,
    )
    with xr.open_dataset(tmp_path / "all_pnp_01.nc") as dataset:
        np.testing.assert_allclose(dataset["pnp_01"].values[0], expected_pnp, equal_nan=True)

    expected_spi = indices.spi(
        values=precips,
        scale=1,
        distribution=indices.Distribution.gamma,
        data_start_year=_DATA_START_YEAR,
        calibration_year_initial=_CALIBRATION_START_YEAR,
        calibration_year_final=_CALIBRATION_END_YEAR,
        periodicity=compute.Periodicity.monthly,
    )
    with xr.open_dataset(tmp_path / "all_spi_gamma_01.nc") as dataset:
        np.testing.assert_allclose(dataset["spi_gamma_01"].values[0], expected_spi, equal_nan=True)


def test_daily_gridded_spi_accepts_a_partial_final_year(tmp_path):
    """
    A daily input ending mid-year computes instead of failing in the conversion.

    The Gregorian-to-366-day conversion assumed whole calendar years: a partial
    final year either raised in the conversion (short or leap-year tails) or
    restored to the full Gregorian span and then failed the output size check.
    The shared calendar plan pads the partial final year and restores the
    observed days on output.
    """
    start_year = 1981
    time = xr.date_range(f"{start_year}-01-01", "2010-06-15", freq="D")
    generator = np.random.default_rng(seed=8675309)
    values = generator.gamma(shape=2.0, scale=10.0, size=(len(_LATITUDES), len(_LONGITUDES), time.size))
    precip_path = tmp_path / "precip_daily_grid.nc"
    xr.Dataset(
        {"precip": (("lat", "lon", "time"), values, {"units": "mm"})},
        coords={"lat": _LATITUDES, "lon": _LONGITUDES, "time": time},
    ).to_netcdf(precip_path)

    _run_daily_spi(precip_path, tmp_path / "spi_daily")

    # 2010 is a partial final year: 166 observed days padded to 366 for the core
    plan = utils.CalendarPlan.from_year_span(start_year, 2011 - start_year, time.size)
    assert plan.observed_days_by_year[-1] == 166

    with xr.open_dataset(tmp_path / "spi_daily_spi_gamma_30.nc") as dataset:
        written = dataset["spi_gamma_30"].values
        assert written.shape == values.shape
        np.testing.assert_array_equal(dataset["time"].values, time.values)
        # the observed tail is real output, not NaN left over from the padding
        assert np.isfinite(written[..., -1]).all()
        for i in range(len(_LATITUDES)):
            for j in range(len(_LONGITUDES)):
                expected = plan.to_gregorian(
                    indices.spi(
                        values=plan.to_all_leap(values[i, j]),
                        scale=30,
                        distribution=indices.Distribution.gamma,
                        data_start_year=start_year,
                        calibration_year_initial=start_year,
                        calibration_year_final=2010,
                        periodicity=compute.Periodicity.daily,
                    )
                )
                np.testing.assert_allclose(written[i, j], expected, equal_nan=True, err_msg=f"cell ({i}, {j})")


def test_daily_timeseries_spi_accepts_scales_above_the_monthly_maximum(tmp_path):
    """A 90-day daily SPI runs through the CLI instead of failing in scale validation (#1087)."""
    time = xr.date_range("1981-01-01", "2010-12-31", freq="D")
    generator = np.random.default_rng(seed=1087)
    values = generator.gamma(shape=2.0, scale=10.0, size=time.size)
    precip_path = tmp_path / "precip_daily_timeseries.nc"
    xr.Dataset(
        {"precip": ("time", values, {"units": "mm"})},
        coords={"time": time},
    ).to_netcdf(precip_path)

    _run_daily_spi(precip_path, tmp_path / "spi_daily_90", scale="90")

    with xr.open_dataset(tmp_path / "spi_daily_90_spi_gamma_90.nc") as dataset:
        written = dataset["spi_gamma_90"].values
        assert written.shape == values.shape
        assert np.isfinite(written).any()


def test_daily_divisions_spi_converts_and_restores(tmp_path):
    """A daily divisions input uses the same calendar plan as the grid transport."""
    start_year = 1981
    time = xr.date_range(f"{start_year}-01-01", "2010-06-15", freq="D")
    generator = np.random.default_rng(seed=112358)
    values = generator.gamma(shape=2.0, scale=10.0, size=(1, time.size))
    precip_path = tmp_path / "precip_daily_divisions.nc"
    xr.Dataset(
        {
            "precip": (("division", "time"), values, {"units": "mm"}),
            "lat": (("division",), [_LATITUDES[0]]),
        },
        coords={"division": [_DIVISION], "time": time},
    ).to_netcdf(precip_path)

    _run_daily_spi(precip_path, tmp_path / "spi_daily_divisions")

    plan = utils.CalendarPlan.from_year_span(start_year, 2011 - start_year, time.size)
    with xr.open_dataset(tmp_path / "spi_daily_divisions_spi_gamma_30.nc") as dataset:
        written = dataset["spi_gamma_30"].values
        assert written.shape == values.shape
        expected = plan.to_gregorian(
            indices.spi(
                values=plan.to_all_leap(values[0]),
                scale=30,
                distribution=indices.Distribution.gamma,
                data_start_year=start_year,
                calibration_year_initial=start_year,
                calibration_year_final=2010,
                periodicity=compute.Periodicity.daily,
            )
        )
        np.testing.assert_allclose(written[0], expected, equal_nan=True)


def test_daily_divisions_time_major_spi_converts_and_restores(tmp_path):
    """A daily input stored time-first is canonicalized before the calendar conversion."""
    start_year = 1981
    time = xr.date_range(f"{start_year}-01-01", "2010-06-15", freq="D")
    values = np.random.default_rng(seed=112358).gamma(shape=2.0, scale=10.0, size=time.size)
    precip_path = tmp_path / "precip_daily_divisions_time_major.nc"
    xr.Dataset(
        {
            "precip": (("time", "division"), values[:, None], {"units": "mm"}),
            "lat": (("division",), [_LATITUDES[0]]),
        },
        coords={"time": time, "division": [_DIVISION]},
    ).to_netcdf(precip_path)

    _run_daily_spi(precip_path, tmp_path / "spi_daily_divisions_time_major")

    plan = utils.CalendarPlan.from_year_span(start_year, 2011 - start_year, time.size)
    with xr.open_dataset(tmp_path / "spi_daily_divisions_time_major_spi_gamma_30.nc") as dataset:
        written = dataset["spi_gamma_30"].values
        assert written.shape == (1, time.size)
        expected = plan.to_gregorian(
            indices.spi(
                values=plan.to_all_leap(values),
                scale=30,
                distribution=indices.Distribution.gamma,
                data_start_year=start_year,
                calibration_year_initial=start_year,
                calibration_year_final=2010,
                periodicity=compute.Periodicity.daily,
            )
        )
        np.testing.assert_allclose(written[0], expected, equal_nan=True)


def test_daily_input_starting_mid_year_is_rejected(tmp_path):
    """A daily series that does not begin January 1 is rejected, not silently shifted."""
    time = xr.date_range("1981-06-01", "2010-12-31", freq="D")
    precip_path = tmp_path / "precip_mid_year.nc"
    xr.Dataset(
        {"precip": (("time",), np.ones(time.size), {"units": "mm"})},
        coords={"time": time},
    ).to_netcdf(precip_path)

    with pytest.raises(ValueError, match="begin on January 1"):
        _run_daily_spi(precip_path, tmp_path / "spi_mid_year")


def test_daily_input_with_a_gap_is_rejected(tmp_path):
    """A daily series with a missing day is rejected, not positionally compacted."""
    time = xr.date_range("1981-01-01", "2010-12-31", freq="D").delete(100)
    precip_path = tmp_path / "precip_gap.nc"
    xr.Dataset(
        {"precip": (("time",), np.ones(time.size), {"units": "mm"})},
        coords={"time": time},
    ).to_netcdf(precip_path)

    with pytest.raises(ValueError, match="contiguous daily steps"):
        _run_daily_spi(precip_path, tmp_path / "spi_gap")


def _monthly_index_arguments(index, input_path, output_base) -> list[str]:
    if index == "pet":
        return [
            "--index",
            "pet",
            "--periodicity",
            "monthly",
            "--netcdf_temp",
            str(input_path),
            "--var_name_temp",
            "temp",
            "--output_file_base",
            str(output_base),
        ]
    return _spi_arguments(input_path, output_base)


def _write_monthly_input(path, time, index, engine=None) -> None:
    if index == "pet":
        # PET reads a per-division latitude variable from divisions input
        xr.Dataset(
            {
                "temp": (("division", "time"), np.full((1, time.size), 12.0), {"units": "degrees_celsius"}),
                "lat": (("division",), [_LATITUDES[0]]),
            },
            coords={"division": [_DIVISION], "time": time},
        ).to_netcdf(path, engine=engine)
        return
    xr.Dataset(
        {"precip": (("time",), np.ones(time.size), {"units": "mm"})},
        coords={"time": time},
    ).to_netcdf(path, engine=engine)


@pytest.mark.parametrize("index", ["spi", "pet"])
def test_monthly_input_starting_mid_year_is_rejected(tmp_path, index):
    """A monthly series that does not begin in January is rejected, not computed as if it did."""
    time = xr.date_range("1981-06-01", "2010-12-01", freq="MS")
    input_path = tmp_path / "input_mid_year.nc"
    _write_monthly_input(input_path, time, index)
    output_base = tmp_path / f"{index}_mid_year"

    arguments = _monthly_index_arguments(index, input_path, output_base)
    with pytest.raises(ValueError, match=r"begin in January .*\(first time value: 1981-06-01"):
        main(arguments)
    assert not list(tmp_path.glob(f"{output_base.name}*"))


@pytest.mark.parametrize("index", ["spi", "pet"])
def test_monthly_input_with_a_gap_is_rejected(tmp_path, index):
    """A monthly series with a missing month is rejected, not positionally shifted."""
    time = xr.date_range("1981-01-01", "2010-12-01", freq="MS").delete(100)
    input_path = tmp_path / "input_gap.nc"
    _write_monthly_input(input_path, time, index)
    output_base = tmp_path / f"{index}_gap"

    arguments = _monthly_index_arguments(index, input_path, output_base)
    with pytest.raises(
        ValueError, match="contiguous monthly steps .*after 1989-04-01.*, found 1989-06-01.* instead of 1989-05"
    ):
        main(arguments)
    assert not list(tmp_path.glob(f"{output_base.name}*"))


@pytest.mark.parametrize("index", ["palmers", "all"])
def test_palmers_rejects_a_daily_periodicity(tmp_path, index):
    """Palmer takes monthly depths, so a daily run stops before any index of the run writes a file."""
    time = xr.date_range("1981-01-01", "2010-12-31", freq="D")
    values = np.ones((1, time.size))
    input_path = tmp_path / "input_daily.nc"
    xr.Dataset(
        {
            "precip": (("division", "time"), values, {"units": "mm"}),
            "pet": (("division", "time"), values, {"units": "mm"}),
            "awc": (("division",), [5.0], {"units": "inches"}),
            "lat": (("division",), [_LATITUDES[0]]),
        },
        coords={"division": [_DIVISION], "time": time},
    ).to_netcdf(input_path)
    arguments = _common_arguments(index, input_path, tmp_path / "daily_run")
    arguments += ["--netcdf_pet", str(input_path), "--var_name_pet", "pet"]
    arguments += ["--netcdf_awc", str(input_path), "--var_name_awc", "awc", "--periodicity", "daily"]
    if index == "all":
        arguments += ["--scales", "1"]

    with pytest.raises(ValueError, match="Invalid periodicity argument for Palmer: 'daily'"):
        main(arguments)
    assert not list(tmp_path.glob("daily_run*"))


def test_monthly_input_on_a_360_day_calendar_is_computed(tmp_path):
    """A January start on a cftime calendar computes, including the February 30 datetime64 cannot hold."""
    time = xr.date_range("1981-01-30", periods=24, freq="ME", calendar="360_day", use_cftime=True)
    assert (time[1].month, time[1].day) == (2, 30)
    input_path = tmp_path / "input_360_day.nc"
    _write_monthly_input(input_path, time, "pet")

    main(_monthly_index_arguments("pet", input_path, tmp_path / "pet_360_day"))

    expected = indices.pet(np.full(time.size, 12.0), _LATITUDES[0], 1981)
    with xr.open_dataset(tmp_path / "pet_360_day_pet_thornthwaite.nc") as dataset:
        np.testing.assert_allclose(dataset["pet_thornthwaite"].values[0], expected)


def test_monthly_input_with_iso_date_strings_is_computed_and_checked(tmp_path):
    """Dates stored as strings compute from January and are rejected from any other month."""
    time = np.array([f"{year}-{month:02d}-01" for year in (1981, 1982) for month in range(1, 13)])
    input_path = tmp_path / "input_strings.nc"
    _write_monthly_input(input_path, time, "pet")
    main(_monthly_index_arguments("pet", input_path, tmp_path / "pet_strings"))

    expected = indices.pet(np.full(time.size, 12.0), _LATITUDES[0], 1981)
    with xr.open_dataset(tmp_path / "pet_strings_pet_thornthwaite.nc") as dataset:
        np.testing.assert_allclose(dataset["pet_thornthwaite"].values[0], expected)

    late_path = tmp_path / "input_strings_late.nc"
    _write_monthly_input(late_path, time[5:], "pet")
    arguments = _monthly_index_arguments("pet", late_path, tmp_path / "pet_late")
    with pytest.raises(ValueError, match=r"begin in January .*\(first time value: 1981-06-01"):
        main(arguments)


def test_monthly_input_starting_on_a_360_day_february_30_is_rejected(tmp_path):
    """The start error names a first date that datetime64 cannot hold."""
    time = xr.date_range("1981-02-30", periods=23, freq="ME", calendar="360_day", use_cftime=True)
    input_path = tmp_path / "input_february_30.nc"
    _write_monthly_input(input_path, time, "pet")

    arguments = _monthly_index_arguments("pet", input_path, tmp_path / "pet_february_30")
    with pytest.raises(ValueError, match=r"begin in January .*\(first time value: 1981-02-30"):
        main(arguments)


def test_monthly_input_without_dates_is_rejected(tmp_path):
    """An integer time axis such as YYYYMM has no calendar to validate, so the error says so."""
    time = np.array([year * 100 + month for year in (1981, 1982) for month in range(1, 13)])
    input_path = tmp_path / "input_integer_time.nc"
    _write_monthly_input(input_path, time, "pet")

    arguments = _monthly_index_arguments("pet", input_path, tmp_path / "pet_integer_time")
    # the scipy/NetCDF3 fallback stores the same coordinate as int32
    with pytest.raises(ValueError, match=r"must hold dates, not int(32|64) values"):
        main(arguments)


@pytest.mark.parametrize("engine", [None, "scipy"])
def test_monthly_input_without_dates_is_rejected_at_either_stored_width(tmp_path, engine):
    """The error names the stored integer width, int32 on the scipy/NetCDF3 fallback and int64 otherwise."""
    if engine == "scipy" and "scipy" not in xr.backends.list_engines():
        pytest.skip("scipy netCDF engine is not installed")
    time = np.array([year * 100 + month for year in (1981, 1982) for month in range(1, 13)])
    input_path = tmp_path / "input_integer_time.nc"
    _write_monthly_input(input_path, time, "pet", engine=engine)
    with xr.open_dataset(input_path) as dataset:
        stored = dataset["time"].dtype

    arguments = _monthly_index_arguments("pet", input_path, tmp_path / "pet_integer_time")
    with pytest.raises(ValueError, match=rf"must hold dates, not {stored} values"):
        main(arguments)


def test_monthly_input_with_an_empty_time_axis_is_rejected(tmp_path):
    """An empty time coordinate is a ValueError naming the problem, not a raw IndexError."""
    time = xr.date_range("1981-01-01", periods=0, freq="MS")
    input_path = tmp_path / "input_empty_time.nc"
    # SciPy cannot read back a NetCDF3 file whose zero-length time is not the first dimension
    pytest.importorskip("h5py")
    _write_monthly_input(input_path, time, "pet", engine="h5netcdf")

    arguments = _monthly_index_arguments("pet", input_path, tmp_path / "pet_empty_time")
    with pytest.raises(ValueError, match="must contain at least one time value"):
        main(arguments)


@pytest.mark.parametrize(
    ("position", "message"),
    [(0, r"begin in January .*\(first time value: NaT"), (100, "found NaT instead of 1989-05")],
)
def test_monthly_input_with_a_missing_time_value_is_rejected(tmp_path, position, message):
    time = xr.date_range("1981-01-01", "2010-12-01", freq="MS").to_numpy().copy()
    time[position] = np.datetime64("NaT")
    input_path = tmp_path / "input_nat.nc"
    _write_monthly_input(input_path, time, "pet")

    arguments = _monthly_index_arguments("pet", input_path, tmp_path / "pet_nat")
    with pytest.raises(ValueError, match=message):
        main(arguments)


def test_monthly_run_on_daily_input_names_the_daily_step(tmp_path):
    time = xr.date_range("1981-01-01", "1983-12-31", freq="D")
    input_path = tmp_path / "input_daily.nc"
    _write_monthly_input(input_path, time, "pet")

    arguments = _monthly_index_arguments("pet", input_path, tmp_path / "pet_daily")
    with pytest.raises(ValueError, match="after 1981-01-01.*, found 1981-01-02.* instead of 1981-02"):
        main(arguments)

"""Tests for the CLI's shared-array transport (``climate_indices._cli_transport``)."""

from __future__ import annotations

import logging
import multiprocessing
import sys

import numpy as np
import pytest
import structlog
import xarray as xr

from climate_indices import __main__ as cli_main
from climate_indices import _cli_transport, compute, logging_config
from climate_indices.__main__ import DatasetLayout
from climate_indices._cli_transport import WorkItem
from climate_indices.drought import indices
from tests import conftest


def _double(x, parameters):
    return np.asarray(x, dtype=float) * 2.0


def _run_doubling(transport: _cli_transport.Transport) -> np.ndarray:
    transport.write("values", np.arange(6.0))
    transport.allocate("out", (6,))
    transport.execute(
        kernel=_double,
        input_names=("values",),
        output_names=("out",),
        coordinate_input=False,
        layout=DatasetLayout.TIMESERIES,
        arguments={},
        worker=_cli_transport.run_along_axis,
    )
    return transport.read("out", (6,))


def test_copy_in_canonicalizes_time_major_input():
    """A time-major variable is transposed to the canonical time-last store."""
    values = np.arange(24, dtype=float).reshape(2, 3, 4)
    dataset = xr.Dataset({"prcp": (("time", "lat", "lon"), values)})
    transport = _cli_transport.Transport(1)

    shape = transport.copy_in(dataset, ["prcp"], None, DatasetLayout.GRID)

    assert shape == (3, 4, 2)
    np.testing.assert_array_equal(transport.read("prcp", shape), values.transpose(1, 2, 0))


def test_time_major_input_writes_the_same_values(monkeypatch, tmp_path):
    """A division input in either dimension order produces the same SPI output."""
    time = xr.date_range("1990-01-01", periods=36, freq="MS")
    coords = {"division": ["0101"], "time": time}
    values = np.random.default_rng(0).gamma(2.0, 30.0, size=36)
    latitude = (("division",), [35.0])
    datasets = {
        "last": xr.Dataset(
            {"prcp": (("division", "time"), values[None, :], {"units": "mm"}), "lat": latitude}, coords=coords
        ),
        "major": xr.Dataset(
            {"prcp": (("time", "division"), values[:, None], {"units": "mm"}), "lat": latitude}, coords=coords
        ),
    }

    outputs: dict[str, np.ndarray] = {}
    for name, dataset in datasets.items():
        monkeypatch.setattr(cli_main.xr, "open_mfdataset", lambda *_args, _dataset=dataset, **_kwargs: _dataset)
        base = str(tmp_path / name)
        request = cli_main._IndexRequest(
            index="spi",
            netcdf_precip="prcp.nc",
            var_name_precip="prcp",
            input_type=DatasetLayout.DIVISIONS,
            periodicity=compute.Periodicity.monthly,
            chunksizes="none",
            output_file_base=base,
            scale=3,
            distribution=indices.Distribution.gamma,
            calibration_start_year=1990,
            calibration_end_year=1992,
        )
        cli_main._compute_write_index(request, _cli_transport.Transport(1))
        with xr.open_dataset(f"{base}_spi_gamma_03.nc") as written:
            outputs[name] = written["spi_gamma_03"].values

    assert outputs["major"].shape == outputs["last"].shape
    np.testing.assert_allclose(outputs["major"], outputs["last"])


def test_pool_and_inline_executors_agree():
    """The two adapters of the transport's dispatch seam must agree.

    ``Transport(1)`` runs the in-process map; ``Transport(2)`` runs the real
    ``multiprocessing.Pool`` (through its initializer handoff), so this pins
    that the shared store reaches spawned workers.
    """
    inline = _run_doubling(_cli_transport.Transport(1))
    pooled = _run_doubling(_cli_transport.Transport(2))

    np.testing.assert_array_equal(inline, np.arange(6.0) * 2.0)
    np.testing.assert_array_equal(pooled, inline)


def _floating_point_policy(x, parameters):
    return np.full_like(x, float(np.geterr()["divide"] == parameters["divide"]))


@pytest.mark.parametrize("policy", ["default", "ignore", "raise"])
def test_pool_receives_callers_policy(monkeypatch, policy):
    """Spawned pool workers receive the policy at map time, without changing the parent."""
    spawn_context = multiprocessing.get_context("spawn")
    monkeypatch.setattr(_cli_transport.multiprocessing, "Pool", spawn_context.Pool)
    # the shared arrays must come from the same context as the pool: a fork-context
    # lock cannot cross into a spawned worker
    monkeypatch.setattr(_cli_transport.multiprocessing, "Array", spawn_context.Array)
    transport = _cli_transport.Transport(2)
    transport.write("values", np.ones((2, 12)))
    transport.allocate("out", (2, 12))
    executor = _cli_transport.PoolExecutor(transport.store, 2)
    settings = {"divide": "warn", "over": "warn", "under": "ignore", "invalid": "warn"}
    if policy != "default":
        settings = dict.fromkeys(settings, policy)
    previous = np.geterr()
    with np.errstate(**settings):
        transport.execute(
            kernel=_floating_point_policy,
            input_names=("values",),
            output_names=("out",),
            coordinate_input=False,
            layout=DatasetLayout.DIVISIONS,
            arguments={"divide": settings["divide"]},
            worker=_cli_transport.run_along_axis,
            executor=executor,
        )
        assert np.geterr() == settings
    assert np.geterr() == previous
    np.testing.assert_array_equal(transport.read("out"), 1.0)


def _module_level_handler(kind, flag):
    pass


def _reports_the_errcall(x, parameters):
    return np.full_like(x, np.geterrcall() is parameters["handler"])


def test_pool_forwards_the_error_handler(monkeypatch):
    """A spawned worker installs the handler its ``call`` policy needs, not just the policy."""
    spawn_context = multiprocessing.get_context("spawn")
    monkeypatch.setattr(_cli_transport.multiprocessing, "Pool", spawn_context.Pool)
    monkeypatch.setattr(_cli_transport.multiprocessing, "Array", spawn_context.Array)
    transport = _cli_transport.Transport(2)
    transport.write("values", np.ones((2, 12)))
    transport.allocate("out", (2, 12))
    executor = _cli_transport.PoolExecutor(transport.store, 2)
    previous_policy, previous_handler = np.geterr(), np.geterrcall()
    try:
        np.seterr(divide="call")
        np.seterrcall(_module_level_handler)
        transport.execute(
            kernel=_reports_the_errcall,
            input_names=("values",),
            output_names=("out",),
            coordinate_input=False,
            layout=DatasetLayout.DIVISIONS,
            arguments={"handler": _module_level_handler},
            worker=_cli_transport.run_along_axis,
            executor=executor,
        )
    finally:
        np.seterr(**previous_policy)
        np.seterrcall(previous_handler)
    np.testing.assert_array_equal(transport.read("out"), 1.0)


def _reports_the_logging_setup(x, parameters):
    """Return the worker's root level, its number of package handlers, and 1 when they render JSON."""
    handlers = [h for h in logging.getLogger().handlers if isinstance(h, logging_config._PackageHandler)]
    renders_json = [isinstance(h.formatter.processors[-1], structlog.processors.JSONRenderer) for h in handlers]
    report = np.zeros_like(x)
    report[:3] = logging.getLogger().level, len(handlers), all(renders_json)
    return report


@pytest.mark.parametrize("start_method", ["spawn", "fork"])
def test_pool_gives_a_worker_the_current_logging_setup(monkeypatch, start_method):
    """A worker logs in the parent's format at its present root level, also one configure_logging() does not accept."""
    if start_method == "fork" and (sys.platform == "darwin" or "fork" not in multiprocessing.get_all_start_methods()):
        pytest.skip("fork is missing or unsafe on this platform")
    context = multiprocessing.get_context(start_method)
    monkeypatch.setattr(_cli_transport.multiprocessing, "Pool", context.Pool)
    monkeypatch.setattr(_cli_transport.multiprocessing, "Array", context.Array)
    transport = _cli_transport.Transport(2)
    transport.write("values", np.ones((2, 12)))
    transport.allocate("out", (2, 12))
    with conftest.preserved_logging_state():
        logging_config._reset_logging_for_testing()
        logging_config.configure_logging(log_format="json", log_level="ERROR")
        logging.getLogger().setLevel(15)
        transport.execute(
            kernel=_reports_the_logging_setup,
            input_names=("values",),
            output_names=("out",),
            coordinate_input=False,
            layout=DatasetLayout.DIVISIONS,
            arguments={},
            worker=_cli_transport.run_along_axis,
            executor=_cli_transport.PoolExecutor(transport.store, 2),
        )
    np.testing.assert_array_equal(transport.read("out")[:, :3], [[15.0, 1.0, 1.0]] * 2)


def test_worker_configuration_is_empty_before_configure_logging():
    """A parent that leaves logging to its application does not configure it in the workers either."""
    with conftest.preserved_logging_state():
        logging_config._reset_logging_for_testing()
        before = logging.getLogger().handlers[:]
        assert logging_config._worker_configuration() is None
        logging_config._configure_worker(None)
        assert logging.getLogger().handlers == before


def test_worker_error_state_forwards_any_handler():
    """The handler travels as-is; only the start method decides whether it must pickle."""
    previous_policy, previous_handler = np.geterr(), np.geterrcall()
    try:
        np.seterr(divide="call")
        np.seterrcall(lambda kind, flag: None)
        policy, handler = _cli_transport._worker_error_state()
    finally:
        np.seterr(**previous_policy)
        np.seterrcall(previous_handler)
    assert policy["divide"] == "call"
    assert callable(handler)


def test_execute_uses_the_supplied_executor():
    """``Transport.execute`` dispatches through the injected executor."""
    recorded: list[list[WorkItem]] = []

    class RecordingExecutor:
        def map(self, worker, items):
            assert worker is _cli_transport.run_along_axis
            recorded.append(list(items))

    transport = _cli_transport.Transport(1)
    transport.write("values", np.arange(6.0))
    transport.allocate("out", (6,))
    transport.execute(
        kernel=_double,
        input_names=("values",),
        output_names=("out",),
        coordinate_input=False,
        layout=DatasetLayout.TIMESERIES,
        arguments={},
        worker=_cli_transport.run_along_axis,
        executor=RecordingExecutor(),
    )

    assert len(recorded) == 1
    assert [item.start for item in recorded[0]] == [0]


@pytest.mark.parametrize(("total", "processes"), [(1, 1), (2, 5), (5, 5), (5, 2), (7, 3)])
def test_partition_spans_cover_every_row(total, processes):
    """Chunk spans are contiguous, cover ``[0, total)``, and number ``min(total, processes)``."""
    items = _cli_transport._partition(
        total,
        processes,
        kernel=_double,
        input_names=("values",),
        output_names=("out",),
        coordinate_input=False,
        layout=DatasetLayout.TIMESERIES,
        arguments={},
    )

    starts = [item.start for item in items]
    ends = [item.end if item.end is not None else total for item in items]

    assert len(items) == min(total, processes)
    assert starts[0] == 0
    assert ends[-1] == total
    assert all(end > start for start, end in zip(starts, ends, strict=True))
    assert all(ends[i] == starts[i + 1] for i in range(len(items) - 1))

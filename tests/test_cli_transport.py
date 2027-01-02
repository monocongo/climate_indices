"""Tests for the CLI's shared-array transport (``climate_indices._cli_transport``)."""

from __future__ import annotations

import contextlib
import functools
import logging
import multiprocessing
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing.process import BaseProcess

import numpy as np
import pytest
import structlog
import xarray as xr

from climate_indices import __main__ as cli_main
from climate_indices import _cli_transport, compute, logging_config
from climate_indices.__main__ import DatasetLayout
from climate_indices._cli_transport import WorkItem
from climate_indices.drought import indices
from climate_indices.exceptions import InvalidArgumentError
from tests import conftest


def _use_start_method(monkeypatch, start_method):
    """Make the transport start its workers with ``start_method``."""
    if start_method == "fork" and (sys.platform == "darwin" or "fork" not in multiprocessing.get_all_start_methods()):
        pytest.skip("fork is missing or unsafe on this platform")
    context = multiprocessing.get_context(start_method)
    monkeypatch.setattr(
        _cli_transport, "ProcessPoolExecutor", functools.partial(ProcessPoolExecutor, mp_context=context)
    )
    # the shared arrays must come from the same context as the workers: a fork-context
    # lock cannot cross into a spawned worker
    monkeypatch.setattr(_cli_transport.multiprocessing, "Array", context.Array)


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

    ``Transport(1)`` runs the in-process map; ``Transport(2)`` runs real worker
    processes (through their initializer handoff), so this pins that the shared
    store reaches spawned workers.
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
    _use_start_method(monkeypatch, "spawn")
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
    _use_start_method(monkeypatch, "spawn")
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
    _use_start_method(monkeypatch, start_method)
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


def _run_program(tmp_path, source):
    """Run ``source`` as a program and return its exit code, output and errors once all its processes have ended.

    A program of its own, so that a run that never ends fails one test and not the whole test run.
    """
    script = tmp_path / "program.py"
    script.write_text(source, encoding="utf-8")
    program = subprocess.Popen(
        [sys.executable, str(script)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        # the workers inherit both pipes, so this also waits for the last worker
        output, errors = program.communicate(timeout=60)
    finally:
        if sys.platform == "win32":
            # kill() would end the program only; /T also ends the processes it started
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(program.pid)], capture_output=True, check=False)
        else:
            # the program and whatever it started; nothing is left of them when the test passes
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(program.pid, signal.SIGKILL)
        program.wait(timeout=10)
    return program.returncode, output, errors


_DEAD_WORKER_PROGRAM = """
import os

from climate_indices._cli_transport import PoolExecutor, SharedArrayStore


def die(item):
    os._exit(1)


if __name__ == "__main__":
    PoolExecutor(SharedArrayStore(), 2).map(die, [0, 1])
    print("returned")
"""


def test_pool_reports_a_dead_worker(tmp_path):
    """A worker that ends without a result, such as one killed when memory runs out, ends the run with an error."""
    exit_code, output, errors = _run_program(tmp_path, _DEAD_WORKER_PROGRAM)

    assert exit_code != 0
    assert "BrokenProcessPool" in errors
    assert "returned" not in output


def _raise_invalid_argument(item):
    raise InvalidArgumentError("bad scale", argument_name="scale", argument_value="0", valid_values="1-72")


def test_pool_keeps_a_kernel_error():
    """An exception raised in a worker reaches the caller whole, with the worker's traceback as its cause."""
    executor = _cli_transport.PoolExecutor(_cli_transport.SharedArrayStore(), 2)
    with pytest.raises(InvalidArgumentError, match="^bad scale$") as caught:
        executor.map(_raise_invalid_argument, [0, 1])

    error = caught.value
    assert (error.argument_name, error.argument_value, error.valid_values) == ("scale", "0", "1-72")
    assert "in _raise_invalid_argument" in str(error.__cause__)


def _raise_after(seconds):
    time.sleep(seconds)
    raise ValueError(f"raised after {seconds} s")


def test_pool_reports_the_first_error_first():
    """An error ends the run at once, also when an earlier chunk is still busy."""
    executor = _cli_transport.PoolExecutor(_cli_transport.SharedArrayStore(), 2)
    begin = time.monotonic()
    with pytest.raises(ValueError, match="^raised after 0 s$"):
        executor.map(_raise_after, [30, 0])
    # a run that waits for the busy chunk raises the same error, but only after its 30 s
    assert time.monotonic() - begin < 30


def _ignore(item):
    pass


@pytest.mark.parametrize("start_method", ["spawn", "fork"])
def test_pool_leaves_no_worker_when_another_cannot_start(monkeypatch, start_method):
    """A process limit met by the second worker raises its own error and ends the first worker.

    Only with fork would the executor itself leave the first worker running.
    """
    _use_start_method(monkeypatch, start_method)
    started = []
    start = BaseProcess.start

    def start_only_one(process):
        if started:
            raise BlockingIOError("no more processes")
        start(process)
        started.append(process)

    monkeypatch.setattr(BaseProcess, "start", start_only_one)
    executor = _cli_transport.PoolExecutor(_cli_transport.SharedArrayStore(), 2)
    try:
        with pytest.raises(BlockingIOError, match="no more processes"):
            executor.map(_ignore, [0, 1])
        (worker,) = started
        worker.join(timeout=10)
        assert not worker.is_alive()
    finally:
        # a worker left alive would keep the test run from ending
        for worker in started:
            worker.kill()


def test_pool_ends_its_workers_once_the_results_are_in(monkeypatch):
    """Waiting for the interpreter of each worker to shut down by itself would make every run slower."""
    started = []
    start = BaseProcess.start

    def start_and_record(process):
        start(process)
        started.append(process)

    monkeypatch.setattr(BaseProcess, "start", start_and_record)

    _cli_transport.PoolExecutor(_cli_transport.SharedArrayStore(), 2).map(_ignore, [0, 1])

    # a worker that shut down by itself has exit code 0
    assert started
    assert all(worker.exitcode not in (None, 0) for worker in started)


@pytest.mark.parametrize("started", ["before the run", "during the run"])
def test_pool_leaves_other_child_processes_alone(started):
    """Only the workers of this run are ended, not a process that the caller or another thread started."""
    other = multiprocessing.get_context("spawn").Process(target=time.sleep, args=(60,))

    def items():
        yield 0
        if started == "during the run":
            other.start()
        yield 1

    if started == "before the run":
        other.start()
    try:
        _cli_transport.PoolExecutor(_cli_transport.SharedArrayStore(), 2).map(_ignore, items())
        other.join(timeout=0.5)
        assert other.is_alive()
    finally:
        other.kill()
        other.join()


_KILLED_PARENT_PROGRAM = """
import multiprocessing
import os
import signal
import time

from climate_indices._cli_transport import PoolExecutor, SharedArrayStore


def kill_the_parent(item):
    os.kill(multiprocessing.parent_process().pid, signal.SIGKILL)
    time.sleep(600)


if __name__ == "__main__":
    PoolExecutor(SharedArrayStore(), 2).map(kill_the_parent, [0, 1])
"""


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no SIGKILL")
def test_workers_end_with_a_killed_parent(tmp_path):
    """No worker outlives a parent that was killed, not even one that is busy."""
    exit_code, _, _ = _run_program(tmp_path, _KILLED_PARENT_PROGRAM)

    assert exit_code == -signal.SIGKILL


_KILLED_FORKING_PARENT_PROGRAM = """
import multiprocessing
import os
import signal
import time

from climate_indices._cli_transport import PoolExecutor, SharedArrayStore


def sleep_without_output():
    os.close(1)
    os.close(2)
    time.sleep(600)


def items():
    yield "wait"
    # the workers run by now, so this process inherits the pipes that tell them about their parent
    multiprocessing.Process(target=sleep_without_output).start()
    yield "kill the parent"


def work(item):
    if item == "kill the parent":
        os.kill(multiprocessing.parent_process().pid, signal.SIGKILL)
    time.sleep(600)


if __name__ == "__main__":
    multiprocessing.set_start_method("fork")
    PoolExecutor(SharedArrayStore(), 2).map(work, items())
"""


@pytest.mark.skipif(sys.platform in ("darwin", "win32"), reason="fork is missing or unsafe on this platform")
def test_workers_end_with_a_killed_parent_that_forked_another_process(tmp_path):
    """A process that the parent forked later, and that outlives it, does not keep the workers alive."""
    exit_code, _, _ = _run_program(tmp_path, _KILLED_FORKING_PARENT_PROGRAM)

    assert exit_code == -signal.SIGKILL


@pytest.mark.parametrize(("platform", "expected"), [("win32", 61), ("linux", 100)])
def test_transport_stays_within_the_windows_limit(monkeypatch, platform, expected):
    """ProcessPoolExecutor refuses more than 61 workers on Windows, which a large machine would ask for."""
    monkeypatch.setattr(sys, "platform", platform)

    assert _cli_transport.Transport(100).processes == expected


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

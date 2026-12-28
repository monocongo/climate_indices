"""Observability tests: logging configuration and calculation lifecycle events.

Consolidated from ``test_logging.py``, ``test_logging_config.py``,
``test_calculation_event_logging.py``, and ``test_error_context_logging.py``
(issue #915).  The calculation lifecycle contract is exercised once per public
index through the public API; JSON/console rendering, level resolution, and
failure context are covered by the shared cases in this module.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
import warnings
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta
from io import StringIO
from unittest import mock

import numpy as np
import pytest

from climate_indices import _recurrence, compute, fire, logging_config
from climate_indices.drought import indices, palmer
from climate_indices.drought.eto import eto_hargreaves
from climate_indices.exceptions import DataShapeError, InvalidArgumentError
from climate_indices.logging_config import (
    ENV_LOG_LEVEL,
    _reset_logging_for_testing,
    configure_logging,
    get_logger,
    log_calculation_failure,
)
from tests import conftest

# fields every JSON log event must carry as top-level keys
REQUIRED_JSON_FIELDS = frozenset({"timestamp", "level", "event", "logger"})

# one NOAA climate division's monthly precipitation/PET, for the Palmer lifecycle
_PALMER_DIVISION_DIR = os.path.join(os.path.dirname(__file__), "fixture", "palmer", "0101")


@pytest.fixture(autouse=True)
def _clean_logging_state() -> Iterator[None]:
    """Reset structlog and root-logger state around every test in this module.

    The logging the rest of the run uses is restored afterwards, so a later test on
    the same worker does not inherit structlog's defaults.
    """
    with conftest.preserved_logging_state():
        _reset_logging_for_testing()
        root = logging.getLogger()
        root.handlers.clear()
        root.setLevel(logging.WARNING)
        os.environ.pop(ENV_LOG_LEVEL, None)
        yield
        _reset_logging_for_testing()
        root.handlers.clear()
        root.setLevel(logging.WARNING)
        os.environ.pop(ENV_LOG_LEVEL, None)


@pytest.fixture(scope="module")
def palmer_division_precip_pet() -> tuple[np.ndarray, np.ndarray]:
    """Monthly precipitation and PET for one Palmer reference division."""
    return (
        np.load(os.path.join(_PALMER_DIVISION_DIR, "precips.npy")),
        np.load(os.path.join(_PALMER_DIVISION_DIR, "pet.npy")),
    )


def _capture_stream(log_format: str = "json", log_level: str = "DEBUG") -> StringIO:
    """Configure logging and route its formatted output into a fresh stream."""
    configure_logging(log_format=log_format, log_level=log_level)
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    root = logging.getLogger()
    if root.handlers:
        handler.setFormatter(root.handlers[0].formatter)
    root.handlers = [handler]
    return stream


def _parse_events(stream: StringIO) -> list[dict]:
    """Parse each non-empty JSON line in the captured stream."""
    stream.seek(0)
    return [json.loads(line) for line in stream.read().splitlines() if line.strip()]


def _events_named(stream: StringIO, name: str) -> list[dict]:
    """Return the captured events whose ``event`` field equals ``name``."""
    return [event for event in _parse_events(stream) if event.get("event") == name]


class TestLogLevelResolution:
    """configure_logging resolves the level from argument, environment, or default."""

    @pytest.mark.parametrize(
        ("explicit", "env_value", "expected"),
        [
            (None, None, logging.INFO),
            ("debug", None, logging.DEBUG),
            ("INVALID", None, logging.INFO),
            (None, "warning", logging.WARNING),
            (None, "", logging.INFO),
            (None, "NOT_A_LEVEL", logging.INFO),
            ("INFO", "ERROR", logging.INFO),
        ],
    )
    def test_level_resolution(
        self,
        explicit: str | None,
        env_value: str | None,
        expected: int,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Explicit level wins over the environment, invalid values fall back to INFO."""
        if env_value is not None:
            monkeypatch.setenv(ENV_LOG_LEVEL, env_value)
        if explicit is None:
            configure_logging()
        else:
            configure_logging(log_level=explicit)
        assert logging.getLogger().level == expected

    def test_level_filter_suppresses_below_threshold(self) -> None:
        """Events below the configured level are filtered out."""
        stream = _capture_stream(log_level="INFO")
        logger = get_logger("test.filter")
        logger.debug("debug event")
        logger.info("info event")

        assert "debug event" not in stream.getvalue()
        assert "info event" in stream.getvalue()

    def test_second_configure_call_is_noop(self) -> None:
        """The first explicit configuration wins; later calls do not change the level."""
        configure_logging(log_level="INFO")
        configure_logging(log_level="DEBUG")
        assert logging.getLogger().level == logging.INFO

    def test_explicit_call_replaces_the_automatic_configuration(self) -> None:
        """configure_logging() takes effect after a logger triggered the defaults."""
        get_logger("test.module")
        assert logging.getLogger().level == logging.INFO
        configure_logging(log_level="DEBUG")
        assert logging.getLogger().level == logging.DEBUG

    def test_explicit_call_keeps_handlers_added_after_import(self) -> None:
        """Only the automatic handler is replaced, not one the application added."""
        get_logger("test.module")
        (automatic,) = logging.getLogger().handlers
        added = logging.NullHandler()
        logging.getLogger().addHandler(added)
        configure_logging(log_format="json")
        handlers = logging.getLogger().handlers
        assert added in handlers
        assert automatic not in handlers
        assert len(handlers) == 2

    def test_explicit_call_keeps_handler_changes_made_during_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A handler added or removed while configure_logging() runs stays added or removed."""
        get_logger("test.module")
        root = logging.getLogger()
        added, removed = logging.NullHandler(), logging.NullHandler()
        root.addHandler(removed)
        real_apply = logging_config._apply_logging_configuration

        def change_handlers_then_apply(log_format: logging_config.LogFormat, log_level: object) -> None:
            root.addHandler(added)
            root.removeHandler(removed)
            real_apply(log_format, log_level)

        monkeypatch.setattr(logging_config, "_apply_logging_configuration", change_handlers_then_apply)
        configure_logging(log_level="DEBUG")
        assert set(root.handlers) == {added, logging_config._installed_handler}

    def test_explicit_call_adds_its_handler_before_it_removes_the_old_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No record can find the root logger without a library handler during the swap."""
        get_logger("test.module")
        root = logging.getLogger()
        real_remove = root.removeHandler
        handlers_at_removal: list[list[logging.Handler]] = []

        def recording_remove(handler: logging.Handler) -> None:
            handlers_at_removal.append(root.handlers[:])
            real_remove(handler)

        monkeypatch.setattr(root, "removeHandler", recording_remove)
        configure_logging(log_level="DEBUG")
        assert len(handlers_at_removal) == 1
        assert logging_config._installed_handler in handlers_at_removal[0]

    def test_explicit_call_keeps_the_application_logger_class(self) -> None:
        """An explicit call does not undo a logging.setLoggerClass() made after the import."""

        class ApplicationLogger(logging.Logger):
            pass

        get_logger("test.module")
        previous_class = logging.getLoggerClass()
        logging.setLoggerClass(ApplicationLogger)
        try:
            configure_logging()
            assert logging.getLoggerClass() is ApplicationLogger
        finally:
            logging.setLoggerClass(previous_class)

    def test_preserved_logging_state_forgets_an_explicit_call(self) -> None:
        """An explicit call inside preserved_logging_state() does not disable one in a later test."""
        get_logger("test.module")
        with conftest.preserved_logging_state():
            configure_logging(log_level="ERROR")
        configure_logging(log_level="DEBUG")
        assert logging.getLogger().level == logging.DEBUG
        assert logging.getLogger().handlers == [logging_config._installed_handler]

    def test_get_logger_keeps_an_explicit_configuration(self) -> None:
        """A logger created after configure_logging() does not restore the defaults."""
        configure_logging(log_level="ERROR")
        get_logger("test.module")
        assert logging.getLogger().level == logging.ERROR

    def test_concurrent_configure_logging_applies_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Concurrent explicit calls serialize so the first caller wins."""
        real_apply = logging_config._apply_logging_configuration
        entered = threading.Event()
        second_ready = threading.Event()
        calls: list[tuple[str, object]] = []

        def slow_apply(
            log_format: logging_config.LogFormat = "console",
            log_level: object = logging_config._UNSET,
        ) -> None:
            calls.append((log_format, log_level))
            entered.set()
            second_ready.wait(timeout=30.0)
            time.sleep(0.02)
            real_apply(log_format, log_level)

        monkeypatch.setattr(logging_config, "_apply_logging_configuration", slow_apply)

        levels_after_second_call: list[int] = []
        errors: list[BaseException] = []

        def run(fn: Callable[[], object]) -> None:
            try:
                fn()
            except BaseException as exc:  # pragma: no cover - surfaced below
                errors.append(exc)

        first = threading.Thread(target=run, args=(lambda: configure_logging(log_level="DEBUG"),))
        second = threading.Thread(
            target=run,
            args=(
                lambda: (
                    entered.wait(timeout=30.0),
                    second_ready.set(),
                    configure_logging(log_level="ERROR"),
                    levels_after_second_call.append(logging.getLogger().level),
                ),
            ),
        )
        first.start()
        second.start()
        first.join(timeout=60.0)
        second.join(timeout=60.0)

        assert not errors
        assert not first.is_alive()
        assert not second.is_alive()
        assert calls == [("console", "DEBUG")]
        # the ignored call waited, so its caller never runs on a half-applied configuration
        assert levels_after_second_call == [logging.DEBUG]
        assert len(logging.getLogger().handlers) == 1

    def test_concurrent_get_logger_does_not_overwrite_explicit_configuration(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A racing get_logger() call waits for configure_logging() instead of applying defaults."""
        real_apply = logging_config._apply_logging_configuration
        entered = threading.Event()
        reader_ready = threading.Event()
        calls: list[tuple[str, object]] = []

        def slow_apply(
            log_format: logging_config.LogFormat = "console",
            log_level: object = logging_config._UNSET,
        ) -> None:
            calls.append((log_format, log_level))
            entered.set()
            reader_ready.wait(timeout=30.0)
            time.sleep(0.02)
            real_apply(log_format, log_level)

        monkeypatch.setattr(logging_config, "_apply_logging_configuration", slow_apply)

        errors: list[BaseException] = []

        def run_configure() -> None:
            try:
                configure_logging(log_format="json", log_level="DEBUG")
            except BaseException as exc:  # pragma: no cover - surfaced below
                errors.append(exc)

        def run_get_logger() -> None:
            try:
                entered.wait(timeout=30.0)
                reader_ready.set()
                get_logger("test.concurrent")
            except BaseException as exc:  # pragma: no cover - surfaced below
                errors.append(exc)

        first = threading.Thread(target=run_configure)
        second = threading.Thread(target=run_get_logger)
        first.start()
        second.start()
        first.join(timeout=60.0)
        second.join(timeout=60.0)

        assert not errors
        assert not first.is_alive()
        assert not second.is_alive()
        assert calls == [("json", "DEBUG")]
        assert logging.getLogger().level == logging.DEBUG
        assert len(logging.getLogger().handlers) == 1

    def test_reinit_config_lock_after_fork_replaces_held_lock(self) -> None:
        """After a fork, the child gets a fresh lock instead of inheriting a held one."""
        original_lock = logging_config._CONFIG_LOCK
        with original_lock:
            logging_config._reinit_config_lock_after_fork()
            assert logging_config._CONFIG_LOCK is not original_lock
            configure_logging(log_level="DEBUG")
        assert logging.getLogger().level == logging.DEBUG

    def test_configure_logging_fast_path_skips_lock_when_already_configured(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Repeated configure_logging() calls return without acquiring _CONFIG_LOCK."""
        configure_logging(log_level="INFO")
        # entering None raises at once, where a held lock would hang the test
        monkeypatch.setattr(logging_config, "_CONFIG_LOCK", None)
        configure_logging(log_level="DEBUG")
        assert logging.getLogger().level == logging.INFO

    def test_reentrant_explicit_call_is_ignored(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A signal handler that interrupts the first explicit call cannot replace its settings."""
        real_apply = logging_config._apply_logging_configuration
        calls: list[object] = []

        def interrupted_apply(log_format: logging_config.LogFormat, log_level: object) -> None:
            calls.append(log_level)
            real_apply(log_format, log_level)
            if len(calls) == 1:
                # with a lock that is not reentrant, the call below would hang the test
                assert logging_config._CONFIG_LOCK.acquire(timeout=1.0)
                logging_config._CONFIG_LOCK.release()
                configure_logging(log_level="ERROR")

        monkeypatch.setattr(logging_config, "_apply_logging_configuration", interrupted_apply)
        configure_logging(log_level="DEBUG")
        assert calls == ["DEBUG"]
        assert logging.getLogger().level == logging.DEBUG

    def test_failed_explicit_call_can_be_retried(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An explicit call that is interrupted does not count as the first explicit configuration."""
        with monkeypatch.context() as patch:
            patch.setattr(logging_config, "_apply_logging_configuration", mock.Mock(side_effect=KeyboardInterrupt))
            with pytest.raises(KeyboardInterrupt):
                configure_logging(log_level="ERROR")
        configure_logging(log_level="DEBUG")
        assert logging.getLogger().level == logging.DEBUG

    @pytest.mark.skipif(
        not (hasattr(os, "fork") and hasattr(os, "register_at_fork")),
        reason="requires POSIX fork",
    )
    def test_fork_during_configure_logging_gives_child_complete_configuration(self) -> None:
        """A fork waits for a running configuration, so the child inherits all of it.

        The configuration lock must also be free afterward in both processes.
        """
        script = """
import logging
import os
import signal
import threading
import climate_indices
import structlog
from climate_indices import logging_config

app_handler = logging.NullHandler()
logging.getLogger().addHandler(app_handler)

fork_waiting = threading.Event()

class SignallingLock:
    # only the fork hook calls acquire(); configure_logging() uses the lock in a with statement
    real_lock = logging_config._CONFIG_LOCK

    def acquire(self):
        fork_waiting.set()
        self.real_lock.acquire()

    def release(self):
        self.real_lock.release()

    def __enter__(self):
        self.real_lock.acquire()

    def __exit__(self, *exc_info):
        self.real_lock.release()

logging_config._CONFIG_LOCK = SignallingLock()

# pause configuration halfway, until the fork waits for the lock
real_configure = structlog.configure
paused = threading.Event()

def paused_configure(**kwargs):
    paused.set()
    fork_waiting.wait(timeout=5.0)
    real_configure(**kwargs)

structlog.configure = paused_configure

def lock_is_free():
    # another thread must be able to take it, whichever thread holds it now
    def take_lock():
        with logging_config._CONFIG_LOCK:
            pass

    thread = threading.Thread(target=take_lock, daemon=True)
    thread.start()
    thread.join(timeout=5.0)
    return not thread.is_alive()

threading.Thread(target=climate_indices.configure_logging, kwargs={"log_level": "DEBUG"}, daemon=True).start()
if not paused.wait(timeout=5.0):
    raise SystemExit("configure_logging() did not reach structlog.configure()")

pid = os.fork()
if pid == 0:
    # a deadlocked child kills itself, so it cannot outlive the test
    signal.alarm(10)
    root = logging.getLogger()
    inherited = (
        logging_config._EXPLICITLY_CONFIGURED and app_handler in root.handlers and root.level == logging.DEBUG
    )
    os._exit(0 if inherited and lock_is_free() else 1)

_, status = os.waitpid(pid, 0)
if os.waitstatus_to_exitcode(status) != 0 or not lock_is_free():
    raise SystemExit(1)
"""
        env = {name: value for name, value in os.environ.items() if name != ENV_LOG_LEVEL}
        subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=env,
            timeout=30.0,
            check=True,
        )

    @pytest.mark.skipif(
        not (hasattr(os, "fork") and hasattr(os, "register_at_fork")),
        reason="requires POSIX fork",
    )
    @pytest.mark.parametrize(
        ("phase", "expected"),
        [("before", "True 1"), ("after_in_parent", "True 0"), ("after_in_child", "False 1")],
    )
    def test_configure_logging_works_in_an_earlier_fork_callback(self, phase: str, expected: str) -> None:
        """A fork callback registered before the import runs while the library's hooks hold the lock.

        ``expected`` is whether the callback configured the parent, then the child.
        """
        script = """
import logging
import os
import signal
import sys

def configure():
    # a deadlocked process kills itself, so it cannot outlive the test
    signal.alarm(5)
    climate_indices.configure_logging(log_level="DEBUG")
    signal.alarm(0)

os.register_at_fork(**{sys.argv[1]: configure})
import climate_indices

pid = os.fork()
configured = logging.getLogger().level == logging.DEBUG
if pid == 0:
    os._exit(int(configured))
_, status = os.waitpid(pid, 0)
print(configured, os.waitstatus_to_exitcode(status))
"""
        result = subprocess.run(
            [sys.executable, "-c", script, phase],
            capture_output=True,
            text=True,
            timeout=30.0,
            check=True,
        )
        assert result.stdout.strip() == expected

    def test_explicit_call_takes_effect_after_import(self) -> None:
        """In a new process, configure_logging() works after the package is imported.

        This runs without _reset_logging_for_testing(), which a user never calls. It
        also logs from a library logger first used before the call.
        """
        script = """
import logging
import climate_indices
import structlog
from climate_indices.compute import _logger

_logger.warning("before")
climate_indices.configure_logging(log_format="json", log_level="DEBUG")
_logger.debug("library")
structlog.get_logger("x").warning("hello")
print(logging.getLevelName(logging.getLogger().level))
"""
        env = {name: value for name, value in os.environ.items() if name != ENV_LOG_LEVEL}
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=env,
            timeout=30.0,
            check=True,
        )

        assert result.stdout.strip() == "DEBUG"
        # a dependency may print a warning on stderr during the import, so read only the JSON lines
        lines = result.stderr.splitlines()
        events = [json.loads(line) for line in lines if line.startswith("{")]
        assert any("before" in line for line in lines if not line.startswith("{"))
        # the replaced console handler does not print the event a second time
        assert sum("hello" in line for line in lines) == 1
        assert [(event["event"], event["level"]) for event in events] == [("library", "debug"), ("hello", "warning")]

    def test_default_configuration_uses_a_single_stream_handler(self) -> None:
        """Default setup installs one StreamHandler and no FileHandler."""
        configure_logging()
        handlers = logging.getLogger().handlers
        assert len(handlers) == 1
        assert isinstance(handlers[0], logging.StreamHandler)
        assert not isinstance(handlers[0], logging.FileHandler)


class TestJSONOutput:
    """JSON rendering meets the machine-parseable contract log aggregators need."""

    def test_event_carries_required_top_level_fields(self) -> None:
        """Required fields and bound context appear at the top level."""
        stream = _capture_stream()
        get_logger("test.module").bind(count=42).info("test event")

        event = _parse_events(stream)[0]
        assert REQUIRED_JSON_FIELDS.issubset(event)
        assert event["event"] == "test event"
        assert event["level"] == "info"
        assert event["logger"] == "test.module"
        assert event["count"] == 42

    def test_timestamp_is_utc_iso8601(self) -> None:
        """Timestamps parse as ISO 8601 with a UTC offset."""
        stream = _capture_stream()
        get_logger("test").info("test event")

        timestamp = _parse_events(stream)[0]["timestamp"]
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        assert parsed.utcoffset() == timedelta(0)

    def test_output_is_one_json_object_per_line(self) -> None:
        """Each log line is an independently parseable JSON object (NDJSON)."""
        stream = _capture_stream()
        logger = get_logger("test")
        for message in ("first", "second", "third"):
            logger.info(message)

        assert [event["event"] for event in _parse_events(stream)] == ["first", "second", "third"]

    def test_special_characters_round_trip(self) -> None:
        """Quotes, backslashes, newlines, tabs, and unicode survive serialization."""
        stream = _capture_stream()
        message = 'quotes "x", path\\to, newline\nand tab\t + température 25°C'
        get_logger("test").info(message)

        assert _parse_events(stream)[0]["event"] == message

    def test_exception_traceback_is_included(self) -> None:
        """exc_info=True renders the exception type and message into the event."""
        stream = _capture_stream()
        logger = get_logger("test")
        try:
            raise ValueError("test exception")
        except ValueError:
            logger.error("caught exception", exc_info=True)

        exception = _parse_events(stream)[0]["exception"]
        assert "ValueError" in exception
        assert "test exception" in exception


class TestConsoleOutput:
    """Console rendering stays human-readable."""

    def test_event_text_and_level_appear(self) -> None:
        """The event text and level appear in console output."""
        stream = _capture_stream(log_format="console", log_level="INFO")
        get_logger("test").warning("console warning text")

        output = stream.getvalue()
        assert "console warning text" in output
        assert "warning" in output.lower()

    def test_stdlib_exception_renders_a_plain_traceback_without_locals(self) -> None:
        """A stdlib logger's traceback is plain text and omits frame locals, even with rich installed."""
        stream = _capture_stream(log_format="console", log_level="INFO")
        frame_local = "frame-local-sentinel"
        try:
            # the message is upper-cased so only a locals dump can print the sentinel
            raise ValueError(frame_local.upper())
        except ValueError:
            logging.getLogger("test.stdlib").exception("caught exception")

        output = stream.getvalue()
        assert "Traceback (most recent call last):" in output
        assert "ValueError: FRAME-LOCAL-SENTINEL" in output
        assert frame_local not in output


class TestTransformStartedEvent:
    """The transform's started event names the family by ``Family.log_label``, else by its value."""

    @pytest.mark.parametrize(
        ("distribution", "label"),
        [(indices.Distribution.pearson, "pearson3"), (indices.Distribution.gamma, "gamma")],
        ids=["pearson", "gamma"],
    )
    def test_distribution_label(self, precips_mm_monthly, distribution, label) -> None:
        stream = _capture_stream(log_level="INFO")
        transform = getattr(compute, f"transform_fitted_{distribution.value}")

        transform(precips_mm_monthly, 1895, 1981, 2010, compute.Periodicity.monthly)

        started = _events_named(stream, "distribution_transform_started")
        assert [event["distribution"] for event in started] == [label]


class TestCalculationLifecycle:
    """Every public index emits exactly one started and one completed event."""

    def test_spi(
        self,
        precips_mm_monthly,
        data_year_start_monthly,
        calibration_year_start_monthly,
        calibration_year_end_monthly,
    ) -> None:
        stream = _capture_stream(log_level="INFO")
        result = indices.spi(
            values=precips_mm_monthly,
            scale=6,
            distribution=indices.Distribution.gamma,
            data_start_year=data_year_start_monthly,
            calibration_year_initial=calibration_year_start_monthly,
            calibration_year_final=calibration_year_end_monthly,
            periodicity=compute.Periodicity.monthly,
        )

        started = _events_named(stream, "calculation_started")
        completed = _events_named(stream, "calculation_completed")
        assert len(started) == 1
        assert len(completed) == 1
        assert started[0]["index_type"] == "spi"
        assert started[0]["scale"] == 6
        assert started[0]["distribution"] == "gamma"
        assert "input_shape" in started[0]
        assert completed[0]["duration_ms"] > 0
        assert tuple(completed[0]["output_shape"]) == result.shape

    def test_standardized_index(
        self,
        precips_mm_monthly,
        data_year_start_monthly,
        calibration_year_start_monthly,
        calibration_year_end_monthly,
    ) -> None:
        """The generic NumPy API emits its lifecycle events under its own index_type."""
        stream = _capture_stream(log_level="INFO")
        result = indices.standardized_index(
            values=precips_mm_monthly,
            scale=6,
            distribution=indices.Distribution.gamma,
            data_start_year=data_year_start_monthly,
            calibration_year_initial=calibration_year_start_monthly,
            calibration_year_final=calibration_year_end_monthly,
            periodicity=compute.Periodicity.monthly,
        )

        started = _events_named(stream, "calculation_started")
        completed = _events_named(stream, "calculation_completed")
        assert len(started) == 1
        assert len(completed) == 1
        assert started[0]["index_type"] == "standardized_index"
        assert started[0]["scale"] == 6
        assert started[0]["distribution"] == "gamma"
        assert "input_shape" in started[0]
        assert completed[0]["duration_ms"] > 0
        assert tuple(completed[0]["output_shape"]) == result.shape

    def test_spei(
        self,
        precips_mm_monthly,
        pet_thornthwaite_mm,
        data_year_start_monthly,
        calibration_year_start_monthly,
        calibration_year_end_monthly,
    ) -> None:
        stream = _capture_stream(log_level="INFO")
        result = indices.spei(
            precips_mm=precips_mm_monthly,
            pet_mm=pet_thornthwaite_mm,
            scale=6,
            distribution=indices.Distribution.gamma,
            periodicity=compute.Periodicity.monthly,
            data_start_year=data_year_start_monthly,
            calibration_year_initial=calibration_year_start_monthly,
            calibration_year_final=calibration_year_end_monthly,
        )

        started = _events_named(stream, "calculation_started")
        completed = _events_named(stream, "calculation_completed")
        assert len(started) == 1
        assert len(completed) == 1
        assert started[0]["index_type"] == "spei"
        assert started[0]["scale"] == 6
        assert started[0]["distribution"] == "gamma"
        assert "input_shape" in started[0]
        assert completed[0]["duration_ms"] > 0
        assert tuple(completed[0]["output_shape"]) == result.shape

    def test_eddi(
        self,
        pet_thornthwaite_mm,
        data_year_start_monthly,
        calibration_year_start_monthly,
        calibration_year_end_monthly,
    ) -> None:
        stream = _capture_stream(log_level="INFO")
        result = indices.eddi(
            pet_values=pet_thornthwaite_mm,
            scale=6,
            data_start_year=data_year_start_monthly,
            calibration_year_initial=calibration_year_start_monthly,
            calibration_year_final=calibration_year_end_monthly,
            periodicity=compute.Periodicity.monthly,
        )

        started = _events_named(stream, "calculation_started")
        completed = _events_named(stream, "calculation_completed")
        assert len(started) == 1
        assert len(completed) == 1
        assert started[0]["index_type"] == "eddi"
        assert started[0]["scale"] == 6
        assert "distribution" not in started[0]
        assert "input_shape" in started[0]
        assert completed[0]["duration_ms"] > 0
        assert tuple(completed[0]["output_shape"]) == result.shape

    def test_percentage_of_normal(
        self,
        precips_mm_monthly,
        data_year_start_monthly,
        calibration_year_start_monthly,
        calibration_year_end_monthly,
    ) -> None:
        stream = _capture_stream(log_level="INFO")
        result = indices.percentage_of_normal(
            values=precips_mm_monthly.flatten(),
            scale=6,
            data_start_year=data_year_start_monthly,
            calibration_year_initial=calibration_year_start_monthly,
            calibration_year_final=calibration_year_end_monthly,
            periodicity=compute.Periodicity.monthly,
        )

        started = _events_named(stream, "calculation_started")
        completed = _events_named(stream, "calculation_completed")
        assert len(started) == 1
        assert len(completed) == 1
        assert started[0]["index_type"] == "percentage_of_normal"
        assert started[0]["scale"] == 6
        assert "distribution" not in started[0]
        assert "input_shape" in started[0]
        assert completed[0]["duration_ms"] > 0
        assert tuple(completed[0]["output_shape"]) == result.shape

    def test_pet_thornthwaite(
        self,
        temps_celsius,
        latitude_degrees,
        data_year_start_monthly,
    ) -> None:
        stream = _capture_stream(log_level="INFO")
        result = indices.pet(
            temperature_celsius=temps_celsius,
            latitude_degrees=latitude_degrees,
            data_start_year=data_year_start_monthly,
        )

        started = _events_named(stream, "calculation_started")
        completed = _events_named(stream, "calculation_completed")
        assert len(started) == 1
        assert len(completed) == 1
        assert started[0]["index_type"] == "pet_thornthwaite"
        assert "scale" not in started[0]
        assert "distribution" not in started[0]
        assert "input_shape" in started[0]
        assert completed[0]["duration_ms"] > 0
        assert tuple(completed[0]["output_shape"]) == result.shape

    def test_pci(self, rain_mm_366) -> None:
        stream = _capture_stream(log_level="INFO")
        indices.pci(rainfall_mm=rain_mm_366.flatten())

        started = _events_named(stream, "calculation_started")
        completed = _events_named(stream, "calculation_completed")
        assert len(started) == 1
        assert len(completed) == 1
        assert started[0]["index_type"] == "pci"
        assert "scale" not in started[0]
        assert "distribution" not in started[0]
        assert "input_shape" in started[0]
        assert completed[0]["duration_ms"] > 0
        assert "output_shape" in completed[0]

    def test_eto_hargreaves(
        self,
        hargreaves_daily_tmin_celsius,
        hargreaves_daily_tmax_celsius,
        hargreaves_daily_tmean_celsius,
        hargreaves_latitude_degrees,
    ) -> None:
        stream = _capture_stream(log_level="INFO")
        result = eto_hargreaves(
            daily_tmin_celsius=hargreaves_daily_tmin_celsius,
            daily_tmax_celsius=hargreaves_daily_tmax_celsius,
            daily_tmean_celsius=hargreaves_daily_tmean_celsius,
            latitude_degrees=hargreaves_latitude_degrees,
        )

        started = _events_named(stream, "calculation_started")
        completed = _events_named(stream, "calculation_completed")
        assert len(started) == 1
        assert len(completed) == 1
        assert started[0]["index_type"] == "pet_hargreaves"
        assert "input_shape" in started[0]
        assert completed[0]["duration_ms"] > 0
        assert tuple(completed[0]["output_shape"]) == result.shape

    def test_pdsi(
        self,
        palmer_division_precip_pet,
        data_year_start_monthly,
        calibration_year_start_palmer,
        calibration_year_end_palmer,
    ) -> None:
        precips, pet = palmer_division_precip_pet
        stream = _capture_stream(log_level="INFO")
        result = palmer.pdsi(
            precips,
            pet,
            4.5,
            data_year_start_monthly,
            calibration_year_start_palmer,
            calibration_year_end_palmer,
        )

        started = _events_named(stream, "calculation_started")
        completed = _events_named(stream, "calculation_completed")
        assert len(started) == 1
        assert len(completed) == 1
        assert started[0]["index_type"] == "pdsi"
        assert tuple(started[0]["input_shape"]) == precips.shape
        assert completed[0]["duration_ms"] > 0
        assert completed[0]["output_elements"] == result[0].size

    def test_scpdsi(
        self,
        palmer_division_precip_pet,
        data_year_start_monthly,
        calibration_year_start_palmer,
        calibration_year_end_palmer,
    ) -> None:
        precips, pet = palmer_division_precip_pet
        stream = _capture_stream(log_level="INFO")
        result = palmer.scpdsi(
            precips,
            pet,
            4.5,
            data_year_start_monthly,
            calibration_year_start_palmer,
            calibration_year_end_palmer,
        )

        started = _events_named(stream, "calculation_started")
        completed = _events_named(stream, "calculation_completed")
        assert len(started) == 1
        assert len(completed) == 1
        assert started[0]["index_type"] == "scpdsi"
        assert tuple(started[0]["input_shape"]) == precips.shape
        assert completed[0]["duration_ms"] > 0
        assert completed[0]["output_elements"] == result[0].size


class TestAllMissingLifecycle:
    """All-missing input is a successful early return, not a failure."""

    @staticmethod
    def _assert_all_missing(stream: StringIO, result: np.ndarray, index_type: str) -> None:
        assert np.all(np.isnan(result))
        started = _events_named(stream, "calculation_started")
        completed = _events_named(stream, "calculation_completed")
        assert len(started) == 1
        assert len(completed) == 1
        assert started[0]["index_type"] == index_type
        assert "duration_ms" in completed[0]
        assert len(_events_named(stream, "calculation_failed")) == 0

    def test_spi(self) -> None:
        stream = _capture_stream(log_level="INFO")
        result = indices.spi(
            values=np.full(240, np.nan),
            scale=3,
            distribution=indices.Distribution.gamma,
            data_start_year=2000,
            calibration_year_initial=2000,
            calibration_year_final=2019,
            periodicity=compute.Periodicity.monthly,
        )
        self._assert_all_missing(stream, result, "spi")

    def test_spei(self) -> None:
        stream = _capture_stream(log_level="INFO")
        result = indices.spei(
            precips_mm=np.full(240, np.nan),
            pet_mm=np.full(240, np.nan),
            scale=3,
            distribution=indices.Distribution.gamma,
            periodicity=compute.Periodicity.monthly,
            data_start_year=2000,
            calibration_year_initial=2000,
            calibration_year_final=2019,
        )
        self._assert_all_missing(stream, result, "spei")

    def test_pet_thornthwaite(self, latitude_degrees) -> None:
        stream = _capture_stream(log_level="INFO")
        result = indices.pet(
            temperature_celsius=np.full(240, np.nan),
            latitude_degrees=latitude_degrees,
            data_start_year=2000,
        )
        self._assert_all_missing(stream, result, "pet_thornthwaite")

    def test_pci(self) -> None:
        stream = _capture_stream(log_level="INFO")
        result = indices.pci(rainfall_mm=np.full(366, np.nan))
        self._assert_all_missing(stream, result, "pci")

    def test_standardized_index_spatial(self) -> None:
        stream = _capture_stream(log_level="INFO")
        values = np.full((240, 2, 3), np.nan)
        result = indices.standardized_index(
            values=values,
            scale=3,
            distribution=indices.Distribution.gamma,
            data_start_year=2000,
            calibration_year_initial=2000,
            calibration_year_final=2019,
            periodicity=compute.Periodicity.monthly,
            spatial_time_major=True,
        )
        assert result.shape == values.shape
        self._assert_all_missing(stream, result, "standardized_index")


class TestCalculationFailureHelper:
    """The shared calculation_failed helper emits the standard error context."""

    def test_log_calculation_failure_emits_error_context(self) -> None:
        stream = _capture_stream(log_level="DEBUG")
        log = get_logger("test.failure")
        try:
            raise ValueError("boom")
        except ValueError as exc:
            log_calculation_failure(log, exc, calibration_period="1981-2010")

        failed = _events_named(stream, "calculation_failed")
        assert len(failed) == 1
        event = failed[0]
        assert event["level"] == "error"
        assert event["error_type"] == "ValueError"
        assert event["error_message"] == "boom"
        assert event["calibration_period"] == "1981-2010"
        assert "boom" in event["exception"]


class TestCalculationFailureContext:
    """Failure paths emit one calculation_failed event carrying error context.

    Asserted for the indices whose failure payload includes error fields;
    Palmer's event carries no error context (ADR-0008), so its payload is
    intentionally not asserted here.
    """

    @pytest.mark.usefixtures("python_backend")
    def test_spi_gamma_failure(
        self,
        precips_mm_monthly,
        data_year_start_monthly,
        calibration_year_start_monthly,
        calibration_year_end_monthly,
    ) -> None:
        stream = _capture_stream(log_level="INFO")
        with mock.patch("scipy.stats.gamma.cdf", side_effect=ValueError("CDF computation failed")):
            with pytest.raises(compute.DistributionFittingError):
                indices.spi(
                    values=precips_mm_monthly,
                    scale=6,
                    distribution=indices.Distribution.gamma,
                    data_start_year=data_year_start_monthly,
                    calibration_year_initial=calibration_year_start_monthly,
                    calibration_year_final=calibration_year_end_monthly,
                    periodicity=compute.Periodicity.monthly,
                )

        failed = _events_named(stream, "calculation_failed")
        assert len(failed) == 1
        event = failed[0]
        assert event["level"] == "error"
        assert event["index_type"] == "spi"
        assert event["scale"] == 6
        assert event["distribution"] == "gamma"
        assert "input_shape" in event
        assert event["error_type"] == "DistributionFittingError"
        assert "CDF computation failed" in event["error_message"]
        assert event["calibration_period"] == f"{calibration_year_start_monthly}-{calibration_year_end_monthly}"
        assert "CDF computation failed" in event["exception"]

    @pytest.mark.usefixtures("python_backend")
    def test_spei_gamma_failure(
        self,
        precips_mm_monthly,
        pet_thornthwaite_mm,
        data_year_start_monthly,
        calibration_year_start_monthly,
        calibration_year_end_monthly,
    ) -> None:
        stream = _capture_stream(log_level="INFO")
        with mock.patch("scipy.stats.gamma.cdf", side_effect=ValueError("Gamma CDF failed")):
            with pytest.raises(compute.DistributionFittingError):
                indices.spei(
                    precips_mm=precips_mm_monthly,
                    pet_mm=pet_thornthwaite_mm,
                    scale=6,
                    distribution=indices.Distribution.gamma,
                    periodicity=compute.Periodicity.monthly,
                    data_start_year=data_year_start_monthly,
                    calibration_year_initial=calibration_year_start_monthly,
                    calibration_year_final=calibration_year_end_monthly,
                )

        failed = _events_named(stream, "calculation_failed")
        assert len(failed) == 1
        event = failed[0]
        assert event["index_type"] == "spei"
        assert event["scale"] == 6
        assert event["distribution"] == "gamma"
        assert event["error_type"] == "DistributionFittingError"
        assert "Gamma CDF failed" in event["error_message"]
        assert event["calibration_period"] == f"{calibration_year_start_monthly}-{calibration_year_end_monthly}"

    def test_spei_incompatible_arrays(
        self,
        data_year_start_monthly,
        calibration_year_start_monthly,
        calibration_year_end_monthly,
    ) -> None:
        stream = _capture_stream(log_level="INFO")
        with pytest.raises(ValueError, match="Incompatible"):
            indices.spei(
                precips_mm=np.random.rand(240),
                pet_mm=np.random.rand(120),
                scale=3,
                distribution=indices.Distribution.gamma,
                periodicity=compute.Periodicity.monthly,
                data_start_year=data_year_start_monthly,
                calibration_year_initial=calibration_year_start_monthly,
                calibration_year_final=calibration_year_end_monthly,
            )

        failed = _events_named(stream, "calculation_failed")
        assert len(failed) == 1
        assert failed[0]["index_type"] == "spei"
        assert failed[0]["error_type"] == "ValueError"

    def test_percentage_of_normal_invalid_calibration(self) -> None:
        stream = _capture_stream(log_level="INFO")
        with pytest.raises(InvalidArgumentError, match="calibration start year"):
            indices.percentage_of_normal(
                values=np.random.rand(240),
                scale=6,
                data_start_year=2010,
                calibration_year_initial=2000,
                calibration_year_final=2019,
                periodicity=compute.Periodicity.monthly,
            )

        failed = _events_named(stream, "calculation_failed")
        assert len(failed) == 1
        event = failed[0]
        assert event["index_type"] == "percentage_of_normal"
        assert event["scale"] == 6
        assert "distribution" not in event
        assert event["error_type"] == "CalibrationPeriodError"
        assert event["calibration_period"] == "2000-2019"

    def test_pet_invalid_latitude(self) -> None:
        stream = _capture_stream(log_level="INFO")
        with pytest.raises(ValueError, match="Invalid latitude"):
            indices.pet(
                temperature_celsius=np.random.rand(240),
                latitude_degrees=100.0,
                data_start_year=2000,
            )

        failed = _events_named(stream, "calculation_failed")
        assert len(failed) == 1
        event = failed[0]
        assert event["index_type"] == "pet_thornthwaite"
        assert "scale" not in event
        assert "distribution" not in event
        assert "calibration_period" not in event
        assert event["error_type"] == "ValueError"
        assert "Invalid latitude" in event["error_message"]

    def test_pci_invalid_length(self) -> None:
        stream = _capture_stream(log_level="INFO")
        with pytest.raises(InvalidArgumentError, match="365 or 366"):
            indices.pci(rainfall_mm=np.random.rand(100))

        failed = _events_named(stream, "calculation_failed")
        assert len(failed) == 1
        event = failed[0]
        assert event["index_type"] == "pci"
        assert "scale" not in event
        assert "distribution" not in event
        assert "calibration_period" not in event
        assert event["error_type"] == "InvalidArgumentError"

    def test_eto_hargreaves_computation_error(self) -> None:
        stream = _capture_stream(log_level="INFO")
        with mock.patch("climate_indices.utils.reshape_to_2d", side_effect=RuntimeError("Reshape failed")):
            with pytest.raises(RuntimeError, match="Reshape failed"):
                eto_hargreaves(
                    daily_tmin_celsius=np.random.rand(366),
                    daily_tmax_celsius=np.random.rand(366),
                    daily_tmean_celsius=np.random.rand(366),
                    latitude_degrees=40.0,
                )

        failed = _events_named(stream, "calculation_failed")
        assert len(failed) == 1
        event = failed[0]
        assert event["index_type"] == "pet_hargreaves"
        assert event["error_type"] == "RuntimeError"
        assert "Reshape failed" in event["error_message"]

    def test_eddi_invalid_shape(self) -> None:
        stream = _capture_stream(log_level="INFO")
        with pytest.raises(DataShapeError, match="Invalid shape of input array"):
            indices.eddi(
                pet_values=np.random.rand(10, 12, 5),
                scale=1,
                data_start_year=2000,
                calibration_year_initial=2000,
                calibration_year_final=2019,
                periodicity=compute.Periodicity.monthly,
            )

        failed = _events_named(stream, "calculation_failed")
        assert len(failed) == 1
        event = failed[0]
        assert event["index_type"] == "eddi"
        assert event["scale"] == 1
        assert "distribution" not in event
        assert event["error_type"] == "DataShapeError"
        assert "Invalid shape of input array" in event["error_message"]
        assert event["calibration_period"] == "2000-2019"


class TestFailureLifecycle:
    """Failure paths still honor the lifecycle contract and never leak data."""

    @pytest.mark.usefixtures("python_backend")
    def test_failure_does_not_emit_completed(
        self,
        precips_mm_monthly,
        data_year_start_monthly,
        calibration_year_start_monthly,
        calibration_year_end_monthly,
    ) -> None:
        stream = _capture_stream(log_level="INFO")
        with mock.patch("scipy.stats.gamma.cdf", side_effect=ValueError("Test error")):
            with pytest.raises(compute.DistributionFittingError):
                indices.spi(
                    values=precips_mm_monthly,
                    scale=6,
                    distribution=indices.Distribution.gamma,
                    data_start_year=data_year_start_monthly,
                    calibration_year_initial=calibration_year_start_monthly,
                    calibration_year_final=calibration_year_end_monthly,
                    periodicity=compute.Periodicity.monthly,
                )

        assert len(_events_named(stream, "calculation_started")) == 1
        assert len(_events_named(stream, "calculation_failed")) == 1
        assert len(_events_named(stream, "calculation_completed")) == 0

    def test_pearson_fallback_success_emits_no_failure(
        self,
        precips_mm_monthly,
        data_year_start_monthly,
        calibration_year_start_monthly,
        calibration_year_end_monthly,
    ) -> None:
        stream = _capture_stream(log_level="INFO")
        with mock.patch(
            "climate_indices.compute.pearson_parameters",
            side_effect=compute.DistributionFittingError("Pearson failed"),
        ):
            result = indices.spi(
                values=precips_mm_monthly,
                scale=3,
                distribution=indices.Distribution.pearson,
                data_start_year=data_year_start_monthly,
                calibration_year_initial=calibration_year_start_monthly,
                calibration_year_final=calibration_year_end_monthly,
                periodicity=compute.Periodicity.monthly,
            )

        assert result.size == precips_mm_monthly.size
        assert len(_events_named(stream, "calculation_failed")) == 0
        assert len(_events_named(stream, "calculation_completed")) == 1

    def test_pearson_and_gamma_fallback_failure_emits_failed(
        self,
        precips_mm_monthly,
        data_year_start_monthly,
        calibration_year_start_monthly,
        calibration_year_end_monthly,
    ) -> None:
        stream = _capture_stream(log_level="INFO")
        with mock.patch(
            "climate_indices.compute.pearson_parameters",
            side_effect=compute.DistributionFittingError("Pearson failed"),
        ):
            with mock.patch(
                "climate_indices.compute.gamma_parameters",
                side_effect=RuntimeError("Gamma fallback failed"),
            ):
                with pytest.raises(RuntimeError, match="Gamma fallback failed"):
                    indices.spi(
                        values=precips_mm_monthly,
                        scale=6,
                        distribution=indices.Distribution.pearson,
                        data_start_year=data_year_start_monthly,
                        calibration_year_initial=calibration_year_start_monthly,
                        calibration_year_final=calibration_year_end_monthly,
                        periodicity=compute.Periodicity.monthly,
                    )

        failed = _events_named(stream, "calculation_failed")
        assert len(failed) == 1
        assert failed[0]["index_type"] == "spi"
        assert failed[0]["distribution"] == "pearson"
        assert failed[0]["error_type"] == "RuntimeError"
        assert "Gamma fallback failed" in failed[0]["error_message"]
        assert len(_events_named(stream, "calculation_completed")) == 0

    @pytest.mark.usefixtures("python_backend")
    def test_logs_never_contain_input_values(
        self,
        precips_mm_monthly,
        data_year_start_monthly,
        calibration_year_start_monthly,
        calibration_year_end_monthly,
    ) -> None:
        stream = _capture_stream(log_level="INFO")
        indices.spi(
            values=precips_mm_monthly,
            scale=6,
            distribution=indices.Distribution.gamma,
            data_start_year=data_year_start_monthly,
            calibration_year_initial=calibration_year_start_monthly,
            calibration_year_final=calibration_year_end_monthly,
            periodicity=compute.Periodicity.monthly,
        )
        with mock.patch("scipy.stats.gamma.cdf", side_effect=ValueError("Test error")):
            with pytest.raises(compute.DistributionFittingError):
                indices.spi(
                    values=precips_mm_monthly,
                    scale=6,
                    distribution=indices.Distribution.gamma,
                    data_start_year=data_year_start_monthly,
                    calibration_year_initial=calibration_year_start_monthly,
                    calibration_year_final=calibration_year_end_monthly,
                    periodicity=compute.Periodicity.monthly,
                )

        raw_logs = stream.getvalue()
        for value in precips_mm_monthly.flatten()[:10]:
            if not np.isnan(value):
                assert str(float(value)) not in raw_logs, f"Found data value {float(value)} in logs"
        for event in _parse_events(stream):
            assert "values" not in event
            assert "precips_mm" not in event
            assert "temperature_celsius" not in event


class TestDailyRecurrenceLifecycle:
    """The shared daily runtime reports the caller's API shape and guards caller finalization."""

    def test_kbdi_completion_reports_the_returned_shape(self) -> None:
        """A one-dimensional KBDI series logs (days,), not the internal (days, 1)."""
        stream = _capture_stream(log_level="INFO")
        result = fire.kbdi(np.zeros(30), np.full(30, 25.0), 1000.0)

        completed = _events_named(stream, "calculation_completed")
        assert len(completed) == 1
        assert result.shape == (30,)
        assert tuple(completed[0]["output_shape"]) == result.shape

    def test_finalize_failure_emits_failed_not_completed(self) -> None:
        """A failure in the caller's finalize step cannot leave a success event behind."""
        stream = _capture_stream(log_level="INFO")
        component = _recurrence.DailyRecurrence(
            "probe",
            np.zeros(1),
            lambda day, active: np.zeros(1),
            np.ones((3, 1), dtype=np.bool_),
            np.ones(1, dtype=np.bool_),
            np.full(1, -1, dtype=np.int64),
        )

        def finalize(values: object, gaps: object) -> object:
            raise RuntimeError("finalize boom")

        with pytest.raises(RuntimeError, match="finalize boom"):
            _recurrence.run_daily_recurrences(
                (component,),
                memory_arrays=(),
                spin_up=0,
                nan_policy="propagate",
                max_gap_days=0,
                system_name="probe",
                fast_path=False,
                finalize=finalize,
            )

        assert len(_events_named(stream, "calculation_completed")) == 0
        assert len(_events_named(stream, "calculation_failed")) == 1


class TestFittingLogReportsTheWindowUsed:
    """The fit's log lines name the years it fitted, not the years asked for (#1050)."""

    @pytest.mark.parametrize("fit", ["gamma_parameters", "pearson_parameters"])
    def test_fitting_events_carry_the_clamped_window(self, fit: str) -> None:
        stream = _capture_stream(log_level="INFO")
        values = np.random.default_rng(0).gamma(2.0, 30.0, size=31 * 12)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            getattr(compute, fit)(values, 1990, 1981, 2010, compute.Periodicity.monthly)

        (started,) = _events_named(stream, "distribution_fitting_started")
        (completed,) = _events_named(stream, "distribution_fitting_completed")
        assert started["calibration_period"] == "1981-2010"
        assert completed["calibration_period"] == "1990-2020"

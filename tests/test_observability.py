"""Observability tests: logging configuration and calculation lifecycle events.

Consolidated from ``test_logging.py``, ``test_logging_config.py``,
``test_calculation_event_logging.py``, and ``test_error_context_logging.py``
(issue #915).  The calculation lifecycle contract is exercised once per public
index through the public API; JSON/console rendering, level resolution, and
failure context are covered by the shared cases in this module.
"""

from __future__ import annotations

import inspect
import json
import logging
import os
import subprocess
import sys
import threading
import time
import warnings
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from io import StringIO
from unittest import mock

import numpy as np
import pytest
import structlog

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
        handler.setFormatter(root.handlers[-1].formatter)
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
            (logging.NOTSET, None, logging.NOTSET),
            ("NOTSET", None, logging.NOTSET),
            (logging.DEBUG, None, logging.DEBUG),
            (logging.WARNING, None, logging.WARNING),
            (logging.CRITICAL, None, logging.CRITICAL),
            (999, None, logging.INFO),
            (True, None, logging.INFO),
            (False, None, logging.INFO),
        ],
    )
    def test_level_resolution(
        self,
        explicit: object | None,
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
        """The first explicit configuration wins; later explicit calls do not change the level."""
        configure_logging(log_level="INFO")
        configure_logging(log_level="DEBUG")
        assert logging.getLogger().level == logging.INFO

    def test_get_logger_does_not_configure_root_logging(self) -> None:
        """Getting a logger leaves root logging untouched until explicit configuration."""
        root = logging.getLogger()
        root.setLevel(logging.ERROR)
        get_logger("test.auto")
        assert root.level == logging.ERROR
        configure_logging(log_format="json", log_level="DEBUG")
        assert root.level == logging.DEBUG
        configure_logging(log_format="console", log_level="ERROR")
        assert root.level == logging.DEBUG

    def test_get_logger_keeps_an_explicit_configuration(self) -> None:
        """A logger created after configure_logging() does not restore the defaults."""
        configure_logging(log_level="ERROR")
        get_logger("test.module")
        assert logging.getLogger().level == logging.ERROR

    def test_preserved_logging_state_forgets_an_explicit_call(self) -> None:
        """An explicit call inside preserved_logging_state() does not disable one in a later test."""
        get_logger("test.module")
        with conftest.preserved_logging_state():
            configure_logging(log_level="ERROR")
        configure_logging(log_level="DEBUG")
        assert logging.getLogger().level == logging.DEBUG

    def test_explicit_configure_keeps_application_handlers(self) -> None:
        """An explicit call keeps application handlers added before configuration."""
        root = logging.getLogger()
        application_handler = logging.StreamHandler(StringIO())
        formatter = logging.Formatter("%(message)s")
        application_handler.setFormatter(formatter)
        root.addHandler(application_handler)
        logger = get_logger("test.app")
        configure_logging(log_format="json")
        logger.warning("still attached")

        assert application_handler in root.handlers
        assert application_handler.formatter is formatter
        assert "still attached" in application_handler.stream.getvalue()
        assert isinstance(root.handlers[-1].formatter, structlog.stdlib.ProcessorFormatter)
        assert isinstance(root.handlers[-1].formatter.processors[-1], structlog.processors.JSONRenderer)

    def test_explicit_configure_keeps_an_application_handler_with_the_same_name(self) -> None:
        """A handler that the application gave the package handler's name is not taken over."""
        root = logging.getLogger()
        application_handler = logging.StreamHandler(StringIO())
        application_handler.name = logging_config.__name__
        root.addHandler(application_handler)

        configure_logging(log_format="json")

        assert application_handler.formatter is None
        assert sum(handler.name == logging_config.__name__ for handler in root.handlers) == 2

    def test_explicit_configure_does_not_skip_handler_during_emission(self) -> None:
        """Adding a handler during an active emission does not skip a sibling handler."""
        in_emit = threading.Event()
        resume_emit = threading.Event()

        class PausingStream(StringIO):
            def __init__(self) -> None:
                super().__init__()
                self._paused = False

            def write(self, s: str) -> int:
                if not self._paused:
                    self._paused = True
                    in_emit.set()
                    assert resume_emit.wait(timeout=5)
                return super().write(s)

        seen_by_app: list[str] = []

        class RecordingHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                seen_by_app.append(record.getMessage())

        root = logging.getLogger()
        stream = PausingStream()
        root.addHandler(logging.StreamHandler(stream))
        root.addHandler(RecordingHandler())

        worker_errors: list[BaseException] = []

        def emit_first_warning() -> None:
            try:
                get_logger("test.active").warning("first warning")
            except BaseException as exc:
                worker_errors.append(exc)

        worker = threading.Thread(target=emit_first_warning)
        worker.start()
        try:
            assert in_emit.wait(timeout=5)
            configure_logging(log_format="json", log_level="DEBUG")
        finally:
            resume_emit.set()
            worker.join(timeout=5)

        assert not worker.is_alive()
        assert not worker_errors

        get_logger("test.active").warning("second warning")

        assert len(seen_by_app) == 2
        assert "first warning" in seen_by_app[0]
        assert "second warning" in seen_by_app[1]

        emitted_lines = [line for line in stream.getvalue().splitlines() if line.strip()]
        assert len(emitted_lines) == 2
        assert "first warning" in emitted_lines[0]
        assert "second warning" in emitted_lines[1]

    def test_explicit_configure_keeps_a_handler_added_meanwhile(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A handler added while the package prepares its formatter survives configuration."""
        root = logging.getLogger()
        late_handler = logging.NullHandler()
        configure = structlog.configure

        def add_handler(**kwargs: object) -> None:
            root.addHandler(late_handler)
            configure(**kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(structlog, "configure", add_handler)
            configure_logging(log_format="json")

        assert late_handler in root.handlers
        assert root.handlers[-1].name == logging_config.__name__

    def test_explicit_configure_keeps_application_logger_class(self) -> None:
        """An explicit call does not undo a logging.setLoggerClass() made by the host."""

        class ApplicationLogger(logging.Logger):
            pass

        previous_class = logging.getLoggerClass()
        logging.setLoggerClass(ApplicationLogger)
        try:
            configure_logging(log_level="DEBUG")
            assert logging.getLogger().level == logging.DEBUG
            assert logging.getLoggerClass() is ApplicationLogger
        finally:
            logging.setLoggerClass(previous_class)

    def test_concurrent_explicit_calls_configure_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A second thread waits for the first explicit call and is then ignored."""
        applied: list[object] = []

        def slow_apply(**kwargs: object) -> None:
            time.sleep(0.1)
            applied.append(kwargs)

        def configure_and_count(_: int) -> int:
            configure_logging()
            return len(applied)

        monkeypatch.setattr(logging_config, "_apply_logging_configuration", slow_apply)
        with ThreadPoolExecutor(max_workers=2) as pool:
            counts = list(pool.map(configure_and_count, range(2)))  # raises a worker's exception

        # 0 is a call that did not wait, 2 is a call that was not ignored
        assert counts == [1, 1]

    def test_concurrent_get_logger_does_not_overwrite_explicit_configuration(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A get_logger() call racing explicit configuration keeps its settings."""
        apply = logging_config._apply_logging_configuration
        entered = threading.Event()
        applied: list[dict[str, object]] = []

        def slow_apply(**kwargs: object) -> None:
            applied.append(kwargs)
            entered.set()
            time.sleep(0.1)
            apply(**kwargs)

        monkeypatch.setattr(logging_config, "_apply_logging_configuration", slow_apply)
        with ThreadPoolExecutor(max_workers=1) as pool:
            explicit = pool.submit(configure_logging, log_format="json", log_level="DEBUG")
            assert entered.wait(timeout=30.0)
            get_logger("test.concurrent")
            explicit.result(timeout=30.0)

        assert applied == [{"log_format": "json", "log_level": "DEBUG"}]
        assert logging.getLogger().level == logging.DEBUG

    def test_reentrant_explicit_call_is_ignored(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A signal handler that interrupts the first explicit call cannot replace its settings."""
        apply = logging_config._apply_logging_configuration

        def interrupted_apply(**kwargs: object) -> None:
            apply(**kwargs)
            if kwargs["log_level"] == "DEBUG":
                configure_logging(log_level="ERROR")

        monkeypatch.setattr(logging_config, "_apply_logging_configuration", interrupted_apply)
        configure_logging(log_level="DEBUG")

        assert logging.getLogger().level == logging.DEBUG

    def test_failed_explicit_call_can_be_retried(self) -> None:
        """An explicit call that raises does not count as the first explicit configuration."""
        with mock.patch.object(logging_config, "_apply_logging_configuration", side_effect=RuntimeError("failed")):
            with pytest.raises(RuntimeError, match="failed"):
                configure_logging(log_level="ERROR")

        configure_logging(log_level="DEBUG")

        assert logging.getLogger().level == logging.DEBUG

    @pytest.mark.parametrize("old_stream_closed", [False, True])
    def test_explicit_configure_uses_the_current_stderr(
        self, monkeypatch: pytest.MonkeyPatch, old_stream_closed: bool
    ) -> None:
        """Logs go to the sys.stderr of the first explicit call, not to one the application replaced."""
        old, current, later = StringIO(), StringIO(), StringIO()
        monkeypatch.setattr(sys, "stderr", old)
        logger = get_logger("test.stderr")
        if old_stream_closed:
            old.close()
        monkeypatch.setattr(sys, "stderr", current)
        configure_logging(log_format="json")
        monkeypatch.setattr(sys, "stderr", later)
        configure_logging(log_format="json")

        logger.warning("hello")

        assert [event["event"] for event in _parse_events(current)] == ["hello"]
        assert later.getvalue() == ""
        if not old_stream_closed:
            assert old.getvalue() == ""

    def test_unnamed_structlog_logger_uses_the_calling_module(self) -> None:
        """structlog.get_logger() without a name logs under the caller's module, not the root logger."""
        stream = _capture_stream()

        structlog.get_logger().warning("unnamed")
        structlog.get_logger("named").warning("with a name")

        assert [event["logger"] for event in _parse_events(stream)] == [__name__, "named"]

    def test_retry_after_an_interrupted_call_does_not_duplicate_the_handler(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A retry reuses the handler that a stopped call attached, with the present format and stderr."""
        root = logging.getLogger()
        old, current = StringIO(), StringIO()
        monkeypatch.setattr(sys, "stderr", old)
        with monkeypatch.context() as patch:
            patch.setattr(root, "setLevel", mock.Mock(side_effect=RuntimeError("interrupted")))
            with pytest.raises(RuntimeError, match="interrupted"):
                configure_logging(log_format="console")

        old.close()
        monkeypatch.setattr(sys, "stderr", current)
        configure_logging(log_format="json")
        get_logger("test.retry").warning("hello")

        assert [event["event"] for event in _parse_events(current)] == ["hello"]
        package_handlers = [h for h in root.handlers if h.name == logging_config.__name__]
        assert len(package_handlers) == 1
        assert isinstance(package_handlers[0].formatter, structlog.stdlib.ProcessorFormatter)
        assert isinstance(package_handlers[0].formatter.processors[-1], structlog.processors.JSONRenderer)

    @pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
    def test_forked_child_can_configure_while_parent_thread_holds_the_lock(self) -> None:
        """A child forked while another thread configures logging does not inherit a held lock."""
        script = "\n".join(
            [
                "import logging, os, signal, threading, warnings",
                "from climate_indices import configure_logging, logging_config",
                "warnings.simplefilter('ignore')",
                "held, release = threading.Event(), threading.Event()",
                "def hold():",
                "    with logging_config._LOGGING_LOCK:",
                "        held.set()",
                "        release.wait()",
                "thread = threading.Thread(target=hold)",
                "thread.start()",
                "held.wait()",
                "pid = os.fork()",
                "if pid == 0:",
                "    signal.alarm(5)",
                "    configure_logging(log_level='DEBUG')",
                "    os._exit(int(logging.getLogger().level != logging.DEBUG))",
                "_, status = os.waitpid(pid, 0)",
                "release.set()",
                "thread.join()",
                "assert status == 0, 'the child did not configure logging'",
            ]
        )
        completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
        assert completed.returncode == 0, completed.stderr

    @pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
    def test_forked_child_discards_unfinished_explicit_claim_and_keeps_completed_config(self) -> None:
        """A forked child drops an unfinished parent claim from another thread, but keeps completed config."""
        script = "\n".join(
            [
                "import logging, os, signal, threading, warnings",
                "import structlog",
                "from climate_indices import configure_logging, logging_config",
                "warnings.simplefilter('ignore')",
                "in_apply, release = threading.Event(), threading.Event()",
                "real_apply = logging_config._apply_logging_configuration",
                "def pausing_apply(**kwargs):",
                "    in_apply.set()",
                "    release.wait()",
                "    real_apply(**kwargs)",
                "logging_config._apply_logging_configuration = pausing_apply",
                "def configure_parent():",
                "    configure_logging(log_format='console', log_level='WARNING')",
                "thread = threading.Thread(target=configure_parent)",
                "thread.start()",
                "in_apply.wait()",
                "pid = os.fork()",
                "if pid == 0:",
                "    signal.alarm(5)",
                "    logging_config._apply_logging_configuration = real_apply",
                "    configure_logging(log_format='json', log_level='DEBUG')",
                "    formatter = logging.getLogger().handlers[0].formatter",
                "    is_json = (",
                "        isinstance(formatter, structlog.stdlib.ProcessorFormatter)",
                "        and isinstance(formatter.processors[-1], structlog.processors.JSONRenderer)",
                "    )",
                "    configure_logging(log_format='console', log_level='ERROR')",
                "    ok = logging.getLogger().level == logging.DEBUG and is_json",
                "    os._exit(int(not ok))",
                "_, status = os.waitpid(pid, 0)",
                "release.set()",
                "thread.join()",
                "logging_config._apply_logging_configuration = real_apply",
                "assert status == 0, 'the child did not apply settings after an unfinished parent claim'",
                "assert logging.getLogger().level == logging.WARNING",
                "pid2 = os.fork()",
                "if pid2 == 0:",
                "    signal.alarm(5)",
                "    configure_logging(log_format='json', log_level='DEBUG')",
                "    os._exit(int(logging.getLogger().level != logging.WARNING))",
                "_, status2 = os.waitpid(pid2, 0)",
                "assert status2 == 0, 'the child overwrote a completed parent configuration'",
            ]
        )
        completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
        assert completed.returncode == 0, completed.stderr

    def test_integer_level_is_accepted_when_its_name_was_remapped(self) -> None:
        """logging.DEBUG keeps its meaning when the application gave the name DEBUG another value."""
        script = "\n".join(
            [
                "import logging",
                "logging.addLevelName(15, 'DEBUG')",
                "import climate_indices",
                "climate_indices.configure_logging(log_level=logging.DEBUG)",
                "assert logging.getLogger().level == logging.DEBUG, logging.getLogger().level",
            ]
        )
        completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
        assert completed.returncode == 0, completed.stderr

    def test_configure_logging_after_import_in_fresh_interpreter(self) -> None:
        """configure_logging() takes effect after importing climate_indices without resetting."""
        env = os.environ.copy()
        env.pop(ENV_LOG_LEVEL, None)
        script = "\n".join(
            [
                "import logging",
                "import climate_indices",
                "import structlog",
                "climate_indices.configure_logging(log_format='json', log_level='DEBUG')",
                "assert logging.getLogger().level == logging.DEBUG",
                "structlog.get_logger('x').warning('hello')",
                "climate_indices.configure_logging(log_format='console', log_level='ERROR')",
                "assert logging.getLogger().level == logging.DEBUG",
                "structlog.get_logger('x').info('still json')",
            ]
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        # a dependency may print a warning on stderr during the import
        events = [json.loads(line) for line in completed.stderr.splitlines() if line.startswith("{")]
        assert len(events) == 2
        assert events[0]["event"] == "hello"
        assert events[0]["level"] == "warning"
        assert events[0]["logger"] == "x"
        assert events[1]["event"] == "still json"
        assert events[1]["level"] == "info"
        assert events[1]["logger"] == "x"

    def test_host_formatter_gets_readable_message_and_call_site(self) -> None:
        """Package events remain readable and identify the application caller."""
        stream = StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging.Formatter("%(funcName)s %(message)s"))
        root = logging.getLogger()
        root.addHandler(handler)
        root.setLevel(logging.INFO)

        def application_call() -> None:
            get_logger("test.host").info("host event", count=2)

        application_call()

        assert stream.getvalue().startswith("application_call host event count=2")

    @pytest.mark.parametrize("logger_factory", [logging.getLogger, structlog.stdlib.LoggerFactory])
    def test_events_identify_the_application_caller(self, logger_factory: Callable[..., object]) -> None:
        """Every route through structlog names the application function, whichever logger class the host has."""
        previous_class = logging.getLoggerClass()
        if logger_factory is structlog.stdlib.LoggerFactory:
            logger_factory()  # replaces logging's logger class
        records: list[logging.LogRecord] = []

        class Recorder(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        logging.getLogger().addHandler(Recorder())

        def application_call() -> None:
            logger = get_logger(f"test.caller.{logging.getLoggerClass().__name__}")
            logger.warning("direct")
            try:
                raise ValueError("bad input")
            except ValueError as exc:
                logger.exception("through error()")
                logging_config.log_calculation_failure(logger, exc)

        try:
            application_call()
        finally:
            logging.setLoggerClass(previous_class)

        # the logger class of an older structlog ignores stacklevel, so it cannot skip this package's helper
        skips_helper = (
            logger_factory is logging.getLogger
            or "stacklevel" in inspect.signature(structlog._frames._find_first_app_frame_and_name).parameters
        )
        failure_caller = "application_call" if skips_helper else "log_calculation_failure"
        assert [record.funcName for record in records] == ["application_call", "application_call", failure_caller]
        assert "ValueError: bad input" in records[1].getMessage()

    def test_import_does_not_modify_host_root_logging(self) -> None:
        """Importing the package preserves handlers and level configured by the host."""
        script = "\n".join(
            [
                "import logging",
                "root = logging.getLogger()",
                "import structlog",
                "class HostLogger(logging.Logger): pass",
                "logging.setLoggerClass(HostLogger)",
                "structlog.configure(processors=[structlog.processors.JSONRenderer()])",
                "config = structlog.get_config()",
                "handler = logging.StreamHandler()",
                "root.addHandler(handler)",
                "root.setLevel(logging.ERROR)",
                "import climate_indices",
                "assert root.level == logging.ERROR",
                "assert root.handlers == [handler]",
                "assert logging.getLoggerClass() is HostLogger",
                "assert structlog.get_config() == config",
                "climate_indices.logging_config.get_logger('probe').error('visible')",
                "assert structlog.get_config() == config",
            ]
        )
        completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
        assert completed.returncode == 0, completed.stderr
        assert "visible" in completed.stderr

    @pytest.mark.parametrize("arguments", ["", "['--help']"])
    def test_cli_configures_logging_only_on_startup(self, arguments: str) -> None:
        """Importing the CLI leaves an empty root alone. Running it enables package progress logs."""
        script = "\n".join(
            [
                "import logging, sys",
                "root = logging.getLogger()",
                "from climate_indices import __main__ as cli, _cli_output",
                "assert not root.handlers and root.level == logging.WARNING",
                "sys.argv = ['climate_indices', '--help']",
                f"try: cli.main({arguments})",
                "except SystemExit as exc: assert exc.code == 0",
                "_cli_output._logger.info('package progress')",
            ]
        )
        env = {**os.environ, ENV_LOG_LEVEL: "INFO"}
        completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=60)
        assert completed.returncode == 0, completed.stderr
        assert completed.stderr.count("package progress") == 1

    def test_default_configuration_uses_a_single_stream_handler(self) -> None:
        """Default setup installs one StreamHandler and no FileHandler."""
        configure_logging()
        handlers = [h for h in logging.getLogger().handlers if h.name == logging_config.__name__]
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

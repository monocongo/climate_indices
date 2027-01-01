"""Structlog configuration for climate_indices library."""

from __future__ import annotations

import logging
import os
import sys
import threading
from types import FrameType
from typing import Any, Literal, TextIO

import structlog
from structlog.typing import EventDict, Processor, WrappedLogger

# environment variable for log level configuration
ENV_LOG_LEVEL = "CLIMATE_INDICES_LOG_LEVEL"

# valid log level names
VALID_LOG_LEVELS = frozenset({"NOTSET", "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})

# valid integer log levels matching VALID_LOG_LEVELS; constants, because addLevelName() can remap a name
_VALID_INT_LOG_LEVELS = frozenset(
    {logging.NOTSET, logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR, logging.CRITICAL}
)

# default log level when not specified
DEFAULT_LOG_LEVEL = "INFO"

# log format options
LogFormat = Literal["console", "json"]

# sentinel for distinguishing "no value provided" from "value provided"
_UNSET = object()

# the format of the completed configure_logging() call
_EXPLICIT_CONFIG: LogFormat | None = None
_EXPLICIT_CONFIG_OWNER: int | None = None
# reentrant, so that a signal handler that interrupts the configuration cannot deadlock on it
_LOGGING_LOCK = threading.RLock()


def _renew_lock_after_fork() -> None:
    """Give a forked child its own lock and drop any unfinished claim from a vanished thread."""
    global _LOGGING_LOCK, _EXPLICIT_CONFIG_OWNER
    _LOGGING_LOCK = threading.RLock()
    if _EXPLICIT_CONFIG_OWNER is not None and _EXPLICIT_CONFIG_OWNER != threading.get_ident():
        _EXPLICIT_CONFIG_OWNER = None


if hasattr(os, "register_at_fork"):  # not on Windows
    os.register_at_fork(after_in_child=_renew_lock_after_fork)


class _LogMessage(dict[str, Any]):
    """Keep fields for ProcessorFormatter and provide text for stdlib getMessage()."""

    def __str__(self) -> str:
        fields = self.copy()
        event = str(fields.pop("event", ""))
        exception = fields.pop("exception", None)
        context = " ".join(f"{k}={v!r}" for k, v in fields.items() if k not in {"level", "logger", "timestamp"})
        message = f"{event} {context}" if context else event
        return f"{message}\n{exception}" if exception else message


class _PackageHandler(logging.StreamHandler[TextIO]):
    """The root handler that configure_logging() installs; the class tells it from the application's own."""


def _is_wrapper_frame(frame: FrameType) -> bool:
    """Tell whether a frame belongs to structlog or to a helper in this module."""
    module: str = frame.f_globals.get("__name__", "")
    return module == __name__ or module.partition(".")[0] == "structlog"


def _wrap_event(logger: WrappedLogger, name: str, event: EventDict) -> tuple[tuple[EventDict], dict[str, Any]]:
    """Keep the application call site without installing a global logger class."""
    args, kwargs = structlog.stdlib.ProcessorFormatter.wrap_for_formatter(logger, name, _LogMessage(event))
    # Two frames out is the BoundLoggerBase._proxy_to_logger() that calls the stdlib logger: stacklevel 1.
    # Count from there, because the wrappers vary: exception() goes through error(), and
    # log_calculation_failure() adds a frame of this module.
    frame = sys._getframe(2)
    wrappers = own_wrappers = 0
    while frame.f_back is not None and _is_wrapper_frame(frame):
        wrappers += 1
        own_wrappers += frame.f_globals.get("__name__") == __name__
        frame = frame.f_back
    # the logger class that structlog's LoggerFactory installs skips structlog's frames itself
    skips_structlog = type(logger).findCaller.__module__.partition(".")[0] == "structlog"
    return args, {**kwargs, "stacklevel": 1 + (own_wrappers if skips_structlog else wrappers)}


def _application_logger(*args: Any) -> logging.Logger:
    """Return the stdlib logger of that name, or of the calling module, as structlog's LoggerFactory does.

    LoggerFactory itself replaces logging's global logger class when it is created.
    """
    if args:
        return logging.getLogger(args[0])
    frame = sys._getframe(1)
    while frame.f_back is not None and _is_wrapper_frame(frame):
        frame = frame.f_back
    return logging.getLogger(frame.f_globals.get("__name__"))


# Use a private processor chain for package events. LoggerFactory() changes
# logging's global logger class, even when the application already chose one.
_TIMESTAMP = structlog.processors.TimeStamper(fmt="iso", utc=True)
_PROCESSORS: list[Processor] = [
    structlog.stdlib.filter_by_level,
    structlog.stdlib.add_logger_name,
    structlog.stdlib.add_log_level,
    _TIMESTAMP,
    structlog.processors.StackInfoRenderer(),
    structlog.processors.format_exc_info,
    structlog.processors.UnicodeDecoder(),
    _wrap_event,
]


def _resolve_log_level(log_level: object) -> int:
    """Resolve a log level argument or environment variable to a stdlib level integer."""
    level_value = os.environ.get(ENV_LOG_LEVEL, DEFAULT_LOG_LEVEL) if log_level is _UNSET else log_level

    if isinstance(level_value, int) and not isinstance(level_value, bool):
        if level_value in _VALID_INT_LOG_LEVELS:
            return level_value
        return logging.getLevelNamesMapping()[DEFAULT_LOG_LEVEL]

    level_str_upper = str(level_value).upper()
    if level_str_upper not in VALID_LOG_LEVELS:
        level_str_upper = DEFAULT_LOG_LEVEL

    return logging.getLevelNamesMapping()[level_str_upper]


def _apply_logging_configuration(log_format: LogFormat = "console", log_level: object = _UNSET) -> None:
    """Configure structlog and stdlib root logging handlers."""
    resolved_level = _resolve_log_level(log_level)

    # build processor chain for structlog
    pre_chain: list[Processor] = [
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        _TIMESTAMP,
    ]

    # select renderer based on format
    if log_format == "json":
        renderer: Processor = structlog.processors.JSONRenderer()
    else:
        # ConsoleRenderer otherwise switches to rich tracebacks whenever rich is importable,
        # which print every frame's locals and cost ~0.1-0.3 s per logged exception.
        renderer = structlog.dev.ConsoleRenderer(exception_formatter=structlog.dev.plain_traceback)

    # configure stdlib logging with structlog formatter
    formatter = structlog.stdlib.ProcessorFormatter(
        processor=renderer,
        foreign_pre_chain=pre_chain,
    )
    root_logger = logging.getLogger()
    # an interrupted call, or a fork during one, can leave this module's handler attached already
    handler = next((h for h in root_logger.handlers if isinstance(h, _PackageHandler)), None)
    if handler is None:
        handler = _PackageHandler()
        handler.name = __name__
    else:
        # not setStream(), which flushes the old stream and raises if the application closed it
        handler.stream = sys.stderr
    handler.setFormatter(formatter)
    structlog.configure(
        processors=list(_PROCESSORS),
        logger_factory=_application_logger,
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )
    root_logger.addHandler(handler)
    root_logger.setLevel(resolved_level)


def configure_logging(log_format: LogFormat = "console", log_level: object = _UNSET) -> None:
    """
    Configure structlog to emit either console-friendly or JSON logs.

    This function sets up structlog with a processor chain that bridges to stdlib logging,
    allowing both structlog and stdlib loggers to work together seamlessly. The log level
    can be set via parameter, environment variable, or defaults to INFO.

    The first call configures structlog, sets the root level and adds a stderr
    handler. Existing handlers are preserved, so another console handler can
    produce duplicate output. An existing structlog configuration is replaced,
    including its processors: an application that configures structlog itself
    should do so after this call, or set the levels and handlers it wants instead
    of calling this function. Subsequent calls are ignored.

    Args:
        log_format: "console" for human-readable logs or "json" for structured output.
        log_level: Log level as a string name (e.g., "INFO", "DEBUG") or standard logging
            integer level (e.g., ``logging.DEBUG``). If not provided, uses the
            CLIMATE_INDICES_LOG_LEVEL environment variable, falling back to INFO.
            Invalid values fall back to INFO.

    Returns:
        None
    """
    global _EXPLICIT_CONFIG, _EXPLICIT_CONFIG_OWNER
    with _LOGGING_LOCK:
        if _EXPLICIT_CONFIG is not None or _EXPLICIT_CONFIG_OWNER is not None:
            return

        # claimed first, so that a signal handler that interrupts this call cannot replace its settings
        _EXPLICIT_CONFIG_OWNER = threading.get_ident()
        try:
            _apply_logging_configuration(log_format=log_format, log_level=log_level)
            _EXPLICIT_CONFIG = log_format
        finally:
            _EXPLICIT_CONFIG_OWNER = None


def _worker_configuration() -> tuple[LogFormat, int] | None:
    """Return the format and current root level for a spawned worker, or None before configure_logging()."""
    with _LOGGING_LOCK:  # wait for a configuration that another thread has started
        if _EXPLICIT_CONFIG is None:
            return None
        return _EXPLICIT_CONFIG, logging.getLogger().level


def _configure_worker(configuration: tuple[LogFormat, int] | None) -> None:
    """Apply the parent's logging in a spawned worker; a forked worker already has it."""
    if configuration is None or _EXPLICIT_CONFIG is not None:
        return
    log_format, level = configuration
    configure_logging(log_format=log_format)
    # set directly: the parent's level can be one that configure_logging() does not accept as an argument
    logging.getLogger().setLevel(level)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """
    Return a structlog logger bound to the provided name.

    This is a convenience wrapper for internal library use. Library consumers should
    use configure_logging() to set up logging, then use structlog.get_logger() directly.

    Getting a logger does not change the stdlib root logger's handlers or level.
    Applications that want the package's default rendering should call
    :func:`configure_logging` explicitly. Before that call, events use the
    application's existing stdlib handlers and formatters.

    Args:
        name: Logger name, typically __name__ of the calling module.

    Returns:
        A structlog BoundLogger instance.
    """
    return structlog.stdlib.BoundLogger(logging.getLogger(name), _PROCESSORS, {})


def log_calculation_failure(
    log: structlog.stdlib.BoundLogger,
    exc: Exception,
    **context: object,
) -> None:
    """Emit the "calculation_failed" event shared by every traced index function.

    Args:
        log: Logger already bound with the calling index's context.
        exc: The exception being logged; its traceback is rendered, so call from
            the handler that caught it.
        **context: Extra fields for the call site (e.g., calibration_period).
    """
    log.error(
        "calculation_failed",
        exc_info=exc,
        error_type=type(exc).__name__,
        error_message=str(exc),
        **context,
    )


def _reset_logging_for_testing() -> None:
    """
    Reset logging configuration state for testing purposes.

    This function is intended for use in test fixtures only. It resets the
    configuration guard flag and structlog's internal state, and removes this
    module's handler, allowing tests to verify configuration behavior in isolation.

    Returns:
        None
    """
    global _EXPLICIT_CONFIG, _EXPLICIT_CONFIG_OWNER
    with _LOGGING_LOCK:
        _EXPLICIT_CONFIG = None
        _EXPLICIT_CONFIG_OWNER = None
        root_logger = logging.getLogger()
        for handler in [h for h in root_logger.handlers if isinstance(h, _PackageHandler)]:
            root_logger.removeHandler(handler)
        structlog.reset_defaults()

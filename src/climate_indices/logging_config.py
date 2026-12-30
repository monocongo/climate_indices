"""Structlog configuration for climate_indices library."""

from __future__ import annotations

import logging
import os
import sys
import threading
from typing import Literal, TextIO, cast

import structlog
from structlog.typing import Processor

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

# name of the root handler this module installs
_HANDLER_NAME = __name__

# guard against double-configuration
_LOGGING_CONFIGURED = False
_LOGGING_EXPLICITLY_CONFIGURED = False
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

# built once, because LoggerFactory() also replaces logging's logger class, which would undo
# an application's own logging.setLoggerClass()
_LOGGER_FACTORY = structlog.stdlib.LoggerFactory()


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


class _StderrHandler(logging.StreamHandler[TextIO]):
    """Follow stderr at first explicit configuration unless the application chose a stream."""

    def __init__(self, formatter: logging.Formatter) -> None:
        self._application_stream_selected = False
        super().__init__()
        self.name = _HANDLER_NAME
        self.setFormatter(formatter)
        self._initial_stream = self.stream

    def setStream(self, stream: TextIO) -> TextIO | None:
        """Select a stream and remember that the application made the selection."""
        self.acquire()
        try:
            previous = super().setStream(stream)
            self._application_stream_selected = True
            return previous
        finally:
            self.release()

    def follow_stderr(self) -> None:
        """Move to the current ``sys.stderr``, unless the application chose a stream itself."""
        target = sys.stderr
        # Avoid waiting on an active write when no switch is needed.
        if (
            target is None
            or target is self.stream
            or self._application_stream_selected
            or self.stream is not self._initial_stream
        ):
            return
        self.acquire()
        try:
            if self._application_stream_selected or self.stream is not self._initial_stream:
                return
            # StreamHandler.setStream would overwrite a choice made by flush() itself.
            try:
                self.flush()
            except (ValueError, OSError):
                # A closed stream or broken pipe should not prevent recovery.
                pass
            if not self._application_stream_selected and self.stream is self._initial_stream:
                self.stream = target
        finally:
            self.release()


def _apply_logging_configuration(log_format: LogFormat = "console", log_level: object = _UNSET) -> None:
    """Configure structlog and stdlib root logging handlers."""
    global _LOGGING_CONFIGURED
    resolved_level = _resolve_log_level(log_level)

    # build processor chain for structlog
    timestamper = structlog.processors.TimeStamper(fmt="iso", utc=True)
    pre_chain: list[Processor] = [
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        timestamper,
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
    if _LOGGING_CONFIGURED:
        # keep the handlers the application added since the automatic configuration; update this
        # module's own handler in place so an active Logger.callHandlers() loop cannot skip one
        existing_handlers = [h for h in root_logger.handlers if isinstance(h, _StderrHandler)]
        if existing_handlers:
            for existing_handler in existing_handlers:
                existing_handler.setFormatter(formatter)
                # the application may have replaced sys.stderr since the automatic configuration
                existing_handler.follow_stderr()
        else:
            root_logger.addHandler(_StderrHandler(formatter))
    else:
        root_logger.handlers = [_StderrHandler(formatter)]
    root_logger.setLevel(resolved_level)

    # configure structlog
    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            timestamper,
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.UnicodeDecoder(),
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=_LOGGER_FACTORY,
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    _LOGGING_CONFIGURED = True


def configure_logging(log_format: LogFormat = "console", log_level: object = _UNSET) -> None:
    """
    Configure structlog to emit either console-friendly or JSON logs.

    This function sets up structlog with a processor chain that bridges to stdlib logging,
    allowing both structlog and stdlib loggers to work together seamlessly. The log level
    can be set via parameter, environment variable, or defaults to INFO.

    An explicit call replaces automatic import-time configuration; subsequent explicit
    calls are ignored. The automatic handler switches to the current ``sys.stderr``
    unless it is unavailable or the application has selected a stream with
    ``setStream()``, even if it selected the original stream. Handlers that the
    application added to the root logger after the import are kept, so an application
    with its own console handler sees each event twice.

    Args:
        log_format: "console" for human-readable logs or "json" for structured output.
        log_level: Log level as a string name (e.g., "INFO", "DEBUG") or standard logging
            integer level (e.g., ``logging.DEBUG``). If not provided, uses the
            CLIMATE_INDICES_LOG_LEVEL environment variable, falling back to INFO.
            Invalid values fall back to INFO.

    Returns:
        None
    """
    global _LOGGING_EXPLICITLY_CONFIGURED, _EXPLICIT_CONFIG_OWNER
    with _LOGGING_LOCK:
        if _LOGGING_EXPLICITLY_CONFIGURED or _EXPLICIT_CONFIG_OWNER is not None:
            return

        # claimed first, so that a signal handler that interrupts this call cannot replace its settings
        _EXPLICIT_CONFIG_OWNER = threading.get_ident()
        try:
            _apply_logging_configuration(log_format=log_format, log_level=log_level)
            _LOGGING_EXPLICITLY_CONFIGURED = True
        finally:
            _EXPLICIT_CONFIG_OWNER = None


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """
    Return a structlog logger bound to the provided name.

    This is a convenience wrapper for internal library use. Library consumers should
    use configure_logging() to set up logging, then use structlog.get_logger() directly.

    Automatically configures logging with the defaults on first use if not already
    configured. The first explicit configure_logging() call replaces those defaults.

    Args:
        name: Logger name, typically __name__ of the calling module.

    Returns:
        A structlog BoundLogger instance.
    """
    # auto-configure logging on first use
    if not _LOGGING_CONFIGURED:
        with _LOGGING_LOCK:
            if not _LOGGING_CONFIGURED:
                _apply_logging_configuration()

    return cast(structlog.stdlib.BoundLogger, structlog.get_logger(name))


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
    configuration guard flag and structlog's internal state, allowing tests
    to verify configuration behavior in isolation.

    Returns:
        None
    """
    global _LOGGING_CONFIGURED, _LOGGING_EXPLICITLY_CONFIGURED, _EXPLICIT_CONFIG_OWNER
    with _LOGGING_LOCK:
        _LOGGING_CONFIGURED = False
        _LOGGING_EXPLICITLY_CONFIGURED = False
        _EXPLICIT_CONFIG_OWNER = None
        structlog.reset_defaults()

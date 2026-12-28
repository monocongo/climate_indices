"""Structlog configuration for climate_indices library."""

from __future__ import annotations

import logging
import os
import threading
from typing import Literal, cast

import structlog
from structlog.typing import Processor

# environment variable for log level configuration
ENV_LOG_LEVEL = "CLIMATE_INDICES_LOG_LEVEL"

# valid log level names
VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})

# default log level when not specified
DEFAULT_LOG_LEVEL = "INFO"

# log format options
LogFormat = Literal["console", "json"]

# sentinel for distinguishing "no value provided" from "value provided"
_UNSET = object()

# set once logging is configured, by get_logger() or by configure_logging()
_LOGGING_CONFIGURED = False

# set once a caller has configured logging; importing the library does not set it
_EXPLICITLY_CONFIGURED = False

# set while an explicit call applies its settings; the lock is reentrant, so without this
# flag a signal handler that interrupts the call could replace them
_explicit_call_running = False

# the root handler that this module installed last
_installed_handler: logging.Handler | None = None

# serializes default and explicit configuration so concurrent callers cannot interleave;
# reentrant, because an application's fork callback may configure logging while the
# forking thread already holds the lock
_CONFIG_LOCK = threading.RLock()


def _reinit_config_lock_after_fork() -> None:
    """Replace ``_CONFIG_LOCK`` in forked children so an inherited held lock cannot deadlock."""
    global _CONFIG_LOCK
    _CONFIG_LOCK = threading.RLock()


if hasattr(os, "register_at_fork"):
    # a fork waits for a running configuration, so a child never inherits a half-applied one
    os.register_at_fork(
        before=lambda: _CONFIG_LOCK.acquire(),
        after_in_parent=lambda: _CONFIG_LOCK.release(),
        after_in_child=_reinit_config_lock_after_fork,
    )

# built once, because LoggerFactory() also replaces logging's logger class, which would undo
# an application's own logging.setLoggerClass()
_LOGGER_FACTORY = structlog.stdlib.LoggerFactory()


def configure_logging(log_format: LogFormat = "console", log_level: object = _UNSET) -> None:
    """
    Configure structlog to emit either console-friendly or JSON logs.

    This function sets up structlog with a processor chain that bridges to stdlib logging,
    allowing both structlog and stdlib loggers to work together seamlessly. The log level
    can be set via parameter, environment variable, or defaults to INFO.

    The first call replaces the defaults that importing ``climate_indices`` applies.
    Later calls have no effect. Root handlers that the application added after the
    import are kept.

    Args:
        log_format: "console" for human-readable logs or "json" for structured output.
        log_level: Log level as string (e.g., "INFO", "DEBUG"). If not provided, uses
            CLIMATE_INDICES_LOG_LEVEL environment variable, falling back to INFO.
            Invalid values fall back to INFO.

    Returns:
        None
    """
    global _EXPLICITLY_CONFIGURED, _explicit_call_running
    if _EXPLICITLY_CONFIGURED:
        return

    with _CONFIG_LOCK:
        if _EXPLICITLY_CONFIGURED or _explicit_call_running:
            return

        _explicit_call_running = True
        try:
            _apply_logging_configuration(log_format=log_format, log_level=log_level)
            _EXPLICITLY_CONFIGURED = True
        finally:
            _explicit_call_running = False


def _apply_logging_configuration(log_format: LogFormat = "console", log_level: object = _UNSET) -> None:
    """Configure structlog and the root logger, replacing any earlier configuration.

    The first configuration replaces every root handler. A later one replaces only the
    handler that this module installed, and keeps the application's handlers.

    Args:
        log_format: See ``configure_logging``.
        log_level: See ``configure_logging``.
    """
    global _LOGGING_CONFIGURED, _installed_handler

    # resolve log level from parameter, env var, or default
    if log_level is _UNSET:
        level_str = os.environ.get(ENV_LOG_LEVEL, DEFAULT_LOG_LEVEL)
    else:
        level_str = str(log_level)

    # normalize and validate
    level_str_upper = level_str.upper()
    if level_str_upper not in VALID_LOG_LEVELS:
        level_str_upper = DEFAULT_LOG_LEVEL

    resolved_level = logging.getLevelNamesMapping()[level_str_upper]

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
    handler = logging.StreamHandler()
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    if _installed_handler is None:
        root_logger.handlers = [handler]
    else:
        # logging locks each call, so concurrent handler changes by the application are kept;
        # adding first means that no record finds the root logger without a handler
        root_logger.addHandler(handler)
        root_logger.removeHandler(_installed_handler)
    _installed_handler = handler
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


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """
    Return a structlog logger bound to the provided name.

    This is a convenience wrapper for internal library use. Library consumers should
    use configure_logging() to set up logging, then use structlog.get_logger() directly.

    Automatically applies the default configuration on first use if logging is not
    already configured. A later configure_logging() call replaces those defaults.

    Args:
        name: Logger name, typically __name__ of the calling module.

    Returns:
        A structlog BoundLogger instance.
    """
    # auto-configure logging on first use
    if not _LOGGING_CONFIGURED:
        with _CONFIG_LOCK:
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
    configuration guard flags and structlog's internal state, allowing tests
    to verify configuration behavior in isolation.

    Returns:
        None
    """
    global _LOGGING_CONFIGURED, _EXPLICITLY_CONFIGURED, _installed_handler
    with _CONFIG_LOCK:
        _LOGGING_CONFIGURED = False
        _EXPLICITLY_CONFIGURED = False
        _installed_handler = None
        structlog.reset_defaults()

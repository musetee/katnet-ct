"""Central logging configuration for KatNet applications.

Library modules only create named loggers.  Applications can call
``configure_logging`` to independently control concise console output and a
more detailed diagnostic file.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


LOG_LEVEL_NAMES = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
_HANDLER_MARKER = "_katnet_managed_handler"
_HANDLER_KIND = "_katnet_handler_kind"
_CONSOLE_FORMAT = "%(asctime)s [%(levelname)s] %(message)s"
_FILE_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


def _level_number(level: str | int) -> int:
    if isinstance(level, int):
        return level
    value = logging.getLevelName(str(level).upper())
    if not isinstance(value, int):
        raise ValueError(
            f"Unknown logging level {level!r}; choose from {', '.join(LOG_LEVEL_NAMES)}"
        )
    return value


def configure_logging(
    *,
    console_level: str | int = "INFO",
    log_file: str | Path | None = None,
    file_level: str | int = "DEBUG",
) -> Path | None:
    """Configure KatNet logging without changing third-party/root loggers.

    Repeated calls safely replace handlers previously installed by this
    function.  A file handler records DEBUG diagnostics by default even when
    the console is configured at INFO, WARNING, or ERROR.
    """
    console_level_number = _level_number(console_level)
    file_level_number = _level_number(file_level)
    package_logger = logging.getLogger("KatNet")

    _remove_managed_handlers(package_logger)

    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(console_level_number)
    console_handler.setFormatter(logging.Formatter(_CONSOLE_FORMAT))
    setattr(console_handler, _HANDLER_MARKER, True)
    setattr(console_handler, _HANDLER_KIND, "console")
    package_logger.addHandler(console_handler)

    resolved_log_path = None
    enabled_levels = [console_level_number]
    if log_file is not None:
        resolved_log_path = Path(log_file).expanduser().resolve()
        resolved_log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(
            resolved_log_path,
            mode="a",
            encoding="utf-8",
        )
        file_handler.setLevel(file_level_number)
        file_handler.setFormatter(logging.Formatter(_FILE_FORMAT))
        setattr(file_handler, _HANDLER_MARKER, True)
        setattr(file_handler, _HANDLER_KIND, "file")
        package_logger.addHandler(file_handler)
        enabled_levels.append(file_level_number)

    package_logger.setLevel(min(enabled_levels))
    package_logger.propagate = False
    return resolved_log_path


def _remove_managed_handlers(package_logger: logging.Logger) -> None:
    for handler in list(package_logger.handlers):
        if getattr(handler, _HANDLER_MARKER, False):
            package_logger.removeHandler(handler)
            handler.close()


def shutdown_logging() -> None:
    """Close handlers installed by ``configure_logging`` and restore defaults."""
    package_logger = logging.getLogger("KatNet")
    _remove_managed_handlers(package_logger)
    package_logger.setLevel(logging.NOTSET)
    package_logger.propagate = True


def add_logging_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the common KatNet logging switches to a command-line parser."""
    parser.add_argument(
        "--log-level",
        choices=LOG_LEVEL_NAMES,
        default="INFO",
        help="Console logging level (default: INFO).",
    )
    parser.add_argument(
        "--file-log-level",
        choices=LOG_LEVEL_NAMES,
        default="DEBUG",
        help="Diagnostic file logging level (default: DEBUG).",
    )
    file_group = parser.add_mutually_exclusive_group()
    file_group.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Diagnostic log path (default: <output-dir>/katnet.log).",
    )
    file_group.add_argument(
        "--no-log-file",
        action="store_true",
        help="Disable the diagnostic log file.",
    )


def is_console_logging_enabled(level: str | int = "INFO") -> bool:
    """Return whether KatNet's configured console handler accepts ``level``."""
    level_number = _level_number(level)
    package_logger = logging.getLogger("KatNet")
    for handler in package_logger.handlers:
        if (
            getattr(handler, _HANDLER_MARKER, False)
            and getattr(handler, _HANDLER_KIND, None) == "console"
        ):
            return level_number >= handler.level
    return package_logger.isEnabledFor(level_number)


def configure_logging_from_args(
    args: argparse.Namespace,
    *,
    default_log_file: str | Path,
) -> Path | None:
    """Configure logging from arguments added by ``add_logging_arguments``."""
    log_file = None if args.no_log_file else (args.log_file or default_log_file)
    return configure_logging(
        console_level=args.log_level,
        log_file=log_file,
        file_level=args.file_log_level,
    )


__all__ = [
    "LOG_LEVEL_NAMES",
    "add_logging_arguments",
    "configure_logging",
    "configure_logging_from_args",
    "is_console_logging_enabled",
    "shutdown_logging",
]

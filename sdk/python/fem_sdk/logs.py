"""Log records as JSON lines on stderr, which the kernel reads (D-049, D-081)."""

from __future__ import annotations

import json
import logging
import sys
from typing import Any

#: number of the call that is running, for the records
current_call: Any = None

_LEVELS = ((40, "error"), (30, "warn"), (20, "info"), (10, "debug"), (0, "trace"))


class JsonLines(logging.Handler):
    """Writes one JSON object per record: level, message, logger, call."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            text = record.getMessage()
            if record.exc_info:
                text += "\n" + logging.Formatter().formatException(record.exc_info)
            line: dict[str, Any] = {
                "level": next(name for n, name in _LEVELS if record.levelno >= n),
                "message": text,
                "logger": record.name,
            }
            if current_call is not None:
                line["call"] = current_call
            sys.stderr.write(json.dumps(line) + "\n")
            sys.stderr.flush()
        except Exception:  # noqa: BLE001 - logging must not break the call
            self.handleError(record)


def install(dev: bool) -> None:
    """Sends every logger of this process to the kernel's log."""
    root = logging.getLogger()
    if not any(isinstance(h, JsonLines) for h in root.handlers):
        root.addHandler(JsonLines())
    root.setLevel(logging.DEBUG if dev else logging.INFO)

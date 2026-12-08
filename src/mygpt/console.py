"""Console logging shared by the CLI, the trainer and the web UI.

The web UI runs training in a background thread and polls ``/api/status``.
Keeping the log in one module (rather than a module-level global in the
trainer and another one in the web server) is important: the original
single-file implementation assigned ``WEB_LOG`` in the server while ``say``
read the trainer's global, so live logs after a restart could point at two
different lists.  One shared list avoids that class of bug.
"""

from __future__ import annotations

import sys

# ``None`` means "CLI mode".  The web server sets this to a list.
WEB_LOG: list[str] | None = None
MAX_LOG_LINES = 500


def say(msg: str) -> None:
    """Print *msg* immediately and mirror it into the web log if enabled."""
    print(msg, flush=True)
    if WEB_LOG is not None:
        WEB_LOG.append(str(msg))
        # Keep memory bounded during very long training runs.
        if len(WEB_LOG) > MAX_LOG_LINES:
            del WEB_LOG[: len(WEB_LOG) - MAX_LOG_LINES]


def reset_log() -> list[str]:
    """Start a fresh web log and return it."""
    global WEB_LOG
    WEB_LOG = []
    return WEB_LOG


def configure_stdout() -> None:
    """Make Korean/Windows consoles emit UTF-8 where possible."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass

from __future__ import annotations

"""Publication-oriented diagnostics for vendor/native reader troubleshooting.

Messages are written both to stdout (so the portable BAT/CMD window shows them)
and to one UTF-8 log file per process under ``logs/``.  The implementation is
intentionally dependency-free and safe to call from multiprocessing workers.
"""

from datetime import datetime, timezone
from pathlib import Path
import json
import os
import platform
import sys
import threading
import traceback
from typing import Any, Dict, Optional

from .settings import APP_NAME, SCRIPT_DIR, SCRIPT_VERSION

_LOCK = threading.Lock()


def diagnostics_enabled() -> bool:
    return os.environ.get("IMS_CONVERTER_DIAGNOSTICS", "1").strip().lower() not in {"0", "false", "no", "off"}


def verbose_reads_enabled() -> bool:
    return os.environ.get("IMS_CONVERTER_VERBOSE_READS", "0").strip().lower() in {"1", "true", "yes", "on"}


def diagnostic_log_dir() -> Path:
    raw = os.environ.get("IMS_CONVERTER_LOG_DIR", "").strip()
    root = Path(raw).expanduser() if raw else (Path(SCRIPT_DIR) / "logs")
    try:
        root.mkdir(parents=True, exist_ok=True)
    except Exception:
        root = Path.cwd() / "logs"
        root.mkdir(parents=True, exist_ok=True)
    return root.resolve()


def _log_path() -> Path:
    return diagnostic_log_dir() / f"diagnostic_pid_{os.getpid()}.log"


def _safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        return str(value)
    except Exception:
        return repr(value)


def diagnostic_event(event: str, message: str = "", **fields: Any) -> None:
    """Write one structured diagnostic event to stdout and a process log."""
    if not diagnostics_enabled():
        return
    record: Dict[str, Any] = {
        "utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "pid": os.getpid(),
        "thread": threading.current_thread().name,
        "event": str(event),
        "message": str(message),
    }
    record.update({str(k): _safe(v) for k, v in fields.items()})
    line = "[IMS-DIAG] " + json.dumps(record, sort_keys=True, ensure_ascii=False)
    with _LOCK:
        print(line, flush=True)
        try:
            with _log_path().open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(line + "\n")
        except Exception:
            # Diagnostics must never make conversion fail.
            pass


def diagnostic_exception(event: str, exc: BaseException, **fields: Any) -> None:
    fields = dict(fields)
    fields["exception_type"] = type(exc).__name__
    fields["traceback"] = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-12000:]
    diagnostic_event(event, str(exc), **fields)


def write_session_header() -> None:
    diagnostic_event(
        "session_start",
        f"{APP_NAME} diagnostic session",
        converter_version=SCRIPT_VERSION,
        python=sys.version.replace("\n", " "),
        executable=sys.executable,
        platform=platform.platform(),
        cwd=os.getcwd(),
        log_dir=str(diagnostic_log_dir()),
    )

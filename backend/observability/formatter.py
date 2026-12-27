"""Console traces go to stderr so CLI JSON output stays machine-readable."""
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys
from threading import Lock

LOG_DIR = Path(__file__).resolve().parents[1] / "logs"
_lock = Lock()
_files = {}


def is_error(event):
    return event.endswith(".error") or event == "graph.validation_error"


class PrivateLog(RotatingFileHandler):
    def _open(self):
        import os
        return open(self.baseFilename, "a", encoding="utf-8",
                    opener=lambda path, flags: os.open(path, flags, 0o600))

    def handleError(self, record):
        # Never print the original record or a logging traceback on a failed write.
        print("CollegeIQ trace file write failed.", file=sys.stderr)


def _append(filename, line):
    path = LOG_DIR / filename
    if path not in _files:
        LOG_DIR.mkdir(mode=0o700, exist_ok=True)
        _files[path] = PrivateLog(path, maxBytes=5_000_000, backupCount=3)
    _files[path].handle(logging.LogRecord("collegeiq", logging.INFO, "", 0, line, (), None))


def _json(value):
    # PostgreSQL rows can include timestamps and Decimal values.
    return json.dumps(value, ensure_ascii=False, default=str)


def write(record, persist):
    fields = record["details"]
    details = _json(fields)
    if len(details) > 450:
        indent = "  " * (record["depth"] + 1)
        details = "\n".join(f"{indent}{k} = {_json(v)}"
                            for k, v in fields.items() if k not in {"messages", "rows", "passages"})
        for key in ("messages", "rows", "passages"):
            for index, item in enumerate(fields.get(key, [])):
                details += f"\n{indent}{key}[{index}] = {_json(item)}"
        details = "\n" + details
    line = (f'{record["timestamp"]} [{record["request_id"]}:{record["step"]:02}] '
            f'{"  " * record["depth"]}{record["event"]} {record["name"]} '
            f'{details if details != "{}" else ""}').rstrip()
    with _lock:
        print(line, file=sys.stderr)
        if persist:
            _append("collegeiq.log", line)
            _append("traces.jsonl", _json(record))
            if is_error(record["event"]):
                _append("errors.log", line)

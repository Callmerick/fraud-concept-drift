"""Merge independent dataset calibration results without losing another worker's entry."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile


def _retry_windows(operation):
    # Windows readers briefly hold handles that can conflict with atomic replacement.
    deadline = time.monotonic() + 5
    while True:
        try:
            return operation()
        except PermissionError:
            if os.name != "nt" or time.monotonic() >= deadline:
                raise
            time.sleep(0.01)


def read_entries(path: Path) -> dict:
    try:
        contents = _retry_windows(lambda: path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    return json.loads(contents)


def save_entry(path: Path, dataset: str, entry: dict) -> None:
    # Lock only the short read/merge/replace step. A crashed worker releases its OS lock.
    scratch = path.parent / "_partial"
    scratch.mkdir(parents=True, exist_ok=True)
    with (scratch / (path.name + ".lock")).open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        entries = read_entries(path)
        entries[dataset] = entry
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=scratch, delete=False) as output:
            json.dump(entries, output, sort_keys=True, indent=2)
        try:
            _retry_windows(lambda: os.replace(output.name, path))
        finally:
            Path(output.name).unlink(missing_ok=True)

"""Write serialization for the local index.

Queries use LanceDB snapshots and do not take this lock. Builds and refreshes
take an in-process thread lock plus an OS file lock so two server processes
sharing one data directory cannot rewrite the table and manifest concurrently.
"""

from __future__ import annotations

import threading
from pathlib import Path
from types import TracebackType

from filelock import FileLock

LOCK_FILE = ".write.lock"

_thread_locks: dict[str, threading.Lock] = {}
_thread_locks_guard = threading.Lock()


def _thread_lock(data_dir: Path) -> threading.Lock:
    key = str(data_dir.resolve())
    with _thread_locks_guard:
        lock = _thread_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _thread_locks[key] = lock
        return lock


class IndexWriteLock:
    """Exclusive write guard for one data directory."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self._thread_lock = _thread_lock(self.data_dir)
        self._file_lock = FileLock(str(self.data_dir / LOCK_FILE))

    def __enter__(self) -> IndexWriteLock:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._thread_lock.acquire()
        try:
            self._file_lock.acquire()
        except BaseException:
            self._thread_lock.release()
            raise
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            self._file_lock.release()
        finally:
            self._thread_lock.release()

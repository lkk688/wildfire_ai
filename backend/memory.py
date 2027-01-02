"""
Give freed memory back to the system.

glibc keeps freed heap for reuse, and with many threads it keeps it in many arenas, so a long-running server grows
even when the data it holds does not (measured: 1.7 GB still held after a statewide read of one vector layer was
freed, 0.2 GB after trim()). trim() is called after big reads; start_background() also calls it every few minutes.
"""
import ctypes
import gc
import logging
import os
import threading

log = logging.getLogger("memory")
try:
    _libc = ctypes.CDLL("libc.so.6")
except OSError:  # not glibc
    _libc = None
_started = False


def trim() -> None:
    gc.collect()
    try:
        import pyarrow as pa
        pa.default_memory_pool().release_unused()
    except Exception:  # noqa: BLE001
        pass
    if _libc is not None:
        _libc.malloc_trim(0)


def start_background(every_s: float = 300.0) -> None:
    """Trim every `every_s` seconds in a daemon thread; MEMORY_TRIM=0 switches it off."""
    global _started
    if _started or os.environ.get("MEMORY_TRIM", "1") == "0":
        return
    _started = True
    stop = threading.Event()

    def loop():
        while not stop.wait(every_s):
            try:
                trim()
            except Exception:  # noqa: BLE001
                log.exception("memory trim failed")
    threading.Thread(target=loop, name="memory-trim", daemon=True).start()

"""Inference gate: at most one model call at a time, with a bounded waiting line.

Why: on an 8 GB Mac, two simultaneous VLM calls would compete for memory and
Ollama's context space, and both would get slower. So model calls run one at a
time. If too many requests are already waiting, new ones are turned away
immediately with MODEL_BUSY instead of piling up (each waiting request also
holds its uploaded file in a temp folder).

Why a threading lock (not asyncio): the orchestrator is ordinary blocking code
that FastAPI runs in a worker thread (see api/analyze.py). Waiting on a
threading lock there blocks only that worker thread, never the event loop, so
the server keeps answering other requests (e.g. /api/health) meanwhile.
"""

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

from satquery.agent.errors import ModelBusy


class InferenceGate:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = threading.Lock()  # protects the counters below
        self._waiting = 0
        self.active = 0  # 0 or 1; exposed for tests and diagnostics
        self.max_active_seen = 0

    @contextmanager
    def slot(self, max_waiting: int, timeout_s: float) -> Iterator[float]:
        """Hold the model for the duration of the `with` block. Yields the seconds waited."""
        with self._state:
            if self._lock.locked() and self._waiting >= max_waiting:
                raise ModelBusy(
                    f"The model is busy and {self._waiting} request(s) are already waiting. "
                    "Please try again shortly."
                )
            self._waiting += 1
        started = time.perf_counter()
        try:
            acquired = self._lock.acquire(timeout=timeout_s)
        finally:
            with self._state:
                self._waiting -= 1
        if not acquired:
            raise ModelBusy(f"Waited {timeout_s:.0f} s for the model without getting a turn.")
        waited = time.perf_counter() - started
        try:
            with self._state:
                self.active += 1
                self.max_active_seen = max(self.max_active_seen, self.active)
            yield waited
        finally:
            with self._state:
                self.active -= 1
            self._lock.release()


# One gate per server process: all requests share the single local model.
DEFAULT_GATE = InferenceGate()

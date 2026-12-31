from __future__ import annotations

import threading

from localmem.config import LocalMemConfig
from localmem.core.engine import Memory
from localmem.logging import configure_logging

logger = configure_logging()


class IngestionWorker:
    """Serialized single-host background worker with its own SQLite connection (WAL-safe)."""

    def __init__(
        self,
        config: LocalMemConfig,
        *,
        poll_interval_seconds: float = 0.5,
        stale_job_timeout_seconds: int = 300,
    ) -> None:
        self.config = config
        self.poll_interval_seconds = poll_interval_seconds
        self.stale_job_timeout_seconds = stale_job_timeout_seconds
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="localmem-ingestion-worker",
            daemon=True,
        )
        self._thread.start()

    def stop(self, *, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def _run_loop(self) -> None:
        # Dedicated Memory instance = dedicated SQLite connection so readers never contend
        with Memory(config=self.config) as worker_mem:
            recovered = worker_mem.store.requeue_stale_jobs(
                older_than_seconds=self.stale_job_timeout_seconds,
                max_attempts=self.config.max_job_attempts,
            )
            if recovered:
                logger.info("Recovered %d stale ingestion job(s) on worker startup.", recovered)

            while not self._stop_event.is_set():
                worked = worker_mem.process_next_job()
                if not worked:
                    self._stop_event.wait(self.poll_interval_seconds)

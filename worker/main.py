"""Start one worker process. Run more of them to add capacity.

    uv run python -m worker.main

It loads the model once, then takes jobs: the sync queue first (someone is waiting),
then batch. SimpleWorker runs jobs in this process instead of forking one per job, so
the model is not reloaded every time.
"""

from __future__ import annotations

import logging
import os

from rq import SimpleWorker

from app.config import Settings
from app.jobs import QUEUE_NAMES
from worker import tasks


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = Settings.from_env()
    apply_cpu_limits(settings)
    ctx = tasks.build_context(settings)
    tasks.configure(ctx)
    queues = [ctx.queues.queues[name] for name in QUEUE_NAMES]
    # with_scheduler: moves delayed retries back onto their queue when they are due.
    SimpleWorker(queues, connection=ctx.queues.client).work(with_scheduler=True)


def apply_cpu_limits(settings: Settings) -> None:
    """Must run before the model is loaded: PyTorch reads OMP_NUM_THREADS when imported."""
    if settings.worker_threads > 0:
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[var] = str(settings.worker_threads)
    if settings.worker_nice > 0:
        os.nice(settings.worker_nice)


if __name__ == "__main__":
    main()

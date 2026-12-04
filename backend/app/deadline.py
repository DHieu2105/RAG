"""Shared processing deadline for Web and Agent requests."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from threading import BoundedSemaphore
from time import monotonic

from starlette.concurrency import run_in_threadpool


# Leave eight seconds for cold-start overhead, serialization and platform I/O.
TURN_TIMEOUT = 52.0
_deadline: ContextVar[float | None] = ContextVar("turn_deadline", default=None)
_UPSTREAM_CONCURRENCY = 32
_upstream_workers = ThreadPoolExecutor(max_workers=_UPSTREAM_CONCURRENCY, thread_name_prefix="unimate-upstream")
_upstream_slots = BoundedSemaphore(_UPSTREAM_CONCURRENCY)


def remaining_seconds(deadline: float | None = None) -> float:
    end = _deadline.get() if deadline is None else deadline
    return TURN_TIMEOUT if end is None else max(0.0, end - monotonic())


def phase_deadline(seconds: float) -> float:
    end = monotonic() + seconds
    turn_end = _deadline.get()
    return end if turn_end is None else min(end, turn_end)


@contextmanager
def deadline_scope(deadline: float):
    token = _deadline.set(deadline)
    try:
        yield
    finally:
        _deadline.reset(token)


async def run_before_deadline(function, *args):
    # Bound the wait for blocking retrieval and I/O, including worker queue time.
    return await asyncio.wait_for(run_in_threadpool(function, *args), remaining_seconds())


def run_upstream_before_deadline(function, deadline: float):
    # A socket timeout alone is applied to each socket operation. Also cap the
    # total wait for DNS, headers and body, without queuing unbounded work.
    if remaining_seconds(deadline) <= 0 or not _upstream_slots.acquire(blocking=False):
        raise TimeoutError

    def invoke():
        timeout = remaining_seconds(deadline)
        if timeout <= 0:
            raise TimeoutError
        return function(timeout)

    try:
        future = _upstream_workers.submit(invoke)
    except RuntimeError:
        _upstream_slots.release()
        raise
    future.add_done_callback(lambda _: _upstream_slots.release())
    try:
        return future.result(timeout=remaining_seconds(deadline))
    except TimeoutError:
        future.cancel()
        raise

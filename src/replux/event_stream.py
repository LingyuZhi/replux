"""One Turn task, bounded delivery, and a separate cancellation path."""

import asyncio
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing
from typing import Protocol

from replux.events import AgentEvent


EVENT_QUEUE_CAPACITY = 256


class ReplyStream(Protocol):
    def __aiter__(self) -> AsyncIterator[AgentEvent]: ...

    async def __anext__(self) -> AgentEvent: ...

    async def aclose(self) -> None: ...


class TurnEvents:
    """Run independently; closing or cancelling a receiver joins actual cleanup.

    Normal events use the bounded queue. The producer can append final records
    during cleanup without waiting for queue space. The receiver drains them
    after the task stops, then observes any error raised by the task.
    """

    def __init__(
        self, source: AsyncGenerator[AgentEvent, None], *, final_events: deque[AgentEvent] | None = None,
    ) -> None:
        self._source = source
        self._queue: asyncio.Queue[AgentEvent] = asyncio.Queue(EVENT_QUEUE_CAPACITY)
        self._ready = asyncio.Event()
        self._closed = False
        self._reading = False
        self._started = False
        self._cancel_requested = False
        self._signalled = False
        self._error_reported = False
        self._final: deque[AgentEvent] = deque() if final_events is None else final_events
        self.follow_up: TurnEvents | None = None
        self._reading_follow_up = False
        self._task = asyncio.create_task(self._run(), name="agent-turn")
        self._task.add_done_callback(lambda _: self._ready.set())

    @property
    def done(self) -> bool:
        return self._task.done()

    @property
    def cancel_requested(self) -> bool:
        return self._cancel_requested

    def cancel(self) -> None:
        """Signal once, even when a producer is waiting on a full queue."""
        if self._cancel_requested or self.done:
            return
        self._cancel_requested = True
        if self._started:
            self._signalled = True
            self._task.cancel()

    async def _run(self) -> None:
        self._started = True
        stop_paused = False
        async with aclosing(self._source) as source:
            while True:
                try:
                    event = await source.athrow(asyncio.CancelledError()) if stop_paused else await anext(source)
                except StopAsyncIteration:
                    return
                stop_paused = False
                if self._cancel_requested:
                    self._final.append(event)
                    # A task cancelled before its first entry still needs to
                    # enter the producer before asking it to clean up.
                    if not self._signalled:
                        self._signalled = True
                        stop_paused = True
                    continue
                try:
                    await self._queue.put(event)
                    self._ready.set()
                except asyncio.CancelledError:
                    # The yielded event was not queued. Preserve it and resume
                    # the producer's own cancellation and result-commit path.
                    self._final.append(event)
                    stop_paused = True

    def __aiter__(self) -> "TurnEvents":
        return self

    async def __anext__(self) -> AgentEvent:
        if self._reading:
            raise RuntimeError("A Turn event stream supports only one consumer.")
        self._reading = True
        try:
            while not self._closed:
                self._ready.clear()
                if not self._queue.empty():
                    return self._queue.get_nowait()
                if self.done:
                    if self._final:
                        return self._final.popleft()
                    self._result()
                    if self.follow_up is not None:
                        self._reading_follow_up = True
                        return await anext(self.follow_up)
                    self._closed = True
                    break
                await self._ready.wait()
            await self.wait()
            raise StopAsyncIteration
        except asyncio.CancelledError:
            await self.aclose()
            raise
        finally:
            self._reading = False

    def _result(self) -> None:
        try:
            self._task.result()
        except BaseException:
            self._error_reported = True
            raise

    def raise_if_failed(self) -> None:
        """Do not let a new submission hide an unobserved task failure."""
        if self.done and not self._error_reported:
            self._result()

    async def wait(self) -> None:
        """Wait for cleanup; repeated cancellation cannot abandon the task."""
        cancelled = False
        while not self.done:
            try:
                await asyncio.shield(self._task)
            except asyncio.CancelledError:
                self.cancel()
                cancelled = True
            except Exception:
                # Retrieve the original failure below, including on close.
                break
        if not self._error_reported:
            self._result()
        if cancelled:
            raise asyncio.CancelledError

    async def aclose(self) -> None:
        self._closed = True
        self._ready.set()
        self.cancel()
        try:
            await self.wait()
            # A consumer that stops at TurnFinished has finished its Turn.
            # Continuing past it attaches the consumer to the independent request.
            if self.follow_up is not None and (self._final or self._reading_follow_up):
                await self.follow_up.aclose()
        finally:
            self._final.clear()
            while not self._queue.empty():
                self._queue.get_nowait()

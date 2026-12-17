"""A first-come, first-served gate in front of the LLM server.

Each analysis makes two LLM calls. Without a gate, every request starts at once and Ollama
queues the calls in arrival order, so one user's second call waits behind everyone else's
first call and all users finish late together. The gate lets at most ``limit`` analyses run
at a time and keeps the rest waiting in order, so the earliest requests finish first.

Waiting requests are plain asyncio futures: they hold no worker thread. When ``max_queue``
requests are already waiting, new ones are rejected right away (the API returns 503) instead
of waiting for minutes and then timing out.

The gate lives in this process only. Several workers or servers would each have their own
gate; a shared limit would need a real job queue (e.g. Redis with RQ or Celery).
"""

from __future__ import annotations

import asyncio
import os
from collections import deque
from contextlib import asynccontextmanager

from llm.cancellation import AnalysisCancellationToken


class AnalysisQueueFull(Exception):
    def __init__(self, waiting: int):
        super().__init__(f"The server is busy: {waiting} analyses are already waiting. Try again in a minute.")
        self.waiting = waiting


class AnalysisGate:
    # A cancel arrives on another request, so a waiting request checks its token this often.
    poll_seconds = 0.5

    def __init__(self, limit: int | None, max_queue: int):
        self.limit = limit  # None: no limit (the provider handles its own concurrency)
        self.max_queue = max_queue
        self.running = 0
        self._waiters: deque[tuple[AnalysisCancellationToken, asyncio.Future]] = deque()

    @property
    def waiting(self) -> int:
        return len(self._waiters)

    def is_full(self) -> bool:
        return self.limit is not None and self.waiting >= self.max_queue

    @asynccontextmanager
    async def slot(self, token: AnalysisCancellationToken, enforce_queue_limit: bool = True):
        """Hold one analysis slot for the duration of the ``async with`` block.

        Raises AnalysisQueueFull when the queue is full, and AnalysisCancelled when the
        request is cancelled while it is still waiting.
        """
        if self.limit is None:
            yield
            return
        if self.running < self.limit and not self._waiters:
            self.running += 1
        else:
            if enforce_queue_limit and self.is_full():
                raise AnalysisQueueFull(self.waiting)
            await self._wait_for_turn(token)
        try:
            yield
        finally:
            self._release()

    async def _wait_for_turn(self, token: AnalysisCancellationToken) -> None:
        turn = asyncio.get_running_loop().create_future()
        entry = (token, turn)
        self._waiters.append(entry)
        try:
            while not turn.done():
                token.check()
                await asyncio.wait({turn}, timeout=self.poll_seconds)
        except BaseException:
            if turn.done():
                self._release()  # the slot was already handed to us: pass it on
            else:
                self._waiters.remove(entry)
            raise

    def _release(self) -> None:
        # Hand the slot straight to the next waiter, so ``running`` stays the same.
        while self._waiters:
            _, turn = self._waiters.popleft()
            if not turn.done():
                turn.set_result(None)
                return
        self.running -= 1


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _ollama_gate() -> AnalysisGate:
    # Match OLLAMA_NUM_PARALLEL on the Ollama server; 0 turns the gate off.
    limit = _env_int("DEEPDOC_OLLAMA_MAX_CONCURRENT", 4)
    return AnalysisGate(limit if limit > 0 else None, max(_env_int("DEEPDOC_OLLAMA_MAX_QUEUE", 20), 0))


# Gemini is a hosted API that scales on its side, so it has no gate here.
_gates: dict[str, AnalysisGate] = {}
_unlimited = AnalysisGate(None, 0)


def gate_for_provider(provider: str) -> AnalysisGate:
    if provider != "ollama":
        return _unlimited
    if provider not in _gates:
        _gates[provider] = _ollama_gate()
    return _gates[provider]

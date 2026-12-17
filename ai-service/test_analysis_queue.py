import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analysis_queue
from analysis_queue import AnalysisGate, AnalysisQueueFull
from llm.cancellation import AnalysisCancellationToken
from llm.summarizer import AnalysisCancelled


def fast_gate(limit, max_queue=20):
    gate = AnalysisGate(limit, max_queue)
    gate.poll_seconds = 0.01
    return gate


async def settle():
    for _ in range(5):
        await asyncio.sleep(0)


class AnalysisGateTest(unittest.IsolatedAsyncioTestCase):
    async def test_requests_start_in_arrival_order_when_full(self):
        gate = fast_gate(1)
        started = []
        release = asyncio.Event()

        async def analysis(name):
            async with gate.slot(AnalysisCancellationToken()):
                started.append(name)
                await release.wait()

        tasks = [asyncio.create_task(analysis(name)) for name in "abc"]
        await settle()
        self.assertEqual(started, ["a"])
        self.assertEqual((gate.running, gate.waiting), (1, 2))
        release.set()
        await asyncio.gather(*tasks)
        self.assertEqual(started, ["a", "b", "c"])
        self.assertEqual((gate.running, gate.waiting), (0, 0))

    async def test_runs_up_to_the_limit_at_once(self):
        gate = fast_gate(2)
        release = asyncio.Event()

        async def analysis():
            async with gate.slot(AnalysisCancellationToken()):
                await release.wait()

        tasks = [asyncio.create_task(analysis()) for _ in range(3)]
        await settle()
        self.assertEqual((gate.running, gate.waiting), (2, 1))
        release.set()
        await asyncio.gather(*tasks)

    async def test_full_queue_rejects_new_requests(self):
        gate = fast_gate(1, max_queue=1)
        release = asyncio.Event()

        async def analysis():
            async with gate.slot(AnalysisCancellationToken()):
                await release.wait()

        tasks = [asyncio.create_task(analysis()) for _ in range(2)]
        await settle()
        self.assertTrue(gate.is_full())
        with self.assertRaises(AnalysisQueueFull):
            async with gate.slot(AnalysisCancellationToken()):
                pass
        # Later papers of an accepted project may queue past the limit.
        extra = asyncio.create_task(gate.slot(AnalysisCancellationToken(), enforce_queue_limit=False).__aenter__())
        await settle()
        self.assertEqual(gate.waiting, 2)
        extra.cancel()
        release.set()
        await asyncio.gather(*tasks)

    async def test_cancel_while_waiting_leaves_the_queue(self):
        gate = fast_gate(1)
        release = asyncio.Event()
        token = AnalysisCancellationToken()

        async def holder():
            async with gate.slot(AnalysisCancellationToken()):
                await release.wait()

        async def waiter():
            async with gate.slot(token):
                self.fail("a cancelled request must not start")

        first = asyncio.create_task(holder())
        await settle()
        second = asyncio.create_task(waiter())
        await settle()
        self.assertEqual(gate.waiting, 1)
        token.cancel()
        with self.assertRaises(AnalysisCancelled):
            await second
        self.assertEqual((gate.running, gate.waiting), (1, 0))
        release.set()
        await first
        self.assertEqual(gate.running, 0)

    async def test_slot_handed_to_a_cancelled_task_is_passed_on(self):
        gate = fast_gate(1)
        gate.running = 1  # someone else holds the only slot
        third_started = asyncio.Event()

        async def third():
            async with gate.slot(AnalysisCancellationToken()):
                third_started.set()

        second = asyncio.create_task(gate.slot(AnalysisCancellationToken()).__aenter__())
        await settle()
        last = asyncio.create_task(third())
        await settle()
        gate._release()  # the holder finishes and hands the slot to `second` ...
        second.cancel()  # ... which is cancelled before it wakes up
        await asyncio.wait_for(third_started.wait(), timeout=1)
        await last
        self.assertEqual((gate.running, gate.waiting), (0, 0))

    async def test_unlimited_gate_never_waits(self):
        gate = fast_gate(None)
        async with gate.slot(AnalysisCancellationToken()):
            async with gate.slot(AnalysisCancellationToken()):
                self.assertEqual(gate.running, 0)
        self.assertFalse(gate.is_full())


class GateConfigTest(unittest.TestCase):
    def setUp(self):
        analysis_queue._gates.clear()
        self.addCleanup(analysis_queue._gates.clear)

    def test_only_ollama_is_limited(self):
        with patch.dict("os.environ", {"DEEPDOC_OLLAMA_MAX_CONCURRENT": "3", "DEEPDOC_OLLAMA_MAX_QUEUE": "7"}):
            gate = analysis_queue.gate_for_provider("ollama")
        self.assertEqual((gate.limit, gate.max_queue), (3, 7))
        self.assertIsNone(analysis_queue.gate_for_provider("gemini").limit)

    def test_zero_turns_the_ollama_gate_off(self):
        with patch.dict("os.environ", {"DEEPDOC_OLLAMA_MAX_CONCURRENT": "0"}):
            self.assertIsNone(analysis_queue.gate_for_provider("ollama").limit)


class ApiTest(unittest.TestCase):
    def test_full_queue_returns_503_with_retry_after(self):
        import main
        from fastapi import HTTPException

        full = AnalysisGate(1, max_queue=0)
        full.running = 1
        with patch.object(main, "gate_for_provider", return_value=full):
            with self.assertRaises(HTTPException) as caught:
                asyncio.run(main._run_cancellable_analysis("request-123", lambda **_: None, llm_provider="ollama"))
        self.assertEqual(caught.exception.status_code, 503)
        self.assertEqual(caught.exception.headers["Retry-After"], "60")
        self.assertNotIn("request-123", main.analysis_cancellations)

    def test_health_reports_the_queue(self):
        import main

        gate = AnalysisGate(4, max_queue=20)
        gate.running = 3
        with patch.object(main, "gate_for_provider", return_value=gate):
            queue = main._analysis_queue_health()
        self.assertEqual(
            {key: queue[key] for key in ("ollama_max_concurrent", "ollama_max_queue", "ollama_running", "ollama_waiting")},
            {"ollama_max_concurrent": 4, "ollama_max_queue": 20, "ollama_running": 3, "ollama_waiting": 0},
        )
        self.assertGreaterEqual(queue["worker_threads"], 5)
        with patch.object(main, "gate_for_provider", return_value=AnalysisGate(None, 20)):
            self.assertIsNone(main._analysis_queue_health()["ollama_max_queue"])


if __name__ == "__main__":
    unittest.main()

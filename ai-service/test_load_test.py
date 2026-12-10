import sys
import threading
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline
from tools import load_test


def usage(prompt_tokens, output_tokens):
    return {
        "calls": [{"purpose": "analysis", "seconds": 1.0, "prompt_tokens": prompt_tokens, "output_tokens": output_tokens}],
        "totals": {"call_count": 1, "prompt_tokens": prompt_tokens, "output_tokens": output_tokens},
    }


class AnalyzeOnceTest(unittest.TestCase):
    def test_success_records_token_totals_and_calls(self):
        result = {"pipeline_diagnostics": {"llm_usage": usage(1000, 200)}}
        with patch.object(pipeline, "run_pipeline", return_value=result):
            record = load_test.analyze_once(Path("paper.pdf"), "gemini", "gemini-3.5-flash-lite", "standard")
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["llm_usage"]["output_tokens"], 200)
        self.assertEqual(record["llm_calls"][0]["purpose"], "analysis")

    def test_failure_keeps_usage_from_the_error(self):
        error = RuntimeError("timed out")
        error.llm_usage = usage(800, None)
        with patch.object(pipeline, "run_pipeline", side_effect=error):
            record = load_test.analyze_once(Path("paper.pdf"), "gemini", "gemini-3.5-flash-lite", "standard")
        self.assertEqual(record["status"], "error")
        self.assertIn("timed out", record["error"])
        self.assertEqual(record["llm_usage"]["prompt_tokens"], 800)


class LoadTestTest(unittest.TestCase):
    def test_wave_runs_requests_at_the_same_time(self):
        barrier = threading.Barrier(3, timeout=5)

        def run_one():
            barrier.wait()  # deadlocks (and times out) unless all 3 run concurrently
            return {"status": "ok", "seconds": 1.0, "llm_usage": None}

        wave = load_test.run_wave(3, run_one)
        self.assertEqual(len(wave["requests"]), 3)

    def test_levels_waves_and_warmup(self):
        calls = []

        def run_one():
            calls.append(1)
            return {"status": "ok", "seconds": 2.0, "llm_usage": {"prompt_tokens": 100, "output_tokens": 10}}

        with redirect_stdout(StringIO()):
            result = load_test.run_load_test([1, 2], 2, run_one)
        self.assertEqual(len(calls), 1 + 1 * 2 + 2 * 2)
        self.assertEqual([level["summary"]["requests"] for level in result["levels"]], [2, 4])
        self.assertIsNotNone(result["warmup"])

    def test_summary_metrics(self):
        waves = [
            {"seconds": 30.0, "requests": [
                {"status": "ok", "seconds": 20.0, "llm_usage": {"prompt_tokens": 1000, "output_tokens": 300}},
                {"status": "ok", "seconds": 30.0, "llm_usage": {"prompt_tokens": 1000, "output_tokens": 300}},
            ]},
            {"seconds": 30.0, "requests": [
                {"status": "ok", "seconds": 25.0, "llm_usage": {"prompt_tokens": 1000, "output_tokens": 300}},
                {"status": "error", "seconds": 30.0, "llm_usage": None},
            ]},
        ]
        summary = load_test.summarize_level(2, waves)
        self.assertEqual(summary["failed"], 1)
        self.assertEqual(summary["wait_seconds_mean"], 25.0)
        self.assertEqual(summary["wait_seconds_max"], 30.0)
        self.assertEqual(summary["papers_per_minute"], 3.0)  # 3 papers in 60 s
        self.assertEqual(summary["output_tokens_per_second"], 15.0)
        self.assertEqual(summary["prompt_tokens_per_paper"], 1000)

    def test_missing_token_counts_give_no_token_metrics(self):
        waves = [{"seconds": 10.0, "requests": [
            {"status": "ok", "seconds": 10.0, "llm_usage": {"prompt_tokens": None, "output_tokens": None}},
        ]}]
        summary = load_test.summarize_level(1, waves)
        self.assertIsNone(summary["output_tokens_per_second"])
        self.assertIsNone(summary["prompt_tokens_per_paper"])
        self.assertEqual(summary["papers_per_minute"], 6.0)

    def test_report_table(self):
        waves = [{"seconds": 10.0, "requests": [{"status": "ok", "seconds": 10.0, "llm_usage": None}]}]
        table = load_test.report({"levels": [{"summary": load_test.summarize_level(1, waves)}]})
        self.assertIn("| 1 | 1 | 0 | 10.0 | 10.0 | 6.0 | - |", table)


if __name__ == "__main__":
    unittest.main()

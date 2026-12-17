import json
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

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


class FakeAppHandler(BaseHTTPRequestHandler):
    """Stands in for DeepDoc's /analyze-document and /health routes."""

    reply_status = 200
    reply_body: dict = {}
    received: list = []

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        type(self).received.append({"path": self.path, "headers": self.headers, "body": body})  # case-insensitive
        self._reply(self.reply_status, self.reply_body)

    def do_GET(self):
        self._reply(200, {"app_version": "test", "llm_provider": "ollama", "llm_model": "qwen3:8b",
                          "analysis_queue": {"ollama_max_concurrent": 4}, "upload_dir": "/not/saved"})

    def _reply(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class AnalyzeOverHttpTest(unittest.TestCase):
    def setUp(self):
        FakeAppHandler.received = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeAppHandler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.pdf = Path(self.enterContext(tempfile.TemporaryDirectory())) / "paper.pdf"
        self.pdf.write_bytes(b"%PDF-1.4 fake")

    def analyze(self, status, body):
        FakeAppHandler.reply_status, FakeAppHandler.reply_body = status, body
        return load_test.analyze_over_http(self.url, self.pdf, "ollama", "qwen3:8b", "standard")

    def test_success_splits_queue_time_from_analysis_time(self):
        clock = Mock(perf_counter=Mock(side_effect=[100.0, 150.0]))  # a 50 s request, without the real clock
        with patch.object(load_test, "time", clock):
            record = self.analyze(200, {"processing_seconds": 30.0, "pipeline_diagnostics": {"llm_usage": usage(1000, 200)}})
        self.assertEqual((record["status"], record["http_status"]), ("ok", 200))
        self.assertEqual((record["seconds"], record["analysis_seconds"], record["queue_seconds"]), (50.0, 30.0, 20.0))
        self.assertEqual(record["llm_usage"]["output_tokens"], 200)

        sent = FakeAppHandler.received[0]
        self.assertEqual(sent["path"], "/analyze-document")
        self.assertTrue(sent["headers"]["X-Analysis-Request-ID"].startswith("load-test-"))
        for part in (b'name="llm_provider"\r\n\r\nollama', b'name="llm_model"\r\n\r\nqwen3:8b',
                     b'filename="paper.pdf"', b"%PDF-1.4 fake"):
            self.assertIn(part, sent["body"])

    def test_full_queue_is_recorded_as_rejected(self):
        record = self.analyze(503, {"detail": "busy"})
        self.assertEqual((record["status"], record["http_status"]), ("rejected", 503))
        self.assertNotIn("queue_seconds", record)
        self.assertIsNone(record["llm_usage"])

    def test_other_http_errors_are_failures(self):
        record = self.analyze(502, {"detail": "model server unreachable"})
        self.assertEqual(record["status"], "error")
        self.assertIn("unreachable", record["error"])

    def test_server_info_keeps_only_the_settings(self):
        info = load_test.server_info(self.url)
        self.assertEqual(info["analysis_queue"], {"ollama_max_concurrent": 4})
        self.assertNotIn("upload_dir", info)
        self.assertIsNone(load_test.server_info("http://127.0.0.1:9"))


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
        self.assertEqual((summary["failed"], summary["rejected"]), (1, 0))
        self.assertIsNone(summary["queue_seconds_mean"])  # in-process runs have no queue time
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

    def test_queue_time_and_rejections_over_http(self):
        waves = [{"seconds": 60.0, "requests": [
            {"status": "ok", "seconds": 30.0, "queue_seconds": 0.5, "llm_usage": None},
            {"status": "ok", "seconds": 60.0, "queue_seconds": 30.0, "llm_usage": None},
            {"status": "rejected", "seconds": 0.1, "llm_usage": None},
        ]}]
        summary = load_test.summarize_level(3, waves)
        self.assertEqual((summary["failed"], summary["rejected"]), (0, 1))
        self.assertEqual((summary["queue_seconds_mean"], summary["queue_seconds_max"]), (15.2, 30.0))
        self.assertEqual(summary["papers_per_minute"], 2.0)

    def test_report_table(self):
        waves = [{"seconds": 10.0, "requests": [{"status": "ok", "seconds": 10.0, "llm_usage": None}]}]
        table = load_test.report({"levels": [{"summary": load_test.summarize_level(1, waves)}]})
        self.assertIn("| 1 | 1 | 0 | 0 | 10.0 | 10.0 | - | - | 6.0 | - |", table)


if __name__ == "__main__":
    unittest.main()

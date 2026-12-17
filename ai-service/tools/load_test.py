#!/usr/bin/env python3
"""Measure how DeepDoc behaves when several analyses run at the same time on one LLM server.

    venv/bin/python tools/load_test.py --provider ollama --model qwen3:8b --levels 1 2 4 --waves 2 --tag wave-gpu

For each concurrency level N, the tool starts N analyses of the same paper at once ("a wave"),
waits for all of them, and repeats for ``--waves`` waves. A warm-up analysis runs first so model
loading is not counted. It reports how long each user waits, how many papers per minute the
server finishes, and the token throughput, and saves everything to ``data/load_tests/<tag>.json``.

Ollama processes requests in parallel only up to its OLLAMA_NUM_PARALLEL setting; beyond that,
requests queue. Set it on the server (e.g. OLLAMA_NUM_PARALLEL=4) before ``ollama serve``.

By default each analysis calls ``run_pipeline`` in this process, which measures the model server
alone. With ``--url`` the analyses go through a running DeepDoc app instead:

    venv/bin/python tools/load_test.py --url http://127.0.0.1:8000 --provider ollama --model qwen3:8b --levels 16 --tag queue-on

That path includes the app's analysis queue, so ``queue_seconds`` (time before the analysis
started) is reported separately from the analysis itself. The app's queue settings are read
from its /health route and saved with the result.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.benchmark import PAPER_DIR, BenchmarkError, _git, load_paper_set, paper_pdf_path  # noqa: E402

LOAD_TEST_DIR = ROOT / "data" / "load_tests"

RunOne = Callable[[], dict[str, Any]]


def analyze_once(pdf_path: Path, provider: str, model: str, summary_mode: str) -> dict[str, Any]:
    """Run one full analysis and return its timing, status and token totals."""
    from llm.summarizer import use_llm_selection
    from pipeline import run_pipeline

    started = time.perf_counter()
    record: dict[str, Any] = {}
    try:
        with use_llm_selection(provider, model):
            result = run_pipeline(str(pdf_path), summary_mode=summary_mode)
        record["status"] = "ok"
        usage = result["pipeline_diagnostics"].get("llm_usage") or {}
    except Exception as error:  # one failed request must not stop the test
        record["status"] = "error"
        record["error"] = f"{type(error).__name__}: {error}"
        usage = getattr(error, "llm_usage", None) or {}
    record["seconds"] = round(time.perf_counter() - started, 2)
    _add_usage(record, usage)
    return record


def _add_usage(record: dict[str, Any], usage: dict[str, Any]) -> None:
    record["llm_usage"] = usage.get("totals")
    record["llm_calls"] = [
        {key: call.get(key) for key in ("purpose", "seconds", "prompt_tokens", "output_tokens")}
        for call in usage.get("calls", [])
    ]


# Generous: a request may wait in the app's queue before its analysis starts.
HTTP_TIMEOUT_SECONDS = 1800


def _multipart_body(fields: dict[str, str], file_name: str, file_bytes: bytes) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        for name, value in fields.items()
    ]
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{file_name}"\r\n'
        "Content-Type: application/pdf\r\n\r\n".encode() + file_bytes + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def analyze_over_http(base_url: str, pdf_path: Path, provider: str, model: str, summary_mode: str) -> dict[str, Any]:
    """Send one analysis to a running DeepDoc app and split its time into queueing and analysis."""
    body, content_type = _multipart_body(
        {"summary_mode": summary_mode, "llm_provider": provider, "llm_model": model},
        pdf_path.name,
        pdf_path.read_bytes(),
    )
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/analyze-document",
        data=body,
        method="POST",
        headers={"Content-Type": content_type, "X-Analysis-Request-ID": f"load-test-{uuid.uuid4().hex}"},
    )
    started = time.perf_counter()
    record: dict[str, Any] = {}
    result: dict[str, Any] = {}
    try:
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_SECONDS) as response:
            record["http_status"] = response.status
            result = json.loads(response.read().decode("utf-8"))
        record["status"] = "ok"
    except urllib.error.HTTPError as error:
        record["http_status"] = error.code
        # 503 is the app turning the request away because its queue is full.
        record["status"] = "rejected" if error.code == 503 else "error"
        record["error"] = error.read().decode("utf-8", "replace")[:500]
    except (OSError, ValueError) as error:  # connection problems, timeouts, a non-JSON body
        record["status"] = "error"
        record["error"] = f"{type(error).__name__}: {error}"
    record["seconds"] = round(time.perf_counter() - started, 2)
    # processing_seconds starts once the app lets the analysis run; the rest was spent waiting
    # (plus the upload and response, which are small next to an analysis).
    analysis_seconds = result.get("processing_seconds")
    if isinstance(analysis_seconds, (int, float)):
        record["analysis_seconds"] = analysis_seconds
        record["queue_seconds"] = round(max(record["seconds"] - analysis_seconds, 0.0), 2)
    _add_usage(record, (result.get("pipeline_diagnostics") or {}).get("llm_usage") or {})
    return record


def run_wave(concurrency: int, run_one: RunOne) -> dict[str, Any]:
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(run_one) for _ in range(concurrency)]
        requests = [future.result() for future in futures]
    return {"seconds": round(time.perf_counter() - started, 2), "requests": requests}


def _token_total(requests: list[dict[str, Any]], field: str) -> int | None:
    values = [(request.get("llm_usage") or {}).get(field) for request in requests]
    if not values or any(value is None for value in values):
        return None
    return sum(values)


def summarize_level(concurrency: int, waves: list[dict[str, Any]]) -> dict[str, Any]:
    requests = [request for wave in waves for request in wave["requests"]]
    ok = [request for request in requests if request["status"] == "ok"]
    latencies = [request["seconds"] for request in ok]
    wall = sum(wave["seconds"] for wave in waves)
    output_tokens = _token_total(ok, "output_tokens")
    prompt_tokens = _token_total(ok, "prompt_tokens")
    # Only measured over HTTP, where the app reports when the analysis itself started.
    queued = [request["queue_seconds"] for request in ok if "queue_seconds" in request]
    rejected = sum(request["status"] == "rejected" for request in requests)
    return {
        "concurrency": concurrency,
        "requests": len(requests),
        "failed": len(requests) - len(ok) - rejected,
        "rejected": rejected,
        "wait_seconds_mean": round(statistics.mean(latencies), 1) if latencies else None,
        "wait_seconds_max": max(latencies) if latencies else None,
        "queue_seconds_mean": round(statistics.mean(queued), 1) if queued else None,
        "queue_seconds_max": max(queued) if queued else None,
        "papers_per_minute": round(len(ok) / wall * 60, 2) if wall and ok else None,
        "output_tokens_per_second": round(output_tokens / wall, 1) if wall and output_tokens is not None else None,
        "prompt_tokens_per_paper": round(prompt_tokens / len(ok)) if ok and prompt_tokens is not None else None,
        "output_tokens_per_paper": round(output_tokens / len(ok)) if ok and output_tokens is not None else None,
    }


def run_load_test(levels: list[int], waves: int, run_one: RunOne, warmup: bool = True) -> dict[str, Any]:
    result: dict[str, Any] = {"warmup": None, "levels": []}
    if warmup:
        print("warm-up: 1 analysis (not counted)")
        result["warmup"] = run_one()
        print(f"  {result['warmup']['status']} in {result['warmup']['seconds']}s")
    for concurrency in levels:
        level_waves = []
        for wave_number in range(1, waves + 1):
            wave = run_wave(concurrency, run_one)
            level_waves.append(wave)
            statuses = ", ".join(f"{r['status']} {r['seconds']}s" for r in wave["requests"])
            print(f"concurrency {concurrency}, wave {wave_number}/{waves}: {wave['seconds']}s total ({statuses})")
        result["levels"].append({"summary": summarize_level(concurrency, level_waves), "waves": level_waves})
    return result


def _run_command(*command: str) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=15, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _ollama_get(path: str) -> Any:
    from llm import summarizer

    try:
        with urllib.request.urlopen(f"{summarizer.ollama_base_url}{path}", timeout=5) as response:
            return json.loads(response.read().decode("utf-8"))
    except (OSError, ValueError):
        return None


def environment(provider: str, model: str, summary_mode: str, pdf_path: Path) -> dict[str, Any]:
    from llm import summarizer

    info: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "summary_mode": summary_mode,
        "paper": pdf_path.name,
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "host": socket.gethostname(),
        "gpu": _run_command("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader") or None,
        # Only visible here when set in this shell; the server's own setting is what counts.
        "ollama_num_parallel_env": os.getenv("OLLAMA_NUM_PARALLEL"),
    }
    if provider == "ollama":
        info.update({
            "ollama_base_url": summarizer.ollama_base_url,
            "context_length": summarizer.ollama_context_length,
            "num_predict": summarizer.ollama_num_predict,
            "ollama_version": (_ollama_get("/api/version") or {}).get("version"),
        })
    return info


def server_info(base_url: str) -> dict[str, Any] | None:
    """The app's own view of its model and queue settings, which this machine cannot see."""
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/health", timeout=10) as response:
            health = json.loads(response.read().decode("utf-8"))
    except (OSError, ValueError):
        return None
    return {key: health.get(key) for key in ("app_version", "llm_provider", "llm_model", "analysis_queue")}


def report(result: dict[str, Any]) -> str:
    header = ("| Concurrent users | Requests | Failed | Rejected | Avg wait (s) | Max wait (s) | Avg queued (s) | Max queued (s) "
              "| Papers/min | Output tok/s | Prompt tok/paper | Output tok/paper |")
    lines = [header, "|" + "---|" * 12]
    for level in result["levels"]:
        s = level["summary"]
        cells = [s["concurrency"], s["requests"], s["failed"], s.get("rejected"), s["wait_seconds_mean"], s["wait_seconds_max"],
                 s.get("queue_seconds_mean"), s.get("queue_seconds_max"),
                 s["papers_per_minute"], s["output_tokens_per_second"], s["prompt_tokens_per_paper"], s["output_tokens_per_paper"]]
        lines.append("| " + " | ".join("-" if cell is None else str(cell) for cell in cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--set", default="dev", help="Paper set the paper comes from.")
    parser.add_argument("--paper", help="Paper id in the set (default: the first paper).")
    parser.add_argument("--provider", required=True, choices=["ollama", "gemini"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--waves", type=int, default=2, help="Waves per concurrency level.")
    parser.add_argument("--summary-mode", default="standard", choices=["paragraph", "standard", "one_page"])
    parser.add_argument("--tag", required=True, help="Name for the saved result, e.g. wave-a100.")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--url", help="Send analyses to this running DeepDoc app, e.g. http://127.0.0.1:8000.")
    args = parser.parse_args(argv)

    if any(level < 1 for level in args.levels) or args.waves < 1:
        parser.error("--levels and --waves must be at least 1")
    output = LOAD_TEST_DIR / f"{args.tag}.json"
    if output.exists():
        parser.error(f"{output} already exists. Use a new --tag.")
    try:
        paper_set = load_paper_set(args.set)
    except BenchmarkError as error:
        parser.error(str(error))
    papers = {paper["id"]: paper for paper in paper_set["papers"]}
    paper = papers.get(args.paper) if args.paper else paper_set["papers"][0]
    if paper is None:
        parser.error(f"{args.paper} is not in {args.set}")
    pdf_path = paper_pdf_path(paper, PAPER_DIR)
    if not pdf_path.exists():
        parser.error(f"{pdf_path} is missing. Run: tools/benchmark.py fetch --set {args.set}")

    if args.url:
        server = server_info(args.url)
        if server is None:
            parser.error(f"No DeepDoc app answered at {args.url}/health")
        run_one = lambda: analyze_over_http(args.url, pdf_path, args.provider, args.model, args.summary_mode)  # noqa: E731
    else:
        run_one = lambda: analyze_once(pdf_path, args.provider, args.model, args.summary_mode)  # noqa: E731

    started_at = datetime.now(timezone.utc).isoformat()
    result = run_load_test(args.levels, args.waves, run_one, warmup=not args.no_warmup)
    info = environment(args.provider, args.model, args.summary_mode, pdf_path)
    if args.url:
        # Settings read on this machine describe the client, not the app that ran the analyses.
        info.update({"mode": "http", "app_url": args.url, "app": server})
    else:
        info["mode"] = "in_process"
    saved = {"tag": args.tag, "started_at": started_at, "finished_at": datetime.now(timezone.utc).isoformat(),
             "environment": info, **result}
    LOAD_TEST_DIR.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print()
    print(report(saved))
    print(f"\nsaved {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

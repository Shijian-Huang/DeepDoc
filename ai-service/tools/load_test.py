#!/usr/bin/env python3
"""Measure how DeepDoc behaves when several analyses run at the same time on one LLM server.

    venv/bin/python tools/load_test.py --provider ollama --model qwen3:8b --levels 1 2 4 --waves 2 --tag wave-gpu

For each concurrency level N, the tool starts N analyses of the same paper at once ("a wave"),
waits for all of them, and repeats for ``--waves`` waves. A warm-up analysis runs first so model
loading is not counted. It reports how long each user waits, how many papers per minute the
server finishes, and the token throughput, and saves everything to ``data/load_tests/<tag>.json``.

Ollama processes requests in parallel only up to its OLLAMA_NUM_PARALLEL setting; beyond that,
requests queue. Set it on the server (e.g. OLLAMA_NUM_PARALLEL=4) before ``ollama serve``.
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
import urllib.request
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
    record["llm_usage"] = usage.get("totals")
    record["llm_calls"] = [
        {key: call.get(key) for key in ("purpose", "seconds", "prompt_tokens", "output_tokens")}
        for call in usage.get("calls", [])
    ]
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
    return {
        "concurrency": concurrency,
        "requests": len(requests),
        "failed": len(requests) - len(ok),
        "wait_seconds_mean": round(statistics.mean(latencies), 1) if latencies else None,
        "wait_seconds_max": max(latencies) if latencies else None,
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


def report(result: dict[str, Any]) -> str:
    header = "| Concurrent users | Requests | Failed | Avg wait (s) | Max wait (s) | Papers/min | Output tok/s | Prompt tok/paper | Output tok/paper |"
    lines = [header, "|" + "---|" * 9]
    for level in result["levels"]:
        s = level["summary"]
        cells = [s["concurrency"], s["requests"], s["failed"], s["wait_seconds_mean"], s["wait_seconds_max"],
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

    started_at = datetime.now(timezone.utc).isoformat()
    result = run_load_test(
        args.levels,
        args.waves,
        lambda: analyze_once(pdf_path, args.provider, args.model, args.summary_mode),
        warmup=not args.no_warmup,
    )
    saved = {"tag": args.tag, "started_at": started_at, "finished_at": datetime.now(timezone.utc).isoformat(),
             "environment": environment(args.provider, args.model, args.summary_mode, pdf_path), **result}
    LOAD_TEST_DIR.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print()
    print(report(saved))
    print(f"\nsaved {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

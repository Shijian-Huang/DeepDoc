from fastapi import FastAPI, UploadFile, File, Form, Header, HTTPException, Query, Request
from pydantic import BaseModel
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import html
import os
import asyncio
import json
import re
import shutil
import sys
import threading
import time
from pathlib import Path
from uuid import uuid4

from analysis_queue import AnalysisQueueFull, gate_for_provider
from llm.summarizer import (
    AnalysisCancelled,
    AnalysisCancellationToken,
    active_llm_model,
    active_llm_provider,
    check_analysis_cancelled,
    generate_video_script,
    is_llm_connected,
    is_llm_configured,
    llm_configuration_error,
    llm_options,
    normalize_summary_mode,
    use_analysis_cancellation,
    use_llm_selection,
)
from parser.document_parser import SUPPORTED_EXTENSIONS as SUPPORTED_DOC_EXTENSIONS
from parser.pdf_parser import parse_pdf_pages
from parser.reference_extractor import extract_references
from pipeline import AnalysisFailed, run_pipeline
from services.arxiv_service import (
    ArxivServiceError,
    arxiv_id_from_pdf_url,
    download_arxiv_pdf,
    is_valid_arxiv_pdf_url,
    search_arxiv_page,
)
from storage import (
    create_project,
    delete_analysis,
    delete_project,
    get_analysis,
    get_project,
    get_r2_object,
    head_r2_object,
    is_r2_storage_enabled,
    list_analyses,
    list_projects,
    rename_project,
    save_analysis,
    save_failed_analysis,
    save_analysis_record,
    save_video_result,
    save_video_script,
    storage_backend_name,
)
from supabase_auth import (
    current_user_id_from_request,
    is_supabase_auth_enabled,
    optional_user_id_from_request,
    supabase_public_config,
)
from video_generator import (
    PIPER_BIN,
    PIPER_MODEL,
    TTS_PROVIDER,
    VideoGenerationError,
    generate_video_from_script,
)
from evaluation.dashboard import router as evaluator_router

APP_VERSION = "per-user-model-20260819"
VIDEO_ENABLED = os.getenv("VIDEO_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}

app = FastAPI(
    title="DeepDoc",
    description="AI-powered research paper analysis service.",
)
app.include_router(evaluator_router)


@app.exception_handler(AnalysisCancelled)
async def analysis_cancelled_handler(_request: Request, error: AnalysisCancelled):
    return JSONResponse(status_code=499, content={"detail": str(error)})

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
STATIC_DIR = BASE_DIR / "static"
DOWNLOAD_TIMEZONE = ZoneInfo("America/Los_Angeles")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
EXTENSION_CONTENT_TYPES = {
    ".pdf": "application/pdf",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
ANALYSIS_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,80}$")
analysis_cancellations: dict[str, AnalysisCancellationToken] = {}
analysis_cancellations_lock = threading.Lock()

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class ArxivAnalyzeRequest(BaseModel):
    arxiv_id: str
    pdf_url: str
    summary_mode: str = "standard"
    title: str | None = None
    authors: list[str] | None = None
    published: str | None = None
    updated: str | None = None
    categories: list[str] | None = None
    llm_provider: str | None = None
    llm_model: str | None = None


class ReanalyzeRequest(BaseModel):
    summary_mode: str = "same"
    llm_provider: str | None = None
    llm_model: str | None = None


class RenameProjectRequest(BaseModel):
    name: str


def _normalized_analysis_request_id(value: str | None) -> str:
    request_id = str(value or "").strip()
    return request_id if ANALYSIS_REQUEST_ID_RE.fullmatch(request_id) else uuid4().hex


def _register_analysis_request(request_id: str) -> AnalysisCancellationToken:
    token = AnalysisCancellationToken()
    with analysis_cancellations_lock:
        previous = analysis_cancellations.get(request_id)
        analysis_cancellations[request_id] = token
    if previous is not None:
        previous.cancel()
    return token


def _release_analysis_request(request_id: str, token: AnalysisCancellationToken) -> None:
    with analysis_cancellations_lock:
        if analysis_cancellations.get(request_id) is token:
            analysis_cancellations.pop(request_id, None)


def _run_with_cancellation(token: AnalysisCancellationToken, function, *args, **kwargs):
    with use_analysis_cancellation(token):
        return function(*args, **kwargs)


def _analysis_gate(llm_provider: str | None):
    return gate_for_provider(str(llm_provider or active_llm_provider()).strip().lower())


def _server_busy(error: AnalysisQueueFull) -> HTTPException:
    return HTTPException(status_code=503, detail=str(error), headers={"Retry-After": "60"})


def _reject_if_queue_full(llm_provider: str | None) -> None:
    """Fail fast before doing slow work (download, upload) for a request that can't queue."""
    gate = _analysis_gate(llm_provider)
    if gate.is_full():
        raise _server_busy(AnalysisQueueFull(gate.waiting))


async def _run_cancellable_analysis(request_id: str, function, *args, **kwargs):
    token = _register_analysis_request(request_id)
    try:
        # Registered before queueing, so the cancel endpoint also works while waiting.
        async with _analysis_gate(kwargs.get("llm_provider")).slot(token):
            return await asyncio.to_thread(_run_with_cancellation, token, function, *args, **kwargs)
    except AnalysisQueueFull as error:
        raise _server_busy(error) from error
    finally:
        _release_analysis_request(request_id, token)


@app.post("/analysis-requests/{request_id}/cancel")
async def cancel_analysis_request(request_id: str):
    if not ANALYSIS_REQUEST_ID_RE.fullmatch(request_id):
        raise HTTPException(status_code=400, detail="Invalid analysis request ID.")
    with analysis_cancellations_lock:
        token = analysis_cancellations.get(request_id)
    if token is None:
        return {"request_id": request_id, "cancelled": False, "status": "not_running"}
    token.cancel()
    return {"request_id": request_id, "cancelled": True, "status": "cancelling"}


# A provider failure and unusable model output are both upstream failures (502); a paper
# with no verifiable facts cannot be analyzed as submitted (422).
ANALYSIS_FAILURE_STATUS = {"provider_error": 502, "invalid_json": 502, "no_verified_facts": 422}


def analyze_document_file(
    file_path: str | Path,
    filename: str,
    summary_mode: str = "standard",
    source_metadata: dict | None = None,
    user_id: str | None = None,
    persist: bool = True,
    project_id: str | None = None,
    llm_provider: str | None = None,
    llm_model: str | None = None,
) -> dict:
    started_at = time.perf_counter()
    submitted_at = datetime.now(timezone.utc)

    try:
        normalized_summary_mode = normalize_summary_mode(summary_mode)
        with use_llm_selection(llm_provider, llm_model) as (selected_provider, selected_model):
            if not is_llm_configured():
                raise RuntimeError(llm_configuration_error())
            result = run_pipeline(str(file_path), summary_mode=normalized_summary_mode)
            result["llm_provider"] = selected_provider
            result["llm_model"] = selected_model
    except AnalysisCancelled:
        raise
    except AnalysisFailed as error:
        raise HTTPException(status_code=ANALYSIS_FAILURE_STATUS.get(error.kind, 409), detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {error}") from error

    # A Gemini call cannot be interrupted, so a cancel during the last LLM call is only
    # seen here; don't return or save an analysis the user has already cancelled.
    check_analysis_cancelled()

    generated_at = datetime.now(timezone.utc)
    result["submitted_at"] = submitted_at.isoformat()
    result["generated_at"] = generated_at.isoformat()
    result["summary_mode"] = normalized_summary_mode
    result["processing_seconds"] = round(time.perf_counter() - started_at, 2)
    result["source_file_extension"] = Path(filename).suffix.lower()
    if project_id:
        result["project_id"] = project_id
    if source_metadata:
        result["source_metadata"] = source_metadata
        source_title = str(source_metadata.get("title") or "").strip()
        if source_title:
            result["paper_title"] = source_title
            summary = result.get("document_summary")
            if isinstance(summary, dict):
                summary["title"] = source_title
    if not persist:
        return result
    record = save_analysis(filename, result, source_pdf_path=Path(file_path), user_id=user_id, project_id=project_id)
    return record["result"]


analyze_pdf_file = analyze_document_file


def _ensure_llm_configured() -> None:
    if not is_llm_configured():
        raise HTTPException(status_code=503, detail=llm_configuration_error())


def _current_user_id(request: Request, access_token: str | None = None) -> str | None:
    if storage_backend_name() == "supabase" and not is_supabase_auth_enabled():
        raise HTTPException(
            status_code=503,
            detail="Supabase storage is configured, but Supabase auth is incomplete.",
        )
    return current_user_id_from_request(request, access_token=access_token)


def _optional_user_id(request: Request, access_token: str | None = None) -> str | None:
    if storage_backend_name() == "supabase" and not is_supabase_auth_enabled():
        raise HTTPException(
            status_code=503,
            detail="Supabase storage is configured, but Supabase auth is incomplete.",
        )
    return optional_user_id_from_request(request, access_token=access_token)


def _should_persist_analysis(user_id: str | None) -> bool:
    return not is_supabase_auth_enabled() or bool(user_id)


def _remove_file_if_exists(path: Path) -> None:
    try:
        if path.exists() and path.is_file():
            path.unlink()
    except OSError:
        pass


def _tts_health() -> dict:
    provider = TTS_PROVIDER
    if provider == "piper":
        venv_piper = Path(sys.executable).parent / "piper"
        piper_binary_ready = shutil.which(PIPER_BIN) is not None or venv_piper.exists()
        model_ready = Path(PIPER_MODEL).expanduser().exists()
        return {
            "provider": provider,
            "ready": piper_binary_ready and model_ready,
            "piper_binary_available": piper_binary_ready,
            "piper_model_available": model_ready,
        }
    if provider == "say":
        say_ready = shutil.which("say") is not None
        return {
            "provider": provider,
            "ready": say_ready,
            "say_available": say_ready,
        }
    if provider == "openai":
        import os
        openai_ready = bool(os.getenv("OPENAI_API_KEY"))
        return {
            "provider": provider,
            "ready": openai_ready,
            "openai_api_key_configured": openai_ready,
        }
    return {
        "provider": provider,
        "ready": False,
        "error": "Unknown TTS provider.",
    }


def _download_timestamp(record: dict) -> str:
    result = record.get("result", {})
    timestamp = (
        result.get("generated_at")
        or result.get("submitted_at")
        or record.get("created_at")
        or ""
    )
    timestamp_text = str(timestamp)
    try:
        parsed = datetime.fromisoformat(timestamp_text.replace("Z", "+00:00"))
    except ValueError:
        return _format_download_timestamp(datetime.now(timezone.utc))

    return _format_download_timestamp(parsed)


def _format_download_timestamp(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    local_time = value.astimezone(DOWNLOAD_TIMEZONE)
    return local_time.strftime("%Y%m%d-%H%M%S-%Z")


def _record_stem(record: dict) -> str:
    return _safe_filename_part(Path(record.get("filename") or "analysis").stem)


def _safe_filename_part(value: object) -> str:
    text = str(value or "").strip()
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", text)
    text = re.sub(r"-{2,}", "-", text).strip(".-")
    return text or "analysis"


def _safe_document_storage_name(filename: str) -> str:
    original = Path(filename or "uploaded.pdf")
    stem = _safe_filename_part(original.stem or "paper")
    suffix = original.suffix.lower() if original.suffix.lower() in SUPPORTED_DOC_EXTENSIONS else ".pdf"
    return f"{stem}-{uuid4().hex[:12]}{suffix}"


_safe_pdf_storage_name = _safe_document_storage_name


def _project_name_from_filename(filename: str) -> str:
    return Path(filename or "Untitled Project").stem.strip() or "Untitled Project"


def _paper_title_from_result(result: dict, fallback: str = "") -> str:
    summary = result.get("document_summary", {}) if isinstance(result.get("document_summary"), dict) else {}
    source = result.get("source_metadata", {}) if isinstance(result.get("source_metadata"), dict) else {}
    return str(
        source.get("title")
        or result.get("paper_title")
        or summary.get("title")
        or fallback
        or "Untitled Paper"
    ).strip()


def _normalized_arxiv_id(value: str) -> str:
    return re.sub(r"v\d+$", "", str(value or "").strip().lower())


def _arxiv_version(value: str) -> str:
    match = re.search(r"(v\d+)$", str(value or "").strip().lower())
    return match.group(1) if match else ""


def _arxiv_ids_match(left: str, right: str) -> bool:
    left_text = str(left or "").strip().lower()
    right_text = str(right or "").strip().lower()
    if not left_text or not right_text:
        return False
    if left_text == right_text:
        return True
    if _normalized_arxiv_id(left_text) != _normalized_arxiv_id(right_text):
        return False
    return not _arxiv_version(left_text) or not _arxiv_version(right_text)


def _summary_mode_slug(record: dict) -> str:
    result = record.get("result", {})
    mode = result.get("summary_mode") or record.get("summary_mode") or "standard"
    return {
        "paragraph": "paragraph",
        "standard": "standard",
        "one_page": "onepage",
    }.get(mode, "standard")


def _artifact_timestamp(record: dict, artifact_key: str | None = None) -> str:
    result = record.get("result", {})
    timestamp = ""
    if artifact_key in {"video_script", "video-script", "slides", "slides-html"}:
        timestamp = result.get("video_script_generated_at") or ""
    elif artifact_key == "video":
        video = result.get("video", {})
        if isinstance(video, dict):
            timestamp = video.get("generated_at") or ""

    if not timestamp:
        return _download_timestamp(record)

    timestamp_text = str(timestamp)
    try:
        parsed = datetime.fromisoformat(timestamp_text.replace("Z", "+00:00"))
    except ValueError:
        return _download_timestamp(record)

    return _format_download_timestamp(parsed)


def _artifact_filename(record: dict, analysis_id: str, artifact: str, extension: str) -> str:
    stem = _record_stem(record)
    timestamp = _artifact_timestamp(record, artifact)
    short_id = analysis_id[:8]
    result = record.get("result", {})
    mode = _summary_mode_slug(record)
    label = {
        "analysis": f"analysis-{extension}",
        "video-script": "slides-json",
        "slides": "slides-md",
        "slides-html": "slides-html",
        "video": "video-mp4",
        "source-pdf": "source-pdf",
    }.get(artifact, artifact)
    variant_parts: list[str] = []
    if artifact != "source-pdf":
        variant_parts.append(mode)
    if artifact in {"video-script", "slides", "slides-html"}:
        script = result.get("video_script", {})
        if isinstance(script, dict):
            slide_count = script.get("slide_count") or len(script.get("scenes") or [])
            if slide_count:
                variant_parts.append(f"{slide_count}slides")
    elif artifact == "video":
        script = result.get("video_script", {})
        video = result.get("video", {})
        slide_count = None
        if isinstance(script, dict):
            slide_count = script.get("slide_count") or len(script.get("scenes") or [])
        if not slide_count and isinstance(video, dict):
            slide_count = video.get("scene_count")
        if slide_count:
            variant_parts.append(f"{slide_count}slides")
    variant = "-".join(_safe_filename_part(part) for part in variant_parts if part)
    parts = [stem, label]
    if variant:
        parts.append(variant)
    parts.extend([timestamp, short_id])
    return f"{'--'.join(parts)}.{extension}"


def _markdown_text(value: object) -> str:
    text = str(value or "").strip()
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _markdown_list(items: object, empty: str = "None.") -> str:
    if not isinstance(items, list) or not items:
        return empty

    lines: list[str] = []
    for index, item in enumerate(items, start=1):
        if isinstance(item, dict):
            text = (
                item.get("text")
                or item.get("claim")
                or item.get("title")
                or item.get("summary")
                or item.get("excerpt")
                or ""
            )
        else:
            text = str(item or "")
        text = _markdown_text(text)
        if text:
            lines.append(f"{index}. {text}")
    return "\n".join(lines) if lines else empty


def _format_pages(value: object) -> str:
    if isinstance(value, list):
        pages = [str(page) for page in value if str(page).strip()]
        return ", ".join(pages) if pages else "unknown"
    text = str(value or "").strip()
    return text or "unknown"


def _markdown_evidence(items: object, empty: str = "None.") -> str:
    if not isinstance(items, list) or not items:
        return empty

    lines: list[str] = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            continue
        claim = _markdown_text(
            item.get("claim")
            or item.get("summary")
            or item.get("title")
            or item.get("excerpt")
            or item.get("snippet")
            or item.get("quote")
        )
        snippet = _markdown_text(item.get("excerpt") or item.get("snippet") or item.get("quote"))
        section = _markdown_text(item.get("section") or item.get("section_title") or item.get("heading") or "unknown")
        pages = _format_pages(item.get("pages") or item.get("page_numbers") or item.get("page_number") or item.get("page"))
        if not claim and not snippet:
            continue
        lines.append(f"{index}. **{claim or 'Evidence'}**")
        lines.append(f"   - Section: {section}")
        lines.append(f"   - Pages: {pages}")
        if snippet and snippet != claim:
            lines.append(f"   - Snippet: {snippet}")
    return "\n".join(lines) if lines else empty


def _markdown_references(references: object) -> str:
    if not isinstance(references, list) or not references:
        return "None extracted."
    lines = []
    for index, reference in enumerate(references, start=1):
        text = _markdown_text(reference)
        text = re.sub(r"^\s*(?:\[\d+\]|\d{1,3}[.)])\s*", "", text)
        if text:
            lines.append(f"{index}. {text}")
    return "\n".join(lines) if lines else "None extracted."


def _preferred_record_title(record: dict, fallback: str = "Analysis") -> str:
    result = record.get("result", {}) if isinstance(record.get("result"), dict) else {}
    summary = result.get("document_summary", {}) if isinstance(result.get("document_summary"), dict) else {}
    source = result.get("source_metadata", {}) if isinstance(result.get("source_metadata"), dict) else {}
    return _markdown_text(
        source.get("title")
        or result.get("paper_title")
        or summary.get("title")
        or Path(record.get("filename") or fallback).stem
    )


def _analysis_markdown(record: dict, analysis_id: str) -> str:
    result = record.get("result", {})
    summary = result.get("document_summary", {}) if isinstance(result.get("document_summary"), dict) else {}
    title = _preferred_record_title(record)

    lines = [
        f"# {_markdown_text(title)}",
        "",
        "## Metadata",
        "",
        f"- File: {_markdown_text(record.get('filename'))}",
        f"- Analysis ID: {analysis_id}",
        f"- Summary mode: {_summary_mode_slug(record)}",
        f"- Generated: {_markdown_text(result.get('generated_at') or record.get('created_at'))}",
        f"- Processing seconds: {_markdown_text(result.get('processing_seconds'))}",
        "",
        "## Summary",
        "",
        _markdown_text(summary.get("summary") or "No summary returned."),
        "",
        "## Key Ideas",
        "",
        _markdown_list(summary.get("key_ideas")),
        "",
        "## Contributions",
        "",
        _markdown_list(summary.get("contributions")),
    ]

    lines.extend([
        "",
        "## Evidence",
        "",
        _markdown_evidence(summary.get("evidence")),
        "",
        "## Source Sections",
        "",
        _markdown_evidence(result.get("evidence_sources")),
        "",
        "## References",
        "",
        _markdown_references(result.get("references")),
    ])

    script = result.get("video_script")
    if isinstance(script, dict) and script.get("scenes"):
        lines.extend([
            "",
            "## Video Script Outline",
            "",
            _slides_markdown(record, analysis_id, include_frontmatter=False),
        ])

    return "\n".join(lines).strip() + "\n"


def _slides_markdown(record: dict, analysis_id: str, include_frontmatter: bool = True) -> str:
    result = record.get("result", {})
    script = result.get("video_script")
    if not isinstance(script, dict) or not isinstance(script.get("scenes"), list) or not script["scenes"]:
        raise HTTPException(status_code=404, detail="Video script not found. Generate a script before downloading slides.")

    title = _markdown_text(script.get("title") or _preferred_record_title(record, "Slides"))
    lines: list[str] = []
    if include_frontmatter:
        lines.extend([
            "---",
            "marp: true",
            "theme: default",
            "paginate: true",
            "size: 16:9",
            "---",
            "",
        ])

    lines.extend([
        f"# {title}",
        "",
        f"{len(script['scenes'])} slides",
    ])

    for scene in script["scenes"]:
        if not isinstance(scene, dict):
            continue
        lines.extend(["", "---", ""])
        heading = _markdown_text(scene.get("heading") or f"Slide {scene.get('scene_number', '')}".strip())
        lines.append(f"# {heading}")
        lines.append("")
        bullets = scene.get("bullets")
        if isinstance(bullets, list) and bullets:
            for bullet in bullets:
                text = _markdown_text(bullet)
                if text:
                    lines.append(f"- {text}")
        voiceover = _markdown_text(scene.get("voiceover"))
        if voiceover:
            lines.extend(["", "## Speaker Notes", "", voiceover])
        evidence = scene.get("evidence")
        if isinstance(evidence, dict):
            claim = _markdown_text(evidence.get("claim") or evidence.get("excerpt") or evidence.get("summary"))
            pages = _format_pages(evidence.get("pages") or evidence.get("page_numbers") or evidence.get("page_number") or evidence.get("page"))
            if claim:
                lines.extend(["", "## Evidence", "", f"> {claim}", "", f"Pages: {pages}"])

    return "\n".join(lines).strip() + "\n"


def _slides_html(record: dict, analysis_id: str) -> str:
    result = record.get("result", {})
    script = result.get("video_script")
    if not isinstance(script, dict) or not isinstance(script.get("scenes"), list) or not script["scenes"]:
        raise HTTPException(status_code=404, detail="Video script not found. Generate a script before downloading slides.")

    title = _markdown_text(script.get("title") or _preferred_record_title(record, "Slides"))
    slides: list[str] = []
    cover_meta = f"{len(script['scenes'])} slides"
    slides.append(f"""
      <section class="slide cover">
        <div>
          <p class="kicker">DeepDoc Slides</p>
          <h1>{html.escape(title)}</h1>
          <p class="meta">{html.escape(cover_meta)}</p>
        </div>
      </section>
    """)

    for scene in script["scenes"]:
        if not isinstance(scene, dict):
            continue
        heading = _markdown_text(scene.get("heading") or f"Slide {scene.get('scene_number', '')}".strip())
        raw_bullets = scene.get("bullets")
        bullets = raw_bullets if isinstance(raw_bullets, list) else []
        bullet_items = []
        for bullet in bullets:
            bullet_text = _markdown_text(bullet)
            if bullet_text:
                bullet_items.append(f"<li>{html.escape(bullet_text)}</li>")
        bullet_html = "\n".join(bullet_items)
        voiceover = _markdown_text(scene.get("voiceover"))
        evidence = scene.get("evidence")
        evidence_html = ""
        if isinstance(evidence, dict):
            claim = _markdown_text(evidence.get("claim") or evidence.get("excerpt") or evidence.get("summary"))
            pages = _format_pages(evidence.get("pages") or evidence.get("page_numbers") or evidence.get("page_number") or evidence.get("page"))
            if claim:
                evidence_html = f"""
                  <aside class="evidence">
                    <strong>Evidence</strong>
                    <p>{html.escape(claim)}</p>
                    <span>Pages {html.escape(pages)}</span>
                  </aside>
                """
        notes_html = f"<p class=\"notes\">{html.escape(voiceover)}</p>" if voiceover else ""
        slides.append(f"""
          <section class="slide">
            <div class="slide-copy">
              <p class="kicker">{html.escape(_markdown_text(scene.get("role") or "Slide"))}</p>
              <h1>{html.escape(heading)}</h1>
              <ul>{bullet_html}</ul>
            </div>
            {evidence_html}
            {notes_html}
          </section>
        """)

    return f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>{html.escape(title)}</title>
    <style>
      :root {{
        color-scheme: light;
        --ink: #1d1d1f;
        --muted: #6e6e73;
        --accent: #0071e3;
        --line: rgba(0, 0, 0, 0.1);
        --surface: #f5f5f7;
      }}
      * {{ box-sizing: border-box; }}
      body {{
        margin: 0;
        background: var(--surface);
        color: var(--ink);
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Helvetica Neue", Arial, sans-serif;
      }}
      .deck {{
        display: grid;
        gap: 28px;
        padding: 28px;
      }}
      .slide {{
        position: relative;
        display: flex;
        flex-direction: column;
        justify-content: center;
        min-height: min(720px, calc(100vh - 56px));
        aspect-ratio: 16 / 9;
        max-width: 1280px;
        width: min(100%, 1280px);
        margin: 0 auto;
        border: 1px solid var(--line);
        border-radius: 22px;
        padding: clamp(48px, 7vw, 86px);
        background: #fff;
        box-shadow: 0 24px 70px rgba(0, 0, 0, 0.12);
        overflow: hidden;
        page-break-after: always;
      }}
      .cover {{
        background: linear-gradient(180deg, #ffffff 0%, #f7fbff 100%);
      }}
      .kicker {{
        margin: 0 0 18px;
        color: var(--accent);
        font-size: 0.82rem;
        font-weight: 760;
        letter-spacing: 0.06em;
        text-transform: uppercase;
      }}
      h1 {{
        max-width: 980px;
        margin: 0;
        font-size: clamp(2.8rem, 6vw, 5.6rem);
        line-height: 0.98;
        letter-spacing: 0;
      }}
      .meta {{
        margin-top: 26px;
        color: var(--muted);
        font-size: 1.2rem;
        font-weight: 650;
      }}
      ul {{
        display: grid;
        gap: 16px;
        max-width: 720px;
        margin: 34px 0 0;
        padding: 0;
        list-style: none;
      }}
      li {{
        border-left: 4px solid var(--accent);
        padding-left: 18px;
        font-size: clamp(1.35rem, 2.4vw, 2.1rem);
        font-weight: 720;
        line-height: 1.16;
      }}
      .evidence {{
        margin-top: 36px;
        max-width: 760px;
        border-top: 1px solid var(--line);
        padding-top: 18px;
        color: var(--muted);
      }}
      .evidence strong {{
        color: var(--ink);
        font-size: 0.9rem;
      }}
      .evidence p {{
        margin: 8px 0;
        font-size: 1rem;
        line-height: 1.45;
      }}
      .notes {{
        position: absolute;
        left: -9999px;
      }}
      @media print {{
        body {{ background: #fff; }}
        .deck {{ gap: 0; padding: 0; }}
        .slide {{
          width: 100vw;
          height: 100vh;
          max-width: none;
          min-height: 0;
          border: 0;
          border-radius: 0;
          box-shadow: none;
        }}
      }}
    </style>
  </head>
  <body>
    <main class="deck">
      {"".join(slides)}
    </main>
  </body>
</html>
"""


def _record_pdf_path(record: dict) -> Path:
    source_pdf_path = str(record.get("source_pdf_path") or "").strip()
    if source_pdf_path:
        stored_path = Path(source_pdf_path)
        if stored_path.exists():
            return stored_path
        if not stored_path.is_absolute():
            service_relative = BASE_DIR / stored_path
            if service_relative.exists():
                return service_relative

    filename = Path(record.get("filename") or "").name
    if not filename:
        return Path()

    candidates = [
        UPLOAD_DIR / filename,
        BASE_DIR / "uploads" / filename,
        BASE_DIR.parent / "uploads" / filename,
        Path("uploads") / filename,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _references_need_legacy_repair(references: object) -> bool:
    if not isinstance(references, list) or not references:
        return False
    joined = " ".join(str(reference) for reference in references).lower()
    action_option_count = sum(
        1
        for reference in references
        if re.search(r"\baction\s+[ab]\s+applies\b", str(reference), re.IGNORECASE)
    )
    return (
        action_option_count >= 3
        or (
            len(references) <= 10
            and "action a applies" in joined
            and "action b applies" in joined
        )
    )


def _record_with_repaired_references(
    record: dict,
    persist: bool = True,
    user_id: str | None = None,
) -> dict:
    result = record.get("result")
    if not isinstance(result, dict) or not _references_need_legacy_repair(result.get("references")):
        return record

    pdf_path = _record_pdf_path(record)
    if not pdf_path.exists() or pdf_path.suffix.lower() != ".pdf":
        return record

    try:
        pages = parse_pdf_pages(str(pdf_path))
        raw_text = "\n".join(page.get("raw_text", page.get("text", "")) for page in pages)
        repaired_references = extract_references(raw_text)
    except Exception:
        return record

    old_count = len(result.get("references") or [])
    if len(repaired_references) <= old_count:
        return record

    repaired_record = json.loads(json.dumps(record))
    repaired_result = repaired_record.setdefault("result", {})
    repaired_result["references"] = repaired_references
    repaired_result["references_repaired_from_pdf"] = True
    if persist:
        analysis_id = str(repaired_record.get("analysis_id") or repaired_result.get("analysis_id") or "")
        save_analysis_record(analysis_id, repaired_record, user_id=user_id)
    return repaired_record


@app.get("/")
async def read_index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health_check():
    llm_ready = is_llm_configured()
    ffmpeg_ready = shutil.which("ffmpeg") is not None
    tts_health = _tts_health()
    mp4_ready = VIDEO_ENABLED and ffmpeg_ready and bool(tts_health.get("ready"))
    return {
        "status": "ok" if llm_ready and (not VIDEO_ENABLED or mp4_ready) else "degraded",
        "video_enabled": VIDEO_ENABLED,
        "app_version": APP_VERSION,
        "llm_provider": active_llm_provider(),
        "llm_model": active_llm_model(),
        "llm_configured": llm_ready,
        "llm_connected": is_llm_connected(),
        "gemini_configured": llm_ready and active_llm_provider() == "gemini",
        "ffmpeg_available": ffmpeg_ready,
        "tts": tts_health,
        "mp4_ready": mp4_ready,
        "storage_backend": storage_backend_name(),
        "supabase_auth_enabled": is_supabase_auth_enabled(),
        "r2_storage_enabled": is_r2_storage_enabled(),
        "upload_dir": str(UPLOAD_DIR),
        "static_dir": str(STATIC_DIR),
        "analysis_queue": _analysis_queue_health(),
    }


def _analysis_queue_health() -> dict:
    gate = gate_for_provider("ollama")
    return {
        "ollama_max_concurrent": gate.limit,
        "ollama_max_queue": gate.max_queue if gate.limit is not None else None,
        "ollama_running": gate.running,
        "ollama_waiting": gate.waiting,
        # Analyses run in asyncio's default thread pool, so it also caps how many run at once.
        # Same formula as ThreadPoolExecutor; process_cpu_count (3.13+) respects a Slurm CPU limit.
        "worker_threads": min(32, ((getattr(os, "process_cpu_count", None) or os.cpu_count)() or 1) + 4),
    }


@app.get("/llm/options")
async def get_llm_options(
    provider: str | None = Query(None),
    model: str | None = Query(None),
):
    options = llm_options(provider, model)
    selected = next((item for item in options if item["selected"]), None)
    if not selected and options:
        default_option = next((
            item for item in options
            if item["provider"] == active_llm_provider() and item["model"] == active_llm_model()
        ), options[0])
        options = llm_options(default_option["provider"], default_option["model"])
        selected = next((item for item in options if item["selected"]), default_option)
    return {
        "provider": selected["provider"] if selected else active_llm_provider(),
        "model": selected["model"] if selected else active_llm_model(),
        "connected": bool(selected and selected["available"]),
        "options": options,
    }


@app.get("/auth/config")
async def auth_config():
    return {**supabase_public_config(), "video_enabled": VIDEO_ENABLED}


@app.post("/analyze-document")
@app.post("/analyze-pdf")
async def analyze_pdf(
    request: Request,
    file: UploadFile = File(...),
    summary_mode: str = Form("standard"),
    llm_provider: str | None = Form(None),
    llm_model: str | None = Form(None),
    access_token: str | None = Query(None),
    analysis_request_id: str | None = Header(None, alias="X-Analysis-Request-ID"),
):
    user_id = _optional_user_id(request, access_token=access_token)
    should_persist = _should_persist_analysis(user_id)

    filename = Path(file.filename or "uploaded.pdf").name
    if Path(filename).suffix.lower() not in SUPPORTED_DOC_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported file format. Upload a PDF, DOCX, MD, or TXT file.")
    _reject_if_queue_full(llm_provider)

    stored_filename = _safe_document_storage_name(filename)
    file_path = UPLOAD_DIR / stored_filename
    project = None
    project_id = None
    if should_persist and user_id:
        project = create_project("Untitled Project", user_id=user_id)
        project_id = project.get("project_id")

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        result = await _run_cancellable_analysis(
            _normalized_analysis_request_id(analysis_request_id),
            analyze_document_file,
            file_path,
            filename,
            summary_mode=summary_mode,
            user_id=user_id,
            persist=should_persist,
            project_id=project_id,
            llm_provider=llm_provider,
            llm_model=llm_model,
        )
        if not should_persist:
            _remove_file_if_exists(file_path)
        return result
    except Exception:
        _remove_file_if_exists(file_path)
        raise


@app.get("/arxiv/search")
async def arxiv_search(
    q: str = Query(..., min_length=1, max_length=160),
    max_results: int = Query(10, ge=1, le=25),
    start: int = Query(0, ge=0),
    search_field: str = Query("all", max_length=20),
    category: str = Query("", max_length=40),
    sort_by: str = Query("relevance", max_length=24),
    sort_order: str = Query("descending", max_length=16),
):
    try:
        return search_arxiv_page(
            q,
            max_results=max_results,
            start=start,
            search_field=search_field,
            category=category,
            sort_by=sort_by,
            sort_order=sort_order,
        )
    except ArxivServiceError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error


@app.get("/projects")
async def get_projects(request: Request, access_token: str | None = Query(None)):
    user_id = _current_user_id(request, access_token=access_token)
    return {"projects": list_projects(user_id=user_id)}


@app.get("/projects/{project_id}")
async def get_project_by_id(
    request: Request,
    project_id: str,
    access_token: str | None = Query(None),
):
    user_id = _current_user_id(request, access_token=access_token)
    project = get_project(project_id, user_id=user_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    return project


@app.patch("/projects/{project_id}")
async def update_project(
    request: Request,
    project_id: str,
    payload: RenameProjectRequest,
    access_token: str | None = Query(None),
):
    user_id = _current_user_id(request, access_token=access_token)
    project = rename_project(project_id, payload.name, user_id=user_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    return project


@app.delete("/projects/{project_id}")
async def delete_project_by_id(
    request: Request,
    project_id: str,
    delete_files: bool = Query(True),
    access_token: str | None = Query(None),
):
    user_id = _current_user_id(request, access_token=access_token)
    deletion_result = delete_project(project_id, delete_files=delete_files, user_id=user_id)
    if not deletion_result:
        raise HTTPException(status_code=404, detail="Project not found")
    return deletion_result


async def _analyze_project_files(
    files: list[UploadFile],
    summary_mode: str,
    user_id: str,
    project_id: str | None = None,
    llm_provider: str | None = None,
    llm_model: str | None = None,
    cancellation_token: AnalysisCancellationToken | None = None,
) -> dict:
    pdf_files = [item for item in files if Path(item.filename or "").suffix.lower() in SUPPORTED_DOC_EXTENSIONS]
    if not pdf_files:
        raise HTTPException(status_code=400, detail="Upload at least one supported file (PDF, DOCX, MD, or TXT).")
    if len(pdf_files) > 10:
        raise HTTPException(status_code=400, detail="Upload up to 10 files.")

    # Only the request as a whole can be turned away; once accepted, each paper waits its turn.
    _reject_if_queue_full(llm_provider)

    if project_id:
        project = get_project(project_id, user_id=user_id)
        if not project or project.get("legacy"):
            raise HTTPException(status_code=404, detail="Project not found")
    else:
        project = create_project("Untitled Project", user_id=user_id)
        project_id = project.get("project_id")

    papers: list[dict] = []
    failures: list[dict] = []
    for index, upload in enumerate(pdf_files, start=1):
        filename = Path(upload.filename or "uploaded.pdf").name
        stored_filename = _safe_document_storage_name(filename)
        file_path = UPLOAD_DIR / stored_filename
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(upload.file, buffer)
        try:
            if cancellation_token is None:
                raise RuntimeError("Analysis cancellation token is unavailable.")
            # Each paper takes its own slot, so a 10-paper project doesn't block everyone else.
            async with _analysis_gate(llm_provider).slot(cancellation_token, enforce_queue_limit=False):
                result = await asyncio.to_thread(
                    _run_with_cancellation,
                    cancellation_token,
                    analyze_document_file,
                    file_path,
                    filename,
                    summary_mode=summary_mode,
                    user_id=user_id,
                    project_id=project_id,
                    llm_provider=llm_provider,
                    llm_model=llm_model,
                )
            papers.append({
                "analysis_id": result.get("analysis_id"),
                "project_id": project_id,
                "filename": filename,
                "paper_title": _paper_title_from_result(result, fallback=filename),
                "status": "completed",
                "position": index,
                "result": result,
            })
        except AnalysisCancelled:
            _remove_file_if_exists(file_path)
            raise
        except Exception as error:
            _remove_file_if_exists(file_path)
            failed_record = save_failed_analysis(
                filename,
                str(getattr(error, "detail", None) or error),
                normalize_summary_mode(summary_mode),
                user_id=user_id,
                project_id=project_id,
            )
            failures.append({
                "analysis_id": failed_record.get("analysis_id"),
                "project_id": project_id,
                "filename": filename,
                "status": "failed",
                "position": index,
                "error": str(getattr(error, "detail", None) or error),
            })

    project = get_project(project_id, user_id=user_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    return {
        "project": project,
        "completed": papers,
        "failed": failures,
    }


@app.post("/projects/analyze-pdfs")
async def analyze_project_pdfs(
    request: Request,
    files: list[UploadFile] = File(...),
    summary_mode: str = Form("standard"),
    llm_provider: str | None = Form(None),
    llm_model: str | None = Form(None),
    access_token: str | None = Query(None),
    analysis_request_id: str | None = Header(None, alias="X-Analysis-Request-ID"),
):
    user_id = _current_user_id(request, access_token=access_token)
    request_id = _normalized_analysis_request_id(analysis_request_id)
    token = _register_analysis_request(request_id)
    try:
        return await _analyze_project_files(
            files, summary_mode=summary_mode, user_id=user_id,
            llm_provider=llm_provider, llm_model=llm_model, cancellation_token=token,
        )
    finally:
        _release_analysis_request(request_id, token)


@app.post("/projects/{project_id}/papers")
async def add_project_papers(
    request: Request,
    project_id: str,
    files: list[UploadFile] = File(...),
    summary_mode: str = Form("standard"),
    llm_provider: str | None = Form(None),
    llm_model: str | None = Form(None),
    access_token: str | None = Query(None),
    analysis_request_id: str | None = Header(None, alias="X-Analysis-Request-ID"),
):
    user_id = _current_user_id(request, access_token=access_token)
    request_id = _normalized_analysis_request_id(analysis_request_id)
    token = _register_analysis_request(request_id)
    try:
        return await _analyze_project_files(
            files, summary_mode=summary_mode, user_id=user_id, project_id=project_id,
            llm_provider=llm_provider, llm_model=llm_model, cancellation_token=token,
        )
    finally:
        _release_analysis_request(request_id, token)


@app.post("/arxiv/analyze")
async def analyze_arxiv_paper(
    request: ArxivAnalyzeRequest,
    http_request: Request,
    access_token: str | None = Query(None),
    analysis_request_id: str | None = Header(None, alias="X-Analysis-Request-ID"),
):
    user_id = _optional_user_id(http_request, access_token=access_token)
    should_persist = _should_persist_analysis(user_id)

    if not is_valid_arxiv_pdf_url(request.pdf_url):
        raise HTTPException(status_code=400, detail="Invalid arXiv PDF URL.")

    url_arxiv_id = arxiv_id_from_pdf_url(request.pdf_url)
    if not _arxiv_ids_match(url_arxiv_id or "", request.arxiv_id):
        raise HTTPException(status_code=400, detail="The arXiv ID does not match the PDF URL.")

    _reject_if_queue_full(request.llm_provider)

    project_id = None
    if should_persist and user_id:
        project = create_project("Untitled Project", user_id=user_id)
        project_id = project.get("project_id")

    try:
        storage_arxiv_id = f"{request.arxiv_id}-{uuid4().hex[:12]}"
        pdf_path = download_arxiv_pdf(
            request.pdf_url,
            storage_arxiv_id,
            target_dir=UPLOAD_DIR,
        )
    except ArxivServiceError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error

    try:
        result = await _run_cancellable_analysis(
            _normalized_analysis_request_id(analysis_request_id),
            analyze_document_file,
            pdf_path,
            f"arxiv-{request.arxiv_id}.pdf",
            summary_mode=request.summary_mode,
            user_id=user_id,
            persist=should_persist,
            project_id=project_id,
            llm_provider=request.llm_provider,
            llm_model=request.llm_model,
            source_metadata={
                "source": "arxiv",
                "arxiv_id": request.arxiv_id,
                "title": request.title,
                "authors": request.authors or [],
                "published": request.published,
                "updated": request.updated,
                "categories": request.categories or [],
                "abs_url": f"https://arxiv.org/abs/{request.arxiv_id}",
                "pdf_url": request.pdf_url,
            },
        )
        if not should_persist:
            _remove_file_if_exists(pdf_path)
        return result
    except AnalysisCancelled:
        _remove_file_if_exists(pdf_path)
        raise HTTPException(status_code=499, detail="Analysis cancelled by user.")
    except HTTPException:
        _remove_file_if_exists(pdf_path)
        raise
    except Exception as error:
        _remove_file_if_exists(pdf_path)
        raise HTTPException(status_code=500, detail=f"Analysis failed: {error}") from error


@app.get("/analyses")
async def get_analyses(request: Request, access_token: str | None = Query(None)):
    user_id = _current_user_id(request, access_token=access_token)
    return {"analyses": list_analyses(user_id=user_id)}


@app.post("/analyses/{analysis_id}/reanalyze")
async def reanalyze_existing_pdf(
    request: Request,
    analysis_id: str,
    summary_mode: str = Query("same", max_length=24),
    reanalyze_request: ReanalyzeRequest | None = None,
    access_token: str | None = Query(None),
    analysis_request_id: str | None = Header(None, alias="X-Analysis-Request-ID"),
):
    user_id = _current_user_id(request, access_token=access_token)
    record = get_analysis(analysis_id, user_id=user_id)
    if not record:
        raise HTTPException(status_code=404, detail="Analysis not found")

    pdf_path = _record_pdf_path(record)
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="Original document not found. Upload or analyze the paper again.")

    result = record.get("result", {})
    previous_summary_mode = result.get("summary_mode") or "standard"
    requested_summary_mode = reanalyze_request.summary_mode if reanalyze_request else summary_mode
    selected_summary_mode = (
        previous_summary_mode
        if requested_summary_mode in {"", "same"}
        else normalize_summary_mode(requested_summary_mode)
    )
    try:
        return await _run_cancellable_analysis(
            _normalized_analysis_request_id(analysis_request_id),
            analyze_document_file,
            pdf_path,
            Path(record.get("filename") or pdf_path.name).name,
            summary_mode=selected_summary_mode,
            user_id=user_id,
            project_id=record.get("project_id"),
            source_metadata=result.get("source_metadata") if isinstance(result.get("source_metadata"), dict) else None,
            llm_provider=reanalyze_request.llm_provider if reanalyze_request else result.get("llm_provider"),
            llm_model=reanalyze_request.llm_model if reanalyze_request else result.get("llm_model"),
        )
    except AnalysisCancelled as error:
        raise HTTPException(status_code=499, detail=str(error)) from error


@app.post("/analyses/{analysis_id}/video-script")
async def create_video_script(
    request: Request,
    analysis_id: str,
    slide_count: int = Query(10, ge=3, le=20),
    access_token: str | None = Query(None),
):
    user_id = _current_user_id(request, access_token=access_token)
    record = get_analysis(analysis_id, user_id=user_id)
    if not record:
        raise HTTPException(status_code=404, detail="Analysis not found")
    if not is_llm_configured():
        raise HTTPException(status_code=503, detail=llm_configuration_error())

    result = record.get("result", {})
    video_script = generate_video_script(result, slide_count=slide_count)
    updated_record = save_video_script(analysis_id, video_script, user_id=user_id)
    if not updated_record:
        raise HTTPException(status_code=404, detail="Analysis not found")

    return {
        "analysis_id": analysis_id,
        "video_script": video_script,
    }


@app.post("/analyses/{analysis_id}/video")
async def create_video(
    request: Request,
    analysis_id: str,
    access_token: str | None = Query(None),
):
    user_id = _current_user_id(request, access_token=access_token)
    if not VIDEO_ENABLED:
        raise HTTPException(status_code=503, detail="Video generation is currently disabled.")
    record = get_analysis(analysis_id, user_id=user_id)
    if not record:
        raise HTTPException(status_code=404, detail="Analysis not found")

    result = record.get("result", {})
    video_script = result.get("video_script")
    if not video_script:
        raise HTTPException(
            status_code=400,
            detail="Generate a video script before generating a video.",
        )

    try:
        display_title = _preferred_record_title(record, "Research explainer")
        video_result = generate_video_from_script(analysis_id, video_script, display_title=display_title)
    except VideoGenerationError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    updated_record = save_video_result(analysis_id, video_result, user_id=user_id)
    if not updated_record:
        raise HTTPException(status_code=404, detail="Analysis not found")

    return {
        "analysis_id": analysis_id,
        "video": video_result,
    }


@app.get("/analyses/{analysis_id}/video/download")
async def download_video(
    request: Request,
    analysis_id: str,
    access_token: str | None = Query(None),
):
    user_id = _current_user_id(request, access_token=access_token)
    record = get_analysis(analysis_id, user_id=user_id)
    if not record:
        raise HTTPException(status_code=404, detail="Analysis not found")

    video = record.get("result", {}).get("video", {})
    video_path_value = video.get("video_path") if isinstance(video, dict) else ""
    if not isinstance(video_path_value, str) or not video_path_value:
        raise HTTPException(status_code=404, detail="Video not found")

    video_path = Path(video_path_value)
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="Video not found")

    return FileResponse(
        video_path,
        media_type="video/mp4",
        filename=_artifact_filename(record, analysis_id, "video", "mp4"),
    )


@app.get("/analyses/{analysis_id}/video-script/download")
async def download_video_script(
    request: Request,
    analysis_id: str,
    access_token: str | None = Query(None),
):
    user_id = _current_user_id(request, access_token=access_token)
    record = get_analysis(analysis_id, user_id=user_id)
    if not record:
        raise HTTPException(status_code=404, detail="Analysis not found")

    video_script = record.get("result", {}).get("video_script")
    if not video_script:
        raise HTTPException(status_code=404, detail="Video script not found")

    content = json.dumps(video_script, ensure_ascii=False, indent=2)
    return Response(
        content=content,
        media_type="application/json",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{_artifact_filename(record, analysis_id, "video-script", "json")}"'
            )
        },
    )


@app.get("/analyses/{analysis_id}/markdown/download")
async def download_analysis_markdown(
    request: Request,
    analysis_id: str,
    access_token: str | None = Query(None),
):
    user_id = _current_user_id(request, access_token=access_token)
    record = get_analysis(analysis_id, user_id=user_id)
    if not record:
        raise HTTPException(status_code=404, detail="Analysis not found")

    record = _record_with_repaired_references(record, user_id=user_id)
    content = _analysis_markdown(record, analysis_id)
    return Response(
        content=content,
        media_type="text/markdown; charset=utf-8",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{_artifact_filename(record, analysis_id, "analysis", "md")}"'
            )
        },
    )


@app.get("/analyses/{analysis_id}/slides/download")
async def download_slides_markdown(
    request: Request,
    analysis_id: str,
    access_token: str | None = Query(None),
):
    user_id = _current_user_id(request, access_token=access_token)
    record = get_analysis(analysis_id, user_id=user_id)
    if not record:
        raise HTTPException(status_code=404, detail="Analysis not found")

    content = _slides_markdown(record, analysis_id)
    return Response(
        content=content,
        media_type="text/markdown; charset=utf-8",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{_artifact_filename(record, analysis_id, "slides", "md")}"'
            )
        },
    )


@app.get("/analyses/{analysis_id}/slides-html/download")
async def download_slides_html(
    request: Request,
    analysis_id: str,
    access_token: str | None = Query(None),
):
    user_id = _current_user_id(request, access_token=access_token)
    record = get_analysis(analysis_id, user_id=user_id)
    if not record:
        raise HTTPException(status_code=404, detail="Analysis not found")

    content = _slides_html(record, analysis_id)
    return Response(
        content=content,
        media_type="text/html; charset=utf-8",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{_artifact_filename(record, analysis_id, "slides-html", "html")}"'
            )
        },
    )


@app.head("/analyses/{analysis_id}/pdf")
@app.get("/analyses/{analysis_id}/pdf")
async def get_analysis_pdf(
    request: Request,
    analysis_id: str,
    access_token: str | None = Query(None),
):
    user_id = _current_user_id(request, access_token=access_token)
    record = get_analysis(analysis_id, user_id=user_id)
    if not record:
        raise HTTPException(status_code=404, detail="Analysis not found")

    source_ext = Path(record.get("filename") or "file.pdf").suffix.lower()
    content_type = EXTENSION_CONTENT_TYPES.get(source_ext, "application/octet-stream")

    r2_object_key = str(record.get("source_pdf_object_key") or "").strip()
    if r2_object_key:
        if request.method == "HEAD":
            metadata = head_r2_object(r2_object_key)
            if not metadata:
                raise HTTPException(status_code=404, detail="Original source document not found")
            headers = {}
            if metadata.get("ContentLength") is not None:
                headers["Content-Length"] = str(metadata.get("ContentLength"))
            return Response(headers=headers, media_type=content_type)

        r2_object = get_r2_object(r2_object_key)
        if not r2_object:
            raise HTTPException(status_code=404, detail="Original source document not found")
        body = r2_object.get("Body")
        if not body:
            raise HTTPException(status_code=404, detail="Original source document not found")
        file_ext = source_ext.lstrip(".")
        headers = {
            "Content-Disposition": (
                f'inline; filename="{_artifact_filename(record, analysis_id, "source-pdf", file_ext)}"'
            )
        }
        content_length = r2_object.get("ContentLength")
        if content_length is not None:
            headers["Content-Length"] = str(content_length)
        return StreamingResponse(body.iter_chunks(chunk_size=1024 * 1024), media_type=content_type, headers=headers)

    pdf_path = _record_pdf_path(record)
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="Original source document not found")

    file_ext = pdf_path.suffix.lower().lstrip(".")
    return FileResponse(
        pdf_path,
        media_type=EXTENSION_CONTENT_TYPES.get(pdf_path.suffix.lower(), "application/octet-stream"),
        filename=_artifact_filename(record, analysis_id, "source-pdf", file_ext),
        content_disposition_type="inline",
    )


@app.get("/analyses/{analysis_id}/download")
async def download_analysis(
    request: Request,
    analysis_id: str,
    access_token: str | None = Query(None),
):
    user_id = _current_user_id(request, access_token=access_token)
    record = get_analysis(analysis_id, user_id=user_id)
    if not record:
        raise HTTPException(status_code=404, detail="Analysis not found")

    record = _record_with_repaired_references(record, user_id=user_id)
    content = json.dumps(record, ensure_ascii=False, indent=2)
    return Response(
        content=content,
        media_type="application/json",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{_artifact_filename(record, analysis_id, "analysis", "json")}"'
            )
        },
    )


@app.delete("/analyses/{analysis_id}")
async def delete_saved_analysis(
    request: Request,
    analysis_id: str,
    delete_files: bool = Query(True, description="Delete uploaded PDFs and generated video files with the history record."),
    access_token: str | None = Query(None),
):
    user_id = _current_user_id(request, access_token=access_token)
    deletion_result = delete_analysis(analysis_id, delete_files=delete_files, user_id=user_id)
    if not deletion_result:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return deletion_result


@app.get("/analyses/{analysis_id}")
async def get_analysis_by_id(
    request: Request,
    analysis_id: str,
    access_token: str | None = Query(None),
):
    user_id = _current_user_id(request, access_token=access_token)
    record = get_analysis(analysis_id, user_id=user_id)
    if not record:
        raise HTTPException(status_code=404, detail="Analysis not found")

    return _record_with_repaired_references(record, user_id=user_id)

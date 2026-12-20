"""
web_server.py
FastAPI web server for Auto-Translate-Video.
Provides REST API endpoints and serves the static HTML UI.
Jobs are processed in background threads with real-time SSE progress updates.
"""

import uuid
import threading
import time
import json
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, BackgroundTasks, HTTPException, UploadFile, File, Form
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import shutil

from config import HOST, PORT, OUTPUT_BASE_DIR, DOWNLOAD_DIR, SCRATCH_DIR
from download_video import download_video, get_video_info
from pipeline_vi import JOB_STORE, update_job, get_job, run_pipeline_vi
from pipeline_sub import SUB_JOB_STORE, update_sub_job, get_sub_job, run_pipeline_sub


# ─── Sequential Job Queue (1 video at a time, FIFO) ───────────────────────────
_QUEUE_LOCK = threading.Lock()
_QUEUE_COND = threading.Condition(_QUEUE_LOCK)
_PENDING_QUEUE: list[tuple[str, object, tuple]] = []
_CURRENT_RUNNING_JOB_ID: Optional[str] = None
_CANCELLED_JOBS: set[str] = set()
_WORKER_STARTED = False


def _snapshot_job(job: dict) -> dict:
    """Create a thread-safe shallow copy of a job dict for JSON serialization."""
    snap = dict(job)
    if isinstance(snap.get("logs"), list):
        snap["logs"] = list(snap["logs"])
    if isinstance(snap.get("result"), dict):
        snap["result"] = dict(snap["result"])
    if isinstance(snap.get("video_info"), dict):
        snap["video_info"] = dict(snap["video_info"])
    return snap


def _refresh_queue_positions_locked():
    """Update queue_position and waiting step message for all queued jobs. Caller holds _QUEUE_LOCK."""
    for idx, (qid, _, _) in enumerate(_PENDING_QUEUE, start=1):
        job = JOB_STORE.get(qid) or SUB_JOB_STORE.get(qid)
        if job and job.get("status") == "queued":
            job["queue_position"] = idx
            job["step"] = f"⏳ Đang chờ trong hàng đợi (vị trí #{idx})..."


def _queue_worker_loop():
    """Single background worker thread executing one video job at a time (FIFO)."""
    global _CURRENT_RUNNING_JOB_ID
    while True:
        with _QUEUE_COND:
            while not _PENDING_QUEUE:
                _CURRENT_RUNNING_JOB_ID = None
                _QUEUE_COND.wait()

            job_id, fn, args = _PENDING_QUEUE.pop(0)
            if job_id in _CANCELLED_JOBS or (job_id not in JOB_STORE and job_id not in SUB_JOB_STORE):
                _CANCELLED_JOBS.discard(job_id)
                _refresh_queue_positions_locked()
                continue

            _CURRENT_RUNNING_JOB_ID = job_id
            job = JOB_STORE.get(job_id) or SUB_JOB_STORE.get(job_id)
            if job:
                job["queue_position"] = 0
            _refresh_queue_positions_locked()

        try:
            fn(*args)
        except Exception as exc:
            print(f"[QueueWorker] Unhandled error in job {job_id}: {exc}", flush=True)
        finally:
            with _QUEUE_COND:
                _CURRENT_RUNNING_JOB_ID = None
                _CANCELLED_JOBS.discard(job_id)


def _ensure_worker_started():
    """Lazily start the single queue worker thread once."""
    global _WORKER_STARTED
    with _QUEUE_LOCK:
        if not _WORKER_STARTED:
            t = threading.Thread(target=_queue_worker_loop, name="video-queue-worker", daemon=True)
            t.start()
            _WORKER_STARTED = True


def _enqueue_job(job_id: str, fn, *args) -> int:
    """
    Push a job into the sequential FIFO queue.
    Returns queue position:
      0  -> worker is idle, starts immediately
      >=1 -> another job is running/ahead, waiting in queue
    """
    _ensure_worker_started()
    with _QUEUE_COND:
        _CANCELLED_JOBS.discard(job_id)
        had_running = _CURRENT_RUNNING_JOB_ID is not None
        had_pending = len(_PENDING_QUEUE) > 0
        _PENDING_QUEUE.append((job_id, fn, args))

        if not had_running and not had_pending:
            pos = 0
        elif had_running:
            pos = len(_PENDING_QUEUE)
        else:
            # Worker was just waking up for item 0; this item waits behind item 0
            pos = len(_PENDING_QUEUE) - 1

        job = JOB_STORE.get(job_id) or SUB_JOB_STORE.get(job_id)
        if job:
            job["queue_position"] = pos
            if pos > 0:
                job["status"] = "queued"
                job["step"] = f"⏳ Đang chờ trong hàng đợi (vị trí #{pos})..."
        _QUEUE_COND.notify()
        return pos


def _remove_from_queue(job_id: str):
    """Remove a pending job from the queue and update remaining queue positions."""
    with _QUEUE_LOCK:
        _CANCELLED_JOBS.add(job_id)
        _PENDING_QUEUE[:] = [item for item in _PENDING_QUEUE if item[0] != job_id]
        _refresh_queue_positions_locked()


# ─── App setup ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Auto Translate Video",
    description="Dịch video sang tiếng Việt tự động với AI",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve the static UI
STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ─── Request Models ────────────────────────────────────────────────────────────
class TranslateRequest(BaseModel):
    url: str
    tts_voice: Optional[str] = None
    bgm_mode: Optional[str] = None          # duck | demucs | none
    burn_subtitles: bool = False
    upload_youtube: bool = False
    upload_facebook: bool = False


class SubtitleRequest(BaseModel):
    url: str
    sub_style: str = "clean_white"           # tiktok_yellow | clean_white | bilingual
    burn_sub: bool = True
    max_chars_per_line: int = 42


class InfoRequest(BaseModel):
    url: str


# ─── Background job runner ─────────────────────────────────────────────────────
def _run_job_in_background(
    job_id: str,
    url: str,
    tts_voice: Optional[str],
    bgm_mode: Optional[str],
    burn_subtitles: bool,
    upload_youtube: bool,
    upload_facebook: bool,
):
    """Run the full pipeline in a background thread."""
    logs = []

    def log(msg: str):
        timestamp = time.strftime("%H:%M:%S")
        entry = f"[{timestamp}] {msg}"
        logs.append(entry)
        if job_id in JOB_STORE:
            JOB_STORE[job_id]["logs"] = logs[-100:]  # Keep last 100 log lines
        print(entry, flush=True)

    try:
        # ─── STEP 1: Download ─────────────────────────────────────────────────
        update_job(job_id, status="downloading", progress=2, step="STEP 1: Downloading video...", current_step="download")
        log(f"⬇️  STEP 1: Downloading video: {url}")

        video_info = {}
        try:
            video_info = get_video_info(url)
            update_job(job_id, video_info=video_info)
        except Exception:
            pass

        def dl_progress(pct, speed, eta):
            update_job(
                job_id,
                progress=max(2, min(9, int(pct * 0.09))),
                step=f"STEP 1: Downloading... {pct:.0f}% ({speed})"
            )

        video_path = download_video(url, job_id, progress_callback=dl_progress)
        log(f"   ✓ Downloaded: {video_path.name}")
        update_job(job_id, progress=10, step="Download complete")

        # ─── STEP 2-9: Run pipeline ───────────────────────────────────────────
        result = run_pipeline_vi(
            job_id=job_id,
            video_path=video_path,
            tts_voice=tts_voice,
            bgm_mode=bgm_mode,
            burn_subtitles=burn_subtitles,
            upload_youtube=upload_youtube,
            upload_facebook=upload_facebook,
            video_title=video_info.get("title"),
            log=log,
        )

        update_job(
            job_id,
            status="done",
            progress=100,
            step="✅ PIPELINE COMPLETE",
            current_step="done",
            result=result,
        )

    except Exception as e:
        log(f"❌ Pipeline error: {e}")
        import traceback
        log(traceback.format_exc())
        update_job(job_id, status="error", step=f"Error: {str(e)}", error=str(e))


def _run_local_file_job(
    job_id: str,
    video_path: Path,
    tts_voice: Optional[str],
    bgm_mode: Optional[str],
    burn_subtitles: bool,
    upload_youtube: bool,
    upload_facebook: bool,
):
    """Run the pipeline using a locally uploaded file."""
    logs = []

    def log(msg: str):
        timestamp = time.strftime("%H:%M:%S")
        entry = f"[{timestamp}] {msg}"
        logs.append(entry)
        if job_id in JOB_STORE:
            JOB_STORE[job_id]["logs"] = logs[-100:]
        print(entry, flush=True)

    try:
        # STEP 1 is skipped since we already have the file
        update_job(job_id, status="processing", progress=10, step="✅ File received — starting pipeline", current_step="extract_audio")
        log(f"✅ Local file received: {video_path.name}")
        log("   Skipping download step.")

        # ─── STEP 2-9: Run pipeline ───────────────────────────────────────────
        result = run_pipeline_vi(
            job_id=job_id,
            video_path=video_path,
            tts_voice=tts_voice,
            bgm_mode=bgm_mode,
            burn_subtitles=burn_subtitles,
            upload_youtube=upload_youtube,
            upload_facebook=upload_facebook,
            video_title=video_path.name,
            log=log,
        )

        update_job(
            job_id,
            status="done",
            progress=100,
            step="✅ PIPELINE COMPLETE",
            current_step="done",
            result=result,
        )

    except Exception as e:
        log(f"❌ Pipeline error: {e}")
        import traceback
        log(traceback.format_exc())
        update_job(job_id, status="error", step=f"Error: {str(e)}", error=str(e))


# ─── API Routes ────────────────────────────────────────────────────────────────
@app.get("/")
async def serve_ui():
    """Serve the main HTML UI."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"error": "UI not found."}, status_code=404)
    return FileResponse(index_path)


@app.post("/api/info")
async def get_info(req: InfoRequest):
    """Fetch video metadata without downloading."""
    try:
        info = get_video_info(req.url)
        return JSONResponse(info)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/translate")
async def start_translation(req: TranslateRequest):
    """Start or queue the auto-translation pipeline from URL (sequential queue)."""
    import hashlib
    # Use MD5 hash of URL to enable caching and resume
    job_id = hashlib.md5(req.url.encode('utf-8')).hexdigest()[:8]

    existing = JOB_STORE.get(job_id) or SUB_JOB_STORE.get(job_id)
    if existing and existing.get("status") in ("queued", "pending", "downloading", "processing"):
        raise HTTPException(
            status_code=409,
            detail="Video này đang được dịch hoặc đang chờ trong hàng đợi.",
        )

    JOB_STORE[job_id] = {
        "id": job_id,
        "url": req.url,
        "mode": "dub",
        "status": "queued",
        "progress": 0,
        "step": "Đang đưa vào hàng đợi...",
        "current_step": "download",
        "queue_position": 0,
        "video_info": {},
        "logs": [],
        "result": None,
        "error": None,
        "created_at": time.time(),
    }

    queue_pos = _enqueue_job(
        job_id,
        _run_job_in_background,
        job_id,
        req.url,
        req.tts_voice,
        req.bgm_mode,
        req.burn_subtitles,
        req.upload_youtube,
        req.upload_facebook,
    )

    return JSONResponse({
        "job_id": job_id,
        "status": "queued" if queue_pos > 0 else "started",
        "queue_position": queue_pos,
        "mode": "dub",
    })


@app.post("/api/upload-translate")
async def upload_and_translate(
    file: UploadFile = File(...),
    tts_voice: Optional[str] = Form(None),
    bgm_mode: Optional[str] = Form("duck"),
    burn_subtitles: bool = Form(False),
    upload_youtube: bool = Form(False),
    upload_facebook: bool = Form(False),
):
    """Handle direct video file upload and enqueue pipeline (sequential queue)."""
    allowed_exts = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".ts", ".m4v"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed_exts:
        raise HTTPException(status_code=400, detail=f"Invalid file extension: {ext}")
    import hashlib
    base_id = hashlib.md5(file.filename.encode('utf-8')).hexdigest()[:8]
    job_id = base_id
    if (
        job_id in JOB_STORE
        or job_id in SUB_JOB_STORE
        or (DOWNLOAD_DIR / job_id).exists()
        or (OUTPUT_BASE_DIR / job_id).exists()
    ):
        job_id = f"{base_id}_{uuid.uuid4().hex[:4]}"

    job_dir = DOWNLOAD_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    video_path = job_dir / f"original_video{ext}"

    # Save the uploaded file
    try:
        with open(video_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not save file: {e}")
    finally:
        file.file.close()

    JOB_STORE[job_id] = {
        "id": job_id,
        "url": file.filename,
        "mode": "dub",
        "status": "queued",
        "progress": 0,
        "step": "Đã tải lên — đang đưa vào hàng đợi...",
        "current_step": "download",
        "queue_position": 0,
        "video_path": str(video_path),
        "video_info": {"title": file.filename},
        "logs": [],
        "result": None,
        "error": None,
        "created_at": time.time(),
    }

    queue_pos = _enqueue_job(
        job_id,
        _run_local_file_job,
        job_id,
        video_path,
        tts_voice,
        bgm_mode,
        burn_subtitles,
        upload_youtube,
        upload_facebook,
    )

    return {
        "job_id": job_id,
        "status": "queued" if queue_pos > 0 else "started",
        "queue_position": queue_pos,
        "mode": "dub",
    }


@app.get("/api/job/{job_id}")
async def get_job_status(job_id: str):
    """Get the current status of a job (checks both dubbing and sub-only)."""
    job = get_job(job_id) or get_sub_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return JSONResponse(_snapshot_job(job))


@app.get("/api/jobs")
async def list_jobs():
    """List all jobs (both dubbing and sub-only)."""
    for j in JOB_STORE.values():
        j.setdefault("mode", "dub")
    for j in SUB_JOB_STORE.values():
        j.setdefault("mode", "sub")

    # Auto-discover completed sub jobs on disk if not in memory
    known_sub_ids = set(SUB_JOB_STORE.keys())
    if OUTPUT_BASE_DIR.exists():
        for d in sorted(OUTPUT_BASE_DIR.glob("sub_*"), key=lambda p: p.stat().st_mtime, reverse=True):
            if d.name in known_sub_ids:
                continue

            tmp_video = d / ".tmp_video_subbed.mp4"
            if tmp_video.is_file():
                SUB_JOB_STORE[d.name] = {
                    "id": d.name,
                    "url": f"Vietsub: {d.name}",
                    "mode": "sub",
                    "status": "processing",
                    "progress": 90,
                    "step": "Đang ghép phụ đề vào video...",
                    "created_at": d.stat().st_mtime,
                    "result": None,
                }
                continue

            sub_video = d / "video_subbed.mp4"
            from src.subtitle_formatter import validate_video
            has_video = sub_video.is_file() and validate_video(sub_video)
            has_sub = (d / "transcript_vi.ass").is_file() or (d / "transcript_vi.srt").is_file()
            if has_video:
                SUB_JOB_STORE[d.name] = {
                    "id": d.name,
                    "url": f"Vietsub: {d.name}",
                    "mode": "sub",
                    "status": "done",
                    "progress": 100,
                    "step": "Complete",
                    "created_at": d.stat().st_mtime,
                    "result": {
                        "job_dir": str(d),
                        "video_subbed": str(sub_video),
                        "srt_vi": str(d / "transcript_vi.srt") if (d / "transcript_vi.srt").is_file() else None,
                        "ass_vi": str(d / "transcript_vi.ass") if (d / "transcript_vi.ass").is_file() else None,
                    }
                }
            elif has_sub:
                SUB_JOB_STORE[d.name] = {
                    "id": d.name,
                    "url": f"Vietsub: {d.name}",
                    "mode": "sub",
                    "status": "processing",
                    "progress": 85,
                    "step": "Chờ ghép phụ đề vào video...",
                    "created_at": d.stat().st_mtime,
                    "result": None,
                }

    # Auto-discover completed dubbing jobs on disk if not in memory
    known_dub_ids = set(JOB_STORE.keys())
    if OUTPUT_BASE_DIR.exists():
        for d in sorted(OUTPUT_BASE_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not d.is_dir() or d.name.startswith("sub_") or d.name in known_dub_ids:
                continue
            dub_video = d / "dubbed_video.mp4"
            if dub_video.is_file():
                title = f"Lồng tiếng: {d.name}"
                meta_file = d / "youtube_metadata.json"
                if meta_file.is_file():
                    try:
                        meta = json.loads(meta_file.read_text(encoding="utf-8"))
                        title = meta.get("title", title)
                    except Exception:
                        pass
                JOB_STORE[d.name] = {
                    "id": d.name,
                    "url": title,
                    "mode": "dub",
                    "status": "done",
                    "progress": 100,
                    "step": "Complete",
                    "created_at": d.stat().st_mtime,
                    "result": {
                        "job_dir": str(d),
                        "video": str(dub_video),
                        "video_with_subs": str(d / "dubbed_video_subbed.mp4") if (d / "dubbed_video_subbed.mp4").is_file() else None,
                        "srt_vi": str(d / "transcript_vi.srt") if (d / "transcript_vi.srt").is_file() else None,
                        "metadata": str(meta_file) if meta_file.is_file() else None,
                    }
                }

    all_jobs = [_snapshot_job(j) for j in list(JOB_STORE.values())] + [_snapshot_job(j) for j in list(SUB_JOB_STORE.values())]
    return JSONResponse(all_jobs)


@app.get("/api/job/{job_id}/stream")
async def stream_job_progress(job_id: str):
    """
    Server-Sent Events (SSE) stream for real-time job progress.
    """
    def _event_generator():
        last_progress = -1
        last_step = ""
        last_status = ""
        last_qpos = -1
        timeout = 0
        while timeout < 28800:  # Max 8 hours (allows waiting in queue + processing)
            job = get_job(job_id)
            if not job:
                yield f"data: {json.dumps({'error': 'Job not found'})}\n\n"
                break

            snap = _snapshot_job(job)
            qpos = snap.get("queue_position", 0)
            if (
                snap.get("progress") != last_progress
                or snap.get("step") != last_step
                or snap.get("status") != last_status
                or qpos != last_qpos
            ):
                last_progress = snap.get("progress")
                last_step = snap.get("step")
                last_status = snap.get("status")
                last_qpos = qpos
                yield f"data: {json.dumps(snap)}\n\n"

            if snap.get("status") in ("done", "error"):
                yield f"data: {json.dumps(snap)}\n\n"
                break

            time.sleep(0.5)
            timeout += 0.5

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/download/{job_id}")
async def download_result(job_id: str, inline: bool = False, with_subs: bool = False):
    """Download or stream the translated video file."""
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] != "done":
        raise HTTPException(status_code=400, detail="Job not complete")

    result = job.get("result") or {}
    # Prefer subtitled version if requested and available
    video_key = "video_with_subs" if (with_subs and result.get("video_with_subs")) else "video"
    raw_video = str(result.get(video_key) or "").strip()
    video_path = Path(raw_video) if raw_video else None

    if not video_path or not video_path.is_file():
        raise HTTPException(status_code=404, detail="Output file not found")

    disposition = "inline" if inline else "attachment"
    return FileResponse(
        path=video_path,
        media_type="video/mp4",
        filename=f"dubbed_{job_id}.mp4",
        headers={
            "Content-Disposition": f'{disposition}; filename="dubbed_{job_id}.mp4"',
            "Accept-Ranges": "bytes",
        },
    )


@app.get("/api/download/{job_id}/srt")
async def download_srt(job_id: str):
    """Download the Vietnamese SRT subtitle file."""
    raise HTTPException(
        status_code=403,
        detail="Tải file SRT đã bị vô hiệu hóa. Hệ thống chỉ xuất video MP4 đã gắn sẵn phụ đề.",
    )


@app.get("/api/job/{job_id}/metadata")
async def get_job_metadata(job_id: str):
    """Get generated YouTube metadata for a completed job."""
    job = get_job(job_id)
    if not job or job["status"] != "done":
        raise HTTPException(status_code=404, detail="Job not found or not complete")

    result = job.get("result") or {}
    meta_path = Path(result.get("metadata", ""))

    if not meta_path.exists():
        raise HTTPException(status_code=404, detail="Metadata file not found")

    import json as _json
    return JSONResponse(_json.loads(meta_path.read_text(encoding="utf-8")))


def _force_rmtree(path: Path):
    """Safely remove a directory tree, resolving read-only attributes and file locks on Windows."""
    if not path.exists():
        return
    import gc
    import os
    import stat
    import shutil
    gc.collect()

    def _handle_remove_readonly(func, p, exc_info):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except Exception:
            pass

    try:
        shutil.rmtree(path, onerror=_handle_remove_readonly)
    except Exception:
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


def _force_unlink(path: Path):
    """Safely remove a single file, clearing read-only flags on Windows."""
    if not path.exists():
        return
    import gc
    import os
    import stat
    gc.collect()
    try:
        os.chmod(path, stat.S_IWRITE)
        path.unlink(missing_ok=True)
    except Exception:
        pass


def _delete_job_data(job_id: str, job_dict: Optional[dict] = None):
    """Clean up job data from memory and delete all associated input, output, and scratch files/folders on disk."""
    import gc
    gc.collect()

    # 1. Remove from in-memory stores
    JOB_STORE.pop(job_id, None)
    SUB_JOB_STORE.pop(job_id, None)

    # 2. Collect candidate directories and files to delete
    dirs_to_delete = set()
    files_to_delete = set()

    # Output dir: OUTPUT_BASE_DIR / job_id (Video kết quả, srt, json, wav...)
    dirs_to_delete.add(OUTPUT_BASE_DIR / job_id)

    # If job has result with custom job_dir
    if job_dict:
        if isinstance(job_dict.get("result"), dict):
            res_dir = job_dict["result"].get("job_dir")
            if res_dir:
                dirs_to_delete.add(Path(res_dir))
        # Direct original video path if saved in job_dict
        if job_dict.get("video_path"):
            files_to_delete.add(Path(job_dict["video_path"]))

    # Downloads dir: DOWNLOAD_DIR / job_id (Video gốc đã tải lên / tải về)
    dirs_to_delete.add(DOWNLOAD_DIR / job_id)

    # Downloads files matching job_id (e.g. downloads/{job_id}.mp4, downloads/{job_id}*)
    if DOWNLOAD_DIR.exists():
        for f in DOWNLOAD_DIR.glob(f"*{job_id}*"):
            if f.is_file():
                files_to_delete.add(f)
            elif f.is_dir():
                dirs_to_delete.add(f)

    # Scratch files/dirs matching job_id (temporary audio splits, demucs...)
    if SCRATCH_DIR.exists():
        for f in SCRATCH_DIR.glob(f"*{job_id}*"):
            if f.is_file():
                files_to_delete.add(f)
            elif f.is_dir():
                dirs_to_delete.add(f)

    # Execute deletion of directories
    for d in dirs_to_delete:
        _force_rmtree(d)

    # Execute deletion of individual files
    for f in files_to_delete:
        _force_unlink(f)


@app.delete("/api/jobs")
async def delete_all_jobs():
    """Remove all non-running jobs from stores/queue and delete their files on disk."""
    with _QUEUE_LOCK:
        running_id = _CURRENT_RUNNING_JOB_ID
        # Cancel & clear all queued items not yet started
        for qid, _, _ in _PENDING_QUEUE:
            _CANCELLED_JOBS.add(qid)
        _PENDING_QUEUE.clear()

    # Keep only the currently executing job in memory if any
    for jid in list(JOB_STORE.keys()):
        if jid != running_id:
            JOB_STORE.pop(jid, None)
    for jid in list(SUB_JOB_STORE.keys()):
        if jid != running_id:
            SUB_JOB_STORE.pop(jid, None)

    deleted_dirs = 0
    # Clean output directories (skip currently running job)
    if OUTPUT_BASE_DIR.exists():
        for item in list(OUTPUT_BASE_DIR.iterdir()):
            if running_id and item.name == running_id:
                continue
            if item.is_dir():
                _force_rmtree(item)
                deleted_dirs += 1
            elif item.is_file():
                _force_unlink(item)

    # Clean download files & directories (skip test files and currently running job)
    if DOWNLOAD_DIR.exists():
        for item in list(DOWNLOAD_DIR.iterdir()):
            if item.name.startswith("test_"):
                continue
            if running_id and (item.name == running_id or item.name.startswith(f"{running_id}.")):
                continue
            if item.is_dir():
                _force_rmtree(item)
            elif item.is_file():
                _force_unlink(item)

    # Clean scratch files & directories (skip currently running job)
    if SCRATCH_DIR.exists():
        for item in list(SCRATCH_DIR.iterdir()):
            if running_id and running_id in item.name:
                continue
            if item.is_dir():
                _force_rmtree(item)
            elif item.is_file():
                _force_unlink(item)

    msg = f"Đã xóa toàn bộ lịch sử và hàng đợi ({deleted_dirs} thư mục đã được dọn dẹp)."
    if running_id:
        msg += f" Giữ lại job đang chạy #{running_id}."
    return JSONResponse({"message": msg})


@app.delete("/api/job/{job_id}")
async def delete_job(job_id: str):
    """Remove a job from the queue/store and delete all its files on disk."""
    with _QUEUE_LOCK:
        if _CURRENT_RUNNING_JOB_ID == job_id:
            raise HTTPException(
                status_code=409,
                detail="Video này đang trong quá trình xử lý, không thể xóa lúc đang chạy.",
            )

    job_info = JOB_STORE.get(job_id) or SUB_JOB_STORE.get(job_id)
    target_out = OUTPUT_BASE_DIR / job_id
    target_dl = DOWNLOAD_DIR / job_id
    has_dl_files = list(DOWNLOAD_DIR.glob(f"{job_id}*")) if DOWNLOAD_DIR.exists() else []

    if not job_info and not target_out.exists() and not target_dl.exists() and not has_dl_files:
        raise HTTPException(status_code=404, detail="Không tìm thấy công việc này.")

    _remove_from_queue(job_id)
    _delete_job_data(job_id, job_info)
    return JSONResponse({"message": f"Đã xóa thành công job #{job_id} và giải phóng dung lượng đĩa."})


@app.get("/api/voices")
async def list_voices():
    """List available Vietnamese TTS voices."""
    try:
        from src.synthesizer_vi import list_available_voices
        voices = list_available_voices()
        return JSONResponse(voices)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    from config import GROQ_API_KEY, GEMINI_API_KEY, VBEE_API_KEY
    active_dub = len([j for j in list(JOB_STORE.values()) if j.get("status") in ("downloading", "processing")])
    active_sub = len([j for j in list(SUB_JOB_STORE.values()) if j.get("status") in ("downloading", "processing")])
    queued_dub = len([j for j in list(JOB_STORE.values()) if j.get("status") == "queued"])
    queued_sub = len([j for j in list(SUB_JOB_STORE.values()) if j.get("status") == "queued"])
    return JSONResponse({
        "status": "ok",
        "version": "2.0.0",
        "active_jobs": active_dub + active_sub,
        "queued_jobs": queued_dub + queued_sub,
        "total_jobs": len(JOB_STORE) + len(SUB_JOB_STORE),
        "capabilities": {
            "asr": "groq_whisper" if GROQ_API_KEY else "faster_whisper",
            "translation": "gemini" if GEMINI_API_KEY else ("groq" if GROQ_API_KEY else "google_translate"),
            "tts": "vbee" if VBEE_API_KEY else "edge_tts",
        },
    })


# ═══════════════════════════════════════════════════════════════════════════════
# SUB-ONLY PIPELINE ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

def _run_sub_job_in_background(
    job_id: str,
    url: str,
    sub_style: str,
    burn_sub: bool,
    max_chars_per_line: int,
):
    """Run the Sub-Only pipeline in a background thread."""
    logs = []

    def log(msg: str):
        timestamp = time.strftime("%H:%M:%S")
        entry = f"[{timestamp}] {msg}"
        logs.append(entry)
        if job_id in SUB_JOB_STORE:
            SUB_JOB_STORE[job_id]["logs"] = logs[-100:]
        print(entry, flush=True)

    try:
        # STEP 1: Download
        update_sub_job(job_id, status="downloading", progress=2, step="Downloading video...", current_step="download")
        log(f"⬇️  Downloading video: {url}")

        video_info = {}
        try:
            video_info = get_video_info(url)
            update_sub_job(job_id, video_info=video_info)
        except Exception:
            pass

        def dl_progress(pct, speed, eta):
            update_sub_job(
                job_id,
                progress=max(2, min(4, int(pct * 0.04))),
                step=f"Downloading... {pct:.0f}% ({speed})",
            )

        video_path = download_video(url, job_id, progress_callback=dl_progress)
        log(f"   ✓ Downloaded: {video_path.name}")

        # STEP 2–6: Run Sub-Only pipeline
        result = run_pipeline_sub(
            job_id=job_id,
            video_path=video_path,
            sub_style=sub_style,
            burn_sub=burn_sub,
            max_chars_per_line=max_chars_per_line,
            video_title=video_info.get("title"),
            log=log,
        )

        update_sub_job(
            job_id,
            status="done",
            progress=100,
            step="✅ VIETSUB COMPLETE",
            current_step="done",
            result=result,
        )

    except Exception as e:
        log(f"❌ Pipeline error: {e}")
        import traceback
        log(traceback.format_exc())
        update_sub_job(job_id, status="error", step=f"Error: {str(e)}", error=str(e))


def _run_sub_local_file_job(
    job_id: str,
    video_path: Path,
    sub_style: str,
    burn_sub: bool,
    max_chars_per_line: int,
):
    """Run Sub-Only pipeline on a locally uploaded file."""
    logs = []

    def log(msg: str):
        timestamp = time.strftime("%H:%M:%S")
        entry = f"[{timestamp}] {msg}"
        logs.append(entry)
        if job_id in SUB_JOB_STORE:
            SUB_JOB_STORE[job_id]["logs"] = logs[-100:]
        print(entry, flush=True)

    try:
        update_sub_job(job_id, status="processing", progress=5, step="File received — starting pipeline", current_step="extract_audio")
        log(f"✅ Local file received: {video_path.name}")

        result = run_pipeline_sub(
            job_id=job_id,
            video_path=video_path,
            sub_style=sub_style,
            burn_sub=burn_sub,
            max_chars_per_line=max_chars_per_line,
            video_title=video_path.name,
            log=log,
        )

        update_sub_job(
            job_id,
            status="done",
            progress=100,
            step="✅ VIETSUB COMPLETE",
            current_step="done",
            result=result,
        )

    except Exception as e:
        log(f"❌ Pipeline error: {e}")
        import traceback
        log(traceback.format_exc())
        update_sub_job(job_id, status="error", step=f"Error: {str(e)}", error=str(e))


@app.post("/api/subtitle")
async def start_subtitle_job(req: SubtitleRequest):
    """Start or queue the Sub-Only pipeline from URL (sequential queue)."""
    import hashlib
    job_id = "sub_" + hashlib.md5(req.url.encode("utf-8")).hexdigest()[:8]

    existing = JOB_STORE.get(job_id) or SUB_JOB_STORE.get(job_id)
    if existing and existing.get("status") in ("queued", "pending", "downloading", "processing"):
        raise HTTPException(
            status_code=409,
            detail="Video này đang tạo Vietsub hoặc đang chờ trong hàng đợi.",
        )

    SUB_JOB_STORE[job_id] = {
        "id": job_id,
        "url": req.url,
        "mode": "sub",
        "status": "queued",
        "progress": 0,
        "step": "Đang đưa vào hàng đợi...",
        "current_step": "download",
        "queue_position": 0,
        "video_info": {},
        "logs": [],
        "result": None,
        "error": None,
        "created_at": time.time(),
    }

    queue_pos = _enqueue_job(
        job_id,
        _run_sub_job_in_background,
        job_id,
        req.url,
        req.sub_style,
        req.burn_sub,
        req.max_chars_per_line,
    )

    return JSONResponse({
        "job_id": job_id,
        "status": "queued" if queue_pos > 0 else "started",
        "queue_position": queue_pos,
        "mode": "sub",
    })


@app.post("/api/upload-subtitle")
async def upload_and_subtitle(
    file: UploadFile = File(...),
    sub_style: str = Form("clean_white"),
    burn_sub: str = Form("true"),
    max_chars_per_line: int = Form(42),
):
    """Handle direct file upload + Sub-Only pipeline (sequential queue)."""
    allowed_exts = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".ts", ".m4v"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed_exts:
        raise HTTPException(status_code=400, detail=f"Invalid file extension: {ext}")

    import hashlib
    base_id = "sub_" + hashlib.md5(file.filename.encode("utf-8")).hexdigest()[:8]
    job_id = base_id
    if (
        job_id in JOB_STORE
        or job_id in SUB_JOB_STORE
        or (DOWNLOAD_DIR / job_id).exists()
        or (OUTPUT_BASE_DIR / job_id).exists()
    ):
        job_id = f"{base_id}_{uuid.uuid4().hex[:4]}"

    job_dir = DOWNLOAD_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    video_path = job_dir / f"original_video{ext}"

    try:
        with open(video_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not save file: {e}")
    finally:
        file.file.close()

    is_burn_sub = str(burn_sub).strip().lower() in ("true", "1", "yes")

    SUB_JOB_STORE[job_id] = {
        "id": job_id,
        "url": file.filename,
        "mode": "sub",
        "status": "queued",
        "progress": 0,
        "step": "Đã tải lên — đang đưa vào hàng đợi...",
        "current_step": "extract_audio",
        "queue_position": 0,
        "video_path": str(video_path),
        "video_info": {"title": file.filename},
        "logs": [],
        "result": None,
        "error": None,
        "created_at": time.time(),
    }

    queue_pos = _enqueue_job(
        job_id,
        _run_sub_local_file_job,
        job_id,
        video_path,
        sub_style,
        is_burn_sub,
        max_chars_per_line,
    )

    return {
        "job_id": job_id,
        "status": "queued" if queue_pos > 0 else "started",
        "queue_position": queue_pos,
        "mode": "sub",
    }


@app.get("/api/sub-job/{job_id}")
async def get_sub_job_status(job_id: str):
    """Get the current status of a Sub-Only job."""
    job = get_sub_job(job_id)
    if job:
        return JSONResponse(_snapshot_job(job))

    from src.subtitle_formatter import validate_video
    job_dir = OUTPUT_BASE_DIR / job_id
    tmp_video = job_dir / ".tmp_video_subbed.mp4"
    if tmp_video.is_file():
        return JSONResponse({
            "id": job_id,
            "mode": "sub",
            "status": "processing",
            "progress": 90,
            "step": "Đang ghép phụ đề Vietsub vào video...",
            "result": None,
        })
    # Check disk directory if server was restarted
    if job_dir.exists():
        sub_video = job_dir / "video_subbed.mp4"
        has_video = sub_video.is_file() and validate_video(sub_video)
        has_sub = (job_dir / "transcript_vi.ass").is_file() or (job_dir / "transcript_vi.srt").is_file()
        if has_video:
            return JSONResponse({
                "id": job_id,
                "mode": "sub",
                "status": "done",
                "progress": 100,
                "step": "Complete",
                "result": {
                    "job_dir": str(job_dir),
                    "video_subbed": str(sub_video),
                    "srt_vi": str(job_dir / "transcript_vi.srt") if (job_dir / "transcript_vi.srt").is_file() else None,
                    "ass_vi": str(job_dir / "transcript_vi.ass") if (job_dir / "transcript_vi.ass").is_file() else None,
                }
            })
        elif has_sub:
            return JSONResponse({
                "id": job_id,
                "mode": "sub",
                "status": "processing",
                "progress": 85,
                "step": "Chờ ghép phụ đề vào video...",
                "result": None,
            })
    raise HTTPException(status_code=404, detail="Sub job not found")


@app.get("/api/sub-jobs")
async def list_sub_jobs():
    """List all Sub-Only jobs."""
    return JSONResponse([_snapshot_job(j) for j in list(SUB_JOB_STORE.values())])


@app.get("/api/sub-job/{job_id}/stream")
async def stream_sub_job_progress(job_id: str):
    """SSE stream for real-time Sub-Only job progress."""
    def _event_generator():
        last_progress = -1
        last_step = ""
        last_status = ""
        last_qpos = -1
        timeout = 0
        while timeout < 28800:  # Max 8 hours (allows waiting in queue + long videos)
            job = get_sub_job(job_id)
            if not job:
                yield f"data: {json.dumps({'error': 'Job not found'})}\n\n"
                break

            snap = _snapshot_job(job)
            qpos = snap.get("queue_position", 0)
            if (
                snap.get("progress") != last_progress
                or snap.get("step") != last_step
                or snap.get("status") != last_status
                or qpos != last_qpos
            ):
                last_progress = snap.get("progress")
                last_step = snap.get("step")
                last_status = snap.get("status")
                last_qpos = qpos
                yield f"data: {json.dumps(snap)}\n\n"

            if snap.get("status") in ("done", "error"):
                yield f"data: {json.dumps(snap)}\n\n"
                break

            time.sleep(0.5)
            timeout += 0.5

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/sub-download/{job_id}")
async def download_sub_result(job_id: str, inline: bool = False):
    """Download or stream the subtitled video file."""
    from src.subtitle_formatter import validate_video

    job = get_sub_job(job_id)
    job_dir = OUTPUT_BASE_DIR / job_id
    result = (job.get("result") or {}) if job else {}
    video_subbed_str = str(result.get("video_subbed") or "").strip()
    video_path = Path(video_subbed_str) if video_subbed_str else None

    if not video_path or not video_path.is_file():
        candidate = job_dir / "video_subbed.mp4"
        if candidate.is_file():
            video_path = candidate
        else:
            raise HTTPException(
                status_code=425,
                detail="Video đang được ghép phụ đề Vietsub, vui lòng đợi trong giây lát!",
            )

    if not video_path or not video_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Video gắn phụ đề MP4 chưa sẵn sàng hoặc đang trong quá trình xuất.",
        )

    # Validate the video file is playable
    if not validate_video(video_path):
        raise HTTPException(
            status_code=422,
            detail="Video bị lỗi (corrupt). Vui lòng chạy lại pipeline để tạo video mới.",
        )

    disposition = "inline" if inline else "attachment"
    return FileResponse(
        path=video_path,
        media_type="video/mp4",
        filename=f"vietsub_{job_id}.mp4",
        headers={
            "Content-Disposition": f'{disposition}; filename="vietsub_{job_id}.mp4"',
            "Accept-Ranges": "bytes",
            "Cache-Control": "public, max-age=3600",
        },
    )


@app.get("/api/sub-download/{job_id}/srt")
async def download_sub_srt(job_id: str):
    """Download the Vietnamese SRT subtitle file."""
    raise HTTPException(
        status_code=403,
        detail="Tải file SRT đã bị vô hiệu hóa. Hệ thống chỉ xuất video MP4 đã gắn sẵn phụ đề.",
    )


@app.get("/api/sub-download/{job_id}/ass")
async def download_sub_ass(job_id: str):
    """Download the styled ASS subtitle file."""
    raise HTTPException(
        status_code=403,
        detail="Tải file ASS đã bị vô hiệu hóa. Hệ thống chỉ xuất video MP4 đã gắn sẵn phụ đề.",
    )


@app.delete("/api/sub-job/{job_id}")
async def delete_sub_job(job_id: str):
    """Remove a sub job and delete its files on disk."""
    return await delete_job(job_id)


# ─── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(">> Starting Auto-Translate-Video v2.0 server...")
    print(f"   UI:  http://localhost:{PORT}")
    print(f"   API: http://localhost:{PORT}/docs")
    uvicorn.run("web_server:app", host=HOST, port=PORT, reload=False)

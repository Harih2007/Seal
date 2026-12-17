"""Local Seal web app API. Run with: python web_server.py"""
import asyncio
import csv
import json
import math
import os
import queue
import re
import shutil
import threading
import time
import uuid
import zipfile
from urllib.parse import urlencode
from urllib.request import Request as UrlRequest, urlopen
from io import BytesIO, StringIO
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from starlette.concurrency import run_in_threadpool
from starlette.applications import Starlette
from starlette.datastructures import UploadFile
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.requests import Request
from ultralytics import YOLO  # Used for the model cache type annotation.
import uvicorn

from fishial_loader import load_fishial_detector
from inference_engine import (resolve_model_path, run_tracking, run_background_check, save_csv,
                             save_deliverable_bundle, track_color)
from species_engine import classify_tracks, load_species_classifier, predict_species_crop
from video_encoding import preferred_video_suffix

APP_DIR = Path(__file__).resolve().parent
WEB_DIR = APP_DIR / "web"
DEFAULT_WEIGHTS = Path(os.environ.get("SEAL_DETECTOR_WEIGHTS", APP_DIR / "weights" / "detector_v26_n3.zip"))
RUNS_DIR = APP_DIR / "exports" / "web_runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

jobs: dict[str, dict] = {}
occurrence_cache: dict[str, tuple[float, dict]] = {}
occurrence_cache_lock = threading.Lock()
jobs_lock = threading.Lock()
model_lock = threading.Lock()
model_cache: dict[str, YOLO] = {}
executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="seal-inference")
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}
video_conversion_lock = threading.Lock()
LIVE_DEMO_VIDEO = Path(os.environ["SEAL_LIVE_DEMO_VIDEO"]) if os.environ.get("SEAL_LIVE_DEMO_VIDEO") else APP_DIR / "web" / "demo_clip.mp4"
live_sessions: dict[str, dict] = {}
live_lock = threading.Lock()
detector_execution_lock = threading.Lock()
review_labels_lock = threading.Lock()


def normalize_run_metrics(metrics: dict, job_id: str, workdir: Path) -> dict:
    """Fill traceability and keep older saved species summaries internally consistent."""
    metrics = dict(metrics or {})
    metrics.setdefault("job_id", job_id)
    metrics_path = workdir / "seal_benchmark.json"
    if not metrics.get("run_started_at"):
        timestamp = metrics_path.stat().st_ctime if metrics_path.exists() else workdir.stat().st_ctime
        metrics["run_started_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(timestamp))
    metrics.setdefault("source_filename", (workdir / "input.mp4").name if (workdir / "input.mp4").is_file() else "Uploaded video")
    classification = metrics.get("species_classification")
    if classification:
        classification = dict(classification)
        decisions = classification.get("track_decisions") or {}
        labelled = [decision for decision in decisions.values()
                    if not decision.get("unlabelled") and decision.get("label") not in {None, "", "Unlabelled fish"}]
        counts = Counter(decision["label"] for decision in labelled)
        classification["species_counts"] = [{"species": name, "track_count": count} for name, count in counts.most_common()]
        classification["species_count"] = len(counts)
        classification["classified_tracks"] = len(decisions)
        classification["labelled_tracks"] = len(labelled)
        classification["unlabelled_tracks"] = len(decisions) - len(labelled)
        detected_tracks = int(metrics.get("unique_track_ids") or classification.get("detected_tracks") or len(decisions))
        classification["detected_tracks"] = detected_tracks
        classification["tracks_without_eligible_crops"] = max(0, detected_tracks - len(decisions))
        min_area = int(classification.get("min_crop_area", 1200))
        min_confidence = float(classification.get("min_confidence", 0.40))
        min_agreement = float(classification.get("min_agreement", 0.60))
        classification["note"] = (
            f"{len(decisions)} of {detected_tracks} detected tracks had eligible crop predictions; "
            f"{classification['tracks_without_eligible_crops']} had no sampled crop at least {min_area:,} pixels in area and received no species prediction. "
            "For each classified track, up to five largest crops from distinct frames are scored and their class probabilities averaged. "
            "Agreement is the fraction of selected crops whose top class matches the averaged winning label. "
            f"{classification['unlabelled_tracks']} tracks with crops were retained as Unlabelled fish because confidence was below {min_confidence:.2f} "
            f"or agreement below {min_agreement:.2f}. These are classifier candidates, not verified identifications."
        )
        metrics["species_classification"] = classification
    return metrics


def cached_model(model_path: Path) -> YOLO:
    key = str(model_path.resolve())
    with model_lock:
        if key not in model_cache:
            model = load_fishial_detector(key)
            # Fold Conv/BatchNorm pairs once when the model is cached. This keeps
            # the same detector weights and predictions while trimming per-frame work.
            try:
                model.model.fuse()
            except (AttributeError, RuntimeError, TypeError):
                pass
            model_cache[key] = model
        return model_cache[key]


def set_job(job_id: str, **values):
    with jobs_lock:
        if job_id in jobs:
            jobs[job_id].update(values)


def process_job(job_id: str, workdir: Path, video_path: Path, confidence: float, enhancement: str, imgsz: int,
                background_path: Path | None = None, species_enabled: bool = False):
    job_started = time.perf_counter()
    try:
        set_job(job_id, state="loading", message="Loading detector…")
        if not DEFAULT_WEIGHTS.exists():
            raise FileNotFoundError("The bundled Fishial detector v26 n3 is missing from weights/detector_v26_n3.zip.")
        model_source = DEFAULT_WEIGHTS
        model_dest = APP_DIR / ".web_models"
        model_dest.mkdir(exist_ok=True)
        try:
            model_path = resolve_model_path(model_source, model_dest)
            model = cached_model(model_path)
        except Exception as exc:
            if isinstance(exc, (ValueError, FileNotFoundError)):
                raise
            raise ValueError("Could not load this checkpoint. Use an Ultralytics YOLO detection model (.pt) or a ZIP containing one.") from exc

        output_path = workdir / f"seal_annotated{preferred_video_suffix()}"
        crop_candidates = defaultdict(list) if species_enabled else None
        with detector_execution_lock:
            rows, fields, metrics = run_tracking(
                model, video_path, output_path, confidence,
                progress_callback=lambda done, total: set_job(job_id, state="processing", progress=done / total if total else 0,
                    processed_frames=done, total_frames=total, message=f"Detecting and tracking · {done:,} / {total or '?'} frames"),
                enhancement=enhancement, imgsz=imgsz,
                preview_callback=lambda frame, done: save_live_preview(job_id, workdir, frame, done),
                render_output=not species_enabled,
                crop_candidates=crop_candidates,
            )
        metrics["annotated_video_extension"] = output_path.suffix.lower()
        with jobs_lock:
            run_metadata = dict(jobs.get(job_id, {}))
        metrics.update({
            "job_id": job_id,
            "run_started_at": run_metadata.get("run_started_at"),
            "source_filename": run_metadata.get("source_filename", "Uploaded video"),
            "confidence_threshold": confidence,
            "frame_enhancement": enhancement,
            "inference_image_size": imgsz,
        })
        metrics["model_file"] = "Fishial detector v26 n3 · detector_v26_n3.zip"
        metrics["model_size_mb"] = round(DEFAULT_WEIGHTS.stat().st_size / (1024 * 1024), 2)
        if species_enabled:
            set_job(job_id, state="classifying", progress=0, processed_frames=0, total_frames=0,
                    message="Classifying sampled crops for each tracked fish…")
            species_output = workdir / f"seal_species_annotated{output_path.suffix}"
            species_started = time.perf_counter()
            metrics["species_classification"] = classify_tracks(
                video_path, rows, species_output,
                progress_callback=lambda done, total: set_job(
                    job_id, progress=done / total if total else 1,
                    processed_frames=done, total_frames=total,
                    message=f"Classifying fish tracks · {done:,} / {total or 0:,} tracks",
                ),
                crop_candidates=crop_candidates,
            )
            # Persist the largest review crop per track so Species review can show the fish.
            try:
                crops_dir = workdir / "species_crops"
                crops_dir.mkdir(exist_ok=True)
                for _track_id, _candidates in (crop_candidates or {}).items():
                    if not _candidates:
                        continue
                    _best = max(_candidates, key=lambda item: item[0])
                    _review = _best[3] if len(_best) > 3 else _best[2]
                    cv2.imwrite(str(crops_dir / f"track_{int(_track_id)}.jpg"),
                                cv2.cvtColor(_review, cv2.COLOR_RGB2BGR),
                                [cv2.IMWRITE_JPEG_QUALITY, 88])
            except Exception:
                pass
            metrics["species_classification_seconds"] = round(time.perf_counter() - species_started, 3)
            metrics["video_encoder"] = metrics["species_classification"].get("video_encoder", "unknown")
            # Re-render the source clip with the same boxes and labels.
            shutil.move(str(species_output), str(output_path))
            fields = fields + ["species_label", "species_score", "species_unlabelled", "species_agreement", "species_top3"]
        csv_path = workdir / "seal_tracks.csv"
        save_csv(rows, fields, csv_path)
        if background_path is not None:
            set_job(job_id, message="Checking detections on the fish-free background clip…")
            with detector_execution_lock:
                metrics["background_video_check"] = run_background_check(model, background_path, confidence, enhancement, imgsz)
        metrics["total_elapsed_seconds"] = round(time.perf_counter() - job_started, 3)
        metrics = normalize_run_metrics(metrics, job_id, workdir)
        metrics_path = workdir / "seal_benchmark.json"
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        artifacts = save_deliverable_bundle(rows, metrics, workdir)
        static_video_dir = WEB_DIR / "result_videos"
        static_video_dir.mkdir(exist_ok=True)
        shutil.copy2(output_path, static_video_dir / f"{job_id}{output_path.suffix.lower()}")
        (WEB_DIR / "latest.json").write_text(json.dumps({"job_id": job_id}), encoding="utf-8")
        set_job(job_id, state="done", progress=1, message="Analysis complete", metrics=metrics,
                video_url=f"/api/jobs/{job_id}/video", csv_url=f"/api/jobs/{job_id}/tracks.csv",
                benchmark_url=f"/api/jobs/{job_id}/benchmark.json",
                bundle_url=f"/api/jobs/{job_id}/bundle.zip",
                species_enabled=species_enabled,
                video_extension=output_path.suffix.lower(),
                mot_url=f"/api/jobs/{job_id}/mot.txt", centroids_url=f"/api/jobs/{job_id}/centroids.csv",
                counts_url=f"/api/jobs/{job_id}/counts.csv", heatmap_url=f"/api/jobs/{job_id}/heatmap.png",
                trajectories_url=f"/api/jobs/{job_id}/trajectories.png")
    except Exception as exc:
        set_job(job_id, state="error", message=str(exc))


async def create_job(request: Request):
    try:
        with live_lock:
            if any(session.get("state") in {"loading", "live"} for session in live_sessions.values()):
                return JSONResponse({"error": "Stop Live Monitoring before starting an uploaded-video analysis."}, status_code=409)
        form = await request.form()
        video = form.get("video")
        model_file = form.get("model")
        background = form.get("background")
        confidence_raw = form.get("confidence", "0.40")
        if not isinstance(video, UploadFile) or not video.filename:
            return JSONResponse({"error": "Choose an underwater video first."}, status_code=400)
        video_ext = Path(video.filename).suffix.lower()
        if video_ext not in VIDEO_EXTENSIONS:
            return JSONResponse({"error": "Video must be MP4, MOV, AVI, or MKV."}, status_code=400)
        if model_file and isinstance(model_file, UploadFile) and model_file.filename:
            return JSONResponse({"error": "This benchmark is locked to the bundled Fishial detector v26 n3 so runs remain comparable."}, status_code=400)
        if background and (not isinstance(background, UploadFile) or not background.filename):
            background = None
        if background and Path(background.filename).suffix.lower() not in VIDEO_EXTENSIONS:
            return JSONResponse({"error": "Fish-free background clip must be MP4, MOV, AVI, or MKV."}, status_code=400)
        confidence = float(confidence_raw)
        if not 0.05 <= confidence <= 0.9:
            return JSONResponse({"error": "Confidence must be between 0.05 and 0.90."}, status_code=400)
        enhancement = str(form.get("enhancement", "original"))
        if enhancement not in {"original", "clahe"}:
            return JSONResponse({"error": "Choose Original frames or CLAHE contrast enhancement."}, status_code=400)
        imgsz = int(form.get("imgsz", "640"))
        if imgsz not in {640, 960, 1280}:
            return JSONResponse({"error": "Inference image size must be 640, 960, or 1280."}, status_code=400)
        species_enabled = str(form.get("species", "false")).lower() in {"1", "true", "yes", "on"}

        job_id = uuid.uuid4().hex
        workdir = RUNS_DIR / job_id
        workdir.mkdir(parents=True, exist_ok=True)
        video_path = workdir / f"input{video_ext}"
        video.file.seek(0)
        with video_path.open("wb") as destination:
            shutil.copyfileobj(video.file, destination, length=1024 * 1024)
        background_path = None
        if background:
            background_path = workdir / f"background{Path(background.filename).suffix.lower()}"
            background.file.seek(0)
            with background_path.open("wb") as destination:
                shutil.copyfileobj(background.file, destination, length=1024 * 1024)
        with jobs_lock:
            jobs[job_id] = {"state": "queued", "progress": 0, "processed_frames": 0, "total_frames": 0,
                            "message": "Queued for analysis", "source_filename": Path(video.filename).name,
                            "run_started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "confidence_threshold": confidence, "frame_enhancement": enhancement,
                            "inference_image_size": imgsz}
        executor.submit(process_job, job_id, workdir, video_path, confidence, enhancement, imgsz, background_path, species_enabled)
        return JSONResponse({"job_id": job_id})
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"error": f"Could not start analysis: {exc}"}, status_code=500)


async def job_status(request: Request):
    job_id = request.path_params["job_id"]
    with jobs_lock:
        job = jobs.get(job_id)
        result = dict(job) if job else None
    if result is None:
        workdir = RUNS_DIR / job_id
        metrics_path = workdir / "seal_benchmark.json"
        video_path = workdir / "seal_annotated.webm"
        legacy_video_path = workdir / "seal_annotated.mp4"
        csv_path = workdir / "seal_tracks.csv"
        if metrics_path.is_file() and csv_path.is_file() and (video_path.is_file() or legacy_video_path.is_file()):
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            result = {"state": "done", "progress": 1, "processed_frames": metrics.get("frames_processed", 0),
                "total_frames": metrics.get("frames_processed", 0), "message": "Analysis complete", "metrics": metrics,
                "video_url": f"/api/jobs/{job_id}/video", "csv_url": f"/api/jobs/{job_id}/tracks.csv",
                "benchmark_url": f"/api/jobs/{job_id}/benchmark.json", "bundle_url": f"/api/jobs/{job_id}/bundle.zip",
                "heatmap_url": f"/api/jobs/{job_id}/heatmap.png", "trajectories_url": f"/api/jobs/{job_id}/trajectories.png",
                "species_enabled": bool(metrics.get("species_classification")),
                "video_extension": metrics.get("annotated_video_extension", ".webm")}
    if result and result.get("metrics"):
        result["metrics"] = normalize_run_metrics(result["metrics"], job_id, RUNS_DIR / job_id)
        result.setdefault("job_id", job_id)
    return JSONResponse(result or {"error": "Analysis session not found. Restart a new analysis."}, status_code=200 if result else 404)


async def latest_job(request: Request):
    completed = sorted((p for p in RUNS_DIR.iterdir() if p.is_dir() and (p / "seal_benchmark.json").is_file()),
                       key=lambda p: (p / "seal_benchmark.json").stat().st_mtime, reverse=True)
    for workdir in completed:
        job_id = workdir.name
        has_video = (workdir / "seal_annotated.webm").is_file() or (workdir / "seal_annotated.mp4").is_file()
        if not has_video or not (workdir / "seal_tracks.csv").is_file():
            continue
        try:
            metrics = normalize_run_metrics(json.loads((workdir / "seal_benchmark.json").read_text(encoding="utf-8")), job_id, workdir)
        except (OSError, json.JSONDecodeError):
            continue
        return JSONResponse({"job_id": job_id, "state": "done", "progress": 1, "metrics": metrics,
            "processed_frames": metrics.get("frames_processed", 0), "total_frames": metrics.get("frames_processed", 0),
            "message": "Restored latest completed analysis", "metrics": metrics,
            "video_url": f"/api/jobs/{job_id}/video", "csv_url": f"/api/jobs/{job_id}/tracks.csv",
            "benchmark_url": f"/api/jobs/{job_id}/benchmark.json", "bundle_url": f"/api/jobs/{job_id}/bundle.zip",
            "heatmap_url": f"/api/jobs/{job_id}/heatmap.png", "trajectories_url": f"/api/jobs/{job_id}/trajectories.png",
            "species_enabled": bool(metrics.get("species_classification")),
            "video_extension": metrics.get("annotated_video_extension", ".webm")})
    return JSONResponse({"error": "No completed video analysis is available yet."}, status_code=404)


def save_live_preview(job_id: str, workdir: Path, frame, frame_number: int):
    preview_path = workdir / "live_preview.jpg"
    if not cv2.imwrite(str(preview_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 82]):
        return
    set_job(job_id, preview_url=f"/api/jobs/{job_id}/preview.jpg", preview_frame=frame_number)


def persist_live_snapshot(session_id: str, session: dict):
    keys = ("state", "video_path", "frame_number", "loop_count", "detection_count", "track_count",
            "processed_frames", "inference_ms", "mean_inference_ms", "processing_fps", "elapsed_seconds",
            "unique_track_ids_this_loop", "source_fps", "frame_width", "frame_height", "hardware",
            "count_history", "centroid_history", "species_enabled", "species_labels", "warning", "error")
    with live_lock:
        snapshot = {key: session.get(key) for key in keys}
    folder = RUNS_DIR / "live" / session_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "live_stats.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")


def run_live_loop(session_id: str, video_path: Path, confidence: float, imgsz: int, species_enabled: bool = False):
    """Loop a local clip through the bundled detector and publish annotated JPEG frames."""
    with live_lock:
        session = live_sessions.get(session_id)
    if session is None:
        return
    cap = None
    try:
        if not DEFAULT_WEIGHTS.exists():
            raise FileNotFoundError("The bundled Fishial detector is missing from weights/detector_v26_n3.zip.")
        model_path = resolve_model_path(DEFAULT_WEIGHTS, APP_DIR / ".web_models")
        model = cached_model(model_path)
        with detector_execution_lock:
            for tracker in getattr(getattr(model, "predictor", None), "trackers", []) or []:
                if hasattr(tracker, "reset"):
                    tracker.reset()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Could not open this clip. Try exporting it as MP4 (H.264).")
        source_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # Target about 20 sampled frames per second; the GPU can usually keep up with
        # 24 fps clips at 640 px, while higher-rate sources are still sampled down.
        stride = max(1, round(source_fps / 20.0))
        frame_idx = 0
        loop_count = 1
        from collections import defaultdict, deque
        trails = defaultdict(lambda: deque(maxlen=40))
        last_seen = {}
        loop_track_ids = set()
        import torch
        use_cuda = torch.cuda.is_available()
        live_device = 0 if use_cuda else "cpu"
        species_model = species_mapping = None
        species_labels = {}
        species_last_classified = {}
        species_queue = queue.Queue(maxsize=4)
        species_worker = None
        if species_enabled:
            # Keep the detector as the only live CUDA workload. The classifier runs
            # off-thread on CPU so it cannot exhaust or poison a small GPU context.
            species_model, species_mapping = load_species_classifier("cpu")

            def classify_live_crops():
                while not session["stop"].is_set() or not species_queue.empty():
                    try:
                        track_id, crop, queued_loop = species_queue.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    try:
                        prediction = predict_species_crop(species_model, species_mapping, crop, "cpu")
                        if prediction is not None and queued_loop == loop_count:
                            species_labels[track_id] = prediction
                    except Exception as exc:
                        with live_lock:
                            session["species_error"] = f"Species label skipped: {exc}"
                    finally:
                        species_queue.task_done()

            species_worker = threading.Thread(target=classify_live_crops,
                                              name=f"seal-species-{session_id[:8]}", daemon=True)
            species_worker.start()
        if use_cuda:
            # Avoid cuDNN benchmarking's extra workspace churn on 4 GB GPUs.
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = True
            device_label = f"GPU · {torch.cuda.get_device_name(0)}"
        else:
            device_label = "CPU"
        with live_lock:
            session.update({"state": "live", "source_fps": round(source_fps, 2), "loop_count": loop_count,
                            "frame_width": source_width, "frame_height": source_height, "hardware": device_label})
        while not session["stop"].is_set():
            ok, frame = cap.read()
            if not ok:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
                    raise ValueError("Could not rewind the clip for its next loop.")
                frame_idx = 0
                loop_count += 1
                trails.clear()
                last_seen.clear()
                loop_track_ids.clear()
                species_labels.clear()
                species_last_classified.clear()
                with detector_execution_lock:
                    for tracker in getattr(getattr(model, "predictor", None), "trackers", []) or []:
                        if hasattr(tracker, "reset"):
                            tracker.reset()
                with live_lock:
                    session["loop_count"] = loop_count
                continue
            current_frame = frame_idx
            frame_idx += 1
            if (current_frame % stride) != 0:
                continue
            inference_started = time.perf_counter()
            try:
                with detector_execution_lock:
                    result = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=confidence,
                                         imgsz=imgsz, device=live_device, verbose=False)[0]
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
                cuda_failed = use_cuda and any(term in detail.lower() for term in
                                               ("cuda", "cudnn", "device-side", "launch failure"))
                if not cuda_failed:
                    raise
                # A CUDA launch failure can leave the current context unusable. Drop
                # the cached GPU model and load a fresh CPU copy, then keep the feed
                # alive. Healthy runs stay on GPU; CPU is only an emergency fallback.
                model_key = str(model_path.resolve())
                with model_lock:
                    model_cache.pop(model_key, None)
                stale_model = model
                model = None
                del stale_model
                import gc
                gc.collect()
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                model = load_fishial_detector(model_path)
                live_device, use_cuda = "cpu", False
                device_label = "CPU fallback · CUDA error"
                trails.clear()
                last_seen.clear()
                loop_track_ids.clear()
                species_labels.clear()
                species_last_classified.clear()
                with live_lock:
                    session.update({"hardware": device_label,
                                    "warning": "CUDA inference failed; the feed continued on CPU. Restart the app to restore GPU inference."})
                with detector_execution_lock:
                    result = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=confidence,
                                         imgsz=imgsz, device="cpu", half=False, verbose=False)[0]
            inference_ms = (time.perf_counter() - inference_started) * 1000.0
            boxes = result.boxes
            detections = []
            xyxy, scores, track_ids = [], [], []
            if boxes is not None and len(boxes):
                xyxy = boxes.xyxy.cpu().tolist()
                scores = boxes.conf.cpu().tolist()
                track_ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(xyxy)
                for box, score, track_id in zip(xyxy, scores, track_ids):
                    track_id = int(track_id) if track_id is not None else None
                    detections.append((box, float(score), track_id))
                    if track_id is not None:
                        loop_track_ids.add(track_id)
                        x1, y1, x2, y2 = box
                        trails[track_id].append((round((x1 + x2) / 2), round((y1 + y2) / 2)))
                        last_seen[track_id] = current_frame
                        # Revisit a track every ~2 seconds to refresh its candidate label;
                        # classifier inference is intentionally decoupled from detector FPS.
                        if (species_enabled and species_model is not None and
                                current_frame - species_last_classified.get(track_id, -10000) >= max(1, int(source_fps * 2))):
                            ix1, iy1 = max(0, int(x1)), max(0, int(y1))
                            ix2, iy2 = min(frame.shape[1], int(x2)), min(frame.shape[0], int(y2))
                            crop = frame[iy1:iy2, ix1:ix2]
                            if crop.size:
                                try:
                                    species_queue.put_nowait((track_id, crop.copy(), loop_count))
                                    species_last_classified[track_id] = current_frame
                                except queue.Full:
                                    pass
            # Release Ultralytics result tensors before painting. Draw directly onto the
            # decoded frame to avoid several full-resolution copies on memory-constrained PCs.
            del boxes, result, xyxy, scores, track_ids
            for track_id, points in trails.items():
                if current_frame - last_seen.get(track_id, current_frame) > 6:
                    continue
                color = track_color(track_id)
                if len(points) > 1:
                    cv2.polylines(frame, [np.asarray(points, dtype=np.int32).reshape((-1, 1, 2))],
                                  False, color, 2, cv2.LINE_AA)
                if points:
                    cv2.circle(frame, points[-1], 4, color, -1, cv2.LINE_AA)
            for box, score, track_id in detections:
                x1, y1, x2, y2 = (int(round(value)) for value in box)
                color = track_color(track_id) if track_id is not None else (0, 220, 180)
                species = species_labels.get(track_id) if track_id is not None else None
                if species:
                    species_name = "Unlabelled fish" if species["unlabelled"] else species["label"]
                    label = f"ID {track_id} · {species_name} {species['score']:.2f}"
                else:
                    label = f"ID {track_id} · {score:.2f}" if track_id is not None else f"Fish · {score:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
                cv2.putText(frame, label, (max(0, x1), max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
            cv2.putText(frame, f"SIMULATED LIVE  |  LOOP {loop_count}  |  FRAME {current_frame + 1}",
                        (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 250, 255), 2, cv2.LINE_AA)
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 76])
            if ok:
                frame_bytes = encoded.tobytes()
                del encoded
                with live_lock:
                    processed_frames = int(session.get("processed_frames", 0)) + 1
                    started = float(session.get("started_monotonic", inference_started))
                    elapsed = max(0.001, time.perf_counter() - started)
                    count_history = session.setdefault("count_history", [])
                    count_history.append({"t": round(elapsed, 2), "detections": len(detections),
                                          "tracks": len({item[2] for item in detections if item[2] is not None})})
                    if len(count_history) > 180:
                        del count_history[:-180]
                    centroid_history = session.setdefault("centroid_history", [])
                    for box, _score, track_id in detections:
                        x1, y1, x2, y2 = box
                        centroid_history.append({"x": round(((x1 + x2) / 2) / max(source_width, 1), 4),
                                                 "y": round(((y1 + y2) / 2) / max(source_height, 1), 4),
                                                 "track_id": track_id, "frame": current_frame + 1,
                                                 "loop": loop_count})
                    if len(centroid_history) > 600:
                        del centroid_history[:-600]
                    inference_total_ms = float(session.get("inference_total_ms", 0.0)) + inference_ms
                    session.update({"frame": frame_bytes, "frame_number": current_frame + 1,
                                    "loop_count": loop_count, "detection_count": len(detections),
                                    "track_count": len({item[2] for item in detections if item[2] is not None}),
                                    "width": source_width, "processed_frames": processed_frames,
                                    "inference_ms": round(inference_ms, 2),
                                    "mean_inference_ms": round(inference_total_ms / processed_frames, 2),
                                    "inference_total_ms": inference_total_ms,
                                    "processing_fps": round(processed_frames / elapsed, 2),
                                    "unique_track_ids_this_loop": len(loop_track_ids),
                                    "species_enabled": species_enabled,
                                    "species_labels": {str(key): value for key, value in species_labels.items()},
                                    "elapsed_seconds": round(elapsed, 1)})
            # Run continuously at the fastest rate the detector and renderer sustain.
            # The source-frame stride above still limits high-fps clips to about 20 FPS.
    except Exception as exc:
        with live_lock:
            session["state"] = "error"
            session["error"] = str(exc)
    finally:
        session["stop"].set()
        if 'species_worker' in locals() and species_worker is not None:
            species_worker.join(timeout=1.0)
        if cap is not None:
            cap.release()
        with live_lock:
            if session.get("state") != "error":
                session["state"] = "stopped"
        persist_live_snapshot(session_id, session)


async def live_demo_info(request: Request):
    return JSONResponse({"available": LIVE_DEMO_VIDEO.is_file(), "filename": LIVE_DEMO_VIDEO.name})


async def active_live(request: Request):
    """Return the current feed so a refreshed Live page can restore its controls."""
    with live_lock:
        active = next(((session_id, session) for session_id, session in reversed(list(live_sessions.items()))
                       if session.get("state") in {"loading", "live"}), None)
        if active is None:
            return JSONResponse({"active": False})
        session_id, session = active
        return JSONResponse({"active": True, "session_id": session_id,
                             "stream_url": f"/api/live/{session_id}/stream",
                             "state": session.get("state")})


async def start_live(request: Request):
    try:
        with live_lock:
            if any(session.get("state") in {"loading", "live", "stopping"} for session in live_sessions.values()):
                return JSONResponse({"error": "A simulated live feed is already running. Stop it before starting another."}, status_code=409)
        with jobs_lock:
            if any(job.get("state") in {"queued", "loading", "processing", "classifying"} for job in jobs.values()):
                return JSONResponse({"error": "Wait for the current video analysis to finish before starting Live Monitoring."}, status_code=409)
        form_data = await request.form()
        uploaded = form_data.get("video")
        confidence = float(form_data.get("confidence", "0.40"))
        imgsz = int(form_data.get("imgsz", "640"))
        species_enabled = str(form_data.get("species", "false")).lower() in {"1", "true", "yes", "on"}
        if not 0.05 <= confidence <= 0.90 or imgsz not in {512, 640, 960, 1280}:
            return JSONResponse({"error": "Invalid confidence or image size."}, status_code=400)
        if isinstance(uploaded, UploadFile) and uploaded.filename:
            ext = Path(uploaded.filename).suffix.lower()
            if ext not in VIDEO_EXTENSIONS:
                return JSONResponse({"error": "Video must be MP4, MOV, AVI, or MKV."}, status_code=400)
            session_id = uuid.uuid4().hex
            session_dir = RUNS_DIR / "live" / session_id
            session_dir.mkdir(parents=True, exist_ok=True)
            video_path = session_dir / f"source{ext}"
            uploaded.file.seek(0)
            with video_path.open("wb") as destination:
                shutil.copyfileobj(uploaded.file, destination, length=1024 * 1024)
        elif LIVE_DEMO_VIDEO.is_file():
            session_id = uuid.uuid4().hex
            video_path = LIVE_DEMO_VIDEO
        else:
            return JSONResponse({"error": "Choose a video clip. The bundled demo clip could not be found."}, status_code=400)
        (RUNS_DIR / "live" / session_id).mkdir(parents=True, exist_ok=True)
        session = {"state": "loading", "stop": threading.Event(), "frame": None, "frame_number": 0,
                   "loop_count": 1, "detection_count": 0, "track_count": 0, "video_path": str(video_path),
                   "run_started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "started_monotonic": time.perf_counter(), "processed_frames": 0, "inference_total_ms": 0.0,
                   "count_history": [], "centroid_history": []}
        with live_lock:
            live_sessions[session_id] = session
        threading.Thread(target=run_live_loop, args=(session_id, video_path, confidence, imgsz, species_enabled),
                         name=f"seal-live-{session_id[:8]}", daemon=True).start()
        return JSONResponse({"session_id": session_id, "stream_url": f"/api/live/{session_id}/stream"})
    except Exception as exc:
        return JSONResponse({"error": f"Could not start simulated live monitoring: {exc}"}, status_code=500)


async def live_status(request: Request):
    session_id = request.path_params["session_id"]
    with live_lock:
        session = live_sessions.get(session_id)
        if not session:
            return JSONResponse({"error": "Live session not found."}, status_code=404)
        keys = ("state", "frame_number", "loop_count", "detection_count", "track_count", "error", "warning",
                "processed_frames", "inference_ms", "mean_inference_ms", "processing_fps", "elapsed_seconds",
                "unique_track_ids_this_loop", "source_fps", "frame_width", "frame_height", "hardware",
                "count_history", "centroid_history", "species_enabled", "species_labels")
        return JSONResponse({key: session.get(key) for key in keys})


async def stop_live(request: Request):
    session_id = request.path_params["session_id"]
    with live_lock:
        session = live_sessions.get(session_id)
        if session:
            if session.get("state") in {"loading", "live"}:
                session["state"] = "stopping"
            session["stop"].set()
    return JSONResponse({"stopping": bool(session)})


async def live_stream(request: Request):
    session_id = request.path_params["session_id"]
    with live_lock:
        session = live_sessions.get(session_id)
    if session is None:
        return JSONResponse({"error": "Live session not found."}, status_code=404)
    async def frames():
        last_frame = None
        while not session["stop"].is_set() and session.get("state") not in {"stopped", "error"}:
            with live_lock:
                frame = session.get("frame")
            if frame and frame != last_frame:
                last_frame = frame
                yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(frame)).encode() + b"\r\n\r\n" + frame + b"\r\n"
            await asyncio.sleep(0.03)
    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


async def result_preview(request: Request):
    return result_file(request, "live_preview.jpg", "image/jpeg")


def result_file(request: Request, filename: str, media_type: str, download_name: str | None = None):
    path = RUNS_DIR / request.path_params["job_id"] / filename
    if not path.is_file():
        return JSONResponse({"error": "This result is not ready."}, status_code=404)
    return FileResponse(path, media_type=media_type, filename=download_name)


def run_export_filename(workdir: Path, job_id: str, kind: str, extension: str) -> str:
    metrics_path = workdir / "seal_benchmark.json"
    started = ""
    if metrics_path.is_file():
        try:
            started = str(json.loads(metrics_path.read_text(encoding="utf-8")).get("run_started_at", ""))
        except (OSError, json.JSONDecodeError):
            pass
    match = re.match(r"(\d{4})-(\d{2})-(\d{2})", started)
    timestamp = metrics_path.stat().st_mtime if metrics_path.exists() else time.time()
    run_date = "".join(match.groups()) if match else time.strftime("%Y%m%d", time.localtime(timestamp))
    safe_kind = re.sub(r"[^a-z0-9_-]+", "_", kind.casefold()).strip("_")
    safe_job_id = re.sub(r"[^a-zA-Z0-9_-]+", "", job_id)
    return f"seal_{safe_kind}_{run_date}_{safe_job_id}{extension}"


async def species_review_crop(request: Request):
    try:
        track_id = int(request.path_params["track_id"])
    except (TypeError, ValueError):
        return JSONResponse({"error": "Invalid track ID."}, status_code=400)
    path = RUNS_DIR / request.path_params["job_id"] / "species_crops" / f"track_{track_id}.jpg"
    if not path.is_file():
        return JSONResponse({"error": "No review crop is available for this track."}, status_code=404)
    return FileResponse(path, media_type="image/jpeg", filename=f"unlabelled_track_{track_id}.jpg")


def review_labels_path(workdir: Path) -> Path:
    return workdir / "species_review_labels.json"


async def species_review_labels(request: Request):
    job_id = request.path_params["job_id"]
    if not re.fullmatch(r"[a-f0-9]{32}", job_id):
        return JSONResponse({"error": "Invalid analysis ID."}, status_code=400)
    workdir = RUNS_DIR / job_id
    if not workdir.is_dir():
        return JSONResponse({"error": "Analysis not found."}, status_code=404)
    labels_file = review_labels_path(workdir)
    if request.method == "GET":
        try:
            payload = json.loads(labels_file.read_text(encoding="utf-8")) if labels_file.is_file() else {"labels": {}}
        except (OSError, json.JSONDecodeError):
            return JSONResponse({"error": "Saved review labels could not be read."}, status_code=500)
        return JSONResponse({"labels": payload.get("labels", {})})

    try:
        body = await request.json()
        track_id = int(body.get("track_id"))
        label_type = str(body.get("label_type", "species"))
        label = str(body.get("label", "")).strip()
    except (ValueError, TypeError, AttributeError):
        return JSONResponse({"error": "Enter a valid track ID and label."}, status_code=400)
    if track_id < 0 or label_type not in {"species", "false_positive"}:
        return JSONResponse({"error": "Choose a valid species label or false-positive review."}, status_code=400)
    if label_type == "false_positive":
        label = "False positive"
    elif not label or len(label) > 100:
        return JSONResponse({"error": "Species label must contain 1–100 characters."}, status_code=400)
    crop_path = workdir / "species_crops" / f"track_{track_id}.jpg"
    if not crop_path.is_file():
        return JSONResponse({"error": "No saved review crop exists for this track."}, status_code=404)

    with review_labels_lock:
        try:
            payload = json.loads(labels_file.read_text(encoding="utf-8")) if labels_file.is_file() else {"labels": {}}
        except (OSError, json.JSONDecodeError):
            payload = {"labels": {}}
        entry = {"track_id": track_id, "label_type": label_type, "label": label,
                 "image": f"species_crops/track_{track_id}.jpg", "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        payload.setdefault("labels", {})[str(track_id)] = entry
        temporary = labels_file.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(labels_file)
    return JSONResponse({"saved": True, "entry": entry})


async def species_review_dataset(request: Request):
    job_id = request.path_params["job_id"]
    if not re.fullmatch(r"[a-f0-9]{32}", job_id):
        return JSONResponse({"error": "Invalid analysis ID."}, status_code=400)
    workdir = RUNS_DIR / job_id
    labels_file = review_labels_path(workdir)
    if not labels_file.is_file():
        return JSONResponse({"error": "No review labels have been saved for this analysis."}, status_code=404)
    try:
        labels = json.loads(labels_file.read_text(encoding="utf-8")).get("labels", {})
        output = BytesIO()
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            manifest = StringIO()
            writer = csv.writer(manifest)
            writer.writerow(["track_id", "label_type", "label", "image", "updated_at"])
            for track_id, entry in sorted(labels.items(), key=lambda item: int(item[0])):
                image_path = workdir / "species_crops" / f"track_{int(track_id)}.jpg"
                if not image_path.is_file():
                    continue
                image_name = f"species_crops/track_{int(track_id)}.jpg"
                writer.writerow([entry.get("track_id", track_id), entry.get("label_type", "species"),
                                 entry.get("label", ""), image_name, entry.get("updated_at", "")])
                archive.write(image_path, image_name)
            archive.writestr("labels.csv", manifest.getvalue())
        return Response(output.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="seal_review_labels_{job_id[:8]}.zip"'})
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        return JSONResponse({"error": f"Could not export review labels: {exc}"}, status_code=500)


def convert_video_to_webm(source: Path, destination: Path):
    """Create a browser-playable VP8 copy for older MP4V outputs."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError("The annotated video could not be opened for browser conversion.")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        capture.release()
        raise ValueError("The annotated video has invalid dimensions.")
    writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"VP80"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError("This OpenCV installation cannot create VP8 WebM video.")
    frames = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            writer.write(frame)
            frames += 1
    finally:
        capture.release()
        writer.release()
    check = cv2.VideoCapture(str(destination))
    ok, _ = check.read()
    check.release()
    if not frames or not ok:
        destination.unlink(missing_ok=True)
        raise RuntimeError("The browser-compatible WebM could not be verified after conversion.")


async def result_video(request: Request):
    job_id = request.path_params["job_id"]
    run_dir = RUNS_DIR / job_id
    webm_path = run_dir / "seal_annotated.webm"
    if webm_path.is_file():
        return result_file(request, "seal_annotated.webm", "video/webm", run_export_filename(run_dir, job_id, "annotated_video", ".webm"))
    mp4_path = run_dir / "seal_annotated.mp4"
    if not mp4_path.is_file():
        return JSONResponse({"error": "No annotated video is available for this run."}, status_code=404)
    try:
        run_metrics = json.loads((run_dir / "seal_benchmark.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        run_metrics = {}
    if run_metrics.get("video_encoder") in {"NVIDIA NVENC H.264", "Windows Media Foundation H.264"}:
        return result_file(request, "seal_annotated.mp4", "video/mp4", run_export_filename(run_dir, job_id, "annotated_video", ".mp4"))
    try:
        with video_conversion_lock:
            if not webm_path.is_file():
                await run_in_threadpool(convert_video_to_webm, mp4_path, webm_path)
    except Exception as exc:
        return JSONResponse({"error": f"Could not prepare browser-playable video: {exc}"}, status_code=500)
    return result_file(request, "seal_annotated.webm", "video/webm", run_export_filename(run_dir, job_id, "annotated_video", ".webm"))


async def result_csv(request: Request):
    job_id = request.path_params["job_id"]
    return result_file(request, "seal_tracks.csv", "text/csv", run_export_filename(RUNS_DIR / job_id, job_id, "tracks", ".csv"))


async def result_benchmark(request: Request):
    job_id = request.path_params["job_id"]
    workdir = RUNS_DIR / job_id
    path = workdir / "seal_benchmark.json"
    if not path.is_file():
        return JSONResponse({"error": "This result is not ready."}, status_code=404)
    try:
        metrics = normalize_run_metrics(json.loads(path.read_text(encoding="utf-8")), job_id, workdir)
    except (OSError, json.JSONDecodeError) as exc:
        return JSONResponse({"error": f"Could not read this benchmark: {exc}"}, status_code=500)
    filename = run_export_filename(workdir, job_id, "benchmark", ".json")
    return JSONResponse(metrics, headers={"Content-Disposition": f'attachment; filename="{filename}"'})


def fetch_obis_occurrences(scientific_name: str, longitude: float, latitude: float, radius_km: float) -> dict:
    """Fetch bounded global points and a radius-filtered local query from OBIS."""
    cache_key = f"{scientific_name.casefold()}|{longitude:.4f}|{latitude:.4f}|{radius_km:g}"
    now = time.time()
    with occurrence_cache_lock:
        cached = occurrence_cache.get(cache_key)
        if cached and now - cached[0] < 900:
            return cached[1]
    headers = {"User-Agent": "Seal-OceanHackathon/1.0", "Accept": "application/json"}
    def query_obis(params):
        query = urlencode(params)
        request = UrlRequest(f"https://api.obis.org/v3/occurrence?{query}", headers=headers)
        with urlopen(request, timeout=12) as response:
            return json.loads(response.read(4_000_000).decode("utf-8"))
    global_data = query_obis({"scientificname": scientific_name, "size": 100})
    # Query the actual entered radius separately so a geographically clustered global sample
    # cannot be mistaken for evidence of local absence.
    dlat = radius_km / 110.574
    dlon = min(180.0, radius_km / (111.32 * max(0.1, abs(math.cos(math.radians(latitude))))))
    west, east = max(-180.0, longitude - dlon), min(180.0, longitude + dlon)
    south, north = max(-90.0, latitude - dlat), min(90.0, latitude + dlat)
    geometry = f"POLYGON (({west} {south}, {east} {south}, {east} {north}, {west} {north}, {west} {south}))"
    local_data = query_obis({"scientificname": scientific_name, "geometry": geometry, "size": 40})
    def parse_points(payload, is_local=False):
        output = []
        results = payload.get("results", []) if isinstance(payload, dict) else []
        for row in results:
            try:
                lon, lat = float(row.get("decimalLongitude")), float(row.get("decimalLatitude"))
            except (TypeError, ValueError):
                continue
            if not (-180 <= lon <= 180 and -90 <= lat <= 90):
                continue
            dataset_id = str(row.get("datasetID") or "")
            output.append({"lon": lon, "lat": lat, "date": str(row.get("eventDate") or "")[:10],
                           "scientific_name": row.get("scientificName") or scientific_name,
                           "dataset": row.get("datasetName") or "OBIS dataset",
                           "dataset_url": f"https://obis.org/dataset/{dataset_id}" if dataset_id and all(char.isalnum() or char in "-_" for char in dataset_id) else "",
                           "is_local": is_local})
        return output
    global_points = parse_points(global_data)
    local_points = parse_points(local_data, True)
    for point in local_points:
        dlat_rad = math.radians(point["lat"] - latitude)
        dlon_rad = math.radians(point["lon"] - longitude)
        value = math.sin(dlat_rad / 2) ** 2 + math.cos(math.radians(latitude)) * math.cos(math.radians(point["lat"])) * math.sin(dlon_rad / 2) ** 2
        point["is_local"] = 6371.0088 * 2 * math.atan2(math.sqrt(value), math.sqrt(1 - value)) <= radius_km
    points = []
    seen_points = {}
    for point in global_points + local_points:
        signature = (round(point["lon"], 5), round(point["lat"], 5), point["date"], point["dataset"])
        if signature in seen_points:
            index = seen_points[signature]
            points[index]["is_local"] = points[index].get("is_local", False) or point.get("is_local", False)
            continue
        seen_points[signature] = len(points)
        points.append(point)
    result = {"total": int(global_data.get("total", 0)),
              "local_window_total": int(local_data.get("total", 0)),
              "local_sample_count": sum(bool(point.get("is_local")) for point in points), "points": points}
    with occurrence_cache_lock:
        occurrence_cache[cache_key] = (now, result)
    return result


async def species_range(request: Request):
    try:
        body = await request.json()
        job_id = str(body.get("job_id", ""))
        if not job_id or Path(job_id).name != job_id or not (RUNS_DIR / job_id / "seal_benchmark.json").is_file():
            return JSONResponse({"error": "The selected analysis run could not be found. Process a video before saving species location context."}, status_code=404)
        lon, lat = float(body.get("longitude")), float(body.get("latitude"))
        radius = float(body.get("radius_km", 100))
        if not (-180 <= lon <= 180 and -90 <= lat <= 90):
            return JSONResponse({"error": "Longitude must be −180 to 180 and latitude −90 to 90."}, status_code=400)
        if radius not in {50, 100, 250, 500}:
            return JSONResponse({"error": "Choose a comparison radius of 50, 100, 250, or 500 km."}, status_code=400)
        names = body.get("species", [])
        if not isinstance(names, list):
            return JSONResponse({"error": "Species must be a list of scientific names."}, status_code=400)
        names = list(dict.fromkeys(str(name).strip()[:120] for name in names if str(name).strip()))
        if not names:
            return JSONResponse({"error": "This run has no labelled species candidates to compare."}, status_code=400)
        async def get_one(name):
            try:
                data = await run_in_threadpool(fetch_obis_occurrences, name, lon, lat, radius)
                return {"species": name, **data}
            except Exception as exc:
                return {"species": name, "error": f"OBIS lookup failed: {exc}", "total": 0, "points": []}
        datasets = await asyncio.gather(*(get_one(name) for name in names))
        payload = {"longitude": lon, "latitude": lat, "radius_km": radius,
                   "source": "OBIS API v3", "species": datasets,
                   "looked_up_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if not any(item.get("points") or item.get("local_window_total") for item in datasets):
            return JSONResponse({"error": "The occurrence lookup returned no usable data, so nothing was added to the report."}, status_code=502)
        (RUNS_DIR / job_id / "species_range.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return JSONResponse(payload)
    except (TypeError, ValueError, json.JSONDecodeError):
        return JSONResponse({"error": "Enter valid camera longitude and latitude."}, status_code=400)


async def result_artifact(request: Request):
    artifacts = {
        "bundle.zip": ("challenge_tracking_bundle.zip", "application/zip"),
        "mot.txt": ("tracks_mot.txt", "text/plain"),
        "centroids.csv": ("relative_positions.csv", "text/csv"),
        "counts.csv": ("fish_count_per_frame.csv", "text/csv"),
        "heatmap.png": ("fish_presence_heatmap.png", "image/png"),
        "trajectories.png": ("trajectories_pixels.png", "image/png"),
    }
    name = request.path_params["artifact"]
    if name not in artifacts:
        return JSONResponse({"error": "Unknown result artifact."}, status_code=404)
    filename, media_type = artifacts[name]
    job_id = request.path_params["job_id"]
    kind = "deliverables" if name == "bundle.zip" else Path(filename).stem
    return result_file(request, filename, media_type, run_export_filename(RUNS_DIR / job_id, job_id, kind, Path(filename).suffix))


def build_report_pdf(title: str, subtitle: str, metric_rows: list[tuple[str, str]],
                     species_rows: list[tuple[str, str]] | None = None,
                     count_points: list[tuple[float, int]] | None = None,
                     heatmap_path: Path | None = None, trajectory_path: Path | None = None,
                     checklist_rows: list[tuple[str, str]] | None = None,
                     caveat: str = "", centroids: list[dict] | None = None,
                     species_range: dict | None = None, selected_range_species: str | None = None) -> bytes:
    """Render a compact, multi-page CHE01 report without slowing inference."""
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    output = BytesIO()
    with PdfPages(output) as pdf:
        if species_range:
            range_species = species_range.get("species") or []
            selected = next((item for item in range_species if item.get("species") == selected_range_species), None)
            selected = selected or next((item for item in range_species if item.get("points")), None)
            fig = plt.figure(figsize=(8.27, 11.69), facecolor="#f5fafb")
            fig.text(.07, .955, "REGIONAL SPECIES OCCURRENCE CONTEXT", color="#0b5873", fontsize=16, weight="bold")
            fig.text(.07, .928, "OBIS records near the submitted camera location and a bounded global point sample", color="#66808e", fontsize=9)
            fig.text(.07, .895, f"Camera: {species_range.get('latitude', '—')}° latitude, {species_range.get('longitude', '—')}° longitude  ·  Comparison radius: {species_range.get('radius_km', '—')} km",
                     color="#153b4d", fontsize=9, weight="bold")
            fig.text(.07, .872, f"Lookup time: {species_range.get('looked_up_at', '—')}  ·  Source: Ocean Biodiversity Information System (OBIS)",
                     color="#718895", fontsize=8)
            if selected:
                fig.text(.07, .825, f"Selected species: {selected.get('species', 'Unknown')}", color="#087fa7", fontsize=12, weight="bold")
                points = selected.get("points") or []
                map_ax = fig.add_axes([.09, .50, .82, .28])
                if points:
                    global_pts = [point for point in points if not point.get("is_local")]
                    local_pts = [point for point in points if point.get("is_local")]
                    if global_pts:
                        map_ax.scatter([p["lon"] for p in global_pts], [p["lat"] for p in global_pts], s=12, alpha=.48, color="#168bab", label="OBIS point sample")
                    if local_pts:
                        map_ax.scatter([p["lon"] for p in local_pts], [p["lat"] for p in local_pts], s=24, alpha=.8, color="#0b9a87", label="Within selected radius")
                    map_ax.scatter([species_range["longitude"]], [species_range["latitude"]], marker="*", s=130, color="#ef7f3c", edgecolor="white", linewidth=.6, label="Camera")
                    map_ax.set_xlim(-180, 180); map_ax.set_ylim(-90, 90)
                    map_ax.set_xticks([-180, -120, -60, 0, 60, 120, 180]); map_ax.set_yticks([-60, -30, 0, 30, 60])
                    map_ax.grid(alpha=.2); map_ax.legend(loc="lower left", fontsize=7, frameon=True)
                else:
                    map_ax.text(.5, .5, "No georeferenced coordinates returned", ha="center", va="center", transform=map_ax.transAxes)
                map_ax.set_title("Occurrence coordinates · sampled points", loc="left", color="#153b4d", fontsize=10)
                map_ax.set_xlabel("Longitude (degrees)"); map_ax.set_ylabel("Latitude (degrees)")
                month_counts = [0] * 12
                for point in points:
                    try:
                        month = int(str(point.get("date", ""))[5:7])
                        if 1 <= month <= 12:
                            month_counts[month - 1] += 1
                    except (TypeError, ValueError):
                        pass
                month_ax = fig.add_axes([.12, .34, .76, .10])
                month_ax.bar(range(1, 13), month_counts, color="#168bab")
                month_ax.set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
                month_ax.set_ylabel("Records"); month_ax.grid(axis="y", alpha=.2)
                month_ax.set_title("Month in returned record sample (all years pooled)", loc="left", color="#153b4d", fontsize=9)
            table_rows = []
            for item in range_species[:12]:
                pts = item.get("points") or []
                local_sample = sum(1 for point in pts if point.get("is_local"))
                table_rows.append([item.get("species", "Unknown"), f"{int(item.get('total', 0)):,}", f"{int(item.get('local_window_total', 0)):,}", str(local_sample)])
            if table_rows:
                table_ax = fig.add_axes([.08, .105, .84, .19]); table_ax.axis("off")
                table = table_ax.table(cellText=table_rows, colLabels=["Candidate species", "OBIS global total", "Regional window", "Local sampled points"],
                                       colWidths=[.45, .18, .18, .19], cellLoc="left", loc="upper left")
                table.auto_set_font_size(False); table.set_fontsize(7.5); table.scale(1, 1.35)
                for (row_index, _col), cell in table.get_celld().items():
                    cell.set_edgecolor("#d8e8ed")
                    if row_index == 0:
                        cell.set_facecolor("#0b5873"); cell.get_text().set_color("white"); cell.get_text().set_weight("bold")
                    else:
                        cell.set_facecolor("#ffffff" if row_index % 2 else "#edf6f8"); cell.get_text().set_color("#153b4d")
            fig.text(.07, .065, "OBIS occurrence records show reported observations, not confirmed native ranges or migration routes. Global points are a bounded API sample; a missing local record does not prove absence. Verify candidates with regional experts before assigning non-native or invasive status.",
                     color="#526e7d", fontsize=7.4, wrap=True)
            pdf.savefig(fig, facecolor=fig.get_facecolor())
            plt.close(fig)

        fig = plt.figure(figsize=(8.27, 11.69), facecolor="#f5fafb")
        fig.text(.07, .93, "SEAL  /  CHE01 ADVANCED REPORT", color="#087fa7", fontsize=10, weight="bold")
        fig.text(.07, .885, title[:90], color="#0b5873", fontsize=21, weight="bold")
        fig.text(.07, .835, subtitle[:160], color="#557180", fontsize=10)
        fig.text(.07, .795, "RUN SUMMARY", color="#087fa7", fontsize=9, weight="bold")
        rows = metric_rows or [("Status", "No metrics available")]
        y = .765
        for index, (label, value) in enumerate(rows[:18]):
            col = index % 2
            if index and col == 0:
                y -= .067
            x = .07 + col * .46
            fig.text(x, y, str(label)[:48], color="#6b828d", fontsize=8)
            fig.text(x, y - .025, str(value)[:58], color="#153b4d", fontsize=11, weight="bold")
        fig.text(.07, .16, f"Species candidates in this run: {len(species_rows or [])}",
                 color="#153b4d", fontsize=10, weight="bold")
        if caveat:
            fig.text(.07, .07, caveat[:220], color="#718895", fontsize=7.5, wrap=True)
        fig.text(.07, .035, "Positions are image-pixel estimates. Model labels are predictions, not verified IDs.",
                 color="#718895", fontsize=7)
        pdf.savefig(fig, facecolor=fig.get_facecolor())
        plt.close(fig)

        if species_rows:
            for page_index in range(0, len(species_rows), 36):
                batch = species_rows[page_index:page_index + 36]
                fig = plt.figure(figsize=(8.27, 11.69), facecolor="#f5fafb")
                fig.text(.07, .95, "SPECIES CANDIDATES BY TRACK", color="#0b5873", fontsize=17, weight="bold")
                fig.text(.07, .925, "Closed-set classifier predictions; unlabelled tracks are flagged for review.", color="#66808e", fontsize=9)
                table_ax = fig.add_axes([.07, .12, .86, .77]); table_ax.axis("off")
                table = table_ax.table(cellText=[[name, count] for name, count in batch],
                                       colLabels=["Candidate species / status", "Track count"],
                                       colWidths=[.76, .24], cellLoc="left", loc="upper left")
                table.auto_set_font_size(False); table.set_fontsize(9); table.scale(1, 1.42)
                for (row_index, _col), cell in table.get_celld().items():
                    cell.set_edgecolor("#d8e8ed")
                    if row_index == 0:
                        cell.set_facecolor("#0b5873"); cell.get_text().set_color("white"); cell.get_text().set_weight("bold")
                    else:
                        cell.set_facecolor("#ffffff" if row_index % 2 else "#edf6f8"); cell.get_text().set_color("#153b4d")
                fig.text(.07, .07, f"Batch {page_index // 36 + 1} · species categories {page_index + 1}–{page_index + len(batch)} of {len(species_rows)}", color="#718895", fontsize=8)
                pdf.savefig(fig, facecolor=fig.get_facecolor())
                plt.close(fig)

        fig = plt.figure(figsize=(8.27, 11.69), facecolor="#f5fafb")
        fig.text(.07, .96, "SPATIO-TEMPORAL OUTPUTS", color="#0b5873", fontsize=17, weight="bold")
        fig.text(.07, .935, "Frame counts, spatial distribution, track paths and CHE01 deliverable status", color="#66808e", fontsize=9)
        ax_count = fig.add_axes([.11, .69, .78, .19])
        if count_points:
            xs, ys = zip(*count_points)
            ax_count.plot(xs, ys, color="#0788ad", linewidth=1.6)
            ax_count.fill_between(xs, ys, color="#0788ad", alpha=.12)
        else:
            ax_count.text(.5, .5, "No frame-count series available", ha="center", va="center", transform=ax_count.transAxes)
        ax_count.set_title("Fish detections over video time", loc="left", color="#153b4d", fontsize=11)
        ax_count.set_xlabel("Time (seconds)"); ax_count.set_ylabel("Detections")
        ax_count.grid(alpha=.18)
        heat_ax = fig.add_axes([.08, .34, .40, .28])
        path_ax = fig.add_axes([.53, .34, .40, .28])
        if heatmap_path and heatmap_path.is_file():
            heat_ax.imshow(plt.imread(heatmap_path)); heat_ax.axis("off")
        elif centroids:
            heat_ax.hist2d([point.get("x", 0) for point in centroids],
                           [point.get("y", 0) for point in centroids], bins=18,
                           range=[[0, 1], [0, 1]], cmap="Blues")
            heat_ax.invert_yaxis(); heat_ax.set_xlim(0, 1); heat_ax.set_ylim(1, 0)
            heat_ax.set_xlabel("Normalized frame x"); heat_ax.set_ylabel("Normalized frame y")
        else:
            heat_ax.text(.5, .5, "Not available for this feed", ha="center", va="center", transform=heat_ax.transAxes)
            heat_ax.set_xticks([]); heat_ax.set_yticks([])
        if not (heatmap_path and heatmap_path.is_file()):
            heat_ax.set_title("Fish presence heatmap", loc="left", color="#153b4d", fontsize=10)
        if trajectory_path and trajectory_path.is_file():
            path_ax.imshow(plt.imread(trajectory_path)); path_ax.axis("off")
        elif centroids:
            groups = defaultdict(list)
            for point in centroids:
                if point.get("track_id") is not None:
                    groups[(point.get("loop", 1), point["track_id"])].append(point)
            for points in list(groups.values())[-24:]:
                if len(points) > 1:
                    path_ax.plot([point.get("x", 0) for point in points],
                                 [point.get("y", 0) for point in points], linewidth=1)
            path_ax.invert_yaxis(); path_ax.set_xlim(0, 1); path_ax.set_ylim(1, 0)
            path_ax.set_xlabel("Normalized frame x"); path_ax.set_ylabel("Normalized frame y")
        else:
            path_ax.text(.5, .5, "Not available for this feed", ha="center", va="center", transform=path_ax.transAxes)
            path_ax.set_xticks([]); path_ax.set_yticks([])
        if not (trajectory_path and trajectory_path.is_file()):
            path_ax.set_title("Track trajectories", loc="left", color="#153b4d", fontsize=10)
        fig.text(.08, .29, "CHE01 DELIVERABLE STATUS", color="#087fa7", fontsize=9, weight="bold")
        for index, (label, status) in enumerate((checklist_rows or [])[:8]):
            y = .265 - index * .022
            fig.text(.08, y, str(label)[:74], color="#254a5b", fontsize=7.5)
            fig.text(.91, y, str(status)[:30], color="#087fa7", fontsize=7.5, ha="right")
        fig.text(.08, .065, "Accuracy needs labelled validation data. Background detections are a false-positive check, not precision.", color="#526e7d", fontsize=7.5, wrap=True)
        fig.text(.08, .035, "Generated by the local Seal prototype · CHE01 deliverable-oriented summary", color="#718895", fontsize=7.5)
        pdf.savefig(fig, facecolor=fig.get_facecolor())
        plt.close(fig)
    return output.getvalue()


def make_job_report(workdir: Path, selected_range_species: str | None = None) -> bytes:
    metrics = normalize_run_metrics(json.loads((workdir / "seal_benchmark.json").read_text(encoding="utf-8")), workdir.name, workdir)
    species = metrics.get("species_classification") or {}
    bg = metrics.get("background_video_check") or {}
    metrics_rows = [
        ("Input video", metrics.get("source_filename", "Uploaded video")),
        ("Run date / time (UTC)", metrics.get("run_started_at", "Not recorded")),
        ("Job ID", metrics.get("job_id", workdir.name)),
        ("Model", metrics.get("model_file", "Fishial detector")),
        ("Resolution / source rate", f"{metrics.get('resolution', '—')} / {metrics.get('video_fps', '—')} FPS"),
        ("Frames analyzed", f"{metrics.get('frames_processed', 0):,}"),
        ("Processing speed", f"{metrics.get('processing_fps', '—')} FPS"),
        ("Mean inference", f"{metrics.get('mean_inference_ms_per_frame', '—')} ms / frame"),
        ("Total processing time", f"{metrics.get('total_elapsed_seconds', metrics.get('elapsed_seconds', '—'))} s"),
        ("Hardware", metrics.get("hardware", "Not reported")),
        ("Detection rows", f"{metrics.get('detection_rows', 0):,}"),
        ("Mean detections / frame", metrics.get("mean_detections_per_frame", "—")),
        ("Unique track IDs", metrics.get("unique_track_ids", "—")),
        ("Mean detector confidence", metrics.get("mean_confidence", "—")),
        ("Confidence threshold", metrics.get("confidence_threshold", "—")),
        ("Enhancement / image size", f"{metrics.get('frame_enhancement', 'original')} / {metrics.get('inference_image_size', '—')}"),
        ("Precision / Recall / mAP", "Requires labelled validation set"),
        ("Background detections", f"{bg.get('detection_count', 'Not run')}"),
    ]
    decisions = species.get("species_counts") or []
    species_rows = []
    for item in decisions:
        count = int(item.get("track_count", 0))
        species_rows.append((item.get("species", "Unknown"), f"{count} track" if count == 1 else f"{count} tracks"))
    checklist = [
        ("MOT tracking results ZIP", "Included" if (workdir / "challenge_tracking_bundle.zip").exists() else "Unavailable"),
        ("Annotated output video", "Included" if any((workdir / name).is_file() for name in ("seal_annotated.mp4", "seal_annotated.webm")) else "Unavailable"),
        ("Trajectory, heatmap, per-frame counts, relative positions", "Included in ZIP" if (workdir / "challenge_tracking_bundle.zip").exists() else "Unavailable"),
        ("Detection accuracy metrics", "Pending labelled validation"),
        ("Fish-free background video check", "Included" if bg else "Not supplied"),
        ("Source code and README", "See project repository / README"),
        ("5-minute pitch deck", "See project pitch folder"),
        ("Dataset citation in pitch", "Add dataset/source citation"),
    ]
    rows = []
    csv_path = workdir / "seal_tracks.csv"
    if csv_path.is_file():
        with csv_path.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
    fps = float(metrics.get("video_fps") or 25.0)
    frame_count = max(1, int(metrics.get("frames_processed") or 1))
    bin_size = max(1, round(fps * 2))
    bins = [0] * max(1, (frame_count + bin_size - 1) // bin_size)
    for row in rows:
        try:
            bins[min(len(bins) - 1, max(0, (int(float(row.get("frame", 1))) - 1) // bin_size))] += 1
        except (TypeError, ValueError):
            pass
    count_points = [(index * bin_size / fps, count) for index, count in enumerate(bins)]
    range_path = workdir / "species_range.json"
    range_data = json.loads(range_path.read_text(encoding="utf-8")) if range_path.is_file() else None
    if range_data and selected_range_species not in {item.get("species") for item in range_data.get("species", [])}:
        selected_range_species = None
    return build_report_pdf("Video analysis report", metrics.get("source_filename", "Uploaded underwater video"),
                            metrics_rows, species_rows, count_points,
                            workdir / "fish_presence_heatmap.png", workdir / "trajectories_pixels.png",
                            checklist, metrics.get("note", ""),
                            species_range=range_data, selected_range_species=selected_range_species)


async def job_report(request: Request):
    job_id = request.path_params["job_id"]
    workdir = RUNS_DIR / job_id
    report_path = workdir / f"seal_report_{job_id}.pdf"
    if not (workdir / "seal_benchmark.json").is_file():
        return JSONResponse({"error": "The report is available after detection and species labelling finish."}, status_code=404)
    try:
        content = await run_in_threadpool(make_job_report, workdir, request.query_params.get("range_species"))
        report_path.write_bytes(content)
        return FileResponse(report_path, media_type="application/pdf", filename=run_export_filename(workdir, job_id, "report", ".pdf"))
    except Exception as exc:
        return JSONResponse({"error": f"Could not create the report PDF: {exc}"}, status_code=500)


async def live_report(request: Request):
    session_id = request.path_params["session_id"]
    with live_lock:
        session = live_sessions.get(session_id)
    folder = RUNS_DIR / "live" / session_id
    if session is None:
        stats_path = folder / "live_stats.json"
        if not stats_path.is_file():
            return JSONResponse({"error": "Live session not found. Start a feed before exporting its report."}, status_code=404)
        snapshot = json.loads(stats_path.read_text(encoding="utf-8"))
    else:
        snapshot = dict(session)
        snapshot["count_history"] = list(session.get("count_history", []))
        snapshot["centroid_history"] = list(session.get("centroid_history", []))
    folder.mkdir(parents=True, exist_ok=True)
    report_path = folder / f"seal_live_report_{session_id}.pdf"
    try:
        points = [(item.get("t", 0), item.get("detections", 0)) for item in snapshot["count_history"]]
        metrics_rows = [
                ("Feed type", "Simulated looped clip"), ("Input video", Path(snapshot.get("video_path", "clip")).name),
                ("Sampled frames processed", f"{snapshot.get('processed_frames', 0):,}"),
                ("Mean inference", f"{snapshot.get('mean_inference_ms', '—')} ms"),
                ("Processing rate", f"{snapshot.get('processing_fps', '—')} FPS"),
                ("Feed elapsed", f"{snapshot.get('elapsed_seconds', '—')} s"),
                ("Hardware", snapshot.get("hardware", "Not reported")),
                ("Current detections / tracks", f"{snapshot.get('detection_count', 0)} / {snapshot.get('track_count', 0)}"),
                ("Clip loop", str(snapshot.get("loop_count", 0))),
                ("Precision / Recall / mAP", "Requires labelled validation set"),
        ]
        content = await run_in_threadpool(build_report_pdf, "Live monitoring report", "Simulated live feed · not a connected underwater camera",
                                           metrics_rows, [], points, None, None,
                                           [("Live annotated stream", "Simulated clip"),
                                            ("Runtime and spatial samples", "Included in this report"),
                                            ("Detection and tracking summaries", "Included in this report")],
                                           "Track IDs are temporary ByteTrack assignments. Positions are image-pixel estimates.",
                                           snapshot.get("centroid_history", []))
        report_path.write_bytes(content)
        run_date = str(snapshot.get("run_started_at", ""))[:10].replace("-", "") or time.strftime("%Y%m%d", time.gmtime())
        return FileResponse(report_path, media_type="application/pdf", filename=f"seal_live_report_{run_date}_{session_id}.pdf")
    except Exception as exc:
        return JSONResponse({"error": f"Could not create the live report PDF: {exc}"}, status_code=500)


async def health(request: Request):
    return JSONResponse({"ok": True, "default_model_available": DEFAULT_WEIGHTS.exists()})


routes = [
    Route("/api/health", health),
    Route("/api/live/demo", live_demo_info),
    Route("/api/live/active", active_live),
    Route("/api/live/start", start_live, methods=["POST"]),
    Route("/api/live/{session_id}/report.pdf", live_report),
    Route("/api/live/{session_id}/stream", live_stream),
    Route("/api/live/{session_id}/stop", stop_live, methods=["POST"]),
    Route("/api/live/{session_id}", live_status),
    Route("/api/jobs", create_job, methods=["POST"]),
    Route("/api/jobs/{job_id}", job_status),
    Route("/api/latest", latest_job),
    Route("/api/jobs/{job_id}/preview.jpg", result_preview),
    Route("/api/jobs/{job_id}/species-crops/{track_id}", species_review_crop),
    Route("/api/jobs/{job_id}/species-review-labels", species_review_labels, methods=["GET", "POST"]),
    Route("/api/jobs/{job_id}/species-review-dataset.zip", species_review_dataset),
    Route("/api/jobs/{job_id}/video", result_video),
    Route("/api/jobs/{job_id}/tracks.csv", result_csv),
    Route("/api/jobs/{job_id}/benchmark.json", result_benchmark),
    Route("/api/species/range", species_range, methods=["POST"]),
    Route("/api/jobs/{job_id}/report.pdf", job_report),
    Route("/api/jobs/{job_id}/{artifact}", result_artifact),
    Mount("/", app=StaticFiles(directory=WEB_DIR, html=True), name="web"),
]
app = Starlette(debug=False, routes=routes)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("SEAL_PORT", "8502")), log_level="info")

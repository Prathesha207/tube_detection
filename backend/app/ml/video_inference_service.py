"""
video_inference_service.py
==========================
Batch / offline video-file inference for Tube tracing.

How a run works
---------------
    router:  session_id = create_session(...)
             run_seq    = start_run(session_id)
             await process_video_task(session_id, path, name, run_seq)

    process_video_task() (async) hands the whole job to ONE worker thread, so reading
    frames, running the model, writing the annotated mp4 and JPEG-encoding never block
    the FastAPI event loop. Per frame the worker does:

        cv2.VideoCapture() -> cap.read() -> analyzer.infer(annotate=True)  <- the wheel's process_frame:
                                              detect, track, sizes, result, fps AND the drawn picture
                   -> annotated picture (drawn by the wheel for THIS frame) -> VideoWriter (annotated mp4)
                   -> result                      -> history.jsonl (the wheel's dict, one line per processed frame)
                   -> clean frame + result -> one atomic status/frame snapshot
                   -> JPEG -> live stream queue

    Nothing here decides what a frame contains: counts, widths, Bigger/Smaller, fps, frame_total and
    video_fps are the wheel's. Frame skipping is the wheel's ``stride`` setting from config.yaml.

    One video job runs at a time (single worker thread). The model is loaded when a job
    starts and freed when it ends so GPU VRAM is released cleanly.
"""

import asyncio
import base64
import json
import os
import queue
import re
import tempfile
import threading
import time
import uuid
import concurrent.futures
from typing import Any, Dict, Optional, Tuple

import cv2

from app.core.logger import setup_logger
from .tube_analyzer import (
    MODEL_PATH,
    TubeAnalyzer,
    new_stats,
    release_gpu_memory,
    make_analyzer,
    get_shared_analyzer,
    set_shared_analyzer,
    _parse_trace_px,
    get_config_trace_px,
)

logger = setup_logger("tube-video-inference")

_FINISHED_STATES = ("completed", "stopped", "error")
_JPEG_QUALITY = 85
_SAVE_PREVIEW_EVERY_N_FRAMES = 15


# ------------------------------------------------------------------- helpers
def _probe_video_frames(video_path: str, cap_fps: float, cap_total: Optional[int]) -> Tuple[float, int]:
    """Accurately determine real fps and total frames, correcting for container timebase artifacts
    (such as PyAV AVI files written with rate=1000 which cause OpenCV to report 1000fps and 4000+ frames)."""
    is_avi = bool(video_path and str(video_path).lower().endswith(".avi"))
    if not is_avi and cap_fps and 0 < cap_fps < 100 and cap_total and cap_total > 0:
        return cap_fps, cap_total

    try:
        import av
        with av.open(video_path) as c:
            v_stream = c.streams.video[0]
            packet_count = sum(1 for p in c.demux(v_stream) if p.size > 0)
            if packet_count > 0:
                dur = float(v_stream.duration * v_stream.time_base) if (v_stream.duration and v_stream.time_base) else 0.0
                if cap_fps >= 100 or cap_fps <= 0:
                    real_fps = round(packet_count / dur, 2) if dur > 0.5 else 30.0
                else:
                    real_fps = cap_fps
                logger.info(f"[PROBE] Corrected video metrics: fps={real_fps} (was {cap_fps}), total_frames={packet_count} (was {cap_total})")
                return real_fps, packet_count
    except Exception as probe_err:
        logger.debug(f"[PROBE] Frame count probe fallback: {probe_err}")

    fallback_total = cap_total if (cap_total and cap_total > 0) else 1
    fallback_fps = cap_fps if (cap_fps and 0 < cap_fps < 100) else 30.0
    return fallback_fps, fallback_total
def _put_latest(queue: asyncio.Queue, item) -> None:
    """Put item in the queue, dropping the oldest entry when full. Must run on the event loop."""
    if queue.full():
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        queue.put_nowait(item)
    except asyncio.QueueFull:
        pass


def _json_default(obj: Any) -> Any:
    # 1. Converts single NumPy numbers (np.int64, np.float32) -> standard Python int or float
    if hasattr(obj, "item"):
        return obj.item()

    # 2. Converts NumPy arrays (np.ndarray bounding boxes or masks) -> standard Python list [...]
    if hasattr(obj, "tolist"):
        return obj.tolist()

    # 3. Fallback for objects like Path or UUID -> converts to string
    return str(obj)



def _write_bytes(path: str, data: bytes) -> None:
    try:
        with open(path, "wb") as f:
            f.write(data)
    except Exception:
        pass


def _make_session_id(original_filename: Optional[str], existing_sessions: Dict[str, Any]) -> str:
    """Create a readable, URL- and filesystem-safe folder/session name (<clip>_<HH-MM-SS>)."""
    stem = os.path.splitext(os.path.basename(original_filename))[0] if original_filename else "video"
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_-")[:48] or "video"
    stamp = time.strftime("%H-%M-%S")
    candidate = f"{clean}_{stamp}"
    out_dir = _output_base_dir()
    if candidate in existing_sessions or os.path.exists(os.path.join(out_dir, candidate)):
        candidate = f"{candidate}_{uuid.uuid4().hex[:4]}"
    return candidate


def _output_video_name(original_filename: Optional[str], session_id: str) -> str:
    if not original_filename:
        return f"annotated_{session_id}.mp4"
    base = os.path.splitext(os.path.basename(original_filename))[0]
    return f"{base}.mp4" if base.startswith("annotated_") else f"annotated_{base}.mp4"


def _output_base_dir() -> str:
    try:
        from app.core.app_paths import get_ml_output_dir
        return str(get_ml_output_dir())
    except Exception:
        return os.path.join(tempfile.gettempdir(), "vision_monitor_output")


class VideoInferenceService:
    def __init__(self):
        self.sessions: Dict[str, Dict[str, Any]] = {}
        self._sessions_lock = threading.Lock()
        # ONE worker thread = one video job at a time, and the model is only ever used from it.
        self._ml_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-infer")
        self._shared_analyzer: Optional[TubeAnalyzer] = None   # only set via _set_shared_analyzer()

    # ------------------------------------------------------------- analyzer
    def _acquire_analyzer(self) -> Tuple[TubeAnalyzer, bool]:
        """(analyzer, owned). An analyzer injected with _set_shared_analyzer() is reused and never
        freed by us; otherwise a fresh one is created and the job frees it when it ends."""
        if self._shared_analyzer is None:
            # Check the neutral singleton first — avoids circular import with camera service.
            shared = get_shared_analyzer()
            if shared is not None:
                self._shared_analyzer = shared

        if self._shared_analyzer is not None:
            if getattr(self._shared_analyzer, "has_weights_changed", lambda: False)():
                logger.info(f"[HOT-RELOAD] Detected updated weights at {self._shared_analyzer.model_path}. Reloading TubeAnalyzer for video...")
                try:
                    new_analyzer = make_analyzer(model_path=self._shared_analyzer.model_path)
                    self._shared_analyzer = new_analyzer
                    set_shared_analyzer(new_analyzer)
                    logger.info("[HOT-RELOAD] TubeAnalyzer successfully hot-reloaded for video.")
                except Exception as reload_err:
                    logger.error(f"[HOT-RELOAD] Failed to reload model weights for video: {reload_err}", exc_info=True)
            return self._shared_analyzer, False

        logger.info(f"Loading TubeAnalyzer for video job (model={MODEL_PATH})")
        analyzer = make_analyzer()
        self._shared_analyzer = analyzer
        set_shared_analyzer(analyzer)
        return analyzer, False

    # ------------------------------------------------------------- sessions
    def stop_all_sessions(self, exclude_session_id: Optional[str] = None):
        with self._sessions_lock:
            items = [(sid, s) for sid, s in self.sessions.items() if sid != exclude_session_id]
        for _, session in items:
            session["stop_event"].set()
            loop = session.get("loop")
            q = session.get("queue")
            if q is not None:
                if loop is not None and not loop.is_closed():
                    try:
                        loop.call_soon_threadsafe(_put_latest, q, None)
                    except RuntimeError:
                        pass
                else:
                    try:
                        _put_latest(q, None)
                    except RuntimeError:
                        pass

    async def stop_other_sessions(self, exclude_session_id: Optional[str] = None, timeout: float = 3.0):
        with self._sessions_lock:
            other_ids = [sid for sid in self.sessions.keys() if sid != exclude_session_id]
        for sid in other_ids:
            await self.stop_session(sid, timeout=timeout)

    def delete_session(self, session_id: str):
        with self._sessions_lock:
            session = self.sessions.pop(session_id, None)
        if session:
            session["stop_event"].set()
            session["cleanup_on_exit"] = True
            if not session.get("is_task_active", False):
                self._remove_temp_files(session)
            session["analyzer"] = None
            logger.info(f"Released video session {session_id}")

    def cleanup_stale_sessions(self, max_idle_seconds: int = 3600):
        now = time.time()
        with self._sessions_lock:
            stale = [sid for sid, s in self.sessions.items()
                     if s.get("status") in _FINISHED_STATES and now - s.get("last_active", now) > max_idle_seconds]
        for sid in stale:
            logger.info(f"Evicting stale video session {sid}")
            self.delete_session(sid)

    def create_session(self, original_filename: Optional[str] = None, session_id: Optional[str] = None) -> str:
        self.cleanup_stale_sessions()
        if session_id and session_id in self.sessions:
            return session_id
        self.stop_all_sessions()

        session_id = session_id or _make_session_id(original_filename, self.sessions)
        session = {
            "status": "queued",
            "queue": asyncio.Queue(maxsize=2),
            "original_filename": original_filename,
            "analyzer": None,
            "temp_files_to_cleanup": [],
            "created_at": time.time(),
            "last_active": time.time(),
            "stats": new_stats(session_id=session_id, original_filename=original_filename,
                               total_frames=0, progress=0.0),
            "stop_event": threading.Event(),
            "pause_event": threading.Event(),
            "run_seq": 0,
            "temp_file": None,
            "trace_px": get_config_trace_px(),
        }
        with self._sessions_lock:
            self.sessions[session_id] = session
        return session_id

    def get_status(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._sessions_lock:
            session = self.sessions.get(session_id)
            if not session:
                return None
            # Result and JPEG are committed together by the worker. Snapshot both under the
            # same lock so polling can never mix adjacent frames.
            res = dict(session["stats"])
            if isinstance(res.get("frame"), int):
                res.setdefault("frame_index", res["frame"])
            b64 = session.get("last_frame_b64")
            frame_bytes = session.get("last_frame_bytes")
        if b64:
            res["frame"] = b64
        elif frame_bytes:
            b64 = "data:image/jpeg;base64," + base64.b64encode(frame_bytes).decode("ascii")
            res["frame"] = b64
        return res

    # --------------------------------------------------------------- stream
    async def get_stream_generator(self, session_id: str):
        session = self.sessions.get(session_id)
        if not session:
            return

        if session.get("last_frame_bytes"):
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + session["last_frame_bytes"] + b"\r\n"

        queue = session["queue"]
        try:
            while not session["stop_event"].is_set():
                try:
                    frame_bytes = await asyncio.wait_for(queue.get(), timeout=0.35)
                except asyncio.TimeoutError:
                    if session["stop_event"].is_set() or session.get("status") in _FINISHED_STATES:
                        break
                    continue
                if frame_bytes is None:
                    break
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        except asyncio.CancelledError:
            logger.info(f"Stream disconnected for session {session_id}")
        finally:
            logger.debug(f"Stream generator finished for session {session_id}")

    async def stop_session(self, session_id: str, timeout: float = 1.0):
        session = self.sessions.get(session_id)
        if not session:
            return
        session["stop_event"].set()
        if "pause_event" in session:
            session["pause_event"].clear()
        session["status"] = "stopped"
        session["stats"]["status"] = "stopped"
        session["stats"]["detections"] = []
        session["stats"]["tubes"] = []
        session["stats"]["wrapper"] = None
        session["stats"]["traces"] = []
        session["last_frame_bytes"] = None
        session["last_frame_b64"] = None
        _put_latest(session["queue"], None)
        start_wait = time.time()
        while session.get("is_task_active", False) and time.time() - start_wait < timeout:
            await asyncio.sleep(0.01)

    async def clear_session(self, session_id: str, timeout: float = 3.0) -> None:
        """Stop, mark for cleanup, delete temp files once released, and remove session."""
        session = self.sessions.get(session_id)
        if session:
            session["cleanup_on_exit"] = True
            await self.stop_session(session_id, timeout=timeout)
            if not session.get("is_task_active", False):
                self._remove_temp_files(session)
            session["analyzer"] = None
            with self._sessions_lock:
                self.sessions.pop(session_id, None)

    # ---------------------------------------------------------------- files
    def _remove_temp_files(self, session: Dict[str, Any]) -> None:
        for path in list(session.get("temp_files_to_cleanup", [])):
            try:
                if path and os.path.exists(path):
                    os.remove(path)
            except Exception as e:
                logger.warning(f"Could not remove temporary file {path}: {e}")
        session["temp_files_to_cleanup"] = []

    # ----------------------------------------------------------------- runs
    def set_session_trace_px(self, session_id: str, trace_px: Optional[float]) -> Optional[float]:
        """Dynamically update wrapper trace pixel distance for a session and its active analyzer."""
        parsed = _parse_trace_px(trace_px)
        with self._sessions_lock:
            session = self.sessions.get(session_id)
            if session:
                session["trace_px"] = parsed
                analyzer = session.get("analyzer")
                if analyzer and not session.get("is_task_active", False) and hasattr(analyzer, "set_trace_px"):
                    return analyzer.set_trace_px(parsed)
        return parsed

    def start_run(self, session_id: str, trace_px: Optional[float] = None) -> int:
        """Begin a new run of this session: stops the previous run, resets stats, new queue."""
        session = self.sessions[session_id]
        session["run_seq"] = session.get("run_seq", 0) + 1
        if trace_px is not None:
            session["trace_px"] = _parse_trace_px(trace_px)
        elif session.get("trace_px") is None:
            session["trace_px"] = get_config_trace_px()
        session["stop_event"].set()                       # ends the previous run's loop
        if "pause_event" in session:
            session["pause_event"].clear()
        _put_latest(session["queue"], None)               # ends the previous run's stream
        session["queue"] = asyncio.Queue(maxsize=2)
        session["stop_event"] = threading.Event()
        session["pause_event"] = threading.Event()
        session["last_frame_bytes"] = None
        session["last_frame_b64"] = None
        # Preserve user ROI across runs; only clear ROI when user explicitly resets it
        session["status"] = "processing"
        session["stats"].update({
            **new_stats(),
            "status": "processing",
            "total_frames": session["stats"].get("total_frames", 0),
            "progress": 0.0,
            "video_width": session["stats"].get("video_width", 0),
            "video_height": session["stats"].get("video_height", 0),
        })
        return session["run_seq"]

    def pause_session(self, session_id: str) -> bool:
        with self._sessions_lock:
            session = self.sessions.get(session_id)
            if not session or session["stop_event"].is_set() or not session.get("is_task_active", False):
                return False
            session.setdefault("pause_event", threading.Event()).set()
            session["status"] = "paused"
            session["stats"]["status"] = "paused"
            return True

    def resume_session(self, session_id: str) -> bool:
        with self._sessions_lock:
            session = self.sessions.get(session_id)
            if not session or session["stop_event"].is_set() or not session.get("is_task_active", False):
                return False
            if "pause_event" in session:
                session["pause_event"].clear()
            session["status"] = "processing"
            session["stats"]["status"] = "processing"
            return True

    def _is_current_run(self, session_id: str, run_seq: int) -> bool:
        session = self.sessions.get(session_id)
        return bool(session and session.get("run_seq") == run_seq)

    async def process_video_task(self, session_id: str, temp_file_path: str,
                                 original_filename: Optional[str] = None, run_seq: Optional[int] = None):
        session = self.sessions.get(session_id)
        if not session or (run_seq is not None and not self._is_current_run(session_id, run_seq)):
            return
        if run_seq is None:
            run_seq = session.get("run_seq", 0)

        session["temp_file"] = temp_file_path
        if original_filename:
            session["original_filename"] = original_filename
            session["stats"]["original_filename"] = original_filename

        loop = asyncio.get_running_loop()
        session["loop"] = loop
        await loop.run_in_executor(
            self._ml_executor, self._run_video_job,
            session_id, run_seq, temp_file_path, original_filename, loop,
        )

    # ------------------------------------------------- the job (worker thread)
    def _run_video_job(self, session_id: str, run_seq: int, video_path: str,
                       original_filename: Optional[str], loop: asyncio.AbstractEventLoop) -> None:
        session = self.sessions.get(session_id)
        if session is None or not self._is_current_run(session_id, run_seq):
            return
        # Captured now: start_run() replaces these for the NEXT run, and this run must keep
        # using (and finishing) its own.
        stop_event = session["stop_event"]
        pause_event = session.setdefault("pause_event", threading.Event())
        frame_queue = session["queue"]
        stats = session["stats"]

        def set_status(status: str, reasons=None) -> None:
            if not self._is_current_run(session_id, run_seq):
                return                                    # a newer run owns the session now
            session["status"] = status
            stats["status"] = status
            if reasons:
                stats["reasons"] = reasons

        def publish(item) -> None:
            try:
                loop.call_soon_threadsafe(_put_latest, frame_queue, item)
            except RuntimeError:
                pass                                      # event loop already closed

        if stop_event.is_set():
            set_status("stopped")
            return

        session["is_task_active"] = True
        set_status("processing")
        logger.info(f"Starting inference for session {session_id}")

        cap = writer = analyzer = last_stats = None
        owns_analyzer = False
        reached_eof = False
        try:
            analyzer, owns_analyzer = self._acquire_analyzer()   # model load happens here, off the event loop
            analyzer.reset_tracking()
            if hasattr(analyzer, "cfg"):
                analyzer.cfg.history_jsonl = None
            if session.get("roi_points"):
                try:
                    analyzer.set_roi(session["roi_points"], session.get("roi_frame_size"))
                    logger.info(f"Re-applied {len(session['roi_points'])}-point ROI to session {session_id}")
                except Exception as e:
                    logger.warning(f"Failed to re-apply ROI for session {session_id}: {e}")
            if hasattr(analyzer, "set_trace_px"):
                analyzer.set_trace_px(session.get("trace_px"))
            session["analyzer"] = analyzer

            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open video: {video_path}")
            raw_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            raw_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            video_fps, total = _probe_video_frames(video_path, raw_fps, raw_total if raw_total > 0 else None)
            stride = max(int(getattr(analyzer.cfg, "stride", 1) or 1), 1)   # config.yaml (ML team), not a guess from fps
            stats.update(total_frames=max(1, int(total or 0)), video_width=width, video_height=height)
            # Same two values HeadTailAnalyzer.process_video gives the wheel: it then reports
            # frame_total / video_fps / fps itself and draws "FRAME n / total".
            analyzer.set_video_info(total, round(video_fps, 2))

            session_dir = os.path.join(_output_base_dir(), session_id)
            os.makedirs(session_dir, exist_ok=True)
            output_path = os.path.join(session_dir, _output_video_name(
                original_filename or session.get("original_filename"), session_id))
            history_path = os.path.join(session_dir, "history.jsonl")
            session["session_dir"] = session_dir
            session["history_path"] = history_path
            stats["output_dir"] = session_dir
            stats["output_file"] = output_path
            stats["history_file"] = history_path
            # fps / stride: with stride > 1 only every Nth frame is written, same as the wheel's CLI
            writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), video_fps / stride, (width, height))
            if not writer.isOpened():
                logger.warning(f"Session {session_id}: cannot write {output_path}; continuing without annotated video")
                writer = None

            history_f = None
            try:
                history_f = open(history_path, "w", encoding="utf-8")
            except Exception as h_err:
                logger.warning(f"Session {session_id}: cannot open history file {history_path}: {h_err}")

            # Asynchronous video writer thread: only MP4 encoding happens there. The picture was already
            # drawn by the wheel inside analyze_frame, so it always matches that frame's result.
            writer_queue = queue.Queue(maxsize=32)
            writer_thread = None
            if writer is not None:
                def _writer_worker():
                    while not stop_event.is_set():
                        try:
                            item = writer_queue.get(timeout=0.1)
                        except queue.Empty:
                            continue
                        if item is None:
                            writer_queue.task_done()
                            break
                        try:
                            if not stop_event.is_set():
                                writer.write(item)
                        except Exception as w_err:
                            logger.warning(f"Session {session_id}: writer worker error: {w_err}")
                        finally:
                            writer_queue.task_done()

                writer_thread = threading.Thread(target=_writer_worker, daemon=True, name=f"writer-{session_id[:8]}")
                writer_thread.start()

            frame_number = 0
            processed = 0

            while not stop_event.is_set():
                while pause_event.is_set() and not stop_event.is_set():
                    time.sleep(0.05)
                if stop_event.is_set() or not self._is_current_run(session_id, run_seq):
                    break
                ok, frame = cap.read()
                if not self._is_current_run(session_id, run_seq):
                    break
                if not ok or frame is None:
                    reached_eof = True
                    break

                frame_number += 1
                session["last_active"] = time.time()
                stats["total_frames"] = max(stats["total_frames"], frame_number)

                if frame_number % stride:
                    # Skipped by the wheel's stride setting: not analysed, not written, no history line.
                    stats["progress"] = round(frame_number / stats["total_frames"] * 100, 1)
                    continue

                try:
                    current_trace_px = session.get("trace_px")
                    if getattr(getattr(analyzer, "cfg", None), "trace_px", None) != current_trace_px:
                        analyzer.set_trace_px(current_trace_px)
                    last_stats = analyzer.infer(
                        frame, frame_number, annotate=writer is not None, trace_px=current_trace_px
                    )   # <- the ONE ML call
                except Exception as frame_err:
                    raise RuntimeError(f"Inference failed on frame {frame_number}: {frame_err}") from frame_err
                processed += 1

                # Saved video: the wheel's own drawing of THIS frame; never dropped (the queue blocks
                # when the encoder is behind, so the video has every processed frame).
                annotated = analyzer.draw_annotations(frame) if writer is not None else None
                if writer is not None and annotated is not None:
                    if writer_thread is not None and writer_thread.is_alive():
                        while not stop_event.is_set():
                            try:
                                writer_queue.put(annotated, timeout=0.5)
                                break
                            except queue.Full:
                                continue
                    else:
                        writer.write(annotated)

                # history.jsonl = the wheel's result dict, untouched, one line per processed frame
                # (same content the CLI's --history writes), so two runs can be diffed line by line.
                if history_f is not None and last_stats:
                    try:
                        history_f.write(json.dumps(last_stats, default=_json_default) + "\n")
                    except Exception as h_write_err:
                        logger.warning(f"Session {session_id}: history write error on frame {frame_number}: {h_write_err}")

                # Publish the clean source image and its ML geometry together. The frontend
                # keeps its own overlay style while drawing against this exact analyzed frame.
                try:
                    clean_f = analyzer.get_clean_frame(frame)
                    h, w = clean_f.shape[:2]
                    if w > 1280:
                        new_h = int(h * (1280.0 / w))
                        preview_f = cv2.resize(clean_f, (1280, new_h), interpolation=cv2.INTER_AREA)
                    else:
                        preview_f = clean_f
                    encoded, buffer = cv2.imencode(".jpg", preview_f,
                                                   [int(cv2.IMWRITE_JPEG_QUALITY), _JPEG_QUALITY])
                    if encoded:
                        frame_bytes = buffer.tobytes()
                        frame_b64 = "data:image/jpeg;base64," + base64.b64encode(frame_bytes).decode("ascii")
                        # Lock the result and its image as one frame snapshot. get_status() takes
                        # the same lock, so it cannot pair new detections with the prior JPEG.
                        with self._sessions_lock:
                            if self._is_current_run(session_id, run_seq):
                                stats.update({k: v for k, v in last_stats.items() if k != "status"},
                                             frame=frame_number,
                                             frames_processed=processed,
                                             progress=min(100.0, round(frame_number / max(1, stats["total_frames"]) * 100, 1)))
                                session["last_frame_bytes"] = frame_bytes
                                session["last_frame_b64"] = frame_b64
                        if frame_number == 1 or frame_number % _SAVE_PREVIEW_EVERY_N_FRAMES == 0:
                            _write_bytes(os.path.join(session_dir, "last_frame.jpg"), frame_bytes)
                        publish(frame_bytes)
                except Exception as enc_err:
                    logger.warning(f"Session {session_id}: could not encode frame {frame_number}: {enc_err}")

            # Flush and release the background video writer.
            # On natural EOF, drain all queued frames so the saved mp4 is complete.
            # On stop/clear, discard buffered frames immediately so Clear/Stop never stalls.
            if writer_thread is not None:
                try:
                    if stop_event.is_set():
                        while not writer_queue.empty():
                            try:
                                writer_queue.get_nowait()
                                writer_queue.task_done()
                            except queue.Empty:
                                break
                    while writer_thread.is_alive():
                        try:
                            writer_queue.put(None, timeout=0.2)
                            break
                        except queue.Full:
                            if stop_event.is_set():
                                try:
                                    writer_queue.get_nowait()
                                    writer_queue.task_done()
                                except queue.Empty:
                                    pass
                            continue
                    writer_thread.join(timeout=2.0 if stop_event.is_set() else 120.0)
                    if writer_thread.is_alive() and not stop_event.is_set():
                        logger.warning(f"Session {session_id}: video encoder still busy after 120 s; output may be cut short")
                except Exception as flush_err:
                    logger.warning(f"Session {session_id}: writer flush warning: {flush_err}")
                writer_thread = None

            if history_f is not None:
                try:
                    history_f.flush()
                    history_f.close()
                except Exception as h_close_err:
                    logger.warning(f"Session {session_id}: history file close warning: {h_close_err}")
                history_f = None

            # Finalise the output file BEFORE reporting "completed", so a client that sees
            # "completed" can open a fully written mp4.
            cap.release(); cap = None
            if writer is not None:
                writer.release(); writer = None

            if reached_eof:
                logger.info(f"Session {session_id}: reached EOF at frame {frame_number}")
                stats["progress"] = 100.0
                if session.get("last_frame_bytes"):
                    _write_bytes(os.path.join(session_dir, "last_frame.jpg"), session["last_frame_bytes"])
                try:
                    with open(os.path.join(session_dir, "results.json"), "w") as rf:
                        json.dump({**stats, "status": "completed"}, rf, indent=2, default=_json_default)
                except Exception as json_err:
                    logger.warning(f"Could not save results.json: {json_err}")
                set_status("completed")
            elif session.get("status") == "processing":
                set_status("stopped")                         # stopped via stop_all_sessions / delete_session

        except Exception as e:
            logger.error(f"Error in video inference task for session {session_id}: {e}", exc_info=True)
            set_status("error", [str(e)])
        finally:
            if 'history_f' in locals() and history_f is not None:
                try:
                    history_f.close()
                except Exception:
                    pass
            if cap is not None:
                cap.release()
            if 'writer_thread' in locals() and writer_thread is not None and writer_thread.is_alive():
                try:
                    writer_queue.put_nowait(None)
                except Exception:
                    pass
            if writer is not None:
                writer.release()
            if session.get("cleanup_on_exit"):
                self._remove_temp_files(session)
            session["analyzer"] = None
            analyzer = last_stats = None                      # drop our references to the model
            if owns_analyzer:
                release_gpu_memory()
            session["is_task_active"] = False
            if self._is_current_run(session_id, run_seq):
                publish(None)                                 # ends this run's live stream


video_inference_service = VideoInferenceService()


def is_cuda_operational() -> bool:
    from .tube_analyzer import cuda_is_available
    return cuda_is_available()


def set_video_roi(session_id: Optional[str] = None, points: Any = None, frame_size: Optional[Tuple[int, int]] = None) -> None:
    """Hot-swap active video session analyzer in-memory (per-session ROI, no disk persistence)."""
    with video_inference_service._sessions_lock:
        if session_id and session_id in video_inference_service.sessions:
            targets = [video_inference_service.sessions[session_id]]
        else:
            targets = list(video_inference_service.sessions.values())
        for s in targets:
            s["roi_points"] = points or []
            s["roi_frame_size"] = frame_size
            analyzer = s.get("analyzer")
            if isinstance(analyzer, TubeAnalyzer):
                analyzer.set_roi(points, frame_size)


def get_video_roi_state(session_id: str) -> Optional[Tuple[list, Optional[Tuple[int, int]], Optional[int], Optional[int]]]:
    """Return (points, roi_frame_size, video_width, video_height) for an active session."""
    with video_inference_service._sessions_lock:
        vs = video_inference_service.sessions.get(session_id)
        if not vs:
            return None
        stats = vs.get("stats") or {}
        return (
            list(vs.get("roi_points") or []),
            vs.get("roi_frame_size"),
            stats.get("video_width"),
            stats.get("video_height"),
        )


def _set_shared_analyzer(analyzer):
    """Register preloaded shared analyzer so video jobs reuse it without reloading."""
    video_inference_service._shared_analyzer = analyzer
    set_shared_analyzer(analyzer)

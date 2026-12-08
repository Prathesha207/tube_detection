"""
camera_inference_service.py
===========================
Live, real-time per-frame inference (camera feeds, OAK streams, offline replay) for Tube tracing.

Public entry points:
    analyze_camera_frame(frame, session_id)   -> (stats dict, display frame)
    get_camera_session_stats(session_id)      -> last stats dict, or None
    close_camera_session(session_id)          -> reset / release session resources
    evict_idle_camera_sessions()              -> close sessions that stopped sending frames
"""

import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from app.core.logger import setup_logger
from .tube_analyzer import (
    TubeAnalyzer,
    new_stats,
    release_gpu_memory,
    make_analyzer,
    get_shared_analyzer,
    set_shared_analyzer,
    _parse_trace_px,
    get_config_trace_px,
)

logger = setup_logger("tube-camera-inference")

_SESSION_IDLE_TIMEOUT_SEC = 300     # no frame for this long -> session is closed, GPU released
_IDLE_SWEEP_INTERVAL_SEC = 30       # how often the background thread looks for idle sessions

_sessions: Dict[str, Dict[str, Any]] = {}
_sessions_lock = threading.Lock()
_idle_sweeper: Optional[threading.Thread] = None
_shared_camera_analyzer: Optional[TubeAnalyzer] = None
_global_roi_points: list = []
_global_roi_frame_size: Optional[Tuple[int, int]] = None
_global_camera_calib: Optional[Dict[str, Any]] = None

_model_ready_event = threading.Event()

############### Setup & Lifecycle Functions ###############
def _set_camera_analyzer(analyzer: TubeAnalyzer) -> None:
    """Preloaded TubeAnalyzer from backend startup lifespan for instant zero-delay camera inference."""
    global _shared_camera_analyzer, _model_prewarmed, _global_camera_calib, _global_trace_px
    _shared_camera_analyzer = analyzer
    set_shared_analyzer(analyzer)          # keep the neutral singleton in sync
    if _global_camera_calib and hasattr(analyzer, "set_camera_matrix"):
        analyzer.set_camera_matrix(
            _global_camera_calib["matrix"],
            _global_camera_calib["width"],
            _global_camera_calib["height"],
            _global_camera_calib.get("dist_coeffs"),
        )
    if _global_trace_px is not None and hasattr(analyzer, "set_trace_px"):
        analyzer.set_trace_px(_global_trace_px)
    _model_prewarmed = True
    _model_ready_event.set()
    logger.info("Preloaded TubeAnalyzer registered into camera_inference_service — ready for instant inference")


_prewarm_lock = threading.Lock()
_model_prewarmed: bool = False

_global_trace_px: Optional[float] = get_config_trace_px()
_trace_px_overridden: bool = False


def get_effective_trace_px() -> Optional[float]:
    """Return the active camera trace_px (explicit override if set, else config.yaml/35.0)."""
    return _global_trace_px if _trace_px_overridden else get_config_trace_px()


def prewarm_camera_model() -> None:
    """Pre-warm TubeAnalyzer on GPU in the background when camera connects or stream starts."""
    global _shared_camera_analyzer, _model_prewarmed
    if _model_prewarmed and _shared_camera_analyzer is not None:
        return
    with _prewarm_lock:
        if _model_prewarmed and _shared_camera_analyzer is not None:
            return
        try:
            # Re-use an already-loaded analyzer from the neutral singleton (avoids
            # loading the model twice and removes the circular import with video service).
            if _shared_camera_analyzer is None:
                shared = get_shared_analyzer()
                if shared is not None:
                    _shared_camera_analyzer = shared
                    _model_prewarmed = True
                    _model_ready_event.set()

            if _shared_camera_analyzer is None:
                # Quick check (max 0.2 s) in case startup thread is just about to finish
                if _model_ready_event.wait(timeout=0.2) and _shared_camera_analyzer is not None:
                    _model_prewarmed = True
                    return

            if _shared_camera_analyzer is None:
                logger.info("[PREWARM] Preloading TubeAnalyzer for camera in background...")
                analyzer = make_analyzer()
                _shared_camera_analyzer = analyzer
                set_shared_analyzer(analyzer)
            _model_prewarmed = True
            _model_ready_event.set()
            logger.info("[PREWARM] TubeAnalyzer fully pre-warmed on GPU — ready for instant 0.0s camera inference.")
        except Exception as e:
            logger.warning(f"[PREWARM] Background prewarm skipped or failed: {e}")


# ------------------------------------------------------------------ sessions
def _start_idle_sweeper_once() -> None:
    """Background thread that evicts idle sessions."""
    global _idle_sweeper
    if _idle_sweeper is not None and _idle_sweeper.is_alive():
        return

    def _loop():
        while True:
            time.sleep(_IDLE_SWEEP_INTERVAL_SEC)
            try:
                evict_idle_camera_sessions()
            except Exception:
                logger.exception("Idle camera session sweep failed")

    _idle_sweeper = threading.Thread(target=_loop, name="camera-idle-sweeper", daemon=True)
    _idle_sweeper.start()


def _get_or_create_camera_session(session_id: str, model_path: Optional[str] = None) -> Dict[str, Any]:
    existing = _sessions.get(session_id)
    if existing is not None:
        if existing.get("analyzer") is not None or existing.get("load_error") is not None:
            return existing

    with _sessions_lock:
        existing = _sessions.get(session_id)
        if existing is not None:
            if existing.get("analyzer") is not None or existing.get("load_error") is not None:
                return existing

        # Fast path: Ensure preloaded shared analyzer is ready
        global _shared_camera_analyzer, _model_prewarmed
        if _shared_camera_analyzer is None:
            # Check the neutral singleton — avoids circular import with video service
            shared = get_shared_analyzer()
            if shared is not None:
                _shared_camera_analyzer = shared
                _model_prewarmed = True
                _model_ready_event.set()

        if _shared_camera_analyzer is None:
            # Quick check (max 0.2s) in case startup thread is just about to finish setting the analyzer
            if _model_ready_event.wait(timeout=0.2) and _shared_camera_analyzer is not None:
                _model_prewarmed = True

        if _shared_camera_analyzer is None:
            # Synchronously load the model immediately so the session starts quickly
            logger.info("Shared analyzer not preloaded — loading TubeAnalyzer synchronously for instant camera start")
            try:
                analyzer = make_analyzer(model_path=model_path or None)
                _shared_camera_analyzer = analyzer
                set_shared_analyzer(analyzer)
                _model_prewarmed = True
                _model_ready_event.set()
            except Exception as load_err:
                logger.error(f"Failed to load camera analyzer synchronously: {load_err}", exc_info=True)
                raise RuntimeError(f"Failed to initialize AI model for camera: {load_err}")

        if _shared_camera_analyzer is not None:
            if getattr(_shared_camera_analyzer, "has_weights_changed", lambda: False)():
                logger.info(f"[HOT-RELOAD] Detected updated weights at {_shared_camera_analyzer.model_path}. Hot-reloading TubeAnalyzer...")
                try:
                    new_analyzer = make_analyzer(model_path=_shared_camera_analyzer.model_path)
                    _shared_camera_analyzer = new_analyzer
                    set_shared_analyzer(new_analyzer)
                    logger.info("[HOT-RELOAD] TubeAnalyzer successfully hot-reloaded with new model weights.")
                except Exception as reload_err:
                    logger.error(f"[HOT-RELOAD] Failed to hot-reload updated model: {reload_err}", exc_info=True)

        _shared_camera_analyzer.reset_tracking()
        if _global_camera_calib and hasattr(_shared_camera_analyzer, "set_camera_matrix"):
            _shared_camera_analyzer.set_camera_matrix(
                _global_camera_calib["matrix"],
                _global_camera_calib["width"],
                _global_camera_calib["height"],
                _global_camera_calib.get("dist_coeffs"),
            )
        if _global_roi_points:
            try:
                _shared_camera_analyzer.set_roi(_global_roi_points, _global_roi_frame_size)
            except Exception as e:
                logger.warning(f"Stored ROI invalid: {e}")
        current_trace_px = get_effective_trace_px()
        if hasattr(_shared_camera_analyzer, "set_trace_px"):
            _shared_camera_analyzer.set_trace_px(current_trace_px)

        session = {
            "analyzer": _shared_camera_analyzer,
            "frames_processed": 0,
            "last_active": time.time(),
            "inference_lock": threading.Lock(),
            "last_stats": new_stats(session_id=session_id, status="running"),
            "roi_points": list(_global_roi_points),
            "roi_frame_size": _global_roi_frame_size,
            "trace_px": current_trace_px,
            "load_error": None,
        }
        _sessions[session_id] = session
        _start_idle_sweeper_once()
        logger.info(f"Reusing TubeAnalyzer for camera session {session_id} — instantaneous GPU start")
        return session


def close_camera_session(session_id: str) -> None:
    """Free the model and release the GPU claim. Safe to call twice."""
    with _sessions_lock:
        session = _sessions.pop(session_id, None)
    if session is None:
        return

    # Wait for a frame that is mid-inference; new frames will see analyzer=None and stop.
    with session["inference_lock"]:
        analyzer = session.get("analyzer")
        if analyzer is not None and analyzer is not _shared_camera_analyzer:
            release_gpu_memory()
        elif analyzer is _shared_camera_analyzer:
            analyzer.reset_tracking()
        session["analyzer"] = None
    logger.info(f"Released TubeAnalyzer resources for camera session {session_id}")


def evict_idle_camera_sessions(max_idle_seconds: int = _SESSION_IDLE_TIMEOUT_SEC) -> None:
    now = time.time()
    with _sessions_lock:
        idle = [sid for sid, s in _sessions.items() if now - s.get("last_active", now) > max_idle_seconds]
    for sid in idle:
        logger.info(f"Evicting idle camera session {sid}")
        close_camera_session(sid)


def get_camera_session_stats(session_id: str) -> Optional[Dict[str, Any]]:
    session = _sessions.get(session_id)
    return session.get("last_stats") if session else None

############### Inference & Helper Functions ###############
# ----------------------------------------------------------------- inference
def _error_stats(session_id: str, reason: str, frames_processed: int = 0, status: str = "error") -> Dict[str, Any]:
    return {"session_id": session_id, "status": status, "reasons": [reason], "frames_processed": frames_processed}


def analyze_camera_frame(
    frame,
    session_id: str,
    depth_frame: Optional[Any] = None,
    model_path: Optional[str] = None,
    annotate: bool = False,
    frame_seq: Optional[int] = None,
    **kwargs,
) -> Tuple[Dict[str, Any], Any]:
    """Run the model on one camera frame (with optional aligned depth frame)."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return _error_stats(session_id, "Empty frame"), frame

    try:
        session = _get_or_create_camera_session(session_id, model_path)
    except Exception as e:
        logger.warning(f"Could not start camera session {session_id}: {e}")
        return _error_stats(session_id, str(e)), frame

    session["last_active"] = time.time()

    # One frame at a time per session: the analyzer's tracker state is not thread-safe.
    with session["inference_lock"]:
        analyzer = session["analyzer"]
        if session.get("load_error"):
            return _error_stats(session_id, session["load_error"], session["frames_processed"]), frame
        if analyzer is None:        # session was closed while this frame waited for the lock
            return _error_stats(session_id, "Camera session was closed", session["frames_processed"]), frame

        frame_number = frame_seq if frame_seq is not None else (session["frames_processed"] + 1)
        if kwargs.get("trace_px") is not None:
            trace_px = _parse_trace_px(kwargs.get("trace_px"))
        elif "trace_px" in session:
            trace_px = session["trace_px"]
        else:
            trace_px = get_effective_trace_px()
        if getattr(getattr(analyzer, "cfg", None), "trace_px", None) != trace_px and hasattr(analyzer, "set_trace_px"):
            analyzer.set_trace_px(trace_px)
        try:
            stats = analyzer.infer(
                frame, frame_number, annotate=annotate, depth=depth_frame, trace_px=trace_px
            )
            session["frames_processed"] += 1
        except Exception as e:
            logger.error(f"Error in TubeAnalyzer for session {session_id}: {e}", exc_info=True)
            return _error_stats(session_id, str(e), session["frames_processed"]), frame

        display_frame = analyzer.draw_annotations(frame) if annotate else analyzer.get_clean_frame(frame)

    stats.update(
        status="processing",
        session_id=session_id,
        frames_processed=session["frames_processed"],
    )
    session["last_stats"] = stats
    return stats, display_frame


def set_camera_roi(session_id: Optional[str] = None, points: Any = None, frame_size: Optional[Tuple[int, int]] = None) -> None:
    """Hot-swap active camera session analyzer in-memory (per-session ROI, no disk persistence)."""
    global _global_roi_points, _global_roi_frame_size
    if points and len(points) >= 3:
        try:
            from app.utils.roi_utils import roi_from_points
            _ = roi_from_points(points, frame_size)
        except Exception as val_err:
            logger.warning(f"Invalid ROI geometry in set_camera_roi: {val_err}")
            raise

    with _sessions_lock:
        # Save globally so new sessions inherit it
        _global_roi_points = points or []
        _global_roi_frame_size = frame_size
        
        if session_id and session_id in _sessions:
            targets = [_sessions[session_id]]
        elif session_id in ("camera", "live") and "live" in _sessions:
            targets = [_sessions["live"]]
        else:
            targets = list(_sessions.values())
        for s in targets:
            s["roi_points"] = list(_global_roi_points)
            s["roi_frame_size"] = frame_size
            inference_lock = s.get("inference_lock")
            if inference_lock:
                with inference_lock:
                    analyzer = s.get("analyzer")
                    if isinstance(analyzer, TubeAnalyzer):
                        analyzer.set_roi(points, frame_size)
            else:
                analyzer = s.get("analyzer")
                if isinstance(analyzer, TubeAnalyzer):
                    analyzer.set_roi(points, frame_size)


class _OfflineDepthReader:
    """Sequential 16-bit depth reader for paired <name>_depth.mkv files."""

    def __init__(self, depth_path: str):
        import av
        self._container = av.open(depth_path)
        self._stream = self._container.streams.video[0]
        self._iter = self._container.decode(self._stream)

    def read(self):
        try:
            frame = next(self._iter)
            return frame.to_ndarray(format="gray16le")
        except StopIteration:
            return None
        except Exception:
            return None

    def close(self) -> None:
        try:
            self._container.close()
        except Exception:
            pass


def _find_depth_pair(video_path: str) -> Optional[str]:
    p = Path(video_path)
    stem = p.stem
    candidates = [p.with_name(f"{stem}_depth.mkv")]
    for suffix in ("_video", "_rgb"):
        if stem.lower().endswith(suffix):
            candidates.append(p.with_name(f"{stem[:-len(suffix)]}_depth.mkv"))
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def open_offline_depth_reader(video_path: str):
    """Optional paired depth video reader (<name>_depth.mkv) for offline videos."""
    if not video_path:
        return None
    try:
        depth_pair = _find_depth_pair(video_path)
        if depth_pair and os.path.exists(depth_pair):
            return _OfflineDepthReader(depth_pair)
    except Exception as e:
        logger.debug(f"Could not open depth pair for {video_path}: {e}")
    return None


def get_camera_roi_state(session_id: str) -> Optional[Tuple[list, Optional[Tuple[int, int]], Optional[int], Optional[int]]]:
    """Return (points, roi_frame_size, video_width, video_height) for an active session."""
    with _sessions_lock:
        cs = _sessions.get(session_id)
        if not cs:
            return None
        last = cs.get("last_stats") or {}
        return (
            list(cs.get("roi_points") or []),
            cs.get("roi_frame_size"),
            last.get("video_width"),
            last.get("video_height"),
        )


def update_camera_calibration(camera_matrix: Any, calib_width: int, calib_height: int, dist_coeffs: Optional[Any] = None) -> None:
    """Update active camera intrinsics from camera hardware calibration."""
    global _shared_camera_analyzer, _global_camera_calib
    _global_camera_calib = {
        "matrix": camera_matrix,
        "width": calib_width,
        "height": calib_height,
        "dist_coeffs": dist_coeffs,
    }
    if _shared_camera_analyzer is not None and hasattr(_shared_camera_analyzer, "set_camera_matrix"):
        _shared_camera_analyzer.set_camera_matrix(camera_matrix, calib_width, calib_height, dist_coeffs)
    with _sessions_lock:
        for session in _sessions.values():
            analyzer = session.get("analyzer")
            if analyzer and hasattr(analyzer, "set_camera_matrix"):
                analyzer.set_camera_matrix(camera_matrix, calib_width, calib_height, dist_coeffs)


def set_camera_trace_px(session_id: Optional[str] = None, trace_px: Optional[float] = None) -> Optional[float]:
    """Dynamically update wrapper trace pixel distance for live camera sessions."""
    global _global_trace_px, _trace_px_overridden
    # Parsing and validation is owned by _parse_trace_px (single source of truth).
    parsed = _parse_trace_px(trace_px)
    _global_trace_px = parsed
    _trace_px_overridden = True
    with _sessions_lock:
        if session_id and session_id in _sessions:
            targets = [_sessions[session_id]]
        else:
            targets = list(_sessions.values())
    updated_shared = False
    for s in targets:
        s["trace_px"] = parsed
        inference_lock = s.get("inference_lock")
        if inference_lock:
            with inference_lock:
                analyzer = s.get("analyzer")
                if isinstance(analyzer, TubeAnalyzer):
                    analyzer.set_trace_px(parsed)
                    if analyzer is _shared_camera_analyzer:
                        updated_shared = True
        else:
            analyzer = s.get("analyzer")
            if isinstance(analyzer, TubeAnalyzer):
                analyzer.set_trace_px(parsed)
                if analyzer is _shared_camera_analyzer:
                    updated_shared = True
    if not updated_shared and _shared_camera_analyzer is not None and hasattr(_shared_camera_analyzer, "set_trace_px"):
        _shared_camera_analyzer.set_trace_px(parsed)
    return parsed



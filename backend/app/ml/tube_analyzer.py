"""
tube_analyzer.py
================
Thin adapter between the backend services and ``head_tail_analyzer.main.HeadTailAnalyzer``.

THE WHEEL DOES THE ML. This file only adds what the backend needs around it:
    * model cache + hot-reload (weights file changed on disk)
    * CUDA kernel probe / CPU fallback
    * UI polygon ROI resolution scaling & queued swap between frames
    * single shared analyzer registry for startup preload and hot-reload
"""

from __future__ import annotations

import gc
import hashlib
import logging
import os
import warnings
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from app.utils.roi_utils import roi_from_points
from .ml_paths import CONFIG_PATH, MODEL_PATH

try:
    import torch
except Exception:
    torch = None

_CUDA_KERNELS_USABLE: Optional[bool] = None

_REQUIRED_HTA_METHODS = (
    "load_model", "unload_model", "process_frame", "process_frame_annotated",
    "set_trace_px", "set_roi", "set_camera_matrix", "set_calibration", "reset",
)

logger = logging.getLogger("tube-analyzer")

HeadTailAnalyzer = None
AnalyzerError = RuntimeError
parse_trace_px = None
_WHEEL_ERROR = None
WHEEL_INFO: Dict[str, Any] = {}

try:
    import head_tail_analyzer as _hta
    try:
        from head_tail_analyzer import main as _wheel_main
    except Exception:
        import importlib
        _wheel_main = importlib.import_module("head_tail_analyzer.main")

    _HTA_cls = getattr(_wheel_main, "HeadTailAnalyzer", None)
    _missing = [m for m in _REQUIRED_HTA_METHODS if _HTA_cls is None or not hasattr(_HTA_cls, m)]
    if _missing:
        raise ImportError(f"installed head_tail_analyzer.main is missing required API: {_missing}")

    HeadTailAnalyzer = _HTA_cls
    AnalyzerError = getattr(_wheel_main, "AnalyzerError", RuntimeError)
    parse_trace_px = getattr(_wheel_main, "parse_trace_px", None)
    WHEEL_INFO = {
        "source": "wheel",
        "version": getattr(_hta, "__version__", "?"),
        "file": _wheel_main.__file__,
    }
    try:
        wheel_file = Path(_wheel_main.__file__).resolve()
        WHEEL_INFO["module_mtime"] = wheel_file.stat().st_mtime
        WHEEL_INFO["module_sha256"] = hashlib.sha256(wheel_file.read_bytes()).hexdigest()
    except OSError:
        WHEEL_INFO["module_mtime"] = None
        WHEEL_INFO["module_sha256"] = None
except Exception as e:
    _WHEEL_ERROR = e
    import sys
    import traceback
    if getattr(sys, "frozen", False):
        traceback.print_exc()

if HeadTailAnalyzer is not None:
    logger.info(
        "head_tail_analyzer ready: %s v%s (%s)",
        WHEEL_INFO.get("source"),
        WHEEL_INFO.get("version"),
        WHEEL_INFO.get("file"),
    )

_MODEL_MTIMES: Dict[str, float] = {}


#################### 1. Hardware & CUDA Helpers ####################
def cuda_is_available() -> bool:
    """Return True only when PyTorch can actually execute kernels on this GPU."""
    global _CUDA_KERNELS_USABLE
    if _CUDA_KERNELS_USABLE is not None:
        return _CUDA_KERNELS_USABLE
    if torch is None:
        _CUDA_KERNELS_USABLE = False
        return False
    try:
        with warnings.catch_warnings(record=True) as cuda_warnings:
            warnings.simplefilter("always")
            available = torch.cuda.is_available()
        for warning in cuda_warnings:
            logger.warning("CUDA initialization warning: %s", warning.message)
        if not available or torch.cuda.device_count() == 0:
            _CUDA_KERNELS_USABLE = False
            return False
        probe = torch.ones((1,), device="cuda:0")
        _ = (probe + 1).item()
        del probe

        # Probe torchvision::nms because Ultralytics depends on CUDA NMS kernels.
        try:
            import torchvision.ops
            boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0]], device="cuda:0")
            scores = torch.tensor([0.9, 0.8], device="cuda:0")
            _ = torchvision.ops.nms(boxes, scores, 0.5)
            del boxes, scores
        except Exception as nms_err:
            if "kernel" in str(nms_err).lower() or "cuda" in str(nms_err).lower() or "notimplemented" in str(nms_err).lower():
                logger.warning("CUDA NMS kernel test failed (%s); using CPU instead", nms_err)
                _CUDA_KERNELS_USABLE = False
                return False

        torch.cuda.synchronize()
        _CUDA_KERNELS_USABLE = True
    except Exception as e:
        logger.warning("PyTorch CUDA probe failed (%s); using CPU instead", e)
        _CUDA_KERNELS_USABLE = False
    return _CUDA_KERNELS_USABLE


def default_device() -> str:
    """Return '0' when CUDA works, otherwise 'cpu'."""
    return "0" if cuda_is_available() else "cpu"


def inference_context():
    """Return torch.inference_mode() when torch is installed."""
    return torch.inference_mode() if torch is not None else nullcontext()


def release_gpu_memory(clear_cache: bool = False) -> None:
    """Unload shared model(s) when requested and release GPU cache."""
    if clear_cache:
        shared = get_shared_analyzer()
        if shared is not None:
            try:
                shared.unload_model()
            except Exception:
                pass
        _MODEL_MTIMES.clear()
    gc.collect()
    if cuda_is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


#################### 2. Weights & Shared Lifecycle ####################
def _invalidate_if_weights_changed(path: Optional[str]) -> Tuple[Optional[float], bool]:
    """Return (current_mtime, changed_since_last_load) for a .pt file."""
    if not path:
        return None, False
    resolved = str(Path(path).resolve())
    if not os.path.exists(resolved):
        return None, False
    mtime = os.path.getmtime(resolved)
    changed = resolved in _MODEL_MTIMES and _MODEL_MTIMES[resolved] != mtime
    _MODEL_MTIMES[resolved] = mtime
    return mtime, changed


def new_stats(**fields: Any) -> Dict[str, Any]:
    """Lifecycle placeholder for a session before HeadTailAnalyzer returns frame 1."""
    stats = {
        "status": "queued",
        "frame": 0,
        "frames_processed": 0,
        "fps": 0.0,
        "model_fps": 0.0,
        "frame_time_ms": None,
        "latency_ms": None,
        "video_width": 0,
        "video_height": 0,
    }
    stats.update(fields)
    return stats


DEFAULT_TRACE_PX: float = 35.0


def _parse_trace_px(px: Any) -> Optional[float]:
    """Validate and normalise a user-supplied trace_px value (None = tracing off)."""
    if parse_trace_px is not None:
        try:
            return parse_trace_px(px)
        except Exception:
            return None
    if px is None:
        return None
    try:
        v = float(px)
        return v if (v > 0 and np.isfinite(v)) else None
    except (TypeError, ValueError):
        return None


def get_config_trace_px() -> float:
    """Read trace_px from config.yaml, falling back to DEFAULT_TRACE_PX (35.0)."""
    try:
        import yaml
        if Path(CONFIG_PATH).is_file():
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            parsed = _parse_trace_px(cfg.get("trace_px"))
            if parsed is not None:
                return parsed
    except Exception:
        pass
    return DEFAULT_TRACE_PX


_SHARED_ANALYZER: Optional["TubeAnalyzer"] = None


def get_shared_analyzer() -> Optional["TubeAnalyzer"]:
    """Return the process-wide shared TubeAnalyzer (None until first load)."""
    return _SHARED_ANALYZER


def set_shared_analyzer(analyzer: Optional["TubeAnalyzer"]) -> None:
    """Register the shared TubeAnalyzer. Called at startup and after hot-reload."""
    global _SHARED_ANALYZER
    _SHARED_ANALYZER = analyzer


def make_analyzer(**extra: Any) -> "TubeAnalyzer":
    """Build a TubeAnalyzer with the standard config/model/device."""
    model_path = extra.pop("model_path", None) or MODEL_PATH
    config_path = extra.pop("config_path", None) or str(CONFIG_PATH)
    device = extra.pop("device", None) or default_device()
    return TubeAnalyzer(
        model_path=model_path,
        config_path=config_path,
        device=device,
        **extra,
    )


#################### 3. TubeAnalyzer Adapter ####################
class TubeAnalyzer:
    """Backend adapter around ``head_tail_analyzer.main.HeadTailAnalyzer``."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        config_path: Optional[str] = None,
        device: str = "0",
        draw_overlay: bool = False,
        draw_roi: bool = False,
        **extra: Any,
    ):
        if HeadTailAnalyzer is None:
            raise RuntimeError(
                f"The head-tail-analyzer wheel could not be imported: {_WHEEL_ERROR}. "
                "Install head_tail_analyzer-*.whl."
            )

        path = model_path or MODEL_PATH
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model not found at {path}")

        target_device = str(device)
        if target_device != "cpu" and not cuda_is_available():
            logger.warning(f"CUDA requested (device={target_device!r}) but not available; falling back to CPU")
            target_device = "cpu"

        cfg_path = str(config_path or CONFIG_PATH)
        if not os.path.exists(cfg_path):
            raise FileNotFoundError(f"config.yaml not found: {cfg_path!r}")

        overrides = {k: v for k, v in extra.items() if v is not None}
        overrides.update(model_path=str(path), device=target_device, draw_roi=draw_roi, print_frames=False)

        self._hta = HeadTailAnalyzer(cfg_path, preload=False, use_roi=False, **overrides)
        self._hta.cfg.latest_json = None
        self._hta.cfg.history_jsonl = None
        self._warn_if_config_has_roi(cfg_path)

        self.draw_overlay = draw_overlay
        self.draw_roi = draw_roi

        self.model_path = str(Path(self._hta.cfg.model_path).resolve())
        self.model_mtime, model_changed = _invalidate_if_weights_changed(self.model_path)
        self.model_mtime = self.model_mtime or 0.0

        tube_cfg_path = getattr(self._hta.cfg, "tube_model_path", None)
        self.tube_model_path: Optional[str] = str(Path(tube_cfg_path).resolve()) if tube_cfg_path else None
        tube_mtime, tube_changed = _invalidate_if_weights_changed(self.tube_model_path)
        self.tube_model_mtime: float = tube_mtime or 0.0

        if (model_changed or tube_changed) and self._hta.is_loaded:
            self._hta.unload_model()

        try:
            self._hta.load_model()
        except AnalyzerError as e:
            raise RuntimeError(str(e)) from None

        self._hta.set_roi(None)
        self._pending_roi: Optional[Tuple[Optional[np.ndarray], Optional[Tuple[int, int]]]] = None
        self._last_annotated: Optional[np.ndarray] = None
        logger.info(
            "TubeAnalyzer ready (wheel v%s): model=%s device=%s tile=%s",
            WHEEL_INFO.get("version"),
            path,
            self._hta.cfg.device,
            getattr(self._hta.cfg, "tile", 0) or "off",
        )

    @property
    def cfg(self):
        return self._hta.cfg

    @property
    def state(self):
        return self._hta.state

    @property
    def roi(self) -> Optional[np.ndarray]:
        return self._hta.roi

    @roi.setter
    def roi(self, value: Optional[np.ndarray]) -> None:
        self._hta.set_roi(value)

    @property
    def is_loaded(self) -> bool:
        return self._hta.is_loaded

    @property
    def model_names(self) -> Optional[Dict[int, str]]:
        """Return class id -> name mapping if the model manager holds it."""
        try:
            entry = self._hta.manager.get(self.model_path, device=self._hta.cfg.device)
            return getattr(entry, "names", None)
        except Exception:
            return None

    def load_model(self) -> "TubeAnalyzer":
        """Load model(s) via HeadTailAnalyzer (reloading if weights changed on disk)."""
        m_mtime, m_changed = _invalidate_if_weights_changed(self.model_path)
        if m_mtime is not None:
            self.model_mtime = m_mtime
        t_mtime, t_changed = _invalidate_if_weights_changed(self.tube_model_path)
        if t_mtime is not None:
            self.tube_model_mtime = t_mtime
        if (m_changed or t_changed) and self._hta.is_loaded:
            self._hta.unload_model()
        self._hta.load_model()
        return self

    def unload_model(self) -> int:
        """Unload model(s) from GPU/RAM via HeadTailAnalyzer."""
        n = self._hta.unload_model()
        for p in (self.model_path, self.tube_model_path):
            if p:
                _MODEL_MTIMES.pop(str(Path(p).resolve()), None)
        return n

    def describe_settings(self) -> Dict[str, Any]:
        """Return active wheel settings + wheel version metadata for diagnostics."""
        d = dict(vars(self._hta.cfg))
        if "pipeline" in d:
            d["video_pipeline"] = d["pipeline"]
        d["pipeline"] = dict(WHEEL_INFO)
        d["roi_active"] = self._hta.roi is not None
        return d

    def _warn_if_config_has_roi(self, cfg_path: str) -> None:
        try:
            import yaml
            data = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8")) or {}
            if data.get("roi_json"):
                logger.warning(
                    "config.yaml sets roi_json=%r but the backend ignores it (ROI comes from the UI).",
                    data["roi_json"],
                )
        except Exception:
            pass

    def has_weights_changed(self) -> bool:
        """Check if any underlying .pt file was modified on disk since load."""
        for p, loaded_mtime in ((self.model_path, self.model_mtime), (self.tube_model_path, self.tube_model_mtime)):
            if not p or not os.path.exists(p):
                continue
            try:
                if os.path.getmtime(p) != loaded_mtime:
                    return True
            except Exception:
                continue
        return False

    def set_calibration(self, mm_per_px: Optional[float]) -> Optional[float]:
        """Set or clear millimetres-per-pixel via HeadTailAnalyzer."""
        try:
            return self._hta.set_calibration(mm_per_px)
        except AnalyzerError as e:
            raise ValueError(str(e)) from None

    def set_trace_px(self, px: Optional[float]) -> Optional[float]:
        """Dynamically update wrapper trace distance (None / <= 0 disables tracing)."""
        return self._hta.set_trace_px(_parse_trace_px(px))

    def set_camera_matrix(
        self,
        matrix: Any,
        calib_width: int,
        calib_height: int,
        dist_coeffs: Optional[Any] = None,
    ) -> Any:
        """Dynamically update camera intrinsics via HeadTailAnalyzer."""
        return self._hta.set_camera_matrix(matrix, calib_width, calib_height, dist_coeffs)

    def set_video_info(self, frame_total: Optional[int], video_fps: Optional[float]) -> None:
        """Set offline video metadata so annotated frames draw FRAME n / total."""
        self._hta.state.frame_total = frame_total
        self._hta.state.video_fps = video_fps

    def reset_tracking(self) -> None:
        """Forget all tracks and clear UI ROI (does not unload the model)."""
        self._hta.reset()
        self._hta.set_roi(None)
        self._pending_roi = None
        self._last_annotated = None

    def set_roi(self, points: Any, frame_size: Optional[Tuple[int, int]] = None) -> None:
        """Queue an ROI swap between frames (scaled to frame resolution before apply)."""
        validated_roi = roi_from_points(points, frame_size)
        size_hint = (int(frame_size[0]), int(frame_size[1])) if frame_size else None
        self._pending_roi = (validated_roi, size_hint)

    def infer(
        self,
        frame: np.ndarray,
        frame_number: Optional[int] = None,
        annotate: bool = False,
        depth: Optional[np.ndarray] = None,
        trace_px: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run one BGR frame (and optional aligned depth) via HeadTailAnalyzer."""
        if frame is None or getattr(frame, "size", 0) == 0:
            return new_stats(status="error", reasons=["Empty frame"], frame=frame_number)

        if self._pending_roi is not None:
            new_roi, size_hint = self._pending_roi
            self._pending_roi = None
            if new_roi is not None and getattr(frame, "shape", None) is not None:
                h, w = frame.shape[:2]
                if size_hint and size_hint != (w, h) and size_hint[0] > 0 and size_hint[1] > 0:
                    sx = w / float(size_hint[0])
                    sy = h / float(size_hint[1])
                    new_roi = np.round(new_roi.astype(np.float64) * [sx, sy]).astype(np.int32)
            self._hta.set_roi(new_roi)

        with inference_context():
            if annotate:
                result, vis = self._hta.process_frame_annotated(
                    frame, frame_index=frame_number, depth=depth, trace_px=trace_px
                )
            else:
                result = self._hta.process_frame(
                    frame, frame_index=frame_number, depth=depth, trace_px=trace_px
                )
                vis = None

        self._last_annotated = vis
        return dict(result)

    def draw_annotations(self, frame: np.ndarray) -> np.ndarray:
        """Return the annotated frame produced during infer(annotate=True)."""
        if self._last_annotated is None:
            return frame
        return self._last_annotated

    def get_clean_frame(self, frame: np.ndarray) -> np.ndarray:
        """Return frame for live streaming (optionally with ROI outline)."""
        active_roi = self._hta.roi
        if self.draw_roi and active_roi is not None and frame is not None:
            frame = frame.copy()
            cv2.polylines(frame, [active_roi.reshape(-1, 1, 2)], True, (0, 255, 255), 2)
        return frame

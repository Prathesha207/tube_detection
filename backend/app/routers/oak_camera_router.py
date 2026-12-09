import asyncio
import base64
import logging
import time
from typing import Optional

import cv2
import numpy as np
import depthai as dai
from fastapi import APIRouter, Depends, Request, WebSocket, WebSocketDisconnect, HTTPException, Body, Query
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from concurrent.futures import ThreadPoolExecutor
from app.dependencies import get_db
from app.models.camera_model import Camera
from app.services import camera_service
from app.services.oak_camera_service import oak_camera_service
from app.services.realtime_log_service import realtime_log_service

logger = logging.getLogger("oak-camera")

router = APIRouter()
_inference_encoder_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="inf_ws_enc")

# Prevents concurrent /oak/start requests from racing into DepthAI
# device enumeration simultaneously — the XLink native layer segfaults
# when getAllAvailableDevices() is called from multiple threads at once.
_start_lock = asyncio.Lock()


class StartCameraPayload(BaseModel):
    camera_id: Optional[int] = None
    ip_address: Optional[str] = None

# ==================== App Lifecycle ====================

@router.post("/start")
async def start_camera(payload: Optional[StartCameraPayload] = None, db: Session = Depends(get_db)):
    """App startup — connect device and build pipeline."""
    if _start_lock.locked():
        logger.info("[API] POST /oak/start — already in progress, skipping duplicate request")
        return {"status": "already_starting", "message": "Camera start already in progress"}

    async with _start_lock:
        camera = None
        if payload and payload.camera_id:
            camera = db.query(Camera).filter(Camera.id == payload.camera_id).first()
        elif payload and payload.ip_address:
            camera = db.query(Camera).filter(Camera.ip_address == payload.ip_address).first()

        if not camera:
            camera = camera_service.get_camera_config(db)

        if not camera or not camera.ip_address:
            try:
                loop = asyncio.get_running_loop()
                device_info = await loop.run_in_executor(None, oak_camera_service._resolve_device_info, "usb")
                mxid = str(getattr(device_info, "mxid", "") or "")
                if not mxid:
                    mxid = "usb"
                
                if not camera:
                    from app.schemas.camera_schema import CameraCreate
                    new_cam = CameraCreate(name="Auto USB Camera", ip_address=mxid, control_mode="auto")
                    camera = camera_service.create_camera(db, new_cam)
                else:
                    from app.schemas.camera_schema import CameraUpdate
                    camera = camera_service.update_camera_partial(db, camera.id, CameraUpdate(ip_address=mxid))
            except Exception as e:
                logger.warning(f"[OAK DEVICE ENUM] {e}")
                realtime_log_service.add_log("camera", "WARN", f"No camera connected: {e}", "warning")
                return {"status": "error", "message": f"No camera connected: {str(e)}"}

        try:
            result = await oak_camera_service.start(camera)
            return result
        except Exception as e:
            logger.error(f"[API ERROR] POST /oak/start: {e}", exc_info=True)
            realtime_log_service.add_log("camera", "CRASH", f"Start camera failed: {e}", "error")
            raise HTTPException(status_code=500, detail=f"Failed to start camera: {e}")


@router.post("/stop")
async def stop_camera():
    """App shutdown — stop everything and disconnect."""
    try:
        result = await oak_camera_service.stop()
        return result
    except Exception as e:
        logger.error(f"[API ERROR] POST /oak/stop: {e}", exc_info=True)
        realtime_log_service.add_log("camera", "CRASH", f"Stop camera failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to stop camera: {e}")


# ==================== Stream Lifecycle ====================

@router.post("/stream/start")
async def start_stream(db: Session = Depends(get_db)):
    """User clicks Start Streaming — ensures camera pipeline is active, then starts capture threads."""
    try:
        # Self-healing: if the camera pipeline is not running, automatically start it first
        if not oak_camera_service._is_running or not oak_camera_service.is_connected or oak_camera_service.device is None:
            logger.info("[STREAM START] Camera pipeline not active — automatically calling start() first")
            camera = camera_service.get_camera_config(db)
            if not camera or not camera.ip_address:
                try:
                    loop = asyncio.get_running_loop()
                    device_info = await loop.run_in_executor(None, oak_camera_service._resolve_device_info, "usb")
                    mxid = str(getattr(device_info, "mxid", "") or "") or "usb"
                    if not camera:
                        from app.schemas.camera_schema import CameraCreate
                        new_cam = CameraCreate(name="Auto USB Camera", ip_address=mxid, control_mode="auto")
                        camera = camera_service.create_camera(db, new_cam)
                    else:
                        from app.schemas.camera_schema import CameraUpdate
                        camera = camera_service.update_camera_partial(db, camera.id, CameraUpdate(ip_address=mxid))
                except Exception as _e:
                    logger.warning(f"[STREAM START] Device enumeration fallback failed: {_e}")

            if camera:
                start_res = await oak_camera_service.start(camera)
                if start_res.get("status") == "error":
                    return start_res

        result = await oak_camera_service.start_streaming()
        return result
    except Exception as e:
        logger.error(f"[API ERROR] POST /oak/stream/start: {e}", exc_info=True)
        realtime_log_service.add_log("stream", "CRASH", f"Start stream failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to start stream: {e}")


@router.post("/stream/stop")
async def stop_stream():
    """User clicks Stop Streaming — stops capture threads and clears queues."""
    try:
        result = await oak_camera_service.stop_streaming()
        return result
    except Exception as e:
        logger.error(f"[API ERROR] POST /oak/stream/stop: {e}", exc_info=True)
        realtime_log_service.add_log("stream", "CRASH", f"Stop stream failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to stop stream: {e}")


# ==================== MJPEG Stream ====================

@router.get("/stream")
async def stream(request: Request):
    """MJPEG HTTP stream — connect to this after stream/start or on canvas load.
    Subscribes a client frame queue, yields frames until client disconnects,
    then unsubscribes cleanly without interrupting other clients.
    """
    if not oak_camera_service._is_running:
        # Auto-start camera from database if configured
        # Cooldown prevents spamming connection attempts when camera is unavailable
        _last_auto_start_attempt = getattr(stream, "_last_auto_start_attempt", 0)
        if time.time() - _last_auto_start_attempt > 15:
            stream._last_auto_start_attempt = time.time()
            try:
                from app.core.database import SessionLocal
                db = SessionLocal()
                try:
                    cam = camera_service.get_camera_config(db)
                    if cam:
                        logger.info(f"[STREAM] Auto-starting camera ID {cam.id} ({cam.ip_address}) for stream")
                        await oak_camera_service.start(cam)
                finally:
                    db.close()
            except Exception as e:
                logger.warning(f"[STREAM] Auto-start camera failed: {e}")
        else:
            logger.debug("[STREAM] Skipping auto-start — cooldown active")

    if not oak_camera_service._is_running:

        return Response(
            content=b"Camera not started",
            status_code=503,
            media_type="text/plain",
        )

    # Ensure capture threads are active so frames are actively produced
    if oak_camera_service._is_running and oak_camera_service.is_connected:
        capture_alive = (oak_camera_service._mjpeg_thread and oak_camera_service._mjpeg_thread.is_alive()) or \
                        (oak_camera_service._sync_thread and oak_camera_service._sync_thread.is_alive())
        if not capture_alive:
            logger.info("[STREAM] Capture threads not running — starting them now")
            oak_camera_service._start_capture_threads()

    oak_camera_service._is_streaming = True
    client_queue = oak_camera_service.subscribe_stream()

    async def generate():
        frames_sent = 0
        start_time = time.time()

        try:
            while True:
                if await request.is_disconnected():
                    logger.info(f"[STREAM] Client disconnected — frames sent: {frames_sent}")
                    break

                if not oak_camera_service._is_streaming or not oak_camera_service._is_running or not oak_camera_service.is_connected:
                    logger.info(f"[STREAM] Stream stopped or camera disconnected — ending client stream (frames sent: {frames_sent})")
                    break

                try:
                    jpeg = await asyncio.wait_for(client_queue.get(), timeout=2.0)
                except asyncio.TimeoutError:
                    if not oak_camera_service._is_running or not oak_camera_service._is_streaming or not oak_camera_service.is_connected:
                        logger.info(f"[STREAM] Camera stopped or disconnected on timeout — ending client stream (frames sent: {frames_sent})")
                        break
                    # If capture threads died while streaming is active, attempt restart ONLY if pipeline & queues are healthy
                    has_queue = oak_camera_service._mjpeg_dai_queue is not None or oak_camera_service._sync_dai_queue is not None
                    thread_alive = (oak_camera_service._mjpeg_thread and oak_camera_service._mjpeg_thread.is_alive()) or \
                                   (oak_camera_service._sync_thread and oak_camera_service._sync_thread.is_alive())
                    if (
                        oak_camera_service._is_streaming
                        and oak_camera_service._is_running
                        and oak_camera_service.is_connected
                        and has_queue
                        and not thread_alive
                    ):
                        logger.info("[STREAM] Attempting to restart capture threads")
                        oak_camera_service._start_capture_threads()
                    continue

                if jpeg is None:
                    logger.info(f"[STREAM] Stream termination sentinel received — ending client stream (frames sent: {frames_sent})")
                    break

                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + jpeg +
                    b"\r\n"
                )

                frames_sent += 1

                if frames_sent % 150 == 0:
                    elapsed = time.time() - start_time
                    logger.info(
                        f"[STREAM] Frames sent: {frames_sent} | "
                        f"avg FPS: {frames_sent / max(elapsed, 1):.1f}"
                    )

        except (asyncio.CancelledError, GeneratorExit):
            logger.info(f"[STREAM] Client connection closed cleanly — frames sent: {frames_sent}")
        except Exception as e:
            logger.error(f"[STREAM] Generator error: {e}")
        finally:
            elapsed = time.time() - start_time
            logger.info(
                f"[STREAM] Ended — frames sent: {frames_sent} | "
                f"duration: {elapsed:.1f}s | "
                f"avg FPS: {frames_sent / max(elapsed, 1):.1f}"
            )
            oak_camera_service.unsubscribe_stream(client_queue)

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
            "Connection": "close",
        },
    )


# ==================== Depth (stereo) ====================

@router.get("/depth/stream")
async def depth_stream(request: Request):
    """MJPEG stream of the colorized depth map (invalid pixels are black).
    Overlay shows the centre distance (mm) and the % of valid pixels."""
    if not oak_camera_service.depth_available():
        return Response(
            content=b"Depth not available (camera not started, depth disabled, or stereo failed to build)",
            status_code=503,
            media_type="text/plain",
        )

    async def generate():
        last = None
        try:
            while True:
                if await request.is_disconnected():
                    break
                if not oak_camera_service.depth_available():
                    break
                jpeg = oak_camera_service.get_depth_jpeg()   # also marks the view as active
                if jpeg is None or jpeg is last:
                    await asyncio.sleep(0.03)
                    continue
                last = jpeg
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                )
                await asyncio.sleep(0.03)
        except (asyncio.CancelledError, GeneratorExit):
            pass
        except Exception as e:
            logger.error(f"[DEPTH STREAM] Generator error: {e}")

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache", "Connection": "close"},
    )


@router.get("/blend/stream")
async def blend_stream(request: Request):
    """MJPEG ghost blend (50% RGB + 50% colorized depth) built from the SAME pair the ML receives.
    The HUD prints the pair number, the RGB-vs-depth timestamp gap and valid-depth %.
    Aligned pair = object/table edges in RGB sit exactly on the depth edges."""
    if not oak_camera_service.depth_available():
        return Response(
            content=b"Depth not available (camera not started, depth disabled, or stereo failed to build)",
            status_code=503,
            media_type="text/plain",
        )

    async def generate():
        last_seq = None
        try:
            while True:
                if await request.is_disconnected():
                    break
                if not oak_camera_service.depth_available():
                    break
                item = await asyncio.to_thread(oak_camera_service.get_blend_jpeg)
                if item is None:
                    await asyncio.sleep(0.05)
                    continue
                seq, jpeg = item
                if seq == last_seq:
                    await asyncio.sleep(0.01)
                    continue
                last_seq = seq
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                )
                await asyncio.sleep(0.04)   # ~20 fps cap; this is a verification view
        except (asyncio.CancelledError, GeneratorExit):
            pass
        except Exception as e:
            logger.error(f"[BLEND STREAM] Generator error: {e}")

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache", "Connection": "close"},
    )


@router.get("/depth/point")
def depth_point(
    x: float = Query(..., ge=0.0, le=1.0, description="0..1 across the depth image (left to right)"),
    y: float = Query(..., ge=0.0, le=1.0, description="0..1 down the depth image (top to bottom)"),
    window: int = Query(7, ge=1, le=31),
):
    """Z distance in millimetres at a point (median of a small window, invalid pixels ignored)."""
    if not oak_camera_service.depth_available():
        raise HTTPException(status_code=503, detail="Depth not available")
    res = oak_camera_service.get_depth_at(x, y, window)
    if res is None:
        raise HTTPException(status_code=503, detail="No depth frame yet")
    return res


@router.get("/depth/telemetry")
def depth_telemetry():
    """Summary telemetry statistics of the current depth frame (center mm, valid %, range)."""
    if not oak_camera_service.depth_available():
        raise HTTPException(status_code=503, detail="Depth not available")
    res = oak_camera_service.get_depth_telemetry()
    if res is None:
        raise HTTPException(status_code=503, detail="No depth frame yet")
    return res


# ==================== Health & Devices ====================

@router.get("/health")
def health():
    return oak_camera_service.health()


@router.get("/devices")
async def get_available_devices():
    """Discover connected Luxonis OAK-D devices over USB and Network."""
    devices = []
    loop = asyncio.get_running_loop()
    try:
        from app.services.oak_camera_service import _depthai_device_enum_lock

        def _enum_devices():
            with _depthai_device_enum_lock:
                return dai.Device.getAllAvailableDevices()

        raw_devices = await loop.run_in_executor(None, _enum_devices)
        for d in raw_devices:
            mxid = str(getattr(d, "mxid", "") or "")
            name = str(getattr(d, "name", "") or "")
            protocol = str(getattr(d, "protocol", "") or "")
            state = str(getattr(d, "state", "") or "")
            desc_name = ""
            try:
                desc = d.getXLinkDeviceDesc()
                desc_name = str(getattr(desc, "name", "") or "")
            except Exception:
                pass
            is_usb = "usb" in protocol.lower() or "usb" in name.lower() or "usb" in state.lower()
            devices.append({
                "mxid": mxid,
                "name": desc_name or name or (f"OAK USB ({mxid[:8]})" if is_usb else f"OAK Network ({mxid[:8]})"),
                "ip_or_id": mxid if is_usb else (desc_name or name or mxid),
                "protocol": "USB" if is_usb else "TCP/IP",
                "state": state,
                "is_usb": is_usb,
            })
    except Exception as e:
        logger.warning(f"[DEVICES] Failed to enumerate DepthAI devices: {e}")
    return devices


# ==================== Camera Controls ====================

@router.post("/controls/calibrate")
def calibrate_camera_controls():
    if oak_camera_service._active_recording is not None:
        raise HTTPException(status_code=409, detail="Camera controls are locked during active recording")
    try:
        return oak_camera_service.calibrate_auto_controls()
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        logger.exception("Camera calibration failed")
        raise HTTPException(status_code=500, detail=f"Camera calibration failed: {e}")

class CameraControlsRequest(BaseModel):
    control_mode: Optional[str] = None
    exposure: Optional[int] = None
    gain: Optional[int] = None
    focus: Optional[int] = None
    brightness: Optional[int] = None
    contrast: Optional[int] = None
    save_to_db: Optional[bool] = None

@router.post("/controls/reset")
def reset_camera_controls():
    """Apply the fixed Auto (Stream) preset with camera autofocus/exposure disabled."""
    try:
        return oak_camera_service.reset_controls()
    except Exception as e:
        logger.error(f"[API ERROR] POST /oak/controls/reset: {e}", exc_info=True)
        realtime_log_service.add_log("camera", "CRASH", f"Camera controls reset failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to reset controls: {e}")

@router.post("/controls/save")
def save_camera_controls():
    """Save the current active runtime camera controls (exposure, gain, focus, etc.) directly to the database."""
    try:
        return oak_camera_service.save_current_controls_to_db(control_mode="manual")
    except Exception as e:
        logger.error(f"[API ERROR] POST /oak/controls/save: {e}", exc_info=True)
        realtime_log_service.add_log("camera", "ERROR", f"Failed to save camera controls: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to save camera controls to database: {e}")

@router.post("/controls")
def update_controls(
    body: Optional[CameraControlsRequest] = Body(default=None),
    control_mode: str | None = None,
    exposure: int | None = None,
    gain: int | None = None,
    focus: int | None = None,
    brightness: int | None = None,
    contrast: int | None = None,
    save_to_db: bool | None = None,
):
    if oak_camera_service._active_recording is not None:
        raise HTTPException(status_code=409, detail="Camera controls are locked during active recording")
    try:
        exp = body.exposure if body and body.exposure is not None else exposure
        g = body.gain if body and body.gain is not None else gain
        f = body.focus if body and body.focus is not None else focus
        b = body.brightness if body and body.brightness is not None else brightness
        c = body.contrast if body and body.contrast is not None else contrast
        mode = body.control_mode if body and body.control_mode is not None else control_mode
        should_save = (body.save_to_db if body and body.save_to_db is not None else save_to_db)

        oak_camera_service.update_controls(
            exposure=exp,
            gain=g,
            focus=f,
            brightness=b,
            contrast=c,
            control_mode=mode,
        )

        if should_save:
            oak_camera_service.save_current_controls_to_db(control_mode=mode or "manual")

        return {"status": "ok"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] POST /oak/controls: {e}", exc_info=True)
        realtime_log_service.add_log("camera", "CRASH", f"Camera controls update failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to update controls: {e}")


# ==================== Inference ====================

class InferenceStartBody(BaseModel):
    offline: bool = False
    videoPath: Optional[str] = None   # absolute path to a single video file
    folderPath: Optional[str] = None  # absolute path to a folder of videos
    videoId: Optional[str] = None     # legacy field — treated as videoPath if videoPath is absent
    trace_px: Optional[float] = None


@router.post("/trace_px")
def set_oak_trace_px(trace_px: Optional[float] = Query(None)):
    try:
        from app.ml.camera_inference_service import set_camera_trace_px
        val = set_camera_trace_px(trace_px=trace_px)
        return {"trace_px": val}
    except Exception as e:
        logger.error(f"[API ERROR] POST /oak/trace_px: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to update camera trace distance: {e}")


@router.post("/inference/start/{session_id}")
async def start_inference(session_id: str, body: InferenceStartBody = InferenceStartBody()):
    try:
        from app.ml.camera_inference_service import set_camera_trace_px, get_effective_trace_px
        trace_val = body.trace_px if body.trace_px is not None else get_effective_trace_px()
        applied_trace_px = set_camera_trace_px(session_id=session_id, trace_px=trace_val)
        # If camera device is not running and offline is False, auto-start camera
        if not body.offline and not oak_camera_service._is_running:
            try:
                from app.core.database import SessionLocal
                db = SessionLocal()
                cam = None
                try:
                    cam = camera_service.get_camera_config(db)
                except Exception:
                    pass
                finally:
                    db.close()
                logger.info(f"[INFERENCE] Auto-starting camera before inference (config={cam})")
                await oak_camera_service.start(cam)
            except Exception as e:
                logger.warning(f"[INFERENCE] Auto-start camera for inference failed: {e}")

        # Ensure streaming capture threads and _is_streaming flag are active for live camera inference
        if not body.offline and oak_camera_service._is_running and not oak_camera_service._is_streaming:
            try:
                logger.info("[INFERENCE] Auto-starting camera stream for live inference")
                await oak_camera_service.start_streaming()
            except Exception as e:
                logger.warning(f"[INFERENCE] Auto-start stream for inference failed: {e}")

        loop = asyncio.get_running_loop()
        # Resolve legacy videoId field as videoPath so old frontend builds still work
        resolved_video_path = body.videoPath or body.videoId or None
        result = await loop.run_in_executor(
            None,
            lambda: oak_camera_service.start_inference(
                session_id, loop,
                offline=body.offline,
                video_path=resolved_video_path,
                folder_path=body.folderPath,
            )
        )
        if isinstance(result, dict):
            result = {**result, "trace_px": applied_trace_px}
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] POST /oak/inference/start/{session_id}: {e}", exc_info=True)
        realtime_log_service.add_log("inference", "CRASH", f"Inference start failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to start inference: {e}")


@router.post("/inference/pause")
async def pause_inference():
    try:
        return oak_camera_service.pause_inference()
    except Exception as e:
        logger.error(f"[API ERROR] POST /oak/inference/pause: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to pause inference: {e}")


@router.post("/inference/resume")
async def resume_inference():
    try:
        return oak_camera_service.resume_inference()
    except Exception as e:
        logger.error(f"[API ERROR] POST /oak/inference/resume: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to resume inference: {e}")


@router.post("/inference/stop")
async def stop_inference():
    try:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, oak_camera_service.stop_inference)
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] POST /oak/inference/stop: {e}", exc_info=True)
        realtime_log_service.add_log("inference", "CRASH", f"Inference stop failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to stop inference: {e}")

@router.websocket("/inference/ws/{session_id}")
async def inference_ws(websocket: WebSocket, session_id: str):
    """WebSocket that streams inference results to the UI.
    UI handles the MJPEG stream separately — this only sends JSON results.
    """
    await websocket.accept()
    logger.info(f"[INFERENCE WS] ✅ Client connected — session: {session_id}")
    client_queue = oak_camera_service.subscribe_inference()

    results_sent = 0

    try:
        while True:
            try:
                result = await asyncio.wait_for(client_queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                if not (oak_camera_service._inference_thread and oak_camera_service._inference_thread.is_alive()):
                    logger.info("[INFERENCE WS] Inference stopped — closing")
                    break
                continue

            # Zero-lag: Drain queue so we always process and encode the freshest result
            while not client_queue.empty():
                try:
                    newer = client_queue.get_nowait()
                    if newer.get("done"):
                        result = newer
                        break
                    result = newer
                except asyncio.QueueEmpty:
                    break

            results_sent += 1

            # Terminal result — send it, then close cleanly
            if result.get("done"):
                logger.info(f"[INFERENCE WS] Terminal result received (status={result.get('status')}) — closing")
                await websocket.send_json(result)
                break

            if results_sent % 60 == 0:
                logger.info(
                    f"[INFERENCE WS] #{results_sent} → status={result.get('status')} | "
                    f"detections={len(result.get('detections', []))} | "
                    f"fps={result.get('fps', '?')} | "
                    f"model_fps={result.get('model_fps', '?')} | "
                    f"frame_time={result.get('frame_time_ms', '?')}ms | "
                    f"latency={result.get('latency_ms', '?')}ms"
                )
            else:
                logger.debug(f"[INFERENCE WS] #{results_sent} → detections={len(result.get('detections', []))}")

            ws_result = dict(result)
            if isinstance(ws_result.get("frame"), int):
                ws_result.setdefault("frame_index", ws_result["frame"])
            if "_raw_frame" in ws_result:
                frame = ws_result.pop("_raw_frame")
                loop = asyncio.get_running_loop()
                def _encode():
                    f = frame
                    h, w = f.shape[:2]
                    if w > 1280:
                        new_h = int(h * (1280.0 / w))
                        f = cv2.resize(f, (1280, new_h), interpolation=cv2.INTER_LINEAR)
                    _, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 75, cv2.IMWRITE_JPEG_OPTIMIZE, 0])
                    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")
                ws_result["frame"] = await loop.run_in_executor(_inference_encoder_pool, _encode)
            await websocket.send_json(ws_result)

    except WebSocketDisconnect:
        logger.info(f"[INFERENCE WS] Client disconnected — session: {session_id} | total sent: {results_sent}")
    except Exception as e:
        logger.error(f"[INFERENCE WS] Error: {e}", exc_info=True)
    finally:
        oak_camera_service.unsubscribe_inference(client_queue)
        logger.info(f"[INFERENCE WS] Closed — session: {session_id}")
        try:
            await websocket.close()
        except Exception:
            pass
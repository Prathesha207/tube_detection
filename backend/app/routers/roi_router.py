"""
roi_router.py
=============
Router for managing in-memory Region of Interest (ROI) configuration
with runtime hot-swap for both live camera and video inference pipelines.
"""

from typing import Any, List, Optional
import logging
from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel

from app.utils.roi_utils import roi_from_points
from app.ml.camera_inference_service import get_camera_roi_state, set_camera_roi
from app.ml.video_inference_service import get_video_roi_state, set_video_roi

logger = logging.getLogger("roi-router")
router = APIRouter()


class RoiPayload(BaseModel):
    points: Optional[List[List[float]]] = None
    frame_width: Optional[int] = None
    frame_height: Optional[int] = None
    session_id: Optional[str] = None
    source_type: Optional[str] = None  # "camera", "video", or None


@router.get("")
def get_roi_config(
    session_id: Optional[str] = None,
    stream_width: Optional[int] = Query(None, alias="stream_width"),
    stream_height: Optional[int] = Query(None, alias="stream_height"),
):
    """Return in-memory ROI polygon and dimensions for the active session."""
    points: List[Any] = []
    fw = stream_width
    fh = stream_height

    if session_id:
        vstate = get_video_roi_state(session_id)
        if vstate is not None:
            points, roi_fs, vw, vh = vstate
            if roi_fs:
                fw, fh = roi_fs
            else:
                fw = vw or fw
                fh = vh or fh

        if not points:
            cstate = get_camera_roi_state(session_id)
            if cstate is not None:
                points, roi_fs, vw, vh = cstate
                if roi_fs:
                    fw, fh = roi_fs
                else:
                    fw = vw or fw
                    fh = vh or fh

    return {
        "points": points,
        "frame_width": fw,
        "frame_height": fh,
    }


@router.post("")
def save_roi_config(payload: RoiPayload):
    """Validate and hot-swap the ROI for camera and/or video inference."""
    frame_size = None
    if payload.frame_width and payload.frame_height and payload.frame_width > 0 and payload.frame_height > 0:
        frame_size = (int(payload.frame_width), int(payload.frame_height))

    try:
        validated = roi_from_points(payload.points, frame_size)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e))

    clean_points = validated.tolist() if validated is not None else []

    try:
        if payload.source_type == "camera":
            set_camera_roi(payload.session_id, clean_points, frame_size)
        elif payload.source_type == "video":
            set_video_roi(payload.session_id, clean_points, frame_size)
        else:
            set_camera_roi(payload.session_id, clean_points, frame_size)
            set_video_roi(payload.session_id, clean_points, frame_size)

        logger.info(f"ROI updated: {len(clean_points)} points, frame_size={frame_size}")
        return {
            "status": "ok",
            "message": "ROI updated successfully",
            "points": clean_points,
            "frame_width": payload.frame_width,
            "frame_height": payload.frame_height,
        }
    except Exception as e:
        logger.error(f"Failed to update ROI: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to update ROI: {e}")

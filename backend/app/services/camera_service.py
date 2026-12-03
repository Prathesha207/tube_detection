# app/services/camera_service.py

from sqlalchemy.orm import Session
from fastapi import HTTPException

from app.models.camera_model import Camera


from app.schemas.camera_schema import CameraCreate, CameraUpdate
from app.schemas.basic_config_schema import BasicConfigUpdate

from app.core.logger import setup_logger
from app.services.realtime_log_service import realtime_log_service

logger = setup_logger("camera-service")


# =========================================================
# CAMERA CRUD
# =========================================================

def create_camera(db: Session, data: CameraCreate):
    try:
        logger.info("[CREATE_CAMERA] Called")

        # De-duplicate: If a camera with the same ip_address already exists, update it instead of duplicating
        clean_ip = (data.ip_address or "").strip()
        existing = None
        if clean_ip and clean_ip != "127.0.0.1":
            existing = db.query(Camera).filter(Camera.ip_address == clean_ip).first()
        if existing:
            logger.info(f"[CREATE_CAMERA] Camera with ip_address '{clean_ip}' already exists (ID: {existing.id}) — updating existing record")
            if data.name:
                existing.name = data.name
            existing.is_enabled = True
            if data.exposure is not None:
                existing.exposure = data.exposure
            if data.gain is not None:
                existing.gain = data.gain
            if data.focus is not None:
                existing.focus = data.focus if data.focus > 0 else 120
            if data.brightness is not None:
                existing.brightness = data.brightness
            if data.contrast is not None:
                existing.contrast = data.contrast
            if data.control_mode:
                existing.control_mode = data.control_mode
            if data.resolution:
                existing.resolution = data.resolution
            if data.fps:
                existing.fps = data.fps
            if data.recording_video_path:
                existing.recording_video_path = data.recording_video_path
                from app.core.app_paths import set_configured_storage_dir
                set_configured_storage_dir(data.recording_video_path)
            db.commit()
            db.refresh(existing)
            return existing

        camera = Camera(**data.model_dump())

        camera.exposure = camera.exposure if camera.exposure is not None else 8
        camera.gain = camera.gain if camera.gain is not None else 400
        camera.focus = camera.focus if (camera.focus is not None and camera.focus > 0) else 120
        camera.auto_exposure = False
        camera.auto_focus = False

        db.add(camera)
        db.commit()
        db.refresh(camera)

        if camera.recording_video_path:
            from app.core.app_paths import set_configured_storage_dir
            set_configured_storage_dir(camera.recording_video_path)

        logger.info(f"[CREATE_CAMERA] Created camera ID: {camera.id}")
        realtime_log_service.add_log(
            "camera",
            "CAMERA",
            f"Camera created: {camera.name}",
            "success"
        )
        return camera
    
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"[CREATE_CAMERA] Failed error: {e}", exc_info=True)
        realtime_log_service.add_log(
            "camera",
            "ERROR",
            f"Failed to create camera: {e}",
            "error"
        )
        raise HTTPException(status_code=500, detail=f"Failed to create camera: {e}")


def update_camera_partial(db: Session, camera_id: int, data: CameraUpdate):
    try:
        logger.info(f"[UPDATE_CAMERA] Called with ID: {camera_id}")

        camera = db.query(Camera).filter(Camera.id == camera_id).first()

        if not camera:
            raise HTTPException(status_code=404, detail="Camera not found")

        update_data = data.model_dump(exclude_unset=True)

        for key, value in update_data.items():
            setattr(camera, key, value)

        if "recording_video_path" in update_data and update_data["recording_video_path"]:
            from app.core.app_paths import set_configured_storage_dir
            set_configured_storage_dir(update_data["recording_video_path"])

        if camera.exposure is None:
            camera.exposure = 8
        if camera.gain is None:
            camera.gain = 400
        if camera.focus is None or camera.focus == 0:
            camera.focus = 120
        if camera.auto_exposure is None:
            camera.auto_exposure = False
        if camera.auto_focus is None:
            camera.auto_focus = False

        db.commit()
        db.refresh(camera)

        # Sync runtime controls to physical OAK camera if pipeline is active and not recording
        try:
            from app.services.oak_camera_service import oak_camera_service
            if oak_camera_service.is_running and oak_camera_service._active_recording is None:
                oak_camera_service.update_controls(
                    exposure=camera.exposure,
                    gain=camera.gain,
                    focus=camera.focus,
                    brightness=camera.brightness,
                    contrast=camera.contrast,
                    control_mode=camera.control_mode,
                )
        except Exception as sync_err:
            logger.debug(f"[UPDATE_CAMERA] Dynamic control sync skipped: {sync_err}")

        logger.info("[UPDATE_CAMERA] Success")
        realtime_log_service.add_log(
            "camera",
            "CAMERA",
            f"Camera updated: ID {camera_id}",
            "success"
        )
        return camera

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"[UPDATE_CAMERA] Failed error: {e}", exc_info=True)
        realtime_log_service.add_log(
            "camera",
            "ERROR",
            f"Update camera failed: {e}",
            "error"
        )
        raise HTTPException(status_code=500, detail=f"Failed to update camera: {e}")

def enable_camera(db: Session, camera_id: int):
    try:
        camera = db.query(Camera).filter(Camera.id == camera_id).first()
        if not camera:
            raise HTTPException(status_code=404, detail="Camera not found")

        camera.is_enabled = True
        db.commit()
        db.refresh(camera)
        realtime_log_service.add_log(
            "camera",
            "CAMERA",
            f"Camera enabled: ID {camera_id}",
            "success"
        )
        return camera

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"[ENABLE_CAMERA] Failed error: {e}", exc_info=True)
        realtime_log_service.add_log(
            "camera",
            "ERROR",
            f"Enable failed - ID {camera_id}: {e}",
            "error"
        )
        raise HTTPException(status_code=500, detail=f"Failed to enable camera: {e}")


def disable_camera(db: Session, camera_id: int):
    try:
        camera = db.query(Camera).filter(Camera.id == camera_id).first()
        if not camera:
            raise HTTPException(status_code=404, detail="Camera not found")

        camera.is_enabled = False
        db.commit()
        db.refresh(camera)
        realtime_log_service.add_log(
            "camera",
            "CAMERA",
            f"Camera disabled: ID {camera_id}",
            "success"
        )
        return camera

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"[DISABLE_CAMERA] Failed error: {e}", exc_info=True)
        realtime_log_service.add_log(
            "camera",
            "ERROR",
            f"Disable failed - ID {camera_id}: {e}",
            "error"
        )
        raise HTTPException(status_code=500, detail=f"Failed to disable camera: {e}")


def delete_camera(db: Session, camera_id: int):
    try:
        camera = db.query(Camera).filter(Camera.id == camera_id).first()
        if not camera:
            raise HTTPException(status_code=404, detail="Camera not found")

        # Stop camera hardware and stream immediately so no ghost stream persists
        try:
            from app.services.oak_camera_service import oak_camera_service
            logger.info(f"[DELETE_CAMERA] Stopping camera ID {camera_id} hardware & stream")
            oak_camera_service.stop_sync()
        except Exception as stop_err:
            logger.warning(f"[DELETE_CAMERA] Error stopping camera hardware: {stop_err}")

        db.delete(camera)
        db.commit()
        realtime_log_service.add_log(
            "camera",
            "CAMERA",
            f"Camera deleted: ID {camera_id}",
            "success"
        )
        return {"status": "success", "message": f"Camera {camera_id} deleted and stream stopped"}
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"[DELETE_CAMERA] Failed error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


def get_cameras(db: Session):
    return db.query(Camera).all()


def get_camera_config(db: Session):
    # 1. Prefer real enabled hardware cameras (exclude mock 127.0.0.1)
    real_cam = (
        db.query(Camera)
        .filter(
            Camera.ip_address.isnot(None),
            Camera.ip_address != "127.0.0.1",
            Camera.is_enabled == True,
        )
        .order_by(Camera.id.desc())
        .first()
    )
    if real_cam:
        return real_cam

    # 2. Fallback to any enabled camera
    enabled_cam = (
        db.query(Camera)
        .filter(Camera.is_enabled == True)
        .order_by(Camera.id.desc())
        .first()
    )
    if enabled_cam:
        return enabled_cam

    # 3. Fallback to newest camera
    return db.query(Camera).order_by(Camera.id.desc()).first()


import json
from app.core.app_paths import APP_DIR

_CONFIG_FILE = APP_DIR / "basic_config.json"


def _load_stored_config() -> dict:
    if _CONFIG_FILE.exists():
        try:
            with open(_CONFIG_FILE, "r") as f:
                stored = json.load(f)
            mode = (stored.get("inference") or {}).get("mode", "production")
            # Keep only the active inference setting. Legacy model counters,
            # output paths, and format flags are no longer part of this config.
            return {"inference": {"mode": mode}}
        except Exception:
            pass
    return {"inference": {"mode": "production"}}


def _save_stored_config(cfg: dict) -> None:
    try:
        with open(_CONFIG_FILE, "w") as f:
            json.dump(cfg, f, indent=2)
    except Exception as e:
        logger.warning(f"[CONFIG] Failed to write basic_config.json: {e}")


def get_inference_config(db: Session):
    cfg = _load_stored_config()
    return cfg.get("inference", {"mode": "production"})


def update_inference_mode(db: Session, mode: str):
    cfg = _load_stored_config()
    cfg.setdefault("inference", {})["mode"] = mode
    _save_stored_config(cfg)
    return {"message": "Inference mode updated", "mode": mode}


def update_basic_config(db: Session, data: BasicConfigUpdate):
    logger.info("[UPDATE_BASIC_CONFIG] Started")
    realtime_log_service.add_log(
        "system",
        "CONFIG",
        "Updating system configuration",
        "info"
    )

    try:
        # =========================================================
        # CAMERA
        # =========================================================
        camera = get_camera_config(db)

        if not camera:
            logger.info("[CONFIG] Creating Camera")

            if not data.camera or not data.camera.name:
                raise HTTPException(status_code=400, detail="Camera name is required")

            camera_data = data.camera.model_dump(exclude_unset=True)
            camera = Camera(**camera_data)
            db.add(camera)

        else:
            if data.camera:
                logger.info("[CONFIG] Updating Camera")

                cam_data = data.camera.model_dump(exclude_unset=True)
                for key, value in cam_data.items():
                    setattr(camera, key, value)
                if "recording_video_path" in cam_data:
                    from app.core.app_paths import set_configured_storage_dir
                    set_configured_storage_dir(cam_data["recording_video_path"])

        if camera.exposure is None:
            camera.exposure = 8
        if camera.gain is None:
            camera.gain = 400
        if camera.focus is None or camera.focus == 0:
            camera.focus = 120
        if camera.auto_exposure is None:
            camera.auto_exposure = False
        if camera.auto_focus is None:
            camera.auto_focus = False

        # =========================================================
        # INFERENCE MODE
        # =========================================================
        cfg = _load_stored_config()
        if data.inference:
            cfg.setdefault("inference", {}).update(data.inference.model_dump(exclude_unset=True))
        _save_stored_config(cfg)

        db.commit()
        db.refresh(camera)

        logger.info("[UPDATE_BASIC_CONFIG] Success")
        realtime_log_service.add_log(
            "system",
            "CONFIG",
            "Configuration updated successfully",
            "success"
        )

        return get_basic_config(db)

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"[UPDATE_BASIC_CONFIG ERROR] {e}", exc_info=True)
        realtime_log_service.add_log(
            "system",
            "ERROR",
            "Configuration update failed",
            "error"
        )
        raise HTTPException(status_code=500, detail=str(e))


# =========================================================
# GET CONFIG
# =========================================================

def get_basic_config(db: Session):
    logger.info("[GET_BASIC_CONFIG] Fetching configs")
    realtime_log_service.add_log(
        "system",
        "CONFIG",
        "Fetching configuration",
        "info"
    )

    camera = get_camera_config(db)
    cfg = _load_stored_config()

    return {
        "camera": camera,
        "inference": cfg.get("inference", {"mode": "production"}),
    }

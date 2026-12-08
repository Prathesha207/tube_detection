from __future__ import annotations

import logging
from typing import Any, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("tube-roi")


#################### UI ROI validation ####################
def _segments_intersect(p1, p2, p3, p4) -> bool:
    """True if line segment (p1, p2) intersects with (p3, p4)."""
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])
    return ccw(p1, p3, p4) != ccw(p2, p3, p4) and ccw(p1, p2, p3) != ccw(p1, p2, p4)


def _is_self_intersecting(pts: np.ndarray) -> bool:
    n = len(pts)
    if n < 4:
        return False
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            c, d = pts[j], pts[(j + 1) % n]
            if _segments_intersect(a, b, c, d):
                return True
    return False


def roi_from_points(points: Any, frame_size: Optional[Tuple[int, int]] = None) -> Optional[np.ndarray]:
    """Validate and convert UI polygon points to an (N, 2) int32 array (None = full frame)."""
    if points is None or (isinstance(points, (list, tuple)) and len(points) == 0):
        return None
    if not isinstance(points, (list, tuple, np.ndarray)):
        raise ValueError("ROI points must be a list of [x, y] pairs")
    if len(points) < 3:
        raise ValueError(f"ROI polygon requires at least 3 points, got {len(points)}")

    try:
        arr = np.asarray(points, dtype=np.float64)
    except Exception as e:
        raise ValueError(f"Invalid ROI point coordinates: {e}") from e

    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"ROI points must have shape (N, 2), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("ROI points contain NaN or Inf values")

    pts_f32 = arr.astype(np.float32)
    area = cv2.contourArea(pts_f32)
    if area < 100.0:
        raise ValueError(f"ROI polygon area is too small ({area:.1f} px^2); draw a larger inspection region")

    _, _, w, h = cv2.boundingRect(pts_f32)
    if w < 10 or h < 10:
        raise ValueError(f"ROI bounding box too narrow ({w}x{h} px)")

    if _is_self_intersecting(arr):
        raise ValueError("ROI polygon edges cannot cross each other (self-intersecting)")

    if frame_size and frame_size[0] > 0 and frame_size[1] > 0:
        arr[:, 0] = arr[:, 0].clip(0, frame_size[0] - 1)
        arr[:, 1] = arr[:, 1].clip(0, frame_size[1] - 1)

    return np.round(arr).astype(np.int32)

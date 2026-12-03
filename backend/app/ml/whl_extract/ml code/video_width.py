r"""
video_width.py - tube width per colour over a whole video, in PIXELS and MILLIMETRES.

TWO MODES

  A. --trace-px N   (the "Z point" mode)
     For every tube that LEAVES the wrapper:
       1. exit point = where the tube mask crosses the wrapper's border
       2. follow the tube's centre line N px (ARC LENGTH, around bends) -> measure point
       3. width_px  = local width at that point: 2 * median(distance-to-edge) - 1 over
                      a short stretch of the centre line (+-measure_win px) around it
       4. Z         = median depth of the PAPER right next to the tube near that point
                      (ring --ring-inner..--ring-outer px outside the tube, within
                      --z-radius px of the point; other tubes and the wrapper excluded)
       5. width_mm  = width_px * (Z - tube radius) / fx_video
     Tube too short (hidden by a hand / another tube / image edge before N px) -> "SHORT",
     not used in the summary.

  B. no --trace-px  (old behaviour)
     whole-mask width of each tube (same method as eval_width.py), Z from the paper ring
     around the whole tube.

  fx_video = fx * video_width / calib_width   (fx = 1070.79 at 1920 px, from config.yaml)

    python video_width.py --video X_video.mp4 --trace-px 100
    python video_width.py --video X_video.mp4 --trace-px 80 --output traced.mp4
    python video_width.py --video X_video.mp4                       (whole tube, mode B)
    python video_width.py --video X_video.mp4 --no-depth            (pixels only)

  The depth video is found automatically: X_video.mp4 -> X_depth.mkv (or --depth-video).

needs: ultralytics, opencv-python, scikit-image, ffmpeg + ffprobe on PATH (for the depth video)
"""
import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

try:
    from skimage.morphology import skeletonize
    from skimage.graph import MCP_Geometric
except ImportError:
    raise SystemExit("scikit-image is missing -> pip install scikit-image")

DEF_MODEL = (r"C:/Users/EmageVision/Documents/training_results/26-11-2026_spark/"
             r"selected_weights/tube_colour_new_with_wrapper_best.pt")
CONF = {"white_tube": 0.30, "blue_tube": 0.30, "wrapper": 0.15}   # same as config.yaml class_conf

# camera_matrix from config.yaml (calibrated at 1920 x 1080)
FX, CALIB_W = 1070.789795, 1920


# ============================================================ small helpers
def _disk(r):
    r = max(int(r), 0)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def mask_box(mask):
    rows = np.flatnonzero(mask.any(1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(mask.any(0))
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def colour_of(name):
    return "white" if "white" in name else "blue"


# ============================================================ width (whole tube, mode B)
def tube_width(mask):
    """Median width (px) along the tube - identical to eval_width.py."""
    m = (mask > 0).astype(np.uint8)
    if m.sum() < 20:
        return float("nan")
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    d = dt[skeletonize(m > 0)]
    if d.size == 0:
        return float("nan")
    d = d[d >= 0.6 * np.median(d)]
    return float(2.0 * np.median(d) - 1.0)


# ============================================================ depth video
def probe_size(path, ffprobe="ffprobe"):
    """(width, height) of a video, from ffprobe, else OpenCV."""
    try:
        out = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0",
                              "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x",
                              str(path)], capture_output=True, text=True, check=True).stdout
        w, h = (int(v) for v in out.strip().splitlines()[0].split("x")[:2])
        return w, h
    except Exception:
        cap = cv2.VideoCapture(str(path))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if w > 0 and h > 0:
            return w, h
    raise SystemExit(f"cannot read the size of {path} (is ffprobe on PATH?)")


class DepthReader:
    """16-bit depth video -> one uint16 frame (raw units, OAK = mm) per read(), via ffmpeg.
    Frame N of the depth = frame N of the RGB video."""

    def __init__(self, path, ffmpeg="ffmpeg", ffprobe="ffprobe"):
        if shutil.which(ffmpeg) is None and not Path(ffmpeg).exists():
            raise SystemExit("ffmpeg not found - install it and put it on PATH, "
                             "or pass --ffmpeg C:\\...\\ffmpeg.exe")
        self.w, self.h = probe_size(path, ffprobe)
        self.n = self.w * self.h * 2
        self.frames_read = 0
        self.ended = False
        self.p = subprocess.Popen([ffmpeg, "-v", "error", "-i", str(path), "-f", "rawvideo",
                                   "-pix_fmt", "gray16le", "-"],
                                  stdout=subprocess.PIPE, bufsize=self.n * 2)

    def read(self):
        if self.ended:
            return None
        buf = self.p.stdout.read(self.n)
        if len(buf) < self.n:
            self.ended = True
            return None
        self.frames_read += 1
        return np.frombuffer(buf, np.uint16).reshape(self.h, self.w)

    def close(self):
        try:
            self.p.stdout.close()
            self.p.kill()
        except Exception:
            pass


def auto_depth_path(video):
    """<name>_video.mp4 -> <name>_depth.mkv next to it (or None)."""
    v = Path(video)
    stem = v.stem[:-len("_video")] if v.stem.lower().endswith("_video") else v.stem
    for cand in (v.with_name(stem + "_depth.mkv"), v.with_name(v.stem + "_depth.mkv")):
        if cand.exists():
            return cand
    return None


def ring_depth(depth, mask, block, inner, outer, dmin, dmax, point=None, radius=None, min_px=15):
    """Median raw depth of the PAPER ring inner..outer px outside `mask`, without the
    `block` pixels (tubes + wrapper). With point/radius: only the ring within `radius`
    px of `point` (x, y). -> (median raw depth or None, valid pixel count)."""
    H, W = mask.shape
    pad = outer + 2
    if point is not None:
        cx, cy = float(point[0]), float(point[1])
        R = int(np.ceil(radius)) + pad
        x0, y0 = max(int(cx) - R, 0), max(int(cy) - R, 0)
        x1, y1 = min(int(cx) + R + 1, W), min(int(cy) + R + 1, H)
    else:
        b = mask_box(mask)
        if b is None:
            return None, 0
        x0, y0 = max(b[0] - pad, 0), max(b[1] - pad, 0)
        x1, y1 = min(b[2] + pad, W), min(b[3] + pad, H)
    if x0 >= x1 or y0 >= y1:
        return None, 0
    m = mask[y0:y1, x0:x1].astype(np.uint8)
    ring = cv2.dilate(m, _disk(outer)).astype(bool) & ~cv2.dilate(m, _disk(inner)).astype(bool)
    if block is not None:
        ring &= ~block[y0:y1, x0:x1]
    if point is not None:
        yy, xx = np.mgrid[y0:y1, x0:x1]
        ring &= (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
    vals = depth[y0:y1, x0:x1][ring]
    vals = vals[(vals >= dmin) & (vals <= dmax)]
    if vals.size < min_px:
        return None, int(vals.size)
    return float(np.median(vals)), int(vals.size)


def tube_depth(depth, mask, dmin, dmax, point=None, radius=None, min_px=10):
    """Median raw depth ON the tube (only for comparison - clear tube is unreliable)."""
    m = cv2.erode(mask.astype(np.uint8), _disk(2)).astype(bool)
    if m.sum() < min_px:
        m = mask.astype(bool)
    if point is not None:
        H, W = m.shape
        yy, xx = np.ogrid[:H, :W]
        m = m & ((xx - point[0]) ** 2 + (yy - point[1]) ** 2 <= radius ** 2)
    vals = depth[m]
    vals = vals[(vals >= dmin) & (vals <= dmax)]
    return (float(np.median(vals)) if vals.size >= min_px else None), int(vals.size)


def width_mm_from(width_px, z_paper_mm, fx, radius_fix=True):
    """Pinhole: width_mm = width_px * Z / fx, with Z moved from the paper up to the tube centre."""
    if z_paper_mm is None or width_px is None or not np.isfinite(width_px):
        return None, None
    z = z_paper_mm
    if radius_fix:
        z = z_paper_mm - 0.5 * width_px * z_paper_mm / fx      # minus the tube radius in mm
    return float(width_px * z / fx), float(z)


# ============================================================ trace out of the wrapper (mode A)
def wrapper_zone(wrap, gap):
    """Wrapper mask -> (grown wrapper, its border ring, centre (x, y))."""
    g = max(int(round(gap)), 0)
    w8 = wrap.astype(np.uint8)
    grown = cv2.dilate(w8, _disk(g)) if g else w8
    ring = cv2.dilate(w8, _disk(g + 3)) & (1 - grown)
    ys, xs = np.nonzero(wrap)
    return grown.astype(bool), ring.astype(bool), (float(xs.mean()), float(ys.mean()))


def _smooth_path(pts, win):
    if win <= 1 or len(pts) < 3:
        return pts
    win = min(int(win) | 1, (len(pts) // 2) * 2 + 1)
    h = win // 2
    padded = np.pad(pts, ((h, h), (0, 0)), mode="edge")
    ker = np.ones(win, np.float32) / win
    out = np.stack([np.convolve(padded[:, i], ker, mode="valid") for i in range(2)], 1)
    out[0] = pts[0]
    return out


def _arc(pts):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def _walk(pts, cum, length):
    """Point at `length` px of arc along pts."""
    if length >= cum[-1]:
        return pts[-1].copy()
    if length <= 0:
        return pts[0].copy()
    i = int(np.searchsorted(cum, length))
    t = (length - cum[i - 1]) / max(cum[i] - cum[i - 1], 1e-9)
    return pts[i - 1] + t * (pts[i] - pts[i - 1])


def centre_path(piece, start_rc, center_weight=4.0, smooth=9):
    """Centre-line path (x, y) through `piece` (bool) from start_rc (row, col) to its far end."""
    # pad with background: OpenCV counts pixels OUTSIDE the image as foreground, so a piece
    # touching the crop border would get its biggest distance ON that border (path hugs the edge)
    dt = cv2.distanceTransform(np.pad(piece, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
    dmax = float(dt.max())
    if dmax <= 0:
        return None
    cost = np.where(piece, 1.0 + center_weight * (1.0 - dt / dmax), np.inf)
    mcp = MCP_Geometric(cost)
    cum, _ = mcp.find_costs([start_rc])
    cum = np.where(np.isfinite(cum), cum, -1)
    far = np.unravel_index(int(np.argmax(cum)), cum.shape)
    if cum[far] <= 0:
        return None
    rc = np.array(mcp.traceback(far), np.float32)
    return _smooth_path(rc[:, ::-1], smooth)


def trace_exits(tube, grown, ring, length, cfg):
    """Every exit of one tube mask out of the wrapper -> list of
    {"pts": full centre path (x, y) frame px, "dt": distance map crop, "off": crop origin}.
    The path goes a little PAST `length` so the width can be measured around that point."""
    H, W = tube.shape
    b = mask_box(tube)
    if b is None:
        return []
    x0, y0 = max(b[0] - 2, 0), max(b[1] - 2, 0)
    x1, y1 = min(b[2] + 2, W), min(b[3] + 2, H)
    if not ring[y0:y1, x0:x1].any():
        return []                                         # tube does not touch the wrapper
    tube_c = tube[y0:y1, x0:x1]
    outside = tube_c & ~grown[y0:y1, x0:x1]
    ring_c = ring[y0:y1, x0:x1]
    dt_tube = cv2.distanceTransform(np.pad(tube_c, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    need = length + cfg.measure_win + 5
    n, lab, stats, _ = cv2.connectedComponentsWithStats(outside.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < cfg.min_piece:
            continue
        px, py, pw, ph = (int(v) for v in stats[i, :4])
        piece = lab[py:py + ph, px:px + pw] == i
        touch = piece & ring_c[py:py + ph, px:px + pw]
        if touch.sum() < 2:
            continue
        nt, tl = cv2.connectedComponents(cv2.dilate(touch.astype(np.uint8), np.ones((5, 5), np.uint8)))
        for j in range(1, nt):
            cyx = np.argwhere((tl == j) & touch)
            if len(cyx) < 2:
                continue
            contact = cyx.mean(0)
            pr = np.argwhere(piece)
            s = pr[int(np.argmin(((pr - contact) ** 2).sum(1)))]
            R = int(need * 1.15) + 20                      # a path of arc `need` stays inside this square
            wy0, wx0 = max(int(s[0]) - R, 0), max(int(s[1]) - R, 0)
            win = piece[wy0:int(s[0]) + R + 1, wx0:int(s[1]) + R + 1]
            pts = centre_path(win, (int(s[0]) - wy0, int(s[1]) - wx0), cfg.center_weight, cfg.smooth)
            if pts is None or len(pts) < 2:
                continue
            pts = pts + np.array([x0 + px + wx0, y0 + py + wy0], np.float32)
            out.append({"pts": pts, "dt": dt_tube, "off": np.array([x0, y0], np.float32)})
    return out


def width_at(ex, length, win):
    """Local width (px) of the tube around `length` px along the trace:
    2 * median(distance to edge on the centre line, +-win px of arc) - 1  (same formula as eval_width)."""
    pts, dt, off = ex["pts"], ex["dt"], ex["off"]
    cum = _arc(pts)
    lo, hi = max(length - win, 0.0), min(length + win, cum[-1])
    vals = []
    for d in np.arange(lo, hi + 1e-6, 1.0):
        x, y = _walk(pts, cum, d) - off
        xi, yi = int(round(x)), int(round(y))
        patch = dt[max(yi - 1, 0):yi + 2, max(xi - 1, 0):xi + 2]   # 3x3 max: path may be 1 px off centre
        if patch.size:
            vals.append(float(patch.max()))
    vals = np.array([v for v in vals if v > 0])
    if vals.size < 3:
        return None
    vals = vals[vals >= 0.6 * np.median(vals)]
    return float(2.0 * np.median(vals) - 1.0)


def set_sides(exits, centre):
    """left/right (or up/down) = the direction the tube leaves in; top/bottom (or left/right)
    = which half of the wrapper it leaves from. e.g. 'right-top'."""
    if not exits:
        return
    v = np.array([e["dir"] for e in exits], np.float32)
    a = np.linalg.svd(v)[2][0] if len(v) >= 2 else v[0]
    horiz = abs(a[0]) >= abs(a[1])
    if (horiz and a[0] < 0) or (not horiz and a[1] < 0):
        a = -a
    for e in exits:
        main = ("right" if horiz else "down") if float(np.dot(e["dir"], a)) >= 0 else ("left" if horiz else "up")
        if horiz:
            half = "top" if e["start"][1] < centre[1] else "bottom"
        else:
            half = "left" if e["start"][0] < centre[0] else "right"
        e["side"] = f"{main}-{half}"


# ============================================================ one frame
def measure_frame(kept, wrap, depth, cfg, fx_video):
    """kept: [(class name, conf, bool mask)] tubes, wrap: bool wrapper mask (or None),
    depth: uint16 aligned to the frame (or None). -> (list of measurement dicts, wrapper_found)."""
    H, W = (kept[0][2].shape if kept else (wrap.shape if wrap is not None else (0, 0)))
    has_wrap = wrap is not None and wrap.any()
    wrap_grown = cv2.dilate(wrap.astype(np.uint8), _disk(cfg.wrapper_gap)).astype(bool) if has_wrap \
        else np.zeros((H, W), bool)
    block = wrap_grown.copy()                     # Z ring must be PAPER: no tube, no wrapper
    for _, _, m in kept:
        block |= m
    mm = 1000.0 * cfg.depth_scale
    out = []

    def add_depth(rec, m, point=None):
        if depth is None:
            return
        zr, nr = ring_depth(depth, m, block, cfg.ring_inner, cfg.ring_outer, cfg.depth_min,
                            cfg.depth_max, point, cfg.z_radius)
        zt, _ = tube_depth(depth, m, cfg.depth_min, cfg.depth_max, point, cfg.z_radius)
        z_paper = zr * mm if zr is not None else None
        wmm, zc = width_mm_from(rec["width_px"], z_paper, fx_video, not cfg.no_radius_fix)
        rec.update(z_paper_mm=round(z_paper, 1) if z_paper else None,
                   z_centre_mm=round(zc, 1) if zc else None,
                   z_tube_mm=round(zt * mm, 1) if zt is not None else None,
                   ring_px=nr,
                   mm_per_px=round(zc / fx_video, 4) if zc else None,
                   width_mm=round(wmm, 3) if wmm else None)

    if cfg.trace_px:                                             # ---- mode A: point after the wrapper
        if not has_wrap:
            return out, False
        grown, ring, centre = wrapper_zone(wrap, cfg.wrapper_gap)
        L = float(cfg.trace_px)
        for n, s, m in kept:
            for ex in trace_exits(m, grown, ring, L, cfg):
                pts = ex["pts"]
                cum = _arc(pts)
                total = float(cum[-1])
                ok = total >= L - 0.5                    # the trace reached N px along the tube
                at = min(L, total)
                p = _walk(pts, cum, at)
                q = _walk(pts, cum, min(30.0, max(total, 1.0)))
                d = q - pts[0]
                cut = int(np.searchsorted(cum, at))
                path = np.vstack([pts[:cut], p[None]])
                rec = {"cls": n, "colour": colour_of(n), "conf": round(s, 3),
                       "status": "OK" if ok else "SHORT", "trace_px": L,
                       "reached_px": round(at, 1),
                       "start": pts[0].copy(), "point": p, "path": path,
                       "dir": d / (np.linalg.norm(d) + 1e-9)}
                wpx = width_at(ex, at, cfg.measure_win)
                rec["width_px"] = round(wpx, 2) if wpx else None
                if wpx:
                    add_depth(rec, m, p)
                out.append(rec)
        set_sides(out, centre)
        return out, True

    for n, s, m in kept:                                         # ---- mode B: whole tube
        if cfg.outside_wrapper and has_wrap:
            m = m & ~wrap_grown
        wd = tube_width(m.astype(np.uint8))
        if np.isnan(wd):
            continue
        rec = {"cls": n, "colour": colour_of(n), "conf": round(s, 3), "status": "OK",
               "side": "whole", "width_px": round(wd, 2), "area_px": int(m.sum())}
        add_depth(rec, m)
        out.append(rec)
    return out, has_wrap


# ============================================================ drawing
TUBE_BGR = {"blue": (255, 140, 30), "white": (230, 230, 230)}


def draw(frame, recs, wrap, kept):
    vis = frame.copy()
    for _, _, m in kept:
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cs, -1, (0, 200, 0), 1, cv2.LINE_AA)
    if wrap is not None and wrap.any():
        cs, _ = cv2.findContours(wrap.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cs, -1, (0, 200, 255), 2, cv2.LINE_AA)
    for r in recs:
        if "path" not in r:
            continue
        col = (60, 60, 255) if r["status"] == "OK" else (0, 140, 255)
        p = r["path"].round().astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [p], False, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.polylines(vis, [p], False, col, 2, cv2.LINE_AA)
        sx, sy = (int(round(v)) for v in r["start"])
        ex, ey = (int(round(v)) for v in r["point"])
        cv2.circle(vis, (sx, sy), 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(vis, (ex, ey), 6, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(vis, (ex, ey), 5, TUBE_BGR.get(r["colour"], col), -1, cv2.LINE_AA)
        w = f"{r['width_mm']:.2f}mm" if r.get("width_mm") else (f"{r['width_px']:.1f}px" if r.get("width_px") else "w -")
        z = f" Z{r['z_centre_mm']:.0f}" if r.get("z_centre_mm") else ""
        txt = f"{r['colour']} {w}{z}" + ("" if r["status"] == "OK" else f" SHORT {r['reached_px']:.0f}px")
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        H, W = vis.shape[:2]
        tx = ex + 8 if ex + 8 + tw < W else ex - 8 - tw
        ty = min(max(ey - 8, th + 2), H - 4)
        cv2.putText(vis, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


WIN = "video_width  (space = pause | n = next | s = save | q = stop)"


def info_panel(vis, idx, total, cfg, meas, found, fv=None, verdicts=()):
    """Top-left panel: frame, mode, and the running median width per colour so far."""
    lines = [(f"FRAME {idx}" + (f" / {total}" if total else ""), (230, 230, 230)),
             ((f"trace {cfg.trace_px:g} px after wrapper" if cfg.trace_px else "whole tube")
              + ("" if found or not cfg.trace_px else "   NO WRAPPER"), (230, 230, 230))]
    ok = [m for m in meas if usable(m, cfg)]
    for col in ("white", "blue"):
        mm = [m["width_mm"] for m in ok if m["colour"] == col and m.get("width_mm")]
        px = [m["width_px"] for m in ok if m["colour"] == col and m.get("width_px")]
        if mm:
            txt = f"{col}: median {np.median(mm):.2f} mm  ({np.median(px):.1f} px, n={len(mm)})"
        elif px:
            txt = f"{col}: median {np.median(px):.1f} px  (n={len(px)})"
        else:
            txt = f"{col}: -"
        lines.append((txt, TUBE_BGR[col]))
    vcol = {"BLUE BIGGER": (255, 160, 40), "WHITE BIGGER": (255, 255, 255), "SAME": (200, 120, 255)}
    lines.append((verdict_text(fv), vcol.get(fv["verdict"], (180, 180, 180)) if fv else (150, 150, 150)))
    if verdicts:
        t = tally(verdicts)
        n = len(verdicts)
        lines.append((f"so far ({n} frames): blue bigger {t['BLUE BIGGER']}  white bigger "
                      f"{t['WHITE BIGGER']}  same {t['SAME']}", (60, 230, 60)))
    fs, th = 0.6, 1
    lh = cv2.getTextSize("Ag", cv2.FONT_HERSHEY_SIMPLEX, fs, th)[0][1] + 10
    wmax = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, fs, th)[0][0] for t, _ in lines)
    x0, y0, x1, y1 = 8, 8, 8 + wmax + 20, 8 + lh * len(lines) + 10
    sub = vis[y0:y1, x0:x1]
    vis[y0:y1, x0:x1] = cv2.addWeighted(sub, 0.25, np.full_like(sub, 20), 0.75, 0)
    for i, (t, c) in enumerate(lines):
        cv2.putText(vis, t, (x0 + 10, y0 + 5 + lh * (i + 1) - 6), cv2.FONT_HERSHEY_SIMPLEX, fs, c, th, cv2.LINE_AA)


# ============================================================ white vs blue
def usable(m, cfg):
    return m["status"] == "OK" or (cfg.use_short and m["status"] == "SHORT")


def frame_verdict(recs, cfg):
    """ONE frame: median width of all white points vs all blue points -> who is bigger.
    Uses mm when both colours have mm, else px. None if a colour is missing."""
    use = [m for m in recs if usable(m, cfg)]
    for unit, key in (("mm", "width_mm"), ("px", "width_px")):
        v = {c: [m[key] for m in use if m["colour"] == c and m.get(key)] for c in ("white", "blue")}
        if v["white"] and v["blue"]:
            wv, bv = float(np.median(v["white"])), float(np.median(v["blue"]))
            big = "blue" if bv > wv else "white"
            ratio = max(wv, bv) / min(wv, bv)
            verdict = f"{big.upper()} BIGGER" if ratio >= cfg.min_ratio else "SAME"
            return {"white": wv, "blue": bv, "unit": unit, "ratio": ratio, "verdict": verdict,
                    "n_white": len(v["white"]), "n_blue": len(v["blue"])}
    return None


def verdict_text(v):
    if v is None:
        return "this frame: need a white AND a blue point"
    u = v["unit"]
    f = ".2f" if u == "mm" else ".1f"
    return (f"white {v['white']:{f}}{u}  blue {v['blue']:{f}}{u}  "
            f"x{v['ratio']:.2f}  -> {v['verdict']}")


def tally(verdicts):
    c = {"BLUE BIGGER": 0, "WHITE BIGGER": 0, "SAME": 0}
    for v in verdicts:
        c[v["verdict"]] += 1
    return c


# ============================================================ summary
def summarize(meas, n_frames, cfg, units):
    ok = [m for m in meas if usable(m, cfg)]
    for unit in units:
        key = "width_px" if unit == "px" else "width_mm"
        fmt = ".2f" if unit == "px" else ".3f"
        print("-" * 74)
        print(f"[{unit}] {'group':<20}{'n':>6}{'median':>10}{'p10':>9}{'p90':>9}{'spread':>9}")
        med = {}
        groups = [(c, None) for c in ("white", "blue")]
        sides = sorted({m.get("side") for m in ok if m.get("side") not in (None, "whole")})
        groups += [(c, s) for c in ("white", "blue") for s in sides]
        for col, side in groups:
            ws = np.array([m[key] for m in ok if m["colour"] == col and m.get(key)
                           and (side is None or m.get("side") == side)], float)
            label = col if side is None else f"  {col} {side}"
            if ws.size == 0:
                if side is None:
                    print(f"[{unit}] {label:<20}{0:>6}   not seen")
                continue
            p10, p50, p90 = np.percentile(ws, [10, 50, 90])
            if side is None:
                med[col] = p50
            print(f"[{unit}] {label:<20}{ws.size:>6}{p50:>10{fmt}}{p10:>9{fmt}}{p90:>9{fmt}}{p90 - p10:>9{fmt}}")
        # per frame: one value per colour (median of its OK points; whole-tube mode: widest tube)
        per = {}
        for m in ok:
            if m.get(key):
                per.setdefault(m["frame"], {}).setdefault(m["colour"], []).append(m[key])
        agg = np.max if not cfg.trace_px else np.median
        both = [{c: agg(v) for c, v in d.items()} for d in per.values() if "white" in d and "blue" in d]
        if both:
            wb = sum(b["white"] > b["blue"] for b in both)
            bw = sum(b["blue"] > b["white"] for b in both)
            print(f"[{unit}] frames with both colours: {len(both)}   white wider {wb}   "
                  f"blue wider {bw}   equal {len(both) - wb - bw}")
        if len(med) == 2:
            big, small = max(med, key=med.get), min(med, key=med.get)
            ratio = med[big] / med[small] if med[small] > 0 else float("nan")
            v = f"{big.upper()} BIGGER" if ratio >= cfg.min_ratio else "SAME"
            print(f"[{unit}] median ratio {big}/{small} = {ratio:.3f} ({100 * (ratio - 1):.1f}%)   "
                  f"min_ratio {cfg.min_ratio}  ->  {v}")


# ============================================================ main
def ask_trace_px():
    """No --trace-px on the command line and a terminal is attached -> ask the user."""
    if not sys.stdin.isatty():
        return None
    try:
        s = input("trace distance after the wrapper in px (e.g. 100, Enter = whole tube): ").strip()
    except EOFError:
        return None
    s = s.lower().removesuffix("px").strip()
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        raise SystemExit(f"trace px must be a number, got {s!r}")
    if v < 0:
        raise SystemExit("trace px must be 0 or positive")
    return v or None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--model", default=DEF_MODEL)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.30, help="conf for tube classes not in CONF")
    ap.add_argument("--step", type=int, default=1, help="use every N-th frame")
    ap.add_argument("--min-ratio", type=float, default=1.10, help="median ratio to call one BIGGER")
    ap.add_argument("--device", default="0")
    ap.add_argument("--csv", default=None, help="one row per measurement (default: next to the video)")
    ap.add_argument("--output", default=None, help="annotated .mp4 with the traces + measure points")
    ap.add_argument("--use-short", action="store_true",
                    help="also use SHORT points (tube hidden before N px: measured at the last visible point)")
    ap.add_argument("--preview", action="store_true",
                    help="live window. Keys: space = pause/play, n = next frame (paused), "
                         "s = save frame as .png, q = stop (summary of the frames so far)")
    # trace
    ap.add_argument("--trace-px", type=float, default=None,
                    help="follow each tube this many px out of the wrapper and measure THERE "
                         "(not given: asked in the terminal; 0 = whole tube)")
    ap.add_argument("--measure-win", type=float, default=10,
                    help="width = median over +-this many px of centre line around the point")
    ap.add_argument("--wrapper-gap", type=int, default=4, help="px the wrapper mask is grown by")
    ap.add_argument("--min-piece", type=int, default=40, help="px: smaller tube pieces outside the wrapper are ignored")
    ap.add_argument("--center-weight", type=float, default=4.0)
    ap.add_argument("--smooth", type=int, default=9)
    ap.add_argument("--outside-wrapper", action="store_true",
                    help="whole-tube mode: measure only the part outside the wrapper")
    # depth
    ap.add_argument("--depth-video", default="auto",
                    help="aligned 16-bit depth video; auto = <name>_depth.mkv next to <name>_video.mp4")
    ap.add_argument("--no-depth", action="store_true", help="pixels only")
    ap.add_argument("--fx", type=float, default=FX, help="focal length in px at --calib-width")
    ap.add_argument("--calib-width", type=int, default=CALIB_W)
    ap.add_argument("--depth-scale", type=float, default=0.001, help="raw depth unit -> metres (OAK: mm)")
    ap.add_argument("--depth-min", type=float, default=100, help="raw depth below this = invalid")
    ap.add_argument("--depth-max", type=float, default=10000, help="raw depth above this = invalid")
    ap.add_argument("--ring-inner", type=int, default=3, help="px outside the tube where the paper ring starts")
    ap.add_argument("--ring-outer", type=int, default=10, help="px outside the tube where the paper ring ends")
    ap.add_argument("--z-radius", type=float, default=25,
                    help="trace mode: paper ring pixels within this many px of the point give Z")
    ap.add_argument("--no-radius-fix", action="store_true", help="use Z of the paper, not paper - tube radius")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--ffprobe", default="ffprobe")
    a = ap.parse_args()

    if a.trace_px is None:
        a.trace_px = ask_trace_px()
    a.trace_px = a.trace_px or None

    from ultralytics import YOLO
    model = YOLO(a.model)
    names = {int(k): v for k, v in model.names.items()}
    low = min([a.conf] + list(CONF.values()))
    if a.trace_px and not any("wrap" in n for n in names.values()):
        raise SystemExit(f"--trace-px needs a wrapper class, model classes are {names}")

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    suffix = f"_trace{a.trace_px:g}px" if a.trace_px else ""
    csv_path = Path(a.csv) if a.csv else Path(a.video).with_name(Path(a.video).stem + f"_width{suffix}.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- depth
    depth_path = None
    if not a.no_depth:
        depth_path = auto_depth_path(a.video) if a.depth_video.lower() == "auto" else Path(a.depth_video)
        if depth_path is not None and not Path(depth_path).exists():
            raise SystemExit(f"depth video not found: {depth_path}")
        if depth_path is None:
            print("[depth] no <name>_depth.mkv next to the video -> pixels only (pass --depth-video)")
    dr = DepthReader(depth_path, a.ffmpeg, a.ffprobe) if depth_path else None
    vw, vh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fx_video = a.fx * vw / a.calib_width
    print(f"[mode] {f'measure {a.trace_px:g} px along each tube after the wrapper' if a.trace_px else 'whole tube'}")
    if dr:
        print(f"[depth] {depth_path}  ({dr.w}x{dr.h}, video {vw}x{vh})")
        print(f"[depth] fx {a.fx:.2f} @ {a.calib_width}px -> fx_video {fx_video:.2f}   "
              f"ring {a.ring_inner}-{a.ring_outer}px" + (f" within {a.z_radius:g}px of the point" if a.trace_px else "")
              + f"   radius fix {'off' if a.no_radius_fix else 'on'}")
        if abs(dr.w / dr.h - vw / vh) > 0.01:
            print("[depth] WARNING depth and RGB have a different aspect ratio - "
                  "they are probably NOT aligned, mm will be wrong")
        elif (dr.w, dr.h) != (vw, vh):
            print("[depth] depth is resized to the RGB size (nearest neighbour)")

    writer = None
    preview, paused = bool(a.preview), False
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
    if preview:
        print("[preview] keys: space = pause/play | n = next frame (paused) | s = save frame | q = stop")
    meas, verdicts, n_frames, no_wrap = [], [], 0, 0
    idx = -1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            depth = dr.read() if dr else None          # read EVERY frame so RGB and depth stay in step
            if idx % a.step:
                continue
            n_frames += 1
            h, w = frame.shape[:2]
            if depth is not None and depth.shape != (h, w):
                depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
            r = model.predict(frame, imgsz=a.imgsz, conf=low, retina_masks=True,
                              device=a.device, verbose=False)[0]
            kept, wrap = [], np.zeros((h, w), bool)
            if r.masks is not None:
                ms = r.masks.data.cpu().numpy() > 0.5
                cls = r.boxes.cls.cpu().numpy().astype(int)
                sc = r.boxes.conf.cpu().numpy()
                for m, c, s in zip(ms, cls, sc):
                    n = names[int(c)]
                    if s < CONF.get(n, a.conf):
                        continue
                    if m.shape != (h, w):
                        m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                    if "wrap" in n:
                        wrap |= m
                    elif "tube" in n:
                        kept.append((n, float(s), m))
            recs, found = measure_frame(kept, wrap, depth, a, fx_video)
            if a.trace_px and not found:
                no_wrap += 1
            for rec in recs:
                rec["frame"] = idx
            meas += recs
            fv = frame_verdict(recs, a)
            if fv:
                fv["frame"] = idx
                verdicts.append(fv)
            if a.output or preview:
                vis = draw(frame, recs, wrap, kept)
                info_panel(vis, idx, total, a, meas, found, fv, verdicts)
                if a.output:
                    if writer is None:
                        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
                        writer = cv2.VideoWriter(a.output, cv2.VideoWriter_fourcc(*"mp4v"), fps / a.step, (w, h))
                    writer.write(vis)
                if preview:
                    try:
                        s_ = min(1.0, 900 / h)
                        cv2.imshow(WIN, cv2.resize(vis, None, fx=s_, fy=s_) if s_ < 1 else vis)
                        key = cv2.waitKey(0 if paused else 1) & 0xFF
                        while True:
                            if key in (ord("q"), 27):
                                print(f"[preview] stopped at frame {idx} - summary of the frames so far")
                                raise StopIteration
                            if key == ord(" "):
                                paused = not paused
                            elif key == ord("s"):
                                shot = Path(a.video).with_name(f"{Path(a.video).stem}_frame{idx}.png")
                                cv2.imwrite(str(shot), vis)
                                print(f"[preview] saved {shot}")
                            if not paused:
                                break
                            key = cv2.waitKey(0) & 0xFF       # paused: wait for the next key
                            if key == ord("n"):               # n = next frame while paused
                                break
                    except cv2.error:
                        preview = False
                        print("[info] no GUI support in this OpenCV build (opencv-python-headless?) "
                              "- preview disabled. pip install opencv-python")
            if idx % 100 == 0:
                parts = [f"{m['colour']} {m.get('side', '')} "
                         + (f"{m['width_mm']:.2f}mm" if m.get("width_mm") else
                            (f"{m['width_px']:.1f}px" if m.get("width_px") else "-"))
                         + ("" if m["status"] == "OK" else f" SHORT {m['reached_px']:.0f}px") for m in recs]
                print(f"frame {idx}  " + ("  |  ".join(parts) if parts else
                                          ("no wrapper" if a.trace_px and not found else "no tubes")))
                print(f"           {verdict_text(fv)}")
    except StopIteration:
        pass
    finally:
        cap.release()
        if dr:
            dr.close()
        if writer is not None:
            writer.release()
        if preview:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

    if not meas:
        raise SystemExit("no measurements in the video" + (" (no wrapper / no tube leaving it?)" if a.trace_px else ""))

    # ---- CSV: one row per measurement
    rows = []
    for m in meas:
        row = {"frame": m["frame"], "cls": m["cls"], "colour": m["colour"], "side": m.get("side"),
               "status": m["status"], "conf": m["conf"]}
        if a.trace_px:
            row.update(trace_px=m["trace_px"], reached_px=m["reached_px"],
                       start_x=round(float(m["start"][0]), 1), start_y=round(float(m["start"][1]), 1),
                       point_x=round(float(m["point"][0]), 1), point_y=round(float(m["point"][1]), 1))
        for k in ("width_px", "area_px", "z_paper_mm", "z_centre_mm", "z_tube_mm", "ring_px",
                  "mm_per_px", "width_mm"):
            if k in m:
                row[k] = m[k]
        rows.append(row)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with csv_path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)

    # ---- summary
    print("\n" + "=" * 74)
    print(f"video {a.video}\nframes used {n_frames} (step {a.step})")
    if a.trace_px:
        n_ok = sum(m["status"] == "OK" for m in meas)
        short = [m["reached_px"] for m in meas if m["status"] == "SHORT"]
        print(f"trace {a.trace_px:g} px after the wrapper: {len(meas)} exits traced, {n_ok} OK, "
              f"{len(short)} SHORT ({'used' if a.use_short else 'not used'})   frames without wrapper: {no_wrap}")
        if short:
            rp = np.array([m["reached_px"] for m in meas], float)
            print(f"  how far the traces got: median {np.median(rp):.0f} px, p25 {np.percentile(rp, 25):.0f}, "
                  f"p75 {np.percentile(rp, 75):.0f}, max {rp.max():.0f}")
            if n_ok < 0.5 * len(meas):
                print(f"  -> most tubes are hidden / end before {a.trace_px:g} px: try "
                      f"--trace-px {max(int(np.percentile(rp, 50) // 10 * 10), 10)}  or add --use-short")
    if dr:
        print(f"depth {depth_path}  ({dr.frames_read} depth frames for {idx + 1} RGB frames)")
        if dr.frames_read < idx + 1:
            print("WARNING depth video is SHORTER than the RGB video - check the files are a pair")
    summarize(meas, n_frames, a, ("px", "mm") if dr else ("px",))
    if dr:
        zs = np.array([m["z_centre_mm"] for m in meas if m["status"] == "OK" and m.get("z_centre_mm")], float)
        no_z = sum(1 for m in meas if m["status"] == "OK" and m.get("width_px") and not m.get("z_centre_mm"))
        if zs.size:
            print(f"[mm] Z at the measure points: median {np.median(zs):.0f} mm (p10 {np.percentile(zs, 10):.0f}, "
                  f"p90 {np.percentile(zs, 90):.0f})  ->  1 px ~ {np.median(zs) / fx_video:.3f} mm")
        if no_z:
            print(f"[mm] {no_z} points had no valid paper depth next to them (no mm) - "
                  f"try --z-radius 40 or --ring-outer 15")
    # ---- per-frame white vs blue -> FINAL result
    frames_csv = csv_path.with_name(csv_path.stem.replace("_width", "_frames", 1) + ".csv")
    if verdicts:
        with frames_csv.open("w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["frame", "unit", "white", "blue", "n_white", "n_blue", "ratio", "verdict"])
            for v in verdicts:
                wr.writerow([v["frame"], v["unit"], round(v["white"], 3), round(v["blue"], 3),
                             v["n_white"], v["n_blue"], round(v["ratio"], 3), v["verdict"]])
    print("=" * 74)
    print("FINAL RESULT  (per frame: median of the white points vs median of the blue points)")
    if not verdicts:
        print("  no frame had a usable white AND blue point"
              + ("  -> lower --trace-px or add --use-short" if a.trace_px else ""))
    else:
        t = tally(verdicts)
        n = len(verdicts)
        unit = "mm" if all(v["unit"] == "mm" for v in verdicts) else (
            "px" if all(v["unit"] == "px" for v in verdicts) else "mm/px mixed")
        wmed = float(np.median([v["white"] for v in verdicts]))
        bmed = float(np.median([v["blue"] for v in verdicts]))
        for k in ("BLUE BIGGER", "WHITE BIGGER", "SAME"):
            print(f"  {k:<13} {t[k]:>6} frames  ({100 * t[k] / n:5.1f} %)")
        winner = max(t, key=t.get)
        rmed = max(wmed, bmed) / min(wmed, bmed)
        print(f"  median over frames: white {wmed:.3f} {unit}   blue {bmed:.3f} {unit}   ratio x{rmed:.3f}")
        print(f"  ==> {winner}   ({t[winner]} of {n} compared frames, {100 * t[winner] / n:.0f} %)")
        if t[winner] < 0.6 * n:
            print("  (less than 60 % agreement -> the difference is small / unsure; "
                  "check the preview and the min_ratio)")
        print(f"-> {frames_csv}")
    print("-" * 74)
    print(f"-> {csv_path}")
    if a.output:
        print(f"-> {a.output}")
    print("=" * 74)


if __name__ == "__main__":
    main()
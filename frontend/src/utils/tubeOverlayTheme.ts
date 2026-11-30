import type { TubeEntity, TubeMask, TubeTrace, TubeWrapper } from '../types';

export interface TubeVisualPalette {
  stroke: string;
  halo: string;
  boxBorder: string;
  boxShadow: string;
  maskBeforeFill: string;
  maskAfterFill: string;
  endHoverFill: string;
  swatchBg: string;
  swatchBorder: string;
}

export const TRACE_STYLE = {
  halo: 'rgba(15, 23, 42, 0.85)',
  core: '#2dd4bf', // Luminous Mint-Cyan for instant trace_px readability
  dotFill: '#2dd4bf',
  dotStroke: '#0f172a',
};

export function getTubePalette(tubeColor?: string | null, role?: string | null): TubeVisualPalette {
  const isBlue = String(tubeColor || '').toLowerCase() === 'blue';
  const isTail = String(role || '').toUpperCase() === 'TAIL';

  if (isBlue) {
    if (isTail) {
      return {
        stroke: '#22d3ee',
        halo: 'rgba(15, 23, 42, 0.78)',
        boxBorder: '#22d3ee',
        boxShadow: '0 0 0 1px rgba(15, 23, 42, 0.72), 0 0 6px rgba(34, 211, 238, 0.45)',
        maskBeforeFill: 'rgba(6, 182, 212, 0.12)',
        maskAfterFill: 'rgba(6, 182, 212, 0.08)',
        endHoverFill: 'rgba(34, 211, 238, 0.12)',
        swatchBg: 'rgba(6, 182, 212, 0.18)',
        swatchBorder: '#06b6d4',
      };
    }
    return {
      stroke: '#38bdf8',
      halo: 'rgba(15, 23, 42, 0.8)',
      boxBorder: '#0ea5e9',
      boxShadow: '0 0 0 1px rgba(15, 23, 42, 0.72), 0 0 7px rgba(14, 165, 233, 0.5)',
      maskBeforeFill: 'rgba(14, 165, 233, 0.16)',
      maskAfterFill: 'rgba(14, 165, 233, 0.10)',
      endHoverFill: 'rgba(56, 189, 248, 0.14)',
      swatchBg: 'rgba(14, 165, 233, 0.2)',
      swatchBorder: '#0ea5e9',
    };
  }

  // WHITE tube family: Crisp pearl/silver core with dark slate halo so it pops off white foam and beige wood
  if (isTail) {
    return {
      stroke: '#e2e8f0',
      halo: 'rgba(15, 23, 42, 0.88)',
      boxBorder: '#e2e8f0',
      boxShadow: '0 0 0 1px rgba(15, 23, 42, 0.82), 0 0 5px rgba(226, 232, 240, 0.45)',
      maskBeforeFill: 'rgba(203, 213, 225, 0.12)',
      maskAfterFill: 'rgba(203, 213, 225, 0.08)',
      endHoverFill: 'rgba(226, 232, 240, 0.12)',
      swatchBg: 'rgba(241, 245, 249, 0.9)',
      swatchBorder: '#334155',
    };
  }

  return {
    stroke: '#ffffff',
    halo: 'rgba(15, 23, 42, 0.9)',
    boxBorder: '#ffffff',
    boxShadow: '0 0 0 1px rgba(15, 23, 42, 0.85), 0 0 6px rgba(255, 255, 255, 0.55)',
    maskBeforeFill: 'rgba(248, 250, 252, 0.15)',
    maskAfterFill: 'rgba(248, 250, 252, 0.09)',
    endHoverFill: 'rgba(255, 255, 255, 0.14)',
    swatchBg: '#ffffff',
    swatchBorder: '#0f172a',
  };
}

/** Smooth closed polygon into quadratic Bezier spline so contours follow curved tubing cleanly. */
export function polygonToSmoothPath(points: number[][] | null | undefined): string {
  if (!points || points.length < 3) return '';
  if (points.length === 3) {
    return `M ${points[0][0]} ${points[0][1]} L ${points[1][0]} ${points[1][1]} L ${points[2][0]} ${points[2][1]} Z`;
  }

  const n = points.length;
  const startMidX = (points[n - 1][0] + points[0][0]) / 2;
  const startMidY = (points[n - 1][1] + points[0][1]) / 2;
  let d = `M ${startMidX.toFixed(1)} ${startMidY.toFixed(1)}`;

  for (let i = 0; i < n; i += 1) {
    const curr = points[i];
    const next = points[(i + 1) % n];
    const midX = (curr[0] + next[0]) / 2;
    const midY = (curr[1] + next[1]) / 2;
    d += ` Q ${curr[0].toFixed(1)} ${curr[1].toFixed(1)} ${midX.toFixed(1)} ${midY.toFixed(1)}`;
  }

  return `${d} Z`;
}

/** Smooth open polyline path (used for trace_px centerlines). */
export function polylineToSmoothPath(points: [number, number][] | null | undefined): string {
  if (!points || points.length < 2) return '';
  if (points.length === 2) {
    return `M ${points[0][0].toFixed(1)} ${points[0][1].toFixed(1)} L ${points[1][0].toFixed(1)} ${points[1][1].toFixed(1)}`;
  }

  let d = `M ${points[0][0].toFixed(1)} ${points[0][1].toFixed(1)}`;
  for (let i = 1; i < points.length - 1; i += 1) {
    const curr = points[i];
    const next = points[i + 1];
    const midX = (curr[0] + next[0]) / 2;
    const midY = (curr[1] + next[1]) / 2;
    d += ` Q ${curr[0].toFixed(1)} ${curr[1].toFixed(1)} ${midX.toFixed(1)} ${midY.toFixed(1)}`;
  }
  const last = points[points.length - 1];
  d += ` L ${last[0].toFixed(1)} ${last[1].toFixed(1)}`;
  return d;
}

export function getPolygonCentroid(points: number[][]): [number, number] | null {
  if (!points || points.length === 0) return null;
  let sx = 0;
  let sy = 0;
  for (const pt of points) {
    sx += pt[0];
    sy += pt[1];
  }
  return [sx / points.length, sy / points.length];
}

export interface ClassifiedTubeSegment {
  key: string;
  pathD: string;
  color: string;
  role: string | null;
  isAfterWrapper: boolean;
  matchedTubeId: string | null;
}

export interface MatchedTrace {
  key: string;
  pathD: string;
  startPt: [number, number];
  endPt: [number, number];
  color: string;
  matchedTubeId: string | null;
}

function getTubeCenterPx(tube: TubeEntity, frameWidth: number, frameHeight: number): [number, number] {
  return [
    ((tube.x + tube.width / 2) / 100) * frameWidth,
    ((tube.y + tube.height / 2) / 100) * frameHeight,
  ];
}

function findNearestTube(
  point: [number, number],
  tubes: TubeEntity[],
  colorHint: string | null | undefined,
  frameWidth: number,
  frameHeight: number,
  maxDistancePx?: number,
): TubeEntity | null {
  if (!tubes.length || frameWidth <= 0 || frameHeight <= 0) return null;
  const normalizedColor = String(colorHint || '').toLowerCase();
  const candidates = normalizedColor
    ? tubes.filter((t) => String(t.tube_color || '').toLowerCase() === normalizedColor)
    : tubes;
  const pool = candidates.length > 0 ? candidates : tubes;

  let best: TubeEntity | null = null;
  let bestDist = Infinity;
  for (const tube of pool) {
    const [tx, ty] = getTubeCenterPx(tube, frameWidth, frameHeight);
    const dist = Math.hypot(point[0] - tx, point[1] - ty);
    if (dist < bestDist) {
      bestDist = dist;
      best = tube;
    }
  }
  if (maxDistancePx !== undefined && bestDist > maxDistancePx) {
    return null;
  }
  return best;
}

/**
 * Classifies tube mask polygons into Before-Wrapper vs After-Wrapper segments relative to
 * wrapper -> tips vector, and matches each segment & trace path to its detected HEAD/TAIL end.
 */
export function buildTubeOverlayGeometry(
  tubeMasks: TubeMask[],
  traces: TubeTrace[] | null | undefined,
  wrapper: TubeWrapper | null | undefined,
  validTubes: TubeEntity[],
  frameWidth: number,
  frameHeight: number,
): { segments: ClassifiedTubeSegment[]; matchedTraces: MatchedTrace[] } {
  const wrapperCenter: [number, number] | null =
    wrapper?.center && wrapper.center.length === 2
      ? [wrapper.center[0], wrapper.center[1]]
      : wrapper?.polygon && wrapper.polygon.length >= 3
        ? getPolygonCentroid(wrapper.polygon)
        : null;

  let tipsAxis: [number, number] | null = null;
  if (wrapperCenter && validTubes.length > 0 && frameWidth > 0 && frameHeight > 0) {
    let sx = 0;
    let sy = 0;
    for (const t of validTubes) {
      const [cx, cy] = getTubeCenterPx(t, frameWidth, frameHeight);
      sx += cx;
      sy += cy;
    }
    const tipsAvgX = sx / validTubes.length;
    const tipsAvgY = sy / validTubes.length;
    const vx = tipsAvgX - wrapperCenter[0];
    const vy = tipsAvgY - wrapperCenter[1];
    if (Math.hypot(vx, vy) > 4) {
      tipsAxis = [vx, vy];
    }
  }

  const byDisplayId = new Map<string, TubeEntity>();
  for (const t of validTubes) {
    const key = String(t.displayId ?? (typeof t.id === 'string' && t.id.includes('-') ? t.id.split('-')[1] : t.id));
    if (key) byDisplayId.set(key, t);
  }

  const matchedTraces: MatchedTrace[] = [];
  const traceToTube = new Map<number, TubeEntity>();

  if (Array.isArray(traces)) {
    traces.forEach((tr, trIdx) => {
      if (!tr.path || tr.path.length < 2) return;
      const color = String(tr.tube_color || '').toLowerCase();
      let matched: TubeEntity | null = null;
      if (tr.tube_id != null) {
        matched = byDisplayId.get(String(tr.tube_id)) ?? null;
      }
      if (!matched) {
        const endPt = tr.path[tr.path.length - 1];
        const startPt = tr.path[0];
        const threshold = Math.max(frameWidth, frameHeight) * 0.14;
        matched =
          findNearestTube(endPt, validTubes, color, frameWidth, frameHeight, threshold) ??
          findNearestTube(startPt, validTubes, color, frameWidth, frameHeight, threshold);
      }
      if (matched && tr.tube_index != null) {
        traceToTube.set(tr.tube_index, matched);
      }
      matchedTraces.push({
        key: `trace-${tr.tube_id ?? tr.tube_index ?? trIdx}-${trIdx}`,
        pathD: polylineToSmoothPath(tr.path),
        startPt: tr.path[0],
        endPt: tr.path[tr.path.length - 1],
        color,
        matchedTubeId: matched?.id ?? null,
      });
    });
  }

  const segments: ClassifiedTubeSegment[] = [];
  tubeMasks.forEach((mask, maskIdx) => {
    if ((mask as any).held) return;
    const color = String(mask.tube_color || '').toLowerCase();
    if (color !== 'blue' && color !== 'white') return;
    const polys =
      mask.polygons && mask.polygons.length > 0
        ? mask.polygons
        : mask.polygon && mask.polygon.length >= 3
          ? [mask.polygon]
          : [];

    polys.forEach((poly, polyIdx) => {
      if (!poly || poly.length < 3) return;
      const pathD = polygonToSmoothPath(poly);
      if (!pathD) return;

      const centroid = getPolygonCentroid(poly);
      let isAfterWrapper = false;
      if (wrapperCenter && tipsAxis && centroid) {
        const dot = (centroid[0] - wrapperCenter[0]) * tipsAxis[0] + (centroid[1] - wrapperCenter[1]) * tipsAxis[1];
        isAfterWrapper = dot < 0;
      }

      let matched: TubeEntity | null = null;
      if (mask.id != null) {
        matched = byDisplayId.get(String(mask.id)) ?? null;
      }
      if (!matched && mask.index != null) {
        matched = traceToTube.get(mask.index) ?? null;
      }
      if (!matched && !isAfterWrapper && centroid) {
        // Match using nearest polygon vertex or centroid so long tubes pair accurately with their connected tip
        let closestPt = centroid;
        let minTipDist = Infinity;
        for (const t of validTubes) {
          if (String(t.tube_color || '').toLowerCase() !== color) continue;
          const [tx, ty] = getTubeCenterPx(t, frameWidth, frameHeight);
          for (const pt of poly) {
            const d = Math.hypot(pt[0] - tx, pt[1] - ty);
            if (d < minTipDist) {
              minTipDist = d;
              closestPt = [pt[0], pt[1]];
            }
          }
        }
        matched = findNearestTube(closestPt, validTubes, color, frameWidth, frameHeight);
      }

      segments.push({
        key: `seg-${color}-${mask.index ?? maskIdx}-${polyIdx}`,
        pathD,
        color,
        role: matched?.role ?? null,
        isAfterWrapper,
        matchedTubeId: matched?.id ?? null,
      });
    });
  });

  return { segments, matchedTraces };
}


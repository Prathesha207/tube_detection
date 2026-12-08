import { TubeEntity } from '../types';

/** Convert the wheel's native pixel boxes to canvas percentages for rendering. */
export const mapDetectionsToTubes = (data: any): TubeEntity[] => {
  const frameWidth = Number(data?.video_width);
  const frameHeight = Number(data?.video_height);
  if (!Array.isArray(data?.detections) || frameWidth <= 0 || frameHeight <= 0) return [];

  // Detections arrive sorted from HeadTailAnalyzer v4.0.5 (HEAD, TAIL, ascending id);
  // keep a defensive sort for any older payloads.
  const sortedDetections = [...data.detections].sort((a: any, b: any) => {
    const roleA = String(a.role || '').toUpperCase();
    const roleB = String(b.role || '').toUpperCase();
    if (roleA !== roleB) {
      return roleA === 'HEAD' ? -1 : 1;
    }
    return (Number(a.id) || 0) - (Number(b.id) || 0);
  });

  return sortedDetections.flatMap((d: any): TubeEntity[] => {
    const bbox = d?.bbox;
    if (
      !Array.isArray(bbox) ||
      bbox.length !== 4 ||
      d.id == null ||
      !d.role ||
      d.held ||
      d.status === 'COASTED'
    ) return [];
    const [x, y, width, height] = bbox.map(Number);
    if (![x, y, width, height].every(Number.isFinite)) return [];

    const role = String(d.role);
    const status = typeof d.status === 'string' ? d.status : undefined;
    const zMm = typeof d.z_mm === 'number'
      ? d.z_mm
      : (typeof d.z_m === 'number' ? d.z_m * 1000 : null);

    return [{
      id: `${role}-${d.id}`,
      displayId: String(d.id),
      role,
      label: role === 'HEAD' ? 'Head End' : role === 'TAIL' ? 'Tail End' : role,
      class: typeof d.class === 'string' ? d.class : role,
      class_now: typeof d.class_now === 'string' ? d.class_now : undefined,
      class_share: typeof d.class_share === 'number' ? d.class_share : undefined,
      tube_color: typeof d.tube_color === 'string' ? d.tube_color : null,
      color_from: typeof d.color_from === 'string' ? d.color_from : null,
      sat: typeof d.sat === 'number' ? d.sat : null,
      sat_now: typeof d.sat_now === 'number' ? d.sat_now : null,
      polygon: Array.isArray(d.polygon) ? d.polygon : null,
      center: Array.isArray(d.center) && d.center.length >= 2 ? [Number(d.center[0]), Number(d.center[1])] : undefined,
      status,
      held: Boolean(d.held),
      confidence: typeof d.conf === 'number' ? d.conf : undefined,
      x: (x / frameWidth) * 100,
      y: (y / frameHeight) * 100,
      width: (width / frameWidth) * 100,
      height: (height / frameHeight) * 100,
      width_px: typeof d.width_px === 'number' ? d.width_px : null,
      width_mm: typeof d.width_mm === 'number' ? d.width_mm : null,
      width_mm_depth: typeof d.width_mm_depth === 'number' ? d.width_mm_depth : null,
      z_m: typeof d.z_m === 'number' ? d.z_m : null,
      z_mm: zMm,
      xyz_m: Array.isArray(d.xyz_m) ? d.xyz_m : null,
      xyz_now_m: Array.isArray(d.xyz_now_m) ? d.xyz_now_m : null,
      depth_source: d.depth_source ?? null,
      width_now_px: typeof d.width_now_px === 'number' ? d.width_now_px : null,
      width_spread_px: typeof d.width_spread_px === 'number' ? d.width_spread_px : null,
      width_source: d.width_source ?? null,
      size: d.size ?? null,
    }];
  });
};

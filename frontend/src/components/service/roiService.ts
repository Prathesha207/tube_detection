/**
 * roiService.ts
 * =============
 * API client service for fetching and updating the inspection Region of Interest (ROI).
 */

import api from '../../lib/api';
import { Point } from '../../utils/roiUtils';

export interface RoiResponse {
  points: Point[];
  frame_width?: number | null;
  frame_height?: number | null;
}

export const roiService = {
  /**
   * Persist ROI points to backend and trigger atomic runtime hot-swap.
   */
  async saveRoi(
    points: Point[] | null,
    frameW?: number,
    frameH?: number,
    sessionId?: string,
    sourceType?: string
  ): Promise<{ status: string; message: string; points: Point[] }> {
    const payload = {
      points: points && points.length > 0 ? points : [],
      frame_width: frameW || null,
      frame_height: frameH || null,
      session_id: sessionId || null,
      source_type: sourceType || null,
    };
    const res = await api.post<{ status: string; message: string; points: Point[] }>('/roi', payload);
    return res.data;
  },
};

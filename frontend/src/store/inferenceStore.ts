import { create } from 'zustand';
import type { TubeDetection, TubeMask, TubeWrapper, TubeTrace } from '../types';
import { DEFAULT_TRACE_PX, MIN_TRACE_PX, MAX_TRACE_PX } from '../utils/constants';
import { loadSessionState, saveSessionState } from '../utils/sessionPersistence';

export function clampTracePx(value: unknown): number {
  const num = Number(value);
  if (!Number.isFinite(num) || num <= 0) return DEFAULT_TRACE_PX;
  return Math.min(MAX_TRACE_PX, Math.max(MIN_TRACE_PX, Math.round(num)));
}

export type { TubeDetection, TubeWrapper, TubeTrace };

export interface InferenceStats {
  session_id: string;
  status: string;
  frame?: number;
  frame_index?: number;
  frame_seq?: number;
  frames_processed: number;
  total_frames: number;
  progress: number;
  fps: number;
  model_fps?: number;
  latency_ms?: number;
  frame_time_ms?: number;
  depth?: boolean;

  // Tube ML fields from HeadTailAnalyzer v4.0.5:
  heads_count: number;
  tails_count: number;
  heads_visible?: number;
  tails_visible?: number;
  heads_total?: number;
  tails_total?: number;
  heads_peak?: number;
  tails_peak?: number;
  detections: TubeDetection[];
  tubes?: TubeMask[];
  tubes_count?: number;
  tube_counts?: Record<string, number>;
  tubes_total?: number;
  tube_totals?: Record<string, number>;
  class_counts?: Record<string, number>;
  class_totals?: Record<string, number>;
  bigger_tube: TubeDetection | null;
  wrapper?: TubeWrapper | null;
  traces?: TubeTrace[] | null;
  trace_px?: number | null;
  time_s?: number | null;

  video_width: number;
  video_height: number;
  original_filename: string | null;
  output_dir?: string;
  output_file?: string;
  reasons?: string[];
}

interface InferenceStoreState {
  stats: InferenceStats;
  isVideoLoading: boolean;
  tracePx: number;
  setTracePx: (px: number) => void;
  setVideoLoading: (loading: boolean) => void;
  setStats: (newStats: Partial<InferenceStats> & Record<string, any>) => void;
  replaceStats: (stats: InferenceStats) => void;
  resetStats: () => void;
  isRecording: boolean;
  setIsRecording: (recording: boolean) => void;
}

const initialStats: InferenceStats = {
  session_id: '',
  status: 'idle',
  frame: 0,
  frame_index: 0,
  frames_processed: 0,
  total_frames: 0,
  progress: 0,
  fps: 0,
  model_fps: 0,
  latency_ms: 0,
  frame_time_ms: 0,
  depth: false,
  heads_count: 0,
  tails_count: 0,
  heads_visible: 0,
  tails_visible: 0,
  heads_total: 0,
  tails_total: 0,
  heads_peak: 0,
  tails_peak: 0,
  detections: [],
  tubes: [],
  tubes_count: 0,
  tubes_total: 0,
  tube_counts: {},
  tube_totals: {},
  class_counts: {},
  class_totals: {},
  bigger_tube: null,
  wrapper: null,
  traces: [],
  trace_px: null,
  time_s: null,
  video_width: 0,
  video_height: 0,
  original_filename: null,
  reasons: [],
};

export const useInferenceStore = create<InferenceStoreState>((set) => ({
  stats: initialStats,
  isVideoLoading: false,
  tracePx: clampTracePx(loadSessionState()?.tracePx ?? DEFAULT_TRACE_PX),
  setTracePx: (px) => {
    const next = clampTracePx(px);
    saveSessionState({ tracePx: next });
    set({ tracePx: next });
  },
  isRecording: false,
  setIsRecording: (recording) => set({ isRecording: recording }),
  setVideoLoading: (loading) => set({ isVideoLoading: loading }),
  setStats: (newStats) => set((state) => {
    const rawLatency = newStats.latency_ms ?? newStats.metrics?.latency_ms;
    const rawFrameTime = newStats.frame_time_ms ?? newStats.metrics?.frame_time_ms;
    const latency_ms = rawLatency !== undefined && rawLatency !== null ? Number(rawLatency) : state.stats.latency_ms;
    const frame_time_ms = rawFrameTime !== undefined && rawFrameTime !== null
      ? Number(rawFrameTime)
      : (rawLatency !== undefined && rawLatency !== null ? Number(rawLatency) : state.stats.frame_time_ms);

    const hasOverlayPayload =
      'detections' in newStats || 'tubes' in newStats || 'wrapper' in newStats || 'traces' in newStats;

    // Never let a base64 image string on `data.frame` overwrite integer `stats.frame`.
    const incomingFrameNum =
      typeof newStats.frame_index === 'number'
        ? newStats.frame_index
        : (typeof newStats.frame === 'number' ? newStats.frame : state.stats.frame);

    const { frame: _rawFrameField, ...restStats } = newStats;

    return {
      stats: {
        ...state.stats,
        ...restStats,
        frame: incomingFrameNum,
        frame_index: incomingFrameNum,
        wrapper: hasOverlayPayload ? (newStats.wrapper ?? null) : state.stats.wrapper,
        traces: hasOverlayPayload ? (newStats.traces ?? []) : state.stats.traces,
        tubes: hasOverlayPayload ? (newStats.tubes ?? []) : state.stats.tubes,
        detections: hasOverlayPayload ? (newStats.detections ?? []) : state.stats.detections,
        latency_ms,
        frame_time_ms,
      },
    };
  }),
  replaceStats: (stats) => set({ stats }),
  resetStats: () => set({ stats: initialStats }),
}));

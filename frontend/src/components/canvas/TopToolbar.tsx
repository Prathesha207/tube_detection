import React from 'react';
import { Minimize2, Expand, Loader2, Target, Camera } from 'lucide-react';
import type { AnomalyStatus } from '../../types';
import { useInferenceStore } from '../../store/inferenceStore';

interface TopToolbarProps {
  isRunning: boolean;
  isPaused?: boolean;
  hasActiveVideo: boolean;
  feedMode: 'raw' | 'depth' | 'blend' | 'inference';
  onFeedModeChange: (mode: 'raw' | 'depth' | 'blend' | 'inference') => void;
  isFullscreen: boolean;
  onToggleFullscreen: () => void;
  backendStatus?: string;
  isCameraSource: boolean;
  isVideoSource: boolean;
  anomalyStatus: AnomalyStatus;
  isStreaming: boolean;
  framesProcessed?: number;
  isRoiActive?: boolean;
  onToggleRoi?: () => void;
  onTakeSnapshot?: () => void;
}


export const TopToolbar: React.FC<TopToolbarProps> = ({
  isRunning,
  isPaused = false,
  hasActiveVideo,
  feedMode,
  onFeedModeChange,
  isFullscreen,
  onToggleFullscreen,
  backendStatus,
  isCameraSource,
  isVideoSource,
  anomalyStatus,
  isStreaming,
  framesProcessed = 0,
  isRoiActive = false,
  onToggleRoi,
  onTakeSnapshot,
}) => {
  const frameTimeMs = useInferenceStore((state) => state.stats.frame_time_ms ?? state.stats.latency_ms);
  const modelFps = useInferenceStore((state) => state.stats.model_fps);
  const storeStatus = useInferenceStore((state) => state.stats.status);
  const effectiveStatus = backendStatus || storeStatus;
  const isMediaActive = isRunning || isPaused || hasActiveVideo || (isCameraSource && isStreaming);
  if (!isMediaActive) return null;

  const hasInferenceResult = framesProcessed > 0 || (anomalyStatus.headsCount ?? 0) > 0 || (anomalyStatus.tailsCount ?? 0) > 0;
  const showInferenceStatus = isRunning || isPaused || hasInferenceResult;

  return (
    <div className="absolute top-0 left-0 right-0 p-2 sm:p-3 flex items-center justify-between gap-2 pointer-events-none z-30 max-w-full overflow-hidden">
      {/* Top-Left Corner: Real-Time Status Badge or Live Stream Indicator */}
      <div className="pointer-events-auto flex items-center gap-2 min-w-0 shrink-0">
        {!isRoiActive && (
          showInferenceStatus ? (
            <div className="flex items-center h-7 sm:h-8 px-2.5 sm:px-3 rounded-xl bg-[var(--bg-card)]/95 backdrop-blur-md border border-[var(--border-color)] shadow-xs shrink-0 select-none">
              {(anomalyStatus.message === 'LOADING MODEL' || effectiveStatus === 'LOADING_MODEL') ? (
                <div className="flex items-center gap-1.5 text-amber-500 font-bold text-xs sm:text-sm animate-pulse">
                  <Loader2 className="w-3.5 h-3.5 animate-spin text-amber-500 shrink-0" />
                  <span>LOADING MODEL...</span>
                </div>

              ) : (isRunning || isPaused) ? (
                <div className="flex items-center gap-2 font-bold text-xs sm:text-sm">
                  {isPaused ? (
                    <div className="flex items-center gap-1.5 text-amber-500">
                      <span className="w-2 h-2 rounded-full bg-amber-500 shrink-0" />
                      <span>PAUSED</span>
                    </div>
                  ) : (!frameTimeMs || Number(frameTimeMs) <= 0) ? (
                    <div className="flex items-center gap-1.5 text-sky-400 font-bold">
                      <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
                      <span>STARTING...</span>
                    </div>
                  ) : (
                    <div className="flex items-center gap-1.5 text-emerald-600 dark:text-emerald-400">
                      <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse shrink-0 shadow-[0_0_6px_rgba(16,185,129,0.5)]" />
                      <span>LIVE</span>
                    </div>
                  )}
                  {frameTimeMs !== undefined && frameTimeMs !== null && Number(frameTimeMs) > 0 ? (
                    <span
                      className="inline-flex items-center px-1.5 sm:px-2 py-0.5 rounded-lg text-xs font-mono font-bold text-emerald-700 dark:text-emerald-300 bg-emerald-500/15 border border-emerald-500/35 shadow-xs"
                      title={modelFps ? `Model FPS: ${Number(modelFps).toFixed(1)}` : undefined}
                    >
                      {Number(frameTimeMs).toFixed(1)} ms
                    </span>
                  ) : null}
                </div>
              ) : (
                <div className="flex items-center gap-1.5 text-[var(--text-secondary)] font-bold text-xs sm:text-sm">
                  <span className="w-2 h-2 rounded-full bg-[var(--accent-pond)] shrink-0" />
                  <span>{anomalyStatus.message || 'STOPPED'}</span>
                </div>
              )}
            </div>
          ) : isCameraSource && isStreaming ? (
            <div className="flex items-center h-7 sm:h-8 px-2.5 sm:px-3 rounded-xl bg-[var(--bg-card)]/95 backdrop-blur-md border border-[var(--border-color)] shadow-xs shrink-0 select-none">
              <div className="flex items-center gap-1.5 text-sky-400 font-bold text-xs sm:text-sm">
                <span className="w-2 h-2 rounded-full bg-sky-400 animate-pulse shrink-0 shadow-[0_0_6px_rgba(56,189,248,0.6)]" />
                <span>LIVE STREAM</span>
              </div>
            </div>
          ) : null
        )}
      </div>

      {/* Top-Right Corner: Action Controls */}
      <div className="pointer-events-auto flex items-center gap-1 sm:gap-1.5 flex-nowrap justify-end shrink-0">
        {/* Feed toggle pill:
            Camera: [RAW | DEPTH | BLEND] (+ INFERENCE while running)
            Video:  [RAW | INFERENCE] while inference is running or results exist */}
        {!isRoiActive && (isCameraSource || (isVideoSource && (isRunning || hasInferenceResult))) && (
          <div className="flex items-center h-7 sm:h-8 p-0.5 rounded-xl bg-[var(--bg-card)]/95 backdrop-blur-md border border-[var(--border-color)] shadow-xs shrink-0 select-none">
            <button
              type="button"
              onClick={(e) => { e.currentTarget.blur(); onFeedModeChange('raw'); }}
              title={isCameraSource ? "Raw RGB stream from camera" : "Raw video frames without inference overlay"}
              className={`h-6 sm:h-7 px-2 sm:px-2.5 rounded-lg text-[10px] sm:text-xs font-bold tracking-wide flex items-center justify-center cursor-pointer transition-all touch-manipulation select-none ${feedMode === 'raw'
                ? 'bg-[var(--btn-primary-bg)] text-[var(--btn-primary-text)] shadow-xs scale-100'
                : 'text-[var(--text-primary)] hover:bg-[var(--btn-secondary-hover)]'
                }`}
            >
              RAW
            </button>
            {isCameraSource && (
              <>
                <button
                  type="button"
                  onClick={(e) => { e.currentTarget.blur(); onFeedModeChange('depth'); }}
                  title="Live Stereo Depth stream (Turbo colormap)"
                  className={`h-6 sm:h-7 px-2 sm:px-2.5 rounded-lg text-[10px] sm:text-xs font-bold tracking-wide flex items-center justify-center cursor-pointer transition-all touch-manipulation select-none ${feedMode === 'depth'
                    ? 'bg-cyan-500 text-white shadow-xs scale-100 shadow-[0_0_8px_rgba(6,182,212,0.4)]'
                    : 'text-[var(--text-primary)] hover:bg-[var(--btn-secondary-hover)]'
                    }`}
                >
                  DEPTH
                </button>
                <button
                  type="button"
                  onClick={(e) => { e.currentTarget.blur(); onFeedModeChange('blend'); }}
                  title="Ghost Blend: 50% RGB + 50% Aligned Depth overlay to verify pixel sync"
                  className={`h-6 sm:h-7 px-2 sm:px-2.5 rounded-lg text-[10px] sm:text-xs font-bold tracking-wide flex items-center justify-center cursor-pointer transition-all touch-manipulation select-none ${feedMode === 'blend'
                    ? 'bg-purple-600 text-white shadow-xs scale-100 shadow-[0_0_8px_rgba(147,51,234,0.4)]'
                    : 'text-[var(--text-primary)] hover:bg-[var(--btn-secondary-hover)]'
                    }`}
                >
                  BLEND
                </button>
              </>
            )}
            {/* INFERENCE button: active during inference (or when results/pause remain on canvas) */}
            {(isRunning || isPaused || (isVideoSource && hasInferenceResult)) && (
              <button
                type="button"
                onClick={(e) => { e.currentTarget.blur(); onFeedModeChange('inference'); }}
                title="Live YOLO detection & width measurement overlay"
                className={`h-6 sm:h-7 px-2 sm:px-2.5 rounded-lg text-[10px] sm:text-xs font-bold tracking-wide flex items-center justify-center cursor-pointer transition-all touch-manipulation select-none ${feedMode === 'inference'
                  ? 'bg-[var(--btn-primary-bg)] text-[var(--btn-primary-text)] shadow-xs scale-100'
                  : 'text-[var(--text-primary)] hover:bg-[var(--btn-secondary-hover)]'
                  }`}
              >
                INFERENCE
              </button>
            )}
          </div>
        )}

        {/* ROI Region of Interest Mask Toggle: Only displayed during active INFERENCE (or on video) */}
        {onToggleRoi && (isRunning || !isCameraSource) && (
          <button
            onClick={(e) => { e.currentTarget.blur(); onToggleRoi(); }}
            aria-label={isRoiActive ? "Close ROI Mask Editor" : "Open ROI Mask Editor"}
            title={isRoiActive ? "Close ROI Mask Editor (🎯)" : "Region of Interest Mask Editor (🎯)"}
            className={`w-7 sm:w-8 h-7 sm:h-8 flex items-center justify-center rounded-xl backdrop-blur-md border active:scale-95 shrink-0 shadow-xs cursor-pointer transition-all ${isRoiActive
              ? 'bg-cyan-500/25 border-cyan-400 text-cyan-300 shadow-[0_0_10px_rgba(6,182,212,0.5)] ring-1 ring-cyan-400/50'
              : 'bg-[var(--btn-secondary-bg)] border-[var(--btn-secondary-border)] text-[var(--text-primary)] hover:text-cyan-400 hover:bg-[var(--btn-secondary-hover)] hover:border-cyan-500/30'
              }`}
          >
            <Target className={`w-4 h-4 transition-transform ${isRoiActive ? 'scale-110 text-cyan-300' : 'text-[var(--text-primary)] dark:text-white'}`} />
          </button>
        )}

        {/* Frame Screenshot Button: Displayed when camera is streaming/running */}
        {onTakeSnapshot && !isRoiActive && isCameraSource && (isStreaming || isRunning || isPaused) && (
          <button
            type="button"
            onClick={(e) => { e.currentTarget.blur(); onTakeSnapshot(); }}
            aria-label="Take Frame Screenshot"
            title="Capture Frame Screenshot (S)"
            className="w-7 sm:w-8 h-7 sm:h-8 flex items-center justify-center rounded-xl bg-[var(--btn-secondary-bg)] backdrop-blur-md border border-[var(--btn-secondary-border)] text-[var(--text-primary)] hover:text-emerald-400 hover:bg-[var(--btn-secondary-hover)] hover:border-emerald-500/30 active:scale-95 shrink-0 shadow-xs cursor-pointer transition-all"
          >
            <Camera className="w-4 h-4 text-[var(--text-primary)] dark:text-white" />
          </button>
        )}

        {/* Fullscreen Button */}
        <button
          type="button"
          onClick={(e) => { e.currentTarget.blur(); onToggleFullscreen(); }}
          aria-label={isFullscreen ? "Exit Fullscreen" : "Enter Fullscreen"}
          title={isFullscreen ? "Exit Fullscreen" : "Enter Fullscreen"}
          className="w-7 sm:w-8 h-7 sm:h-8 flex items-center justify-center rounded-xl bg-[var(--btn-secondary-bg)] backdrop-blur-md border border-[var(--btn-secondary-border)] text-[var(--text-primary)] hover:text-white hover:bg-[var(--btn-secondary-hover)] active:scale-95 shrink-0 shadow-xs cursor-pointer"
        >
          {isFullscreen ? (
            <Minimize2 className="w-4 h-4 text-[var(--text-primary)] dark:text-white" />
          ) : (
            <Expand className="w-4 h-4 text-[var(--text-primary)] dark:text-white" />
          )}
        </button>
      </div>
    </div>
  );
};

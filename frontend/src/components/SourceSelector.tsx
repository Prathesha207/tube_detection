import React from 'react';
import { StreamSourceType } from '../types';
import { Video, Camera, Play, Pause, Square, Loader2, Trash2, Disc, Clock } from 'lucide-react';
import { useInferenceStore } from '../store/inferenceStore';
import { NumberStepper } from './ui';
import { getApiBaseUrl } from '../lib/api';
import { cameraService } from './service/cameraService';
import { DEFAULT_TRACE_PX, MIN_TRACE_PX, MAX_TRACE_PX } from '../utils/constants';

const formatTime = (totalSeconds: number = 0) => {
  const mins = Math.floor(totalSeconds / 60);
  const secs = totalSeconds % 60;
  return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
};

interface SourceSelectorProps {
  sourceType: StreamSourceType;
  onSourceChange: (type: StreamSourceType) => void;
  videoSessionId?: string | null;
  hasActiveVideo?: boolean;
  onClearCustomVideo?: () => void;

  isRunning?: boolean;
  isPaused?: boolean;
  isStarting?: boolean;
  isRecording?: boolean;
  isSavingRecording?: boolean;
  recordingDuration?: number;
  onToggleRecording?: () => void;
  onToggleRunning?: () => void;
  onStopInference?: () => void;
  onResumeInference?: () => void;
  onRequestSwitchMode?: (type: StreamSourceType) => void;
  isStreaming?: boolean;
  onStartStream?: () => void;
  onStopStream?: () => void;
  isCameraConnected?: boolean;
  cameraStartingState?: 'idle' | 'waking_camera' | 'waiting_frame' | 'ready';
}

export const SourceSelector: React.FC<SourceSelectorProps> = ({
  sourceType,
  onSourceChange,
  videoSessionId,
  hasActiveVideo = false,
  onClearCustomVideo,
  isRunning = false,
  isPaused = false,
  isStarting = false,
  isRecording = false,
  isSavingRecording = false,
  recordingDuration = 0,
  onToggleRecording,
  onToggleRunning,
  onStopInference,
  onResumeInference,
  onRequestSwitchMode,
  isStreaming = false,
  onStartStream,
  onStopStream,
  isCameraConnected = false,
  cameraStartingState = 'ready',
}) => {
  const isVideoLoading = useInferenceStore((state) => state.isVideoLoading);
  const storeHeads = useInferenceStore((state) => state.stats.heads_count ?? 0);
  const storeTails = useInferenceStore((state) => state.stats.tails_count ?? 0);
  const tracePx = useInferenceStore((state) => state.tracePx);
  const setTracePx = useInferenceStore((state) => state.setTracePx);
  const [isStreamBusy, setIsStreamBusy] = React.useState(false);

  const isVideoMode = sourceType === 'sample-pond' || sourceType === 'uploaded-video';
  const isCameraMode = sourceType === 'oak-camera' || sourceType === 'webcam';
  const lastSyncedTraceRef = React.useRef<{ running: boolean; tracePx: number }>({
    running: isRunning,
    tracePx,
  });

  // Sync live trace_px adjustments immediately to the active backend session
  React.useEffect(() => {
    if (!isRunning) {
      lastSyncedTraceRef.current = { running: false, tracePx };
      return;
    }
    if (!lastSyncedTraceRef.current.running) {
      // Transitioned to running: start endpoint already sent tracePx
      lastSyncedTraceRef.current = { running: true, tracePx };
      return;
    }
    if (lastSyncedTraceRef.current.tracePx === tracePx) {
      return;
    }

    const timer = setTimeout(() => {
      lastSyncedTraceRef.current = { running: true, tracePx };
      if (isCameraMode) {
        cameraService.setTracePx(tracePx).catch(() => {});
      } else if (isVideoMode && videoSessionId) {
        fetch(
          `${getApiBaseUrl()}/video/trace_px/${videoSessionId}?trace_px=${encodeURIComponent(tracePx)}`,
          { method: 'POST' }
        ).catch(() => {});
      }
    }, 150);

    return () => clearTimeout(timer);
  }, [tracePx, isRunning, isCameraMode, isVideoMode, videoSessionId]);

  const handleSourceClick = (targetType: StreamSourceType) => {
    if (isRunning) return;
    if (onRequestSwitchMode) {
      onRequestSwitchMode(targetType);
    } else {
      onSourceChange(targetType);
    }
  };

  // Always show controls in video mode; in camera mode show if hardware is online
  const hasMediaToPlay = (isCameraMode && isCameraConnected) || isVideoMode;

  return (
    <div className="w-full flex-shrink-0">
      <div className="flex flex-wrap items-center justify-between gap-2 sm:gap-4 p-1.5 sm:p-3 rounded-2xl bg-[var(--bg-card)] border border-[var(--border-color)] shadow-sm">

        {/* Source Toggle Pills */}
        <div className="flex bg-[var(--bg-card-subtle)] p-0.5 sm:p-1 rounded-xl border border-[var(--border-color)] flex-shrink-0">
          <button
            disabled={isRunning}
            onClick={() => handleSourceClick('uploaded-video')}
            title={isRunning ? 'Stop inference before switching source' : 'Switch to Video File mode'}
            className={`flex items-center justify-center gap-1 sm:gap-2 px-2 sm:px-4 py-1.5 sm:py-2 rounded-lg text-xs font-bold transition-all ${
              isRunning ? 'opacity-50 cursor-not-allowed' : 'cursor-pointer'
            } ${sourceType === 'uploaded-video'
              ? 'bg-[var(--btn-primary-bg)] text-[var(--btn-primary-text)] shadow-xs'
              : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--btn-secondary-hover)]'
              }`}
          >
            <Video className="w-3.5 h-3.5 sm:w-4 sm:h-4" />
            <span>Video<span className="hidden sm:inline"> File</span></span>
          </button>

          <button
            disabled={isRunning}
            onClick={() => handleSourceClick('oak-camera')}
            title={isRunning ? 'Stop inference before switching source' : 'Switch to OAK Camera mode'}
            className={`flex items-center justify-center gap-1 sm:gap-2 px-2 sm:px-4 py-1.5 sm:py-2 rounded-lg text-xs font-bold transition-all ${
              isRunning ? 'opacity-50 cursor-not-allowed' : 'cursor-pointer'
            } ${sourceType === 'oak-camera'
              ? 'bg-[var(--btn-primary-bg)] text-[var(--btn-primary-text)] shadow-xs'
              : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--btn-secondary-hover)]'
              }`}
          >
            <Camera className="w-3.5 h-3.5 sm:w-4 sm:h-4" />
            <span>OAK<span className="hidden sm:inline"> Camera</span></span>
          </button>
        </div>

        {/* Global Tube Ends Count, Trace Input & Stream Controls */}
        <div className="flex flex-wrap items-center justify-end gap-1.5 sm:gap-3 flex-shrink-0 ml-auto">
          {/* Tube Ends Counter */}
          <div className="flex items-center gap-2 sm:gap-3 px-2.5 sm:px-3 py-1 sm:py-1.5 rounded-lg bg-[var(--bg-card)] border border-[var(--border-color)]">
            <div className="flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse" />
              <span className="text-[10px] sm:text-xs font-semibold text-[var(--text-secondary)]">Heads:</span>
              <span className="text-xs sm:text-sm font-bold font-mono text-[var(--text-primary)]">{storeHeads}</span>
            </div>
            <span className="text-xs text-[var(--border-color)]">•</span>
            <div className="flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
              <span className="text-[10px] sm:text-xs font-semibold text-[var(--text-secondary)]">Tails:</span>
              <span className="text-xs sm:text-sm font-bold font-mono text-[var(--text-primary)]">{storeTails}</span>
            </div>
          </div>

          {/* Wrapper Trace Distance Input (default 35px, increment up to 100px) */}
          <div
            className="flex items-center gap-1.5 px-2 sm:px-2.5 h-8 sm:h-9 rounded-xl bg-[var(--bg-card-subtle)] border border-[var(--border-color)]"
            title={`Trace length along tube out of wrapper in pixels (default: ${DEFAULT_TRACE_PX}px, range: ${MIN_TRACE_PX}–${MAX_TRACE_PX}px)`}
          >
            <span className="text-[10px] sm:text-xs font-semibold text-[var(--text-secondary)] whitespace-nowrap">
              Trace:
            </span>
            <NumberStepper
              value={tracePx}
              onChange={setTracePx}
              min={MIN_TRACE_PX}
              max={MAX_TRACE_PX}
              step={1}
              size="sm"
              suffix="px"
              ariaLabel="Trace pixels"
            />
          </div>

          {/* Stream Play/Stop Controls */}
          {hasMediaToPlay && (
            <div className="flex items-center gap-1 sm:gap-1.5 pl-1.5 sm:pl-4 border-l border-[var(--border-color)]">
              {isCameraMode && (cameraStartingState === 'waking_camera' || cameraStartingState === 'waiting_frame') ? (
                /* When Camera is Actively Waking up or Warming: provide busy state */
                <button
                  disabled
                  className="h-8 sm:h-9 flex items-center gap-1.5 px-3.5 sm:px-4 rounded-xl bg-amber-600/80 text-white font-bold text-[11px] sm:text-xs shadow-xs cursor-wait opacity-90 transition-all shrink-0"
                >
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  <span>{cameraStartingState === 'waking_camera' ? 'WAKING CAMERA...' : 'WARMING UP...'}</span>
                </button>
              ) : isStarting ? (
                /* When Starting inference: provide busy state */
                <button
                  disabled
                  className="h-8 sm:h-9 flex items-center gap-1.5 px-3.5 sm:px-4 rounded-xl bg-emerald-600/80 text-white font-bold text-[11px] sm:text-xs shadow-xs cursor-wait opacity-90 transition-all shrink-0"
                >
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  <span>STARTING...</span>
                </button>
              ) : isRunning ? (
                /* When Running: PAUSE (Space) + STOP INFERENCE */
                <div className="flex items-center gap-1 sm:gap-1.5">
                  <button
                    onClick={() => onToggleRunning?.()}
                    title="Pause inference (Space)"
                    className="h-8 sm:h-9 flex items-center gap-1 sm:gap-1.5 px-2.5 sm:px-3.5 rounded-xl bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-[11px] sm:text-xs shadow-xs active:scale-95 cursor-pointer transition-all"
                  >
                    <Pause className="w-3 h-3 sm:w-3.5 sm:h-3.5 fill-current" />
                    <span>PAUSE</span>
                  </button>
                  <button
                    onClick={() => {
                      if (onStopInference) onStopInference();
                      else if (onToggleRunning) onToggleRunning();
                    }}
                    title="Stop AI inference completely"
                    className="h-8 sm:h-9 flex items-center gap-1 sm:gap-1.5 px-2.5 sm:px-4 rounded-xl bg-rose-600 hover:bg-rose-500 text-white font-bold text-[11px] sm:text-xs shadow-xs active:scale-95 cursor-pointer transition-all"
                  >
                    <Square className="w-3 h-3 sm:w-3.5 sm:h-3.5 fill-current" />
                    <span>STOP<span className="hidden sm:inline"> INFERENCE</span></span>
                  </button>
                </div>
              ) : (
                /* When Paused / Stopped: provide RESUME/START INFERENCE (+ STOP when paused) */
                <div className="flex items-center gap-1 sm:gap-1.5">
                  <button
                    disabled={isCameraMode ? (!isCameraConnected || isStarting) : (isStarting || isVideoLoading)}
                    onClick={() => {
                      if (isStarting || isVideoLoading) return;
                      if (isCameraMode && !isCameraConnected) return;
                      if (onResumeInference) onResumeInference();
                      else if (onToggleRunning) onToggleRunning();
                    }}
                    title={
                      isCameraMode && !isCameraConnected
                        ? "OAK camera not connected — connect a camera to start inference"
                        : isVideoLoading
                        ? "Video is uploading... please wait"
                        : isStarting
                          ? "Starting inference... please wait"
                          : isPaused
                            ? "Resume paused inference (Space)"
                            : isCameraMode && !isStreaming
                              ? "Start camera stream and real-time AI inference"
                              : "Start real-time AI inference (Space)"
                    }
                    className={`h-8 sm:h-9 flex items-center gap-1 sm:gap-2 px-2.5 sm:px-5 rounded-xl font-bold text-[11px] sm:text-xs shadow-sm transition-all shrink-0 ${
                      (isStarting || isVideoLoading || (isCameraMode && !isCameraConnected))
                        ? "bg-emerald-950/40 text-emerald-600/40 border border-emerald-900/30 cursor-not-allowed opacity-50"
                        : "bg-emerald-600 hover:bg-emerald-500 text-white hover:shadow-emerald-600/30 active:scale-95 cursor-pointer"
                    }`}
                  >
                    {isStarting || isVideoLoading ? (
                      <Loader2 className="w-3 h-3 sm:w-3.5 sm:h-3.5 animate-spin text-emerald-400" />
                    ) : (
                      <Play className="w-3 h-3 sm:w-3.5 sm:h-3.5 fill-current" />
                    )}
                    <span className="whitespace-nowrap">
                      {isVideoLoading ? "UPLOADING..." : isStarting ? "STARTING..." : isPaused ? (
                        <>RESUME<span className="hidden sm:inline"> INFERENCE</span></>
                      ) : (
                        <>START<span className="hidden sm:inline"> INFERENCE</span></>
                      )}
                    </span>
                  </button>

                  {isPaused && onStopInference && (
                    <button
                      onClick={() => onStopInference()}
                      title="Stop and clear paused inference"
                      className="h-8 sm:h-9 flex items-center gap-1 sm:gap-1.5 px-2.5 sm:px-3.5 rounded-xl bg-rose-600 hover:bg-rose-500 text-white font-bold text-[11px] sm:text-xs shadow-xs active:scale-95 cursor-pointer transition-all"
                    >
                      <Square className="w-3 h-3 sm:w-3.5 sm:h-3.5 fill-current" />
                      <span>STOP</span>
                    </button>
                  )}

                  {/* For Camera: Record Button next to START INFERENCE when inference is not running */}
                  {isCameraMode && !isRunning && (
                    <button
                      disabled={isSavingRecording || !isCameraConnected}
                      onClick={() => {
                        if (!isCameraConnected) return;
                        onToggleRecording?.();
                      }}
                      title={
                        !isCameraConnected
                          ? 'Camera not connected — connect an OAK camera to record'
                          : isSavingRecording
                          ? 'Finalizing recording... please wait'
                          : isRecording
                            ? 'Stop camera recording'
                            : !isStreaming
                              ? 'Start camera stream and begin recording'
                              : 'Start recording camera stream'
                      }
                      className={`h-8 sm:h-9 flex items-center gap-1.5 sm:gap-2 px-2.5 sm:px-3.5 rounded-xl font-bold text-[11px] sm:text-xs shadow-xs transition-all shrink-0 ${
                        !isCameraConnected
                          ? 'bg-rose-500/5 border border-rose-500/20 text-rose-500/40 cursor-not-allowed opacity-40'
                          : isSavingRecording
                          ? 'bg-rose-700/80 text-white cursor-wait opacity-80'
                          : isRecording
                            ? 'bg-rose-600 hover:bg-rose-500 text-white animate-pulse ring-2 ring-rose-400/50 shadow-md shadow-rose-600/30'
                            : 'bg-rose-500/15 hover:bg-rose-500/25 border border-rose-500/40 text-rose-500 dark:text-rose-400 hover:text-rose-600 dark:hover:text-white cursor-pointer active:scale-95'
                      }`}
                    >
                      {isSavingRecording ? (
                        <>
                          <Loader2 className="w-3.5 h-3.5 animate-spin text-white shrink-0" />
                          <span className="whitespace-nowrap uppercase tracking-wider text-[10px] sm:text-xs">SAVING...</span>
                        </>
                      ) : isRecording ? (
                        <>
                          <span className="relative flex h-2 w-2 shrink-0">
                            <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-white opacity-80" />
                            <span className="relative inline-flex rounded-full h-2 w-2 bg-white" />
                          </span>
                          <Disc className="w-3.5 h-3.5 text-white shrink-0 animate-spin [animation-duration:3s]" />
                          <span className="whitespace-nowrap font-black tracking-wider text-white">REC</span>
                          <span className="font-mono text-[10px] sm:text-[11px] font-bold bg-black/40 border border-white/20 px-1.5 py-0.2 rounded-md text-white">
                            {formatTime(recordingDuration)}
                          </span>
                        </>
                      ) : (
                        <>
                          <span className="w-2 h-2 rounded-full bg-rose-500 shrink-0 shadow-[0_0_6px_rgba(244,63,94,0.8)]" />
                          <Video className="w-3.5 h-3.5 text-rose-500 dark:text-rose-400 shrink-0" />
                          <span className="whitespace-nowrap">REC</span>
                        </>
                      )}
                    </button>
                  )}

                  {/* For Uploaded Video: Allow clearing the video when not paused (STOP already stops & clears) */}
                  {!isCameraMode && !isPaused && hasActiveVideo && onClearCustomVideo && (
                    <button
                      onClick={() => onClearCustomVideo()}
                      title="Clear loaded video and upload a new one"
                      className="h-8 sm:h-9 flex items-center gap-1 sm:gap-1.5 px-2.5 sm:px-3 rounded-xl bg-[var(--btn-secondary-bg)] border border-[var(--btn-secondary-border)] text-[var(--btn-secondary-text)] hover:bg-rose-500/15 hover:border-rose-500/30 hover:text-rose-600 dark:hover:text-rose-400 font-bold text-[11px] sm:text-xs shadow-xs active:scale-95 cursor-pointer transition-all shrink-0"
                    >
                      <Trash2 className="w-3 h-3 sm:w-3.5 sm:h-3.5" />
                      <span className="whitespace-nowrap">CLEAR<span className="hidden sm:inline"> VIDEO</span></span>
                    </button>
                  )}

                  {/* For Camera: allow streaming-only if user wants to align/view camera without AI */}
                  {isCameraMode && (
                    !isStreaming ? (
                      <button
                        disabled={!isCameraConnected || isStreamBusy}
                        onClick={async () => {
                          if (!isCameraConnected || isStreamBusy) return;
                          setIsStreamBusy(true);
                          try {
                            await onStartStream?.();
                          } finally {
                            setTimeout(() => setIsStreamBusy(false), 500);
                          }
                        }}
                        title={
                          !isCameraConnected
                            ? "Camera not connected — connect an OAK camera to start stream"
                            : "Start camera stream only (no AI inference)"
                        }
                        className={`h-8 sm:h-9 flex items-center gap-1 sm:gap-1.5 px-2.5 sm:px-4 rounded-xl font-bold text-[11px] sm:text-xs shadow-xs transition-all shrink-0 ${
                          !isCameraConnected || isStreamBusy
                            ? "bg-sky-950/40 text-sky-600/40 border border-sky-900/30 cursor-not-allowed opacity-50"
                            : "bg-sky-600 hover:bg-sky-500 text-white active:scale-95 cursor-pointer"
                        }`}
                      >
                        {isStreamBusy ? (
                          <Loader2 className="w-3 h-3 sm:w-3.5 sm:h-3.5 animate-spin" />
                        ) : (
                          <Play className="w-3 h-3 sm:w-3.5 sm:h-3.5 fill-current" />
                        )}
                        <span className="whitespace-nowrap">START<span className="hidden sm:inline"> STREAM</span></span>
                      </button>
                    ) : (
                      <button
                        disabled={isStreamBusy}
                        onClick={async () => {
                          if (isStreamBusy) return;
                          setIsStreamBusy(true);
                          try {
                            await onStopStream?.();
                          } finally {
                            setTimeout(() => setIsStreamBusy(false), 500);
                          }
                        }}
                        title="Stop camera stream"
                        className={`h-8 sm:h-9 flex items-center gap-1 sm:gap-1.5 px-2.5 sm:px-4 rounded-xl bg-slate-600 hover:bg-slate-500 text-white font-bold text-[11px] sm:text-xs shadow-xs active:scale-95 cursor-pointer transition-all ${
                          isStreamBusy ? 'opacity-60 cursor-not-allowed' : ''
                        }`}
                      >
                        {isStreamBusy ? (
                          <Loader2 className="w-3 h-3 sm:w-3.5 sm:h-3.5 animate-spin" />
                        ) : (
                          <Square className="w-3 h-3 sm:w-3.5 sm:h-3.5 fill-current" />
                        )}
                        <span>STOP<span className="hidden sm:inline"> STREAM</span></span>
                      </button>
                    )
                  )}
                </div>
              )}


            </div>
          )}
        </div>
      </div>
    </div>
  );
};

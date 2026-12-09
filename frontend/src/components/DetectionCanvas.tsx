import React, { useRef, useEffect, useState, useMemo, useCallback } from 'react';
import type { TubeEntity, StreamSourceType, AnomalyStatus, LabelMode } from '../types';
import { getApiBaseUrl } from '../lib/api';
import { showToast } from '../lib/toast';
import { useInferenceStore } from '../store/inferenceStore';
import { useShallow } from 'zustand/react/shallow';
import { cameraService } from './service/cameraService';

import { Expand, Loader2, Minimize2 } from 'lucide-react';

// Extracted Canvas Components
import { BoundingBoxOverlay } from './canvas/BoundingBoxOverlay';
import { VideoUploadCard } from './canvas/VideoUploadCard';
import { CameraOfflineCard } from './canvas/CameraOfflineCard';
import { CameraStandbyCard } from './canvas/CameraStandbyCard';
import { TopToolbar } from './canvas/TopToolbar';
import { ZoomControls } from './canvas/ZoomControls';
import { DetectionMiniCard } from './canvas/DetectionMiniCard';
import { DepthHud, type DepthTelemetry, type DepthHoverPoint } from './canvas/DepthHud';

// Extracted Canvas Hooks
import { useFullscreen } from '../hooks/useFullscreen';
import { useContainerFit } from '../hooks/useContainerFit';
import { useVideoUpload } from '../hooks/useVideoUpload';
import { useCanvasZoom } from '../hooks/useCanvasZoom';

// ROI Components & Utilities
import { RoiDrawingOverlay } from './canvas/RoiDrawingOverlay';
import { RoiLeftToolbar, RoiToolMode } from './canvas/RoiLeftToolbar';
import { roiService } from './service/roiService';
import { Point, validateRoi } from '../utils/roiUtils';

interface DetectionCanvasProps {
  tubes: TubeEntity[];
  anomalyStatus: AnomalyStatus;
  feedMode: 'raw' | 'depth' | 'blend' | 'inference';
  onFeedModeChange: (mode: 'raw' | 'depth' | 'blend' | 'inference') => void;
  isRunning: boolean;
  isPaused?: boolean;
  isStarting?: boolean;
  onToggleRunning?: () => void;
  onResumeInference?: () => void;
  isStreaming?: boolean;
  onStartStream?: () => void;
  onRequestSwitchMode?: (type: StreamSourceType) => void;
  sourceType: StreamSourceType;
  customVideoUrl?: string;
  videoSessionId?: string | null;
  selectedTubeId: string | null;
  onSelectTube: (id: string | null) => void;
  onCustomVideoUploaded?: (videoUrl: string, fileName: string, sessionId?: string, isCameraRecording?: boolean) => void | Promise<void>;
  onClearCustomVideo?: () => void;
  cameraStartingState?: 'idle' | 'waking_camera' | 'waiting_frame' | 'ready';
  videoDimensions?: { width: number; height: number } | null;
  isCameraConnected?: boolean;
  isDeviceDetected?: boolean;
  isBackendConnected?: boolean;
  onRegisterTriggerUpload?: (trigger: () => void) => void;
  lastCameraFrame?: string;
  lastVideoFrame?: string;
  onCaptureVideoFrame?: (frame: string) => void;
  onCaptureCameraFrame?: (frame: string) => void;
  onRetryConnection?: () => void;
  framesProcessed?: number;
  cameraError?: string | null;
  onTakeSnapshot?: () => void;
}

export const DetectionCanvas: React.FC<DetectionCanvasProps> = ({
  tubes,
  anomalyStatus,
  feedMode,
  onFeedModeChange,
  isRunning,
  isPaused = false,
  isStarting,
  onToggleRunning,
  onResumeInference,
  isStreaming = false,
  onStartStream,
  onRequestSwitchMode,
  sourceType,
  customVideoUrl,
  videoSessionId,
  selectedTubeId,
  onSelectTube,
  onCustomVideoUploaded,
  onClearCustomVideo,
  cameraStartingState = 'ready',
  videoDimensions,
  isCameraConnected = false,
  isDeviceDetected = false,
  isBackendConnected = true,
  onRegisterTriggerUpload,
  lastCameraFrame,
  lastVideoFrame,
  onCaptureVideoFrame,
  onCaptureCameraFrame,
  onRetryConnection,
  framesProcessed = 0,
  cameraError,
  onTakeSnapshot,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const cameraImgRef = useRef<HTMLImageElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [hoveredTubeId, setHoveredTubeId] = useState<string | null>(null);
  const labelMode: LabelMode = useMemo(() => {
    try {
      const saved = localStorage.getItem('vision_ai_label_mode_v2');
      if (saved === 'compact' || saved === 'pins' || saved === 'hidden') {
        return saved as LabelMode;
      }
    } catch { }
    return 'hidden';
  }, []);
  const [videoAspect, setVideoAspect] = useState<number | null>(null);
  const [isFirstFrameLoaded, setIsFirstFrameLoaded] = useState<boolean>(false);
  const [streamCacheBuster, setStreamCacheBuster] = useState<number>(Date.now());
  const [streamError, setStreamError] = useState<boolean>(false);
  const retryTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    return () => {
      if (retryTimeoutRef.current) clearTimeout(retryTimeoutRef.current);
    };
  }, []);

  const backendStats = useInferenceStore(useShallow((state) => ({
    status: state.stats.status,
    detections: state.stats.detections,
    tubes: state.stats.tubes,
    wrapper: state.stats.wrapper,
    traces: state.stats.traces,
    heads_count: state.stats.heads_count,
    tails_count: state.stats.tails_count,
    heads_total: state.stats.heads_total,
    tails_total: state.stats.tails_total,
    frames_processed: state.stats.frames_processed,
    progress: state.stats.progress,
    total_frames: state.stats.total_frames,
    video_width: state.stats.video_width,
    video_height: state.stats.video_height,
  })));

  const isVideoSource = sourceType === 'uploaded-video' || sourceType === 'sample-pond';
  const isCameraSource = sourceType === 'oak-camera' || sourceType === 'webcam';
  const hasActiveVideo = isVideoSource && Boolean(customVideoUrl || videoSessionId);
  const isWaitingForVideo = isVideoSource && !hasActiveVideo && !isRunning;
  const isCameraOffline = isCameraSource && !isCameraConnected;
  const isMediaActive = Boolean(hasActiveVideo || videoSessionId || (isCameraSource && isCameraConnected && isStreaming) || (isCameraSource && isRunning) || (isVideoSource && isRunning));

  // Canvas Zoom & Pan
  const {
    zoom,
    pan: _pan,
    isPanning: _isPanning,
    zoomIn,
    zoomOut,
    setZoomLevel,
    resetZoom,
    viewportRef,
    transformStyle,
    handleMouseDown,
    handleDoubleClick,
    cursorStyle,
    hasMoved,
  } = useCanvasZoom(isMediaActive);

  // ROI Mask Management State
  const [isRoiActive, setIsRoiActive] = useState<boolean>(false);
  const [activeRoiTool, setActiveRoiTool] = useState<RoiToolMode>('pointer');
  const [roiPoints, setRoiPoints] = useState<Point[]>([]);
  const [savedRoiPoints, setSavedRoiPoints] = useState<Point[]>([]);
  const [isSavingRoi, setIsSavingRoi] = useState<boolean>(false);
  // Use frame dimensions reported by inference or the loaded source metadata.
  // If neither is available yet, leave the overlay without a viewBox instead of
  // guessing a 1920x1080 coordinate system.
  const effectiveFw = Number(backendStats?.video_width) || Number(videoDimensions?.width) || 0;
  const effectiveFh = Number(backendStats?.video_height) || Number(videoDimensions?.height) || 0;

  // Active session id (video or camera)
  const activeSessionId = videoSessionId || (isCameraSource ? 'camera' : undefined);

  // Reset ROI only when switching between completely different media sessions (not on isRunning toggles)
  useEffect(() => {
    setRoiPoints([]);
    setSavedRoiPoints([]);
    setIsRoiActive(false);
  }, [activeSessionId]);

  const hasRoiChanges = useMemo(() => {
    if (roiPoints.length !== savedRoiPoints.length) return true;
    return JSON.stringify(roiPoints) !== JSON.stringify(savedRoiPoints);
  }, [roiPoints, savedRoiPoints]);

  const handleSaveRoi = async () => {
    const val = validateRoi(roiPoints);
    if (!val.valid) {
      showToast('error', val.error || 'Invalid ROI geometry');
      return;
    }
    setIsSavingRoi(true);
    try {
      const res = await roiService.saveRoi(
        roiPoints,
        effectiveFw,
        effectiveFh,
        activeSessionId,
        isCameraSource ? 'camera' : 'video'
      );
      setSavedRoiPoints(res.points || roiPoints);
      showToast('success', 'ROI saved & applied. Tracker totals recalibrated for the new region.');
      // Automatically close editor mode after saving: hides toolbar and handles, shows clean line only
      setIsRoiActive(false);
      // Reset counters in store to prevent jump in totals from looking like a bug
      useInferenceStore.getState().setStats({
        heads_total: 0,
        tails_total: 0,
      });
    } catch (err: any) {
      const msg = err.response?.data?.detail || err.message || 'Failed to save ROI';
      showToast('error', msg);
    } finally {
      setIsSavingRoi(false);
    }
  };

  const handleClearRoi = async () => {
    try {
      await roiService.saveRoi(
        [],
        effectiveFw,
        effectiveFh,
        activeSessionId,
        isCameraSource ? 'camera' : 'video'
      );
      setRoiPoints([]);
      setSavedRoiPoints([]);
      showToast('info', 'ROI deleted. Full frame is now being inspected.');
      useInferenceStore.getState().setStats({
        heads_total: 0,
        tails_total: 0,
      });
      // Close the ROI editor
      setIsRoiActive(false);
    } catch (err: any) {
      const msg = err.response?.data?.detail || err.message || 'Failed to delete ROI on server';
      showToast('error', msg);
    }
  };

  // Reset zoom whenever stream or video source changes
  useEffect(() => {
    resetZoom();
  }, [sourceType, customVideoUrl, resetZoom]);

  // Ensure camera stream reconnects cleanly when camera connects or stream starts (not on isRunning toggles)
  useEffect(() => {
    if (isCameraSource && isStreaming) {
      setStreamCacheBuster(Date.now());
    }
  }, [isCameraSource, isStreaming, isCameraConnected]);

  // Auto-retry reconnect loop if stream encountered an error or connection was interrupted
  useEffect(() => {
    if (streamError && ((isCameraSource && isStreaming) || (isRunning && videoSessionId))) {
      const timer = setTimeout(() => {
        setStreamCacheBuster(Date.now());
      }, 2500);
      return () => clearTimeout(timer);
    }
  }, [streamError, isCameraSource, isStreaming, isRunning, videoSessionId, streamCacheBuster]);

  const effectiveFramesProcessed = framesProcessed || backendStats?.frames_processed || 0;
  const hasInferenceResult = effectiveFramesProcessed > 0 && (
    tubes.length > 0 ||
    (backendStats?.detections?.length ?? 0) > 0 ||
    (backendStats?.tubes?.length ?? 0) > 0
  );

  const hasDetections = Boolean(
    tubes.length > 0 ||
    (backendStats?.detections && backendStats.detections.length > 0) ||
    (backendStats?.tubes && backendStats.tubes.length > 0) ||
    ((backendStats?.heads_count || 0) > 0) ||
    ((backendStats?.tails_count || 0) > 0) ||
    ((backendStats?.heads_total || 0) > 0) ||
    ((backendStats?.tails_total || 0) > 0)
  );

  // Reset overlay state whenever inference stops (not while paused) or video session changes
  useEffect(() => {
    if ((!isRunning && !isPaused) || (isVideoSource && !videoSessionId)) {
      setIsFirstFrameLoaded(false);
      setStreamError(false);
    }
  }, [isRunning, isPaused, isVideoSource, videoSessionId]);

  // Keep "Inference is Running..." visible until initial detections arrive, then reveal the frame!
  useEffect(() => {
    if (isRunning && !isFirstFrameLoaded) {
      if (hasDetections) {
        setIsFirstFrameLoaded(true);
      } else if (effectiveFramesProcessed >= 15) {
        // Fallback: If 15 frames processed without detections (e.g. empty background), reveal frame
        setIsFirstFrameLoaded(true);
      }
    }
  }, [isRunning, isFirstFrameLoaded, hasDetections, effectiveFramesProcessed]);

  // Safety fallback: if no tubes exist in the scene, reveal video after 3.5s
  useEffect(() => {
    if (isRunning && !isFirstFrameLoaded) {
      const timer = setTimeout(() => {
        setIsFirstFrameLoaded(true);
      }, 3500);
      return () => clearTimeout(timer);
    }
  }, [isRunning, isFirstFrameLoaded]);

  const isOverlayShowing =
    Boolean(isStarting) ||
    Boolean(isCameraSource && isCameraConnected && cameraStartingState !== 'ready') ||
    Boolean(isVideoSource && hasActiveVideo && isRunning && !isFirstFrameLoaded);

  // Hooks
  const { isFullscreen, toggleFullscreen } = useFullscreen(containerRef);
  const { fittedRect } = useContainerFit(containerRef, videoAspect, videoDimensions, isCameraSource);
  const { uploadProgress, isSelectingVideo, handleFileInputChange, handleSelectVideoAndStart, handleDragOver, handleDragLeave, handleDrop, isDragOver } = useVideoUpload(fileInputRef, onCustomVideoUploaded);
  // Depth Telemetry & Interactive Hover Probe
  const [depthTelemetry, setDepthTelemetry] = useState<DepthTelemetry | null>(null);
  const [depthHoverPoint, setDepthHoverPoint] = useState<DepthHoverPoint | null>(null);
  const [isDepthHovering, setIsDepthHovering] = useState<boolean>(false);
  const lastProbeTimeRef = useRef<number>(0);
  const pendingProbeAbortRef = useRef<AbortController | null>(null);

  // Periodic Depth Telemetry Polling (keeps center mm and valid % up to date)
  useEffect(() => {
    if ((feedMode !== 'depth' && feedMode !== 'blend') || !isCameraSource || !isCameraConnected) {
      setDepthHoverPoint(null);
      setIsDepthHovering(false);
      return;
    }

    const fetchTelemetry = () => {
      fetch(`${getApiBaseUrl()}/oak/depth/telemetry`)
        .then((res) => (res.ok ? res.json() : null))
        .then((data) => {
          if (data) setDepthTelemetry(data);
        })
        .catch(() => {});
    };

    fetchTelemetry();
    const intervalId = setInterval(fetchTelemetry, 1200);
    return () => clearInterval(intervalId);
  }, [feedMode, isCameraSource, isCameraConnected]);

  // Throttled probe function (runs on mouse hover over depth stream, ~60ms intervals)
  const probeDepthAt = useCallback((nx: number, ny: number) => {
    const now = performance.now();
    if (now - lastProbeTimeRef.current < 60) return;
    lastProbeTimeRef.current = now;

    if (pendingProbeAbortRef.current) {
      pendingProbeAbortRef.current.abort();
    }
    const ctrl = new AbortController();
    pendingProbeAbortRef.current = ctrl;

    fetch(`${getApiBaseUrl()}/oak/depth/point?x=${nx.toFixed(4)}&y=${ny.toFixed(4)}&window=7`, {
      signal: ctrl.signal,
    })
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (!data) return;
        setDepthHoverPoint({
          x_px: data.x_px,
          y_px: data.y_px,
          z_mm: data.z_mm,
          valid_ratio: data.valid_ratio,
        });
        if (typeof data.valid_pct === 'number') {
          setDepthTelemetry((prev) => ({
            ...prev,
            valid_pct: data.valid_pct,
            center_z_mm: data.center_z_mm,
            colormap_min_mm: data.colormap_min_mm,
            colormap_max_mm: data.colormap_max_mm,
            depth_width: data.depth_width,
            depth_height: data.depth_height,
          }));
        }
      })
      .catch((err) => {
        if (err.name !== 'AbortError') {
          // Probe network error
        }
      });
  }, []);

  const handleDepthMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if ((feedMode !== 'depth' && feedMode !== 'blend') || !isCameraSource || !isCameraConnected) return;
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    setIsDepthHovering(true);
    probeDepthAt(nx, ny);
  };

  const handleDepthMouseLeave = () => {
    if (feedMode === 'depth' || feedMode === 'blend') {
      setIsDepthHovering(false);
      setDepthHoverPoint(null);
      if (pendingProbeAbortRef.current) {
        pendingProbeAbortRef.current.abort();
        pendingProbeAbortRef.current = null;
      }
    }
  };

  // When in stream mode (!isRunning), enforce feedMode is 'raw' or 'depth' (never 'inference') and close ROI editor.
  // When starting inference (isRunning transitions from false to true), default to 'inference' once.
  const prevIsRunningRef = useRef(isRunning);
  useEffect(() => {
    if (isCameraSource) {
      if (!isRunning && !isPaused) {
        if (feedMode === 'inference') {
          onFeedModeChange('raw');
        }
        if (isRoiActive) {
          setIsRoiActive(false);
        }
      } else if (!prevIsRunningRef.current && isRunning) {
        // Transitioned from stopped/paused -> running: default to 'inference' view
        onFeedModeChange('inference');
      }
    } else if (isVideoSource) {
      if (feedMode === 'depth' || feedMode === 'blend') {
        onFeedModeChange(isRunning ? 'inference' : 'raw');
      } else if (!prevIsRunningRef.current && isRunning) {
        // Transitioned from stopped -> running: default to 'inference' view
        onFeedModeChange('inference');
      }
    }
    prevIsRunningRef.current = isRunning;
  }, [isRunning, isPaused, isCameraSource, isVideoSource, feedMode, isRoiActive, onFeedModeChange]);

  const handleCanvasClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (hasMoved) return; // Do not trigger click/deselection if user was dragging to pan
    if (e.target !== e.currentTarget && (e.target as HTMLElement).closest('[role="button"]')) {
      return;
    }
    if (selectedTubeId) {
      onSelectTube(null);
    }
    // Interactive Depth Probe: also probe immediately on click
    if ((feedMode === 'depth' || feedMode === 'blend') && isCameraSource && isCameraConnected) {
      const rect = e.currentTarget.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
        const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
        setIsDepthHovering(true);
        probeDepthAt(nx, ny);
      }
    }
  };

  useEffect(() => {
    if (onRegisterTriggerUpload) {
      onRegisterTriggerUpload(handleSelectVideoAndStart);
    }
  }, [handleSelectVideoAndStart, onRegisterTriggerUpload]);

  // Cache buster for stream URL
  useEffect(() => {
    setStreamCacheBuster(Date.now());
  }, [isRunning, videoSessionId]);

  useEffect(() => {
    if (backendStats?.status === 'stopped' && !isRunning) {
      setStreamCacheBuster(Date.now());
    }
  }, [backendStats?.status, isRunning]);

  const showingFrozenInferenceRef = useRef(false);
  showingFrozenInferenceRef.current = Boolean(
    feedMode === 'inference' && (isRunning || isPaused) && (isCameraSource ? lastCameraFrame : lastVideoFrame)
  );

  // When window is un-minimized or focused, immediately refresh live MJPEG stream URL unless showing a frozen inference frame
  useEffect(() => {
    const handleVisibilityChange = () => {
      if (document.visibilityState === 'visible' && !showingFrozenInferenceRef.current) {
        setStreamCacheBuster(Date.now());
      }
    };
    document.addEventListener('visibilitychange', handleVisibilityChange);
    window.addEventListener('focus', handleVisibilityChange);
    return () => {
      document.removeEventListener('visibilitychange', handleVisibilityChange);
      window.removeEventListener('focus', handleVisibilityChange);
    };
  }, []);

  const effectiveVideoUrl = useMemo(() => {
    if (!hasActiveVideo) return undefined;
    if (videoSessionId) {
      if (isRunning) {
        return `${getApiBaseUrl()}/video/stream/${videoSessionId}?t=${streamCacheBuster}`;
      }
      return `${getApiBaseUrl()}/video/last_frame/${videoSessionId}?t=${streamCacheBuster}`;
    }
    return customVideoUrl;
  }, [customVideoUrl, hasActiveVideo, isRunning, videoSessionId, streamCacheBuster]);

  useEffect(() => {
    setStreamError(false);
  }, [effectiveVideoUrl, streamCacheBuster, isRunning, sourceType]);

  const activeLastFrame = isCameraSource ? lastCameraFrame : lastVideoFrame;
  const fallbackLastFrameUrl = !isRunning && isVideoSource && videoSessionId
    ? `${getApiBaseUrl()}/video/last_frame/${videoSessionId}?t=${streamCacheBuster}`
    : undefined;
  const isVideoCompleted = backendStats?.status === 'completed';
  const effectiveBackdrop = isVideoCompleted && fallbackLastFrameUrl
    ? fallbackLastFrameUrl
    : (activeLastFrame || fallbackLastFrameUrl);

  const captureFrame = useCallback(() => {
    const img = cameraImgRef.current;
    if (!img || !img.naturalWidth || !img.naturalHeight) return;
    if (!isCameraSource && effectiveFramesProcessed === 0) return;
    try {
      const offscreen = document.createElement('canvas');
      offscreen.width = img.naturalWidth;
      offscreen.height = img.naturalHeight;
      const ctx = offscreen.getContext('2d');
      if (ctx) {
        ctx.drawImage(img, 0, 0);
        const dataUrl = offscreen.toDataURL('image/jpeg', 0.85);
        if (dataUrl && dataUrl.length > 200) {
          if (isCameraSource) {
            onCaptureCameraFrame?.(dataUrl);
          } else {
            onCaptureVideoFrame?.(dataUrl);
          }
        }
      }
    } catch {
      // Ignore if tainted or cross-origin canvas security restriction
    }
  }, [isCameraSource, effectiveFramesProcessed, onCaptureCameraFrame, onCaptureVideoFrame]);

  // Reset video aspect or clear frames when source or mode changes if needed

  // When inference stops (not paused), capture the current video frame once if needed
  useEffect(() => {
    if (!isRunning && !isPaused && !activeLastFrame && (videoSessionId || hasActiveVideo) && effectiveFramesProcessed > 0) {
      const timer = setTimeout(() => {
        captureFrame();
      }, 100);
      return () => clearTimeout(timer);
    }
  }, [isRunning, isPaused, activeLastFrame, videoSessionId, hasActiveVideo, effectiveFramesProcessed, captureFrame]);

  // Reset states on source change
  useEffect(() => {
    setVideoAspect(null);
  }, [effectiveVideoUrl, hasActiveVideo, sourceType]);

  useEffect(() => {
    if (isRunning && !activeLastFrame && effectiveFramesProcessed === 0) {
      setIsFirstFrameLoaded(false);
      // Fallback timeout: ensure overlay stays visible while stream connects and frames buffer
      const timer = setTimeout(() => {
        setIsFirstFrameLoaded(true);
      }, 15000);
      return () => clearTimeout(timer);
    }
  }, [isRunning]);

  // Once backend starts processing frames or tubes arrive, mark first frame loaded immediately
  useEffect(() => {
    if ((backendStats?.frames_processed && backendStats.frames_processed > 0) || tubes.length > 0) {
      setIsFirstFrameLoaded(true);
    }
    if (backendStats?.video_width && backendStats?.video_height) {
      setVideoAspect(backendStats.video_width / backendStats.video_height);
    }
  }, [backendStats?.frames_processed, backendStats?.video_width, backendStats?.video_height, tubes.length]);

  // Video autoplay behavior for local preview
  useEffect(() => {
    if (!videoRef.current) return;
    if (hasActiveVideo && !videoSessionId) {
      videoRef.current.muted = true;
      videoRef.current.play().catch(() => { });
    } else {
      videoRef.current.pause();
    }
  }, [hasActiveVideo, customVideoUrl, videoSessionId]);

  return (
    <div
      ref={containerRef}
      id="detection-hero-viewport"
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={(e) => handleDrop(e, isVideoSource)}
      className={`relative w-full flex-1 h-full min-h-[350px] lg:min-h-0 overflow-hidden border select-none group transition-colors duration-200 ${isFullscreen ? 'rounded-none border-none' : 'rounded-3xl'
        } ${isDragOver ? 'ring-4 ring-cyan-500/80 border-cyan-400' : 'border-[var(--border-color)]'} shadow-sm`}
      style={{
        backgroundColor: (isWaitingForVideo || (!isCameraConnected && isCameraSource)) ? 'var(--bg-card)' : '#000000',
        ...(isFullscreen ? { width: '100%', height: '100%' } : {})
      }}
    >
      <input type="file" ref={fileInputRef} onChange={handleFileInputChange} accept="video/*" className="hidden" />

      {/* Keep fullscreen available while the first inference frame is loading and
          the regular canvas toolbar is temporarily hidden. */}
      {isOverlayShowing && (isRunning || isStarting) && (
        <button
          type="button"
          onClick={(e) => {
            e.currentTarget.blur();
            toggleFullscreen();
          }}
          aria-label={isFullscreen ? 'Exit Fullscreen' : 'View Inference Fullscreen'}
          title={isFullscreen ? 'Exit Fullscreen' : 'View Inference Fullscreen'}
          className="absolute top-3 right-3 z-50 flex h-9 w-9 items-center justify-center rounded-xl border border-[var(--btn-secondary-border)] bg-[var(--btn-secondary-bg)] text-[var(--text-primary)] shadow-sm backdrop-blur-md transition-colors hover:bg-[var(--btn-secondary-hover)] active:scale-95"
        >
          {isFullscreen ? (
            <Minimize2 className="h-4 w-4" aria-hidden="true" />
          ) : (
            <Expand className="h-4 w-4" aria-hidden="true" />
          )}
        </button>
      )}

      {/* Video Upload Card (simple non-interactive display card) */}
      {isWaitingForVideo && (
        <VideoUploadCard
          uploadProgress={uploadProgress}
          isSelectingVideo={isSelectingVideo}
          isBackendConnected={isBackendConnected}
        />
      )}

      {isCameraSource && !isCameraConnected && (
        <CameraOfflineCard
          onSwitchToVideo={() => onRequestSwitchMode?.('uploaded-video')}
          onRetryConnection={onRetryConnection || (async () => {
            try {
              await cameraService.start();
              await cameraService.startStream();
            } catch (e) {
              console.error('Retry connection failed:', e);
              window.location.reload();
            }
          })}
          onCanvasClick={handleCanvasClick}
          errorMessage={cameraError}
          isDeviceDetected={isDeviceDetected}
          isConnecting={cameraStartingState === 'waking_camera' || cameraStartingState === 'waiting_frame'}
        />
      )}

      {isCameraSource && isCameraConnected && !isStreaming && (
        <CameraStandbyCard
          onStartInference={onResumeInference || onToggleRunning}
          onStartStream={onStartStream}
          onSwitchToVideo={() => onRequestSwitchMode?.('uploaded-video')}
          onCanvasClick={handleCanvasClick}
        />
      )}

      {/* 2 & 3. VIDEO & CAMERA VIEWPORT WITH TRUE ASPECT RATIO & ZOOM/PAN */}
      {isMediaActive && (
        <div
          ref={viewportRef}
          onMouseDown={handleMouseDown}
          onDoubleClick={handleDoubleClick}
          className="absolute inset-0 flex items-center justify-center pointer-events-auto bg-black overflow-hidden select-none"
          style={{ cursor: cursorStyle }}
        >
          <div
            className="detection-canvas-fit relative shrink-0"
            style={{
              ...fittedRect,
              ...transformStyle,
              cursor: (feedMode === 'depth' || feedMode === 'blend') ? 'crosshair' : cursorStyle,
            }}
            onClick={handleCanvasClick}
            onMouseMove={handleDepthMouseMove}
            onMouseLeave={handleDepthMouseLeave}
          >
            {/* BACKDROP: Cached or stopped frame rendered as a reliable persistent background */}
            {effectiveBackdrop && !isRunning && (!isPaused || streamError) && (
              <img
                src={effectiveBackdrop}
                className="absolute inset-0 z-0 h-full w-full pointer-events-none rounded bg-black object-fill"
                alt=""
                onLoad={(e) => {
                  const tgt = e.target as HTMLImageElement;
                  if (tgt.naturalWidth && tgt.naturalHeight) {
                    const aspect = tgt.naturalWidth / tgt.naturalHeight;
                    setVideoAspect((prev) => (prev !== aspect ? aspect : prev));
                  }
                  setIsFirstFrameLoaded(true);
                }}
              />
            )}

            {/* STREAM VIEWPORT: If backend session is active (video or camera), render via <img> to support MJPEG streaming */}
            {(videoSessionId || (isCameraSource && isCameraConnected && (isStreaming || isRunning || Boolean(lastCameraFrame)))) ? (
              <img
                ref={cameraImgRef}
                data-live-viewport-media="true"
                crossOrigin="anonymous"
                src={
                  isCameraSource
                    ? (feedMode === 'depth'
                      ? `${getApiBaseUrl()}/oak/depth/stream?t=${streamCacheBuster}`
                      : feedMode === 'blend'
                        ? `${getApiBaseUrl()}/oak/blend/stream?t=${streamCacheBuster}`
                        : feedMode === 'raw'
                          ? `${getApiBaseUrl()}/oak/stream?t=${streamCacheBuster}`
                          : ((isRunning || isPaused) && lastCameraFrame)
                            ? lastCameraFrame
                            : `${getApiBaseUrl()}/oak/stream?t=${streamCacheBuster}`)
                    : ((isRunning || isPaused) && lastVideoFrame)
                      ? lastVideoFrame
                      : effectiveVideoUrl
                }
                className={`absolute inset-0 z-0 h-full w-full pointer-events-none rounded bg-black object-fill ${streamError && effectiveBackdrop ? 'opacity-0' : 'opacity-100'
                  }`}
                alt=""
                onLoad={(e) => {
                  const tgt = e.target as HTMLImageElement;
                  if (tgt.naturalWidth && tgt.naturalHeight) {
                    const aspect = tgt.naturalWidth / tgt.naturalHeight;
                    setVideoAspect((prev) => (prev !== aspect ? aspect : prev));
                  }
                  setStreamError(false);
                  setIsFirstFrameLoaded(true);
                  if (!isRunning && !isPaused && !activeLastFrame && effectiveFramesProcessed > 0 && !tgt.src.startsWith('data:')) {
                    captureFrame();
                  }
                }}
                onError={() => {
                  if (!isRunning && !isStreaming) {
                    // Normal stream shutdown when user cleared or stopped video
                    return;
                  }
                  console.warn('[DetectionCanvas] Stream frame interrupted or reconnecting...');
                  setStreamError(true);
                  if (retryTimeoutRef.current) clearTimeout(retryTimeoutRef.current);
                  if (isCameraSource && (!isCameraConnected || (!isStreaming && !isRunning))) {
                    return;
                  }
                  retryTimeoutRef.current = setTimeout(() => {
                    setStreamCacheBuster(Date.now());
                  }, 2500);
                }}
              />
            ) : hasActiveVideo ? (
              /* Local MP4 video preview before backend session starts */
              <video
                ref={videoRef}
                data-live-viewport-media="true"
                src={customVideoUrl}
                className="absolute inset-0 z-0 h-full w-full pointer-events-none rounded bg-black object-contain"
                loop
                muted
                playsInline
                onLoadedMetadata={(e) => {
                  const tgt = e.target as HTMLVideoElement;
                  if (tgt.videoWidth && tgt.videoHeight) {
                    setVideoAspect(tgt.videoWidth / tgt.videoHeight);
                  }
                  setIsFirstFrameLoaded(true);
                }}
              />
            ) : null}

            {/* Keep the app's overlay style, using geometry committed with this displayed frame. */}
            {!isOverlayShowing && (isRunning || isPaused || hasInferenceResult) && (feedMode === 'inference' || feedMode === 'blend') && (
              <div className="absolute inset-0 z-20">
                <BoundingBoxOverlay
                  tubes={tubes}
                  tubeMasks={backendStats.tubes || []}
                  wrapper={backendStats.wrapper}
                  traces={backendStats.traces}
                  frameWidth={effectiveFw}
                  frameHeight={effectiveFh}
                  selectedTubeId={selectedTubeId}
                  onSelectTube={onSelectTube}
                  hoveredTubeId={hoveredTubeId}
                  onHoverTube={setHoveredTubeId}
                  labelMode={labelMode}
                  boxesOnly={feedMode === 'blend'}
                />
              </div>
            )}

            {/* Passive Saved ROI Reference Outline — only shown after the user draws & saves an ROI */}
            {!isRoiActive && savedRoiPoints.length >= 3 && (
              <svg
                className="absolute inset-0 z-20 w-full h-full pointer-events-none"
                style={{ zIndex: 20 }}
                viewBox={`0 0 ${effectiveFw} ${effectiveFh}`}
                preserveAspectRatio="none"
              >
                <polygon
                  points={savedRoiPoints.map(([x, y]) => `${x},${y}`).join(' ')}
                  fill="none"
                  stroke="#06b6d4"
                  strokeWidth="2"
                  strokeDasharray="6 4"
                />
              </svg>
            )}

            {/* Interactive ROI Mask Drawing & Editing Overlay (Active when user toggles [ 🎯 ]) */}
            {isRoiActive && (
              <RoiDrawingOverlay
                points={roiPoints}
                onChange={setRoiPoints}
                activeTool={activeRoiTool}
                onSelectTool={setActiveRoiTool}
                frameWidth={effectiveFw}
                frameHeight={effectiveFh}
              />
            )}
          </div>
        </div>
      )}

      {/* Floating Left-Center Vertical Tool Palette for ROI Drawing */}
      {isRoiActive && isMediaActive && !isOverlayShowing && (
        <RoiLeftToolbar
          activeTool={activeRoiTool}
          onSelectTool={setActiveRoiTool}
          onClear={handleClearRoi}
          onSave={handleSaveRoi}
          isSaving={isSavingRoi}
          hasChanges={hasRoiChanges}
          hasRoi={roiPoints.length > 0}
        />
      )}


      {!isOverlayShowing && (
        <TopToolbar
          isRunning={isRunning}
          isPaused={isPaused}
          hasActiveVideo={hasActiveVideo}
          feedMode={feedMode}
          onFeedModeChange={onFeedModeChange}
          isFullscreen={isFullscreen}
          onToggleFullscreen={toggleFullscreen}
          backendStatus={backendStats?.status}
          isCameraSource={isCameraSource}
          isVideoSource={isVideoSource}
          anomalyStatus={anomalyStatus}
          isStreaming={isStreaming}
          framesProcessed={effectiveFramesProcessed}
          isRoiActive={isRoiActive}
          onTakeSnapshot={onTakeSnapshot}
          onToggleRoi={() => {
            setIsRoiActive((prev) => {
              if (!prev) {
                // Opening editor: pre-populate with any previously saved ROI so user can edit it
                setRoiPoints(savedRoiPoints.length > 0 ? savedRoiPoints : []);
              } else {
                // Closing editor without saving: discard unsaved edits
                setRoiPoints([]);
              }
              return !prev;
            });
          }}
        />
      )}

      {/* Floating Bottom-Left Corner: In DEPTH mode, shows Depth HUD. In INFERENCE mode, shows DetectionMiniCard */}
      {!isOverlayShowing && isMediaActive && !isRoiActive && (
        <div className="absolute bottom-5 left-5 sm:bottom-6 sm:left-6 z-30 pointer-events-auto">
          {feedMode === 'depth' && isCameraSource && isCameraConnected ? (
            <DepthHud
              telemetry={depthTelemetry}
              hoverPoint={depthHoverPoint}
              isHovering={isDepthHovering}
            />
          ) : (isRunning || hasInferenceResult || tubes.length > 0) ? (
            <div className="flex flex-col gap-2">
              {feedMode === 'blend' && isCameraSource && isCameraConnected && isDepthHovering && (
                <DepthHud
                  telemetry={depthTelemetry}
                  hoverPoint={depthHoverPoint}
                  isHovering={isDepthHovering}
                />
              )}
              <DetectionMiniCard
                tubes={tubes}
                selectedTubeId={selectedTubeId}
                onSelectTube={onSelectTube}
                hoveredTubeId={hoveredTubeId}
                onHoverTube={setHoveredTubeId}
                isRunning={isRunning}
              />
            </div>
          ) : (feedMode === 'blend' && isCameraSource && isCameraConnected) ? (
            <DepthHud
              telemetry={depthTelemetry}
              hoverPoint={depthHoverPoint}
              isHovering={isDepthHovering}
            />
          ) : null}
        </div>
      )}

      {/* Floating Bottom-Right Corner Zoom Controls: Always prominent and accessible on canvas */}
      {!isOverlayShowing && isMediaActive && !isRoiActive && (
        <div className="absolute bottom-3.5 right-3.5 sm:bottom-4 sm:right-4 z-30 pointer-events-auto">
          <ZoomControls
            zoom={zoom}
            onZoomIn={zoomIn}
            onZoomOut={zoomOut}
            onResetZoom={resetZoom}
            onSetZoom={setZoomLevel}
          />
        </div>
      )}
    </div>
  );
};

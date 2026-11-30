import { useState, useEffect, type MutableRefObject } from 'react';
import type { StreamSourceType, LogEntry } from '../types';
import { getApiBaseUrl } from '../lib/api';
import { useInferenceStore } from '../store/inferenceStore';
import { resetBBoxCache } from '../utils/mlDataMapper';
import { loadSessionState, saveSessionState, clearVideoSessionState } from '../utils/sessionPersistence';

export function useVideoPipeline({
  showToast,
  addLog,
  sourceType,
  isRunning,
  setIsRunning,
  setTubes,
  setFramesProcessed,
  setFps,
  setCameraStartingState,
  setSourceType,
  setIsStarting,
  setLastVideoFrame,
  pendingBackendResetRef,
}: {
  showToast: (type: 'error' | 'success' | 'info', message: string) => void;
  addLog: (message: string, level?: LogEntry['level']) => void;
  sourceType: StreamSourceType;
  isRunning: boolean;
  setIsRunning: (running: boolean) => void;
  setTubes: (tubes: any[]) => void;
  setFramesProcessed: (count: number) => void;
  setFps: (fps: number) => void;
  setCameraStartingState: (state: any) => void;
  setSourceType: (type: StreamSourceType) => void;
  setIsStarting: (starting: boolean) => void;
  setLastVideoFrame?: (frame: string | undefined) => void;
  pendingBackendResetRef?: MutableRefObject<Promise<void> | null>;
}) {
  const _session = loadSessionState();
  const [customVideoUrl, setCustomVideoUrl] = useState<string | undefined>(_session?.customVideoUrl);
  const [localPreviewUrl, setLocalPreviewUrl] = useState<string | undefined>(_session?.customVideoUrl);
  const [videoSessionId, setVideoSessionId] = useState<string | null>(_session?.videoSessionId ?? null);
  const [customVideoName, setCustomVideoName] = useState<string | undefined>(_session?.customVideoName);
  const [autoStartRecordedInference, setAutoStartRecordedInference] = useState(false);
  const [videoDimensions, setVideoDimensions] = useState<{ width: number; height: number } | null>(null);
  const [initialUploadFile, setInitialUploadFile] = useState<File | undefined>();

  // Persist video session state on every change so Ctrl+R can reconnect
  useEffect(() => {
    saveSessionState({ videoSessionId: videoSessionId ?? null, customVideoUrl, customVideoName });
  }, [videoSessionId, customVideoUrl, customVideoName]);

  // Custom uploaded video handler (Directly in video canvas)
  const handleVideoUploaded = async (
    url: string,
    name: string,
    sessionId?: string
  ): Promise<void> => {

    // If online camera is currently active, block upload with alert as per requirement (unless it's a recorded stream)
    const isCameraActive = (sourceType === 'oak-camera' || sourceType === 'webcam') && isRunning;
    if (isCameraActive) {
      showToast('error', 'Disable camera before uploading video');
      addLog('Blocked upload: Disable camera before uploading video', 'anomaly');
      return;
    }

    if (sessionId) {
      setVideoSessionId(sessionId);
    }

    if (name.toLowerCase().includes('_annotated') || name.toLowerCase().startsWith('annotated_')) {
      showToast('info', `Note: "${name}" is an already-annotated video. For clean inference, upload raw videos from D:/ml/test-videos/`);
      addLog(`Warning: "${name}" contains baked-in annotations from a previous run.`, 'anomaly');
    }

    // Always update local preview and customVideoUrl so the video frame shows immediately
    const isStreamUrl = url.includes('/video/stream/');
    setLocalPreviewUrl(url);
    setCustomVideoUrl(url);
    setCustomVideoName(name);
    setSourceType('uploaded-video');
    setAutoStartRecordedInference(true);
    setCameraStartingState('ready');

    // Clean slate: clear prior detections, frame counts, preview, and stats for the new video
    setLastVideoFrame?.(undefined);
    setVideoDimensions(null);
    setTubes([]);
    setFramesProcessed(0);
    setFps(0);
    useInferenceStore.getState().resetStats();
    resetBBoxCache();

    if (sessionId) {
      setVideoSessionId(sessionId);
    }
    
    setIsRunning(false);
    showToast('success', `Video uploaded. Starting inference automatically...`);
    addLog(`Video loaded: "${name}". Auto-starting inference.`, 'info');
  };

  const handleClearVideo = () => {
    setAutoStartRecordedInference(false);
    setInitialUploadFile(undefined);
    setCustomVideoUrl(undefined);
    setLocalPreviewUrl(undefined);
    setVideoSessionId(null);
    setCustomVideoName(undefined);
    setVideoDimensions(null);
    setLastVideoFrame?.(undefined);
    clearVideoSessionState();
    setSourceType('uploaded-video');
    setIsRunning(false);
    setIsStarting(false);
    setTubes([]);
    setFramesProcessed(0);
    setFps(0);
    useInferenceStore.getState().setVideoLoading(false);
    useInferenceStore.getState().resetStats();
    resetBBoxCache();
  };

  const startVideoInference = async (customSessionId?: string) => { 
    setTubes([]); 
    useInferenceStore.getState().resetStats(); 
    resetBBoxCache();
    let sid = customSessionId || videoSessionId;
    if (!sid && (customVideoUrl || localPreviewUrl)) {
      const urlToTest = customVideoUrl || localPreviewUrl || '';
      const match = urlToTest.match(/\/video\/(?:stream|last_frame|raw)\/([a-zA-Z0-9_-]+)/);
      if (match && match[1]) {
        sid = match[1];
        setVideoSessionId(sid);
      }
    }
    if (!sid) {
      showToast('error', 'Upload a video before starting inference.');
      return;
    }
    setFramesProcessed(0);
    setFps(0);
    setTubes([]);
    useInferenceStore.getState().resetStats();
    resetBBoxCache();
    setIsStarting(true);
    try {
      if (pendingBackendResetRef?.current) {
        await pendingBackendResetRef.current.catch(() => {});
      }
      const tracePx = useInferenceStore.getState().tracePx;
      const response = await fetch(
        `${getApiBaseUrl()}/video/start/${sid}?trace_px=${encodeURIComponent(tracePx)}`,
        { method: 'POST' }
      );
      if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        throw new Error(body.detail || body.message || 'Unable to start inference');
      }
      setIsRunning(true);
      showToast('success', 'Inference started');
      addLog('Inference active on uploaded video.', 'success');
    } catch (error) {
      setIsRunning(false);
      showToast('error', error instanceof Error ? error.message : 'Unable to start inference');
    } finally {
      setIsStarting(false);
    }
  };

  // A camera recording is already a completed input video. Start its normal
  // uploaded-video inference flow automatically after the upload returns a
  // backend session ID, so Record -> review -> inference is one workflow.
  useEffect(() => {
    if (!autoStartRecordedInference || !videoSessionId || sourceType !== 'uploaded-video') return;
    setAutoStartRecordedInference(false);
    void startVideoInference();
  }, [autoStartRecordedInference, videoSessionId, sourceType]);

  return {
    customVideoUrl,
    setCustomVideoUrl,
    localPreviewUrl,
    setLocalPreviewUrl,
    videoSessionId,
    setVideoSessionId,
    customVideoName,
    setCustomVideoName,
    autoStartRecordedInference,
    setAutoStartRecordedInference,
    videoDimensions,
    setVideoDimensions,
    initialUploadFile,
    setInitialUploadFile,
    handleVideoUploaded,
    handleClearVideo,
    startVideoInference,
  };
}

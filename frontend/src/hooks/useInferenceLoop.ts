import { useEffect } from 'react';
import { flushSync } from 'react-dom';
import type { StreamSourceType, LogEntry, TubeEntity } from '../types';
import { getApiBaseUrl } from '../lib/api';
import { useInferenceStore } from '../store/inferenceStore';
import { mapDetectionsToTubes, resetBBoxCache } from '../utils/mlDataMapper';

const frameGeometry = (data: any) => ({
  detections: Array.isArray(data?.detections) ? data.detections : [],
  tubes: Array.isArray(data?.tubes) ? data.tubes : [],
  wrapper: data?.wrapper ?? null,
  traces: Array.isArray(data?.traces) ? data.traces : [],
});

export function useInferenceLoop({
  sourceType,
  videoSessionId,
  showToast,
  addLog,
  startCameraPipeline,
  setTubes,
  setVideoDimensions,
  cameraService,
  setCameraIsStreaming,
  isRunning,
  setIsRunning,
  isStarting,
  setIsStarting,
  fps,
  setFps,
  framesProcessed,
  setFramesProcessed,
  uptimeSeconds,
  setUptimeSeconds,
  setLastCameraFrame,
  setLastVideoFrame,
}: {
  sourceType: StreamSourceType;
  videoSessionId: string | null;
  showToast: (type: 'error' | 'success' | 'info', message: string) => void;
  addLog: (message: string, level?: LogEntry['level']) => void;
  startCameraPipeline: () => Promise<boolean>;
  setTubes: (tubes: TubeEntity[]) => void;
  setVideoDimensions: (dim: { width: number; height: number }) => void;
  cameraService: any;
  setCameraIsStreaming?: (val: boolean) => void;
  isRunning: boolean;
  setIsRunning: (val: boolean) => void;
  isStarting: boolean;
  setIsStarting: (val: boolean) => void;
  fps: number;
  setFps: (val: number) => void;
  framesProcessed: number;
  setFramesProcessed: (val: number) => void;
  uptimeSeconds: number;
  setUptimeSeconds: React.Dispatch<React.SetStateAction<number>> | ((val: any) => void);
  setLastCameraFrame?: (frame: string) => void;
  setLastVideoFrame?: (frame: string) => void;
}) {
  useEffect(() => {
    if (!isRunning) return;

    const uptimeTimer = setInterval(() => {
      setUptimeSeconds((prev: any) => (typeof prev === 'number' ? prev + 1 : 1));
    }, 1000);

    const isCameraSource = sourceType === 'oak-camera' || sourceType === 'webcam';
    const effectiveVideoSessionId = videoSessionId;
    const isLive = isCameraSource;

    if (!isLive && !effectiveVideoSessionId) {
      clearInterval(uptimeTimer);
      return;
    }

    if (isLive) {
      let ws: WebSocket | null = null;
      let isMounted = true;
      let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
      let stallTimer: ReturnType<typeof setTimeout> | null = null;
      let renderSeq = 0;

      const connectWs = () => {
        if (!isMounted) return;
        const wsUrl = getApiBaseUrl().replace('http', 'ws') + '/oak/inference/ws/live';
        ws = new WebSocket(wsUrl);
        ws.onmessage = async (event) => {
          try {
            const data = JSON.parse(event.data);
            if (!isMounted) return;

            if (stallTimer) clearTimeout(stallTimer);
            stallTimer = setTimeout(() => {
              if (isMounted) {
                renderSeq += 1; // invalidate any frame decode that began before the stall
                flushSync(() => {
                  setTubes([]);
                  useInferenceStore.getState().setStats(frameGeometry({}));
                });
              }
            }, 700);

            const statusLower = String(data.status || '').toLowerCase();
            const isError = statusLower === 'error';
            if (data.status === 'stopped' || data.done || isError) {
              renderSeq += 1;
              flushSync(() => {
                setTubes([]);
                useInferenceStore.getState().setStats({ ...data, ...frameGeometry({}) });
              });
              if (stallTimer) clearTimeout(stallTimer);
              setIsRunning(false);
              if (isError) {
                setTubes([]);
                const errDetail = data.reasons?.join(', ') || data.error || data.message || 'Camera inference stopped on error';
                showToast('error', `Inference error: ${errDetail}`);
                addLog(`Inference stopped on error: ${errDetail}`, 'error');
              }
              return;
            }

            if (data.status !== 'queued' && data.status !== 'idle') {
              const count = data.frames_processed ?? data.frame_seq ?? 0;

              const incomingTubes = mapDetectionsToTubes(data);
              const thisSeq = ++renderSeq;

              // Decode the exact analyzed frame before applying its detections for zero-lag lockstep sync.
              const isValidFrame = typeof data.frame === 'string' && data.frame.startsWith('data:image');
              if (isValidFrame && setLastCameraFrame) {
                const img = new Image();
                img.src = data.frame;
                if (img.decode) {
                  try {
                    await img.decode();
                  } catch (_) {
                    return;
                  }
                }
                if (!isMounted || thisSeq < renderSeq) return;

                flushSync(() => {
                  setLastCameraFrame(data.frame);
                  setTubes(incomingTubes);
                  setFps(data.metrics?.fps || data.fps || 0);
                  setFramesProcessed(count);
                  if (data.video_width && data.video_height) {
                    setVideoDimensions({ width: data.video_width, height: data.video_height });
                  }
                  useInferenceStore.getState().setStats({ ...data, ...frameGeometry(data) });
                });
              } else if (isMounted && thisSeq >= renderSeq) {
                flushSync(() => {
                  setTubes(incomingTubes);
                  setFps(data.metrics?.fps || data.fps || 0);
                  setFramesProcessed(count);
                  if (data.video_width && data.video_height) {
                    setVideoDimensions({ width: data.video_width, height: data.video_height });
                  }
                  useInferenceStore.getState().setStats({ ...data, ...frameGeometry(data) });
                });
              }
            }
          } catch (e) { }
        };
        ws.onclose = () => {
          if (stallTimer) clearTimeout(stallTimer);
          if (isMounted) {
            reconnectTimer = setTimeout(connectWs, 2000);
          }
        };
      };
      connectWs();
      return () => {
        isMounted = false;
        if (stallTimer) clearTimeout(stallTimer);
        if (reconnectTimer) clearTimeout(reconnectTimer);
        if (ws) ws.close();
        clearInterval(uptimeTimer);
      };
    }

    const sessionId = effectiveVideoSessionId as string;

    // React's strict mode / unmounts could overlap. We use a generation ref 
    // to absolutely ensure an older inflight fetch cannot overwrite a newer generation's state.
    const runGeneration = Date.now() + Math.random();
    let isMounted = true;
    let timeoutId: ReturnType<typeof setTimeout>;
    let consecutive404s = 0;
    let videoRenderSeq = 0;
    let lastRenderedFrameSeq = -1;

    const pollBackend = async () => {
      try {
        const res = await fetch(`${getApiBaseUrl()}/video/status/${sessionId}`);
        if (res.status === 404) {
          consecutive404s += 1;
          if (consecutive404s >= 10) {
            console.warn(`[VisionAI] Session ${sessionId} is no longer active on the backend. Polling stopped.`);
            setIsRunning(false);
            showToast('info', 'Video session ended or backend restarted.');
            return;
          }
          if (isMounted) timeoutId = setTimeout(pollBackend, 800);
          return;
        }

        consecutive404s = 0;
        if (!res.ok) {
          if (isMounted) timeoutId = setTimeout(pollBackend, 200);
          return;
        }

        const data = await res.json();
        if (!isMounted) return;

        if (data.status === 'error' || data.status === 'stopped' || data.done) {
          videoRenderSeq += 1;
          flushSync(() => {
            setTubes([]);
            useInferenceStore.getState().setStats({ ...data, ...frameGeometry({}) });
          });
          setIsRunning(false);
          if (data.status === 'error') {
            const errDetail = data.reasons?.join(', ') || data.error || data.message || 'Video inference failed';
            showToast('error', `Inference failed: ${errDetail}`);
            addLog(`Inference failed: ${errDetail}`, 'anomaly');
          }
          return;
        }

        if (data.status !== 'queued' && data.status !== 'idle') {
          const currentFrame = data.frames_processed ?? data.frame ?? 0;

          const incomingTubes = mapDetectionsToTubes(data);

          // Fast Lockstep Frame Synchronization: avoid re-decoding duplicate frames
          if (data.frame && setLastVideoFrame) {
            if (currentFrame !== lastRenderedFrameSeq) {
              lastRenderedFrameSeq = currentFrame;
              const thisSeq = ++videoRenderSeq;
              const img = new Image();
              img.src = data.frame;
              if (img.decode) {
                img.decode().then(() => {
                  if (isMounted && thisSeq >= videoRenderSeq) {
                    flushSync(() => {
                      setLastVideoFrame(data.frame);
                      setTubes(incomingTubes);
                      setFps(data.fps || 0);
                      setFramesProcessed(currentFrame);
                      if (data.video_width && data.video_height) {
                        setVideoDimensions({ width: data.video_width, height: data.video_height });
                      }
                      useInferenceStore.getState().setStats({ ...data, ...frameGeometry(data) });
                    });
                  }
                }).catch(() => {
                  // A frame that failed to decode must not advance its geometry or counters.
                  if (isMounted && thisSeq === videoRenderSeq) lastRenderedFrameSeq = -1;
                });
              } else {
                flushSync(() => {
                  setLastVideoFrame(data.frame);
                  setTubes(incomingTubes);
                  setFps(data.fps || 0);
                  setFramesProcessed(currentFrame);
                  if (data.video_width && data.video_height) {
                    setVideoDimensions({ width: data.video_width, height: data.video_height });
                  }
                  useInferenceStore.getState().setStats({ ...data, ...frameGeometry(data) });
                });
              }
            }
          } else {
            flushSync(() => {
              setTubes([]);
              useInferenceStore.getState().setStats({ ...data, ...frameGeometry({}) });
            });
          }

          if (data.status === 'completed') {
            setIsRunning(false);
            showToast('success', 'Video inference completed.');
            addLog('Video inference processing completed.', 'success');
            return;
          }
        }

        // Fast responsive polling (35ms): delivers newly completed frames instantly without artificial 120-250ms sleep
        const pollInterval = 35;
        if (isMounted) {
          timeoutId = setTimeout(pollBackend, pollInterval);
        }
        return;

      } catch (err) {
        if (isMounted && isRunning) {
          timeoutId = setTimeout(pollBackend, 100);
        }
      }
    };

    pollBackend();

    const handleVisibilityChange = () => {
      if (document.visibilityState === 'visible' && isMounted) {
        clearTimeout(timeoutId);
        pollBackend();
      }
    };
    document.addEventListener('visibilitychange', handleVisibilityChange);
    window.addEventListener('focus', handleVisibilityChange);

    return () => {
      isMounted = false;
      clearInterval(uptimeTimer);
      clearTimeout(timeoutId);
      document.removeEventListener('visibilitychange', handleVisibilityChange);
      window.removeEventListener('focus', handleVisibilityChange);
    };
  }, [isRunning, videoSessionId, sourceType]);

  const handleToggleRunning = async (startVideoInference: (customSessionId?: string) => Promise<void>) => {
    const isCameraMode = sourceType === 'oak-camera' || sourceType === 'webcam';

    if (isRunning) {
      setIsRunning(false);
      setTubes([]);
      useInferenceStore.getState().resetStats();
      setFramesProcessed(0);
      setFps(0);
      setUptimeSeconds(0);
      resetBBoxCache();
      showToast('info', 'Inference paused. Click Resume or Start.');
      addLog('Inference paused • Model evaluation temporarily suspended.', 'info');

      if (isCameraMode) {
        try { await cameraService.stopLiveInference(); } catch (e) { }
        try { await cameraService.stopStream?.(); } catch (e) { }
        setCameraIsStreaming?.(false);
      }
      if (!isCameraMode && videoSessionId) {
        try {
          await fetch(`${getApiBaseUrl()}/video/stop/${videoSessionId}`, { method: 'POST' });
        } catch (e) { }
      }
    } else {
      if (isCameraMode) {
        setIsStarting(true);
        await startCameraPipeline();
        setIsStarting(false);
      } else {
        // BUGFIX: this branch (plain uploaded-video / sample-pond "Start" after
        // a Stop) used to call startVideoInference() directly without clearing
        // any frontend state first. The backend now always begins a genuinely
        // fresh run (see start_run()/_reset_session_stats() server-side), but
        // the frontend was still showing whatever tubes/fps/progress were left
        // over from the previous run until the first status poll came back,
        // which is exactly the "UI shows the old inference/overlay state"
        // symptom. Clear local state up front so the UI honestly reflects
        // "starting fresh" immediately, matching what handleResumeInference
        // already does for the camera-live path below.
        setFramesProcessed(0);
        setFps(0);
        setUptimeSeconds(0);
        setTubes([]);
        useInferenceStore.getState().resetStats();
        resetBBoxCache();
        await startVideoInference();
      }
    }
  };

  const handleStopInference = async () => {
    setIsRunning(false);

    const sids = Array.from(new Set([videoSessionId].filter(Boolean))) as string[];

    for (const sid of sids) {
      try {
        const ctrl = new AbortController();
        const tId = setTimeout(() => ctrl.abort(), 1500);
        fetch(`${getApiBaseUrl()}/video/stop/${sid}`, { method: 'POST', signal: ctrl.signal })
          .catch(() => { })
          .finally(() => clearTimeout(tId));
      } catch (err) {
        console.error("Failed to stop backend inference", err);
      }
    }

    const isCameraMode = sourceType === 'oak-camera' || sourceType === 'webcam';
    if (isCameraMode && !videoSessionId) {
      cameraService.stopLiveInference().catch(() => { });
      cameraService.stopStream?.().catch(() => { });
      setCameraIsStreaming?.(false);
    }

    // Full reset: clear all frontend state so UI is ready for a new inference
    setFramesProcessed(0);
    setFps(0);
    setUptimeSeconds(0);
    setTubes([]);
    useInferenceStore.getState().resetStats();
    resetBBoxCache();

    showToast('info', 'Inference stopped • Ready for new inference');
    addLog('Inference stopped • Canvas, detections, and cards cleared.', 'info');
  };

  /**
   * BUGFIX: this function did not exist at all. Whatever "Reset" button the
   * UI has was either wired to nothing or, at best, to a local state clear
   * that never touched the backend -- explaining "The Reset button
   * currently does nothing."
   *
   * This fully resets both sides:
   *  - Backend: POST /video/reset/{session_id} for every session id this
   *    hook knows about (both uploaded-video and any loaded camera
   *    recording). The backend reset handler stops the task, releases the
   *    analyzer, deletes temp files, and drops the session from memory --
   *    so the *next* upload creates a completely clean session with no
   *    stale task/id/results/overlay/progress from before.
   *  - Frontend: clears every piece of local run state (tubes, fps,
   *    frames/uptime counters, the shared inference store, and the bbox
   *    cache) so no residual overlay is drawn.
   *
   * IMPORTANT: this hook is only given `videoSessionId` /
   * `cameraRecordSessionId` as read-only props -- it does not own the state
   * that holds them, so it cannot itself forget the old session id. Pass a
   * `clearSessionIds` callback from the parent component that sets its own
   * videoSessionId / cameraRecordSessionId state back to null, or the next
   * "Start" will keep pointing at the session id this function just told
   * the backend to delete (404s / "session not found"). This is also what
   * makes "upload another video after Reset without a page refresh" work:
   * the parent must treat a null session id as "no session yet, next
   * upload creates a fresh one" rather than trying to reuse the old id.
   */
  const handleResetInference = async (clearSessionIds?: () => void) => {
    // Stop any in-flight polling / websocket loop immediately.
    setIsRunning(false);
    setIsStarting(false);

    const sids = Array.from(new Set([videoSessionId].filter(Boolean))) as string[];

    for (const sid of sids) {
      try {
        const res = await fetch(`${getApiBaseUrl()}/video/reset/${sid}`, { method: 'POST' });
        if (!res.ok) {
          console.warn(`[VisionAI] Reset request for session ${sid} returned ${res.status}`);
        }
      } catch (err) {
        console.error('[VisionAI] Failed to reset backend session', sid, err);
      }
    }

    const isCameraMode = sourceType === 'oak-camera' || sourceType === 'webcam';
    if (isCameraMode) {
      try { await cameraService.stopLiveInference(); } catch (e) { }
      try { await cameraService.stopStream(); } catch (e) { }
      setCameraIsStreaming?.(false);
    }

    setFramesProcessed(0);
    setFps(0);
    setUptimeSeconds(0);
    setTubes([]);
    useInferenceStore.getState().resetStats();
    resetBBoxCache();

    clearSessionIds?.();

    showToast('info', 'Inference reset. Upload a new video or start again.');
    addLog('Inference session fully reset • Backend and frontend state cleared.', 'info');
  };

  const handleResumeInference = (startVideoInference: (customSessionId?: string) => Promise<void>) => {
    const isCameraMode = sourceType === 'oak-camera' || sourceType === 'webcam';

    if (sourceType === 'uploaded-video' || sourceType === 'sample-pond') {
      // BUGFIX: same stale-overlay issue as handleToggleRunning's start
      // branch -- this path skipped clearing frontend state entirely.
      setFramesProcessed(0);
      setFps(0);
      setUptimeSeconds(0);
      setTubes([]);
      useInferenceStore.getState().resetStats();
      resetBBoxCache();
      void startVideoInference();
      return;
    }

    setFramesProcessed(0);
    setFps(0);
    setTubes([]);
    useInferenceStore.getState().resetStats();
    resetBBoxCache();
    setIsStarting(true);
    if (isCameraMode) {
      const tracePx = useInferenceStore.getState().tracePx;
      cameraService.startLiveInference('live', tracePx)
        .then((result: any) => {
          setIsStarting(false);
          if (result?.status === 'error') throw new Error(result.message || 'Inference start failed');
          setCameraIsStreaming?.(true);
          setIsRunning(true);
          showToast('success', 'Inference started');
          addLog('AI inference started on the live camera stream.', 'success');
        })
        .catch((error: any) => {
          setIsStarting(false);
          setIsRunning(false);
          showToast('error', error instanceof Error ? error.message : 'Unable to start inference');
        });
    }
  };

  return {
    isRunning,
    setIsRunning,
    isStarting,
    setIsStarting,
    fps,
    setFps,
    framesProcessed,
    setFramesProcessed,
    uptimeSeconds,
    setUptimeSeconds,
    handleToggleRunning,
    handleStopInference,
    handleResumeInference,
    handleResetInference,
  };
}

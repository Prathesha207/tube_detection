import { useEffect } from 'react';
import { flushSync } from 'react-dom';
import type { StreamSourceType, LogEntry, TubeEntity } from '../types';
import { getApiBaseUrl } from '../lib/api';
import { useInferenceStore } from '../store/inferenceStore';
import { mapDetectionsToTubes } from '../utils/mlDataMapper';

const frameGeometry = (data: any) => ({
  detections: Array.isArray(data?.detections) ? data.detections : [],
  tubes: Array.isArray(data?.tubes) ? data.tubes : [],
  wrapper: data?.wrapper ?? null,
  traces: Array.isArray(data?.traces) ? data.traces : [],
});

const emptyStallStats = () => ({
  ...frameGeometry({}),
  heads_count: 0,
  tails_count: 0,
  heads_visible: 0,
  tails_visible: 0,
  class_counts: {},
  tube_counts: {},
  bigger_tube: null,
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
                  useInferenceStore.getState().setStats(emptyStallStats());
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
        setFramesProcessed(0);
        setFps(0);
        setUptimeSeconds(0);
        setTubes([]);
        useInferenceStore.getState().resetStats();
        await startVideoInference();
      }
    }
  };

  const handleResumeInference = (startVideoInference: (customSessionId?: string) => Promise<void>) => {
    const isCameraMode = sourceType === 'oak-camera' || sourceType === 'webcam';

    if (sourceType === 'uploaded-video' || sourceType === 'sample-pond') {
      setFramesProcessed(0);
      setFps(0);
      setUptimeSeconds(0);
      setTubes([]);
      useInferenceStore.getState().resetStats();
      void startVideoInference();
      return;
    }

    setFramesProcessed(0);
    setFps(0);
    setTubes([]);
    useInferenceStore.getState().resetStats();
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
    setIsStarting,
    fps,
    setFps,
    framesProcessed,
    setFramesProcessed,
    uptimeSeconds,
    setUptimeSeconds,
    handleToggleRunning,
    handleResumeInference,
  };
}

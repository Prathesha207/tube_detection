import { api } from "../../lib/api";
import { DEFAULT_TRACE_PX, MIN_TRACE_PX, MAX_TRACE_PX } from "../../utils/constants";

export interface CameraData {
  id?: number;
  name?: string;
  ip_address?: string;
  resolution?: string;
  fps?: number;
  rotation_angle?: number;
  control_mode?: 'auto' | 'manual';
  exposure?: number;
  gain?: number;
  focus?: number;
  brightness?: number;
  contrast?: number;
  auto_focus?: boolean;
  auto_exposure?: boolean;
  is_enabled?: boolean;
  recording_format?: string;
  recording_video_path?: string | null;
}

export const cameraService = {
  async checkCamera() {
    const res = await api.get("/camera/");
    return res.data;
  },

  async createCamera(data: CameraData) {
    const res = await api.post("/camera/create", data);
    return res.data;
  },

  async enableCamera(id: string | number) {
    const res = await api.post(`/camera/enable/${id}`);
    return res.data;
  },

  async disableCamera(id: string | number) {
    const res = await api.post(`/camera/disable/${id}`);
    return res.data;
  },

  async updateCamera(id: string | number, data: CameraData) {
    const res = await api.put(`/camera/update/${id}`, data);
    return res.data;
  },

  async deleteCamera(id: string | number) {
    const res = await api.delete(`/camera/${id}`);
    return res.data;
  },

  async start(payload?: { camera_id?: number; ip_address?: string }) {
    const res = await api.post("/oak/start", payload || {});
    if (res.data?.status === 'error') {
      throw new Error(res.data.message || 'Camera start failed');
    }
    return res.data;
  },

  async stop() {
    const res = await api.post("/oak/stop");
    return res.data;
  },

  async startStream() {
    const res = await api.post("/oak/stream/start");
    return res.data;
  },

  async stopStream() {
    const res = await api.post("/oak/stream/stop");
    return res.data;
  },

  async startLiveInference(sessionId: string = "live", tracePx?: number | null) {
    const effectiveTracePx =
      tracePx != null && Number.isFinite(tracePx) && tracePx > 0
        ? Math.min(MAX_TRACE_PX, Math.max(MIN_TRACE_PX, Math.round(tracePx)))
        : DEFAULT_TRACE_PX;
    const payload = { trace_px: effectiveTracePx };
    const res = await api.post(`/oak/inference/start/${sessionId}`, payload);
    return res.data;
  },

  async setTracePx(tracePx?: number | null) {
    const effectiveTracePx =
      tracePx != null && Number.isFinite(tracePx) && tracePx > 0
        ? Math.min(MAX_TRACE_PX, Math.max(MIN_TRACE_PX, Math.round(tracePx)))
        : DEFAULT_TRACE_PX;
    const res = await api.post(`/oak/trace_px?trace_px=${effectiveTracePx}`);
    return res.data;
  },

  async stopLiveInference() {
    const res = await api.post("/oak/inference/stop");
    return res.data;
  },

  async pauseLiveInference() {
    const res = await api.post("/oak/inference/pause");
    return res.data;
  },

  async resumeLiveInference() {
    const res = await api.post("/oak/inference/resume");
    return res.data;
  },

  async health() {
    const res = await api.get("/oak/health");
    return res.data;
  },

  async updateLiveControls(id: string | number | undefined, data: any) {
    try {
      const res = await api.post("/oak/controls", data);
      return res.data;
    } catch {
      if (id) {
        const res = await api.patch(`/camera/live-controls/${id}`, data);
        return res.data;
      }
    }
  },

  async resetCameraControls() {
    try {
      const res = await api.post("/oak/controls/reset");
      return res.data;
    } catch {
      const res = await api.post("/oak/controls", { reset: true, auto_exposure: false, auto_focus: false, brightness: 0, contrast: 50 });
      return res.data;
    }
  },

  async recalibrateControls() {
    const res = await api.post("/oak/controls/calibrate");
    return res.data;
  },

  async saveLiveControls() {
    const res = await api.post("/oak/controls/save");
    return res.data;
  },

   async updateInferenceMode(mode: "testing" | "production") {
    const res = await api.patch("/camera/inference-mode", { mode });
    return res.data;
  },

  async getAvailableDevices() {
    try {
      const res = await api.get("/oak/devices");
      return res.data || [];
    } catch {
      return [];
    }
  },

  async getStoragePath(): Promise<{ storage_path: string; default_path: string }> {
    const res = await api.get("/camera/storage-path");
    return res.data;
  },

  async setStoragePath(path: string | null): Promise<{ storage_path: string; default_path: string }> {
    const res = await api.post("/camera/storage-path", { path });
    return res.data;
  },

  async browseFolder(initialDir?: string): Promise<{ path: string | null; canceled: boolean }> {
    const res = await api.post("/camera/browse-folder", { initial_dir: initialDir });
    return res.data;
  },
};

export default cameraService;

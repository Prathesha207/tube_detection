/**
 * Persists and restores the active inference session across page refreshes.
 *
 * Only sessionStorage is used — it survives Ctrl+R but is cleared when the
 * browser tab / Electron window is actually closed, so a genuine new launch
 * always starts fresh.
 */

const KEY = 'vision_monitor_session_state';

export interface PersistedSessionState {
  sourceType: string;
  videoSessionId: string | null;
  customVideoUrl: string | undefined;
  customVideoName: string | undefined;
  selectedTubeId?: string | null;
  videoDimensions?: { width: number; height: number } | null;
  isRunning?: boolean;
  tracePx?: number;
}

export function saveSessionState(state: Partial<PersistedSessionState>) {
  try {
    const existing = loadSessionState() ?? ({} as PersistedSessionState);
    const merged: any = { ...existing, ...state };
    for (const k of Object.keys(merged)) {
      if (merged[k] === undefined || merged[k] === null || merged[k] === '') {
        delete merged[k];
      }
    }
    if (Object.keys(merged).length === 0) {
      sessionStorage.removeItem(KEY);
    } else {
      sessionStorage.setItem(KEY, JSON.stringify(merged));
    }
  } catch {
    // sessionStorage quota exceeded or other error
  }
}

export function loadSessionState(): PersistedSessionState | null {
  try {
    const raw = sessionStorage.getItem(KEY);
    if (!raw) return null;
    return JSON.parse(raw) as PersistedSessionState;
  } catch {
    return null;
  }
}

export function clearSessionState() {
  try {
    sessionStorage.removeItem(KEY);
  } catch { }
}

/**
 * Clears active video/run keys from sessionStorage while keeping user-selected
 * settings like sourceType and tracePx intact across Ctrl+R.
 */
export function clearVideoSessionState() {
  try {
    const existing = loadSessionState();
    if (!existing) return;
    const preserved: Partial<PersistedSessionState> = {};
    if (existing.sourceType) preserved.sourceType = existing.sourceType;
    if (typeof existing.tracePx === 'number') preserved.tracePx = existing.tracePx;
    if (Object.keys(preserved).length === 0) {
      sessionStorage.removeItem(KEY);
    } else {
      sessionStorage.setItem(KEY, JSON.stringify(preserved));
    }
  } catch { }
}

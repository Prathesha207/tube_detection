import { useState, useCallback, useEffect } from 'react';
import type { LogEntry } from '../types';
import { MAX_LOG_ENTRIES, TOAST_AUTO_DISMISS_MS } from '../utils/constants';

export type ToastType = 'error' | 'success' | 'info';

export interface ToastMessage {
  type: ToastType;
  message: string;
}

export function useToastAndLogs() {
  const [toast, setToast] = useState<ToastMessage | null>(null);
  const [logs, setLogs] = useState<LogEntry[]>([]);

  const showToast = useCallback((type: 'error' | 'success' | 'info', message: string) => {
    setToast({ type, message });
    setTimeout(() => {
      setToast((prev) => (prev?.message === message ? null : prev));
    }, TOAST_AUTO_DISMISS_MS);
  }, []);

  // Bridge imperative showToast() custom events from lib/toast.ts into the UI Toast component.
  useEffect(() => {
    const onAppToast = (ev: Event) => {
      const detail = (ev as CustomEvent)?.detail;
      if (!detail?.message) return;
      const mappedType: ToastType = detail.type === 'warning' ? 'info' : (detail.type || 'info');
      showToast(mappedType, String(detail.message));
    };
    window.addEventListener('app-toast', onAppToast);
    return () => window.removeEventListener('app-toast', onAppToast);
  }, [showToast]);

  const addLog = useCallback((message: string, level: LogEntry['level'] = 'info') => {
    const now = new Date();
    const timeStr = now.toTimeString().split(' ')[0];
    const newEntry: LogEntry = {
      id: `log-${Date.now()}-${Math.random().toString(36).substring(2, 5)}`,
      timestamp: timeStr,
      message,
      level,
    };
    setLogs((prev) => [...prev.slice(-MAX_LOG_ENTRIES), newEntry]);
  }, []);

  return {
    toast,
    setToast,
    showToast,
    logs,
    setLogs,
    addLog,
  };
}

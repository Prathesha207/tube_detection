import React from 'react';

export interface DepthTelemetry {
  depth_width?: number;
  depth_height?: number;
  valid_pct?: number;
  center_z_mm?: number | null;
  colormap_min_mm?: number;
  colormap_max_mm?: number;
  aligned_to_rgb?: boolean;
}

export interface DepthHoverPoint {
  x_px: number;
  y_px: number;
  z_mm: number | null;
  valid_ratio?: number;
}

interface DepthHudProps {
  telemetry: DepthTelemetry | null;
  hoverPoint: DepthHoverPoint | null;
  isHovering: boolean;
  className?: string;
}

export const DepthHud: React.FC<DepthHudProps> = ({
  telemetry,
  hoverPoint,
  isHovering,
  className = '',
}) => {
  const hasDepth = typeof hoverPoint?.z_mm === 'number';
  const centerText =
    telemetry?.center_z_mm !== null && telemetry?.center_z_mm !== undefined
      ? `${telemetry.center_z_mm.toFixed(0)} mm`
      : '—';
  const validText =
    typeof telemetry?.valid_pct === 'number' ? `${telemetry.valid_pct.toFixed(0)}%` : '—';
  const colormapText = `${telemetry?.colormap_min_mm ?? 300}–${telemetry?.colormap_max_mm ?? 1500} mm`;

  const statusText = !isHovering
    ? 'MOVE TO SAMPLE'
    : !hoverPoint
      ? 'SAMPLING'
      : hasDepth
        ? 'VALID DEPTH'
        : 'NO DEPTH';
  const statusColor = hasDepth
    ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/25'
    : isHovering
      ? 'bg-amber-500/15 text-amber-700 dark:text-amber-300 border-amber-500/25'
      : 'bg-[var(--bg-page)] text-[var(--text-secondary)] border-[var(--border-color)]';

  return (
    <div
      className={`pointer-events-auto w-64 max-w-[calc(100vw-2rem)] overflow-hidden rounded-2xl border border-[var(--border-color)] bg-[var(--bg-card)]/95 text-[var(--text-primary)] shadow-lg backdrop-blur-md select-none animate-in fade-in slide-in-from-bottom-2 duration-200 ${className}`}
      onClick={(e) => e.stopPropagation()}
      aria-live="polite"
      aria-label="Depth sample coordinates and stream telemetry"
    >
      <div className="flex items-center justify-between gap-2 px-3 py-2.5">
        <div className="flex min-w-0 items-center gap-2">
          <span
            className={`h-2.5 w-2.5 shrink-0 rounded-full ${hasDepth ? 'bg-emerald-500 shadow-[0_0_8px_rgba(16,185,129,0.55)]' : 'bg-sky-500'}`}
          />
          <span className="truncate text-[11px] font-black tracking-[0.12em] text-[var(--text-secondary)]">
            DEPTH SAMPLE
          </span>
        </div>
        <span className={`shrink-0 rounded-md border px-1.5 py-1 text-[9px] font-extrabold tracking-wide ${statusColor}`}>
          {statusText}
        </span>
      </div>

      <div className="mx-3 border-t border-[var(--border-color)]/80" />

      {hoverPoint ? (
        <div className="grid grid-cols-3 divide-x divide-[var(--border-color)]/80 px-1 py-2.5">
          <div className="flex flex-col items-center gap-1 px-1">
            <span className="text-[9px] font-bold uppercase tracking-[0.14em] text-[var(--text-secondary)]">X · PIXELS</span>
            <span className="font-mono text-[15px] font-extrabold tabular-nums">{hoverPoint.x_px}</span>
          </div>
          <div className="flex flex-col items-center gap-1 px-1">
            <span className="text-[9px] font-bold uppercase tracking-[0.14em] text-[var(--text-secondary)]">Y · PIXELS</span>
            <span className="font-mono text-[15px] font-extrabold tabular-nums">{hoverPoint.y_px}</span>
          </div>
          <div className="flex flex-col items-center gap-1 px-1">
            <span className="text-[9px] font-bold uppercase tracking-[0.14em] text-[var(--text-secondary)]">Z · DEPTH</span>
            {hasDepth ? (
              <span className="font-mono text-[15px] font-extrabold leading-5 tabular-nums text-cyan-700 dark:text-cyan-300">
                {hoverPoint.z_mm!.toFixed(0)} <span className="text-[10px] font-bold">mm</span>
              </span>
            ) : (
              <span className="font-mono text-[15px] font-bold leading-5 text-amber-600 dark:text-amber-300">—</span>
            )}
          </div>
        </div>
      ) : (
        <div className="px-3 py-3 text-center text-[11px] font-medium text-[var(--text-secondary)]">
          Hover over the depth image to inspect X, Y, and Z.
        </div>
      )}

      <div className="grid grid-cols-3 gap-1 border-t border-[var(--border-color)]/80 bg-[var(--bg-page)]/50 px-2 py-2">
        <div className="flex flex-col items-center gap-0.5">
          <span className="text-[8px] font-bold uppercase tracking-wider text-[var(--text-secondary)]">Center</span>
          <span className="font-mono text-[10px] font-bold tabular-nums">{centerText}</span>
        </div>
        <div className="flex flex-col items-center gap-0.5 border-x border-[var(--border-color)]/70">
          <span className="text-[8px] font-bold uppercase tracking-wider text-[var(--text-secondary)]">Valid pixels</span>
          <span className="font-mono text-[10px] font-bold tabular-nums text-emerald-600 dark:text-emerald-400">{validText}</span>
        </div>
        <div className="flex flex-col items-center gap-0.5">
          <span className="text-[8px] font-bold uppercase tracking-wider text-[var(--text-secondary)]">Range</span>
          <span className="font-mono text-[9px] font-bold tabular-nums">{colormapText}</span>
        </div>
      </div>
    </div>
  );
};

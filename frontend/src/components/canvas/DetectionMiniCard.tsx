import React, { useState } from 'react';
import type { TubeEntity } from '../../types';
import { Layers, ChevronDown, ChevronUp } from 'lucide-react';
import { TRACE_STYLE, getTubePalette } from '../../utils/tubeOverlayTheme';

interface DetectionMiniCardProps {
  tubes: TubeEntity[];
  selectedTubeId?: string | null;
  onSelectTube?: (id: string | null) => void;
  hoveredTubeId?: string | null;
  onHoverTube?: (id: string | null) => void;
  isRunning?: boolean;
  className?: string;
}

export const DetectionMiniCard: React.FC<DetectionMiniCardProps> = ({
  tubes,
  selectedTubeId,
  onSelectTube,
  hoveredTubeId,
  onHoverTube,
  isRunning = false,
  className = '',
}) => {
  const [isCollapsed, setIsCollapsed] = useState(false);

  // If there are no detections and inference is not running, hide the card
  if (tubes.length === 0 && !isRunning) {
    return null;
  }

  const activeTubes = tubes.filter((t) => !(t as any).held && t.status !== 'COASTED' && !t.is_coasting);
  const headsCount = activeTubes.filter((t) => t.role === 'HEAD').length;
  const tailsCount = activeTubes.filter((t) => t.role === 'TAIL').length;

  const formatWidth = (d: TubeEntity): string => {
    const rawDepth = d.width_mm_depth ?? d.width_mm;
    const wDepth: number | null = typeof rawDepth === 'number' ? rawDepth : null;
    const wPx: number | null = typeof d.width_px === 'number' ? d.width_px : null;

    if (typeof wDepth === 'number' && wDepth > 0) {
      return `${wDepth.toFixed(1)}mm`;
    }
    if (typeof wPx === 'number' && wPx > 0) {
      return `${wPx.toFixed(1)}px`;
    }
    return '--';
  };

  return (
          <div
            className={`pointer-events-auto w-fit min-w-[270px] max-w-[360px] rounded-xl bg-[var(--bg-card)]/95 dark:bg-slate-900/95 backdrop-blur-md border border-[var(--border-color)] dark:border-slate-700/80 shadow-xl overflow-hidden select-none transition-all duration-200 animate-in fade-in slide-in-from-bottom-2 ${className}`}
            onClick={(e) => e.stopPropagation()}
          >
            {/* Header Bar with Counts */}
            <div
              className="flex items-center justify-between gap-1.5 px-2.5 py-1.5 border-b border-[var(--border-color)]/70 dark:border-slate-800/80 bg-[var(--bg-card)]/60 cursor-pointer select-none"
              onClick={() => setIsCollapsed(!isCollapsed)}
              title={isCollapsed ? 'Expand detection card' : 'Collapse detection card'}
            >
              <div className="flex items-center gap-1.5 min-w-0">
                <Layers className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
                <span className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-secondary)] font-mono whitespace-nowrap">
                  ENDS ({activeTubes.length})
                </span>
              </div>

              <div className="flex items-center gap-1 text-[9.5px] font-mono shrink-0">
                <span className="inline-flex items-center px-1 py-0.2 rounded bg-sky-500/15 text-sky-400 font-bold">
                  {headsCount}H
                </span>
                <span className="text-[var(--border-color)]">•</span>
                <span className="inline-flex items-center px-1 py-0.2 rounded bg-slate-500/15 text-slate-300 font-bold">
                  {tailsCount}T
                </span>
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    setIsCollapsed(!isCollapsed);
                  }}
                  className="ml-0.5 p-0.5 rounded text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--border-color)]/50 transition-colors"
                  aria-label={isCollapsed ? 'Expand' : 'Collapse'}
                >
                  {isCollapsed ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
                </button>
              </div>
            </div>

            {/* Body: Compact List of detected tube ends with generous bottom padding so row #4 is never clipped */}
            {!isCollapsed && (
              <div
                className={`p-1.5 pb-2.5 flex flex-col gap-1 justify-start transition-all duration-200 ${
                  activeTubes.length > 4
                    ? 'h-auto max-h-[340px] overflow-y-auto invisible-scrollbar'
                    : 'h-auto'
                }`}
              >
                {activeTubes.length === 0 ? (
                  <div className="h-full flex items-center justify-center px-2 py-1.5 text-[10px] font-mono text-[var(--text-secondary)] gap-1.5">
                    <span className="w-1.5 h-1.5 rounded-full bg-sky-400 animate-pulse shrink-0" />
                    <span>Scanning...</span>
                  </div>
                ) : (
                  activeTubes.map((d, idx) => {
                    const isHead = String(d.role || '').toUpperCase() === 'HEAD';
                    const isSelected = selectedTubeId != null && String(d.id) === String(selectedTubeId);
                    const isHovered = hoveredTubeId != null && String(d.id) === String(hoveredTubeId);
                    const isBlue = String(d.tube_color || '').toLowerCase() === 'blue';
                    const palette = getTubePalette(d.tube_color, d.role);
                    const widthStr = formatWidth(d);
                    const hasWidth = widthStr !== '--';

              return (
                      <div
                        key={`mini-det-${d.id ?? idx}`}
                        onClick={() => onSelectTube?.(isSelected ? null : String(d.id))}
                        onMouseEnter={() => onHoverTube?.(String(d.id))}
                        onMouseLeave={() => onHoverTube?.(null)}
                        role="button"
                        tabIndex={0}
                        className={`flex items-center justify-between gap-1.5 px-2 py-1 rounded-lg font-mono text-[10.5px] border transition-all cursor-pointer shrink-0 ${
                          isSelected || isHovered
                            ? 'bg-sky-500/20 border-sky-400 text-[var(--text-primary)] shadow-xs ring-1 ring-sky-400/50'
                            : 'bg-[var(--bg-card)]/70 hover:bg-[var(--bg-card)] border-[var(--border-color)]/70 text-[var(--text-primary)] hover:border-sky-500/50'
                        }`}
                      >
                        {/* Swatch + ID displayed directly first */}
                        <div className="flex items-center gap-1 shrink-0">
                          <span
                            aria-hidden="true"
                            className={`w-2.5 h-2.5 rounded-none border-[1.5px] shrink-0 ${isHead ? 'border-dashed' : 'border-solid'}`}
                            style={{
                              borderColor: palette.swatchBorder,
                              backgroundColor: palette.swatchBg,
                            }}
                            title={isHead ? 'Dashed square box (HEAD)' : 'Solid square box (TAIL)'}
                          />
                          <span className="text-[10px] font-bold text-[var(--text-secondary)] font-mono">
                            ID:{d.displayId ?? d.id}
                          </span>

                          {/* Role badge */}
                          <span
                            className={`px-1.5 py-0.2 rounded text-[8.5px] font-black uppercase tracking-wider leading-tight ${
                              isBlue
                                ? (isHead ? 'bg-sky-500 text-white' : 'bg-cyan-600 text-white')
                                : (isHead ? 'bg-white text-slate-900 border border-slate-300' : 'bg-slate-200 text-slate-900 border border-slate-400')
                            }`}
                          >
                            {d.role || 'END'}
                          </span>

                          {/* Tube color badge */}
                          {d.tube_color && (
                            <span className={`px-1 py-0.2 rounded text-[8px] font-bold uppercase ${
                              isBlue
                                ? 'bg-sky-700 text-white'
                                : 'bg-white text-slate-900 border border-slate-300'
                            }`}>
                              {d.tube_color}
                            </span>
                          )}
                        </div>

                        {/* Width and Z-depth on right */}
                        <div className="flex items-center gap-1 shrink-0 text-[10px] font-mono">
                          {d.size === 'BIGGER' && (
                            <span className="px-1 py-0.2 rounded text-[7.5px] font-black uppercase tracking-wider bg-rose-500/20 text-rose-400 border border-rose-500/30">
                              BIG
                            </span>
                          )}
                          {d.size === 'SMALLER' && (
                            <span className="px-1 py-0.2 rounded text-[7.5px] font-black uppercase tracking-wider bg-amber-500/20 text-amber-400 border border-amber-500/30">
                              SML
                            </span>
                          )}
                          {d.size === 'SAME' && (
                            <span className="px-1 py-0.2 rounded text-[7.5px] font-black uppercase tracking-wider bg-emerald-500/20 text-emerald-400 border border-emerald-500/30">
                              EQ
                            </span>
                          )}
                          <span className="text-[var(--text-secondary)] opacity-60">w:</span>
                          <strong
                            className={`font-mono ${hasWidth
                                ? 'text-emerald-500 dark:text-emerald-400 font-bold'
                                : 'text-[var(--text-secondary)] opacity-60 font-normal'
                              }`}
                          >
                            {widthStr}
                          </strong>
                          {typeof d.z_mm === 'number' && (
                            <span className="font-mono text-[8.5px] font-bold px-1.5 py-0.2 rounded border leading-none whitespace-nowrap text-cyan-900 dark:text-cyan-300 bg-cyan-100/90 dark:bg-cyan-950/60 border-cyan-300 dark:border-cyan-500/40" title={`Distance: ${d.z_mm} mm`}>
                              z:{d.z_mm.toFixed(0)}mm
                            </span>
                          )}
                        </div>
                      </div>
                    );
                  })
                )}

                {activeTubes.length > 0 && (
                  <div className="mt-0.5 pt-1 border-t border-[var(--border-color)]/60 flex items-center justify-between gap-2 px-1 text-[8.5px] font-mono text-[var(--text-secondary)]">
                    <span className="inline-flex items-center gap-1">
                      <span className="w-2 h-2 border-[1.5px] border-dashed border-sky-500 inline-block" />
                      Head
                    </span>
                    <span className="inline-flex items-center gap-1">
                      <span className="w-2 h-2 border-[1.5px] border-solid border-cyan-500 inline-block" />
                      Tail
                    </span>
                    <span className="inline-flex items-center gap-1">
                      <span className="w-2.5 h-0.5 inline-block rounded-full" style={{ backgroundColor: TRACE_STYLE.core }} />
                      Trace
                    </span>
                    <span className="inline-flex items-center gap-1">
                      <span className="w-2.5 h-0 border-t-[1.5px] border-dashed border-slate-400 inline-block" />
                      After
                    </span>
                  </div>
                )}
              </div>
            )}
          </div>
        );
      };

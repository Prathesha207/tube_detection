import React, { useState, useEffect, useRef } from 'react';
import { Plus, Minus } from 'lucide-react';

export interface NumberStepperProps {
  value: number;
  onChange: (value: number) => void;
  min?: number;
  max?: number;
  step?: number;
  size?: 'sm' | 'md';
  suffix?: string;
  disabled?: boolean;
  ariaLabel?: string;
  className?: string;
}

export const NumberStepper: React.FC<NumberStepperProps> = ({
  value,
  onChange,
  min = 0,
  max = 999,
  step = 1,
  size = 'md',
  suffix,
  disabled = false,
  ariaLabel,
  className = '',
}) => {
  const [draft, setDraft] = useState<string>(String(value));
  const isFocusedRef = useRef(false);

  useEffect(() => {
    if (!isFocusedRef.current) {
      setDraft(String(value));
    }
  }, [value]);

  const clampValue = (num: number) => Math.min(max, Math.max(min, Math.round(num)));

  const commitDraft = (raw: string) => {
    const parsed = parseInt(raw, 10);
    if (Number.isNaN(parsed)) {
      setDraft(String(value));
      return;
    }
    const clamped = clampValue(parsed);
    setDraft(String(clamped));
    if (clamped !== value) {
      onChange(clamped);
    }
  };

  const handleIncrement = () => {
    if (disabled || value >= max) return;
    const next = clampValue(value + step);
    setDraft(String(next));
    onChange(next);
  };

  const handleDecrement = () => {
    if (disabled || value <= min) return;
    const next = clampValue(value - step);
    setDraft(String(next));
    onChange(next);
  };

  const sizeStyles = {
    sm: 'h-6 sm:h-7 p-0.5 rounded-lg text-xs',
    md: 'h-7 sm:h-8 p-0.5 rounded-xl text-xs sm:text-sm',
  };

  const btnSizeStyles = {
    sm: 'w-5 h-5 sm:w-6 sm:h-6 rounded-md',
    md: 'w-6 h-6 sm:w-7 sm:h-7 rounded-lg',
  };

  return (
    <div
      className={`inline-flex items-center bg-[var(--btn-secondary-bg)] border border-[var(--btn-secondary-border)] shadow-2xs shrink-0 select-none ${sizeStyles[size]} ${disabled ? 'opacity-50' : ''} ${className}`}
    >
      <button
        type="button"
        onClick={handleDecrement}
        aria-label={`Decrease ${ariaLabel || 'value'}`}
        disabled={disabled || value <= min}
        className={`flex items-center justify-center text-[var(--accent-pond)] hover:bg-[var(--btn-secondary-hover)] active:scale-95 font-bold cursor-pointer disabled:opacity-30 disabled:cursor-not-allowed ${btnSizeStyles[size]}`}
      >
        <Minus className="w-3.5 h-3.5" />
      </button>

      <div className="inline-flex items-center px-0.5">
        <input
          type="number"
          min={min}
          max={max}
          step={step}
          value={draft}
          disabled={disabled}
          aria-label={ariaLabel}
          onFocus={() => {
            isFocusedRef.current = true;
          }}
          onChange={(e) => {
            const raw = e.target.value;
            setDraft(raw);
            if (raw.trim() === '') return;
            const parsed = parseInt(raw, 10);
            if (!Number.isNaN(parsed) && parsed >= min && parsed <= max) {
              onChange(parsed);
            }
          }}
          onBlur={() => {
            isFocusedRef.current = false;
            commitDraft(draft);
          }}
          onKeyDown={(e) => {
            if (e.key === 'Enter') {
              isFocusedRef.current = false;
              commitDraft(draft);
              (e.currentTarget as HTMLInputElement).blur();
            } else if (e.key === 'Escape') {
              isFocusedRef.current = false;
              setDraft(String(value));
              (e.currentTarget as HTMLInputElement).blur();
            }
          }}
          className="w-8 sm:w-10 text-center font-mono font-black text-[var(--text-primary)] bg-transparent focus:outline-hidden p-0 m-0 [appearance:textfield] [&::-webkit-outer-spin-button]:appearance-none [&::-webkit-inner-spin-button]:appearance-none"
        />
        {suffix && (
          <span className="text-[10px] font-mono font-semibold text-[var(--text-secondary)] pr-1 pointer-events-none">
            {suffix}
          </span>
        )}
      </div>

      <button
        type="button"
        onClick={handleIncrement}
        aria-label={`Increase ${ariaLabel || 'value'}`}
        disabled={disabled || value >= max}
        className={`flex items-center justify-center text-[var(--accent-pond)] hover:bg-[var(--btn-secondary-hover)] active:scale-95 font-bold cursor-pointer disabled:opacity-30 disabled:cursor-not-allowed ${btnSizeStyles[size]}`}
      >
        <Plus className="w-3.5 h-3.5" />
      </button>
    </div>
  );
};

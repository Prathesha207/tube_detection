import React from 'react';
import { BookOpen, AlertTriangle, Sparkles } from 'lucide-react';
import { Modal, Button } from './ui';

interface HelpModalProps {
  isOpen: boolean;
  onClose: () => void;
}

export const HelpModal: React.FC<HelpModalProps> = ({ isOpen, onClose }) => {
  return (
    <Modal
      isOpen={isOpen}
      onClose={onClose}
      maxWidth="xl"
      icon={<BookOpen className="w-4 h-4 text-[var(--accent-pond)]" />}
      title="Vision Monitor • User Guide"
      description="Computer Vision Object Counting & Anomaly Detection"
      footer={
        <Button
          variant="primary"
          size="md"
          onClick={() => {
            onClose();
          }}
        >
          Got it!
        </Button>
      }
    >
      <div className="space-y-4 text-xs leading-relaxed text-[var(--text-primary)]">
        
        {/* Section 1: How Tube Tracing & Size Comparison Work */}
        <div className="p-3.5 rounded-2xl bg-[var(--bg-card-subtle)] border border-[var(--border-color)]">
          <h3 className="font-bold text-sm text-[var(--text-primary)] mb-1.5 flex items-center gap-1.5">
            <AlertTriangle className="w-4 h-4 text-[var(--accent-pond)]" />
            Tube Detection, Width &amp; Tracing
          </h3>
          <ul className="space-y-1.5 text-[var(--text-secondary)]">
            <li>&bull; <strong className="text-[var(--text-primary)]">Heads &amp; Tails:</strong> Dual-model YOLO11-seg tracks head/tail ends along with tube colour and mask contours inside the active ROI.</li>
            <li>&bull; <strong className="text-[var(--text-primary)]">Size &amp; Bigger Tube:</strong> Tail widths are measured from tubing masks and compared to label BIGGER / SMALLER / SAME.</li>
            <li>&bull; <strong className="text-[var(--text-primary)]">Depth (OAK-D):</strong> Aligned depth provides XYZ coordinates and physical diameter in millimetres (<code className="font-mono">width_mm_depth</code>).</li>
            <li>&bull; <strong className="text-[var(--text-primary)]">Wrapper Tracing:</strong> Adjust <code className="font-mono">Trace (px)</code> to trace tube paths exiting the wrapper and inspect exit coordinates.</li>
          </ul>
        </div>

        {/* Section 2: Vision Monitor Capabilities */}
        <div>
          <h3 className="font-bold text-sm text-[var(--text-primary)] mb-2 flex items-center gap-1.5">
            <Sparkles className="w-4 h-4 text-[var(--accent-tube)]" />
            Vision Capabilities
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs">
            <div className="p-2.5 rounded-xl bg-[var(--bg-card-subtle)] border border-[var(--border-color)]">
              <span className="font-bold text-[var(--accent-pond)]">RAW vs INFERENCE</span>
              <p className="text-[11px] text-[var(--text-secondary)] mt-0.5">
                Toggle between clean feed and YOLO11-seg masks, boxes, wrapper, and trace overlays on camera or video.
              </p>
            </div>

            <div className="p-2.5 rounded-xl bg-[var(--bg-card-subtle)] border border-[var(--border-color)]">
              <span className="font-bold text-[var(--accent-pond)]">Video &amp; OAK Camera Stream</span>
              <p className="text-[11px] text-[var(--text-secondary)] mt-0.5">
                Upload MP4/MKV/AVI videos or stream directly from an OAK-D RGB+Depth camera.
              </p>
            </div>
          </div>
        </div>

        {/* Section 3: Keyboard Shortcuts */}
        <div>
          <h3 className="font-bold text-xs uppercase tracking-wider text-[var(--text-secondary)] mb-1.5">
            Keyboard Shortcuts
          </h3>
          <div className="grid grid-cols-3 gap-2 text-xs font-mono">
            <div className="flex justify-between p-2 rounded-lg bg-[var(--bg-card-subtle)] border border-[var(--border-color)]">
              <span>Toggle Overlay:</span>
              <kbd className="px-1.5 py-0.5 bg-[var(--bg-card)] text-[var(--text-primary)] border border-[var(--border-color)] rounded-md font-bold shadow-xs">I</kbd>
            </div>
            <div className="flex justify-between p-2 rounded-lg bg-[var(--bg-card-subtle)] border border-[var(--border-color)]">
              <span>Pause / Resume:</span>
              <kbd className="px-1.5 py-0.5 bg-[var(--bg-card)] text-[var(--text-primary)] border border-[var(--border-color)] rounded-md font-bold shadow-xs">Space</kbd>
            </div>
            <div className="flex justify-between p-2 rounded-lg bg-[var(--bg-card-subtle)] border border-[var(--border-color)]">
              <span>Snapshot:</span>
              <kbd className="px-1.5 py-0.5 bg-[var(--bg-card)] text-[var(--text-primary)] border border-[var(--border-color)] rounded-md font-bold shadow-xs">S</kbd>
            </div>
          </div>
        </div>
      </div>
    </Modal>
  );
};

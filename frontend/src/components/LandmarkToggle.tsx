/**
 * SignBridge AI — Landmark Toggle Component
 */

interface LandmarkToggleProps {
  showHandLandmarks: boolean;
  showPose: boolean;
  showFace: boolean;
  onToggleHands: () => void;
  onTogglePose: () => void;
  onToggleFace: () => void;
}

export default function LandmarkToggle({
  showHandLandmarks,
  showPose,
  showFace,
  onToggleHands,
  onTogglePose,
  onToggleFace,
}: LandmarkToggleProps) {
  return (
    <div className="rounded-2xl border border-white/5 bg-white/[0.03] p-4 backdrop-blur-sm">
      <h3 className="text-xs font-semibold uppercase tracking-widest text-slate-400 mb-3">
        Landmark Overlay
      </h3>
      <div className="space-y-2">
        <ToggleRow
          label="Hand Landmarks"
          enabled={showHandLandmarks}
          onToggle={onToggleHands}
        />
        <ToggleRow
          label="Pose Skeleton"
          enabled={showPose}
          onToggle={onTogglePose}
        />
        <ToggleRow
          label="Face Landmarks"
          enabled={showFace}
          onToggle={onToggleFace}
          disabled
        />
      </div>
    </div>
  );
}

function ToggleRow({
  label,
  enabled,
  onToggle,
  disabled,
}: {
  label: string;
  enabled: boolean;
  onToggle: () => void;
  disabled?: boolean;
}) {
  return (
    <button
      onClick={onToggle}
      disabled={disabled}
      className={`flex w-full items-center justify-between rounded-lg px-3 py-2 text-sm transition-colors ${
        disabled
          ? 'opacity-40 cursor-not-allowed'
          : 'hover:bg-white/5 cursor-pointer'
      }`}
      role="switch"
      aria-checked={enabled}
      aria-label={`Toggle ${label}`}
    >
      <span className={enabled ? 'text-white' : 'text-slate-400'}>{label}</span>
      <div
        className={`flex h-6 w-11 items-center rounded-full p-0.5 transition-colors ${
          enabled ? 'bg-cyan-500' : 'bg-white/10'
        }`}
      >
        <div
          className={`h-5 w-5 rounded-full bg-white shadow-sm transition-transform ${
            enabled ? 'translate-x-5' : 'translate-x-0'
          }`}
        />
      </div>
    </button>
  );
}

/**
 * SignBridge AI — TypeScript Type Definitions
 */

// ── Landmark Types ─────────────────────────────────────────

export interface LandmarkPoint {
  x: number;
  y: number;
  z: number;
  visibility?: number;
}

export interface HandLandmarks {
  landmarks: LandmarkPoint[];
  worldLandmarks?: LandmarkPoint[];
  handedness: 'Left' | 'Right';
}

export interface PoseLandmarks {
  landmarks: LandmarkPoint[];
  worldLandmarks?: LandmarkPoint[];
}

export interface FrameLandmarks {
  leftHand: LandmarkPoint[] | null;
  rightHand: LandmarkPoint[] | null;
  pose: LandmarkPoint[] | null;
  timestamp: number;
}

// ── Prediction Types ───────────────────────────────────────

export interface RawPrediction {
  sign: string;
  confidence: number;
  is_demo: boolean;
  top_predictions?: TopPrediction[];
}

export interface TopPrediction {
  sign: string;
  confidence: number;
}

export interface PredictionResult {
  type: 'prediction';
  frame: number;
  buffer_progress: number;
  buffer_frames: number;
  sequence_length: number;
  has_left_hand: boolean;
  has_right_hand: boolean;
  has_pose: boolean;
  raw_prediction?: RawPrediction;
  committed_sign?: string;
  committed_confidence?: number;
  is_demo?: boolean;
  timestamp: number;
}

// ── Model Types ────────────────────────────────────────────

export interface ModelInfo {
  name: string;
  version: string;
  device: string;
  labels: string[];
  num_classes: number;
  sequence_length: number;
  total_features: number;
  is_loaded: boolean;
  is_demo: boolean;
}

export interface HealthStatus {
  status: string;
  model_loaded: boolean;
  demo_mode: boolean;
  device: string;
  version: string;
}

// ── App Settings ───────────────────────────────────────────

export interface AppSettings {
  // Display
  theme: 'dark' | 'light' | 'system';
  textSize: 'normal' | 'large' | 'xlarge';
  reducedMotion: boolean;
  highContrast: boolean;
  mirrorCamera: boolean;

  // Landmarks
  showHandLandmarks: boolean;
  showPose: boolean;
  showFaceLandmarks: boolean;

  // Recognition
  confidenceThreshold: number;
  sequenceLength: number;

  // TTS
  speechRate: number;
  speechVoice: string;

  // Language
  language: string;
}

export const DEFAULT_SETTINGS: AppSettings = {
  theme: 'dark',
  textSize: 'normal',
  reducedMotion: false,
  highContrast: false,
  mirrorCamera: true,
  showHandLandmarks: true,
  showPose: true,
  showFaceLandmarks: false,
  confidenceThreshold: 0.75,
  sequenceLength: 30,
  speechRate: 1.0,
  speechVoice: '',
  language: 'en',
};

// ── Camera Types ───────────────────────────────────────────

export type CameraStatus = 'idle' | 'requesting' | 'active' | 'error' | 'denied';

export interface CameraState {
  status: CameraStatus;
  error?: string;
  stream?: MediaStream;
}

// ── Sentence Builder Types ─────────────────────────────────

export interface SentenceWord {
  word: string;
  confidence: number;
  timestamp: number;
  isDemo: boolean;
}

export interface TranslationHistory {
  id: string;
  sentence: string;
  words: SentenceWord[];
  createdAt: number;
}

// ── WebSocket Types ────────────────────────────────────────

export type WSStatus = 'connecting' | 'connected' | 'disconnected' | 'error';

export interface WSMessage {
  type: string;
  [key: string]: unknown;
}

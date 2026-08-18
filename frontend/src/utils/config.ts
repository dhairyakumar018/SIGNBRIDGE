/**
 * SignBridge AI — Frontend Configuration
 *
 * All configurable values read from environment or sensible defaults.
 */

export const CONFIG = {
  // API
  API_URL: import.meta.env.VITE_API_URL || 'http://localhost:8000',
  WS_URL: import.meta.env.VITE_WS_URL || 'ws://localhost:8000',

  // Recognition
  SEQUENCE_LENGTH: Number(import.meta.env.VITE_SEQUENCE_LENGTH) || 30,
  CONFIDENCE_THRESHOLD: Number(import.meta.env.VITE_CONFIDENCE_THRESHOLD) || 0.75,
  SMOOTHING_WINDOW: Number(import.meta.env.VITE_SMOOTHING_WINDOW) || 5,
  WORD_COOLDOWN_MS: Number(import.meta.env.VITE_WORD_COOLDOWN_MS) || 1000,

  // Camera
  CAMERA_WIDTH: 640,
  CAMERA_HEIGHT: 480,
  TARGET_FPS: 30,

  // MediaPipe
  HAND_MODEL_PATH: 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm',

  // Features
  ENABLE_POSE: import.meta.env.VITE_ENABLE_POSE !== 'false',
  ENABLE_FACE: import.meta.env.VITE_ENABLE_FACE === 'true',
  ENABLE_TTS: import.meta.env.VITE_ENABLE_TTS !== 'false',

  // WebSocket
  WS_RECONNECT_INTERVAL: 3000,
  WS_MAX_RECONNECT_ATTEMPTS: 10,
} as const;

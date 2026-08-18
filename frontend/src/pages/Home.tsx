/**
 * SignBridge AI — Home Page (Main Translator)
 *
 * Primary page with camera feed, sign recognition, and sentence builder.
 */

import { useState, useCallback, useRef, useEffect } from 'react';
import CameraView from '../components/CameraView';
import PredictionDisplay from '../components/PredictionDisplay';
import SentenceBuilderUI from '../components/SentenceBuilder';
import StatusPanel from '../components/StatusPanel';
import LandmarkToggle from '../components/LandmarkToggle';
import { useCamera } from '../hooks/useCamera';
import { useFPS } from '../hooks/useFPS';
import { useSettings } from '../hooks/useSettings';
import { useHistory } from '../hooks/useHistory';
import { SignWebSocket } from '../services/websocket';
import { SentenceBuilder } from '../services/sentenceBuilder';
import { getModelInfo } from '../services/api';
import { mediaPipeVision } from '../services/mediapipe';
import type {
  PredictionResult,
  RawPrediction,
  ModelInfo,
  FrameLandmarks,
  SentenceWord,
} from '../types';

export default function Home() {
  // Camera
  const { status: cameraStatus, error: cameraError, videoRef, toggleCamera } = useCamera();
  const { fps, start: startFps, stop: stopFps } = useFPS();

  // Settings
  const { settings, updateSetting } = useSettings();

  // History
  const { addEntry } = useHistory();

  // State
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [lastPrediction, setLastPrediction] = useState<PredictionResult | null>(null);
  const [rawPrediction, setRawPrediction] = useState<RawPrediction | null>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [sentence, setSentence] = useState('');
  const [words, setWords] = useState<SentenceWord[]>([]);
  const [landmarks, setLandmarks] = useState<FrameLandmarks | null>(null);

  // Refs
  const wsRef = useRef<SignWebSocket | null>(null);
  const sentenceRef = useRef<SentenceBuilder | null>(null);
  const animFrameRef = useRef<number>(0);

  // Initialize sentence builder
  useEffect(() => {
    sentenceRef.current = new SentenceBuilder((s, w) => {
      setSentence(s);
      setWords(w);
    });
  }, []);

  // Fetch model info on mount
  useEffect(() => {
    const fetchInfo = async () => {
      try {
        const info = await getModelInfo();
        setModelInfo(info);
      } catch {
        // Backend might not be running yet
        console.warn('Could not fetch model info — is the backend running?');
      }
    };
    fetchInfo();
  }, []);

  // Handle prediction results from WebSocket
  const handlePrediction = useCallback((result: PredictionResult) => {
    setLastPrediction(result);

    if (result.raw_prediction) {
      setRawPrediction(result.raw_prediction);
    }

    // If a sign was committed, add it to the sentence
    if (result.committed_sign && sentenceRef.current) {
      sentenceRef.current.addSign(
        result.committed_sign,
        result.committed_confidence ?? 0,
        result.is_demo ?? true
      );
    }
  }, []);

  // WebSocket status handler
  const handleWSStatus = useCallback((status: 'connecting' | 'connected' | 'disconnected' | 'error') => {
    setWsConnected(status === 'connected');
  }, []);

  // Connect/disconnect WebSocket & MediaPipe vision based on camera state
  useEffect(() => {
    if (cameraStatus === 'active') {
      // Connect WebSocket
      const ws = new SignWebSocket(handlePrediction, handleWSStatus);
      ws.connect();
      wsRef.current = ws;

      // Start FPS counter
      startFps();

      // Initialize MediaPipe Vision asynchronously
      mediaPipeVision.initialize();

      // Start processing frames
      const sendFrame = () => {
        const video = videoRef.current;
        if (video && video.readyState >= 2 && ws.isConnected) {
          const timestamp = performance.now();
          // Extract real landmarks from video frame using MediaPipe
          let frameLms = mediaPipeVision.detectForVideo(video, timestamp);

          // Fallback to mock landmarks if MediaPipe vision is still initializing or camera is dark/empty
          if (!frameLms) {
            frameLms = {
              leftHand: generateMockHandLandmarks(),
              rightHand: Math.random() > 0.3 ? generateMockHandLandmarks() : null,
              pose: generateMockPoseLandmarks(),
              timestamp: Date.now(),
            };
          }

          setLandmarks(frameLms);
          ws.sendLandmarks(frameLms);
        }
        animFrameRef.current = requestAnimationFrame(sendFrame);
      };

      setTimeout(() => {
        animFrameRef.current = requestAnimationFrame(sendFrame);
      }, 300);

      return () => {
        cancelAnimationFrame(animFrameRef.current);
        ws.disconnect();
        stopFps();
      };
    } else {
      setLandmarks(null);
      setLastPrediction(null);
      setRawPrediction(null);
    }
  }, [cameraStatus, handlePrediction, handleWSStatus, startFps, stopFps, videoRef]);

  // Sentence builder actions
  const handleDelete = useCallback(() => sentenceRef.current?.deleteLast(), []);
  const handleClear = useCallback(() => sentenceRef.current?.clear(), []);
  const handleEdit = useCallback((text: string) => sentenceRef.current?.editSentence(text), []);
  const handleSave = useCallback(() => addEntry(sentence, words), [addEntry, sentence, words]);
  const handlePresetPhrase = useCallback((phrase: string) => sentenceRef.current?.addPresetPhrase(phrase), []);

  return (
    <div className="grid gap-6 lg:grid-cols-[1fr_420px]">
      {/* Left Column — Camera Feed & AI Status Bar */}
      <div className="space-y-4">
        {/* Camera Feed */}
        <CameraView
          videoRef={videoRef}
          cameraActive={cameraStatus === 'active'}
          cameraError={cameraError}
          onToggleCamera={toggleCamera}
          landmarks={landmarks}
          mirror={settings.mirrorCamera}
          onToggleMirror={() => updateSetting('mirrorCamera', !settings.mirrorCamera)}
          showHandLandmarks={settings.showHandLandmarks}
          showPose={settings.showPose}
        />

        {/* AI Status & Diagnostic Panel */}
        <StatusPanel
          fps={fps}
          modelInfo={modelInfo}
          lastPrediction={lastPrediction}
          cameraActive={cameraStatus === 'active'}
          wsConnected={wsConnected}
        />
      </div>

      {/* Right Column — Current Sign, Translated Text & Overlay Controls */}
      <div className="space-y-4">
        {/* Current Sign Recognition */}
        <PredictionDisplay
          prediction={rawPrediction}
          isDemo={modelInfo?.is_demo ?? true}
        />

        {/* Translated Text & Sentence Builder Controls */}
        <SentenceBuilderUI
          sentence={sentence}
          words={words}
          onDelete={handleDelete}
          onClear={handleClear}
          onEdit={handleEdit}
          onSave={handleSave}
          onPresetPhrase={handlePresetPhrase}
          speechRate={settings.speechRate}
          speechVoice={settings.speechVoice}
        />

        {/* Landmark Visibility Toggles */}
        <LandmarkToggle
          showHandLandmarks={settings.showHandLandmarks}
          showPose={settings.showPose}
          showFace={settings.showFaceLandmarks}
          onToggleHands={() => updateSetting('showHandLandmarks', !settings.showHandLandmarks)}
          onTogglePose={() => updateSetting('showPose', !settings.showPose)}
          onToggleFace={() => updateSetting('showFaceLandmarks', !settings.showFaceLandmarks)}
        />
      </div>
    </div>
  );
}

// ── Mock landmark generators (replaced by real MediaPipe in Phase 3) ──

function generateMockHandLandmarks() {
  const landmarks = [];
  const baseX = 0.4 + Math.random() * 0.2;
  const baseY = 0.3 + Math.random() * 0.3;
  for (let i = 0; i < 21; i++) {
    landmarks.push({
      x: baseX + (Math.random() - 0.5) * 0.15,
      y: baseY + (Math.random() - 0.5) * 0.2,
      z: (Math.random() - 0.5) * 0.1,
    });
  }
  return landmarks;
}

function generateMockPoseLandmarks() {
  const landmarks = [];
  for (let i = 0; i < 33; i++) {
    landmarks.push({
      x: 0.5 + (Math.random() - 0.5) * 0.3,
      y: 0.3 + (i / 33) * 0.5 + (Math.random() - 0.5) * 0.05,
      z: (Math.random() - 0.5) * 0.1,
      visibility: 0.8 + Math.random() * 0.2,
    });
  }
  return landmarks;
}

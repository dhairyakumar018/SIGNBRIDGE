/**
 * SignBridge AI — WebSocket Client
 *
 * Manages real-time connection to the backend for streaming landmark
 * data and receiving predictions.
 */

import { CONFIG } from '../utils/config';
import type { FrameLandmarks, PredictionResult } from '../types';

type OnPrediction = (result: PredictionResult) => void;
type OnStatusChange = (status: 'connecting' | 'connected' | 'disconnected' | 'error') => void;

export class SignWebSocket {
  private ws: WebSocket | null = null;
  private reconnectTimer: number | null = null;
  private reconnectAttempts = 0;
  private onPrediction: OnPrediction;
  private onStatusChange: OnStatusChange;
  private shouldReconnect = true;

  constructor(onPrediction: OnPrediction, onStatusChange: OnStatusChange) {
    this.onPrediction = onPrediction;
    this.onStatusChange = onStatusChange;
  }

  connect(): void {
    if (this.ws?.readyState === WebSocket.OPEN) return;

    this.onStatusChange('connecting');
    const url = `${CONFIG.WS_URL}/ws/predict`;

    try {
      this.ws = new WebSocket(url);

      this.ws.onopen = () => {
        this.reconnectAttempts = 0;
        this.onStatusChange('connected');
      };

      this.ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          if (data.type === 'prediction') {
            this.onPrediction(data as PredictionResult);
          }
        } catch (e) {
          console.error('WebSocket message parse error:', e);
        }
      };

      this.ws.onclose = () => {
        this.onStatusChange('disconnected');
        this.attemptReconnect();
      };

      this.ws.onerror = () => {
        this.onStatusChange('error');
      };
    } catch (e) {
      this.onStatusChange('error');
      this.attemptReconnect();
    }
  }

  sendLandmarks(landmarks: FrameLandmarks): void {
    if (this.ws?.readyState !== WebSocket.OPEN) return;

    const message = {
      type: 'landmarks',
      left_hand: landmarks.leftHand?.map((lm) => ({
        x: lm.x,
        y: lm.y,
        z: lm.z,
      })),
      right_hand: landmarks.rightHand?.map((lm) => ({
        x: lm.x,
        y: lm.y,
        z: lm.z,
      })),
      pose: landmarks.pose?.map((lm) => ({
        x: lm.x,
        y: lm.y,
        z: lm.z,
        visibility: lm.visibility,
      })),
      timestamp: landmarks.timestamp,
    };

    this.ws.send(JSON.stringify(message));
  }

  sendReset(): void {
    if (this.ws?.readyState !== WebSocket.OPEN) return;
    this.ws.send(JSON.stringify({ type: 'reset' }));
  }

  disconnect(): void {
    this.shouldReconnect = false;
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    this.onStatusChange('disconnected');
  }

  private attemptReconnect(): void {
    if (!this.shouldReconnect) return;
    if (this.reconnectAttempts >= CONFIG.WS_MAX_RECONNECT_ATTEMPTS) {
      this.onStatusChange('error');
      return;
    }

    this.reconnectAttempts++;
    this.reconnectTimer = window.setTimeout(() => {
      this.connect();
    }, CONFIG.WS_RECONNECT_INTERVAL);
  }

  get isConnected(): boolean {
    return this.ws?.readyState === WebSocket.OPEN;
  }
}

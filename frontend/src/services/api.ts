/**
 * SignBridge AI — REST API Client
 */

import { CONFIG } from '../utils/config';
import type { HealthStatus, ModelInfo } from '../types';

const API = CONFIG.API_URL;

async function fetchJSON<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`API error: ${res.status} ${res.statusText}`);
  }
  return res.json();
}

export async function checkHealth(): Promise<HealthStatus> {
  return fetchJSON<HealthStatus>(`${API}/health`);
}

export async function getModelInfo(): Promise<ModelInfo> {
  return fetchJSON<ModelInfo>(`${API}/model/info`);
}

export async function predictSequence(sequence: number[][]): Promise<{
  sign: string;
  confidence: number;
  is_demo: boolean;
  model: string;
  top_predictions?: { sign: string; confidence: number }[];
}> {
  const res = await fetch(`${API}/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ sequence }),
  });
  if (!res.ok) {
    throw new Error(`Prediction error: ${res.status}`);
  }
  return res.json();
}

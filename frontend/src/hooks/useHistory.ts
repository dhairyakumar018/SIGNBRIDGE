/**
 * SignBridge AI — Translation History Hook
 */

import { useState, useCallback, useEffect } from 'react';
import type { TranslationHistory, SentenceWord } from '../types';

const STORAGE_KEY = 'signbridge-history';
const MAX_HISTORY = 50;

export function useHistory() {
  const [history, setHistory] = useState<TranslationHistory[]>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      return saved ? JSON.parse(saved) : [];
    } catch {
      return [];
    }
  });

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(history));
    } catch {
      // Storage full
    }
  }, [history]);

  const addEntry = useCallback((sentence: string, words: SentenceWord[]) => {
    if (!sentence.trim()) return;

    const entry: TranslationHistory = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      sentence,
      words: [...words],
      createdAt: Date.now(),
    };

    setHistory((prev) => [entry, ...prev].slice(0, MAX_HISTORY));
  }, []);

  const deleteEntry = useCallback((id: string) => {
    setHistory((prev) => prev.filter((e) => e.id !== id));
  }, []);

  const clearHistory = useCallback(() => {
    setHistory([]);
  }, []);

  return { history, addEntry, deleteEntry, clearHistory };
}

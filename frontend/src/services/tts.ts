/**
 * SignBridge AI — Text-to-Speech Service
 *
 * Uses the Web Speech API for local TTS with no cloud dependency.
 * Designed with a provider interface for future replacement.
 */

export interface TTSProvider {
  speak(text: string, rate?: number, voice?: string): void;
  stop(): void;
  getVoices(): SpeechSynthesisVoice[];
  isSpeaking(): boolean;
}

class WebSpeechTTS implements TTSProvider {
  private synth: SpeechSynthesis;

  constructor() {
    this.synth = window.speechSynthesis;
  }

  speak(text: string, rate = 1.0, voiceName?: string): void {
    if (!text.trim()) return;

    // Cancel any ongoing speech
    this.stop();

    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate = rate;
    utterance.pitch = 1.0;
    utterance.volume = 1.0;

    if (voiceName) {
      const voice = this.getVoices().find((v) => v.name === voiceName);
      if (voice) utterance.voice = voice;
    }

    // Prefer English (India) voice if available
    if (!voiceName) {
      const indianVoice = this.getVoices().find(
        (v) => v.lang === 'en-IN' || v.lang.startsWith('en-IN')
      );
      if (indianVoice) utterance.voice = indianVoice;
    }

    this.synth.speak(utterance);
  }

  stop(): void {
    this.synth.cancel();
  }

  getVoices(): SpeechSynthesisVoice[] {
    return this.synth.getVoices();
  }

  isSpeaking(): boolean {
    return this.synth.speaking;
  }
}

// Singleton TTS instance
let ttsInstance: TTSProvider | null = null;

export function getTTS(): TTSProvider {
  if (!ttsInstance) {
    ttsInstance = new WebSpeechTTS();
  }
  return ttsInstance;
}

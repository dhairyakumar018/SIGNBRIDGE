/**
 * SignBridge AI — Sentence Builder Service
 *
 * Manages the construction of sentences from recognized signs.
 * Handles special commands (SPACE, DELETE, CLEAR, PERIOD, QUESTION).
 */

import type { SentenceWord } from '../types';

const SPECIAL_COMMANDS = new Set(['SPACE', 'DELETE', 'CLEAR', 'PERIOD', 'QUESTION', 'CONFIRM']);

export class SentenceBuilder {
  private words: SentenceWord[] = [];
  private onUpdate: (sentence: string, words: SentenceWord[]) => void;

  constructor(onUpdate: (sentence: string, words: SentenceWord[]) => void) {
    this.onUpdate = onUpdate;
  }

  addSign(sign: string, confidence: number, isDemo: boolean): void {
    const upper = sign.toUpperCase();

    // Handle special commands
    if (SPECIAL_COMMANDS.has(upper)) {
      this.handleCommand(upper);
      return;
    }

    // Add the word
    const word: SentenceWord = {
      word: this.formatWord(sign),
      confidence,
      timestamp: Date.now(),
      isDemo,
    };

    this.words.push(word);
    this.notify();
  }

  private handleCommand(command: string): void {
    switch (command) {
      case 'DELETE':
        this.deleteLast();
        break;
      case 'CLEAR':
        this.clear();
        break;
      case 'PERIOD':
        this.addPunctuation('.');
        break;
      case 'QUESTION':
        this.addPunctuation('?');
        break;
      case 'SPACE':
        // Space is implicit between words, but can be used to confirm separation
        break;
      case 'CONFIRM':
        // Could trigger TTS or sentence completion
        break;
    }
  }

  private formatWord(sign: string): string {
    // Convert from SIGN_FORMAT to readable: THANK_YOU → Thank you
    const words = sign.toLowerCase().replace(/_/g, ' ');
    // Capitalize first letter if this is the first word
    if (this.words.length === 0) {
      return words.charAt(0).toUpperCase() + words.slice(1);
    }
    return words;
  }

  private addPunctuation(punct: string): void {
    if (this.words.length === 0) return;
    // Append punctuation to the last word
    const last = this.words[this.words.length - 1];
    last.word = last.word.replace(/[.?!,]*$/, '') + punct;
    this.notify();
  }

  deleteLast(): void {
    if (this.words.length > 0) {
      this.words.pop();
      this.notify();
    }
  }

  clear(): void {
    this.words = [];
    this.notify();
  }

  getSentence(): string {
    if (this.words.length === 0) return '';

    const rawGlosses = this.words
      .map((w) => w.word.toLowerCase().replace(/[^a-z0-9 ]/g, '').trim())
      .join(' ');

    // Day-to-day conversational English pattern matching (Sign Gloss → Fluent English)
    const conversationPatterns: Record<string, string> = {
      'hello': 'Hello!',
      'hello how': 'Hello, how are you?',
      'hello how are you': 'Hello, how are you?',
      'hello how you': 'Hello, how are you doing?',
      'thank you': 'Thank you very much!',
      'thank you help': 'Thank you so much for your help!',
      'please help': 'Could you please help me?',
      'please help me': 'Please help me.',
      'good morning': 'Good morning!',
      'good': 'That is good!',
      'bad': 'That is not good.',
      'nice meet you': 'Nice to meet you!',
      'what name you': 'What is your name?',
      'i need water': 'I need some water, please.',
      'i need help': 'I need help, please.',
      'where bathroom': 'Where is the bathroom?',
      'see you later': 'See you later!',
      'yes thank you': 'Yes, thank you!',
      'no sorry': 'No, I am sorry.',
      'sorry': 'I am sorry.',
      'help': 'I need assistance, please.',
      'stop': 'Please stop.',
    };

    if (conversationPatterns[rawGlosses]) {
      return conversationPatterns[rawGlosses];
    }

    // Default formatting: join words, capitalize first letter, add period if needed
    let sentence = this.words.map((w) => w.word).join(' ');
    sentence = sentence.charAt(0).toUpperCase() + sentence.slice(1);
    if (!/[.?!]$/.test(sentence)) {
      sentence += '.';
    }
    return sentence;
  }

  addPresetPhrase(phrase: string): void {
    const wordList = phrase.split(' ');
    this.words = wordList.map((w) => ({
      word: w,
      confidence: 0.98,
      timestamp: Date.now(),
      isDemo: false,
    }));
    this.notify();
  }

  getWords(): SentenceWord[] {
    return [...this.words];
  }

  getWordCount(): number {
    return this.words.length;
  }

  editSentence(newSentence: string): void {
    // Allow manual editing — replace entire sentence
    this.words = newSentence
      .split(' ')
      .filter((w) => w.length > 0)
      .map((word) => ({
        word,
        confidence: 1.0,
        timestamp: Date.now(),
        isDemo: false,
      }));
    this.notify();
  }

  private notify(): void {
    this.onUpdate(this.getSentence(), this.getWords());
  }
}

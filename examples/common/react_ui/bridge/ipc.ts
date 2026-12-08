/**
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import type {ParamIndex} from '../constants';

// ─── Outgoing Native Script Messages (JS -> Native) ──────────────────────────

export interface PromptPayload {
  text: string;
  weight: number;
  isAudio?: boolean;
}

export interface Point2D {
  x: number;
  y: number;
}

export interface PromptHistoryItem {
  text: string;
  weight?: number;
  isAudio?: boolean;
}

export interface PromptSurfaceState {
  surfacePositions?: Point2D[];
  cursorPos?: Point2D;
}

export type CoreNativeMessage =
  // Core Engine & Parameter Messages
  | {type: 'param'; index: number; value: number}
  /** `seq` is echoed back in a `promptsApplied` event once encoding is done. */
  | {type: 'textPrompts'; value: PromptPayload[]; seq?: number}
  | {type: 'kbdNote'; note: number; on: boolean}
  | {type: 'togglePlay'; value?: boolean}
  | {type: 'openSettings'}
  | {type: 'uiReady'}
  | {type: 'log'; value: string}
  // Model Management & File Operations
  | {type: 'loadModel'}
  | {type: 'selectModel'; name: string}
  | {type: 'listLocalModels'}
  | {type: 'deleteModel'; name: string}
  | {type: 'listRemoteModels'}
  /** The remote models the selector just showed, so they stop counting as new. */
  | {type: 'modelsSeen'; names: string[]}
  | {type: 'downloadModel'; name: string}
  | {type: 'initResources'; modelName: string}
  | {type: 'selectDownloadFolder'}
  | {type: 'copyToClipboard'; text: string}
  /** Opens the download page of the update native reported. */
  | {type: 'openUpdateDownload'}
  | {type: 'skipUpdate'}
  | {type: 'selectMidiSource'; endpoint: number}
  // Audio Prompting & Engine Actions
  | {type: 'loadAudioPrompt'; index?: number}
  | {type: 'clearAudioPrompt'; index?: number}
  | {type: 'resetModel'}
  | {type: 'resetToFactory'}
  | {type: 'silentPrefill'}
  | {type: 'audioPrefill'};

// Convenience alias for core messages
export type NativeMessage = CoreNativeMessage;

// ─── Incoming Native State (Native -> JS) ────────────────────────────────────

export interface DownloadProgressState {
  status: 'idle' | 'downloading' | 'success' | 'error';
  percent: number;
  text: string;
  modelName?: string;
  /** On errors: a Terminal command that fixes it. */
  command?: string;
}

export interface MidiSourceInfo {
  name: string;
  endpoint: number;
  connected: boolean;
}

export interface CoreMetricsState {
  generationRtf?: number;
  encoderRtf?: number;
  textEncoderStatus?: number;
  textEncoderStatusColors?: number[];
  leftLevel?: number;
  rightLevel?: number;
  frameMs?: number;
  bufferAvail?: number;
  bufferCap?: number;
  droppedFrames?: number;
  promptStatuses?: number[];
  transportFlags?: number;
}

/** A newer release than this build, from the published releases.json. */
export interface AppUpdate {
  version: string;
  /** Where to download it. */
  url: string;
  /** Every release newer than this build, newest first. Notes are remote
   * text, so render them as text. */
  releases: {version: string; notes: string[]}[];
}

export interface CoreNativeState {
  update?: AppUpdate;
  params?: Record<string, number | boolean>;
  isPlaying?: boolean;
  modelName?: string;
  prompt?: string;
  textPrompts?: PromptPayload[];
  isAudioPrompt?: boolean;
  audioPromptIndex?: number;
  localModels?: string[];
  remoteModels?: string[];
  /** Remote models the user hasn't been shown in the selector or downloaded. */
  newModels?: string[];
  remoteModelsError?: string;
  downloadPath?: string;
  downloadProgress?: DownloadProgressState | null;
  resourcesMissing?: boolean;
  resourcesProgress?: DownloadProgressState | null;
  openSettings?: boolean;
  metrics?: CoreMetricsState;
  midiSources?: MidiSourceInfo[];
  computerKeyboardMidi?: boolean;
  activeNotes?: number[];
  audioLevels?: {left: number; right: number};
}

// Backwards compatibility alias
export type BaseNativeState = CoreNativeState;

// ─── Global WebKit / Window Type Declarations ─────────────────────────────────

/** A one-shot event from native's `sendEvent:value:`. */
export interface NativeEvent {
  name: string;
  value: unknown;
}

declare global {
  interface Window {
    webkit?: {
      messageHandlers?: {
        auHost?: {
          postMessage: (msg: unknown) => void;
        };
      };
    };
    updateState?: (state: CoreNativeState) => void;
    /** Called by native's `sendEvent:value:` for one-shot events. */
    handleNativeEvent?: (event: NativeEvent) => void;
  }
}

// ─── Bridge Dispatch Helper ──────────────────────────────────────────────────

export function postToNative<M extends {type: string} = CoreNativeMessage>(
  msg: M,
): void {
  if (typeof window !== 'undefined' && window.webkit?.messageHandlers?.auHost) {
    window.webkit.messageHandlers.auHost.postMessage(msg);
  }
}

export function sendParamChange(index: ParamIndex, value: number): void {
  postToNative({type: 'param', index, value});
}

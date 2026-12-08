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

import {useState, useEffect, useRef} from 'react';
import type {
  AppUpdate,
  CoreNativeState,
  DownloadProgressState,
  MidiSourceInfo,
  CoreMetricsState,
  NativeEvent,
} from './ipc';
import {postToNative} from './ipc';

export interface UseNativeBridgeOptions<
  T extends CoreNativeState = CoreNativeState,
> {
  /** Called whenever window.updateState is invoked by the native host */
  onStateUpdate?: (state: T) => void;
  /** Called for each one-shot event native sends with `sendEvent:value:` */
  onEvent?: (event: NativeEvent) => void;
  /** Whether to automatically post uiReady and listRemoteModels on mount (default: true) */
  autoInit?: boolean;
}

const DEFAULT_METRICS: CoreMetricsState = {
  generationRtf: 0,
  encoderRtf: 0,
  textEncoderStatus: 0,
  textEncoderStatusColors: [],
  leftLevel: 0,
  rightLevel: 0,
};

/**
 * Merges defined properties from source into target, skipping any undefined values.
 */
export function mergeDefined<T extends object>(
  target: T,
  source?: Partial<T> | Record<string, unknown>,
): T {
  if (!source) return target;
  const next = {...target};
  for (const [key, value] of Object.entries(source)) {
    if (value !== undefined) {
      (next as Record<string, unknown>)[key] = value;
    }
  }
  return next;
}

export function useNativeBridge<T extends CoreNativeState = CoreNativeState>({
  onStateUpdate,
  onEvent,
  autoInit = true,
}: UseNativeBridgeOptions<T> = {}) {
  const [modelName, setModelName] = useState('No model loaded');
  const [isPlaying, setIsPlaying] = useState(false);
  const [localModels, setLocalModels] = useState<string[]>([]);
  const [remoteModels, setRemoteModels] = useState<string[]>([]);
  const [newModels, setNewModels] = useState<string[]>([]);
  const [isFetchingModels, setIsFetchingModels] = useState(true);
  const [downloadProgress, setDownloadProgress] =
    useState<DownloadProgressState | null>(null);
  const [downloadPath, setDownloadPath] = useState('');
  const [resourcesMissing, setResourcesMissing] = useState(false);
  const [resourcesProgress, setResourcesProgress] =
    useState<DownloadProgressState | null>(null);
  const [isInitialized, setIsInitialized] = useState(false);
  const [update, setUpdate] = useState<AppUpdate>();

  const [midiSources, setMidiSources] = useState<MidiSourceInfo[]>([]);
  const [keyboardMidiEnabled, setKeyboardMidiEnabled] = useState(false);
  const [activeNotes, setActiveNotes] = useState<number[]>([]);
  const [metrics, setMetrics] = useState<CoreMetricsState>(DEFAULT_METRICS);

  const onStateUpdateRef = useRef(onStateUpdate);
  onStateUpdateRef.current = onStateUpdate;
  const onEventRef = useRef(onEvent);
  onEventRef.current = onEvent;

  useEffect(() => {
    window.handleNativeEvent = event => onEventRef.current?.(event);
    window.updateState = (state: CoreNativeState) => {
      const typedState = state as T;
      if (typedState.modelName !== undefined)
        setModelName(typedState.modelName);
      if (typedState.isPlaying !== undefined)
        setIsPlaying(typedState.isPlaying);
      if (typedState.localModels !== undefined)
        setLocalModels(typedState.localModels);
      if (typedState.remoteModels !== undefined) {
        setRemoteModels(typedState.remoteModels);
        setIsFetchingModels(false);
      }
      if (typedState.remoteModelsError !== undefined) {
        setIsFetchingModels(false);
      }
      if (typedState.downloadProgress !== undefined) {
        setDownloadProgress(typedState.downloadProgress);
      }
      if (typedState.downloadPath !== undefined) {
        setDownloadPath(typedState.downloadPath);
      }
      if (typedState.resourcesMissing !== undefined) {
        setResourcesMissing(typedState.resourcesMissing);
      }
      if (typedState.resourcesProgress !== undefined) {
        setResourcesProgress(typedState.resourcesProgress);
      }
      if (typedState.midiSources !== undefined) {
        setMidiSources(typedState.midiSources);
      }
      if (typedState.computerKeyboardMidi !== undefined) {
        setKeyboardMidiEnabled(!!typedState.computerKeyboardMidi);
      }
      if (typedState.activeNotes !== undefined) {
        setActiveNotes(typedState.activeNotes);
      }
      if (typedState.metrics !== undefined) {
        setMetrics(m => ({...m, ...typedState.metrics}));
      }
      if (typedState.newModels !== undefined) {
        setNewModels(typedState.newModels);
      }
      if (typedState.update) {
        setUpdate(typedState.update);
      }
      setIsInitialized(true);

      onStateUpdateRef.current?.(typedState);
    };

    if (autoInit) {
      postToNative({type: 'uiReady'});
      postToNative({type: 'listRemoteModels'});
    }

    return () => {
      delete window.updateState;
      delete window.handleNativeEvent;
    };
  }, [autoInit]);

  return {
    modelName,
    setModelName,
    isPlaying,
    setIsPlaying,
    localModels,
    setLocalModels,
    remoteModels,
    setRemoteModels,
    newModels,
    isFetchingModels,
    setIsFetchingModels,
    downloadProgress,
    setDownloadProgress,
    downloadPath,
    setDownloadPath,
    resourcesMissing,
    setResourcesMissing,
    resourcesProgress,
    setResourcesProgress,
    isInitialized,
    setIsInitialized,
    midiSources,
    setMidiSources,
    keyboardMidiEnabled,
    setKeyboardMidiEnabled,
    activeNotes,
    setActiveNotes,
    metrics,
    setMetrics,
    update,
  };
}

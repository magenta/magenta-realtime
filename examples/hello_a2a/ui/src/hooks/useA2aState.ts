import {useEffect, useState} from 'react';
import {
  type A2aFrame,
  type A2aNativeEvents,
  type A2aNativeState,
  type A2aParamIndex,
  type CalibrationLogEntry,
  type UiPrefKey,
  type UiPrefs,
  postA2aMessage,
  subscribeToNativeEvents,
  subscribeToNativeState,
} from '../ipc';

const MAX_LOG_ENTRIES = 200;

export type A2aState = A2aNativeState & {
  params: NonNullable<A2aNativeState['params']>;
  calibrationLog: CalibrationLogEntry[];
};

const eventListeners = new Map<string, Set<(value: unknown) => void>>();
const localParamListeners = new Set<
  (index: A2aParamIndex, value: number) => void
>();
const localUiPrefListeners = new Set<(prefs: Partial<UiPrefs>) => void>();

/**
 * Sends a param to native and applies it to local state at once, so controls
 * follow the pointer instead of waiting for native's 25 Hz echo (the same
 * approach as MRT2's `sendParamChange`). Native's echo then overwrites it.
 */
export function sendParam(index: A2aParamIndex, value: number): void {
  localParamListeners.forEach(listener => listener(index, value));
  postA2aMessage({type: 'param', index, value});
}

/** Like `sendParam`, for preferences native only stores and never echoes. */
export function sendUiPref<K extends UiPrefKey>(
  key: K,
  value: UiPrefs[K],
): void {
  localUiPrefListeners.forEach(listener => listener({[key]: value}));
  postA2aMessage({type: 'setUiPref', key, value});
}

/**
 * Calls `listener` synchronously for every `name` event. Use this rather than
 * the `frame` state when no frame may be missed: React keeps only the latest
 * state if two frames land before a render.
 */
export function onNativeEvent<K extends keyof A2aNativeEvents>(
  name: K,
  listener: (value: A2aNativeEvents[K]) => void,
): () => void {
  let listeners = eventListeners.get(name);
  if (!listeners) eventListeners.set(name, (listeners = new Set()));
  const entry = listener as (value: unknown) => void;
  listeners.add(entry);
  return () => {
    listeners.delete(entry);
  };
}

/**
 * The latest frame. Re-renders the caller every 40 ms, so call it in the
 * component that draws it rather than passing frames down.
 */
export function useFrame(): A2aFrame | null {
  const [frame, setFrame] = useState<A2aFrame | null>(null);
  useEffect(() => onNativeEvent('frame', setFrame), []);
  return frame;
}

/**
 * Accumulates native state pushes. Frames are in `useFrame` instead: they
 * arrive every 40 ms and most of the UI doesn't need to re-render with them.
 */
export function useA2aState() {
  const [state, setState] = useState<A2aState>(() => ({
    ...window.__INITIAL_STATE__,
    params: {...window.__INITIAL_STATE__?.params},
    calibrationLog: [],
  }));

  useEffect(() => {
    const onLocalParam = (index: A2aParamIndex, value: number) =>
      setState(prev => ({...prev, params: {...prev.params, [index]: value}}));
    localParamListeners.add(onLocalParam);
    const onLocalUiPref = (prefs: Partial<UiPrefs>) =>
      setState(prev => ({...prev, uiPrefs: {...prev.uiPrefs, ...prefs}}));
    localUiPrefListeners.add(onLocalUiPref);

    const unsubscribeLog = onNativeEvent('calibrationLog', entry =>
      setState(prev => ({
        ...prev,
        calibrationLog: [...prev.calibrationLog, entry].slice(-MAX_LOG_ENTRIES),
      })),
    );
    const unsubscribeState = subscribeToNativeState(update =>
      setState(prev => ({
        ...prev,
        ...update,
        params: {...prev.params, ...update.params},
        uiPrefs: {...prev.uiPrefs, ...update.uiPrefs},
        modelDescriptions: update.modelDescriptions
          ? {...prev.modelDescriptions, ...update.modelDescriptions}
          : prev.modelDescriptions,
      })),
    );
    const unsubscribeEvents = subscribeToNativeEvents(({name, value}) =>
      eventListeners.get(name)?.forEach(listener => listener(value)),
    );
    postA2aMessage({type: 'uiReady'});
    postA2aMessage({type: 'listRemoteModels'});
    return () => {
      localParamListeners.delete(onLocalParam);
      localUiPrefListeners.delete(onLocalUiPref);
      unsubscribeLog();
      unsubscribeState();
      unsubscribeEvents();
    };
  }, []);

  return {state};
}

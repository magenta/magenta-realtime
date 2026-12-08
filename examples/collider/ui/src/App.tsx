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

import {useState, useRef, useEffect, useCallback} from 'react';
import {
  SettingsPanel,
  TimingIndicator,
  ResourceOnboardingModal,
  PromptSurface,
  calculateWeights,
  ALL_SUGGESTIONS,
  DEFAULT_TEMPERATURE,
  DEFAULT_TOPK,
  DEFAULT_CFG_DRUMS,
  DEFAULT_UNMASK_WIDTH,
  COLLIDER_DEFAULT_BUFFER_SIZE,
  DEFAULT_VOLUME,
  COLLIDER_CFG_NOTES,
  COLLIDER_CFG_MUSICCOCA,
  ParamIndex,
  UpdateDialog,
  useNativeBridge,
  mergeDefined,
  sendParamChange,
} from '@magenta-rt/common';
import type {PromptNode, ListenerNode} from '@magenta-rt/common';
import type {ColliderNativeState} from './ipc';
import {postColliderMessage} from './ipc';
import {TopBar} from './components/TopBar';
import {BottomBar} from './components/BottomBar';
import styles from './App.module.css';

const post = postColliderMessage;

const MAX_ENGINE_PROMPTS = 6;
const LIMIT_HINT_MS = 2000;

type ColliderPrompt = PromptNode & {audioSlot?: number};

/** Engine slot for each prompt, or -1 if it doesn't fit. The engine holds
 *  audio samples per slot, so an audio prompt must stay in the slot it was
 *  loaded into; text prompts are re-encoded on any change and can move. */
function assignEngineSlots(prompts: ColliderPrompt[]): number[] {
  const taken = new Set(
    prompts.flatMap(p =>
      p.isAudio && p.audioSlot !== undefined ? [p.audioSlot] : [],
    ),
  );
  let next = 0;
  return prompts.map(p => {
    if (p.isAudio && p.audioSlot !== undefined) return p.audioSlot;
    while (next < MAX_ENGINE_PROMPTS && taken.has(next)) next++;
    return next < MAX_ENGINE_PROMPTS ? next++ : -1;
  });
}

function findFreeAudioSlot(prompts: ColliderPrompt[]): number {
  for (let s = 0; s < MAX_ENGINE_PROMPTS; s++) {
    if (!prompts.some(p => p.isAudio && p.audioSlot === s)) return s;
  }
  return -1;
}

// ─── Defaults ────────────────────────────────────────────────────────────────

const DEFAULT_PHYSICS_SPEED = 0.5;

/** Fisher-Yates shuffle (in place). */
function shuffle<T>(arr: T[]): T[] {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

/** A shuffled copy of ALL_SUGGESTIONS used as a deck. The first 3 entries
 *  seed the initial prompts; subsequent entries are dealt on double-tap. */
const SHUFFLED_SUGGESTIONS = shuffle([...ALL_SUGGESTIONS]);
const INITIAL_PROMPT_LABELS = SHUFFLED_SUGGESTIONS.slice(0, 3);

const INITIAL_LISTENER: ListenerNode = {x: 0, y: 0}; // recalculated on mount

// ─── Speed slider mapping ────────────────────────────────────────────────────
// Exponential curve so most of the slider is dedicated to slow speeds.
// slider 0–1 → speed 0–MAX  via  t^exp

const SPEED_CURVE_EXP = 2;

const sliderToSpeed = (t: number) =>
  Math.pow(t, SPEED_CURVE_EXP) * DEFAULT_PHYSICS_SPEED;

/** Build an equilateral triangle of prompts centered in the canvas, with `pad` px above/below. */
function buildInitialLayout(rect: DOMRect, pad = 60) {
  const cx = rect.left + rect.width / 2;
  const h = rect.height;
  // For an equilateral triangle: top vertex at pad, bottom vertices at h-pad
  // top = cy - R = pad, bottom = cy + R/2 = h - pad
  // Solving: R = 2*(h - 2*pad)/3, cy = pad + R
  const r = (2 * (h - 2 * pad)) / 3;
  const cy = rect.top + pad + r;
  // 3 vertices at -90°, 30°, 150° (top, bottom-right, bottom-left)
  const angles = [-Math.PI / 2, Math.PI / 6, (5 * Math.PI) / 6];
  const prompts: PromptNode[] = INITIAL_PROMPT_LABELS.map((label, i) => ({
    id: i,
    x: cx + r * Math.cos(angles[i]),
    y: cy + r * Math.sin(angles[i]),
    label,
    colorIndex: i,
  }));
  const listener: ListenerNode = {x: cx, y: cy};
  return {prompts, listener};
}

// ─── App ─────────────────────────────────────────────────────────────────────

function App() {
  const [prompts, setPrompts] = useState<ColliderPrompt[]>([]);
  const [listener, setListener] = useState<ListenerNode>(INITIAL_LISTENER);
  const layoutInitialized = useRef(false);
  const [selectedBallId, setSelectedBallId] = useState<number | null>(null);
  const [audioLevel, setAudioLevel] = useState(0);
  const [sliderPos, setSliderPos] = useState(0.5);
  const physicsSpeed = sliderToSpeed(sliderPos);
  const [collisionsEnabled, setCollisionsEnabled] = useState(true);
  const [hasThrown, setHasThrown] = useState(false);
  const [debug] = useState(false);
  const localLoadingPromptIds = useRef<Set<number>>(new Set());
  const [showLimitHint, setShowLimitHint] = useState(false);
  const limitHintTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  // Settings Drawer states
  const [isSettingsOpen, setIsSettingsOpen] = useState(false);
  const [paramsState, setParamsState] = useState({
    temperature: DEFAULT_TEMPERATURE,
    topk: DEFAULT_TOPK,
    cfgnotes: COLLIDER_CFG_NOTES,
    cfgmusiccoca: COLLIDER_CFG_MUSICCOCA,
    cfgdrums: DEFAULT_CFG_DRUMS,
    unmaskwidth: DEFAULT_UNMASK_WIDTH,
    buffersize: COLLIDER_DEFAULT_BUFFER_SIZE,
    volume: DEFAULT_VOLUME,
    drumless: false,
  });

  const handleResetDefaults = () => {
    sendParamChange(ParamIndex.Temperature, DEFAULT_TEMPERATURE);
    sendParamChange(ParamIndex.TopK, DEFAULT_TOPK);
    sendParamChange(ParamIndex.CfgMusicCoCa, COLLIDER_CFG_MUSICCOCA);
    sendParamChange(ParamIndex.CfgNotes, COLLIDER_CFG_NOTES);
    sendParamChange(ParamIndex.CfgDrums, DEFAULT_CFG_DRUMS);
    sendParamChange(ParamIndex.UnmaskWidth, DEFAULT_UNMASK_WIDTH);
    sendParamChange(ParamIndex.BufferSize, COLLIDER_DEFAULT_BUFFER_SIZE);
    sendParamChange(ParamIndex.Drumless, 0);
  };

  const resetModel = () => {
    sendParamChange(ParamIndex.ResetState, 1.0);
    setTimeout(() => sendParamChange(ParamIndex.ResetState, 0.0), 100);
  };

  const nextIdRef = useRef(3);
  const nextColorRef = useRef(3);
  /** Index into SHUFFLED_SUGGESTIONS — starts at 3 because the first 3 are used for initial prompts. */
  const deckIndexRef = useRef(3);

  // Refs for current state (used by updateState callback)
  const promptsRef = useRef(prompts);
  promptsRef.current = prompts;
  const listenerRef = useRef(listener);
  listenerRef.current = listener;
  const lastSentTextsRef = useRef<string[]>([]);

  // ─── Measure collision boundary and build initial layout ─────────────────
  const collisionBoundaryRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (layoutInitialized.current) return;
    // Defer to next frame so flex layout (header + bottom bar) has settled
    requestAnimationFrame(() => {
      const el = collisionBoundaryRef.current;
      if (!el || layoutInitialized.current) return;
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        const layout = buildInitialLayout(rect);
        setPrompts(layout.prompts);
        setListener(layout.listener);
        layoutInitialized.current = true;
      }
    });
  }, []);

  // ─── Bridge: send prompts + weights to native ──────────────────────

  const sendPrompts = useCallback(() => {
    const weights = calculateWeights(listenerRef.current, promptsRef.current);
    const data: {text: string; weight: number}[] = Array.from(
      {length: MAX_ENGINE_PROMPTS},
      () => ({text: '', weight: 0}),
    );
    const slots = assignEngineSlots(promptsRef.current);
    promptsRef.current.forEach((p, i) => {
      if (slots[i] !== -1) {
        data[slots[i]] = {text: p.label, weight: weights[i] ?? 0};
      }
    });
    const currentTexts = data.map(d => d.text);
    const textsChanged =
      lastSentTextsRef.current.length === 0 ||
      currentTexts.some((t, idx) => t !== lastSentTextsRef.current[idx]);

    if (lastSentTextsRef.current.length > 0 && textsChanged) {
      waitingForEncoder.current = true;
      startEncoderTimeout();
    }
    lastSentTextsRef.current = currentTexts;

    post({type: 'textPrompts', value: data});
  }, []);

  // ─── Throttled prompt sending ─────────────────────────────────────
  // Decouple engine IPC from the 60fps animation loop. Position changes
  // from physics update refs instantly (so the visual is smooth), but we
  // only push weight updates to the native engine at ~10Hz — fast enough
  // for perceptible audio blending, slow enough to avoid flooding the
  // TFLite quantizer with redundant invocations.
  const sendThrottleRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const lastSendTimeRef = useRef(0);
  const waitingForEncoder = useRef(false);
  const encoderTimeoutRef = useRef<number | null>(null);

  // ─── Bridge: lifecycle ─────────────────────────────────────────────
  const {
    modelName,
    isPlaying,
    localModels,
    remoteModels,
    newModels,
    isFetchingModels,
    downloadProgress,
    downloadPath,
    resourcesMissing,
    resourcesProgress,
    isInitialized,
    metrics,
    setMetrics,
    update,
  } = useNativeBridge<ColliderNativeState>({
    onStateUpdate: state => {
      if (state.modelName) {
        sendPrompts();
      }
      if (state.audioLevel !== undefined) {
        setAudioLevel(state.audioLevel);
      }
      if (state.metrics !== undefined) {
        if (state.metrics.textEncoderStatus === 1) {
          waitingForEncoder.current = false;
          if (encoderTimeoutRef.current) {
            clearTimeout(encoderTimeoutRef.current);
            encoderTimeoutRef.current = null;
          }
        } else if (
          state.metrics.textEncoderStatus === 2 ||
          state.metrics.textEncoderStatus === 0
        ) {
          localLoadingPromptIds.current.clear();
        }
      }
      if (state.params !== undefined) {
        setParamsState(p => mergeDefined(p, state.params));
      }
      if (state.openSettings !== undefined) {
        setIsSettingsOpen(!!state.openSettings);
      }
      // Audio prompt loaded from native file picker
      if (state.isAudioPrompt && state.prompt) {
        const promptLabel = state.prompt;
        const slot = state.audioPromptIndex ?? 0;
        setPrompts(prev => {
          const existing = prev.findIndex(
            p => p.isAudio && p.audioSlot === slot,
          );
          if (existing !== -1) {
            localLoadingPromptIds.current.add(prev[existing].id);
            return prev.map((p, i) =>
              i === existing ? {...p, label: promptLabel} : p,
            );
          }
          const el = collisionBoundaryRef.current;
          const rect = el
            ? el.getBoundingClientRect()
            : new DOMRect(0, 0, 800, 600);
          const pad = 60;
          const newId = nextIdRef.current++;
          localLoadingPromptIds.current.add(newId);
          return [
            ...prev,
            {
              id: newId,
              x: rect.left + pad + Math.random() * (rect.width - pad * 2),
              y: rect.top + pad + Math.random() * (rect.height - pad * 2),
              label: promptLabel,
              colorIndex: nextColorRef.current++,
              isAudio: true,
              audioSlot: slot,
            },
          ];
        });
      }
    },
  });

  const startEncoderTimeout = () => {
    if (encoderTimeoutRef.current) clearTimeout(encoderTimeoutRef.current);
    encoderTimeoutRef.current = window.setTimeout(() => {
      if (waitingForEncoder.current) {
        waitingForEncoder.current = false;
        setMetrics(m => ({...m}));
      }
      encoderTimeoutRef.current = null;
    }, 2000);
  };

  useEffect(() => {
    const THROTTLE_MS = 100; // ~10 Hz
    const now = Date.now();
    const elapsed = now - lastSendTimeRef.current;

    if (sendThrottleRef.current) {
      clearTimeout(sendThrottleRef.current);
      sendThrottleRef.current = null;
    }

    if (elapsed >= THROTTLE_MS) {
      sendPrompts();
      lastSendTimeRef.current = now;
    } else {
      // Trailing edge — guarantees the final position is always sent
      sendThrottleRef.current = setTimeout(() => {
        sendPrompts();
        lastSendTimeRef.current = Date.now();
        sendThrottleRef.current = null;
      }, THROTTLE_MS - elapsed);
    }
  }, [prompts, listener, sendPrompts]);

  // Clean up trailing-edge timer on unmount
  useEffect(
    () => () => {
      if (sendThrottleRef.current) clearTimeout(sendThrottleRef.current);
      if (limitHintTimerRef.current) clearTimeout(limitHintTimerRef.current);
    },
    [],
  );

  // ─── UI callbacks ─────────────────────────────────────────────────

  const togglePlay = () => {
    post({type: 'togglePlay'});
  };

  const handlePromptMove = useCallback((id: number, x: number, y: number) => {
    setPrompts(prev => prev.map(p => (p.id === id ? {...p, x, y} : p)));
  }, []);

  const handleListenerMove = useCallback((x: number, y: number) => {
    setListener({x, y});
  }, []);

  const handleBallSelect = useCallback((id: number | null) => {
    setSelectedBallId(id);
  }, []);

  const flashLimitHint = useCallback(() => {
    setShowLimitHint(true);
    if (limitHintTimerRef.current) clearTimeout(limitHintTimerRef.current);
    limitHintTimerRef.current = setTimeout(() => {
      setShowLimitHint(false);
      limitHintTimerRef.current = null;
    }, LIMIT_HINT_MS);
  }, []);

  const handlePromptAdd = useCallback(
    (x: number, y: number) => {
      if (promptsRef.current.length >= MAX_ENGINE_PROMPTS) {
        flashLimitHint();
        return;
      }
      const id = nextIdRef.current++;
      const colorIndex = nextColorRef.current++;
      // When the deck runs out, reshuffle and reset the index
      if (deckIndexRef.current >= SHUFFLED_SUGGESTIONS.length) {
        shuffle(SHUFFLED_SUGGESTIONS);
        deckIndexRef.current = 0;
      }
      const label = SHUFFLED_SUGGESTIONS[deckIndexRef.current++];
      localLoadingPromptIds.current.add(id);
      // promptsRef lags a render behind, so same-tick adds can both pass the check above.
      setPrompts(prev =>
        prev.length >= MAX_ENGINE_PROMPTS
          ? prev
          : [...prev, {id, x, y, label, colorIndex}],
      );
    },
    [flashLimitHint],
  );

  const handleTextChange = useCallback((id: number, text: string) => {
    localLoadingPromptIds.current.add(id);
    setPrompts(prev => prev.map(p => (p.id === id ? {...p, label: text} : p)));
  }, []);

  const handlePromptDelete = useCallback((id: number) => {
    // If deleting an audio prompt, clear it in the engine
    const deleted = promptsRef.current.find(p => p.id === id);
    if (deleted?.isAudio) {
      post({type: 'clearAudioPrompt', index: deleted.audioSlot ?? 0});
    }
    setPrompts(prev => prev.filter(p => p.id !== id));
    setSelectedBallId(prev => (prev === id ? null : prev));
  }, []);

  const handleFirstThrow = useCallback(() => setHasThrown(true), []);

  // Encoder loading state — true when prompts are being encoded
  const isEncoderLoading =
    metrics.textEncoderStatus === 1 || waitingForEncoder.current;

  // Calculate per-prompt loading state
  const engineSlots = assignEngineSlots(prompts);
  const atPromptLimit = prompts.length >= MAX_ENGINE_PROMPTS;
  const promptsWithLoading = prompts.map((p, i) => {
    const engineIndex = engineSlots[i];
    const status =
      engineIndex === -1 ? 0 : (metrics.promptStatuses?.[engineIndex] ?? 0);
    const isEngineLoading = status === 1;
    const isLocalLoading = localLoadingPromptIds.current.has(p.id);
    const isPromptLoading =
      isEngineLoading || (isLocalLoading && isEncoderLoading);

    return {
      ...p,
      loading: isPromptLoading,
    };
  });

  // ─── Render ────────────────────────────────────────────────────────

  return (
    <div className={styles.container}>
      {/* Fade overlay to transition from blank white page on first load */}
      <div
        className={`${styles.fadeOverlay}${isInitialized ? ` ${styles.initialized}` : ''}`}
      />

      <TopBar
        isPlaying={isPlaying}
        onTogglePlay={togglePlay}
        volume={paramsState.volume}
        onVolumeChange={v => sendParamChange(ParamIndex.Volume, v)}
        onReset={resetModel}
        modelName={modelName}
        localModels={localModels}
        remoteModels={remoteModels}
        newModels={newModels}
        downloadProgress={downloadProgress}
        onSelectModel={(name: string) => post({type: 'selectModel', name})}
        onDownloadModel={(name: string) => post({type: 'downloadModel', name})}
        onDeleteModel={(name: string) => post({type: 'deleteModel', name})}
        onSelectFolder={() => post({type: 'selectDownloadFolder'})}
        onOpenSettings={() => setIsSettingsOpen(true)}
      />

      <PromptSurface
        collisionBoundaryRef={collisionBoundaryRef}
        prompts={promptsWithLoading}
        listener={listener}
        selectedBallId={selectedBallId}
        onPromptMove={handlePromptMove}
        onListenerMove={handleListenerMove}
        onBallSelect={handleBallSelect}
        onPromptAdd={handlePromptAdd}
        onPromptTextChange={handleTextChange}
        onPromptDelete={handlePromptDelete}
        physicsSpeed={physicsSpeed}
        onFirstThrow={handleFirstThrow}
        isPlaying={isPlaying}
        audioLevel={audioLevel}
        debug={debug}
        collisions={collisionsEnabled}
      />

      {/* Top spacer — keeps prompt surface below fixed header elements */}
      <div className={styles.topSpacer} />

      {/* Collision Boundary Placeholder */}
      <div ref={collisionBoundaryRef} className={styles.collisionBoundary} />

      {/* TimingIndicator — fixed bottom-left */}
      <div className={styles.timingIndicatorWrapper}>
        <TimingIndicator
          frameMs={metrics.frameMs ?? 0}
          droppedFrames={metrics.droppedFrames}
          buffersize={paramsState.buffersize}
          onBufferChange={v => sendParamChange(ParamIndex.BufferSize, v)}
          isPlaying={isPlaying}
        />
      </div>

      <BottomBar
        onUploadAudio={() => {
          if (promptsRef.current.length >= MAX_ENGINE_PROMPTS) return;
          const slot = findFreeAudioSlot(promptsRef.current);
          if (slot !== -1) post({type: 'loadAudioPrompt', index: slot});
        }}
        atPromptLimit={atPromptLimit}
        showLimitHint={showLimitHint}
        onAddPrompt={() => {
          const el = collisionBoundaryRef.current;
          if (!el) return;
          const rect = el.getBoundingClientRect();
          const pad = 60;
          const x = rect.left + pad + Math.random() * (rect.width - pad * 2);
          const y = rect.top + pad + Math.random() * (rect.height - pad * 2);
          handlePromptAdd(x, y);
        }}
        hasThrown={hasThrown}
        collisionsEnabled={collisionsEnabled}
        onToggleCollisions={() => setCollisionsEnabled(prev => !prev)}
        sliderPos={sliderPos}
        onSliderChange={setSliderPos}
        isSpeedZero={physicsSpeed === 0}
      />

      <SettingsPanel
        open={isSettingsOpen}
        onClose={() => setIsSettingsOpen(false)}
        temperature={paramsState.temperature}
        topk={paramsState.topk}
        cfgnotes={paramsState.cfgnotes}
        cfgmusiccoca={paramsState.cfgmusiccoca}
        cfgdrums={paramsState.cfgdrums}
        unmaskwidth={paramsState.unmaskwidth}
        onParamChange={sendParamChange}
        onResetDefaults={handleResetDefaults}
        showNoteCfg={false}
        showPromptCfg={false}
        showDrumsCfg={false}
        showUnmaskWidth={false}
        showOnsetMode={false}
        showDrumless={true}
        columns={1}
        drumless={paramsState.drumless}
      />

      <UpdateDialog update={update} hidden={resourcesMissing} />
      {resourcesMissing && (
        <ResourceOnboardingModal
          progress={resourcesProgress}
          remoteModels={remoteModels}
          downloadPath={downloadPath}
          isFetchingModels={isFetchingModels}
          onSelectFolder={() => post({type: 'selectDownloadFolder'})}
          onStartDownload={(modelName: string) =>
            post({type: 'initResources', modelName})
          }
        />
      )}
    </div>
  );
}

export default App;

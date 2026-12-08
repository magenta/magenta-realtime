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
import {
  ResourceOnboardingModal,
  ALL_SUGGESTIONS,
  DEFAULT_TEMPERATURE,
  DEFAULT_TOPK,
  DEFAULT_CFG_MUSICCOCA,
  DEFAULT_CFG_NOTES,
  DEFAULT_CFG_DRUMS,
  DEFAULT_VOLUME,
  DEFAULT_UNMASK_WIDTH,
  DEFAULT_BUFFER_SIZE,
  ParamIndex,
  UpdateDialog,
  useNativeBridge,
  mergeDefined,
  TransportControls,
  TimingIndicator,
  AudioMeter,
  ModelSelector,
  MidiSelector,
  PianoKeyboard,
  useQwertyMidi,
  VERSION_STRING,
} from '@magenta-rt/common';
import type {MRT2NativeState} from './ipc';
import {postMRT2Message} from './ipc';
import Tooltip from '@mui/material/Tooltip';
import IconButton from '@mui/material/IconButton';
import {PromptPanel, type PromptSurfaceState} from './components/PromptPanel';
import {GlobalControls} from './components/GlobalControls';
import {NoteControls} from './components/NoteControls';
import {MemoryBanks} from './components/MemoryBanks';
import styles from './App.module.css';

// ── Native bridge types ──
declare global {
  interface Window {
    __HOST_MODE__?: 'standalone' | 'auv3';
  }
}

const isAUv3 = window.__HOST_MODE__ === 'auv3';

const MAX_PROMPTS = 6;

/** Fisher-Yates shuffle (in place). */
function shuffle<T>(arr: T[]): T[] {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

/** Shuffled copy of ALL_SUGGESTIONS used as a deck. First 2 seed the default
 *  prompts; the lucky button deals from index 2 onward. */
const SHUFFLED_SUGGESTIONS = shuffle([...ALL_SUGGESTIONS]);

// Map AU parameter addresses to state keys
const paramKeyForAddress: Record<number, string> = {
  [ParamIndex.Temperature]: 'temperature',
  [ParamIndex.TopK]: 'topk',
  [ParamIndex.CfgMusicCoCa]: 'cfgmusiccoca',
  [ParamIndex.CfgNotes]: 'cfgnotes',
  [ParamIndex.Volume]: 'volume',
  [ParamIndex.Mute]: 'mute',
  [ParamIndex.UnmaskWidth]: 'unmaskwidth',
  [ParamIndex.BufferSize]: 'buffersize',
  [ParamIndex.LatencyComp]: 'latencycomp',
  [ParamIndex.Weight0]: 'weight_0',
  [ParamIndex.Weight1]: 'weight_1',
  [ParamIndex.Weight2]: 'weight_2',
  [ParamIndex.Weight3]: 'weight_3',
  [ParamIndex.Weight4]: 'weight_4',
  [ParamIndex.Weight5]: 'weight_5',
  [ParamIndex.ResetState]: 'resetstate',
  [ParamIndex.Bypass]: 'bypass',
  [ParamIndex.Drumless]: 'drumless',
  [ParamIndex.MidiGate]: 'midigate',
  [ParamIndex.OnsetMode]: 'onsetmode',
  [ParamIndex.SeedRotation]: 'seedrotation',
  [ParamIndex.CfgDrums]: 'cfgdrums',
};

const boolParams = new Set<number>([
  ParamIndex.Mute,
  ParamIndex.LatencyComp,
  ParamIndex.ResetState,
  ParamIndex.Bypass,
  ParamIndex.Drumless,
  ParamIndex.MidiGate,
  ParamIndex.OnsetMode,
]);

const DEFAULT_PARAMS = {
  temperature: DEFAULT_TEMPERATURE,
  topk: DEFAULT_TOPK,
  cfgmusiccoca: DEFAULT_CFG_MUSICCOCA,
  cfgnotes: DEFAULT_CFG_NOTES,
  cfgdrums: DEFAULT_CFG_DRUMS,
  volume: DEFAULT_VOLUME,
  mute: false,
  unmaskwidth: DEFAULT_UNMASK_WIDTH,
  buffersize: DEFAULT_BUFFER_SIZE,
  latencycomp: false,
  weight_0: 0,
  weight_1: 0,
  weight_2: 0,
  weight_3: 0,
  weight_4: 0,
  weight_5: 0,
  resetstate: false,
  bypass: false,
  seedrotation: 0,
  drumless: false,
  midigate: false,
  onsetmode: false,
};

export default function App() {
  // ── State ──
  const [params, setParams] = useState({...DEFAULT_PARAMS});

  const [localLoadingIndices, setLocalLoadingIndices] = useState<Set<number>>(
    new Set(),
  );

  const [bankStatus, setBankStatus] = useState([false, false, false]);
  const [lastRestoredBank, setLastRestoredBank] = useState<string>('factory');
  const [customPrefillLoaded, setCustomPrefillLoaded] = useState(false);
  const [remotePressedBank, setRemotePressedBank] = useState<string | null>(
    null,
  );

  const [prompts, setPrompts] = useState<
    Array<{
      text: string;
      weight: number;
      isAudio: boolean;
      colorIndex: number;
    }>
  >(() => {
    return SHUFFLED_SUGGESTIONS.slice(0, 2).map((text, i) => ({
      text,
      weight: 1.0,
      isAudio: false,
      colorIndex: i,
    }));
  });
  const nextColorIndex = useRef(2);

  const [mixMode, setMixMode] = useState<'surface' | 'list'>('list');
  const [surfaceState, setSurfaceState] = useState<
    PromptSurfaceState | undefined
  >(undefined);
  const initialLoadDone = useRef(false);
  const initialPromptsSynced = useRef(false);

  // ── Helpers ──
  const postMessage = postMRT2Message;

  const sendParamChange = (index: ParamIndex, value: number) => {
    const key = paramKeyForAddress[index];
    if (key) {
      setParams(p => ({
        ...p,
        [key]: boolParams.has(index) ? value > 0.5 : value,
      }));
    }
    postMessage({type: 'param', index, value});
  };

  function resetToDefaults(addresses: ParamIndex[]) {
    for (const addr of addresses) {
      const key = paramKeyForAddress[addr] as keyof typeof DEFAULT_PARAMS;
      const val = DEFAULT_PARAMS[key];
      sendParamChange(
        addr,
        typeof val === 'boolean' ? (val ? 1 : 0) : (val as number),
      );
    }
  }

  const postNormalizedPrompts = (
    promptsList: Array<{text: string; weight: number; isAudio?: boolean}>,
  ) => {
    // Send raw weights — the C++ engine normalises at inference time.
    const mapped = promptsList.map(p => ({
      text: p.text,
      weight: p.weight,
      isAudio: p.isAudio ?? false,
    }));
    postMessage({type: 'textPrompts', value: mapped});
  };

  // ── Native bridge: receive state from host ──
  const {
    modelName,
    isPlaying,
    localModels,
    remoteModels,
    newModels,
    downloadProgress,
    downloadPath,
    resourcesMissing,
    resourcesProgress,
    isFetchingModels,
    isInitialized,
    midiSources,
    keyboardMidiEnabled,
    activeNotes,
    metrics,
    update,
  } = useNativeBridge<MRT2NativeState>({
    onStateUpdate: state => {
      if (state.params) {
        setParams(p => mergeDefined(p, state.params));
      }
      // DAW automation changed a weight knob — switch to list mode and
      // update the prompt sliders with the raw automation values.
      if (state.weightAutomation) {
        setMixMode('list');
        const wa = state.weightAutomation;
        setPrompts(prev =>
          prev.map((p, i) => {
            const wKey = `weight_${i}`;
            return wKey in wa ? {...p, weight: wa[wKey]} : p;
          }),
        );
      }
      if (state.metrics?.textEncoderStatusColors) {
        const colors: number[] = state.metrics.textEncoderStatusColors;
        setLocalLoadingIndices(prev => {
          let changed = false;
          const next = new Set(prev);
          colors.forEach((status, idx) => {
            if (status !== 1 && next.has(idx)) {
              next.delete(idx);
              changed = true;
            }
          });
          return changed ? next : prev;
        });
      }
      if (state.bankStatus !== undefined) setBankStatus(state.bankStatus);
      if (state.audioPrefillStatus === 'Success') setCustomPrefillLoaded(true);
      if (state.textPrompts !== undefined) {
        // Filter to only active entries (non-empty text) — dynamic length array
        const active = state.textPrompts
          .map(p => ({
            text: p.text || '',
            weight: p.weight || 0,
            isAudio: p.isAudio || false,
            colorIndex: nextColorIndex.current++,
          }))
          .filter(p => p.text.length > 0);
        setPrompts(active);
      }
      if (state.prompt_surface !== undefined && state.prompt_surface !== null) {
        setSurfaceState({
          surfacePositions: state.prompt_surface.surfacePositions ?? [],
          cursorPos: state.prompt_surface.cursorPos ?? {x: 0.5, y: 0.5},
        });
      }
      // Frontend takes ownership: sync initial prompts to engine on connect
      if (!initialPromptsSynced.current && state.params) {
        initialPromptsSynced.current = true;
        const promptsToSync =
          state.textPrompts !== undefined
            ? state.textPrompts
                .map(p => ({
                  text: p.text || '',
                  weight: p.weight || 0,
                  isAudio: p.isAudio || false,
                }))
                .filter(p => p.text.length > 0)
            : prompts;
        postNormalizedPrompts(promptsToSync);
      }
      initialLoadDone.current = true;
    },
  });

  const onResetModel = () => {
    sendParamChange(ParamIndex.ResetState, 1.0);
    // Edge-triggered: reset back to 0 after a short delay
    setTimeout(() => sendParamChange(ParamIndex.ResetState, 0.0), 100);
  };

  const getResetTooltip = () => {
    if (lastRestoredBank === 'factory') {
      return 'Reset to initial model state';
    }
    if (lastRestoredBank === 'silence') {
      return 'Reset to silence';
    }
    if (lastRestoredBank === 'custom') {
      return 'Reset from custom bank';
    }
    if (lastRestoredBank.startsWith('bank')) {
      const num = parseInt(lastRestoredBank.replace('bank', ''), 10) + 1;
      return `Reset from Bank ${num}`;
    }
    return 'Reset model state';
  };

  const handlePromptTextChange = (idx: number, text: string) => {
    setLocalLoadingIndices(prev => new Set(prev).add(idx));
    setPrompts(currentPrompts => {
      const next = [...currentPrompts];
      next[idx] = {...next[idx], text};
      postNormalizedPrompts(next);
      return next;
    });
  };

  const handlePromptWeightChange = (idx: number, weight: number) => {
    setPrompts(currentPrompts => {
      const next = [...currentPrompts];
      next[idx] = {...next[idx], weight};
      postNormalizedPrompts(next);
      return next;
    });
  };

  const handlePromptRemove = (idx: number) => {
    setPrompts(currentPrompts => {
      const next = [...currentPrompts];
      next.splice(idx, 1);
      postNormalizedPrompts(next);
      return next;
    });
  };

  const handlePromptUpload = (idx: number) => {
    setLocalLoadingIndices(prev => new Set(prev).add(idx));
    // Tell native host to open file picker and load audio for this prompt index
    postMessage({type: 'loadAudioPrompt', index: idx});
  };

  const handleClearAudio = (idx: number) => {
    setPrompts(currentPrompts => {
      const next = [...currentPrompts];
      next[idx] = {...next[idx], text: '', isAudio: false};
      postNormalizedPrompts(next);
      return next;
    });
    // Tell native to clear the audio prompt for this slot
    postMessage({type: 'clearAudioPrompt', index: idx});
  };

  const handleAddPrompt = (text: string) => {
    if (prompts.length >= MAX_PROMPTS) return;
    setPrompts(currentPrompts => {
      const next = [
        ...currentPrompts,
        {
          text,
          weight: 1.0,
          isAudio: false,
          colorIndex: nextColorIndex.current++,
        },
      ];
      postNormalizedPrompts(next);
      return next;
    });
  };

  const handleDeletePrompt = (id: number) => {
    setPrompts(currentPrompts => {
      const next = [...currentPrompts];
      next.splice(id, 1);
      postNormalizedPrompts(next);
      return next;
    });
  };

  const handleUploadNewPrompt = () => {
    if (prompts.length >= MAX_PROMPTS) return;
    // Add a placeholder entry, then trigger the upload for that new slot
    const nextIdx = prompts.length;
    setPrompts(currentPrompts => {
      const next = [
        ...currentPrompts,
        {
          text: '',
          weight: 1.0,
          isAudio: false,
          colorIndex: nextColorIndex.current++,
        },
      ];
      postNormalizedPrompts(next);
      return next;
    });
    // Small delay to let state propagate to native before opening file picker
    setTimeout(() => handlePromptUpload(nextIdx), 50);
  };

  const handleSurfaceWeightsChange = (weights: number[]) => {
    setPrompts(prev => {
      const next = prev.map((p, i) => ({...p, weight: weights[i] ?? 0}));
      postNormalizedPrompts(next);
      return next;
    });
  };

  const handleMixModeChange = (mode: 'list' | 'surface') => {
    if (mode === 'list' && mixMode === 'surface') {
      postNormalizedPrompts(prompts);
    }
    setMixMode(mode);
  };

  const togglePlay = () => {
    console.log('togglePlay clicked, posting message');
    postMessage({type: 'togglePlay'});
  };

  useEffect(() => {
    // Handle Cmd+A in text inputs (WebView doesn't handle this natively)
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key === 'a') {
        const active = document.activeElement;
        if (
          active instanceof HTMLInputElement ||
          active instanceof HTMLTextAreaElement
        ) {
          e.preventDefault();
          active.select();
        }
      }
    };
    window.addEventListener('keydown', handleKeyDown);

    postMessage({type: 'checkBanks'});

    return () => {
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, []);

  useEffect(() => {
    if (!initialLoadDone.current || !surfaceState) return;
    postMessage({
      type: 'promptSurfaceState',
      value: surfaceState,
    });
  }, [surfaceState]);

  const isDawPlaying =
    metrics.transportFlags !== undefined &&
    metrics.transportFlags >= 0 &&
    (metrics.transportFlags & 2) !== 0;

  const {
    baseNote: qwertyBaseNote,
    octaveLabel,
    handleOctaveDown,
    handleOctaveUp,
    canOctaveDown,
    canOctaveUp,
  } = useQwertyMidi({
    enabled: keyboardMidiEnabled,
    defaultBaseNote: 48,
    minOctaveOffset: -2,
    maxOctaveOffset: 4,
    onNoteEvent: (note, on) => postMessage({type: 'kbdNote', note, on}),
  });

  return (
    <div className={styles.app}>
      {/* Fade overlay to transition from blank white page on first load */}
      <div
        className={`${styles.fadeOverlay}${isInitialized ? ` ${styles.fadeOverlayHidden}` : ''}`}
      />
      {/* Tiny ghost bug button in absolute top-right corner of the window */}
      <Tooltip
        title={VERSION_STRING}
        placement="bottom-end"
        arrow={false}
      >
        <div className={styles.bugReport}>
          <span className={`material-symbols-outlined ${styles.bugReportIcon}`}>
            bug_report
          </span>
        </div>
      </Tooltip>

      {/* ── Top section: Zone A (left) + Zone B (right) ── */}
      <div className={styles.topSection}>
        <PromptPanel
          mixMode={mixMode}
          onMixModeChange={handleMixModeChange}
          headerRight={
            <div className={styles.modelSelector}>
              <ModelSelector
                modelName={modelName}
                localModels={localModels}
                remoteModels={remoteModels}
                newModels={newModels}
                downloadProgress={downloadProgress}
                onSelectModel={m => postMessage({type: 'selectModel', name: m})}
                onDownloadModel={m =>
                  postMessage({type: 'downloadModel', name: m})
                }
                onDeleteModel={m => postMessage({type: 'deleteModel', name: m})}
                onSelectFolder={() =>
                  postMessage({type: 'selectDownloadFolder'})
                }
              />
            </div>
          }
          prompts={prompts}
          surfaceState={surfaceState}
          onSurfaceStateChange={setSurfaceState}
          onSurfaceWeightsChange={handleSurfaceWeightsChange}
          onPromptWeightChange={handlePromptWeightChange}
          onPromptTextChange={handlePromptTextChange}
          onPromptRemove={handlePromptRemove}
          onPromptUpload={handlePromptUpload}
          onClearAudio={handleClearAudio}
          onAddPrompt={handleAddPrompt}
          onDeletePrompt={handleDeletePrompt}
          onUploadAudioPrompt={handleUploadNewPrompt}
          cfgMusicCoCa={params.cfgmusiccoca}
          onPromptStrengthChange={v =>
            sendParamChange(ParamIndex.CfgMusicCoCa, v)
          }
          isPlaying={isPlaying || isDawPlaying}
          loadingIndices={localLoadingIndices}
          statusColors={metrics.textEncoderStatusColors}
        />

        {/* ── Right column ── */}
        <div className={styles.rightColumn}>
          <GlobalControls
            temperature={params.temperature}
            topk={params.topk}
            drumless={params.drumless}
            latencycomp={params.latencycomp}
            isAUv3={isAUv3}
            onTemperatureChange={v =>
              sendParamChange(ParamIndex.Temperature, v)
            }
            onTopKChange={v => sendParamChange(ParamIndex.TopK, v)}
            onDrumlessChange={v =>
              sendParamChange(ParamIndex.Drumless, v ? 1 : 0)
            }
            onLatencyCompChange={v =>
              sendParamChange(ParamIndex.LatencyComp, v ? 1 : 0)
            }
            onReset={() =>
              resetToDefaults([
                ParamIndex.Temperature,
                ParamIndex.TopK,
                ParamIndex.Drumless,
                ParamIndex.LatencyComp,
              ])
            }
          />

          <div className={styles.lowerRow}>
            <NoteControls
              cfgNotes={params.cfgnotes}
              unmaskWidth={params.unmaskwidth}
              midiGate={params.midigate}
              onsetMode={params.onsetmode}
              onCfgNotesChange={v => sendParamChange(ParamIndex.CfgNotes, v)}
              onSoloChange={v =>
                sendParamChange(
                  ParamIndex.UnmaskWidth,
                  v ? 127 : DEFAULT_UNMASK_WIDTH,
                )
              }
              onMidiGateChange={v =>
                sendParamChange(ParamIndex.MidiGate, v ? 1 : 0)
              }
              onAutoStrumChange={v =>
                sendParamChange(ParamIndex.OnsetMode, v ? 0 : 1)
              }
              onReset={() =>
                resetToDefaults([
                  ParamIndex.CfgNotes,
                  ParamIndex.UnmaskWidth,
                  ParamIndex.MidiGate,
                  ParamIndex.OnsetMode,
                ])
              }
            />

            <MemoryBanks
              bankStatus={bankStatus}
              lastRestoredBank={lastRestoredBank}
              remotePressedBank={remotePressedBank}
              customPrefillLoaded={customPrefillLoaded}
              onSaveBank={i => {
                postMessage({type: 'saveBank', index: i});
                setLastRestoredBank(`bank${i}`);
              }}
              onLoadBank={i => {
                postMessage({type: 'loadBank', index: i});
                setLastRestoredBank(`bank${i}`);
              }}
              onResetToFactory={() => {
                postMessage({type: 'resetToFactory'});
                setLastRestoredBank('factory');
              }}
              onAudioPrefillUpload={() => postMessage({type: 'audioPrefill'})}
              onAudioPrefillLoad={() => {
                postMessage({type: 'audioPrefill'});
                setLastRestoredBank('custom');
              }}
              onSilentPrefill={() => {
                postMessage({type: 'silentPrefill'});
                setLastRestoredBank('silence');
              }}
            />
          </div>
        </div>
      </div>

      {/* ── Bottom bar: Transport | Piano & MIDI | Diagnostics & Meters ── */}
      <div className={styles.bottomBar}>
        <div className={styles.transportSection}>
          <TransportControls
            isPlaying={isPlaying}
            onTogglePlay={togglePlay}
            volume={params.volume}
            onVolumeChange={v => sendParamChange(ParamIndex.Volume, v)}
            onReset={onResetModel}
            onResetDown={() => setRemotePressedBank(lastRestoredBank)}
            onResetUp={() => setRemotePressedBank(null)}
            volumeSliderPosition="top"
            model={modelName}
            resetTooltip={getResetTooltip()}
            showPlay={true}
            showVolume={true}
            isDawPlaying={isDawPlaying}
          />
        </div>

        <div className={styles.pianoContainer}>
          {!isAUv3 && (
            <div className={styles.pianoHeader}>
              <div className={styles.midiSelector}>
                <MidiSelector
                  midiSources={midiSources}
                  keyboardMidiEnabled={keyboardMidiEnabled}
                  onSelectSource={endpoint =>
                    postMessage({type: 'selectMidiSource', endpoint})
                  }
                  showComputerKeyboard={true}
                  midiActive={activeNotes.length > 0}
                  width={432}
                />
              </div>

              {keyboardMidiEnabled && (
                <div className={styles.octaveRocker}>
                  <IconButton
                    variant="ghost"
                    onClick={handleOctaveDown}
                    disabled={!canOctaveDown}
                    sx={{width: 24, height: 24}}
                  >
                    <span
                      className={`material-symbols-outlined ${styles.octaveIcon}`}
                    >
                      chevron_left
                    </span>
                  </IconButton>
                  <span className={styles.octaveLabel}>{octaveLabel}</span>
                  <IconButton
                    variant="ghost"
                    onClick={handleOctaveUp}
                    disabled={!canOctaveUp}
                    sx={{width: 24, height: 24}}
                  >
                    <span
                      className={`material-symbols-outlined ${styles.octaveIcon}`}
                    >
                      chevron_right
                    </span>
                  </IconButton>
                </div>
              )}
              <div style={{flexShrink: 0}} />
            </div>
          )}

          <div
            className={`${styles.keyboardWrapper}${isAUv3 ? ` ${styles.keyboardWrapperAUv3}` : ''}`}
          >
            <PianoKeyboard
              activeNotes={activeNotes}
              accentColor="#71fade"
              startNote={24}
              endNote={96}
              keyBorderRadius={3}
              keyboardMidiEnabled={!isAUv3 && keyboardMidiEnabled}
              keyboardBaseNote={qwertyBaseNote}
              qwertyLabelFontSize={9}
              showOctaveLabels={true}
              onNoteOn={note => postMessage({type: 'kbdNote', note, on: true})}
              onNoteOff={note =>
                postMessage({type: 'kbdNote', note, on: false})
              }
            />
          </div>
        </div>

        <div className={styles.meterSection}>
          <div className={styles.timingWrapper}>
            <TimingIndicator
              frameMs={metrics.frameMs ?? 0}
              droppedFrames={metrics.droppedFrames}
              buffersize={params.buffersize}
              onBufferChange={v => sendParamChange(ParamIndex.BufferSize, v)}
              isPlaying={isPlaying || isDawPlaying}
              bufferWidth={125}
              stacked={true}
            />
          </div>
          <AudioMeter
            leftLevel={metrics.leftLevel ?? 0}
            rightLevel={metrics.rightLevel ?? 0}
            orientation="vertical"
            width="14px"
            height="80%"
          />
        </div>
      </div>

      <UpdateDialog update={update} hidden={resourcesMissing} />
      {resourcesMissing && (
        <ResourceOnboardingModal
          progress={resourcesProgress}
          remoteModels={remoteModels}
          downloadPath={downloadPath}
          isFetchingModels={isFetchingModels}
          onSelectFolder={() => postMessage({type: 'selectDownloadFolder'})}
          onStartDownload={modelName =>
            postMessage({type: 'initResources', modelName})
          }
        />
      )}
    </div>
  );
}

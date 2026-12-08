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

import {useState, useEffect, useRef, useCallback} from 'react';
import {
  ResourceOnboardingModal,
  PROMPT_SUGGESTIONS,
  INSTRUMENT_SUGGESTIONS,
  SettingsPanel,
  ALL_COLORS,
  DEFAULT_TEMPERATURE,
  DEFAULT_TOPK,
  DEFAULT_CFG_NOTES,
  DEFAULT_CFG_MUSICCOCA,
  DEFAULT_CFG_DRUMS,
  DEFAULT_UNMASK_WIDTH,
  DEFAULT_BUFFER_SIZE,
  DEFAULT_VOLUME,
  ParamIndex,
  UpdateDialog,
  useNativeBridge,
  mergeDefined,
  sendParamChange,
  ModelSelector,
  MidiSelector,
  TimingIndicator,
  AudioMeter,
  PianoKeyboard,
  useQwertyMidi,
} from '@magenta-rt/common';
import type {JamNativeState} from './ipc';
import {postJamMessage} from './ipc';
import IconButton from '@mui/material/IconButton';
import {ChevronLeft, ChevronRight} from '@mui/icons-material';
import {LeftControls} from './components/LeftControls';
import {PromptBox} from './components/PromptBox';
import {RightControls} from './components/RightControls';
import styles from './App.module.css';

const post = postJamMessage;

// Inactivity timeout for SOLO mode playback auto-stop (in milliseconds)
const SOLO_INACTIVITY_TIMEOUT_MS = 30_000;

// Deterministically assign a color from ALL_COLORS to any prompt string
const getPromptColor = (prompt: string): string => {
  if (!prompt) return ALL_COLORS[0];
  const hash = prompt.charCodeAt(0);
  const index = Math.abs(hash) % ALL_COLORS.length;
  return ALL_COLORS[index];
};

// ─── App ─────────────────────────────────────────────────────────────────────

function App() {
  const [audioLevels, setAudioLevels] = useState({left: 0, right: 0});
  const [noteActivityCounter, setNoteActivityCounter] = useState(0);
  // Dynamic MIDI keyboard range — expands by octave when notes fall outside
  const DEFAULT_MIDI_START = 48; // C3
  const DEFAULT_MIDI_END = 72; // C5
  const [midiRangeStart, setMidiRangeStart] = useState(DEFAULT_MIDI_START);
  const [midiRangeEnd, setMidiRangeEnd] = useState(DEFAULT_MIDI_END);

  // Settings Drawer states
  const [isSettingsOpen, setIsSettingsOpen] = useState(false);
  const [paramsState, setParamsState] = useState({
    temperature: DEFAULT_TEMPERATURE,
    topk: DEFAULT_TOPK,
    cfgnotes: DEFAULT_CFG_NOTES,
    cfgnotesuser: DEFAULT_CFG_NOTES,
    cfgmusiccoca: DEFAULT_CFG_MUSICCOCA,
    cfgdrums: DEFAULT_CFG_DRUMS,
    unmaskwidth: DEFAULT_UNMASK_WIDTH,
    buffersize: DEFAULT_BUFFER_SIZE,
    volume: DEFAULT_VOLUME,
    drumless: false,
    onsetmode: false,
  });

  // Prompt state
  const [promptText, setPromptText] = useState('');
  const [isAudioPrompt, setIsAudioPrompt] = useState(false);
  const lastSentText = useRef('');

  // Color state
  const [activeColor, setActiveColor] = useState(
    () => ALL_COLORS[Math.floor(Math.random() * ALL_COLORS.length)],
  );

  // Solo / Accompany state
  const [isSoloMode, setIsSoloMode] = useState(false);
  const lastSentSoloMode = useRef(false);

  // ─── Prompt Rocker state ─────────────────────────────────────────────────
  const [rockerIndex, setRockerIndex] = useState(0);
  const rockerInitialized = useRef(false);

  // Persist rocker index to native whenever it changes (skip the initial 0)
  useEffect(() => {
    if (rockerInitialized.current) {
      post({type: 'saveRockerIndex', value: rockerIndex});
    }
  }, [rockerIndex]);

  /** Returns the preset list. */
  const getActivePresetList = useCallback((solo: boolean) => {
    return solo ? INSTRUMENT_SUGGESTIONS : PROMPT_SUGGESTIONS;
  }, []);

  const applyPresetAtIndex = useCallback(
    (list: string[], index: number) => {
      const preset = list[index];
      if (preset) {
        if (isAudioPrompt) post({type: 'clearAudioPrompt'});
        setPromptText(preset);
        setActiveColor(getPromptColor(preset));
        sendPrompt(preset, true);
      }
    },
    [isAudioPrompt],
  );

  /** Navigate to the next/previous preset sequentially. */
  const navigatePreset = useCallback(
    (direction: 1 | -1) => {
      const list = getActivePresetList(isSoloMode);
      if (list.length === 0) return;

      let nextIndex = rockerIndex + direction;
      if (nextIndex < 0) {
        nextIndex = list.length - 1;
      } else if (nextIndex >= list.length) {
        nextIndex = 0;
      }

      applyPresetAtIndex(list, nextIndex);
      setRockerIndex(nextIndex);
    },
    [isSoloMode, rockerIndex, getActivePresetList, applyPresetAtIndex],
  );

  const handleRockerLeft = useCallback(
    () => navigatePreset(-1),
    [navigatePreset],
  );
  const handleRockerRight = useCallback(
    () => navigatePreset(1),
    [navigatePreset],
  );

  const handleModeChange = (solo: boolean) => {
    setIsSoloMode(solo);
    post({type: 'setSoloMode', value: solo});
    sendParamChange(ParamIndex.UnmaskWidth, solo ? 127 : 0);
    setParamsState(p => ({...p, unmaskwidth: solo ? 127 : 0}));

    const list = getActivePresetList(solo);
    const presetIdx = list.findIndex(
      p => p.toLowerCase() === promptText.toLowerCase(),
    );
    setRockerIndex(presetIdx);

    sendPrompt(promptText, true, solo);
  };

  // ─── Engine communication ───────────────────────────────────────────────

  const textUpdateTimeout = useRef<number | null>(null);
  const waitingForEncoder = useRef(false);
  const encoderTimeoutRef = useRef<number | null>(null);
  const promptSeq = useRef(0);

  const stopWaitingForEncoder = () => {
    waitingForEncoder.current = false;
    if (encoderTimeoutRef.current) {
      clearTimeout(encoderTimeoutRef.current);
      encoderTimeoutRef.current = null;
    }
    // Force-update metrics to trigger isProgressActive updates
    setMetrics(m => ({...m}));
  };

  const startEncoderTimeout = () => {
    if (encoderTimeoutRef.current) {
      clearTimeout(encoderTimeoutRef.current);
    }
    encoderTimeoutRef.current = window.setTimeout(() => {
      if (waitingForEncoder.current) stopWaitingForEncoder();
      encoderTimeoutRef.current = null;
    }, 15000);
  };

  const sendPrompt = (
    text: string,
    immediate = false,
    soloActive = isSoloMode,
  ) => {
    // Always one prompt: native turns an empty one into silence.
    const prompts = [{text: text.trim(), weight: 1.0, isAudio: isAudioPrompt}];

    if (textUpdateTimeout.current) {
      clearTimeout(textUpdateTimeout.current);
      textUpdateTimeout.current = null;
    }

    if (immediate) {
      lastSentText.current = text;
      lastSentSoloMode.current = soloActive;
      waitingForEncoder.current = true;
      startEncoderTimeout();
      post({type: 'textPrompts', value: prompts, seq: ++promptSeq.current});
    } else {
      textUpdateTimeout.current = window.setTimeout(() => {
        lastSentText.current = text;
        lastSentSoloMode.current = soloActive;
        waitingForEncoder.current = true;
        startEncoderTimeout();
        post({type: 'textPrompts', value: prompts, seq: ++promptSeq.current});
        textUpdateTimeout.current = null;
      }, 400);
    }
  };

  const handleResetDefaults = () => {
    sendParamChange(ParamIndex.Temperature, DEFAULT_TEMPERATURE);
    sendParamChange(ParamIndex.TopK, DEFAULT_TOPK);
    sendParamChange(ParamIndex.CfgMusicCoCa, DEFAULT_CFG_MUSICCOCA);
    sendParamChange(ParamIndex.CfgNotes, DEFAULT_CFG_NOTES);
    sendParamChange(ParamIndex.CfgDrums, DEFAULT_CFG_DRUMS);
    sendParamChange(ParamIndex.UnmaskWidth, DEFAULT_UNMASK_WIDTH);
    sendParamChange(ParamIndex.BufferSize, DEFAULT_BUFFER_SIZE);
    sendParamChange(ParamIndex.Drumless, 0);
    sendParamChange(ParamIndex.OnsetMode, 0);
    setParamsState(p => ({
      ...p,
      cfgnotesuser: DEFAULT_CFG_NOTES,
      cfgmusiccoca: DEFAULT_CFG_MUSICCOCA,
    }));
  };

  const togglePlay = () => {
    const newPlaying = !isPlaying;
    setIsPlaying(newPlaying);
    post({type: 'togglePlay', value: newPlaying});
  };

  const resetModel = () => {
    sendParamChange(ParamIndex.ResetState, 1.0);
    setTimeout(() => sendParamChange(ParamIndex.ResetState, 0.0), 100);
  };

  const loadAudioPrompt = () => {
    post({type: 'loadAudioPrompt', index: 0});
  };

  const clearAudioPrompt = () => {
    post({type: 'clearAudioPrompt'});
  };

  // ─── State updates from native ─────────────────────────────────────────

  // Track whether the user has received initial state yet. Before that,
  // `prompt` updates from native should populate the UI. After, we ignore
  // subsequent `prompt` echoes so they don't stomp in-progress typing.
  const promptInitialized = useRef(false);

  const {
    modelName,
    isPlaying,
    setIsPlaying,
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
    setMetrics,
    update,
  } = useNativeBridge<JamNativeState>({
    onEvent: ({name, value}) => {
      if (
        name === 'promptsApplied' &&
        value === promptSeq.current &&
        waitingForEncoder.current
      ) {
        stopWaitingForEncoder();
      }
    },
    onStateUpdate: state => {
      if (state.metrics?.textEncoderStatus === 1) {
        waitingForEncoder.current = false;
        if (encoderTimeoutRef.current) {
          clearTimeout(encoderTimeoutRef.current);
          encoderTimeoutRef.current = null;
        }
      }
      if (state.audioLevels) setAudioLevels(state.audioLevels);
      if (state.activeNotes && state.activeNotes.length > 0) {
        setNoteActivityCounter(n => n + 1);
        setIsPlaying(prev => {
          if (!prev) {
            post({type: 'togglePlay', value: true});
            return true;
          }
          return prev;
        });

        // Expand MIDI keyboard range by octaves if notes fall outside
        for (const note of state.activeNotes) {
          if (note < midiRangeStart) {
            // Expand downward: snap to the octave boundary at or below the note
            const newStart = Math.floor(note / 12) * 12;
            setMidiRangeStart(prev => Math.min(prev, newStart));
          }
          if (note > midiRangeEnd) {
            // Expand upward: snap to the octave boundary at or above the note
            const newEnd = Math.ceil((note + 1) / 12) * 12;
            setMidiRangeEnd(prev => Math.max(prev, newEnd));
          }
        }
      }

      let solo = isSoloMode;
      if (state.solomode !== undefined) {
        solo = !!state.solomode;
        setIsSoloMode(solo);
      }

      if (state.params !== undefined) {
        setParamsState(p => mergeDefined(p, state.params));
      }

      if (state.openSettings !== undefined) {
        setIsSettingsOpen(!!state.openSettings);
      }

      if (state.prompt !== undefined && !promptInitialized.current) {
        // Use saved rocker index if available, otherwise try to find a match
        let presetIdx = -1;
        if (state.savedRockerIndex !== undefined) {
          presetIdx = state.savedRockerIndex;
        }

        const effectiveList = solo
          ? INSTRUMENT_SUGGESTIONS
          : PROMPT_SUGGESTIONS;

        let promptToUse = state.prompt;

        if (!promptToUse) {
          // No saved prompt — use preset at the saved index (or first)
          const idx = presetIdx >= 0 ? presetIdx : 0;
          promptToUse = effectiveList[idx] || '';
          presetIdx = idx;
        } else if (presetIdx < 0) {
          // No saved rocker index — try to find the prompt in the effective list
          presetIdx = effectiveList.findIndex(
            p => p.toLowerCase() === promptToUse.toLowerCase(),
          );
        }

        setPromptText(promptToUse);
        setActiveColor(getPromptColor(promptToUse));
        setIsAudioPrompt(state.isAudioPrompt || false);
        if (presetIdx >= 0) {
          setRockerIndex(presetIdx);
        }
        rockerInitialized.current = true;
        // Frontend takes ownership — sync prompt to engine
        sendPrompt(promptToUse, true, solo);
        promptInitialized.current = true;
      } else if (state.isAudioPrompt !== undefined) {
        if (state.isAudioPrompt && state.prompt) {
          // Audio prompt loaded — honor native's value (user explicitly triggered upload)
          setPromptText(state.prompt);
          setActiveColor(getPromptColor(state.prompt));
          lastSentText.current = state.prompt;
        } else if (isAudioPrompt && state.prompt) {
          // Audio prompt cleared: back to the last text prompt.
          setPromptText(state.prompt);
          setActiveColor(getPromptColor(state.prompt));
          sendPrompt(state.prompt, true);
        }
        setIsAudioPrompt(!!state.isAudioPrompt);
      }
    },
  });

  useEffect(() => {
    window.focus();
    if (document.body) {
      document.body.focus();
    }
    return () => {
      if (encoderTimeoutRef.current) {
        clearTimeout(encoderTimeoutRef.current);
      }
    };
  }, []);

  // Transport keys
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (
        document.activeElement instanceof HTMLInputElement ||
        document.activeElement instanceof HTMLTextAreaElement
      )
        return;
      if (e.key === ' ') {
        e.preventDefault();
        togglePlay();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isPlaying]);

  // Solo mode: auto-stop after timeout of no incoming notes
  useEffect(() => {
    if (!isSoloMode || !isPlaying) return;
    const timer = window.setTimeout(() => {
      setIsPlaying(false);
      post({type: 'togglePlay', value: false});
    }, SOLO_INACTIVITY_TIMEOUT_MS);
    return () => clearTimeout(timer);
  }, [isSoloMode, isPlaying, noteActivityCounter]);

  // Automatically trigger a model reset when MusicCoCa embedding finishes
  // loading. This covers all prompt-change paths: typing, rocker arrows,
  // mode switch, audio file drop, and settings changes.
  //
  // IMPORTANT: We must wait for MusicCoCa to fully finish encoding
  // (textEncoderStatus goes 1→0 AND the debounced prompt has been sent)
  // before resetting. Resetting too early causes a race condition where the
  // state is cleared but the new prompt hasn't been applied yet, leading to
  // bleed from the previous prompt.
  const isProgressActive =
    metrics.textEncoderStatus === 1 || waitingForEncoder.current;
  const prevProgressActive = useRef(false);

  useEffect(() => {
    if (prevProgressActive.current && !isProgressActive) {
      resetModel();
    }
    prevProgressActive.current = isProgressActive;
  }, [isProgressActive]);

  // ─── Render ─────────────────────────────────────────────────────────────

  const keyboardStartNote = keyboardMidiEnabled ? 60 : midiRangeStart;
  const keyboardEndNote = keyboardMidiEnabled ? 76 : midiRangeEnd;
  const noModel = !modelName || modelName === 'No model loaded';

  const handlePromptChange = (val: string) => {
    const oldVal = promptText;
    setPromptText(val);
    sendPrompt(val);

    const oldFirstChar = oldVal.charAt(0);
    const newFirstChar = val.charAt(0);
    const isBlank = val.trim() === '';

    if (!isBlank && newFirstChar !== oldFirstChar) {
      setActiveColor(getPromptColor(val));
    }
  };

  const handleChaosChange = (temperature: number, topk: number) => {
    setParamsState(p => ({...p, temperature, topk}));
    sendParamChange(ParamIndex.Temperature, temperature);
    sendParamChange(ParamIndex.TopK, topk);
  };

  const handleVolumeChange = (volumeDb: number) => {
    setParamsState(p => ({...p, volume: volumeDb}));
    sendParamChange(ParamIndex.Volume, volumeDb);
  };

  const handleCfgNotesChange = (v: number) => {
    setParamsState(p => ({...p, cfgnotesuser: v}));
    sendParamChange(ParamIndex.CfgNotes, v);
  };

  const handleCfgStyleChange = (v: number) => {
    setParamsState(p => ({...p, cfgmusiccoca: v}));
    sendParamChange(ParamIndex.CfgMusicCoCa, v);
  };

  const {
    baseNote: qwertyBaseNote,
    octaveLabel,
    handleOctaveDown,
    handleOctaveUp,
    canOctaveDown,
    canOctaveUp,
  } = useQwertyMidi({
    enabled: keyboardMidiEnabled,
    defaultBaseNote: 60,
    minOctaveOffset: -4,
    maxOctaveOffset: 4,
    onNoteEvent: (note, on) => post({type: 'kbdNote', note, on}),
  });

  const displayedActiveNotes = keyboardMidiEnabled
    ? activeNotes
        .map(n => 60 + (n - qwertyBaseNote))
        .filter(n => n >= 60 && n <= 76)
    : activeNotes;

  return (
    <div className={styles.app}>
      <div
        className={`${styles.fadeOverlay}${isInitialized ? ` ${styles.fadeOverlayHidden}` : ''}`}
      />

      <div
        className={styles.upperSection}
        style={{backgroundColor: activeColor}}
      >
        <div className={styles.columns}>
          <LeftControls
            isSoloMode={isSoloMode}
            onModeChange={handleModeChange}
            activeColor={activeColor}
            onChaosChange={handleChaosChange}
            volume={paramsState.volume}
            onVolumeChange={handleVolumeChange}
          />

          <PromptBox
            promptText={promptText}
            activeColor={activeColor}
            isAudioPrompt={isAudioPrompt}
            isProgressActive={isProgressActive}
            onPromptChange={handlePromptChange}
            onPromptSubmit={val => sendPrompt(val, true)}
            onRockerLeft={handleRockerLeft}
            onRockerRight={handleRockerRight}
            onClearAudioPrompt={clearAudioPrompt}
            onLoadAudioPrompt={loadAudioPrompt}
          />

          <RightControls
            isPlaying={isPlaying}
            onTogglePlay={togglePlay}
            noModel={noModel}
            onResetModel={resetModel}
            onOpenSettings={() => setIsSettingsOpen(true)}
            cfgNotes={paramsState.cfgnotesuser}
            onCfgNotesChange={handleCfgNotesChange}
            cfgStyle={paramsState.cfgmusiccoca}
            onCfgStyleChange={handleCfgStyleChange}
          />
        </div>
      </div>

      <div className={styles.pianoContainer}>
        {keyboardMidiEnabled && (
          <div className={styles.octaveRocker}>
            <IconButton
              variant="ghost"
              onClick={handleOctaveDown}
              disabled={!canOctaveDown}
              className={styles.octaveButton}
            >
              <ChevronLeft className={styles.octaveIcon} />
            </IconButton>

            <span className={styles.octaveLabel}>{octaveLabel}</span>

            <IconButton
              variant="ghost"
              onClick={handleOctaveUp}
              disabled={!canOctaveUp}
              className={styles.octaveButton}
            >
              <ChevronRight className={styles.octaveIcon} />
            </IconButton>
          </div>
        )}

        <PianoKeyboard
          activeNotes={displayedActiveNotes}
          accentColor={activeColor}
          startNote={keyboardStartNote}
          endNote={keyboardEndNote}
          keyboardMidiEnabled={keyboardMidiEnabled}
          keyBorderRadius={6}
          qwertyLabelFontSize={20}
          onNoteOn={visualNote => {
            const note = keyboardMidiEnabled
              ? qwertyBaseNote + (visualNote - 60)
              : visualNote;
            post({type: 'kbdNote', note, on: true});
          }}
          onNoteOff={visualNote => {
            const note = keyboardMidiEnabled
              ? qwertyBaseNote + (visualNote - 60)
              : visualNote;
            post({type: 'kbdNote', note, on: false});
          }}
        />
      </div>

      {/* ── Bottom bar: Model + MIDI (left) | Timing + Level (right) ── */}
      <div className={styles.bottomBar}>
        <div className={styles.leftCluster}>
          <ModelSelector
            modelName={modelName}
            localModels={localModels}
            remoteModels={remoteModels}
            newModels={newModels}
            downloadProgress={downloadProgress}
            onSelectModel={m => post({type: 'selectModel', name: m})}
            onDownloadModel={m => post({type: 'downloadModel', name: m})}
            onDeleteModel={m => post({type: 'deleteModel', name: m})}
            onSelectFolder={() => post({type: 'selectDownloadFolder'})}
            openAbove
          />

          <MidiSelector
            midiSources={midiSources}
            keyboardMidiEnabled={keyboardMidiEnabled}
            onSelectSource={endpoint =>
              post({type: 'selectMidiSource', endpoint})
            }
            midiActive={activeNotes.length > 0}
            openAbove
          />
        </div>

        <div className={styles.spacer} />

        <div className={styles.rightCluster}>
          <TimingIndicator
            frameMs={metrics.frameMs ?? 0}
            droppedFrames={metrics.droppedFrames}
            buffersize={paramsState.buffersize}
            onBufferChange={v => sendParamChange(ParamIndex.BufferSize, v)}
            isPlaying={isPlaying}
            openAbove
          />

          <AudioMeter
            leftLevel={audioLevels.left}
            rightLevel={audioLevels.right}
            width="45px"
            height="14px"
          />
        </div>
      </div>

      {/* ── Settings Panel (drawer overlay) ── */}
      <SettingsPanel
        open={isSettingsOpen}
        onClose={() => setIsSettingsOpen(false)}
        temperature={paramsState.temperature}
        topk={paramsState.topk}
        cfgnotes={paramsState.cfgnotesuser}
        cfgmusiccoca={paramsState.cfgmusiccoca}
        cfgdrums={paramsState.cfgdrums}
        unmaskwidth={paramsState.unmaskwidth}
        onParamChange={sendParamChange}
        onResetDefaults={handleResetDefaults}
        showNoteCfg={false}
        showPromptCfg={false}
        showDrumsCfg={false}
        showUnmaskWidth={false}
        showOnsetMode={true}
        onsetmode={paramsState.onsetmode}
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
          onStartDownload={modelName =>
            post({type: 'initResources', modelName})
          }
        />
      )}
    </div>
  );
}

export default App;

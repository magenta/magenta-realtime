import type {
  AppUpdate,
  CoreNativeState,
  DownloadProgressState,
} from '@magenta-rt/common';
import {postToNative} from '@magenta-rt/common';

declare global {
  interface Window {
    /** Set by the native host (MagentaWebHostController) before the UI loads. */
    __HOST_MODE__?: 'standalone' | 'auv3';
    /**
     * Also set before the UI loads: state the first render needs, which a push
     * would only bring after it (`controlLabels`).
     */
    __INITIAL_STATE__?: A2aNativeState;
  }
}

/**
 * Running as the Audio Unit in a DAW, which records, maps MIDI and routes the
 * track's audio itself: the UI leaves out the controls for those.
 */
export const isAUv3 =
  typeof window !== 'undefined' && window.__HOST_MODE__ === 'auv3';

/** Mirrors `A2aParamIndex` in HelloA2aParams.h (see there for numbering). */
export enum A2aParamIndex {
  Temperature = 0,
  TopK = 1,
  CfgMusicCoCa = 3,
  CfgAudio = 49,
  CfgRole = 50,
  IoOffsetFrames = 51,
  Loopback = 52,
  LoopbackModelGain = 53,
  InputChannelMode = 54,
  LoopbackInputGain = 55,
  DadAlpha = 56,
  TargetRole = 57,
  ForceSilence = 58,
  StyleVariant = 59,
  StyleSubVariant = 60,
  StyleSubSubVariant = 61,
  StyleResolution = 62,
  Volume = 63,
  // 64 was SyncAudioPrompt, replaced by LiveInputStyle.
  UseMusicCoCaMapper = 65,
  SilenceCountdownSec = 66,
  InputGainDb = 67,
  OutputGainDb = 68,
  AutoIncrementVariant = 69,
  AutoIncrementSubVariant = 70,
  AutoIncrementSubSubVariant = 71,
  AutoIncrementIntervalSec = 72,
  /**
   * 0–1: how far the style moves from the prompt toward the live input's
   * (blended in MusicCoCa embedding space). 0 is the prompt exactly; 1, or
   * any value with no prompt set, is the live input alone.
   */
  LiveInputStyle = 73,
  /** -1–1: Coarse Style steering (< cutoff) between Prompt (#1) and live Input (#2). */
  CoarseStyle = 74,
  /** -1–1: Fine Style steering (>= cutoff) between Prompt (#1) and live Input (#2). */
  FineStyle = 75,
  /** 0–12: RVQ codebook boundary separating Coarse Style (< cutoff) from Fine Style (>= cutoff). */
  CoarseFineCutoff = 76,
  /** 0/1: in batch=2 logit guidance, trajectory #2 uses the active role instead of masked role. */
  MirrorObeysRole = 78,
  /** 0 Classic (Live Input Style), 1 Improved (Coarse and Fine Style); see `mirrorGuided`. */
  MirrorMode = 79,
  /** 0/1: Coarse and Fine Style move together. Set by `toggleStyleLink`. */
  StyleLinked = 80,
}

// Mirror and the Style knobs, as HelloA2aParams.h works them out. Coarse and
// Fine Style run from -1 (the prompt) to 1 (the input).

/**
 * Mirror's position, 0 the prompt to 1 the input, while it sets Coarse and
 * Fine Style: their average.
 */
export const mirrorPosition = (coarse: number, fine: number) =>
  (coarse + fine + 2) / 4;

/** A Style knob shows Coarse or Fine Style as 1 (the prompt) to 0 (the input). */
export const styleToKnob = (style: number) => (1 - style) / 2;
export const knobToStyle = (knob: number) => 1 - 2 * knob;

// ─── JS → Native ─────────────────────────────────────────────────────────────

export interface A2aSettingsPayload {
  virtualCapacity?: number;
  loopbackGain?: number;
  loopbackTokens?: boolean;
}

export type A2aMessage =
  | {type: 'uiReady'}
  | {type: 'log'; value: string}
  | {type: 'param'; index: A2aParamIndex; value: number}
  | {type: 'resetGenerationParams'}
  | {type: 'togglePlay'; value?: boolean}
  | {type: 'resetModel'}
  | {type: 'listLocalModels'}
  | {type: 'selectModel'; name: string}
  | {type: 'downloadModel'; name: string}
  | {type: 'deleteModel'; name: string}
  | {type: 'listRemoteModels'}
  /** Downloads the resources, then the model, then loads it. */
  | {type: 'initResources'; modelName: string}
  | {type: 'selectDownloadFolder'}
  | {type: 'copyToClipboard'; text: string}
  | ({type: 'setSettings'} & A2aSettingsPayload)
  | {type: 'pickInputFile'}
  | {type: 'clearInputFile'}
  /** Loops bundled demo audio (1–3) as the input and starts playing. Stop, Reset or a model change ends it. */
  | {type: 'startDemo'; index: number}
  | {type: 'textPrompt'; value: string}
  | {type: 'clearPrompt'}
  | {type: 'loadAudioPrompt'}
  | {type: 'selectPreset'; id: string}
  /**
   * Selects the preset `delta` places on in the shown group (`presetGroup`),
   * round from either end. With none of its presets selected, 1 selects the
   * first and -1 the last.
   */
  | {type: 'stepPreset'; delta: number}
  /** Shows the group at `index` in `promptPresets`. */
  | {type: 'selectPresetGroup'; index: number}
  /** Role names, e.g. 'bass'; native maps them to TargetRole. */
  | {type: 'setRoles'; roles: string[]}
  /** With `value`, turns the role on or off rather than toggling it. */
  | {type: 'toggleRole'; role: string; value?: boolean}
  /**
   * Turns Auto (no roles) on, or off again restoring the last roles. With
   * `value`, turns it on or off rather than toggling it.
   */
  | {type: 'toggleAutoRole'; value?: boolean}
  /**
   * 0 follows the prompt, 1 mirrors the input. Native routes it to Live Input
   * Style or to Coarse and Fine Style, depending on `mirrorGuided`.
   */
  | {type: 'setMirror'; value: number}
  /** -1 (prompt) to 1 (input). Both move while `StyleLinked` is on. */
  | {type: 'setCoarseStyle'; value: number}
  | {type: 'setFineStyle'; value: number}
  /** Linking sets both to their average. */
  | {type: 'toggleStyleLink'}
  /** Saves the current prompt as a user preset and loads it. */
  | {type: 'savePreset'; title: string}
  /** User presets only. */
  | {type: 'renamePreset'; id: string; title: string}
  | {type: 'deletePreset'; id: string}
  /** The saved presets' IDs in their new order. */
  | {type: 'reorderPresets'; ids: string[]}
  | {type: 'playPreview'; id: string}
  | {type: 'stopPreview'}
  | {type: 'listDevices'}
  | {type: 'setInputDevice'; id: number}
  | {type: 'setOutputDevice'; id: number}
  | {type: 'saveAudio'}
  | {type: 'saveTokens'}
  | {
      type: 'startCalibration';
      mode: CalibrationMode;
      warmstartMs: number;
      fullModelPipeline: boolean;
      minSharpness: number;
    }
  | {type: 'confirmManualCalibration'}
  | {type: 'applyEstimatedOffset'}
  | {type: 'cancelCalibration'}
  | {type: 'setUiPref'; key: UiPrefKey; value: UiPrefs[UiPrefKey] | null};

/** `manual` delays the input by 4 s and the user aligns it by ear. */
export type CalibrationMode = 'sweep' | 'manual';

/** A learned MIDI control: which message drives it. */
export interface MidiMapping {
  type: MidiEvent['type'];
  channel: number;
  number: number;
}

/** Preferences the UI owns; native just stores them. */
export interface UiPrefs {
  /** Learned MIDI controls, keyed by control ID (see midiTargets.ts). */
  midiMappings: Record<string, MidiMapping>;
}
export type UiPrefKey = keyof UiPrefs;

export function postA2aMessage(msg: A2aMessage): void {
  postToNative<A2aMessage>(msg);
}

// ─── Native → JS ─────────────────────────────────────────────────────────────

/** Waveform peaks per channel per frame (`kWaveformBins` in HelloA2aProcessor.h). */
export const WAVEFORM_BINS = 8;

/** Frame-locked data, pushed once per inference frame (40 ms). */
export interface A2aFrame {
  rawInPeakL: number;
  rawInPeakR: number;
  modelInPeakL: number;
  modelInPeakR: number;
  outPeakL: number;
  outPeakR: number;
  /** Model-input peaks: `WAVEFORM_BINS` for L, then R. */
  waveIn: number[];
  /** Content-aligned output peaks, same layout; lines up with `waveIn`. */
  waveOut: number[];
  frameMs: number;
  micBacklogMs: number;
  outQueueMs: number;
  resyncEvents: number;
  staleSteps: number;
  busyMs: number;
  /**
   * Input frames since the newest live input style window was captured
   * (one per second while there's audio); -1 before the first one.
   */
  liveStyleAgeFrames: number;
}

export interface A2aSettings {
  modelName: string;
  inputFile: string;
  /** The demo in use as the input file, or null. */
  demo: number | null;
  virtualCapacity: number;
  loopbackGain: number;
  loopbackTokens: boolean;
  /** The output device's own I/O buffer size, in frames; read-only. */
  bufferSize: number;
}

/** Derived from the loaded model's metadata; read-only. */
export interface A2aCapabilities {
  hasCfg: boolean;
  hasDadAlpha: boolean;
  roleConditioning: boolean;
  supportsTokenOutput: boolean;
  tokenLoopbackActive: boolean;
  logitGuidance?: boolean;
}

export interface AudioDeviceInfo {
  id: number;
  name: string;
  channels: number;
  selected: boolean;
}

export interface ParamSpec {
  min: number;
  max: number;
  step: number;
  default: number;
  /**
   * The control's label, for the MIDI-mappable controls. Native owns it, so
   * the plugin names its AU parameter the same.
   */
  label?: string;
  /** Shown after the value. */
  unit?: string;
  /** The control shows its position as 0–100% rather than its value. */
  percent?: boolean;
}

/** A preset. Factory presets may have a `<id>.m4a` preview beside them. */
export interface PromptPreset {
  id: string;
  title: string;
  hasPreview: boolean;
  /** The roles it prescribes, by name, in native's role order. */
  roles: string[];
}

/**
 * A tab of presets. The built-in groups come first, in `presets.json` order,
 * each with its name. The user's saved presets are the last group, sent even
 * when empty; it has no name, so the UI labels it.
 */
export type PresetGroup =
  | {user: false; name: string; presets: PromptPreset[]}
  | {user: true; presets: PromptPreset[]};

export interface CalibrationLogEntry {
  timestamp: number;
  level: 'info' | 'warn' | 'error' | 'success';
  message: string;
}

export interface CalibrationResult {
  success: boolean;
  manual?: boolean;
  hardwareRtlMs?: number;
  hardwareRtlFrames?: number;
  suggestedOffsetFrames?: number;
  peakRatio?: number;
  energyRatio?: number;
  peakSharpness?: number;
  error: string;
}

/**
 * `unsaved` is a deleted user preset's tokens, still playing.
 */
export interface CurrentPrompt {
  kind: 'text' | 'preset' | 'audio' | 'unsaved';
  name: string;
  /** Present for audio files. */
  filename?: string;
  /** Present for presets. */
  id?: string;
  /** Present for presets: the roles it loaded with. */
  roles?: string[];
}

/** A CC or note-on from any connected source (native drops note-offs). */
export interface MidiEvent {
  type: 'cc' | 'note';
  /** 0–15. */
  channel: number;
  number: number;
  value: number;
}

/** Every key is optional: each push carries only what changed. */
export interface A2aNativeState {
  update?: AppUpdate;
  params?: Partial<Record<A2aParamIndex, number>>;
  /** Ranges and defaults for the params shown as controls; native owns them. */
  paramSpecs?: Partial<Record<A2aParamIndex, ParamSpec>>;
  /**
   * Labels for the MIDI-mappable controls that aren't params, by MIDI target
   * ID (midiTargets.ts). Native owns them, as the labels in `paramSpecs`, and
   * gives them in `window.__INITIAL_STATE__`, so the first render has them.
   */
  controlLabels?: Record<string, string>;
  isPlaying?: boolean;
  isLoading?: boolean;
  /**
   * Mirror drives Coarse and Fine Style (Improved mode on a model with logit
   * guidance) rather than Live Input Style.
   */
  mirrorGuided?: boolean;
  isCalibrating?: boolean;
  /**
   * The I/O offset is estimated from device latencies, not set by the user or
   * calibration for the current devices and buffer size.
   */
  ioOffsetEstimated?: boolean;
  /** MusicCoCa encoder: 0 idle, 1 encoding, 2 ready, 3 error. */
  encoderStatus?: number;
  mulanTokens?: number[];
  mulanModelTokens?: number[];
  settings?: A2aSettings;
  capabilities?: A2aCapabilities;
  latency?: {inLatencyMs: number; outLatencyMs: number};
  error?: string;
  /** Errors the app is stuck on until fixed; each clears when it's fixed. */
  errors?: Partial<Record<BlockingErrorKind, string>>;
  /**
   * What the model hears, after input gain, sent about every 40 ms.
   * `null` when there's nothing to hear: an input file while stopped,
   * or during calibration.
   */
  inputLevels?: {peakL: number; peakR: number} | null;
  localModels?: string[];
  remoteModels?: string[];
  /** Remote models the user hasn't been shown in the selector or downloaded. */
  newModels?: string[];
  remoteModelsError?: string;
  modelDescriptions?: Record<string, string>;
  /** The models folder: the user's choice, or the home folder. */
  downloadPath?: string;
  downloadProgress?: DownloadProgressState | null;
  resourcesMissing?: boolean;
  resourcesProgress?: DownloadProgressState | null;
  inputDevices?: AudioDeviceInfo[];
  outputDevices?: AudioDeviceInfo[];
  promptPresets?: PresetGroup[];
  /**
   * The group shown, by its place in `promptPresets`: the one `stepPreset`
   * steps through. Saving a preset shows the saved presets.
   */
  presetGroup?: number;
  /** Id of the preset whose preview is playing; `null` when none is. */
  previewingPreset?: string | null;
  /** The prompt conditioning the model; `null` when none has been set. */
  currentPrompt?: CurrentPrompt | null;
  /** Whole seconds of playing time until output enables; `null` when no countdown is running. */
  silenceCountdown?: number | null;
  /** Whether the countdown has started ticking. Until it has, setting `SilenceCountdownSec` changes its length; at 0 output is on and `silenceCountdown` is 0. */
  silenceCountdownStarted?: boolean;
  /** The roles the model plays, by name: 'bass', 'drums', 'other'. */
  roles?: string[];
  /** Whether there's a prompt to save as a preset: one is set and it's done encoding. */
  presetSaveable?: boolean;
  /** Whole seconds of audio a save would write. */
  exportSeconds?: number;
  /** Whether a save would write anything. */
  canSave?: boolean;
  calibrationProgress?: {progress: number; status: string} | null;
  calibrationResult?: CalibrationResult | null;
  /** Saved UI preferences, sent once when the UI loads. */
  uiPrefs?: Partial<UiPrefs>;
}

/** One-shot events from native's `sendEvent:value:`. Never merged into state. */
export interface A2aNativeEvents {
  /** Frame-locked data, sent once per inference frame. */
  frame: A2aFrame;
  calibrationLog: CalibrationLogEntry;
  midiEvent: MidiEvent;
  /** The Processor restarted (reset, model or settings change); frame time starts over. */
  timelineReset: null;
  /**
   * Id of the user preset just saved; sent after `promptPresets` includes it
   * and `presetGroup` shows it.
   */
  presetSaved: string;
  /** A device change restored a saved offset (the new value). */
  ioOffsetRecalled: number;
  /** The View menu's Developer Drawer item was chosen. */
  toggleDevDrawer: null;
  /** A transient failure, e.g. a preset that couldn't be saved. */
  error: {kind: TransientErrorKind; message: string};
}

/** Errors in `state.errors`, shown until they clear. */
export type BlockingErrorKind = 'model' | 'inputFile' | 'audioDevice';
/** Errors sent as an `error` event, shown briefly. */
export type TransientErrorKind = 'preset';
export type ErrorKind = BlockingErrorKind | TransientErrorKind;

export type A2aNativeEvent = {
  [K in keyof A2aNativeEvents]: {name: K; value: A2aNativeEvents[K]};
}[keyof A2aNativeEvents];

/**
 * Subscribes to native state pushes. `window.updateState` is typed for the
 * RealtimeRunner apps, so the payload is re-typed here.
 */
export function subscribeToNativeState(
  handler: (state: A2aNativeState) => void,
): () => void {
  window.updateState = (state: CoreNativeState) =>
    handler(state as unknown as A2aNativeState);
  return () => {
    delete window.updateState;
  };
}

export function subscribeToNativeEvents(
  handler: (event: A2aNativeEvent) => void,
): () => void {
  window.handleNativeEvent = event => handler(event as A2aNativeEvent);
  return () => {
    delete window.handleNativeEvent;
  };
}

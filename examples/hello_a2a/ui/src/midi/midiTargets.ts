import {isRelativeStep} from './detectMidiMode';
import {sendParam} from '../hooks/useA2aState';
import {
  A2aParamIndex,
  type MidiEvent,
  type MidiMapping,
  type ParamSpec,
  postA2aMessage,
} from '../ipc';

/** Knob IDs and the param each drives. */
const KNOB_PARAMS = {
  temperature: A2aParamIndex.Temperature,
  topk: A2aParamIndex.TopK,
  coherence: A2aParamIndex.DadAlpha,
  style: A2aParamIndex.CfgMusicCoCa,
  input: A2aParamIndex.CfgAudio,
  role: A2aParamIndex.CfgRole,
  inputGain: A2aParamIndex.InputGainDb,
  outputGain: A2aParamIndex.OutputGainDb,
} as const;

export const isContinuousTarget = (id: string) =>
  id in KNOB_PARAMS ||
  ['mirror', 'coarseStyle', 'fineStyle', 'macroTweak', 'fineTweak'].includes(
    id,
  );

const PRESET_PREFIX = 'preset:';
const ROLE_PREFIX = 'role:';

export const presetTargetId = (presetId: string) => PRESET_PREFIX + presetId;
export const roleTargetId = (role: string) => ROLE_PREFIX + role;

/**
 * Only what's needed to check that a target still exists (a preset that may
 * have been deleted, a param's range). Never add UI state, current values,
 * modes or capabilities here: MIDI runs whether or not the control is on
 * screen, so a control whose behaviour depends on state needs a native
 * message that applies it (like `toggleRole` or `setMirror`), and the
 * on-screen control sends that same message.
 */
export interface MidiTargetContext {
  readonly presetIds: ReadonlySet<string>;
  readonly paramSpecs: Partial<Record<A2aParamIndex, ParamSpec>> | undefined;
}

/** CC 0–127 onto the knob's range, snapped to its step. */
function ccToKnob(value: number, {min, max, step}: ParamSpec): number {
  const raw = min + (value / 127) * (max - min);
  const snapped = min + Math.round((raw - min) / step) * step;
  const decimals = (String(step).split('.')[1] ?? '').length;
  return Number(snapped.toFixed(decimals));
}

/** CC 0–127 onto -1–1, with CC 64 exactly 0. */
function ccToBipolar(value: number): number {
  return value <= 64 ? (value - 64) / 64 : (value - 64) / 63;
}

/**
 * Runs the control `id` for a learned MIDI message. Knobs follow CCs; buttons
 * fire on a note-on or a CC above 0. Works whether or not the control is on
 * screen.
 *
 * Each target sends one native message or param. If a target needs to know a
 * mode, link or current value to decide what to send, that decision belongs
 * in native: add a message there rather than reading state here.
 */
export function runMidiTarget(
  id: string,
  event: MidiEvent,
  ctx: MidiTargetContext,
  mapping?: MidiMapping,
): void {
  if (isContinuousTarget(id) && mapping?.mode === 'relative') {
    if (event.type === 'cc' && isRelativeStep(event.value)) {
      postA2aMessage({
        type: 'midiRelative',
        id,
        delta: event.value - 64,
      });
    }
    return;
  }
  if (id === 'macroTweakReset' || id === 'fineTweakReset') {
    if (event.type === 'note' || event.value > 0) {
      sendParam(
        id === 'macroTweakReset'
          ? A2aParamIndex.StyleVariant
          : A2aParamIndex.StyleSubVariant,
        0,
      );
    }
    return;
  }
  if (id === 'mirror') {
    if (event.type !== 'cc') return;
    postA2aMessage({
      type: 'setMirror',
      value: (ccToBipolar(event.value) + 1) / 2,
    });
    return;
  }

  if (id === 'coarseStyle' || id === 'fineStyle') {
    if (event.type !== 'cc') return;
    // Higher CCs move toward the prompt (-1), as the knob does.
    postA2aMessage({
      type: id === 'coarseStyle' ? 'setCoarseStyle' : 'setFineStyle',
      value: -ccToBipolar(event.value),
    });
    return;
  }

  if (id in KNOB_PARAMS) {
    if (event.type !== 'cc') return;
    const index = KNOB_PARAMS[id as keyof typeof KNOB_PARAMS];
    const spec = ctx.paramSpecs?.[index];
    if (spec) sendParam(index, ccToKnob(event.value, spec));
    return;
  }

  const pressed = event.type === 'note' || event.value > 0;
  if (!pressed) return;
  if (id === 'play') {
    postA2aMessage({type: 'togglePlay'});
  } else if (id === 'reset') {
    postA2aMessage({type: 'resetModel'});
  } else if (id.startsWith(PRESET_PREFIX)) {
    const presetId = id.slice(PRESET_PREFIX.length);
    if (ctx.presetIds.has(presetId)) {
      postA2aMessage({type: 'selectPreset', id: presetId});
    }
  } else if (id.startsWith(ROLE_PREFIX)) {
    const role = id.slice(ROLE_PREFIX.length);
    postA2aMessage(
      role === 'auto' ? {type: 'toggleAutoRole'} : {type: 'toggleRole', role},
    );
  }
}

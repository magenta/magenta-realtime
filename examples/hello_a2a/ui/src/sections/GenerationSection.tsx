import {LinkOutlined} from '@mui/icons-material';
import {A2aButton} from '../components/A2aButton';
import {
  ParamNumber,
  ParamSlider,
  ParamToggle,
} from '../components/ParamControls';
import {ParamKnob} from '../components/ParamKnob';
import {A2aParamIndex, postA2aMessage} from '../ipc';
import {type A2aState, sendParam} from '../hooks/useA2aState';
import {MidiLearnable} from '../midi/MidiLearnable';
import styles from './GenerationSection.module.css';

/** `id` is the MIDI learn target; see midiTargets.ts. */
const KNOBS = [
  {
    id: 'temperature',
    index: A2aParamIndex.Temperature,
    label: 'Temperature',
    percent: false,
    tooltip:
      'Controls predictability. Lower values sound more focused and conservative; higher values sound more adventurous.',
  },
  {
    id: 'topk',
    index: A2aParamIndex.TopK,
    label: 'Top-K',
    percent: false,
    tooltip:
      'How many of the most likely tokens are eligible? Lower values sound safe and predictable; higher values sound more unexpected and diverse.',
  },
  {
    id: 'coherence',
    index: A2aParamIndex.DadAlpha,
    label: 'Coherence',
    percent: true,
    tooltip:
      'How closely the model sticks to its own past output. Lowering this can help the model to "lock in" with your audio input, but at the cost of less coherent output.',
  },
  {
    id: 'style',
    index: A2aParamIndex.CfgMusicCoCa,
    label: 'Style strength',
    percent: true,
    tooltip: 'Controls the influence of prompts.',
  },
  {
    id: 'input',
    index: A2aParamIndex.CfgAudio,
    label: 'Input strength',
    percent: true,
    tooltip: 'Controls the influence of your audio input.',
  },
  {
    id: 'role',
    index: A2aParamIndex.CfgRole,
    label: 'Role strength',
    percent: true,
    tooltip: 'Controls the influence of the current role selection.',
  },
];

const STYLE_KNOBS = [
  {
    id: 'coarseStyle',
    index: A2aParamIndex.CoarseStyle,
    message: 'setCoarseStyle',
    label: 'Coarse Style',
    tooltip:
      'Morphs structure, rhythm, and vibe between the live input and the active prompt.',
  },
  {
    id: 'fineStyle',
    index: A2aParamIndex.FineStyle,
    message: 'setFineStyle',
    label: 'Fine Style',
    tooltip:
      'Morphs timbre, tone, and texture between the live input and the active prompt.',
  },
] as const;

/** The knob shows -1 (prompt) to 1 (input) as 1 to 0. */
const styleToKnob = (style: number) => (1 - style) / 2;
const knobToStyle = (knob: number) => 1 - 2 * knob;

/** Shown while Mirror drives Coarse and Fine Style; linking is native. */
function StyleKnobs({state}: {state: A2aState}) {
  const linked = !!state.params[A2aParamIndex.StyleLinked];
  const linkLabel = linked
    ? 'Unlink Coarse and Fine Style'
    : 'Link Coarse and Fine Style';
  const [coarse, fine] = STYLE_KNOBS.map(
    ({id, index, message, label, tooltip}) => {
      const spec = state.paramSpecs?.[index];
      const send = (value: number) => postA2aMessage({type: message, value});
      return (
        <MidiLearnable key={id} id={id} className={styles.knob}>
          {spec && (
            <ParamKnob
              label={label}
              tooltip={tooltip}
              value={styleToKnob(state.params[index] ?? spec.default)}
              min={0}
              max={1}
              step={0.01}
              percent
              toLiteral={knobToStyle}
              onChange={v => send(knobToStyle(v))}
              onReset={() => send(spec.default)}
            />
          )}
        </MidiLearnable>
      );
    },
  );
  return (
    <div className={styles.styleRow}>
      {coarse}
      <div className={styles.linkSlot}>
        <A2aButton
          className={styles.linkButton}
          icon={<LinkOutlined />}
          aria-label={linkLabel}
          aria-pressed={linked}
          selected={linked}
          onClick={() => postA2aMessage({type: 'toggleStyleLink'})}
        />
      </div>
      {fine}
    </div>
  );
}

export function GenerationSection({state}: {state: A2aState}) {
  return (
    <div className={styles.section}>
      <div className={styles.header}>
        <button
          type="button"
          className="textButton"
          onClick={() => postA2aMessage({type: 'resetGenerationParams'})}
        >
          Reset
        </button>
      </div>
      <fieldset>
        <legend>Parameters</legend>
        <div className={styles.knobs}>
          {state.mirrorGuided && <StyleKnobs state={state} />}
          {KNOBS.map(({id, index, label, percent, tooltip}) => {
            const spec = state.paramSpecs?.[index];
            return (
              <MidiLearnable key={id} id={id} className={styles.knob}>
                {spec && (
                  <ParamKnob
                    label={label}
                    tooltip={tooltip}
                    value={state.params[index] ?? spec.default}
                    min={spec.min}
                    max={spec.max}
                    step={spec.step}
                    percent={percent}
                    onChange={v => sendParam(index, v)}
                    onReset={() => sendParam(index, spec.default)}
                  />
                )}
              </MidiLearnable>
            );
          })}
        </div>
      </fieldset>
    </div>
  );
}

const VARIANTS = [
  {
    label: 'Style variant',
    index: A2aParamIndex.StyleVariant,
    autoIndex: A2aParamIndex.AutoIncrementVariant,
  },
  {
    label: 'Sub-variant',
    index: A2aParamIndex.StyleSubVariant,
    autoIndex: A2aParamIndex.AutoIncrementSubVariant,
  },
  {
    label: 'Sub-sub-variant',
    index: A2aParamIndex.StyleSubSubVariant,
    autoIndex: A2aParamIndex.AutoIncrementSubSubVariant,
  },
] as const;

/** Values of `MirrorMode`. */
const MIRROR_MODES = [
  {value: 0, label: 'Classic Mirror'},
  {value: 1, label: 'Improved Mirror'},
] as const;

export function GenerationDevSection({state}: {state: A2aState}) {
  const p = state.params;
  const guidance = !!state.capabilities?.logitGuidance;
  const resolution = state.paramSpecs?.[A2aParamIndex.StyleResolution];
  const cutoff = state.paramSpecs?.[A2aParamIndex.CoarseFineCutoff];
  return (
    <fieldset>
      <legend>Parameters</legend>
      <label>
        Mirror control
        <select
          value={state.mirrorGuided ? 1 : 0}
          disabled={!guidance}
          onChange={e => {
            sendParam(A2aParamIndex.MirrorMode, Number(e.target.value));
            e.currentTarget.blur();
          }}
        >
          {MIRROR_MODES.map(m => (
            <option key={m.value} value={m.value}>
              {m.label}
            </option>
          ))}
        </select>
      </label>
      <ParamToggle
        label="Mirror obeys role"
        index={A2aParamIndex.MirrorObeysRole}
        value={p[A2aParamIndex.MirrorObeysRole]}
        disabled={!guidance}
      />
      {cutoff && (
        <ParamSlider
          label="Coarse/Fine cutoff"
          index={A2aParamIndex.CoarseFineCutoff}
          value={p[A2aParamIndex.CoarseFineCutoff]}
          min={cutoff.min}
          max={cutoff.max}
          step={cutoff.step}
          disabled={!guidance}
        />
      )}
      {resolution && (
        <ParamSlider
          label="Style resolution"
          index={A2aParamIndex.StyleResolution}
          value={p[A2aParamIndex.StyleResolution]}
          min={resolution.min}
          max={resolution.max}
          step={resolution.step}
        />
      )}
      {VARIANTS.map(({label, index, autoIndex}) => (
        <div key={index}>
          <ParamNumber label={label} index={index} value={p[index]} />
          <ParamToggle
            label="Auto-increment"
            index={autoIndex}
            value={p[autoIndex]}
          />
        </div>
      ))}
      <ParamNumber
        label="Auto-increment interval (s)"
        index={A2aParamIndex.AutoIncrementIntervalSec}
        value={p[A2aParamIndex.AutoIncrementIntervalSec]}
        step={0.1}
      />
    </fieldset>
  );
}

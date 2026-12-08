import {AudioMeter, MagentaToggle} from '@magenta-rt/common';
import {InfoOutlined} from '@mui/icons-material';
import Tooltip from '@mui/material/Tooltip';
import {TARGET_INPUT_DB} from '../constants';
import {A2aParamIndex, type ParamSpec} from '../ipc';
import {type A2aState, sendParam, useFrame} from '../hooks/useA2aState';
import {MidiLearnable} from '../midi/MidiLearnable';
import {GainKnob} from './GainKnob';
import type {DisplayTimeline} from './timeline';
import {WaveformView} from './WaveformView';
import styles from './WaveformMode.module.css';

/** The meters show this many dB below full scale, evenly spaced. */
const METER_MIN_DB = -40;

/** Countdown lengths in seconds; 0 joins immediately. */
const COUNTDOWN_CHOICES = [0, 5, 10, 20, 30];

function durationLabel(sec: number): string {
  return sec === 0 ? 'immediately' : `${sec}s`;
}

/** Where a level in dB sits on a meter, from 0 (bottom) to 1 (top). */
function meterFraction(db: number): number {
  return Math.min(1, Math.max(0, (db - METER_MIN_DB) / -METER_MIN_DB));
}

function Meter({
  left,
  right,
  gainLabel,
  gainIndex,
  gainMidiId,
  gain,
  gainRange,
  target,
}: {
  left?: number;
  right?: number;
  gainLabel: string;
  gainIndex: A2aParamIndex;
  /** The gain knob's MIDI learn target; see midiTargets.ts. */
  gainMidiId: string;
  gain: number;
  gainRange?: ParamSpec;
  /** Level range in dB to bracket on the meter. */
  target?: {min: number; max: number};
}) {
  return (
    <div className={styles.meter}>
      <div className={styles.bars}>
        <AudioMeter
          leftLevel={left ?? 0}
          rightLevel={right ?? 0}
          orientation="vertical"
          width="12px"
          height="100%"
          minDb={METER_MIN_DB}
        />
        {target && (
          <Tooltip
            title="Keep your input in this range for best results"
            placement="right"
            enterDelay={50}
            arrow
          >
            <span
              className={styles.target}
              style={{
                bottom: `${meterFraction(target.min) * 100}%`,
                top: `${(1 - meterFraction(target.max)) * 100}%`,
              }}
            />
          </Tooltip>
        )}
      </div>
      <MidiLearnable id={gainMidiId} className={styles.knob}>
        {gainRange && (
          <GainKnob
            label={gainLabel}
            index={gainIndex}
            value={gain}
            range={gainRange}
          />
        )}
      </MidiLearnable>
    </div>
  );
}

/**
 * Output above input, each a level meter beside a waveform box. Meters show
 * the same signals the waveforms draw: the model's output and its input.
 */
export function WaveformMode({
  state,
  display,
  monoSuggestion,
}: {
  state: A2aState;
  display: DisplayTimeline;
  /** Mono channel mode to offer when the input looks like false stereo. */
  monoSuggestion: number | null;
}) {
  const frame = useFrame();
  const p = state.params;
  // A mono channel mode feeds the same channel to L and R; loopback mixes in
  // the stereo output, so the input is only truly mono without it.
  const mono =
    (p[A2aParamIndex.InputChannelMode] ?? 0) > 0 && !p[A2aParamIndex.Loopback];
  // Inverse of the Processor's force-silence flag.
  const outputEnabled = !p[A2aParamIndex.ForceSilence];
  const countdown = state.silenceCountdown;
  const duration = p[A2aParamIndex.SilenceCountdownSec];
  const ticking =
    typeof countdown === 'number' && !!state.silenceCountdownStarted;
  // The length can be picked until the countdown ticks.
  const choosing =
    !ticking && duration !== undefined && typeof countdown === 'number';
  // Frames stop while stopped; without this the meters hold the last peak.
  const levels = state.isPlaying ? frame : null;
  return (
    <div className={styles.mode}>
      <div className={styles.row}>
        <Meter
          left={levels?.outPeakL}
          right={levels?.outPeakR}
          gainLabel="Output gain"
          gainIndex={A2aParamIndex.OutputGainDb}
          gainMidiId="outputGain"
          gainRange={state.paramSpecs?.[A2aParamIndex.OutputGainDb]}
          gain={p[A2aParamIndex.OutputGainDb] ?? 0}
        />
        <div className={styles.box}>
          <WaveformView display={display} signal="output" channels={2} />
          <div className={styles.footer}>
            <span className={styles.label}>Output</span>
            <div className={styles.outputToggle}>
              <MagentaToggle
                checked={outputEnabled}
                onChange={checked =>
                  sendParam(A2aParamIndex.ForceSilence, checked ? 0 : 1)
                }
              />
            </div>
            <button
              type="button"
              className={`${styles.label} ${styles.statusButton}${outputEnabled ? '' : ` ${styles.disabled}`}`}
              onClick={() =>
                sendParam(A2aParamIndex.ForceSilence, outputEnabled ? 1 : 0)
              }
            >
              {outputEnabled ? 'On' : 'Off'}
            </button>
            {(ticking || choosing) && (
              <span className={styles.joining}>
                <Tooltip
                  title="The model can jump in once it has listened to your input for a little while."
                  placement="top"
                  arrow
                >
                  <InfoOutlined className={styles.info} />
                </Tooltip>
                <span
                  className={`${styles.countdown}${ticking && state.isPlaying ? ` ${styles.ticking}` : ''}`}
                >
                  {ticking || duration === undefined ? (
                    `Joining in ${countdown}s`
                  ) : (
                    <>
                      Joining in{' '}
                      <span className={styles.duration}>
                        {durationLabel(duration)}
                        <select
                          className={styles.durationSelect}
                          value={duration}
                          onChange={e =>
                            sendParam(
                              A2aParamIndex.SilenceCountdownSec,
                              Number(e.target.value),
                            )
                          }
                        >
                          {COUNTDOWN_CHOICES.map(sec => (
                            <option key={sec} value={sec}>
                              {durationLabel(sec)}
                            </option>
                          ))}
                        </select>
                      </span>
                    </>
                  )}
                </span>
              </span>
            )}
          </div>
        </div>
      </div>
      <div className={styles.row}>
        <Meter
          left={state.inputLevels?.peakL}
          right={state.inputLevels?.peakR}
          gainLabel="Input gain"
          gainIndex={A2aParamIndex.InputGainDb}
          gainMidiId="inputGain"
          gainRange={state.paramSpecs?.[A2aParamIndex.InputGainDb]}
          gain={p[A2aParamIndex.InputGainDb] ?? 0}
          target={TARGET_INPUT_DB}
        />
        <div className={styles.box}>
          <WaveformView
            display={display}
            signal="input"
            channels={mono ? 1 : 2}
          />
          <div className={styles.footer}>
            <span className={styles.label}>Input</span>
          </div>
          {monoSuggestion !== null && (
            <div className={`${styles.status} ${styles.monoSuggestion}`}>
              It looks like your input is actually mono.
              <button
                className={styles.monoButton}
                onClick={() =>
                  sendParam(A2aParamIndex.InputChannelMode, monoSuggestion)
                }
              >
                Use Mono {monoSuggestion}
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

import {MagentaDropdown} from '@magenta-rt/common';
import {Add, Cable, MicNone, Remove, VolumeUp} from '@mui/icons-material';
import {MenuItem, Slider} from '@mui/material';
import {useState} from 'react';
import {
  A2aParamIndex,
  type AudioDeviceInfo,
  type CalibrationMode,
  isAUv3,
  postA2aMessage,
} from '../ipc';
import {type A2aState, sendParam} from '../hooks/useA2aState';
import {FRAME_MS, type MicCalibrationOptions} from '../constants';
import {A2aButton} from './A2aButton';
import styles from './CalibrationFlow.module.css';

const MIC_STEPS = [
  {icon: <Cable />, text: 'Make sure your headphones are wired'},
  {icon: <VolumeUp />, text: 'Set headphone volume to max'},
  {icon: <MicNone />, text: 'Hold headphones 5cm from mic'},
];

/** Takes over the right-hand column while calibrating. */
export function CalibrationFlow({
  state,
  micOptions,
  onClose,
}: {
  state: A2aState;
  micOptions: MicCalibrationOptions;
  onClose: () => void;
}) {
  const [mode, setMode] = useState<CalibrationMode>();
  const [started, setStarted] = useState(false);
  const [awaitingStart, setAwaitingStart] = useState(false);
  if (awaitingStart && state.isCalibrating) {
    setAwaitingStart(false);
  }
  const result = state.calibrationResult;
  const progress = state.calibrationProgress;

  const start = (m: CalibrationMode) => {
    if (state.isLoading || state.isCalibrating || !state.settings?.modelName) {
      return;
    }
    postA2aMessage({type: 'startCalibration', mode: m, ...micOptions});
    setStarted(true);
    setAwaitingStart(true);
  };

  const cancel = () => {
    postA2aMessage({type: 'cancelCalibration'});
    onClose();
  };

  if (mode === 'sweep' && started) {
    const done = !awaitingStart && !state.isCalibrating && result;
    const percent = Math.round((progress?.progress ?? 0) * 100);
    return (
      <div className={styles.panel}>
        <h2 className={styles.title}>Analyzing Audio Bleed</h2>
        <div
          className={styles.analyzingArt}
          role="img"
          aria-label="Analyzing"
        />
        <p className={styles.hint}>Hold headphones still</p>
        {done ? (
          <div className={styles.progress}>
            <p className={styles.resultMessage}>
              {result.success
                ? `Done. Offset set to ${Math.round((result.suggestedOffsetFrames ?? 0) * FRAME_MS)} ms.`
                : `Calibration failed: ${result.error}`}
            </p>
            <div className={styles.actions}>
              {result.success ? (
                <button
                  type="button"
                  className={styles.start}
                  onClick={onClose}
                >
                  Done
                </button>
              ) : (
                <>
                  <button
                    type="button"
                    className={styles.start}
                    disabled={state.isLoading}
                    onClick={() => start('sweep')}
                  >
                    Retry
                  </button>
                  <button
                    type="button"
                    className={styles.secondary}
                    onClick={cancel}
                  >
                    Cancel
                  </button>
                </>
              )}
            </div>
          </div>
        ) : (
          <div className={styles.progress}>
            <div className={styles.track}>
              <div className={styles.fill} style={{width: `${percent}%`}} />
            </div>
            <p className={styles.progressLabel}>
              <span>{progress?.status || 'Calibrating…'}</span>
              <span>{percent}%</span>
            </p>
          </div>
        )}
      </div>
    );
  }

  const startDisabled =
    state.isCalibrating || state.isLoading || !state.settings?.modelName;

  if (mode === 'manual') {
    return (
      <DirectInputCalibration
        state={state}
        started={started}
        startDisabled={startDisabled}
        onStart={() => start('manual')}
        onDone={() => {
          if (started) postA2aMessage({type: 'confirmManualCalibration'});
          onClose();
        }}
      />
    );
  }

  if (mode === 'sweep') {
    return (
      <div className={styles.panel}>
        <h2 className={styles.title}>Calibrate Your Audio</h2>
        <div
          className={styles.illustration}
          role="img"
          aria-label="Headphones held 5 cm from a microphone"
        />
        <ol className={styles.steps}>
          {MIC_STEPS.map((step, i) => (
            <li key={step.text}>
              <span className={styles.stepNumber}>{i + 1}.</span>
              {step.icon}
              {step.text}
            </li>
          ))}
        </ol>
        <button
          type="button"
          className={styles.start}
          disabled={startDisabled}
          onClick={() => start('sweep')}
        >
          Start Calibration
        </button>
      </div>
    );
  }

  return (
    <div className={styles.panel}>
      <h2 className={styles.title}>Choose Your Input To Begin Calibration</h2>
      <button
        className={`${styles.card} ${styles.microphone}`}
        onClick={() => setMode('sweep')}
      >
        <span className={styles.label}>Microphone</span>
      </button>
      <button
        className={`${styles.card} ${styles.directInput}`}
        onClick={() => setMode('manual')}
      >
        <span className={styles.label}>Direct input</span>
      </button>
    </div>
  );
}

function DeviceDropdown({
  id,
  devices,
  onSelect,
}: {
  id: string;
  devices: AudioDeviceInfo[] | undefined;
  onSelect: (id: number) => void;
}) {
  const selected = devices?.find(d => d.selected);
  return (
    <MagentaDropdown
      id={id}
      label={selected?.name ?? '—'}
      width="auto"
      // In a DAW, the host routes the track's audio. It keeps its space, so
      // the panel lays out the same either way.
      buttonClassName={isAUv3 ? styles.hidden : undefined}
    >
      {(devices ?? []).map(d => (
        <MenuItem
          key={d.id}
          selected={d.selected}
          onClick={() => onSelect(d.id)}
        >
          {d.name}
        </MenuItem>
      ))}
    </MagentaDropdown>
  );
}

/** The offset is stored in frames and shown in whole milliseconds. */
function DirectInputCalibration({
  state,
  started,
  startDisabled,
  onStart,
  onDone,
}: {
  state: A2aState;
  started: boolean;
  startDisabled: boolean;
  onStart: () => void;
  onDone: () => void;
}) {
  const spec = state.paramSpecs?.[A2aParamIndex.IoOffsetFrames];
  const minMs = Math.round((spec?.min ?? 0) * FRAME_MS);
  const maxMs = Math.round((spec?.max ?? 0) * FRAME_MS);
  const offsetMs = Math.round(
    (state.params[A2aParamIndex.IoOffsetFrames] ?? 0) * FRAME_MS,
  );
  const setOffsetMs = (ms: number) =>
    sendParam(
      A2aParamIndex.IoOffsetFrames,
      Math.min(maxMs, Math.max(minMs, ms)) / FRAME_MS,
    );

  return (
    <div className={styles.panel}>
      <h2 className={styles.title}>Direct Input Calibration</h2>
      <div className={styles.devices}>
        <DeviceDropdown
          id="calibration-input-device"
          devices={state.inputDevices}
          onSelect={id => postA2aMessage({type: 'setInputDevice', id})}
        />
        <DeviceDropdown
          id="calibration-output-device"
          devices={state.outputDevices}
          onSelect={id => postA2aMessage({type: 'setOutputDevice', id})}
        />
      </div>
      <section className={styles.loopCard}>
        <h3 className={styles.cardTitle}>Play a 4-Second Loop</h3>
        <p className={styles.cardText}>
          Set a metronome to 120 BPM. Play it through your input, or play along
          on your instrument.
        </p>
        <p className={styles.cardNote}>Make beat 1 stand out.</p>
        <button
          type="button"
          className={styles.loopStart}
          disabled={started || startDisabled}
          onClick={onStart}
        >
          {started ? 'Calibrating' : 'Start Calibration'}
        </button>
      </section>
      <section className={styles.offsetCard}>
        <div className={styles.offsetHeader}>
          <span className={styles.caption}>Offset Amount</span>
          <span className={styles.offsetValue}>{offsetMs}ms</span>
        </div>
        <p className={styles.cardText}>
          Adjust Offset until you hear the input and output align.
        </p>
        <div className={styles.sliderRow}>
          <A2aButton
            className={styles.stepButton}
            icon={<Remove />}
            aria-label="Decrease offset"
            onClick={() => setOffsetMs(offsetMs - 1)}
          />
          <div className={styles.sliderColumn}>
            <Slider
              className={styles.slider}
              aria-label="Offset"
              value={offsetMs}
              min={minMs}
              max={maxMs}
              step={1}
              track={false}
              onChange={(_, value) => setOffsetMs(value as number)}
            />
            <div className={styles.sliderLabels}>
              <span>{minMs}ms</span>
              <span>{maxMs}ms</span>
            </div>
          </div>
          <A2aButton
            className={styles.stepButton}
            icon={<Add />}
            aria-label="Increase offset"
            onClick={() => setOffsetMs(offsetMs + 1)}
          />
        </div>
      </section>
      <div className={styles.footer}>
        <button
          type="button"
          className={styles.secondary}
          onClick={() => postA2aMessage({type: 'applyEstimatedOffset'})}
        >
          Reset
        </button>
        <button type="button" className={styles.done} onClick={onDone}>
          Done
        </button>
      </div>
    </div>
  );
}

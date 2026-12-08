import type {MicCalibrationOptions} from '../constants';
import type {A2aState} from '../hooks/useA2aState';

export function MicCalibrationSection({
  state,
  options,
  onChange,
}: {
  state: A2aState;
  options: MicCalibrationOptions;
  onChange: (options: MicCalibrationOptions) => void;
}) {
  const result = state.calibrationResult;
  return (
    <fieldset>
      <legend>Microphone calibration</legend>
      <label>
        Warm-up (ms)
        <input
          type="number"
          step={100}
          value={options.warmstartMs}
          onChange={e =>
            onChange({...options, warmstartMs: Number(e.target.value)})
          }
        />
      </label>
      <label>
        Min sharpness
        <input
          type="number"
          step={0.1}
          value={options.minSharpness}
          onChange={e =>
            onChange({...options, minSharpness: Number(e.target.value)})
          }
        />
      </label>
      <label>
        <input
          type="checkbox"
          checked={options.fullModelPipeline}
          onChange={e =>
            onChange({...options, fullModelPipeline: e.target.checked})
          }
        />
        Full model pipeline
      </label>
      {result && (
        <dl>
          <dt>Last result</dt>
          <dd>{result.success ? 'Success' : `Failed: ${result.error}`}</dd>
          {result.success && (
            <>
              <dt>Round-trip latency</dt>
              <dd>
                {`${result.hardwareRtlMs?.toFixed(2)} ms (${result.hardwareRtlFrames?.toFixed(2)} frames)`}
              </dd>
              <dt>Suggested offset</dt>
              <dd>{`${result.suggestedOffsetFrames?.toFixed(2)} frames`}</dd>
              <dt>Quality</dt>
              <dd>
                {`peak ratio ${result.peakRatio?.toFixed(1)}, energy ratio ${result.energyRatio?.toFixed(1)}, sharpness ${result.peakSharpness?.toFixed(1)}`}
              </dd>
            </>
          )}
        </dl>
      )}
      <details>
        <summary>Log ({state.calibrationLog.length})</summary>
        <pre>
          {state.calibrationLog
            .map(entry => `[${entry.level}] ${entry.message}`)
            .join('\n')}
        </pre>
      </details>
    </fieldset>
  );
}

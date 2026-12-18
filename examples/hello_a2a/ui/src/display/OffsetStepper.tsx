import {Add, InfoOutlined, Remove} from '@mui/icons-material';
import Tooltip from '@mui/material/Tooltip';
import {useEffect, useRef, useState} from 'react';
import {CalibrationCallout} from '../components/CalibrationCallout';
import {FRAME_MS} from '../constants';
import {A2aParamIndex, isAUv3} from '../ipc';
import {onNativeEvent, sendParam} from '../hooks/useA2aState';
import type {A2aState} from '../hooks/useA2aState';
import styles from './OffsetStepper.module.css';

/** The offset is stored in frames and shown in whole milliseconds. */
export function OffsetStepper({
  state,
  className,
}: {
  state: A2aState;
  className?: string;
}) {
  const spec = state.paramSpecs?.[A2aParamIndex.IoOffsetFrames];
  // Clamped here too, so the value shown before native echoes stays in range.
  const setOffsetMs = (ms: number) => {
    const frames = ms / FRAME_MS;
    sendParam(
      A2aParamIndex.IoOffsetFrames,
      spec ? Math.min(spec.max, Math.max(spec.min, frames)) : frames,
    );
  };
  const offsetMs = Math.round(
    (state.params[A2aParamIndex.IoOffsetFrames] ?? 0) * FRAME_MS,
  );
  // File input always uses its own fixed offset.
  const disabled = !!state.settings?.inputFile;
  // Shows "55ms". While focused it's a bare-number draft, sent on Enter or
  // blur; Escape drops it.
  const [draft, setDraft] = useState<string>();
  const cancelled = useRef(false);
  const commit = () => {
    const value = parseFloat(draft ?? '');
    if (!cancelled.current && Number.isFinite(value)) setOffsetMs(value);
    cancelled.current = false;
    setDraft(undefined);
  };
  const step = (deltaMs: number) => {
    const from = draft === undefined ? offsetMs : parseFloat(draft) || 0;
    if (draft !== undefined) setDraft(String(from + deltaMs));
    setOffsetMs(from + deltaMs);
  };
  const [recalled, setRecalled] = useState(false);
  useEffect(
    () => onNativeEvent('ioOffsetRecalled', () => setRecalled(true)),
    [],
  );
  // Starting a file, a demo or calibration dismisses it for good. Only the
  // start does: the event can arrive just before the state that ends one.
  const busy = disabled || !!state.isCalibrating;
  const [wasBusy, setWasBusy] = useState(busy);
  if (busy !== wasBusy) {
    setWasBusy(busy);
    if (busy) setRecalled(false);
  }
  return (
    <div
      className={[styles.offset, disabled && styles.disabled, className]
        .filter(Boolean)
        .join(' ')}
    >
      <Tooltip
        title={
          isAUv3
            ? "Lines the model's playing up with yours, making up for your audio interface's delay."
            : "Lines the model's playing up with yours, making up for your audio interface's delay. Calibrate to set it automatically."
        }
        placement="bottom"
        arrow
      >
        <InfoOutlined className={styles.info} />
      </Tooltip>
      <label htmlFor="io-offset" className={styles.label}>
        Offset
      </label>
      <CalibrationCallout
        open={recalled && !busy && !state.ioOffsetEstimated}
        background="var(--a2a-green)"
        message={<>Restored saved calibration for this config.</>}
        onDismiss={() => setRecalled(false)}
      >
        <div className={styles.box}>
          <button
            className={styles.step}
            aria-label="Decrease offset"
            disabled={disabled}
            onClick={() => step(-1)}
          >
            <Remove />
          </button>
          <input
            id="io-offset"
            className={styles.input}
            type="text"
            inputMode="numeric"
            disabled={disabled}
            value={disabled ? '' : (draft ?? `${offsetMs}ms`)}
            onFocus={() => setDraft(String(offsetMs))}
            onChange={e => setDraft(e.target.value)}
            onBlur={commit}
            onKeyDown={e => {
              if (e.key === 'Enter') e.currentTarget.blur();
              if (e.key === 'Escape') {
                cancelled.current = true;
                e.currentTarget.blur();
              }
              if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
                e.preventDefault();
                step(e.key === 'ArrowUp' ? 1 : -1);
              }
            }}
          />
          <button
            className={styles.step}
            aria-label="Increase offset"
            disabled={disabled}
            onClick={() => step(1)}
          >
            <Add />
          </button>
        </div>
      </CalibrationCallout>
    </div>
  );
}

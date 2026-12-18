import {describeArc, useKnobDrag} from '@magenta-rt/common';
import {sendParam} from '../hooks/useA2aState';
import type {A2aParamIndex, ParamSpec} from '../ipc';
import styles from './GainKnob.module.css';

/** Degrees the dial turns from min to max, centered on top. */
const SWEEP = 270;
const ARC_RADIUS = 14.25;

/**
 * Gain knob over native's dB range. Drag vertically; double-click resets to
 * 0 dB. The arc fills from 0 dB at the top, so boost and cut read at a glance.
 */
export function GainKnob({
  label,
  index,
  value,
  range,
}: {
  label: string;
  index: A2aParamIndex;
  value: number;
  range: ParamSpec;
}) {
  const {
    value: db,
    normalized,
    dragging,
    handlers,
  } = useKnobDrag({
    value,
    min: range.min,
    max: range.max,
    step: range.step,
    onChange: v => sendParam(index, v),
  });
  const angle = (normalized - 0.5) * SWEEP;
  const unit = range.unit ? ` ${range.unit}` : '';
  const readout = `${db >= 0 ? '+' : ''}${db.toFixed(1)}${unit}`;
  return (
    // While dragging, the readout stays up even if the pointer leaves the knob.
    <div className={`${styles.knob}${dragging ? ` ${styles.dragging}` : ''}`}>
      <span className={styles.readout}>{readout}</span>
      <div
        className={styles.dial}
        role="slider"
        aria-label={label}
        aria-valuemin={range.min}
        aria-valuemax={range.max}
        aria-valuenow={db}
        aria-valuetext={readout}
        {...handlers}
        onDoubleClick={() => sendParam(index, 0)}
      >
        <svg className={styles.arc} viewBox="0 0 32 32">
          <path
            className={styles.track}
            d={describeArc(16, 16, ARC_RADIUS, -SWEEP / 2, SWEEP / 2)}
          />
          {db !== 0 && (
            <path
              className={styles.fill}
              d={describeArc(
                16,
                16,
                ARC_RADIUS,
                Math.min(0, angle),
                Math.max(0, angle),
              )}
            />
          )}
        </svg>
        <div className={styles.cap}>
          {/* Only the pointer turns, so the cap's highlight stays put. */}
          <div
            className={styles.pointerTrack}
            style={{transform: `rotate(${angle}deg)`}}
          >
            <span className={styles.pointer} />
          </div>
        </div>
      </div>
    </div>
  );
}

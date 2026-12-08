import Tooltip from '@mui/material/Tooltip';
import {InfoOutlined} from '@mui/icons-material';
import {formatValue, useKnobDrag} from '@magenta-rt/common';
import {useAltHeld} from '../hooks/useAltHeld';
import {KnobDial} from './KnobDial';
import styles from './ParamKnob.module.css';

interface ParamKnobProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  /** Show the knob's position in its range as 0–100% instead of its value.
   *  Holding Alt shows the value. */
  percent?: boolean;
  /** The value sent to native, when it isn't the knob's own value. */
  toLiteral?: (value: number) => number;
  onChange?: (value: number) => void;
  /** Called on double-click, to put the knob back to its default. */
  onReset?: () => void;
  tooltip?: string;
}

/** A small light knob with its label and value underneath. */
export function ParamKnob({
  label,
  value: controlledValue,
  min,
  max,
  step,
  percent = false,
  toLiteral = v => v,
  onChange,
  onReset,
  tooltip,
}: ParamKnobProps) {
  const altHeld = useAltHeld();
  const {value, normalized, handlers} = useKnobDrag({
    value: controlledValue,
    min,
    max,
    step,
    onChange,
  });
  return (
    <div className={styles.knob}>
      <div className={styles.dial}>
        <KnobDial
          design="arc"
          normalized={normalized}
          handlers={handlers}
          onReset={onReset}
        />
        {tooltip && (
          <Tooltip title={tooltip} arrow placement="top">
            <span
              className={styles.info}
              onPointerDown={e => e.stopPropagation()}
            >
              <InfoOutlined fontSize="inherit" />
            </span>
          </Tooltip>
        )}
      </div>
      <div className={styles.text}>
        <span className={styles.label}>{label}</span>
        <span className={styles.value}>
          {percent && !altHeld
            ? `${Math.round(normalized * 100)}%`
            : formatValue(toLiteral(value), step)}
        </span>
      </div>
    </div>
  );
}

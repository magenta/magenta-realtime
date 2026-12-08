import {Close, InfoOutlined} from '@mui/icons-material';
import Tooltip from '@mui/material/Tooltip';
import {useKnobDrag} from '@magenta-rt/common';
import {KnobDial} from './KnobDial';
import styles from './MirrorKnob.module.css';

interface MirrorKnobProps {
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
  onReset: () => void;
  /** Crossed out and inert, with a tooltip saying why. */
  disabled: boolean;
  /** Dial width in px. */
  size: number;
}

/** The dark dotted knob between "Follow Prompt" and "Mirror Input", its
 * position as 0–100 on its cap. */
export function MirrorKnob({
  value: controlledValue,
  min,
  max,
  step,
  onChange,
  onReset,
  disabled,
  size,
}: MirrorKnobProps) {
  const {normalized, handlers} = useKnobDrag({
    value: controlledValue,
    min,
    max,
    step,
    onChange,
  });
  return (
    <div className={`${styles.knob} ${disabled ? styles.disabled : ''}`}>
      <span className={styles.end}>Follow Prompt</span>
      <Tooltip
        title={disabled ? 'Select a prompt to enable.' : ''}
        arrow
        placement="top"
      >
        <div className={styles.dial}>
          <KnobDial
            design="dots"
            normalized={normalized}
            handlers={handlers}
            onReset={onReset}
            size={size}
            dimmed={disabled}
          >
            {disabled ? (
              <Close className={styles.cross} />
            ) : (
              <span className={styles.value}>
                {Math.round(normalized * 100)}
              </span>
            )}
          </KnobDial>
        </div>
      </Tooltip>
      <span className={styles.end}>
        Mirror Input
        <Tooltip
          title="Pushes the output style to sound more like your input, instead of just following the prompt."
          arrow
          placement="top"
        >
          <span className={styles.info}>
            <InfoOutlined fontSize="inherit" />
          </span>
        </Tooltip>
      </span>
    </div>
  );
}

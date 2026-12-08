// Note: lucide-react is an intentional exception here for turtle/rabbit.
// Do not use this pattern elsewhere; standard icon library is @mui/icons-material.
import {Turtle, Rabbit} from 'lucide-react';
import {IconButton, Tooltip} from '@mui/material';
import styles from './SpeedSlider.module.css';

interface SpeedSliderProps {
  hasThrown: boolean;
  collisionsEnabled: boolean;
  onToggleCollisions: () => void;
  sliderPos: number;
  onSliderChange: (val: number) => void;
  isSpeedZero: boolean;
}

export function SpeedSlider({
  hasThrown,
  collisionsEnabled,
  onToggleCollisions,
  sliderPos,
  onSliderChange,
  isSpeedZero,
}: SpeedSliderProps) {
  return (
    <div className={`${styles.dock}${hasThrown ? ` ${styles.visible}` : ''}`}>
      <Tooltip
        title={collisionsEnabled ? 'Collisions enabled' : 'Collisions disabled'}
      >
        <IconButton
          onClick={onToggleCollisions}
          className={`${styles.collisionButton}${collisionsEnabled ? ` ${styles.collisionsActive}` : ''}`}
        >
          {collisionsEnabled ? (
            <svg
              width="18"
              height="18"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.5"
              className={styles.collisionIconSvg}
            >
              <circle cx="4.5" cy="12" r="7" />
              <circle cx="19.5" cy="12" r="7" />
            </svg>
          ) : (
            <span
              className={`material-symbols-outlined ${styles.collisionIconText}`}
            >
              join
            </span>
          )}
        </IconButton>
      </Tooltip>
      <Turtle className={styles.icon} color="white" strokeWidth={1.5} />
      <input
        type="range"
        min="0"
        max="1"
        step="0.005"
        value={sliderPos}
        onChange={e => onSliderChange(parseFloat(e.target.value))}
        onMouseDown={() => document.body.classList.add('is-dragging')}
        onMouseUp={() => document.body.classList.remove('is-dragging')}
        className={`${styles.slider}${isSpeedZero ? ` ${styles.speedZero}` : ''}`}
      />
      <Rabbit className={styles.icon} color="white" strokeWidth={1.5} />
    </div>
  );
}

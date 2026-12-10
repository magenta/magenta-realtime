import {VolumeOff, VolumeUp} from '@mui/icons-material';
import {type CSSProperties, useEffect, useRef, useState} from 'react';
import {A2aButton} from './A2aButton';
import styles from './VolumeButton.module.css';

interface VolumeButtonProps {
  value: number;
  onChange: (value: number) => void;
}

/** Opens a tray with the volume slider; clicking outside or Escape closes it. */
export function VolumeButton({value, onChange}: VolumeButtonProps) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: PointerEvent) => {
      if (!rootRef.current?.contains(e.target as Node)) setOpen(false);
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    document.addEventListener('pointerdown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [open]);

  return (
    <div ref={rootRef} className={styles.root}>
      <A2aButton
        className={value === 0 ? styles.muted : undefined}
        icon={value === 0 ? <VolumeOff /> : <VolumeUp />}
        aria-label="Volume"
        aria-expanded={open}
        onClick={() => setOpen(o => !o)}
      />
      {open && (
        <div className={styles.tray}>
          <input
            type="range"
            className={styles.slider}
            style={{'--fill': `${value * 100}%`} as CSSProperties}
            aria-label="Volume"
            value={value}
            min={0}
            max={1}
            step={0.01}
            onChange={e => onChange(Number(e.target.value))}
          />
        </div>
      )}
    </div>
  );
}

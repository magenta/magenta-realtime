import {JamSlider} from './JamSlider';
import {JamSliderElastic} from './JamSliderElastic';
import styles from './LeftControls.module.css';

interface LeftControlsProps {
  isSoloMode: boolean;
  onModeChange: (isSolo: boolean) => void;
  activeColor: string;
  onChaosChange: (temperature: number, topk: number) => void;
  volume: number;
  onVolumeChange: (volumeDb: number) => void;
}

export function LeftControls({
  isSoloMode,
  onModeChange,
  activeColor,
  onChaosChange,
  volume,
  onVolumeChange,
}: LeftControlsProps) {
  return (
    <div className={styles.container}>
      {/* Solo / Jam Tab Switcher */}
      <div className={styles.modeSwitchWrapper}>
        <div className={styles.jamBox}>
          <button
            onClick={() => onModeChange(false)}
            className={`${styles.modeTab}${!isSoloMode ? ` ${styles.modeTabActive}` : ''}`}
            style={{color: !isSoloMode ? activeColor : undefined}}
          >
            Jam
          </button>
          <button
            onClick={() => onModeChange(true)}
            className={`${styles.modeTab}${isSoloMode ? ` ${styles.modeTabActive}` : ''}`}
            style={{color: isSoloMode ? activeColor : undefined}}
          >
            Solo
          </button>
        </div>
      </div>

      {/* Sliders */}
      <div className={styles.sliders}>
        <JamSliderElastic
          label="Chaos"
          minA={0.5}
          midA={1.0}
          maxA={2.0}
          minB={10}
          midB={100}
          maxB={500}
          accentColor={activeColor}
          onChange={onChaosChange}
        />
        <JamSlider
          label="Volume"
          value={Math.min(1, Math.max(0, (volume + 60) / 60))}
          min={0}
          max={1}
          step={0.01}
          onChange={v => {
            const db = parseFloat((v * 60 - 60).toFixed(1));
            onVolumeChange(db);
          }}
        />
      </div>
    </div>
  );
}

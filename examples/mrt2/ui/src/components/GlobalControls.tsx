import IconButton from '@mui/material/IconButton';
import {Knob, MagentaToggle} from '@magenta-rt/common';
import styles from './GlobalControls.module.css';

interface GlobalControlsProps {
  temperature: number;
  topk: number;
  drumless: boolean;
  latencycomp?: boolean;
  isAUv3: boolean;
  onTemperatureChange: (val: number) => void;
  onTopKChange: (val: number) => void;
  onDrumlessChange: (val: boolean) => void;
  onLatencyCompChange?: (val: boolean) => void;
  onReset: () => void;
}

export function GlobalControls({
  temperature,
  topk,
  drumless,
  latencycomp,
  isAUv3,
  onTemperatureChange,
  onTopKChange,
  onDrumlessChange,
  onLatencyCompChange,
  onReset,
}: GlobalControlsProps) {
  return (
    <div className={styles.container}>
      {/* Reset button — top right */}
      <IconButton onClick={onReset} variant="ghost" className={styles.resetBtn}>
        <span className={`material-symbols-outlined ${styles.resetIcon}`}>
          refresh
        </span>
      </IconButton>
      <Knob
        label="Temperature"
        tooltip="Scales the unpredictability of the generated music. Lower values keep the output focused and conservative, while higher values make it more adventurous"
        value={temperature}
        min={0}
        max={3}
        step={0.01}
        onChange={onTemperatureChange}
        size={70}
      />
      <Knob
        label="Top-K Sampling"
        tooltip="Restricts the model to choosing from the 'K' most likely next audio tokens. Lower numbers keep the music safe and predictable; higher numbers allow for more unexpected, diverse choices."
        value={topk}
        min={1}
        max={1024}
        step={1}
        onChange={onTopKChange}
        size={70}
      />
      <div className={styles.toggles}>
        <MagentaToggle
          label="No Drums"
          checked={drumless}
          onChange={onDrumlessChange}
          tooltip="Encourages the model to not play drums."
        />
        {isAUv3 && (
          <MagentaToggle
            label="Delay Comp"
            checked={!!latencycomp}
            onChange={v => onLatencyCompChange?.(v)}
            tooltip="Reports the plugin's internal buffering latency to your DAW. When enabled, your host DAW will automatically shift all other project tracks to keep the AI's generation in perfect sync with the grid."
          />
        )}
      </div>
    </div>
  );
}

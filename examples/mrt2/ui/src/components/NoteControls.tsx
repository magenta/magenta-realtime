import IconButton from '@mui/material/IconButton';
import {MagentaToggle} from '@magenta-rt/common';
import {MagentaSlider} from './MagentaSlider';
import styles from './NoteControls.module.css';

interface NoteControlsProps {
  cfgNotes: number;
  unmaskWidth: number;
  midiGate: boolean;
  onsetMode: boolean;
  onCfgNotesChange: (val: number) => void;
  onSoloChange: (solo: boolean) => void;
  onMidiGateChange: (gate: boolean) => void;
  onAutoStrumChange: (autoStrum: boolean) => void;
  onReset: () => void;
}

export function NoteControls({
  cfgNotes,
  unmaskWidth,
  midiGate,
  onsetMode,
  onCfgNotesChange,
  onSoloChange,
  onMidiGateChange,
  onAutoStrumChange,
  onReset,
}: NoteControlsProps) {
  return (
    <div className={styles.container}>
      {/* Header — fieldset-legend style, out of flow */}
      <div className={styles.header}>
        <span className={styles.headerTitle}>Note Controls</span>
      </div>

      {/* Reset button — top right */}
      <IconButton onClick={onReset} variant="ghost" className={styles.resetBtn}>
        <span className={`material-symbols-outlined ${styles.resetIcon}`}>
          refresh
        </span>
      </IconButton>

      <MagentaSlider
        label="Note Strength"
        tooltip="Controls how strongly the model adheres to your input notes. Higher values force strict compliance, while lower values allow the model more creative drift."
        value={cfgNotes}
        min={0}
        max={5}
        step={0.1}
        onChange={onCfgNotesChange}
        stacked
      />
      <MagentaToggle
        label="Solo"
        checked={unmaskWidth === 127}
        onChange={onSoloChange}
        tooltip="Encourages the model to only play the input notes, and not add accompaniment."
      />
      <MagentaToggle
        label="MIDI Gate"
        checked={midiGate}
        onChange={onMidiGateChange}
        tooltip="Gates the output so the model only makes sound when keys are pressed. When enabled, the plugin will mute when you release all notes."
      />
      <MagentaToggle
        label="Auto-Strum"
        checked={!onsetMode}
        onChange={onAutoStrumChange}
        tooltip="Allows the model to continuously retrigger (e.g. strum, bow, or arpeggiate) when notes are held."
      />
    </div>
  );
}

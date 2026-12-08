import {IconButton, Tooltip} from '@mui/material';
import {Refresh, PlayArrow, Pause, Tune as TuneIcon} from '@mui/icons-material';
import {JamSlider} from './JamSlider';
import styles from './RightControls.module.css';

const CFG_MIN = 0;
const CFG_MAX = 5;

interface RightControlsProps {
  isPlaying: boolean;
  onTogglePlay: () => void;
  noModel: boolean;
  onResetModel: () => void;
  onOpenSettings: () => void;
  cfgNotes: number;
  onCfgNotesChange: (val: number) => void;
  cfgStyle: number;
  onCfgStyleChange: (val: number) => void;
}

export function RightControls({
  isPlaying,
  onTogglePlay,
  noModel,
  onResetModel,
  onOpenSettings,
  cfgNotes,
  onCfgNotesChange,
  cfgStyle,
  onCfgStyleChange,
}: RightControlsProps) {
  const playButton = (
    <IconButton
      onClick={noModel ? undefined : onTogglePlay}
      disabled={noModel}
      className={styles.playButton}
      title={isPlaying ? 'Pause' : 'Play'}
    >
      {isPlaying ? (
        <Pause className={styles.playIcon} />
      ) : (
        <PlayArrow className={styles.playIcon} />
      )}
    </IconButton>
  );

  return (
    <div className={styles.container}>
      {/* Reset / Play / Settings */}
      <div className={styles.actions}>
        <IconButton
          variant="jam"
          onClick={onResetModel}
          className={styles.actionButton}
          title="Reset model state"
        >
          <Refresh className={styles.actionIcon} />
        </IconButton>

        {noModel ? (
          <Tooltip title="No model selected" placement="top">
            <span>{playButton}</span>
          </Tooltip>
        ) : (
          playButton
        )}

        <IconButton
          variant="jam"
          onClick={onOpenSettings}
          className={styles.actionButton}
          title="Settings (Cmd+,)"
        >
          <TuneIcon className={styles.actionIcon} />
        </IconButton>
      </div>

      {/* Sliders */}
      <div className={styles.sliderSection}>
        <span className={styles.sliderLabel}>Strength</span>
        <div className={styles.sliders}>
          <JamSlider
            label="Notes"
            value={cfgNotes}
            min={CFG_MIN}
            max={CFG_MAX}
            showValueOnThumb={true}
            valueFormatter={v =>
              v === 0 || v === 5 ? v.toString() : v.toFixed(1)
            }
            onChange={onCfgNotesChange}
          />
          <JamSlider
            label="Style"
            value={cfgStyle}
            min={CFG_MIN}
            max={CFG_MAX}
            showValueOnThumb={true}
            valueFormatter={v =>
              v === 0 || v === 5 ? v.toString() : v.toFixed(1)
            }
            onChange={onCfgStyleChange}
          />
        </div>
      </div>
    </div>
  );
}

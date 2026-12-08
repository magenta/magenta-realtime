import {useState} from 'react';
import IconButton from '@mui/material/IconButton';
import Tooltip from '@mui/material/Tooltip';
import {SpeedSlider} from './SpeedSlider';
import styles from './BottomBar.module.css';

interface BottomBarProps {
  onUploadAudio: () => void;
  atPromptLimit: boolean;
  /** Forces the Add tooltip open, e.g. after a blocked double-click. */
  showLimitHint: boolean;
  onAddPrompt: () => void;
  hasThrown: boolean;
  collisionsEnabled: boolean;
  onToggleCollisions: () => void;
  sliderPos: number;
  onSliderChange: (val: number) => void;
  isSpeedZero: boolean;
}

const LIMIT_TOOLTIP = '6 prompts is the maximum';

export function BottomBar({
  onUploadAudio,
  atPromptLimit,
  showLimitHint,
  onAddPrompt,
  hasThrown,
  collisionsEnabled,
  onToggleCollisions,
  sliderPos,
  onSliderChange,
  isSpeedZero,
}: BottomBarProps) {
  const [addHovered, setAddHovered] = useState(false);
  return (
    <div className={styles.bottomBar}>
      <Tooltip title={atPromptLimit ? LIMIT_TOOLTIP : 'Upload audio prompt'}>
        <span className={styles.tooltipAnchor}>
          <IconButton
            onClick={onUploadAudio}
            disabled={atPromptLimit}
            className={styles.actionButton}
          >
            <span className={`material-symbols-outlined ${styles.actionIcon}`}>
              upload
            </span>
          </IconButton>
        </span>
      </Tooltip>

      <Tooltip
        title={atPromptLimit ? LIMIT_TOOLTIP : 'Add prompt'}
        open={addHovered || (showLimitHint && atPromptLimit)}
        onOpen={() => setAddHovered(true)}
        onClose={() => setAddHovered(false)}
      >
        <span className={styles.tooltipAnchor}>
          <IconButton
            onClick={onAddPrompt}
            disabled={atPromptLimit}
            className={styles.actionButton}
          >
            <span className={`material-icons ${styles.actionIcon}`}>add</span>
          </IconButton>
        </span>
      </Tooltip>

      <SpeedSlider
        hasThrown={hasThrown}
        collisionsEnabled={collisionsEnabled}
        onToggleCollisions={onToggleCollisions}
        sliderPos={sliderPos}
        onSliderChange={onSliderChange}
        isSpeedZero={isSpeedZero}
      />
    </div>
  );
}

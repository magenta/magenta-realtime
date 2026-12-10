import IconButton from '@mui/material/IconButton';
import TuneIcon from '@mui/icons-material/Tune';
import {
  TransportControls,
  ModelSelector,
  type DownloadProgress,
} from '@magenta-rt/common';
import styles from './TopBar.module.css';

interface TopBarProps {
  isPlaying: boolean;
  onTogglePlay: () => void;
  volume: number;
  onVolumeChange: (volume: number) => void;
  onReset: () => void;
  modelName: string;
  localModels: string[];
  remoteModels: string[];
  newModels: string[];
  downloadProgress: DownloadProgress | null;
  onSelectModel: (name: string) => void;
  onDownloadModel: (name: string) => void;
  onDeleteModel: (name: string) => void;
  onSelectFolder: () => void;
  onOpenSettings: () => void;
}

export function TopBar({
  isPlaying,
  onTogglePlay,
  volume,
  onVolumeChange,
  onReset,
  modelName,
  localModels,
  remoteModels,
  newModels,
  downloadProgress,
  onSelectModel,
  onDownloadModel,
  onDeleteModel,
  onSelectFolder,
  onOpenSettings,
}: TopBarProps) {
  return (
    <>
      {/* Transport — top left */}
      <div className={styles.transportWrapper}>
        <TransportControls
          isPlaying={isPlaying}
          onTogglePlay={onTogglePlay}
          volume={volume}
          onVolumeChange={onVolumeChange}
          onReset={onReset}
          volumeSliderPosition="bottom"
          model={modelName}
        />
      </div>

      {/* Model selector + Settings — top right */}
      <div className={styles.modelSelectorWrapper}>
        <ModelSelector
          modelName={modelName}
          localModels={localModels}
          remoteModels={remoteModels}
          newModels={newModels}
          downloadProgress={downloadProgress}
          onSelectModel={onSelectModel}
          onDownloadModel={onDownloadModel}
          onDeleteModel={onDeleteModel}
          onSelectFolder={onSelectFolder}
        />
        <IconButton
          onClick={onOpenSettings}
          variant="ghost"
          className={styles.settingsButton}
          title="Settings (Cmd+,)"
        >
          <TuneIcon className={styles.settingsIcon} />
        </IconButton>
      </div>
    </>
  );
}

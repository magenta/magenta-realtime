import {MagentaDropdown, ModelSelector} from '@magenta-rt/common';
import {MenuItem} from '@mui/material';
import {ErrorAnchor} from '../components/ErrorAnchor';
import {
  A2aParamIndex,
  type AudioDeviceInfo,
  isAUv3,
  postA2aMessage,
} from '../ipc';
import {type A2aState, sendParam} from '../hooks/useA2aState';
import styles from './DeviceBar.module.css';

/**
 * Channel-mode protocol (see HelloA2aAudioIO): 0 = stereo 1+2,
 * negative = stereo pair starting at -mode, positive = mono channel.
 */
function channelModeOptions(channels: number) {
  const options = [{value: 0, label: 'Stereo 1+2'}];
  for (let ch = 2; ch < channels; ch++) {
    options.push({value: -ch, label: `Stereo ${ch}+${ch + 1}`});
  }
  for (let ch = 1; ch <= channels; ch++) {
    options.push({value: ch, label: `Mono ${ch}`});
  }
  return options;
}

interface Option<T> {
  value: T;
  label: string;
}

function Dropdown<T>({
  id,
  label,
  options,
  value,
  onSelect,
  disabled,
  hidden,
}: {
  id: string;
  label: string;
  options: Option<T>[];
  value: T | undefined;
  onSelect: (value: T) => void;
  disabled?: boolean;
  /** Keeps its space, so the bar lays out the same either way. */
  hidden?: boolean;
}) {
  const current = options.find(o => o.value === value)?.label ?? '—';
  return (
    <MagentaDropdown
      id={id}
      prefix={label}
      label={current}
      width="100%"
      disabled={disabled}
      buttonClassName={hidden ? styles.hidden : undefined}
      stacked
      openAbove
    >
      {options.map(o => (
        <MenuItem
          key={String(o.value)}
          selected={o.value === value}
          onClick={() => onSelect(o.value)}
        >
          {o.label}
        </MenuItem>
      ))}
    </MagentaDropdown>
  );
}

function deviceOptions(devices: AudioDeviceInfo[] | undefined) {
  return (devices ?? []).map(d => ({
    value: d.id,
    label: `${d.name} (${d.channels} ch)`,
  }));
}

/** Audio device controls along the bottom of the Display, in every mode. */
export function DeviceBar({state}: {state: A2aState}) {
  const inputChannels =
    state.inputDevices?.find(d => d.selected)?.channels ?? 2;
  return (
    <div className={styles.bar}>
      <div className={styles.dropdowns}>
        <ErrorAnchor kind="model">
          <div className={styles.cell}>
            <ModelSelector
              modelName={state.settings?.modelName || ''}
              localModels={state.localModels || []}
              remoteModels={state.remoteModels || []}
              newModels={state.newModels || []}
              modelDescriptions={state.modelDescriptions}
              downloadProgress={state.downloadProgress ?? null}
              onSelectModel={name =>
                postA2aMessage({type: 'selectModel', name})
              }
              onDownloadModel={name =>
                postA2aMessage({type: 'downloadModel', name})
              }
              onDeleteModel={name =>
                postA2aMessage({type: 'deleteModel', name})
              }
              onSelectFolder={() =>
                postA2aMessage({type: 'selectDownloadFolder'})
              }
              disabled={state.isLoading}
              stacked
              openAbove
            />
          </div>
        </ErrorAnchor>
        {/* In a DAW, the host routes the track's audio. */}
        <Dropdown
          id="input-device"
          label="Input"
          options={deviceOptions(state.inputDevices)}
          value={state.inputDevices?.find(d => d.selected)?.id}
          onSelect={id => postA2aMessage({type: 'setInputDevice', id})}
          hidden={isAUv3}
        />
        <Dropdown
          id="input-channels"
          label="Channel"
          options={channelModeOptions(inputChannels)}
          value={state.params[A2aParamIndex.InputChannelMode]}
          onSelect={mode => sendParam(A2aParamIndex.InputChannelMode, mode)}
          hidden={isAUv3}
        />
        <ErrorAnchor kind="audioDevice">
          <div className={styles.cell}>
            <Dropdown
              id="output-device"
              label="Output"
              options={deviceOptions(state.outputDevices)}
              value={state.outputDevices?.find(d => d.selected)?.id}
              onSelect={id => postA2aMessage({type: 'setOutputDevice', id})}
              hidden={isAUv3}
            />
          </div>
        </ErrorAnchor>
      </div>
    </div>
  );
}

/**
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import MenuItem from '@mui/material/MenuItem';
import type {SxProps, Theme} from '@mui/material/styles';
import {MagentaDropdown} from './MagentaDropdown';
import styles from './MidiSelector.module.css';

export interface MidiSource {
  name: string;
  endpoint: number;
  connected: boolean;
}

interface MidiSelectorProps {
  /** List of available physical MIDI sources from the native host */
  midiSources: MidiSource[];
  /** Whether "Computer Keyboard" mode is active */
  keyboardMidiEnabled: boolean;
  /** Called with endpoint ID: 0 = Computer Keyboard, >0 = physical source */
  onSelectSource: (endpoint: number) => void;
  /** Show "Computer Keyboard" as a selectable option (default: true) */
  showComputerKeyboard?: boolean;
  /** Whether any MIDI note is currently active (lights up the activity LED) */
  midiActive?: boolean;
  /** Extra sx passed through to MagentaDropdown's trigger button */
  buttonSx?: SxProps<Theme>;
  /** Width reserved for the whole dropdown (default: 280px) */
  width?: string | number;
  /** Opens the menu above the trigger */
  openAbove?: boolean;
}

/**
 * Shared MIDI input selector dropdown.
 *
 * Shows available physical MIDI sources plus an optional
 * "Computer Keyboard" option. Selection is communicated back
 * to the native host via onSelectSource(endpoint).
 */
export function MidiSelector({
  midiSources,
  keyboardMidiEnabled,
  onSelectSource,
  showComputerKeyboard = true,
  midiActive = false,
  buttonSx,
  width = 280,
  openAbove = false,
}: MidiSelectorProps) {
  const connectedName = midiSources.find(s => s.connected)?.name;

  return (
    <MagentaDropdown
      id="midi-input-button"
      prefix="MIDI input"
      label={
        keyboardMidiEnabled ? 'Computer Keyboard' : (connectedName ?? 'None')
      }
      width={width}
      startIcon={
        <span className={`${styles.led} ${midiActive ? styles.active : ''}`} />
      }
      buttonSx={buttonSx}
      openAbove={openAbove}
    >
      {showComputerKeyboard && (
        <MenuItem
          selected={keyboardMidiEnabled}
          onClick={() => onSelectSource(0)}
        >
          Computer Keyboard
        </MenuItem>
      )}
      {midiSources.map(src => (
        <MenuItem
          key={src.endpoint}
          selected={!keyboardMidiEnabled && src.connected}
          onClick={() => onSelectSource(src.endpoint)}
        >
          {src.name}
        </MenuItem>
      ))}
      {midiSources.length === 0 && (
        <MenuItem disabled className={styles.disabledItem}>
          No physical MIDI devices detected
        </MenuItem>
      )}
    </MagentaDropdown>
  );
}

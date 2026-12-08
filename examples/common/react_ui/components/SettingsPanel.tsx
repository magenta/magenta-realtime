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

import {Settings} from './Settings';
import IconButton from '@mui/material/IconButton';
import type {ParamIndex} from '../constants';
import {VERSION_STRING} from '../constants';
import styles from './SettingsPanel.module.css';

interface SettingsPanelProps {
  open: boolean;
  onClose: () => void;
  temperature: number;
  topk: number;
  cfgnotes: number;
  cfgmusiccoca: number;
  cfgdrums: number;
  unmaskwidth: number;
  onParamChange: (address: ParamIndex, value: number) => void;
  onResetDefaults: () => void;
  showNoteCfg?: boolean;
  showPromptCfg?: boolean;
  showDrumsCfg?: boolean;
  showUnmaskWidth?: boolean;
  showOnsetMode?: boolean;
  onsetmode?: boolean;
  columns?: number;
  drumless?: boolean;
  showDrumless?: boolean;
}

export function SettingsPanel({
  open,
  onClose,
  columns = 2,
  ...settingsProps
}: SettingsPanelProps) {
  return (
    <>
      {/* Backdrop */}
      <div
        className={`${styles.backdrop}${open ? ` ${styles.open}` : ''}`}
        onClick={onClose}
      />
      {/* Panel */}
      <div className={`${styles.panel}${open ? ` ${styles.open}` : ''}`}>
        {/* Header */}
        <div className={styles.header}>
          <span className={styles.title}>SETTINGS</span>
          <IconButton
            onClick={onClose}
            variant="ghost"
            className={styles.closeButton}
          >
            <span className={`material-icons ${styles.closeIcon}`}>close</span>
          </IconButton>
        </div>
        <div className={styles.content}>
          <Settings {...settingsProps} columns={columns} />
          <div className={styles.footer}>{VERSION_STRING}</div>
        </div>
      </div>
    </>
  );
}

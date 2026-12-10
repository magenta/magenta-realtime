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
import {useEffect, useRef} from 'react';
import {MenuItem, IconButton} from '@mui/material';
import type {SxProps, Theme} from '@mui/material/styles';
import {
  Check,
  CloudDownloadOutlined,
  DeleteOutline,
  FolderOpen,
} from '@mui/icons-material';
import {MagentaDropdown} from './MagentaDropdown';
import {getModelSuffix, sortModels} from '../constants';
import {postToNative} from '../bridge/ipc';
import type {DownloadProgressState} from '../bridge/ipc';
import '../styles/theme';
import styles from './ModelSelector.module.css';

export type DownloadProgress = DownloadProgressState;

interface ModelSelectorProps {
  modelName: string;
  localModels: string[];
  onSelectModel?: (name: string) => void;
  onSelectFolder?: () => void;
  remoteModels?: string[];
  /** Remote models the user hasn't seen in this selector yet. */
  newModels?: string[];
  modelDescriptions?: Record<string, string>;
  onDownloadModel?: (name: string) => void;
  onDeleteModel?: (name: string) => void;
  downloadProgress?: DownloadProgressState | null;
  disabled?: boolean;
  stacked?: boolean;
  /** Passed through to MagentaDropdown */
  openAbove?: boolean;

  /** Extra sx passed through to MagentaDropdown's trigger button */
  buttonSx?: SxProps<Theme>;
}

const stripMlxfn = (s: string) =>
  s.endsWith('.mlxfn') ? s.replace('.mlxfn', '') : s;

export function ModelSelector({
  modelName,
  localModels = [],
  onSelectModel,
  onSelectFolder,
  remoteModels = [],
  newModels = [],
  modelDescriptions,
  onDownloadModel,
  onDeleteModel,
  downloadProgress = null,
  disabled = false,
  stacked = false,
  openAbove = false,

  buttonSx = {},
}: ModelSelectorProps) {
  const resolvedSelectModel =
    onSelectModel ||
    ((name: string) => postToNative({type: 'selectModel', name}));
  const selectFolder =
    onSelectFolder || (() => postToNative({type: 'selectDownloadFolder'}));

  const selectVal = modelName.endsWith('.mlxfn')
    ? modelName.replace('.mlxfn', '')
    : modelName;
  const isDownloading = !!(
    downloadProgress && downloadProgress.status === 'downloading'
  );

  // The native host now sends the model folder name directly in the progress payload
  const downloadingModelName = isDownloading
    ? downloadProgress.modelName || ''
    : '';

  const isNoModel =
    !selectVal ||
    selectVal === 'No model loaded' ||
    selectVal === 'Choose Model...';

  // Auto-select a model when a download completes and no model is currently loaded
  const prevDownloadingRef = useRef<string | null>(null);
  useEffect(() => {
    if (isDownloading && downloadingModelName) {
      // Remember which model is being downloaded
      prevDownloadingRef.current = downloadingModelName;
    } else if (!isDownloading && prevDownloadingRef.current) {
      // Download just finished — auto-select if no model is loaded
      const justDownloaded = prevDownloadingRef.current;
      prevDownloadingRef.current = null;
      if (isNoModel && localModels.includes(justDownloaded)) {
        resolvedSelectModel(justDownloaded);
      }
    }
  }, [isDownloading]);
  const buttonText = isDownloading
    ? 'Downloading…'
    : isNoModel
      ? 'Select model…'
      : selectVal;

  // Downloaded models first, then ones that can be downloaded.
  const allModelNames = [
    ...sortModels(localModels, modelDescriptions),
    ...sortModels(
      remoteModels.filter(m => !localModels.includes(m)),
      modelDescriptions,
    ),
  ];

  const labelContent = (
    <span
      className={`${styles.label} ${!isDownloading && isNoModel ? styles.noModel : ''}`}
    >
      {buttonText}
    </span>
  );

  return (
    <MagentaDropdown
      id="model-selector-button"
      prefix={
        <>
          Model
          {newModels.length > 0 && (
            <span
              className={`${styles.badge} ${stacked ? styles.stacked : ''}`}
            />
          )}
        </>
      }
      label={labelContent}
      width={stacked ? '100%' : 215}
      disabled={disabled}
      stacked={stacked}
      openAbove={openAbove}
      endIcon={isDownloading ? <div className="magenta-spinner" /> : undefined}
      buttonSx={buttonSx}
      menuClassName={styles.menu}
      onOpenChange={open => {
        if (!open) postToNative({type: 'modelsSeen', names: remoteModels});
      }}
    >
      <div className={styles.models}>
        {allModelNames.length === 0 && (
          <MenuItem disabled className={styles.empty}>
            No models found
          </MenuItem>
        )}

        {allModelNames.map(m => {
          const isLocal = localModels.includes(m);
          const isSelected = stripMlxfn(m) === stripMlxfn(modelName);
          const isThisDownloading = isDownloading && downloadingModelName === m;
          const description = getModelSuffix(m, modelDescriptions);

          return (
            <MenuItem
              key={m}
              selected={isSelected}
              onClick={e => {
                if (isLocal) {
                  resolvedSelectModel(m);
                } else {
                  e.stopPropagation(); // Keep menu open, block selects and closes
                }
              }}
              disabled={isThisDownloading}
              disableRipple={!isLocal}
              className={`${styles.row} ${isLocal ? styles.local : ''}`}
            >
              {newModels.includes(m) && <span className={styles.newDot} />}
              <span
                className={`${styles.text} ${
                  isLocal || isThisDownloading ? '' : styles.remote
                }`}
              >
                <span className={styles.name}>{stripMlxfn(m)}</span>
                {description && (
                  <span className={styles.description}>{description}</span>
                )}
              </span>

              {/* Fixed width so the panel doesn't shift */}
              <div className={styles.action}>
                {isThisDownloading ? (
                  <div className="magenta-spinner" />
                ) : isSelected ? (
                  <Check sx={{fontSize: 18}} className={styles.check} />
                ) : isLocal ? (
                  <IconButton
                    title="Delete local model files"
                    variant="ghost"
                    onClick={e => {
                      e.stopPropagation(); // prevent select action
                      if (onDeleteModel) {
                        onDeleteModel(m);
                      }
                    }}
                    className={styles.deleteButton}
                  >
                    <DeleteOutline sx={{fontSize: 18}} />
                  </IconButton>
                ) : (
                  <IconButton
                    title="Download model"
                    disabled={isDownloading}
                    variant="ghost"
                    onClick={e => {
                      e.stopPropagation(); // prevent select action
                      if (onDownloadModel) {
                        onDownloadModel(m);
                      }
                    }}
                    className={styles.downloadButton}
                  >
                    <CloudDownloadOutlined sx={{fontSize: 18}} />
                  </IconButton>
                )}
              </div>
            </MenuItem>
          );
        })}
      </div>

      <MenuItem
        onClick={() => {
          selectFolder();
        }}
        className={styles.footer}
      >
        <FolderOpen sx={{fontSize: 20}} className={styles.footerIcon} />
        Select custom folder&hellip;
      </MenuItem>
    </MagentaDropdown>
  );
}

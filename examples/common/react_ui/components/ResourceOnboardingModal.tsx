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
import Select from '@mui/material/Select';
import MenuItem from '@mui/material/MenuItem';
import FormControl from '@mui/material/FormControl';
import {useState, useEffect, useMemo} from 'react';
import {getModelSuffix, sortModels} from '../constants';
import {postToNative, type DownloadProgressState} from '../bridge/ipc';
import styles from './ResourceOnboardingModal.module.css';

const GREEN_ACCENT = '#5be8cc';

export type ResourceProgress = DownloadProgressState;

interface ResourceOnboardingModalProps {
  progress: DownloadProgressState | null;
  remoteModels: string[];
  modelDescriptions?: Record<string, string>;
  downloadPath: string;
  onStartDownload: (modelName: string) => void;
  onSelectFolder: () => void;
  isFetchingModels?: boolean;
}

export function ResourceOnboardingModal({
  progress,
  remoteModels = [],
  modelDescriptions,
  downloadPath,
  onStartDownload,
  onSelectFolder,
  isFetchingModels = false,
}: ResourceOnboardingModalProps) {
  const status = progress?.status || 'idle';
  const percent = Math.round((progress?.percent || 0) * 100);
  const text =
    progress?.text || 'Select a model and destination folder to start playing';

  const isSuccess = status === 'success';
  const isError = status === 'error';
  const command = isError ? progress?.command : undefined;
  const canDownload = !isError || (remoteModels.length > 0 && !command);
  const [copied, setCopied] = useState(false);

  const handleCopy = () => {
    if (!command) return;
    postToNative({type: 'copyToClipboard', text: command});
    setCopied(true);
  };

  // Default selection to the first available remote model if present.
  // Update selection dynamically when remoteModels finishes fetching.
  const sortedModels = useMemo(
    () => sortModels(remoteModels, modelDescriptions),
    [remoteModels, modelDescriptions],
  );
  const [selectedModel, setSelectedModel] = useState<string>('');
  useEffect(() => {
    if (sortedModels.length > 0 && !selectedModel) {
      setSelectedModel(sortedModels[0]);
    }
  }, [sortedModels, selectedModel]);

  // Default destination folder path displayed in the modal (without the "models" suffix as requested)
  const cleanPath = downloadPath.endsWith('/models')
    ? downloadPath.slice(0, -7)
    : downloadPath;
  const friendlyPath = cleanPath.replace(/\/Users\/[^/]+/, '~');

  const handleStartDownload = () => {
    if (selectedModel) {
      postToNative({type: 'modelsSeen', names: remoteModels});
      onStartDownload(selectedModel);
    }
  };

  return (
    <div className={styles.backdrop}>
      <div className={styles.modalCard}>
        {/* Title & Description */}
        <div className={styles.headerContainer}>
          <div className={styles.title}>
            {isSuccess
              ? 'Onboarding Completed!'
              : isError
                ? 'Initialization Failed'
                : 'Download Model'}
          </div>
          <div
            className={`${styles.description} ${status !== 'idle' && !isError ? styles.progressStatus : ''}`}
          >
            {isSuccess
              ? 'All base shared resources and your selected model are ready.'
              : text}
          </div>
          {command && (
            <div className={styles.commandRow}>
              <code className={styles.command}>{command}</code>
              <button
                onClick={handleCopy}
                className={styles.browseButton}
                title={copied ? 'Copied' : 'Copy'}
                aria-label={copied ? 'Copied' : 'Copy'}
              >
                <span
                  className={`material-symbols-outlined ${styles.folderIcon}`}
                >
                  {copied ? 'check' : 'content_copy'}
                </span>
              </button>
            </div>
          )}
        </div>

        {status === 'idle' || isError ? (
          <div className={styles.form}>
            {canDownload && (
              <>
                {/* Form Part 1: Model Selection Dropdown */}
                <div>
                  <div className={styles.sectionHeaderRow}>
                    <span className={styles.sectionLabel}>Select Model</span>
                    {isFetchingModels && (
                      <div className={styles.fetchingRow}>
                        <div
                          className={`magenta-spinner ${styles.fetchingSpinner}`}
                        ></div>
                        <span className={styles.fetchingText}>FETCHING…</span>
                      </div>
                    )}
                  </div>
                  <FormControl fullWidth size="small">
                    <Select
                      value={selectedModel}
                      onChange={e => setSelectedModel(e.target.value as string)}
                      sx={{
                        color: 'var(--color-fg)',
                        fontFamily: "'Google Sans Text', system-ui, sans-serif",
                        fontSize: '13px',
                        fontWeight: 500,
                        borderRadius: '8px',
                        background: 'var(--color-bg)',
                        '& .MuiOutlinedInput-notchedOutline': {
                          borderColor: 'var(--color-border)',
                        },
                        '&:hover .MuiOutlinedInput-notchedOutline': {
                          borderColor: 'rgba(255, 255, 255, 0.25)',
                        },
                        '&.Mui-focused .MuiOutlinedInput-notchedOutline': {
                          borderColor: GREEN_ACCENT,
                        },
                        '& .MuiSvgIcon-root': {
                          color: 'var(--color-muted)',
                        },
                      }}
                      MenuProps={{
                        disablePortal: true,
                        PaperProps: {
                          sx: {
                            background: 'var(--color-surface)',
                            border: '1px solid var(--color-border)',
                            color: 'var(--color-fg)',
                            borderRadius: '8px',
                            '& .MuiMenuItem-root': {
                              fontFamily:
                                "'Google Sans Text', system-ui, sans-serif",
                              fontSize: '13px',
                              py: 1,
                              '&.Mui-selected': {
                                background: 'rgba(113, 250, 222, 0.12)',
                              },
                              '&:hover': {
                                background: 'rgba(255, 255, 255, 0.05)',
                              },
                            },
                          },
                        },
                      }}
                    >
                      {remoteModels.length === 0 && (
                        <MenuItem disabled value="">
                          Fetching available models...
                        </MenuItem>
                      )}
                      {sortedModels.map(m => (
                        <MenuItem key={m} value={m}>
                          {m}
                          {getModelSuffix(m, modelDescriptions) && (
                            <span className={styles.modelSuffix}>
                              {getModelSuffix(m, modelDescriptions)}
                            </span>
                          )}
                        </MenuItem>
                      ))}
                    </Select>
                  </FormControl>
                </div>

                {/* Form Part 2: Destination Folder Row */}
                <div>
                  <span className={styles.sectionLabelBlock}>
                    Destination Folder
                  </span>
                  <div className={styles.destinationRow}>
                    <div className={styles.pathDisplay}>{friendlyPath}</div>
                    <button
                      onClick={onSelectFolder}
                      className={styles.browseButton}
                    >
                      <span
                        className={`material-symbols-outlined ${styles.folderIcon}`}
                      >
                        folder_open
                      </span>
                      Browse…
                    </button>
                  </div>
                </div>

                {/* Form Part 3: Start Download Button */}
                <button
                  onClick={handleStartDownload}
                  disabled={!selectedModel}
                  className={`${styles.startDownloadButton}${selectedModel ? ` ${styles.active}` : ''}`}
                >
                  <span
                    className={`material-symbols-outlined ${styles.downloadIcon}`}
                  >
                    cloud_download
                  </span>
                  Start Download
                </button>
              </>
            )}

            {/* Link to select an existing folder */}
            <div className={styles.footerText}>
              {canDownload && (
                <>
                  <span className={styles.orText}>– or –</span>
                  <br />
                </>
              )}
              <button
                onClick={onSelectFolder}
                className={styles.existingFolderLink}
              >
                select an existing model folder
              </button>
            </div>
          </div>
        ) : (
          /* Downloading / Success state */
          <div className={styles.progressSection}>
            <div className={styles.sectionHeaderRow}>
              <span className={styles.sectionLabel}>
                {isSuccess ? 'Ready to generate' : 'Installing components'}
              </span>
              {!isSuccess && (
                <span className={styles.percentText}>{percent}%</span>
              )}
            </div>
            {/* Progress bar */}
            <div className={styles.progressTrack}>
              <div
                className={styles.progressFill}
                style={{width: `${isSuccess ? 100 : percent}%`}}
              />
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

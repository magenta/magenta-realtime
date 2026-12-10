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

import {useRef, useState, useEffect} from 'react';
import IconButton from '@mui/material/IconButton';
import Tooltip from '@mui/material/Tooltip';
import styles from './PromptRow.module.css';

interface PromptRowProps {
  text: string;
  color: string;
  weight: number;
  isEmpty?: boolean;
  isAudio?: boolean;
  loading?: boolean;
  onTextChange?: (text: string) => void;
  onWeightChange?: (weight: number) => void;
  onRemove?: () => void;
  onUpload?: () => void;
  onClearAudio?: () => void;
}

export function PromptRow({
  text,
  color,
  weight,
  isEmpty,
  isAudio,
  loading,
  onTextChange,
  onWeightChange,
  onRemove,
  onClearAudio,
}: PromptRowProps) {
  // Snapshot text on focus so we can revert on blur if empty
  const textOnFocusRef = useRef<string>('');
  const [localText, setLocalText] = useState(isEmpty ? '' : text);
  const [isHovered, setIsHovered] = useState(false);

  // Sync local text when text prop changes
  useEffect(() => {
    setLocalText(isEmpty ? '' : text);
  }, [text, isEmpty]);

  return (
    <div className={styles.row}>
      <div className={styles.promptBox}>
        {isAudio ? (
          /* Audio prompt: show filename + clear button */
          <>
            <span className={`material-icons ${styles.audioIcon}`}>
              audio_file
            </span>
            <span className={styles.audioLabel}>{text || 'Loading...'}</span>
            <Tooltip title="Remove audio prompt">
              <IconButton
                variant="ghost"
                onClick={onClearAudio}
                onMouseEnter={() => setIsHovered(true)}
                onMouseLeave={() => setIsHovered(false)}
                className={styles.iconBtn}
              >
                {loading && !isHovered ? (
                  <div className="magenta-spinner" />
                ) : (
                  <span className="material-icons" style={{fontSize: '18px'}}>
                    close
                  </span>
                )}
              </IconButton>
            </Tooltip>
          </>
        ) : (
          /* Text prompt: normal text input */
          <>
            <input
              type="text"
              value={localText}
              onChange={e => setLocalText(e.target.value)}
              onFocus={() => {
                textOnFocusRef.current = localText;
              }}
              onBlur={e => {
                const trimmed = e.target.value.trim();
                if (!trimmed && textOnFocusRef.current) {
                  setLocalText(textOnFocusRef.current);
                  onTextChange?.(textOnFocusRef.current);
                } else if (trimmed !== textOnFocusRef.current) {
                  onTextChange?.(trimmed);
                }
              }}
              onKeyDown={e => {
                if (e.key === 'Enter') {
                  e.currentTarget.blur();
                }
              }}
              placeholder="Add a prompt"
              className={styles.textInput}
            />
            <IconButton
              variant="ghost"
              onClick={onRemove}
              onMouseEnter={() => setIsHovered(true)}
              onMouseLeave={() => setIsHovered(false)}
              className={styles.iconBtn}
            >
              {loading && !isHovered ? (
                <div className="magenta-spinner" />
              ) : (
                <span className="material-icons" style={{fontSize: '18px'}}>
                  close
                </span>
              )}
            </IconButton>
          </>
        )}
      </div>

      {/* Weight slider */}
      <div className={styles.sliderContainer}>
        <input
          type="range"
          min={0}
          max={1}
          step={0.01}
          value={weight}
          onChange={e => onWeightChange?.(parseFloat(e.target.value))}
          className={styles.promptSlider}
          style={
            {
              '--slider-color': color,
              '--slider-pct': `calc(${weight * 100}% + ${(0.5 - weight) * 20}px)`,
            } as React.CSSProperties
          }
        />
      </div>
    </div>
  );
}

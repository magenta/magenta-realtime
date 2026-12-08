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
import {Knob} from './Knob';
import {MagentaToggle} from './MagentaToggle';
import Button from '@mui/material/Button';
import {ParamIndex} from '../constants';
import styles from './Settings.module.css';

// CFG knobs: native range 0–5
const CFG_MIN = 0;
const CFG_MAX = 5;

interface SettingsProps {
  // Parameters values
  temperature: number;
  topk: number;
  cfgnotes: number;
  cfgmusiccoca: number;
  cfgdrums: number;
  unmaskwidth: number;
  // Callback when a parameter is changed
  onParamChange: (address: ParamIndex, value: number) => void;
  // Callback to reset defaults
  onResetDefaults: () => void;
  // Number of knob columns (default: 3)
  columns?: number;
  showNoteCfg?: boolean;
  showPromptCfg?: boolean;
  showDrumsCfg?: boolean;
  showUnmaskWidth?: boolean;
  // Toggle controls (default: false — opt-in per host)
  showMute?: boolean;
  mute?: boolean;
  showBypass?: boolean;
  bypass?: boolean;
  showDelayComp?: boolean;
  latencycomp?: boolean;
  showMidiGate?: boolean;
  midigate?: boolean;
  showOnsetMode?: boolean;
  onsetmode?: boolean;
  drumless?: boolean;
  showDrumless?: boolean;
  labelFontSize?: number;
  knobGap?: number;
  knobSize?: number;
}

export function Settings({
  temperature,
  topk,
  cfgnotes,
  cfgmusiccoca,
  cfgdrums,
  unmaskwidth,
  onParamChange,
  onResetDefaults,
  columns = 3,
  showNoteCfg = true,
  showPromptCfg = true,
  showDrumsCfg = true,
  showUnmaskWidth = true,
  showMute = false,
  mute = false,
  showBypass = false,
  bypass = false,
  showDelayComp = false,
  latencycomp = false,
  showMidiGate = false,
  midigate = false,
  showOnsetMode = false,
  onsetmode = false,
  drumless = false,
  showDrumless = true,
  labelFontSize = 14,
  knobGap = 36,
  knobSize = 64,
}: SettingsProps) {
  const knobWidth = `calc((100% - ${(columns - 1) * knobGap}px) / ${columns})`;

  // Build left and right toggle columns directly
  type Toggle = {
    label: string;
    checked: boolean;
    addr: ParamIndex;
    onValue: number;
    offValue: number;
    tooltip?: string;
  };
  const leftToggles: Toggle[] = [];
  const rightToggles: Toggle[] = [];

  if (showUnmaskWidth) {
    leftToggles.push({
      label: 'Solo',
      checked: unmaskwidth === 127,
      addr: ParamIndex.UnmaskWidth,
      onValue: 127,
      offValue: 4,
      tooltip:
        'Encourages the model to only play the input notes, and not add accompaniment.',
    });
  }

  if (showDrumless) {
    leftToggles.push({
      label: 'No Drums',
      checked: drumless,
      addr: ParamIndex.Drumless,
      onValue: 1,
      offValue: 0,
      tooltip: 'Encourages the model to not play drums.',
    });
  }

  if (showOnsetMode) {
    leftToggles.push({
      label: 'Auto-Strum',
      checked: !onsetmode,
      addr: ParamIndex.OnsetMode,
      onValue: 0,
      offValue: 1,
      tooltip:
        'Allows the model to continuously retrigger (e.g. strum, bow, or arpeggiate) when notes are held.',
    });
  }

  // Right column: MIDI Gate first, then Mute, Bypass, Delay Comp
  if (showMidiGate)
    rightToggles.push({
      label: 'MIDI Gate',
      checked: midigate,
      addr: ParamIndex.MidiGate,
      onValue: 1,
      offValue: 0,
      tooltip:
        'Gates the output so the model only makes sound when keys are pressed. When enabled, the plugin will mute when you release all notes.',
    });
  if (showMute)
    rightToggles.push({
      label: 'Mute',
      checked: mute,
      addr: ParamIndex.Mute,
      onValue: 1,
      offValue: 0,
    });
  if (showBypass)
    rightToggles.push({
      label: 'Bypass',
      checked: bypass,
      addr: ParamIndex.Bypass,
      onValue: 1,
      offValue: 0,
    });
  if (showDelayComp)
    rightToggles.push({
      label: 'Delay Comp',
      checked: latencycomp,
      addr: ParamIndex.LatencyComp,
      onValue: 1,
      offValue: 0,
      tooltip:
        "Reports the plugin's internal buffering latency to your DAW. When enabled, your host DAW will automatically shift all other project tracks to keep the AI's generation in perfect sync with the grid.",
    });

  const hasToggles = leftToggles.length > 0 || rightToggles.length > 0;

  return (
    <div className={styles.container}>
      {/* Vertically centering container for the knobs grid */}
      <div className={styles.knobsCenterWrapper}>
        {/* Knobs Grid */}
        <div className={styles.knobsGrid} style={{gap: `${knobGap}px`}}>
          <div style={{width: knobWidth}}>
            <Knob
              label="Temperature"
              tooltip="Scales the unpredictability of the generated music. Lower values keep the output focused and conservative, while higher values make it more adventurous"
              value={temperature}
              min={0}
              max={3}
              step={0.01}
              onChange={v => onParamChange(ParamIndex.Temperature, v)}
              labelFontSize={labelFontSize}
              size={knobSize}
            />
          </div>
          <div style={{width: knobWidth}}>
            <Knob
              label="Top-K Sampling"
              tooltip="Restricts the model to choosing from the 'K' most likely next audio tokens. Lower numbers keep the music safe and predictable; higher numbers allow for more unexpected, diverse choices."
              value={topk}
              min={1}
              max={1024}
              step={1}
              onChange={v => onParamChange(ParamIndex.TopK, v)}
              labelFontSize={labelFontSize}
              size={knobSize}
            />
          </div>
          {showPromptCfg && (
            <div style={{width: knobWidth}}>
              <Knob
                label="Prompt Strength"
                tooltip="Controls how strongly the model follows your style prompts. Higher values stick closely to the prompt but may reduce audio quality, while lower values prioritize musicality over strict accuracy."
                value={cfgmusiccoca}
                min={CFG_MIN}
                max={CFG_MAX}
                step={0.1}
                onChange={v => onParamChange(ParamIndex.CfgMusicCoCa, v)}
                labelFontSize={labelFontSize}
                size={knobSize}
              />
            </div>
          )}
          {showNoteCfg && (
            <div style={{width: knobWidth}}>
              <Knob
                label="Note Strength"
                tooltip="Controls how strongly the model adheres to your input notes. Higher values force strict compliance, while lower values allow the model more creative drift."
                value={cfgnotes}
                min={CFG_MIN}
                max={CFG_MAX}
                step={0.1}
                onChange={v => onParamChange(ParamIndex.CfgNotes, v)}
                labelFontSize={labelFontSize}
                size={knobSize}
              />
            </div>
          )}
          {showDrumsCfg && (
            <div style={{width: knobWidth}}>
              <Knob
                label="Drums Adherence"
                tooltip="Controls how strongly the model adheres to your drum guidelines. Higher values force strict compliance, while lower values allow the model more creative drift"
                value={cfgdrums}
                min={CFG_MIN}
                max={CFG_MAX}
                step={0.1}
                onChange={v => onParamChange(ParamIndex.CfgDrums, v)}
                labelFontSize={labelFontSize}
                size={knobSize}
              />
            </div>
          )}
        </div>
      </div>

      {hasToggles && (
        <div className={styles.togglesContainer}>
          {/* Left column */}
          <div className={styles.toggleColumn}>
            {leftToggles.map(t => (
              <MagentaToggle
                key={t.label}
                label={t.label}
                checked={t.checked}
                onChange={v => {
                  onParamChange(t.addr, v ? t.onValue : t.offValue);
                }}
                tooltip={t.tooltip}
                labelFontSize={labelFontSize}
              />
            ))}
          </div>
          {/* Right column */}
          {rightToggles.length > 0 && (
            <div className={styles.toggleColumn}>
              {rightToggles.map(t => (
                <MagentaToggle
                  key={t.label}
                  label={t.label}
                  checked={t.checked}
                  onChange={v => {
                    onParamChange(t.addr, v ? t.onValue : t.offValue);
                  }}
                  tooltip={t.tooltip}
                  labelFontSize={labelFontSize}
                />
              ))}
            </div>
          )}
        </div>
      )}

      {/* Restore Defaults Button */}
      <div className={styles.resetContainer}>
        <Button onClick={onResetDefaults} className={styles.resetButton}>
          Restore Defaults
        </Button>
      </div>
    </div>
  );
}

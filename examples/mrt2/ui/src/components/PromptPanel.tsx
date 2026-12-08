import type {ReactNode} from 'react';
import {ALL_COLORS} from '@magenta-rt/common';
import {MagentaSlider} from './MagentaSlider';
import {PromptSurfaceView, type PromptSurfaceState} from './PromptSurfaceView';
import {PromptRow} from './PromptRow';
import {PromptInput} from './PromptInput';
import styles from './PromptPanel.module.css';

export type {PromptSurfaceState};

interface PromptPanelProps {
  mixMode: 'list' | 'surface';
  onMixModeChange: (mode: 'list' | 'surface') => void;
  headerRight?: ReactNode;
  prompts: Array<{
    text: string;
    colorIndex: number;
    weight: number;
    isAudio?: boolean;
  }>;
  surfaceState?: PromptSurfaceState;
  onSurfaceStateChange?: (state: PromptSurfaceState) => void;
  onSurfaceWeightsChange: (weights: number[]) => void;
  onPromptWeightChange: (index: number, weight: number) => void;
  onPromptTextChange: (index: number, text: string) => void;
  onPromptRemove: (index: number) => void;
  onPromptUpload: (index: number) => void;
  onClearAudio: (index: number) => void;
  onAddPrompt: (text: string, pos?: {x: number; y: number}) => void;
  onDeletePrompt: (index: number) => void;
  onUploadAudioPrompt: () => void;
  cfgMusicCoCa: number;
  onPromptStrengthChange: (val: number) => void;
  isPlaying: boolean;
  loadingIndices?: Set<number>;
  statusColors?: number[];
}

export function PromptPanel({
  mixMode,
  onMixModeChange,
  headerRight,
  prompts,
  surfaceState,
  onSurfaceStateChange,
  onSurfaceWeightsChange,
  onPromptWeightChange,
  onPromptTextChange,
  onPromptRemove,
  onPromptUpload,
  onClearAudio,
  onAddPrompt,
  onDeletePrompt,
  onUploadAudioPrompt,
  cfgMusicCoCa,
  onPromptStrengthChange,
  isPlaying,
  loadingIndices,
  statusColors,
}: PromptPanelProps) {
  return (
    <div className={styles.container}>
      {/* ── Header: View Switcher (Prompts / Surface) + Header Actions ── */}
      <div className={styles.header}>
        <div className={styles.viewSwitcher}>
          <button
            onClick={() => onMixModeChange('list')}
            className={`${styles.viewTab}${mixMode === 'list' ? ` ${styles.viewTabActive}` : ''}`}
          >
            Prompts
          </button>
          <button
            onClick={() => onMixModeChange('surface')}
            className={`${styles.viewTab}${mixMode === 'surface' ? ` ${styles.viewTabActive}` : ''}`}
          >
            Surface
          </button>
        </div>

        {headerRight && (
          <div className={styles.headerRightWrapper}>{headerRight}</div>
        )}
      </div>

      {/* ── Surface / List area ── */}
      <div className={styles.contentArea}>
        <div
          className={styles.scrollContainer}
          style={{overflow: mixMode === 'list' ? 'auto' : 'hidden'}}
        >
          <div style={{height: mixMode === 'surface' ? '100%' : 'auto'}}>
            <PromptSurfaceView
              prompts={prompts}
              surfaceState={surfaceState}
              onSurfaceStateChange={onSurfaceStateChange}
              onWeightsChange={onSurfaceWeightsChange}
              onAddPrompt={onAddPrompt}
              onDeletePrompt={onDeletePrompt}
              onPromptTextChange={onPromptTextChange}
              isPlaying={isPlaying}
              visible={mixMode === 'surface'}
              loadingIndices={loadingIndices}
              statusColors={statusColors}
            />

            <div
              className={styles.listContainer}
              style={{display: mixMode === 'list' ? 'flex' : 'none'}}
            >
              {prompts.map((p, idx) => (
                <PromptRow
                  key={idx}
                  text={p.text}
                  color={ALL_COLORS[p.colorIndex % ALL_COLORS.length]}
                  weight={p.weight}
                  isEmpty={!p.text && !p.isAudio}
                  isAudio={p.isAudio}
                  loading={
                    statusColors?.[idx] === 1 || loadingIndices?.has(idx)
                  }
                  onTextChange={newText => onPromptTextChange(idx, newText)}
                  onWeightChange={newWeight =>
                    onPromptWeightChange(idx, newWeight)
                  }
                  onRemove={() => onPromptRemove(idx)}
                  onUpload={() => onPromptUpload(idx)}
                  onClearAudio={() => onClearAudio(idx)}
                />
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* ── Prompt Strength slider ── */}
      <div className={styles.sliderWrapper}>
        <MagentaSlider
          label="Prompt Strength"
          tooltip="Controls how strongly the model follows your style prompts. Higher values stick closely to the prompt but may reduce audio quality, while lower values prioritize musicality over strict accuracy."
          value={cfgMusicCoCa}
          min={0}
          max={5}
          step={0.1}
          onChange={onPromptStrengthChange}
        />
      </div>

      {/* ── Prompt input bar ── */}
      <PromptInput
        promptCount={prompts.length}
        onAddPrompt={text => onAddPrompt(text)}
        onUploadAudioPrompt={onUploadAudioPrompt}
      />
    </div>
  );
}

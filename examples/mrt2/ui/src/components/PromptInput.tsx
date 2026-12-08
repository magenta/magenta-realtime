import {useState, useRef} from 'react';
import IconButton from '@mui/material/IconButton';
import Tooltip from '@mui/material/Tooltip';
import {ALL_SUGGESTIONS} from '@magenta-rt/common';
import styles from './PromptInput.module.css';

const MAX_PROMPTS = 6;

function shuffle<T>(arr: T[]): T[] {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

const SHUFFLED_SUGGESTIONS = shuffle([...ALL_SUGGESTIONS]);

interface PromptInputProps {
  promptCount: number;
  onAddPrompt: (text: string) => void;
  onUploadAudioPrompt: () => void;
}

export function PromptInput({
  promptCount,
  onAddPrompt,
  onUploadAudioPrompt,
}: PromptInputProps) {
  const [text, setText] = useState('');
  const deckIndexRef = useRef(2);
  const atMax = promptCount >= MAX_PROMPTS;

  const handleRandom = () => {
    if (deckIndexRef.current >= SHUFFLED_SUGGESTIONS.length) {
      deckIndexRef.current = 0;
    }
    setText(SHUFFLED_SUGGESTIONS[deckIndexRef.current++]);
  };

  const handleAdd = () => {
    const trimmed = text.trim();
    if (trimmed && !atMax) {
      onAddPrompt(trimmed);
      setText('');
    }
  };

  return (
    <div
      className={styles.bottomBar}
      style={{
        opacity: atMax ? 0.45 : 1,
        pointerEvents: atMax ? 'none' : 'auto',
      }}
    >
      <div className={styles.inputWrapper}>
        <input
          type="text"
          placeholder={
            atMax
              ? `${MAX_PROMPTS} prompts maximum`
              : 'Type a prompt or upload a sample'
          }
          value={atMax ? '' : text}
          disabled={atMax}
          onChange={e => setText(e.target.value)}
          onKeyDown={e => {
            if (e.key === 'Enter') handleAdd();
          }}
          className={styles.input}
        />
        <div className={styles.inputActions}>
          <Tooltip title="Random prompt" arrow placement="top">
            <IconButton
              onClick={handleRandom}
              disabled={atMax}
              className={styles.actionIconBtn}
            >
              <span
                className="material-symbols-outlined"
                style={{fontSize: '18px'}}
              >
                casino
              </span>
            </IconButton>
          </Tooltip>
          <Tooltip title="Upload audio prompt" arrow placement="top">
            <IconButton
              onClick={onUploadAudioPrompt}
              disabled={atMax}
              className={`${styles.actionIconBtn} ${styles.uploadBtn}`}
            >
              <span
                className="material-symbols-outlined"
                style={{fontSize: '18px'}}
              >
                upload
              </span>
            </IconButton>
          </Tooltip>
        </div>
      </div>

      <IconButton
        onClick={handleAdd}
        disabled={atMax || !text.trim()}
        className={styles.addBtn}
        title="Add prompt"
      >
        <span className="material-icons" style={{fontSize: '18px'}}>
          add
        </span>
      </IconButton>
    </div>
  );
}

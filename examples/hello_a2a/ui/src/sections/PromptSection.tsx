import {ArrowUpward, FileUploadOutlined} from '@mui/icons-material';
import {useState} from 'react';
import {ParamToggle} from '../components/ParamControls';
import {A2aParamIndex, postA2aMessage} from '../ipc';
import {type A2aState} from '../hooks/useA2aState';
import styles from './PromptSection.module.css';

const ENCODER_STATUS = ['idle', 'encoding', 'ready'];

type Mode = 'text' | 'upload';

const MODES: {mode: Mode; label: string}[] = [
  {mode: 'text', label: 'Text'},
  {mode: 'upload', label: 'Audio'},
];

/**
 * Text or audio prompt entry. The tabs only switch which field shows. Typed
 * text becomes the prompt when sent, and the field empties once it is; an
 * uploaded file becomes the prompt as soon as it's picked. The current prompt
 * shows above, not here.
 */
export function PromptSection() {
  const [mode, setMode] = useState<Mode>('text');
  const [text, setText] = useState('');

  const sendText = () => {
    if (!text.trim()) return;
    postA2aMessage({type: 'textPrompt', value: text});
    setText('');
  };

  return (
    <section className={styles.section}>
      <form
        className={styles.box}
        onSubmit={e => {
          e.preventDefault();
          if (mode === 'text') sendText();
        }}
      >
        <div className={styles.modes}>
          {MODES.map(m => (
            <button
              key={m.mode}
              type="button"
              className="textButton tab"
              aria-pressed={m.mode === mode}
              onClick={() => setMode(m.mode)}
            >
              {m.label}
            </button>
          ))}
        </div>
        {mode === 'text' ? (
          <div className={styles.row}>
            <input
              className={`${styles.name} ${styles.input}`}
              placeholder="Enter a style prompt"
              autoComplete="off"
              autoCorrect="off"
              autoCapitalize="off"
              spellCheck={false}
              value={text}
              onChange={e => setText(e.target.value)}
              onKeyDown={e => {
                if (e.key === 'Escape') setText('');
              }}
            />
            <button
              type="submit"
              className={`${styles.send} ${text.trim() ? '' : styles.hidden}`}
              aria-label="Send text prompt"
              // Keeps focus in the text field, so typing can carry on after sending.
              onMouseDown={e => e.preventDefault()}
            >
              <ArrowUpward />
            </button>
          </div>
        ) : (
          <button
            type="button"
            className={`${styles.row} ${styles.upload}`}
            onClick={() => postA2aMessage({type: 'loadAudioPrompt'})}
          >
            <FileUploadOutlined />
            <span className={styles.name}>Upload an audio prompt</span>
          </button>
        )}
      </form>
    </section>
  );
}

export function PromptDevSection({state}: {state: A2aState}) {
  const p = state.params;
  return (
    <fieldset className={styles.dev}>
      <legend>Style prompt</legend>
      <ParamToggle
        label="Use MusicCoCa mapper"
        index={A2aParamIndex.UseMusicCoCaMapper}
        value={p[A2aParamIndex.UseMusicCoCaMapper]}
      />
      <dl>
        <dt>Encoder status</dt>
        <dd>
          {ENCODER_STATUS[state.encoderStatus ?? 0] ?? state.encoderStatus}
        </dd>
        <dt>MusicCoCa tokens</dt>
        <dd>{state.mulanTokens?.join(' ') ?? '—'}</dd>
        <dt>Model tokens</dt>
        <dd>{state.mulanModelTokens?.join(' ') ?? '—'}</dd>
      </dl>
    </fieldset>
  );
}

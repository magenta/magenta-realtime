import {useRef, useEffect} from 'react';
import {IconButton, CircularProgress, TextField, Tooltip} from '@mui/material';
import {ArrowBack, ArrowForward, Close, UploadFile} from '@mui/icons-material';
import styles from './PromptBox.module.css';

interface PromptBoxProps {
  promptText: string;
  activeColor: string;
  isAudioPrompt: boolean;
  isProgressActive: boolean;
  onPromptChange: (value: string) => void;
  onPromptSubmit: (value: string) => void;
  onRockerLeft: () => void;
  onRockerRight: () => void;
  onClearAudioPrompt: () => void;
  onLoadAudioPrompt: () => void;
}

export function PromptBox({
  promptText,
  activeColor,
  isAudioPrompt,
  isProgressActive,
  onPromptChange,
  onPromptSubmit,
  onRockerLeft,
  onRockerRight,
  onClearAudioPrompt,
  onLoadAudioPrompt,
}: PromptBoxProps) {
  const promptBoxRef = useRef<HTMLDivElement>(null);
  const promptInputRef = useRef<HTMLInputElement>(null);

  // Blur prompt text input when clicking outside of it
  useEffect(() => {
    const handleGlobalMouseDown = (e: MouseEvent) => {
      if (
        promptInputRef.current &&
        document.activeElement === promptInputRef.current &&
        promptBoxRef.current &&
        !promptBoxRef.current.contains(e.target as Node)
      ) {
        promptInputRef.current.blur();
      }
    };
    window.addEventListener('mousedown', handleGlobalMouseDown);
    return () => {
      window.removeEventListener('mousedown', handleGlobalMouseDown);
    };
  }, []);

  return (
    <div className={styles.column}>
      {/* Rocker Left — semicircle, vertically centered */}
      <IconButton
        variant="jam"
        onClick={onRockerLeft}
        className={styles.rockerLeft}
        title="Previous preset"
      >
        <ArrowBack className={styles.rockerLeftIcon} />
      </IconButton>

      {/* Prompt Box */}
      <div
        ref={promptBoxRef}
        className={`${styles.promptBox} ${isAudioPrompt ? styles.audio : ''}`}
        onClick={e => {
          if (
            e.target instanceof Element &&
            e.target.closest(`.${styles.uploadBtnContainer}`)
          ) {
            return;
          }
          if (promptInputRef.current) {
            promptInputRef.current.focus();
          }
        }}
      >
        {/* Loading Spinner */}
        {isProgressActive && (
          <CircularProgress size={16} className={styles.loadingSpinner} />
        )}

        <TextField
          value={promptText}
          onChange={e => onPromptChange(e.target.value)}
          onKeyDown={e => {
            if (e.key === 'Enter') {
              e.preventDefault();
              onPromptSubmit(promptText);
              promptInputRef.current?.blur();
            }
          }}
          onBlur={() => {
            onPromptSubmit(promptText);
          }}
          placeholder="Type a prompt or upload an audio file."
          disabled={isAudioPrompt}
          variant="standard"
          fullWidth
          multiline
          maxRows={6}
          inputRef={promptInputRef}
          inputProps={{
            autoComplete: 'off',
            autoCorrect: 'off',
            autoCapitalize: 'off',
            spellCheck: 'false',
          }}
          InputProps={{
            disableUnderline: true,
            sx: {
              textWrap: 'pretty',
              color: activeColor,
              fontSize: '36px',
              fontWeight: 400,
              fontFamily: "'Google Sans', system-ui, sans-serif",
              lineHeight: 1.25,
              caretColor: activeColor,
              '&::placeholder': {
                color: 'rgba(255, 255, 255, 0.25)',
                opacity: 1,
              },
            },
          }}
          sx={{
            flex: '1 1 auto',
            display: 'flex',
            flexDirection: 'column',
            justifyContent: 'center',
            '& .MuiInputBase-input': {
              padding: '0',
            },
            '& .MuiInputBase-input.Mui-disabled': {
              WebkitTextFillColor: activeColor,
            },
            '& .MuiInputBase-root': {
              alignItems: 'center',
              flex: '1 1 auto',
              display: 'flex',
            },
          }}
        />

        <div className={styles.uploadBtnContainer}>
          {isAudioPrompt ? (
            <IconButton
              variant="jam"
              onClick={onClearAudioPrompt}
              className={styles.uploadIconButton}
              title="Remove audio file"
            >
              <Close className={styles.uploadIcon} />
            </IconButton>
          ) : (
            <Tooltip title="Upload audio prompt" placement="top">
              <IconButton
                variant="jam"
                onClick={onLoadAudioPrompt}
                className={styles.uploadIconButton}
                title="Choose audio file"
              >
                <UploadFile className={styles.uploadIcon} />
              </IconButton>
            </Tooltip>
          )}
        </div>
      </div>

      {/* Rocker Right — semicircle, vertically centered */}
      <IconButton
        variant="jam"
        onClick={onRockerRight}
        className={styles.rockerRight}
        title="Next preset"
      >
        <ArrowForward className={styles.rockerRightIcon} />
      </IconButton>
    </div>
  );
}

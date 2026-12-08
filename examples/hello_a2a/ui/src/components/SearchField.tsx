import {Close, Search} from '@mui/icons-material';
import {useRef, useState} from 'react';
import styles from './SearchField.module.css';

/**
 * A search button that opens into a text field. It stays open while focused
 * or holding text; Esc or the clear button empties and closes it.
 */
export function SearchField({
  value,
  onChange,
  label,
  className = '',
}: {
  value: string;
  onChange: (value: string) => void;
  label: string;
  className?: string;
}) {
  const [focused, setFocused] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const open = focused || value.trim() !== '';
  const clear = () => {
    onChange('');
    setFocused(false);
    inputRef.current?.blur();
  };

  return (
    <div className={`${styles.root} ${open ? styles.open : ''} ${className}`}>
      <button
        type="button"
        className={`${styles.button} ${styles.openButton}`}
        aria-label={label}
        // Pressing it would otherwise blur an empty open field, closing it
        // just before the click reopens it.
        onMouseDown={e => e.preventDefault()}
        onClick={() => inputRef.current?.focus()}
      >
        <Search sx={{fontSize: 16}} />
      </button>
      <div className={styles.field}>
        <input
          ref={inputRef}
          value={value}
          placeholder="Search"
          aria-label={label}
          spellCheck={false}
          tabIndex={open ? 0 : -1}
          onChange={e => onChange(e.target.value)}
          onFocus={() => setFocused(true)}
          onBlur={() => setFocused(false)}
          onKeyDown={e => {
            if (e.key === 'Escape') clear();
          }}
        />
        {value !== '' && (
          <button
            type="button"
            className={`${styles.button} ${styles.clearButton}`}
            aria-label="Clear search"
            // Pressing it would otherwise blur the field first, which closes
            // it when it holds only spaces, removing this button before the
            // click lands.
            onMouseDown={e => e.preventDefault()}
            onClick={clear}
          >
            <Close sx={{fontSize: 16}} />
          </button>
        )}
      </div>
    </div>
  );
}

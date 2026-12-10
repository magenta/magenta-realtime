import IconButton from '@mui/material/IconButton';
import Tooltip from '@mui/material/Tooltip';
import {InfoOutlined} from '@mui/icons-material';
import styles from './MemoryBanks.module.css';

interface MemoryBanksProps {
  bankStatus: boolean[];
  lastRestoredBank: string | null;
  remotePressedBank: string | null;
  customPrefillLoaded: boolean;
  onSaveBank: (index: number) => void;
  onLoadBank: (index: number) => void;
  onResetToFactory: () => void;
  onAudioPrefillUpload: () => void;
  onAudioPrefillLoad: () => void;
  onSilentPrefill: () => void;
}

export function MemoryBanks({
  bankStatus,
  lastRestoredBank,
  remotePressedBank,
  customPrefillLoaded,
  onSaveBank,
  onLoadBank,
  onResetToFactory,
  onAudioPrefillUpload,
  onAudioPrefillLoad,
  onSilentPrefill,
}: MemoryBanksProps) {
  return (
    <div className={styles.container}>
      {/* Header — fieldset-legend style, out of flow */}
      <div className={styles.header}>
        <span className={styles.headerTitle}>Memory Banks</span>
        <Tooltip
          title="Snapshots to save and restore the model's audio context (up to the last 20s of music). You can save the current context and restore it at will."
          arrow
          placement="top"
        >
          <InfoOutlined className={styles.headerInfoIcon} />
        </Tooltip>
      </div>

      {/* Banks grid */}
      <div className={styles.banksGrid}>
        {/* Column 1: User Banks */}
        <div className={styles.bankColumn}>
          {[0, 1, 2].map(i => {
            const filled = bankStatus[i];
            return (
              <div
                key={i}
                className={`${styles.bankCellWrapper}${remotePressedBank === `bank${i}` ? ` ${styles.bankPressed}` : ''}`}
              >
                <div
                  className={`${styles.bankCell}${lastRestoredBank === `bank${i}` ? ` ${styles.active}` : ''}`}
                >
                  {/* Left/Center: Label */}
                  <div className={styles.bankCellLabel}>
                    <span
                      className={`${styles.bankCellDot}${filled ? ` ${styles.filled}` : ''}`}
                    />
                    Bank {i + 1}
                  </div>

                  {/* Right: Actions */}
                  <div className={styles.bankCellActions}>
                    <IconButton onClick={() => onSaveBank(i)} variant="ghost">
                      <span
                        className={`material-symbols-outlined ${styles.actionIcon}`}
                      >
                        save
                      </span>
                    </IconButton>
                    <IconButton
                      onClick={() => onLoadBank(i)}
                      disabled={!filled}
                      variant="ghost"
                    >
                      <span
                        className={`material-symbols-outlined ${styles.actionIcon}`}
                      >
                        replay
                      </span>
                    </IconButton>
                  </div>
                </div>
              </div>
            );
          })}
        </div>

        {/* Column 2: Factory, Silence, Custom */}
        <div className={styles.bankColumn}>
          {/* Factory row */}
          <div
            className={`${styles.bankCellWrapper}${remotePressedBank === 'factory' ? ` ${styles.bankPressed}` : ''}`}
          >
            <div
              className={`${styles.bankCell}${lastRestoredBank === 'factory' ? ` ${styles.active}` : ''}`}
            >
              <div className={styles.bankCellLabel}>
                <Tooltip
                  title="Reset audio context to the model's initial state"
                  arrow
                  placement="top"
                >
                  <InfoOutlined className={styles.bankInfoIcon} />
                </Tooltip>
                Empty
              </div>

              <div className={styles.bankCellActions}>
                <IconButton onClick={onResetToFactory} variant="ghost">
                  <span
                    className={`material-symbols-outlined ${styles.actionIcon}`}
                  >
                    replay
                  </span>
                </IconButton>
              </div>
            </div>
          </div>

          {/* Custom bank row */}
          <div
            className={`${styles.bankCellWrapper}${remotePressedBank === 'custom' ? ` ${styles.bankPressed}` : ''}`}
          >
            <div
              className={`${styles.bankCell}${lastRestoredBank === 'custom' ? ` ${styles.active}` : ''}`}
            >
              <div className={styles.bankCellLabel}>
                <Tooltip
                  title="Fill the model's audio context with an audio file"
                  arrow
                  placement="top"
                >
                  <InfoOutlined className={styles.bankInfoIcon} />
                </Tooltip>
                Custom
                <span
                  className={`${styles.bankCellDot}${customPrefillLoaded ? ` ${styles.filled}` : ''}`}
                  style={{marginLeft: '8px', marginRight: 0}}
                />
              </div>

              <div className={styles.bankCellActions}>
                <IconButton onClick={onAudioPrefillUpload} variant="ghost">
                  <span
                    className={`material-symbols-outlined ${styles.actionIcon}`}
                  >
                    upload_file
                  </span>
                </IconButton>
                <IconButton
                  onClick={onAudioPrefillLoad}
                  disabled={!customPrefillLoaded}
                  variant="ghost"
                >
                  <span
                    className={`material-symbols-outlined ${styles.actionIcon}`}
                  >
                    replay
                  </span>
                </IconButton>
              </div>
            </div>
          </div>

          {/* Silence row */}
          <div
            className={`${styles.bankCellWrapper}${remotePressedBank === 'silence' ? ` ${styles.bankPressed}` : ''}`}
            style={{visibility: 'hidden'}}
          >
            <div
              className={`${styles.bankCell}${lastRestoredBank === 'silence' ? ` ${styles.active}` : ''}`}
            >
              <div className={styles.bankCellLabel}>
                <Tooltip
                  title="Fill the model's audio context with silence"
                  arrow
                  placement="top"
                >
                  <InfoOutlined className={styles.bankInfoIcon} />
                </Tooltip>
                Silence
              </div>

              <div className={styles.bankCellActions}>
                <IconButton onClick={onSilentPrefill} variant="ghost">
                  <span
                    className={`material-symbols-outlined ${styles.actionIcon}`}
                  >
                    replay
                  </span>
                </IconButton>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

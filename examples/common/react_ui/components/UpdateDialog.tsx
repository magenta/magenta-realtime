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

import {useEffect, useId, useState} from 'react';
import {postToNative, type AppUpdate} from '../bridge/ipc';
import styles from './UpdateDialog.module.css';

export interface UpdateDialogProps {
  update?: AppUpdate;
  /** Defers the dialog, e.g. while onboarding covers the window. */
  hidden?: boolean;
}

export function UpdateDialog({update, hidden}: UpdateDialogProps) {
  const [dismissed, setDismissed] = useState(false);
  const titleId = useId();
  const shownVersion = update && !hidden && !dismissed ? update.version : null;
  // examples/scripts/test-update-check.sh waits for this line.
  useEffect(() => {
    if (shownVersion) {
      postToNative({type: 'log', value: `UpdateDialog shown: ${shownVersion}`});
    }
  }, [shownVersion]);
  if (!update || hidden || dismissed) return null;

  const download = () => {
    postToNative({type: 'openUpdateDownload'});
    setDismissed(true);
  };
  const skip = () => {
    postToNative({type: 'skipUpdate'});
    setDismissed(true);
  };

  return (
    <div className={styles.backdrop}>
      <div
        className={styles.panel}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
      >
        <h2 id={titleId} className={styles.title}>
          Update available
        </h2>
        <p className={styles.subtitle}>Here’s what’s changed</p>
        <div className={styles.releases}>
          {update.releases.map(release => (
            <section key={release.version} className={styles.release}>
              <h3 className={styles.version}>{release.version}</h3>
              <ul className={styles.notes}>
                {release.notes.map((note, i) => (
                  <li key={i}>{note}</li>
                ))}
              </ul>
            </section>
          ))}
        </div>
        <div className={styles.actions}>
          <button type="button" className={styles.download} onClick={download}>
            Download update
          </button>
          <button type="button" className={styles.skip} onClick={skip}>
            Skip
          </button>
        </div>
      </div>
    </div>
  );
}

import {ResourceOnboardingModal} from '@magenta-rt/common';
import {useEffect} from 'react';
import type {A2aState} from '../hooks/useA2aState';
import {postA2aMessage} from '../ipc';

/** The shared download modal, shown while resources are missing. */
export function Onboarding({state}: {state: A2aState}) {
  useEffect(() => {
    postA2aMessage({type: 'listRemoteModels'});
  }, []);
  return (
    <ResourceOnboardingModal
      progress={state.resourcesProgress ?? null}
      remoteModels={state.remoteModels ?? []}
      modelDescriptions={state.modelDescriptions}
      downloadPath={state.downloadPath ?? ''}
      isFetchingModels={!state.remoteModels && !state.remoteModelsError}
      onStartDownload={modelName =>
        postA2aMessage({type: 'initResources', modelName})
      }
      onSelectFolder={() => postA2aMessage({type: 'selectDownloadFolder'})}
    />
  );
}

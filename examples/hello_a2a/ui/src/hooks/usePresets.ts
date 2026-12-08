import {useEffect, useState} from 'react';
import {type PresetGroup, postA2aMessage} from '../ipc';
import {onNativeEvent, sendUiPref, type A2aState} from './useA2aState';
import {
  defaultName,
  deletePreset,
  renamePreset,
  uniqueName,
} from '../userPresets';

const USER_GROUP_LABEL = 'Custom';

/** The tab label: built-in groups are named in `presets.json`. */
function groupLabel(group: PresetGroup) {
  return group.user ? USER_GROUP_LABEL : group.name;
}

/**
 * Preset browsing, saving, renaming and deleting, so views only render. A
 * saved preset opens in the user group with its title being renamed.
 */
export function usePresets(state: A2aState) {
  const groups = state.promptPresets ?? [];
  const userPresets = groups.find(g => g.user)?.presets ?? [];
  const [picked, setCategory] = useState<string>();
  const group = groups.find(g => groupLabel(g) === picked) ?? groups[0];

  const [renamingId, setRenamingId] = useState<string>();
  useEffect(
    () =>
      onNativeEvent('presetSaved', id => {
        setCategory(USER_GROUP_LABEL);
        setRenamingId(id);
      }),
    [],
  );

  const current = state.currentPrompt;
  const saveable = !!state.presetSaveable;

  const save = () => {
    if (!current) return;
    const title = uniqueName(
      defaultName(current),
      userPresets.map(pr => pr.title),
    );
    postA2aMessage({type: 'savePreset', title});
  };
  const rename = (id: string, typed: string) => {
    setRenamingId(undefined);
    const title = renamePreset(userPresets, id, typed).find(
      pr => pr.id === id,
    )?.title;
    if (title) postA2aMessage({type: 'renamePreset', id, title});
  };
  const remove = (id: string) => {
    const {mappings} = deletePreset(
      userPresets,
      state.uiPrefs?.midiMappings ?? {},
      id,
    );
    sendUiPref('midiMappings', mappings);
    postA2aMessage({type: 'deletePreset', id});
  };

  return {
    categories: groups.map(groupLabel),
    category: group && groupLabel(group),
    setCategory,
    shown: group?.presets ?? [],
    /** The shown group is the user's saved presets. */
    isUserGroup: group?.user ?? false,
    activeId: current?.kind === 'preset' ? current.id : undefined,
    saveable,
    save,
    renamingId,
    startRename: setRenamingId,
    cancelRename: () => setRenamingId(undefined),
    rename,
    remove,
  };
}

export type Presets = ReturnType<typeof usePresets>;

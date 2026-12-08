import type {CurrentPrompt, MidiMapping} from './ipc';
import {presetTargetId} from './midi/midiTargets';

/** The name a new preset starts with, before the user renames it. */
export function defaultName(prompt: CurrentPrompt) {
  const name = prompt.name.trim();
  return prompt.kind === 'preset' ? `${name} copy` : name;
}

/**
 * Numbers a taken name like Finder does ("X", "X 2", "X 3"). Case-insensitive,
 * like macOS filenames.
 */
export function uniqueName(name: string, taken: readonly string[]) {
  const base = name.trim() || 'Untitled';
  const used = new Set(taken.map(t => t.toLowerCase()));
  let candidate = base;
  for (let n = 2; used.has(candidate.toLowerCase()); n++) {
    candidate = `${base} ${n}`;
  }
  return candidate;
}

export interface UserPreset {
  id: string;
  title: string;
}

/** Changes only the title, so MIDI mappings keyed by ID keep working. */
export function renamePreset<T extends UserPreset>(
  presets: readonly T[],
  id: string,
  title: string,
): T[] {
  const others = presets.filter(p => p.id !== id).map(p => p.title);
  return presets.map(p =>
    p.id === id ? {...p, title: uniqueName(title, others)} : p,
  );
}

export function deletePreset<T extends UserPreset>(
  presets: readonly T[],
  mappings: Readonly<Record<string, MidiMapping>>,
  id: string,
) {
  const rest = {...mappings};
  delete rest[presetTargetId(id)];
  return {presets: presets.filter(p => p.id !== id), mappings: rest};
}

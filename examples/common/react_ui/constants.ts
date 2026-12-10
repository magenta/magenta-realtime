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

declare const __APP_VERSION__: string;
declare const __COMMIT_HASH__: string;

/** Matches the version line in each app's About window. */
export const VERSION_STRING = `Version ${__APP_VERSION__} (${__COMMIT_HASH__})`;

/**
 * Native engine parameter indices matching the C++ / AU parameter tree.
 */
export const ParamIndex = {
  Temperature: 0,
  TopK: 1,
  CfgMusicCoCa: 3,
  CfgNotes: 4,
  Volume: 5,
  Mute: 6,
  UnmaskWidth: 7,
  BufferSize: 8,
  LatencyComp: 9,
  Weight0: 10,
  Weight1: 11,
  Weight2: 12,
  Weight3: 13,
  Weight4: 14,
  Weight5: 15,
  ResetState: 31,
  Bypass: 32,
  Drumless: 39,
  MidiGate: 45,
  OnsetMode: 46,
  SeedRotation: 47,
  CfgDrums: 48,
} as const;

export type ParamIndex = (typeof ParamIndex)[keyof typeof ParamIndex];

export const PARAM_INDEX = ParamIndex;

/**
 * Shared default parameter values for all example apps (MRT2, Jam, Collider).
 *
 * All values are native engine values — no display↔native remapping.
 * CFG params (notes, style/musiccoca, drums) range from 0 to 5.
 */

// ─── Default values (native engine units) ────────────────────────────────────

export const DEFAULT_TEMPERATURE = 1.1;
export const DEFAULT_TOPK = 50;

/** Style / Prompt Strength (0–5 range). */
export const DEFAULT_CFG_MUSICCOCA = 1.6;

/** Note Strength (0–5 range). */
export const DEFAULT_CFG_NOTES = 2.4;

export const DEFAULT_CFG_DRUMS = 4.0;
export const DEFAULT_UNMASK_WIDTH = 0;
export const DEFAULT_BUFFER_SIZE = 0;
export const DEFAULT_VOLUME = 0.0;

// ─── Per-app overrides ───────────────────────────────────────────────────────

/** Collider uses cfgnotes = 0.0. */
export const COLLIDER_CFG_NOTES = 0.0;

/** Collider style */
export const COLLIDER_CFG_MUSICCOCA = 5.0;

/** Collider default buffer size (value 2 maps to 8192 samples). */
export const COLLIDER_DEFAULT_BUFFER_SIZE = 2;

// ─── Model display labels ────────────────────────────────────────────────────

/**
 * Optional suffixes shown next to model names in the UI. Their order is also
 * the order models are listed in (see sortModels); unlisted models follow in
 * the order native sent them.
 * Keys are folder names (without .mlxfn extension).
 */
export const MODEL_LABELS: Record<string, string> = {
  mrt2_base: '(M4 Pro / M2 Max or higher)',
};

const modelKey = (name: string) =>
  name.endsWith('.mlxfn') ? name.replace('.mlxfn', '') : name;

/** Strip .mlxfn extension for consistent model name lookup. */
export const getModelSuffix = (
  name: string,
  modelDescriptions?: Record<string, string>,
): string | undefined => {
  const key = modelKey(name);
  return modelDescriptions?.[key] ?? MODEL_LABELS[key];
};

/**
 * Models with a label/description first, then the rest. Within each group the
 * order native sent is kept: local models alphabetical, remote newest first.
 */
export const sortModels = (
  names: string[],
  modelDescriptions?: Record<string, string>,
): string[] => {
  const order = Object.keys(MODEL_LABELS);
  const rank = (name: string) => {
    const key = modelKey(name);
    const i = order.indexOf(key);
    if (i >= 0) return i;
    if (modelDescriptions?.[key]) return order.length;
    return order.length + 1;
  };
  return [...names].sort((a, b) => rank(a) - rank(b));
};

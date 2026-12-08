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

import type {
  CoreNativeMessage,
  CoreNativeState,
  PromptHistoryItem,
  PromptSurfaceState,
} from '@magenta-rt/common';
import {postToNative} from '@magenta-rt/common';

export type ColliderMessage =
  | CoreNativeMessage
  | {type: 'savePromptHistory'; history: PromptHistoryItem[]; index?: number}
  | {type: 'savePaletteIndex'; value: number}
  | {type: 'promptSurfaceState'; value: PromptSurfaceState};

export interface ColliderNativeState extends CoreNativeState {
  audioLevel?: number;
  prompt_surface?: PromptSurfaceState | null;
}

export function postColliderMessage(msg: ColliderMessage): void {
  postToNative<ColliderMessage>(msg);
}

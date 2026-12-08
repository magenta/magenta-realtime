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
  PromptSurfaceState,
} from '@magenta-rt/common';
import {postToNative} from '@magenta-rt/common';

export type MRT2Message =
  | CoreNativeMessage
  | {type: 'promptSurfaceState'; value: PromptSurfaceState}
  | {type: 'loadPCAFile'}
  | {type: 'setMusicCoCaModel'; value: string}
  | {type: 'saveBank'; index: number}
  | {type: 'loadBank'; index: number}
  | {type: 'checkBanks'};

export interface MRT2NativeState extends CoreNativeState {
  weightAutomation?: Record<string, number>;
  waveform?: number[];
  bankStatus?: boolean[];
  activeBank?: number;
  audioPrefillStatus?: string;
  prompt_surface?: PromptSurfaceState | null;
  [key: `bank${number}`]: boolean | undefined;
}

export function postMRT2Message(msg: MRT2Message): void {
  postToNative<MRT2Message>(msg);
}

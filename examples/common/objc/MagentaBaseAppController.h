// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once
#import "MagentaWebHostController.h"
#import "MagentaSettings.h"
#include <magentart/realtime_runner.h>

/// Web host controller for apps driven by `magentart::core::RealtimeRunner`:
/// adds parameter bridging, model loading, prompts, onboarding, and metrics polling.
@interface MagentaBaseAppController : MagentaWebHostController

@property (nonatomic, assign) magentart::core::RealtimeRunner* engine;

@property (nonatomic, copy) NSString* defaultPrompt;

@property (nonatomic, copy) NSString* currentModelName;
@property (nonatomic, copy) NSString* currentPromptText;
@property (nonatomic, assign) BOOL isPlaying;
@property (nonatomic, strong) NSMutableDictionary* lastParams;

// ─── UI & IPC Communication ──────────────────────────────────────────────────
@property (nonatomic, copy) NSDictionary* (^readInitialAUParamsBlock)(void);
@property (nonatomic, copy) void (^paramChangedHandler)(int address, float value);
- (void)sendPlayState:(BOOL)playing;
- (void)showReactSettings;

// ─── Engine Parameter Bridging ───────────────────────────────────────────────
- (void)applyParamToEngine:(int)address value:(float)value;
- (float)readParamFromEngine:(int)address;
- (void)restoreSavedParams;

// ─── Model Management & File Operations ──────────────────────────────────────
- (void)notifyModelLoaded:(NSString*)modelName;
- (void)loadModelAtPath:(NSString*)mlxfnPath;
/// Where the last loaded .mlxfn path is saved. Ends in the MLX export suffix
/// because older apps saved paths to exports this MLX can't load under the
/// plain `<prefix>_ModelPath` key, in the same defaults domain.
- (NSString*)modelPathKey;
/// The .mlxfn to load at launch: the last one loaded if it's still there,
/// otherwise the model last picked by name if it's downloaded, otherwise the
/// first downloaded model. Nil when no model is downloaded, or when launched
/// with --skip_model_load.
- (NSString*)startupModelPath;
- (void)handleLoadModel;
- (void)handleSelectModel:(NSString*)modelName;
- (void)handleListLocalModels;
- (void)handleDeleteModel:(NSString*)modelName;
- (void)handleLoadAudioPrompt:(int)index;
- (void)handleClearAudioPrompt:(int)index;
- (void)connectToEngine;

// ─── Subclass Customization Hooks ────────────────────────────────────────────
/// Called when connecting to engine to append app-specific initial state.
- (void)populateInitialState:(NSMutableDictionary*)state;

/// Called at 25 Hz to append app-specific metrics / visualization data to stateUpdate.
- (void)collectMetricsState:(NSMutableDictionary*)stateUpdate;

/// Hook called immediately after a model finishes loading successfully.
- (void)didLoadModelSuccessfully:(NSString*)mlxfnPath;

/// Transform a prompt text before sending to the engine (e.g., Jam prepending SOLO or silence).
- (NSString*)transformPromptText:(NSString*)text;

/// Hook called whenever prompts and weights are updated from the UI.
- (void)didUpdatePrompts:(NSArray*)prompts;

@end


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

#import <AppKit/AppKit.h>
#import "MagentaModelDownloader.h"

/// The UI's onboarding and model-folder messages, shared by every app that
/// shows `ResourceOnboardingModal`. Callbacks run on the main queue.
@interface MagentaOnboarding : NSObject

- (instancetype)initWithApp:(MagentaDownloaderApp)app
                  sendState:(void (^)(NSDictionary *state))sendState;

/// Loads resources from a folder; returns whether they loaded. Called after
/// onboarding downloads them and when the user picks a models folder.
@property (nonatomic, copy) BOOL (^loadResources)(NSString *resourcesPath);

/// Loads a model by name from the models directory.
@property (nonatomic, copy) void (^selectModel)(NSString *modelName);

/// `resourcesMissing` and `downloadPath`, for the UI's first state.
- (NSDictionary *)initialState;

/// Handles `listLocalModels`, `listRemoteModels`, `downloadModel`,
/// `initResources` and `selectDownloadFolder`. Returns NO for anything else.
- (BOOL)handleMessage:(NSString *)type body:(NSDictionary *)body window:(NSWindow *)window;

/// The app's models in the models directory.
- (NSArray<NSString *> *)localModels;

/// Merged local + remote model descriptions (`description.json` per model).
- (NSDictionary<NSString *, NSString *> *)modelDescriptions;

- (void)sendLocalModels;

/// Runs `block` with the models directory (the user's folder, or the default),
/// holding security-scoped access for the duration.
- (void)withModelsDirectory:(void (^)(NSURL *modelsDir))block;

@end

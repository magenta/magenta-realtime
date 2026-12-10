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

#import <Foundation/Foundation.h>

/// Which app is downloading. Decides which remote models are listed and which
/// resource files are required.
typedef NS_ENUM(NSInteger, MagentaDownloaderApp) {
    MagentaDownloaderAppMidi,  // MRT2, Jam, Collider
    MagentaDownloaderAppA2a,   // Hello A2A
};

/// In a downloader error's userInfo: a Terminal command that fixes it.
extern NSString *const MagentaDownloaderCommandKey;

/// Callbacks run on the main queue.
@interface MagentaModelDownloader : NSObject

/// The app this process downloads for. Defaults to MagentaDownloaderAppMidi.
@property (class, nonatomic) MagentaDownloaderApp app;

/// Resource files the app needs, relative to the Magenta home folder.
+ (NSArray<NSString *> *)resourceFiles;

/// Name prefix of the models the app can load.
+ (NSString *)modelPrefix;

/**
 Lists available remote models.
 */
+ (void)listRemoteModelsWithCompletion:(void (^)(NSArray<NSString *> *models, NSError *error))completion;

/**
 Fetches `description.json` (if present) for each remote model in `models`.
 Returns a dictionary mapping model name -> description string.
 */
+ (void)fetchRemoteModelDescriptions:(NSArray<NSString *> *)models
                          completion:(void (^)(NSDictionary<NSString *, NSString *> *descriptions))completion;

/**
 Downloads a specified model directory structure from remote into the local models directory.
 Spawns sequential task downloads with a progress block and final completion handler.
 */
+ (void)downloadModel:(NSString *)modelName
             progress:(void (^)(double progress, NSString *status))progressBlock
           completion:(void (^)(BOOL success, NSError *error))completion;

/**
 Fetches shared base resources (musiccoca, spectrostream) to initialize the home directory layout.
 */
+ (void)initializeSharedResourcesWithProgress:(void (^)(double progress, NSString *status))progressBlock
                                   completion:(void (^)(BOOL success, NSError *error))completion;

/**
 Validates if the base shared resources are fully initialized and present locally.
 */
+ (BOOL)areSharedResourcesValid;

@end

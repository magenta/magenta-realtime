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

#import "MagentaOnboarding.h"
#import "MagentaModelManager.h"
#include "magenta_paths.h"

@implementation MagentaOnboarding {
    void (^_sendState)(NSDictionary *state);
    NSMutableDictionary<NSString *, NSString *> *_modelDescriptions;
    NSArray<NSString *> *_remoteModels;
}

- (instancetype)initWithApp:(MagentaDownloaderApp)app
                  sendState:(void (^)(NSDictionary *state))sendState {
    if (self = [super init]) {
        MagentaModelDownloader.app = app;
        _sendState = [sendState copy];
        _modelDescriptions = [NSMutableDictionary dictionary];
    }
    return self;
}

- (NSDictionary *)initialState {
    NSString *customFolder = [[NSUserDefaults standardUserDefaults] stringForKey:@"MagentaRT_ModelFolderPath"];
    BOOL missing = ![MagentaModelDownloader areSharedResourcesValid] || [self localModels].count == 0;
    return @{
        @"resourcesMissing": @(missing),
        @"downloadPath": customFolder ?: [NSString stringWithUTF8String:magentart::paths::get_magenta_home().c_str()],
    };
}

- (BOOL)handleMessage:(NSString *)type body:(NSDictionary *)body window:(NSWindow *)window {
    if ([type isEqualToString:@"listLocalModels"]) {
        [self sendLocalModels];
    } else if ([type isEqualToString:@"listRemoteModels"]) {
        [self listRemoteModels];
    } else if ([type isEqualToString:@"modelsSeen"]) {
        NSArray *names = body[@"names"];
        if ([names isKindOfClass:[NSArray class]]) [self markModelsSeen:names];
    } else if ([type isEqualToString:@"downloadModel"]) {
        NSString *name = body[@"name"];
        if (name) [self downloadModel:name];
    } else if ([type isEqualToString:@"deleteModel"]) {
        NSString *name = body[@"name"];
        if ([name isKindOfClass:[NSString class]]) [self deleteModel:name];
    } else if ([type isEqualToString:@"initResources"]) {
        [self initResources:body[@"modelName"]];
    } else if ([type isEqualToString:@"selectDownloadFolder"]) {
        [self selectDownloadFolderWithWindow:window];
    } else if ([type isEqualToString:@"copyToClipboard"]) {
        NSString *text = body[@"text"];
        if ([text isKindOfClass:[NSString class]]) {
            [NSPasteboard.generalPasteboard clearContents];
            [NSPasteboard.generalPasteboard setString:text forType:NSPasteboardTypeString];
        }
    } else {
        return NO;
    }
    return YES;
}

// ─── Models directory ────────────────────────────────────────────────────────

- (void)withModelsDirectory:(void (^)(NSURL *modelsDir))block {
    NSData *bookmark = [[NSUserDefaults standardUserDefaults] objectForKey:@"MagentaRT_ModelFolderBookmark"];
    NSURL *modelsDir = nil;
    BOOL accessGranted = NO;

    if (bookmark) {
        BOOL stale = NO;
        modelsDir = [NSURL URLByResolvingBookmarkData:bookmark options:NSURLBookmarkResolutionWithSecurityScope relativeToURL:nil bookmarkDataIsStale:&stale error:nil];
        if (modelsDir) {
            accessGranted = [modelsDir startAccessingSecurityScopedResource];
        }
    }

    if (!modelsDir) {
        std::string defaultPath = magentart::paths::get_models_dir();
        modelsDir = [NSURL fileURLWithPath:[NSString stringWithUTF8String:defaultPath.c_str()]];
    }

    block(modelsDir);

    if (accessGranted) {
        [modelsDir stopAccessingSecurityScopedResource];
    }
}

/// Models in `modelsDir` that this app can load, by name prefix.
- (NSArray<NSString *> *)appModelsInDirectory:(NSURL *)modelsDir {
    NSPredicate *forApp = [NSPredicate predicateWithFormat:@"SELF BEGINSWITH %@", MagentaModelDownloader.modelPrefix];
    return [[MagentaModelManager listLocalModelsInDirectory:modelsDir] filteredArrayUsingPredicate:forApp];
}

- (NSArray<NSString *> *)localModels {
    __block NSArray<NSString *> *models = @[];
    [self withModelsDirectory:^(NSURL *modelsDir) {
        [[NSFileManager defaultManager] createDirectoryAtURL:modelsDir withIntermediateDirectories:YES attributes:nil error:nil];
        models = [self appModelsInDirectory:modelsDir];
        if (MagentaModelDownloader.app == MagentaDownloaderAppA2a) {
            for (NSString *name in models) {
                NSURL *descURL = [[modelsDir URLByAppendingPathComponent:name] URLByAppendingPathComponent:@"description.json"];
                NSData *data = [NSData dataWithContentsOfURL:descURL];
                if (!data) continue;
                NSDictionary *json = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
                NSString *desc = [json isKindOfClass:[NSDictionary class]] ? json[@"description"] : nil;
                if ([desc isKindOfClass:[NSString class]] && desc.length > 0) {
                    self->_modelDescriptions[name] = desc;
                }
            }
        }
    }];
    return models;
}

- (NSDictionary<NSString *, NSString *> *)modelDescriptions {
    return [_modelDescriptions copy];
}

- (void)sendLocalModels {
    NSArray<NSString *> *models = [self localModels];
    _sendState(@{
        @"localModels": models,
        @"modelDescriptions": [_modelDescriptions copy],
    });
}

- (void)deleteModel:(NSString *)name {
    if (name.length == 0 || [name containsString:@"/"] || [name hasPrefix:@"."]) return;
    [self withModelsDirectory:^(NSURL *modelsDir) {
        NSURL *modelURL = [modelsDir URLByAppendingPathComponent:name];
        NSError *error = nil;
        [[NSFileManager defaultManager] removeItemAtURL:modelURL error:&error];
        if (error) {
            NSLog(@"MagentaOnboarding: Failed to delete model %@: %@", name, error.localizedDescription);
        }
    }];
    [self sendLocalModels];
}

- (void)selectDownloadFolderWithWindow:(NSWindow *)window {
    [MagentaModelManager selectDownloadFolderWithParentWindow:window
                                                   completion:^(NSString *selectedPath, NSData *bookmarkData, NSError *error) {
        if (!selectedPath) {
            if (error) NSLog(@"MagentaOnboarding: Failed to create folder bookmark: %@", error.localizedDescription);
            return;
        }

        NSString *customResourcesPath = [selectedPath stringByAppendingPathComponent:@"resources"];
        BOOL hasCustomResources = [[NSFileManager defaultManager] fileExistsAtPath:customResourcesPath];
        NSString *resourcesPathToLoad = hasCustomResources ? customResourcesPath : [NSString stringWithUTF8String:magentart::paths::get_resources_dir().c_str()];

        if (self.loadResources(resourcesPathToLoad)) {
            [[NSUserDefaults standardUserDefaults] setObject:resourcesPathToLoad forKey:@"MagentaRT_CustomResourcesPath"];
        } else {
            NSLog(@"MagentaOnboarding: Failed to load resources from %@", resourcesPathToLoad);
        }

        self->_sendState(@{
            @"downloadPath": selectedPath,
            @"resourcesMissing": @NO
        });

        [self sendLocalModels];

        NSArray<NSString *> *modelFiles = [self appModelsInDirectory:[NSURL fileURLWithPath:selectedPath]];
        if (modelFiles.count > 0) {
            self.selectModel(modelFiles[0]);
        }
    }];
}

// ─── Downloads ───────────────────────────────────────────────────────────────

/// Progress for a failed onboarding step, with the error's fix-it command if it has one.
static NSDictionary *FailedProgress(NSError *error, double percent, NSString *fallbackText) {
    NSMutableDictionary *progress = [@{
        @"status": @"error",
        @"percent": @(percent),
        @"text": error.localizedDescription ?: fallbackText,
    } mutableCopy];
    progress[@"command"] = error.userInfo[MagentaDownloaderCommandKey];
    return progress;
}

// ─── Seen models ─────────────────────────────────────────────────────────────

/// Model names the user has been shown in the selector, keyed by model prefix
/// so the apps that share a model set share their seen list. A file in the
/// Magenta home, not user defaults, so the sandboxed Audio Unit shares it too.
static NSString *SeenModelsPath(void) {
    NSString *home = [NSString stringWithUTF8String:magentart::paths::get_magenta_home().c_str()];
    return [home stringByAppendingPathComponent:@"seen_models.json"];
}

static NSMutableDictionary *ReadSeenModels(void) {
    NSData *data = [NSData dataWithContentsOfFile:SeenModelsPath()];
    id json = data ? [NSJSONSerialization JSONObjectWithData:data options:NSJSONReadingMutableContainers error:nil] : nil;
    return [json isKindOfClass:[NSMutableDictionary class]] ? json : [NSMutableDictionary dictionary];
}

static void WriteSeenModels(NSDictionary *seen) {
    NSData *data = [NSJSONSerialization dataWithJSONObject:seen
                                                   options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys
                                                     error:nil];
    [[NSFileManager defaultManager] createDirectoryAtPath:SeenModelsPath().stringByDeletingLastPathComponent
                              withIntermediateDirectories:YES attributes:nil error:nil];
    [data writeToFile:SeenModelsPath() atomically:YES];
}

/// Remote models the user hasn't been shown and hasn't downloaded. With no
/// seen list for this model set yet, everything available counts as seen, so
/// a first launch doesn't badge the whole catalogue.
- (NSArray<NSString *> *)newModels {
    if (!_remoteModels) return @[];
    NSString *prefix = MagentaModelDownloader.modelPrefix;
    NSMutableDictionary *seen = ReadSeenModels();
    NSArray *list = [seen[prefix] isKindOfClass:[NSArray class]] ? seen[prefix] : nil;
    NSMutableSet *known = [NSMutableSet setWithArray:[self localModels]];
    if (!list) {
        [known addObjectsFromArray:_remoteModels];
        seen[prefix] = [known.allObjects sortedArrayUsingSelector:@selector(compare:)];
        WriteSeenModels(seen);
        return @[];
    }
    [known addObjectsFromArray:list];
    NSMutableArray<NSString *> *fresh = [NSMutableArray array];
    for (NSString *name in _remoteModels) {
        if (![known containsObject:name]) [fresh addObject:name];
    }
    return fresh;
}

- (void)markModelsSeen:(NSArray *)names {
    NSString *prefix = MagentaModelDownloader.modelPrefix;
    NSMutableDictionary *seen = ReadSeenModels();
    NSMutableSet *list = [NSMutableSet setWithArray:[seen[prefix] isKindOfClass:[NSArray class]] ? seen[prefix] : @[]];
    for (id name in names) {
        if ([name isKindOfClass:[NSString class]] && [name hasPrefix:prefix]) [list addObject:name];
    }
    seen[prefix] = [list.allObjects sortedArrayUsingSelector:@selector(compare:)];
    WriteSeenModels(seen);
    _sendState(@{@"newModels": [self newModels]});
}

- (void)listRemoteModels {
    [MagentaModelDownloader listRemoteModelsWithCompletion:^(NSArray<NSString *> *models, NSError *error) {
        if (error) {
            self->_sendState(@{
                @"remoteModelsError": error.localizedDescription,
                @"resourcesProgress": FailedProgress(error, 0.0, @"Couldn't list models"),
            });
        } else {
            dispatch_async(dispatch_get_main_queue(), ^{
                self->_remoteModels = models;
                self->_sendState(@{@"remoteModels": models, @"newModels": [self newModels]});
            });
            if (MagentaModelDownloader.app == MagentaDownloaderAppA2a) {
                [MagentaModelDownloader fetchRemoteModelDescriptions:models completion:^(NSDictionary<NSString *, NSString *> *descriptions) {
                    if (descriptions.count > 0) {
                        [self->_modelDescriptions addEntriesFromDictionary:descriptions];
                        self->_sendState(@{@"modelDescriptions": [self->_modelDescriptions copy]});
                    }
                }];
            }
        }
    }];
}

/// A download started from the model selector.
- (void)downloadModel:(NSString *)name {
    [MagentaModelDownloader downloadModel:name progress:^(double progress, NSString *status) {
        self->_sendState(@{
            @"downloadProgress": @{
                @"status": @"downloading",
                @"percent": @(progress),
                @"text": status,
                @"modelName": name
            }
        });
    } completion:^(BOOL success, NSError *error) {
        if (success) {
            self->_sendState(@{
                @"downloadProgress": @{
                    @"status": @"success",
                    @"percent": @(1.0),
                    @"text": @"Download Complete!",
                    @"modelName": name
                }
            });
            [self sendLocalModels];
        } else {
            self->_sendState(@{
                @"downloadProgress": @{
                    @"status": @"error",
                    @"percent": @(0.0),
                    @"text": error.localizedDescription ?: @"Download Failed",
                    @"modelName": name
                }
            });
        }
    }];
}

/// Onboarding: the app's resources, then the chosen model if there is one.
- (void)initResources:(NSString *)modelName {
    BOOL hasModel = modelName.length > 0;
    NSString *resourcesDir = [NSString stringWithUTF8String:magentart::paths::get_resources_dir().c_str()];

    _sendState(@{@"resourcesProgress": @{@"status": @"downloading", @"percent": @(0.0)}});

    [MagentaModelDownloader initializeSharedResourcesWithProgress:^(double progress, NSString *status) {
        self->_sendState(@{
            @"resourcesProgress": @{
                @"status": @"downloading",
                @"percent": @(hasModel ? progress * 0.5 : progress),
                @"text": [NSString stringWithFormat:@"%@\n%@", hasModel ? @"Step 1 of 2: Installing resources" : @"Installing resources", status]
            }
        });
    } completion:^(BOOL success, NSError *error) {
        if (!success) {
            self->_sendState(@{@"resourcesProgress": FailedProgress(error, 0.0, @"Initialization Failed")});
            return;
        }

        if (!hasModel) {
            self.loadResources(resourcesDir);
            self->_sendState(@{
                @"resourcesProgress": @{
                    @"status": @"success",
                    @"percent": @(1.0),
                    @"text": @"Initialization Completed!"
                },
                @"resourcesMissing": @NO
            });
            return;
        }

        [MagentaModelDownloader downloadModel:modelName progress:^(double progress, NSString *status) {
            self->_sendState(@{
                @"resourcesProgress": @{
                    @"status": @"downloading",
                    @"percent": @(0.5 + progress * 0.5),
                    @"text": [NSString stringWithFormat:@"Step 2 of 2: Downloading model\n%@", status]
                }
            });
        } completion:^(BOOL success, NSError *error) {
            if (!success) {
                self->_sendState(@{@"resourcesProgress": FailedProgress(error, 0.5, @"Model download failed")});
                return;
            }

            if (!self.loadResources(resourcesDir)) {
                NSLog(@"MagentaOnboarding: Failed to load resources after onboarding download");
            }
            self->_sendState(@{
                @"resourcesProgress": @{
                    @"status": @"success",
                    @"percent": @(1.0),
                    @"text": @"Onboarding Completed!"
                },
                @"resourcesMissing": @NO
            });
            [self sendLocalModels];
            self.selectModel(modelName);
        }];
    }];
}

@end

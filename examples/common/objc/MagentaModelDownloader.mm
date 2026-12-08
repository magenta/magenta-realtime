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

#import "MagentaModelDownloader.h"
#include "magenta_paths.h"

// Add utility category for safe string abbreviation (must be declared before first use)
@interface NSString (Abbreviation)
- (NSString *)stringByAbbreviatingWithMaxLength:(NSUInteger)maxLength;
@end

// ---------------------------------------------------------------------------
// Source. Below the root, paths are the same on both backends and locally
// under the Magenta home folder: models/<name>/… and resources/….
// ---------------------------------------------------------------------------
static const BOOL kUseHuggingFace = YES;

// HuggingFace
static NSString *const kHfModelsSubdir = @"models";

// GCS (public bucket; each app has its own root, see AppProfile)
static NSString *const kGcsBucket = @"magenta-rt-public";

// ---------------------------------------------------------------------------
// Per-app settings: the HuggingFace repo and revision an app downloads from,
// its root in the GCS bucket, the prefix of the remote models it lists, and
// the resource files it loads.
// Pin each revision to a model release tag (e.g. mrt3-3.0.0). Release tags
// never move, so offering different models means a new app release.
// ---------------------------------------------------------------------------
static NSDictionary *AppProfile(MagentaDownloaderApp app) {
    NSArray *musicCoCa = @[
        @"resources/musiccoca/audio_preprocessor.tflite",
        @"resources/musiccoca/mapper.tflite",
        @"resources/musiccoca/music_encoder.tflite",
        @"resources/musiccoca/pretrained_vector_quantizer.tflite",
        @"resources/musiccoca/spm.model",
        @"resources/musiccoca/text_encoder.tflite",
    ];
    switch (app) {
        case MagentaDownloaderAppA2a:
            return @{
                @"hfRepo": @"google/magenta-realtime-3",
                @"hfRevision": @"mrt3-3.0.0",
                @"gcsRoot": @"magenta-rt-3",
                @"modelPrefix": @"mrt3_",
                @"resourceFiles": [musicCoCa arrayByAddingObjectsFromArray:@[
                    @"resources/spectrostream/spectrostream_encoder_step.mlxfn",
                    @"resources/spectrostream/spectrostream_encoder_step_state.safetensors",
                ]],
            };
        case MagentaDownloaderAppMidi:
        default:
            return @{
                @"hfRepo": @"google/magenta-realtime-2",
                @"hfRevision": @"mrt2-2.1.0",
                @"gcsRoot": @"magenta-rt-2",
                @"modelPrefix": @"mrt2_",
                @"resourceFiles": [musicCoCa arrayByAddingObject:
                    @"resources/spectrostream/spectrostream_encoder.mlxfn"],
            };
    }
}

static MagentaDownloaderApp sApp = MagentaDownloaderAppMidi;

NSString *const MagentaDownloaderCommandKey = @"command";

@implementation MagentaModelDownloader

+ (MagentaDownloaderApp)app {
    return sApp;
}

+ (void)setApp:(MagentaDownloaderApp)app {
    sApp = app;
}

+ (NSArray<NSString *> *)resourceFiles {
    return AppProfile(sApp)[@"resourceFiles"];
}

+ (NSString *)modelPrefix {
    return AppProfile(sApp)[@"modelPrefix"];
}

+ (NSString *)gcsRoot {
    return AppProfile(sApp)[@"gcsRoot"];
}

+ (NSString *)gcsModelsPrefix {
    return [[self gcsRoot] stringByAppendingString:@"/models"];
}

// ============================================================================
// Source detection
// ============================================================================

+ (BOOL)useHuggingFace {
    return kUseHuggingFace;
}

// ============================================================================
// HuggingFace helpers
// ============================================================================

/// Build HF API tree URL: https://huggingface.co/api/models/<repo>/tree/<revision>/<path>
+ (NSURL *)hfTreeURLForPath:(NSString *)path {
    NSDictionary *profile = AppProfile(sApp);
    NSString *urlString = [NSString stringWithFormat:@"https://huggingface.co/api/models/%@/tree/%@/%@",
                           profile[@"hfRepo"], profile[@"hfRevision"], path];
    return [NSURL URLWithString:urlString];
}

/// Build HF file download URL: https://huggingface.co/<repo>/resolve/<revision>/<path>
+ (NSURL *)hfResolveURLForPath:(NSString *)path {
    NSDictionary *profile = AppProfile(sApp);
    NSString *encoded = [path stringByAddingPercentEncodingWithAllowedCharacters:[NSCharacterSet URLPathAllowedCharacterSet]];
    NSString *urlString = [NSString stringWithFormat:@"https://huggingface.co/%@/resolve/%@/%@",
                           profile[@"hfRepo"], profile[@"hfRevision"], encoded];
    return [NSURL URLWithString:urlString];
}

// ============================================================================
// GCS helpers
// ============================================================================

+ (void)sendGcsRequestToURL:(NSURL *)url completion:(void (^)(NSData *data, NSError *error))completion {
    [[[NSURLSession sharedSession] dataTaskWithURL:url completionHandler:^(NSData *data, NSURLResponse *response, NSError *netError) {
        if (netError) {
            completion(nil, netError);
            return;
        }
        NSInteger status = ((NSHTTPURLResponse *)response).statusCode;
        if (status != 200) {
            completion(nil, [NSError errorWithDomain:@"com.magentart.downloader" code:104 userInfo:@{
                NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Google Cloud returned HTTP %ld", (long)status]
            }]);
            return;
        }
        completion(data, nil);
    }] resume];
}

// ============================================================================
// listRemoteModelsWithCompletion
// ============================================================================

+ (void)listRemoteModelsWithCompletion:(void (^)(NSArray<NSString *> *models, NSError *error))completion {
    NSString *modelPrefix = AppProfile(sApp)[@"modelPrefix"];
    void (^filtered)(NSArray<NSString *> *, NSError *) = ^(NSArray<NSString *> *models, NSError *error) {
        NSArray *appModels = [models filteredArrayUsingPredicate:[NSPredicate predicateWithFormat:@"SELF BEGINSWITH %@", modelPrefix]];
        dispatch_async(dispatch_get_main_queue(), ^{ completion(error ? nil : appModels, error); });
    };
    if ([self useHuggingFace]) {
        [self hfListRemoteModelsWithCompletion:filtered];
    } else {
        [self gcsListRemoteModelsWithCompletion:filtered];
    }
}

// HF: GET /api/models/<repo>/tree/<revision>/models → JSON array, filter type=="directory"
+ (void)hfListRemoteModelsWithCompletion:(void (^)(NSArray<NSString *> *models, NSError *error))completion {
    NSURL *url = [self hfTreeURLForPath:kHfModelsSubdir];
    NSURLRequest *request = [NSURLRequest requestWithURL:url];

    NSLog(@"MagentaModelDownloader: Listing remote models from HuggingFace: %@", url.absoluteString);

    [[[NSURLSession sharedSession] dataTaskWithRequest:request completionHandler:^(NSData *data, NSURLResponse *response, NSError *error) {
        if (error) {
            NSLog(@"MagentaModelDownloader: HF network error: %@", error.localizedDescription);
            completion(nil, error);
            return;
        }

        NSHTTPURLResponse *httpResp = (NSHTTPURLResponse *)response;
        if (httpResp.statusCode != 200) {
            NSString *body = [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding] ?: @"(empty)";
            NSString *msg = [NSString stringWithFormat:@"HuggingFace API returned HTTP %ld: %@", (long)httpResp.statusCode, body];
            NSLog(@"MagentaModelDownloader: %@", msg);
            completion(nil, [NSError errorWithDomain:@"com.magentart.downloader" code:104 userInfo:@{NSLocalizedDescriptionKey: msg}]);
            return;
        }

        NSError *jsonError = nil;
        NSArray *items = [NSJSONSerialization JSONObjectWithData:data options:0 error:&jsonError];
        if (jsonError || ![items isKindOfClass:[NSArray class]]) {
            completion(nil, jsonError ?: [NSError errorWithDomain:@"com.magentart.downloader" code:104 userInfo:@{NSLocalizedDescriptionKey: @"Failed to parse HF tree JSON."}]);
            return;
        }

        NSMutableArray *modelNames = [NSMutableArray array];
        for (NSDictionary *item in items) {
            if ([item[@"type"] isEqualToString:@"directory"]) {
                NSString *path = item[@"path"];  // e.g. "models/my_model"
                NSString *name = [path lastPathComponent];
                if (name.length > 0) {
                    [modelNames addObject:name];
                }
            }
        }

        completion([modelNames sortedArrayUsingSelector:@selector(localizedCaseInsensitiveCompare:)], nil);
    }] resume];
}

// GCS: original implementation
/// Newest first, dated by each folder's `.mlxfn` — rarely replaced, unlike
/// `description.json`. Folders without one aren't valid models and are skipped.
+ (void)gcsListRemoteModelsWithCompletion:(void (^)(NSArray<NSString *> *models, NSError *error))completion {
    [self gcsListModelsFromPage:nil newest:[NSMutableDictionary dictionary] completion:completion];
}

+ (void)gcsListModelsFromPage:(NSString *)pageToken
                       newest:(NSMutableDictionary<NSString *, NSString *> *)newest
                   completion:(void (^)(NSArray<NSString *> *models, NSError *error))completion {
    NSString *prefix = [[self gcsModelsPrefix] stringByAppendingString:@"/"];
    NSURLComponents *components = [NSURLComponents componentsWithString:
        [NSString stringWithFormat:@"https://storage.googleapis.com/storage/v1/b/%@/o", kGcsBucket]];
    NSMutableArray<NSURLQueryItem *> *query = [NSMutableArray arrayWithArray:@[
        [NSURLQueryItem queryItemWithName:@"prefix" value:prefix],
        [NSURLQueryItem queryItemWithName:@"fields" value:@"items(name,updated),nextPageToken"],
    ]];
    if (pageToken) [query addObject:[NSURLQueryItem queryItemWithName:@"pageToken" value:pageToken]];
    components.queryItems = query;

    NSLog(@"MagentaModelDownloader: Listing remote models from GCS URL: %@", components.URL.absoluteString);

    [self sendGcsRequestToURL:components.URL completion:^(NSData *data, NSError *error) {
        if (error) {
            NSLog(@"MagentaModelDownloader: GCS network error: %@", error.localizedDescription);
            completion(nil, error);
            return;
        }

        NSError *jsonError = nil;
        NSDictionary *json = [NSJSONSerialization JSONObjectWithData:data options:0 error:&jsonError];
        if (jsonError || ![json isKindOfClass:[NSDictionary class]]) {
            completion(nil, jsonError ?: [NSError errorWithDomain:@"com.magentart.downloader" code:104 userInfo:@{NSLocalizedDescriptionKey: @"Failed to parse JSON response."}]);
            return;
        }

        for (NSDictionary *item in json[@"items"]) {
            NSString *name = item[@"name"];
            NSString *updated = item[@"updated"];
            if (![name hasPrefix:prefix] || ![name hasSuffix:@".mlxfn"] || ![updated isKindOfClass:[NSString class]]) continue;
            NSArray<NSString *> *parts = [[name substringFromIndex:prefix.length] componentsSeparatedByString:@"/"];
            if (parts.count < 2 || parts[0].length == 0) continue;
            // RFC 3339 UTC timestamps in GCS's fixed format compare correctly as strings.
            NSString *folder = parts[0];
            if (!newest[folder] || [updated compare:newest[folder]] == NSOrderedDescending) {
                newest[folder] = updated;
            }
        }

        NSString *next = json[@"nextPageToken"];
        if ([next isKindOfClass:[NSString class]] && next.length > 0) {
            [self gcsListModelsFromPage:next newest:newest completion:completion];
            return;
        }

        completion([newest.allKeys sortedArrayUsingComparator:^NSComparisonResult(NSString *a, NSString *b) {
            NSComparisonResult byDate = [newest[b] compare:newest[a]];
            return byDate != NSOrderedSame ? byDate : [a localizedCaseInsensitiveCompare:b];
        }], nil);
    }];
}

+ (NSString *)descriptionFromJSONData:(NSData *)data {
    if (!data) return nil;
    NSDictionary *json = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    if (![json isKindOfClass:[NSDictionary class]]) return nil;
    NSString *desc = json[@"description"];
    return ([desc isKindOfClass:[NSString class]] && desc.length > 0) ? desc : nil;
}

+ (void)fetchRemoteModelDescriptions:(NSArray<NSString *> *)models
                          completion:(void (^)(NSDictionary<NSString *, NSString *> *descriptions))completion {
    if (models.count == 0) {
        dispatch_async(dispatch_get_main_queue(), ^{ completion(@{}); });
        return;
    }

    NSMutableDictionary<NSString *, NSString *> *descriptions = [NSMutableDictionary dictionary];
    dispatch_group_t group = dispatch_group_create();

    if ([self useHuggingFace]) {
        for (NSString *modelName in models) {
            dispatch_group_enter(group);
            NSString *path = [NSString stringWithFormat:@"%@/%@/description.json", kHfModelsSubdir, modelName];
            NSURLRequest *request = [NSURLRequest requestWithURL:[self hfResolveURLForPath:path]];
            [[[NSURLSession sharedSession] dataTaskWithRequest:request completionHandler:^(NSData *data, NSURLResponse *response, NSError *error) {
                NSHTTPURLResponse *httpResp = (NSHTTPURLResponse *)response;
                NSString *desc = (!error && httpResp.statusCode == 200) ? [self descriptionFromJSONData:data] : nil;
                dispatch_async(dispatch_get_main_queue(), ^{
                    if (desc) descriptions[modelName] = desc;
                    dispatch_group_leave(group);
                });
            }] resume];
        }
        dispatch_group_notify(group, dispatch_get_main_queue(), ^{
            completion([descriptions copy]);
        });
        return;
    }

    for (NSString *modelName in models) {
        dispatch_group_enter(group);
        NSString *gcsObject = [NSString stringWithFormat:@"%@/%@/description.json", [self gcsModelsPrefix], modelName];
        NSString *escaped = [gcsObject stringByAddingPercentEncodingWithAllowedCharacters:[NSCharacterSet URLHostAllowedCharacterSet]];
        NSString *urlString = [NSString stringWithFormat:@"https://storage.googleapis.com/storage/v1/b/%@/o/%@?alt=media", kGcsBucket, escaped];
        [[[NSURLSession sharedSession] dataTaskWithURL:[NSURL URLWithString:urlString] completionHandler:^(NSData *data, NSURLResponse *response, NSError *error) {
            NSHTTPURLResponse *httpResp = (NSHTTPURLResponse *)response;
            NSString *desc = (!error && httpResp.statusCode == 200) ? [self descriptionFromJSONData:data] : nil;
            dispatch_async(dispatch_get_main_queue(), ^{
                if (desc) descriptions[modelName] = desc;
                dispatch_group_leave(group);
            });
        }] resume];
    }
    dispatch_group_notify(group, dispatch_get_main_queue(), ^{
        completion([descriptions copy]);
    });
}

// ============================================================================
// downloadModel
// ============================================================================

+ (void)downloadModel:(NSString *)modelName
             progress:(void (^)(double progress, NSString *status))progressBlock
           completion:(void (^)(BOOL success, NSError *error))completion {
    progressBlock = [self onMainQueueProgress:progressBlock];
    completion = [self onMainQueueCompletion:completion];
    if ([self useHuggingFace]) {
        [self hfDownloadModel:modelName progress:progressBlock completion:completion];
    } else {
        [self gcsDownloadModel:modelName progress:progressBlock completion:completion];
    }
}

// HF: list files in models/<name> via tree API, then download each via resolve URL
+ (void)hfDownloadModel:(NSString *)modelName
               progress:(void (^)(double progress, NSString *status))progressBlock
             completion:(void (^)(BOOL success, NSError *error))completion {

    NSString *treePath = [NSString stringWithFormat:@"%@/%@", kHfModelsSubdir, modelName];
    NSURL *url = [self hfTreeURLForPath:treePath];
    NSURLRequest *request = [NSURLRequest requestWithURL:url];

    progressBlock(0.01, @"Fetching model metadata…");

    [[[NSURLSession sharedSession] dataTaskWithRequest:request completionHandler:^(NSData *data, NSURLResponse *response, NSError *error) {
        if (error) { completion(NO, error); return; }

        NSHTTPURLResponse *httpResp = (NSHTTPURLResponse *)response;
        if (httpResp.statusCode != 200) {
            NSString *body = [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding] ?: @"";
            completion(NO, [NSError errorWithDomain:@"com.magentart.downloader" code:105 userInfo:@{
                NSLocalizedDescriptionKey: [NSString stringWithFormat:@"HF tree API HTTP %ld: %@", (long)httpResp.statusCode, body]
            }]);
            return;
        }

        NSArray *items = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![items isKindOfClass:[NSArray class]]) {
            completion(NO, [NSError errorWithDomain:@"com.magentart.downloader" code:105 userInfo:@{NSLocalizedDescriptionKey: @"Invalid HF tree response."}]);
            return;
        }

        // Collect files (skip directories)
        NSMutableArray *filesToDownload = [NSMutableArray array];
        for (NSDictionary *item in items) {
            if ([item[@"type"] isEqualToString:@"file"]) {
                NSString *path = item[@"path"];  // e.g. "models/my_model/file.safetensors"
                NSNumber *size = item[@"size"] ?: @0;
                [filesToDownload addObject:@{ @"path": path, @"size": size }];
            }
        }

        if (filesToDownload.count == 0) {
            completion(NO, [NSError errorWithDomain:@"com.magentart.downloader" code:106 userInfo:@{NSLocalizedDescriptionKey: @"No files found for this model."}]);
            return;
        }

        [self hfDownloadFiles:filesToDownload
                  targetIndex:0
                    modelName:modelName
                 isSharedInit:NO
                     progress:progressBlock
                   completion:completion];
    }] resume];
}

// GCS: original implementation
+ (void)gcsDownloadModel:(NSString *)modelName
                progress:(void (^)(double progress, NSString *status))progressBlock
              completion:(void (^)(BOOL success, NSError *error))completion {

    NSString *modelGcsPrefix = [NSString stringWithFormat:@"%@/%@/", [self gcsModelsPrefix], modelName];
    NSString *escapedPrefix = [modelGcsPrefix stringByAddingPercentEncodingWithAllowedCharacters:[NSCharacterSet URLQueryAllowedCharacterSet]];
    NSString *urlString = [NSString stringWithFormat:@"https://storage.googleapis.com/storage/v1/b/%@/o?prefix=%@", kGcsBucket, escapedPrefix];
    NSURL *url = [NSURL URLWithString:urlString];

    progressBlock(0.01, @"Fetching model metadata...");

    [self sendGcsRequestToURL:url completion:^(NSData *data, NSError *error) {
        if (error) {
            completion(NO, error);
            return;
        }

        NSDictionary *json = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        NSArray *items = json[@"items"];
        if (!items || items.count == 0) {
            completion(NO, [NSError errorWithDomain:@"com.magentart.downloader" code:105 userInfo:@{NSLocalizedDescriptionKey: @"No files found for this model name."}]);
            return;
        }

        NSMutableArray *filesToDownload = [NSMutableArray array];
        for (NSDictionary *item in items) {
            NSString *name = item[@"name"];
            if ([name hasSuffix:@"/"]) continue;
            NSString *size = item[@"size"] ?: @"0";
            [filesToDownload addObject:@{ @"name": name, @"size": size }];
        }

        if (filesToDownload.count == 0) {
            completion(NO, [NSError errorWithDomain:@"com.magentart.downloader" code:106 userInfo:@{NSLocalizedDescriptionKey: @"No valid files inside model folder."}]);
            return;
        }

        [self gcsDownloadFiles:filesToDownload
                   targetIndex:0
                     modelName:modelName
                  isSharedInit:NO
                      progress:progressBlock
                    completion:completion];
    }];
}

// ============================================================================
// initializeSharedResourcesWithProgress
// ============================================================================

+ (void)initializeSharedResourcesWithProgress:(void (^)(double progress, NSString *status))progressBlock
                                   completion:(void (^)(BOOL success, NSError *error))completion {
    progressBlock = [self onMainQueueProgress:progressBlock];
    completion = [self onMainQueueCompletion:completion];
    if ([self useHuggingFace]) {
        [self hfInitializeSharedResourcesWithProgress:progressBlock completion:completion];
    } else {
        [self gcsInitializeSharedResourcesWithProgress:progressBlock completion:completion];
    }
}

// HF: download the app's resource files via resolve URLs
+ (void)hfInitializeSharedResourcesWithProgress:(void (^)(double progress, NSString *status))progressBlock
                                     completion:(void (^)(BOOL success, NSError *error))completion {
    NSMutableArray *filesToDownload = [NSMutableArray array];
    for (NSString *path in [self resourceFiles]) {
        [filesToDownload addObject:@{ @"path": path, @"size": @0 }];
    }

    [self hfDownloadFiles:filesToDownload
              targetIndex:0
                modelName:@""
             isSharedInit:YES
                 progress:progressBlock
               completion:completion];
}

// GCS: download the app's resource files from under the root
+ (void)gcsInitializeSharedResourcesWithProgress:(void (^)(double progress, NSString *status))progressBlock
                                      completion:(void (^)(BOOL success, NSError *error))completion {
    NSMutableArray *filesToDownload = [NSMutableArray array];
    for (NSString *path in [self resourceFiles]) {
        [filesToDownload addObject:@{ @"name": [NSString stringWithFormat:@"%@/%@", [self gcsRoot], path], @"size": @"0" }];
    }

    [self gcsDownloadFiles:filesToDownload
               targetIndex:0
                 modelName:@""
              isSharedInit:YES
                  progress:progressBlock
                completion:completion];
}

// ============================================================================
// HuggingFace sequential file downloader
// ============================================================================

+ (void)hfDownloadFiles:(NSArray<NSDictionary *> *)files
            targetIndex:(NSUInteger)index
              modelName:(NSString *)modelName
           isSharedInit:(BOOL)isSharedInit
               progress:(void (^)(double progress, NSString *status))progressBlock
             completion:(void (^)(BOOL success, NSError *error))completion {

    if (index >= files.count) {
        progressBlock(1.0, @"Finished!");
        completion(YES, nil);
        return;
    }

    NSDictionary *fileInfo = files[index];
    NSString *repoPath =
        fileInfo[@"path"]; // e.g. "models/my_model/file.safetensors" or
                           // "resources/musiccoca/file.bin"
    NSNumber *fileSize = fileInfo[@"size"];
    NSString *fileName = [repoPath lastPathComponent];

    // Determine local destination path
    NSString *homePath = [NSString stringWithUTF8String:magentart::paths::get_magenta_home().c_str()];
    NSString *localDestPath = nil;

    if (isSharedInit) {
        // Resources: repo path is "resources/subfolder/file" → local is "<home>/resources/subfolder/file"
        localDestPath = [homePath stringByAppendingPathComponent:repoPath];
    } else {
        // Models: repo path is "models/<name>/file" → local is "<home>/models/<name>/file"
        localDestPath = [homePath stringByAppendingPathComponent:repoPath];
    }

    if ([[NSFileManager defaultManager] fileExistsAtPath:localDestPath]) {
        [self hfDownloadFiles:files targetIndex:index + 1 modelName:modelName isSharedInit:isSharedInit progress:progressBlock completion:completion];
        return;
    }

    // Create parent directories
    NSString *parentDir = [localDestPath stringByDeletingLastPathComponent];
    [[NSFileManager defaultManager] createDirectoryAtPath:parentDir withIntermediateDirectories:YES attributes:nil error:nil];

    // Progress label
    NSString *shortFileName = [fileName stringByAbbreviatingWithMaxLength:25];
    NSString *friendlySize = fileSize.longLongValue > 0
        ? [NSString stringWithFormat:@" · %@", [NSByteCountFormatter stringFromByteCount:fileSize.longLongValue countStyle:NSByteCountFormatterCountStyleFile]]
        : @"";
    NSString *label = [NSString stringWithFormat:@"%@ (%lu of %lu)%@", shortFileName, index + 1, files.count, friendlySize];
    progressBlock((double)index / (double)files.count, label);

    // Download via resolve URL
    NSURL *downloadURL = [self hfResolveURLForPath:repoPath];
    NSURLRequest *request = [NSURLRequest requestWithURL:downloadURL];

    NSURLSessionDownloadTask *downloadTask = [[NSURLSession sharedSession] downloadTaskWithRequest:request completionHandler:^(NSURL *location, NSURLResponse *response, NSError *netError) {
        if (netError) {
            completion(NO, netError);
            return;
        }

        if (!location) {
            completion(NO, [NSError errorWithDomain:@"com.magentart.downloader" code:109 userInfo:@{NSLocalizedDescriptionKey: @"Download source path not found."}]);
            return;
        }

        // Check HTTP status
        NSHTTPURLResponse *httpResp = (NSHTTPURLResponse *)response;
        if (httpResp.statusCode != 200) {
            completion(NO, [NSError errorWithDomain:@"com.magentart.downloader" code:109 userInfo:@{
                NSLocalizedDescriptionKey: [NSString stringWithFormat:@"HF download failed HTTP %ld for %@", (long)httpResp.statusCode, fileName]
            }]);
            return;
        }

        NSError *moveError = nil;
        if ([[NSFileManager defaultManager] fileExistsAtPath:localDestPath]) {
            [[NSFileManager defaultManager] removeItemAtPath:localDestPath error:nil];
        }
        [[NSFileManager defaultManager] moveItemAtURL:location toURL:[NSURL fileURLWithPath:localDestPath] error:&moveError];

        if (moveError) {
            completion(NO, moveError);
            return;
        }

        // Recurse to next file
        dispatch_async(dispatch_get_main_queue(), ^{
            [self hfDownloadFiles:files
                      targetIndex:index + 1
                        modelName:modelName
                     isSharedInit:isSharedInit
                         progress:progressBlock
                       completion:completion];
        });
    }];
    [downloadTask resume];
}

// ============================================================================
// GCS sequential file downloader
// ============================================================================

+ (void)gcsDownloadFiles:(NSArray<NSDictionary *> *)files
             targetIndex:(NSUInteger)index
               modelName:(NSString *)modelName
            isSharedInit:(BOOL)isSharedInit
                progress:(void (^)(double progress, NSString *status))progressBlock
              completion:(void (^)(BOOL success, NSError *error))completion {

    if (index >= files.count) {
        progressBlock(1.0, @"Finished!");
        completion(YES, nil);
        return;
    }

    NSDictionary *fileInfo = files[index];
    NSString *gcsFilePath = fileInfo[@"name"];
    NSString *fileSizeStr = fileInfo[@"size"];
    NSString *fileName = [gcsFilePath lastPathComponent];

    // Determine target local file path
    NSString *homePath = [NSString stringWithUTF8String:magentart::paths::get_magenta_home().c_str()];
    NSString *localDestPath = nil;

    if (isSharedInit) {
        NSString *resourcesSubDir = [gcsFilePath substringFromIndex:[[NSString stringWithFormat:@"%@/", [self gcsRoot]] length]];
        localDestPath = [homePath stringByAppendingPathComponent:resourcesSubDir];
    } else {
        localDestPath = [[homePath stringByAppendingPathComponent:@"models"] stringByAppendingPathComponent:[modelName stringByAppendingPathComponent:fileName]];
    }

    if ([[NSFileManager defaultManager] fileExistsAtPath:localDestPath]) {
        [self gcsDownloadFiles:files targetIndex:index + 1 modelName:modelName isSharedInit:isSharedInit progress:progressBlock completion:completion];
        return;
    }

    // Create parent directories if they don't exist
    NSString *parentDir = [localDestPath stringByDeletingLastPathComponent];
    [[NSFileManager defaultManager] createDirectoryAtPath:parentDir withIntermediateDirectories:YES attributes:nil error:nil];

    NSString *escapedPath = [gcsFilePath stringByAddingPercentEncodingWithAllowedCharacters:[NSCharacterSet URLHostAllowedCharacterSet]];
    NSString *mediaUrlString = [NSString stringWithFormat:@"https://storage.googleapis.com/storage/v1/b/%@/o/%@?alt=media", kGcsBucket, escapedPath];
    NSURL *mediaUrl = [NSURL URLWithString:mediaUrlString];

    NSString *shortFileName = [fileName stringByAbbreviatingWithMaxLength:25];
    NSString *friendlySize = [fileSizeStr longLongValue] > 0
        ? [NSString stringWithFormat:@" · %@", [NSByteCountFormatter stringFromByteCount:[fileSizeStr longLongValue] countStyle:NSByteCountFormatterCountStyleFile]]
        : @"";
    NSString *label = [NSString stringWithFormat:@"%@ (%lu of %lu)%@", shortFileName, index + 1, files.count, friendlySize];
    progressBlock((double)index / (double)files.count, label);

    NSURLSessionDownloadTask *downloadTask = [[NSURLSession sharedSession] downloadTaskWithURL:mediaUrl completionHandler:^(NSURL *location, NSURLResponse *response, NSError *netError) {
        if (netError) {
            completion(NO, netError);
            return;
        }

        if (!location) {
            completion(NO, [NSError errorWithDomain:@"com.magentart.downloader" code:109 userInfo:@{NSLocalizedDescriptionKey: @"Download source path not found."}]);
            return;
        }

        NSHTTPURLResponse *httpResp = (NSHTTPURLResponse *)response;
        if (httpResp.statusCode != 200) {
            completion(NO, [NSError errorWithDomain:@"com.magentart.downloader" code:109 userInfo:@{
                NSLocalizedDescriptionKey: [NSString stringWithFormat:@"GCS download failed HTTP %ld for %@", (long)httpResp.statusCode, fileName]
            }]);
            return;
        }

        NSError *moveError = nil;
        // Overwrite existing local file cleanly
        if ([[NSFileManager defaultManager] fileExistsAtPath:localDestPath]) {
            [[NSFileManager defaultManager] removeItemAtPath:localDestPath error:nil];
        }
        [[NSFileManager defaultManager] moveItemAtURL:location toURL:[NSURL fileURLWithPath:localDestPath] error:&moveError];

        if (moveError) {
            completion(NO, moveError);
            return;
        }

        // Recurse to next file
        dispatch_async(dispatch_get_main_queue(), ^{
            [self gcsDownloadFiles:files
                       targetIndex:index + 1
                         modelName:modelName
                      isSharedInit:isSharedInit
                          progress:progressBlock
                        completion:completion];
        });
    }];
    [downloadTask resume];
}

// ============================================================================
// areSharedResourcesValid
// ============================================================================

+ (BOOL)areSharedResourcesValid {
    NSString *customPath = [[NSUserDefaults standardUserDefaults] objectForKey:@"MagentaRT_CustomResourcesPath"];
    NSString *resourcesDir = customPath ?: [NSString stringWithUTF8String:magentart::paths::get_resources_dir().c_str()];

    for (NSString *path in [self resourceFiles]) {
        NSString *relativePath = [path substringFromIndex:[@"resources/" length]];
        if (![[NSFileManager defaultManager] fileExistsAtPath:[resourcesDir stringByAppendingPathComponent:relativePath]]) {
            return NO;
        }
    }
    return YES;
}

// Callers update the web view from these callbacks, which must happen on the main queue.
+ (void (^)(double, NSString *))onMainQueueProgress:(void (^)(double progress, NSString *status))block {
    return ^(double progress, NSString *status) {
        dispatch_async(dispatch_get_main_queue(), ^{ block(progress, status); });
    };
}

+ (void (^)(BOOL, NSError *))onMainQueueCompletion:(void (^)(BOOL success, NSError *error))block {
    return ^(BOOL success, NSError *error) {
        dispatch_async(dispatch_get_main_queue(), ^{ block(success, error); });
    };
}

@end

@implementation NSString (Abbreviation)
- (NSString *)stringByAbbreviatingWithMaxLength:(NSUInteger)maxLength {
    if (self.length <= maxLength) return self;
    NSUInteger half = maxLength / 2 - 2;
    return [NSString stringWithFormat:@"%@...%@", [self substringToIndex:half], [self substringFromIndex:self.length - half]];
}
@end

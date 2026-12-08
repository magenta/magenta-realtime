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

#import "MagentaBaseAppController.h"
#import "MagentaAudioFile.h"
#import "MagentaOnboarding.h"
#import "MagentaSettings.h"
#import "MagentaUpdateChecker.h"
#include "magenta_paths.h"
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#import <AudioToolbox/AudioToolbox.h>

using magentart::core::RealtimeRunner;
using magentart::core::EngineMetrics;

@implementation MagentaBaseAppController {
    NSMutableDictionary* _lastParams;
    NSDictionary* _lastMetrics;
    int _metricsTicks;
    std::vector<std::string> _lastSentTexts;
    NSNumber* _promptSeq;
    MagentaOnboarding* _onboarding;
}

- (void)setupBaseDefaults {
    _defaultPrompt = @"funky bass guitar";
    _lastParams = [NSMutableDictionary dictionary];

    __weak MagentaBaseAppController* weakSelf = self;
    _onboarding = [[MagentaOnboarding alloc] initWithApp:MagentaDownloaderAppMidi sendState:^(NSDictionary* state) {
        [weakSelf sendStateUpdate:state];
    }];
    _onboarding.loadResources = ^BOOL(NSString* resourcesPath) {
        RealtimeRunner* engine = weakSelf.engine;
        return engine && engine->init_assets(resourcesPath.UTF8String);
    };
    _onboarding.selectModel = ^(NSString* modelName) {
        [weakSelf handleSelectModel:modelName];
    };
}

- (instancetype)initWithNibName:(NSNibName)nibNameOrNil bundle:(NSBundle *)nibBundleOrNil {
    if (self = [super initWithNibName:nibNameOrNil bundle:nibBundleOrNil]) {
        [self setupBaseDefaults];
    }
    return self;
}

- (instancetype)initWithCoder:(NSCoder *)coder {
    if (self = [super initWithCoder:coder]) {
        [self setupBaseDefaults];
    }
    return self;
}

- (NSMutableDictionary*)lastParams {
    return _lastParams;
}

- (void)setLastParams:(NSMutableDictionary*)lastParams {
    _lastParams = lastParams;
}

// ─── Parameter bridging ──────────────────────────────────────────────────────

- (void)setEngine:(RealtimeRunner*)engine {
    _engine = engine;
    if (!engine) return;
    __weak MagentaBaseAppController* weakSelf = self;
    engine->set_prompt_completion_callback([weakSelf](int) {
        dispatch_async(dispatch_get_main_queue(), ^{
            [weakSelf sendPromptsAppliedIfIdle];
        });
    });
}

/// Tells the UI the last `textPrompts` it sent is in effect, echoing its `seq`.
/// Cached prompts encode faster than the metrics poll, so the UI can't rely on
/// seeing textEncoderStatus pass through 1.
- (void)sendPromptsAppliedIfIdle {
    RealtimeRunner* engine = self.engine;
    if (!engine || engine->get_text_encoder_status() == 1) return;
    [self sendEvent:@"promptsApplied" value:_promptSeq];
}

- (void)applyParamToEngine:(int)address value:(float)value {
    [MagentaSettings applyParamToEngine:self.engine address:address value:value prefixString:self.appKeyPrefix];
    if (self.paramChangedHandler) {
        self.paramChangedHandler(address, value);
    }
}

- (void)restoreSavedParams {
    [MagentaSettings restoreSavedParams:self.engine prefixString:self.appKeyPrefix];
}

- (float)readParamFromEngine:(int)address {
    return [MagentaSettings readParamFromEngine:self.engine address:address];
}

// ─── View lifecycle ──────────────────────────────────────────────────────────

- (void)viewDidAppear {
    _isPlaying = NO;
    [super viewDidAppear];
    _metricsTicks = 0;
    [_lastParams removeAllObjects];
}

// ─── Metrics Polling (25 Hz) ─────────────────────────────────────────────────

- (void)tick {
    RealtimeRunner* engine = self.engine;
    if (!engine) return;

    _metricsTicks++;
    NSMutableDictionary* stateUpdate = [NSMutableDictionary dictionary];

    // Engine metrics every 5th tick (~5 Hz) - send only if changed
    if (_metricsTicks >= 5) {
        _metricsTicks = 0;
        EngineMetrics m = engine->get_metrics();

        NSDictionary* metrics = @{
            @"frameMs": @(m.transformer_ms),
            @"bufferAvail": @(m.buffer_available),
            @"bufferCap": @(m.buffer_capacity),
            @"textEncoderStatus": @(engine->get_text_encoder_status()),
            @"droppedFrames": @(m.dropped_frames)
        };
        if (!_lastMetrics || ![_lastMetrics isEqualToDictionary:metrics]) {
            _lastMetrics = [metrics copy];
            stateUpdate[@"metrics"] = metrics;
        }
    }

    // Params — send only changed values
    NSMutableDictionary* params = [NSMutableDictionary dictionary];
    MagentaParamAddress metricAddresses[] = {
        MagentaParamTemperature,
        MagentaParamTopK,
        MagentaParamCfgMusicCoCa,
        MagentaParamCfgNotes,
        MagentaParamVolume,
        MagentaParamMute,
        MagentaParamUnmaskWidth,
        MagentaParamBufferSize,
        MagentaParamLatencyComp,
        MagentaParamBypass,
        MagentaParamDrumless,
        MagentaParamOnsetMode,
        MagentaParamCfgDrums
    };
    for (MagentaParamAddress addr : metricAddresses) {
        NSString* key = [MagentaSettings paramKeyForAddress:addr];
        if (!key) continue;
        float rawVal = [self readParamFromEngine:addr];
        NSNumber* val = [MagentaSettings paramIsBool:addr] ? @(rawVal > 0.5) : @(rawVal);
        NSNumber* lastVal = _lastParams[key];
        if (!lastVal || ![lastVal isEqualToNumber:val]) {
            params[key] = val;
            _lastParams[key] = val;
        }
    }
    if (params.count > 0) stateUpdate[@"params"] = params;

    // Subclass hook for visualization / meters / active notes
    [self collectMetricsState:stateUpdate];

    if (stateUpdate.count > 0) [self sendStateUpdate:stateUpdate];
}

// ─── State Push to React ─────────────────────────────────────────────────────

- (void)sendPlayState:(BOOL)playing {
    _isPlaying = playing;
    [self sendStateUpdate:@{@"isPlaying": @(playing)}];
}

- (void)showReactSettings {
    [self sendStateUpdate:@{@"openSettings": @YES}];
}

- (void)connectToEngine {
    RealtimeRunner* engine = self.engine;
    if (!engine) return;

    NSMutableDictionary* initialParams = [NSMutableDictionary dictionary];
    NSDictionary* auParams = self.readInitialAUParamsBlock ? self.readInitialAUParamsBlock() : nil;
    if (auParams) {
        [initialParams addEntriesFromDictionary:auParams];
        [_lastParams addEntriesFromDictionary:auParams];
    } else {
        MagentaParamAddress connectAddresses[] = {
            MagentaParamTemperature,
            MagentaParamTopK,
            MagentaParamCfgMusicCoCa,
            MagentaParamCfgNotes,
            MagentaParamVolume,
            MagentaParamMute,
            MagentaParamUnmaskWidth,
            MagentaParamBufferSize,
            MagentaParamLatencyComp,
            MagentaParamBypass,
            MagentaParamDrumless,
            MagentaParamMidiGate,
            MagentaParamOnsetMode,
            MagentaParamSeedRotation,
            MagentaParamCfgDrums
        };
        for (MagentaParamAddress addr : connectAddresses) {
            NSString* key = [MagentaSettings paramKeyForAddress:addr];
            if (!key) continue;
            float rawVal = [self readParamFromEngine:addr];
            NSNumber* val = [MagentaSettings paramIsBool:addr] ? @(rawVal > 0.5) : @(rawVal);
            initialParams[key] = val;
            _lastParams[key] = val;
        }
    }

    NSMutableDictionary* state = [NSMutableDictionary dictionary];
    state[@"params"] = initialParams;
    state[@"isPlaying"] = @(_isPlaying);
    if (_currentModelName) state[@"modelName"] = _currentModelName;

    NSString* promptKey = [NSString stringWithFormat:@"%@_Prompt", self.appKeyPrefix];
    NSString* savedPrompt = [[NSUserDefaults standardUserDefaults] stringForKey:promptKey];
    if (savedPrompt) state[@"prompt"] = savedPrompt;

    [state addEntriesFromDictionary:[_onboarding initialState]];

    [self populateInitialState:state];
    [self sendStateUpdate:state];
    [self handleListLocalModels];

    __weak MagentaBaseAppController* weakSelf = self;
    [MagentaUpdateChecker checkWithCompletion:^(NSDictionary* update) {
        if (update) [weakSelf sendStateUpdate:@{@"update": update}];
    }];
}

- (void)notifyModelLoaded:(NSString*)modelName {
    _currentModelName = modelName;

    dispatch_async(dispatch_get_main_queue(), ^{
        NSMutableDictionary* state = [NSMutableDictionary dictionary];
        state[@"modelName"] = modelName;

        NSMutableDictionary* params = [NSMutableDictionary dictionary];
        MagentaParamAddress loadedAddresses[] = {
            MagentaParamTemperature,
            MagentaParamTopK,
            MagentaParamCfgMusicCoCa,
            MagentaParamCfgNotes,
            MagentaParamVolume,
            MagentaParamMute,
            MagentaParamUnmaskWidth,
            MagentaParamBufferSize,
            MagentaParamLatencyComp,
            MagentaParamBypass,
            MagentaParamDrumless,
            MagentaParamCfgDrums
        };
        for (MagentaParamAddress addr : loadedAddresses) {
            NSString* key = [MagentaSettings paramKeyForAddress:addr];
            if (!key) continue;
            float rawVal = [self readParamFromEngine:addr];
            params[key] = [MagentaSettings paramIsBool:addr] ? @(rawVal > 0.5) : @(rawVal);
            self->_lastParams[key] = params[key];
        }
        state[@"params"] = params;

        if (self.engine) {
            if ([self respondsToSelector:@selector(restorePrompts:)]) {
                NSString* multiKey = [NSString stringWithFormat:@"%@_Prompts", self.appKeyPrefix];
                NSArray* savedPrompts = [[NSUserDefaults standardUserDefaults] objectForKey:multiKey];
                if (savedPrompts) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Warc-performSelector-leaks"
                    [self performSelector:@selector(restorePrompts:) withObject:savedPrompts];
#pragma clang diagnostic pop
                }
            } else {
                NSString* promptKey = [NSString stringWithFormat:@"%@_Prompt", self.appKeyPrefix];
                NSString* savedPrompt = [[NSUserDefaults standardUserDefaults] stringForKey:promptKey];
                NSString* promptToUse = self->_currentPromptText.length > 0 ? self->_currentPromptText
                                        : (savedPrompt.length > 0 ? savedPrompt : (self.defaultPrompt ?: @"funky bass guitar"));
                self->_currentPromptText = promptToUse;
                state[@"prompt"] = promptToUse;
                std::vector<std::string> texts = {[self transformPromptText:promptToUse].UTF8String, "", "", "", "", ""};
                std::vector<float> weights = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                self->_lastSentTexts = texts;
                self.engine->set_text_prompts(texts, weights);
            }
        }

        [self sendStateUpdate:state];
    });
}

// ─── Script Message Handler ──────────────────────────────────────────────────

- (void)uiDidBecomeReady {
    [self connectToEngine];
}

- (void)handleBuiltInScriptMessage:(NSString*)type body:(NSDictionary*)body {
    if ([_onboarding handleMessage:type body:body window:self.view.window]) return;

    if ([type isEqualToString:@"param"]) {
        NSNumber* indexValue = body[@"index"];
        NSNumber* paramValue = body[@"value"];
        if (indexValue && paramValue) {
            [self applyParamToEngine:indexValue.intValue value:paramValue.floatValue];
        }
    }
    else if ([type isEqualToString:@"textPrompts"]) {
        NSArray* promptsArray = body[@"value"];
        if ([promptsArray isKindOfClass:[NSArray class]] && self.engine) {
            std::vector<std::string> texts;
            std::vector<float> weights;
            for (NSDictionary* p in promptsArray) {
                NSString* text = p[@"text"];
                NSNumber* weight = p[@"weight"];
                if ([text isKindOfClass:[NSString class]] && [weight isKindOfClass:[NSNumber class]]) {
                    NSString* transformed = [self transformPromptText:text];
                    texts.push_back(transformed.UTF8String);
                    weights.push_back(weight.floatValue);
                }
            }
            NSNumber* seq = body[@"seq"];
            _promptSeq = [seq isKindOfClass:[NSNumber class]] ? seq : nil;
            if (texts != _lastSentTexts) {
                _lastSentTexts = texts;
                self.engine->set_text_prompts(texts, weights);
            } else {
                [self sendPromptsAppliedIfIdle];
            }
            self.engine->set_blend_weights(weights.data(), (int)weights.size());

            [self didUpdatePrompts:promptsArray];
        }
    }
    else if ([type isEqualToString:@"loadModel"]) {
        [self handleLoadModel];
    }
    else if ([type isEqualToString:@"deleteModel"]) {
        NSString* name = body[@"name"];
        if (name) {
            [self handleDeleteModel:name];
        }
    }
    else if ([type isEqualToString:@"selectModel"]) {
        NSString* name = body[@"name"];
        if (name) {
            [self handleSelectModel:name];
        }
    }
    else if ([type isEqualToString:@"loadAudioPrompt"]) {
        NSNumber* indexVal = body[@"index"];
        int idx = indexVal ? indexVal.intValue : 0;
        [self handleLoadAudioPrompt:idx];
    }
    else if ([type isEqualToString:@"clearAudioPrompt"]) {
        NSNumber* indexVal = body[@"index"];
        int idx = indexVal ? indexVal.intValue : 0;
        [self handleClearAudioPrompt:idx];
    }
    else if ([type isEqualToString:@"kbdNote"]) {
        NSNumber* noteVal = body[@"note"];
        NSNumber* onVal = body[@"on"];
        if (!noteVal || !onVal || !self.engine) return;
        uint8_t note = (uint8_t)MIN(127, MAX(0, noteVal.intValue));
        BOOL on = onVal.boolValue;
        if (on) {
            self.engine->set_note_on(note);
        } else {
            self.engine->set_note_off(note);
        }
    }
    else if ([type isEqualToString:@"togglePlay"]) {
        NSNumber* valueVal = body[@"value"];
        if (valueVal != nil) {
            BOOL target = valueVal.boolValue;
            if (target != _isPlaying) {
                id delegate = [NSApp delegate];
                if ([delegate respondsToSelector:@selector(menuTogglePlayStop:)]) {
                    [delegate performSelector:@selector(menuTogglePlayStop:) withObject:self];
                } else {
                    [NSApp sendAction:@selector(menuTogglePlayStop:) to:nil from:self];
                }
            }
        } else {
            id delegate = [NSApp delegate];
            if ([delegate respondsToSelector:@selector(menuTogglePlayStop:)]) {
                [delegate performSelector:@selector(menuTogglePlayStop:) withObject:self];
            } else {
                [NSApp sendAction:@selector(menuTogglePlayStop:) to:nil from:self];
            }
        }
    }
    else if ([type isEqualToString:@"openSettings"]) {
        id delegate = [NSApp delegate];
        if ([delegate respondsToSelector:@selector(menuShowSettings:)]) {
            [delegate performSelector:@selector(menuShowSettings:) withObject:self];
        } else {
            [NSApp sendAction:@selector(menuShowSettings:) to:nil from:self];
        }
    }
    else {
        [super handleBuiltInScriptMessage:type body:body];
    }
}

// ─── Model Loading ───────────────────────────────────────────────────────────

- (void)loadModelAtPath:(NSString*)mlxfnPath {
    RealtimeRunner* engine = self.engine;
    if (!engine) return;

    NSLog(@"%@: Loading model from %@", self.appKeyPrefix, mlxfnPath);
    BOOL success = engine->load_model(mlxfnPath.UTF8String);

    if (success) {
        self->_currentModelName = mlxfnPath.lastPathComponent;

        NSString* parentDir = [mlxfnPath stringByDeletingLastPathComponent];
        NSString* corpusPath = [parentDir stringByAppendingPathComponent:@"corpus.safetensors"];
        if ([[NSFileManager defaultManager] fileExistsAtPath:corpusPath]) {
            engine->load_pca_file(corpusPath.UTF8String);
        }

        if (![self respondsToSelector:@selector(restorePrompts:)]) {
            NSString* promptKey = [NSString stringWithFormat:@"%@_Prompt", self.appKeyPrefix];
            NSString* savedPrompt = [[NSUserDefaults standardUserDefaults] stringForKey:promptKey];
            NSString* promptToUse = self->_currentPromptText.length > 0 ? self->_currentPromptText
                                    : (savedPrompt.length > 0 ? savedPrompt : (self.defaultPrompt ?: @"funky bass guitar"));
            self->_currentPromptText = promptToUse;
            {
                std::vector<std::string> texts = {[self transformPromptText:promptToUse].UTF8String, "", "", "", "", ""};
                std::vector<float> weights = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                self->_lastSentTexts = texts;
                engine->set_text_prompts(texts, weights);
            }

            [self sendStateUpdate:@{
                @"modelName": mlxfnPath.lastPathComponent,
                @"prompt": promptToUse
            }];
        } else {
            [self sendStateUpdate:@{
                @"modelName": mlxfnPath.lastPathComponent
            }];
        }

        [[NSUserDefaults standardUserDefaults] setObject:mlxfnPath forKey:[self modelPathKey]];

        [self didLoadModelSuccessfully:mlxfnPath];
    } else {
        [self sendStateUpdate:@{@"modelName": [NSString stringWithFormat:@"Failed: %@", mlxfnPath.lastPathComponent]}];
    }
}

- (NSString*)modelPathKey {
    return [NSString stringWithFormat:@"%@_ModelPath" MAGENTART_MLX_EXPORT_SUFFIX, self.appKeyPrefix];
}

- (NSString*)startupModelPath {
    if ([[NSProcessInfo processInfo].arguments containsObject:@"--skip_model_load"]) return nil;

    NSUserDefaults* defaults = [NSUserDefaults standardUserDefaults];
    NSString* savedPath = [defaults stringForKey:[self modelPathKey]];
    if (savedPath && [[NSFileManager defaultManager] fileExistsAtPath:savedPath]) return savedPath;
    if (savedPath) NSLog(@"%@: Saved model path no longer exists: %@", self.appKeyPrefix, savedPath);

    NSArray<NSString*>* local = [_onboarding localModels];
    NSString* savedName = [defaults stringForKey:[NSString stringWithFormat:@"%@_LoadedModelName", self.appKeyPrefix]];
    NSString* name = (savedName && [local containsObject:savedName]) ? savedName : local.firstObject;
    if (!name) return nil;

    __block NSString* path = nil;
    [_onboarding withModelsDirectory:^(NSURL* modelsDir) {
        std::string found = magentart::paths::find_mlxfn_in_dir([modelsDir URLByAppendingPathComponent:name].path.UTF8String);
        if (!found.empty()) path = [NSString stringWithUTF8String:found.c_str()];
    }];
    return path;
}

- (void)handleLoadModel {
    NSOpenPanel* panel = [NSOpenPanel openPanel];
    [panel setCanChooseFiles:YES];
    [panel setCanChooseDirectories:YES];
    [panel setMessage:@"Select the directory containing your model, or the .mlxfn file."];

    void (^completionBlock)(NSModalResponse) = ^(NSModalResponse result) {
        if (result != NSModalResponseOK) return;
        NSURL* url = [panel URL];
        if (!url) return;

        dispatch_async(dispatch_get_main_queue(), ^{
            RealtimeRunner* engine = self.engine;
            if (!engine) return;

            NSString* path = url.path;
            BOOL isDir = NO;
            [[NSFileManager defaultManager] fileExistsAtPath:path isDirectory:&isDir];

            NSString* mlxfnPath = nil;
            if (isDir) {
                NSArray *contents = [[NSFileManager defaultManager] contentsOfDirectoryAtPath:path error:nil];
                for (NSString *file in contents) {
                    if ([file hasSuffix:@".mlxfn"]) {
                        mlxfnPath = [path stringByAppendingPathComponent:file];
                        break;
                    }
                }
            } else if ([path hasSuffix:@".mlxfn"]) {
                mlxfnPath = path;
            }

            if (!mlxfnPath) {
                [self sendStateUpdate:@{@"modelName": @"No .mlxfn found"}];
                return;
            }

            [self loadModelAtPath:mlxfnPath];
        });
    };

    if (self.view.window) {
        [panel beginSheetModalForWindow:self.view.window completionHandler:completionBlock];
    } else {
        [panel beginWithCompletionHandler:completionBlock];
    }
}

- (void)handleListLocalModels {
    [_onboarding sendLocalModels];
}

- (void)handleSelectModel:(NSString*)modelName {
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!self.engine) return;

        [self->_onboarding withModelsDirectory:^(NSURL* modelsDir) {
            NSURL* modelURL = [modelsDir URLByAppendingPathComponent:modelName];
            NSString* path = modelURL.path;
            BOOL isDir = NO;
            [[NSFileManager defaultManager] fileExistsAtPath:path isDirectory:&isDir];

            NSString* mlxfnPath = nil;
            if ([path hasSuffix:@".mlxfn"]) {
                mlxfnPath = path;
            } else if (isDir) {
                std::string dirPathStr = path.UTF8String;
                std::string foundMlxfn = magentart::paths::find_mlxfn_in_dir(dirPathStr);
                if (!foundMlxfn.empty()) {
                    mlxfnPath = [NSString stringWithUTF8String:foundMlxfn.c_str()];
                }
            }

            if (!mlxfnPath) {
                [self sendStateUpdate:@{@"modelName": @"No .mlxfn found"}];
                return;
            }

            [self loadModelAtPath:mlxfnPath];
            NSString* loadedModelKey = [NSString stringWithFormat:@"%@_LoadedModelName", self.appKeyPrefix];
            [[NSUserDefaults standardUserDefaults] setObject:modelName forKey:loadedModelKey];
        }];
    });
}

- (void)handleLoadAudioPrompt:(int)index {
    NSOpenPanel* panel = [NSOpenPanel openPanel];
    [panel setCanChooseFiles:YES];
    [panel setCanChooseDirectories:NO];
    [panel setAllowedContentTypes:@[[UTType typeWithIdentifier:@"public.audio"]]];
    [panel setMessage:@"Select an audio file for the prompt"];

    void (^completionBlock)(NSModalResponse) = ^(NSModalResponse result) {
        if (result != NSModalResponseOK) return;
        NSURL* url = [panel URL];
        if (!url) return;

        dispatch_async(dispatch_get_main_queue(), ^{
            RealtimeRunner* engine = self.engine;
            if (!engine) return;

            NSString* filename = url.lastPathComponent;
            std::vector<float> samples;
            BOOL readSuccess = MagentaReadAudioPromptSamples(url, samples);
            if (readSuccess) {
                engine->set_audio_prompt_samples(index, filename.UTF8String, samples.data(), samples.size());
            }

            [self sendStateUpdate:@{
                @"prompt": readSuccess ? filename : @"Error: Load failed",
                @"isAudioPrompt": @(readSuccess),
                @"audioPromptIndex": @(index),
            }];
        });
    };

    if (self.view.window) {
        [panel beginSheetModalForWindow:self.view.window completionHandler:completionBlock];
    } else {
        [panel beginWithCompletionHandler:completionBlock];
    }
}

- (void)handleClearAudioPrompt:(int)index {
    if (self.engine) {
        self.engine->set_audio_prompt(index, "");
    }
    // The engine has no prompt now, so the UI's re-send of the last text
    // mustn't be skipped as unchanged.
    _lastSentTexts.clear();
    NSString* promptKey = [NSString stringWithFormat:@"%@_Prompt", self.appKeyPrefix];
    NSString* savedPrompt = [[NSUserDefaults standardUserDefaults] stringForKey:promptKey];
    [self sendStateUpdate:@{
        @"prompt": _currentPromptText ?: (savedPrompt ?: (self.defaultPrompt ?: @"funky bass guitar")),
        @"isAudioPrompt": @NO,
    }];
}

- (void)handleDeleteModel:(NSString *)modelName {
    dispatch_async(dispatch_get_main_queue(), ^{
        [self->_onboarding withModelsDirectory:^(NSURL* modelsDir) {
            NSURL* modelURL = [modelsDir URLByAppendingPathComponent:modelName];
            NSString* path = modelURL.path;

            NSError *error = nil;
            [[NSFileManager defaultManager] removeItemAtPath:path error:&error];
            if (error) {
                NSLog(@"%@: Failed to delete model %@: %@", self.appKeyPrefix, modelName, error.localizedDescription);
            } else {
                NSLog(@"%@: Successfully deleted model %@", self.appKeyPrefix, modelName);
                [self handleListLocalModels];
            }
        }];
    });
}

// ─── Subclass Extension Hooks ────────────────────────────────────────────────

- (void)populateInitialState:(NSMutableDictionary*)state {
}

- (void)collectMetricsState:(NSMutableDictionary*)stateUpdate {
}

- (void)didLoadModelSuccessfully:(NSString*)mlxfnPath {
}

- (NSString*)transformPromptText:(NSString*)text {
    return text ?: @"";
}

- (void)didUpdatePrompts:(NSArray*)prompts {
    if (prompts.count > 0) {
        NSDictionary* p0 = prompts[0];
        NSString* prompt = p0[@"text"];
        if ([prompt isKindOfClass:[NSString class]]) {
            self.currentPromptText = prompt;
            NSString* promptKey = [NSString stringWithFormat:@"%@_Prompt", self.appKeyPrefix];
            [[NSUserDefaults standardUserDefaults] setObject:prompt forKey:promptKey];
        }
    }
}

@end

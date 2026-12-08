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

#import "JamAppController.h"
#import "../common/objc/MagentaSettings.h"
#include "../common/cpp/magenta_paths.h"

@implementation JamAppController

- (instancetype)initWithNibName:(NSNibName)nibNameOrNil bundle:(NSBundle *)nibBundleOrNil {
    if (self = [super initWithNibName:nibNameOrNil bundle:nibBundleOrNil]) {
        [self setupJamDefaults];
    }
    return self;
}

- (instancetype)initWithCoder:(NSCoder *)coder {
    if (self = [super initWithCoder:coder]) {
        [self setupJamDefaults];
    }
    return self;
}

- (instancetype)init {
    if (self = [super initWithNibName:nil bundle:nil]) {
        [self setupJamDefaults];
    }
    return self;
}

- (void)setupJamDefaults {
    self.initialViewSize = NSMakeSize(850, 605);
    self.defaultPrompt = @"";
    self.appKeyPrefix = @"Jam";
    self.uiDirectoryName = @"jam_ui";
    self.devServerPort = 62421;
    self.connectedSources = [NSMutableSet set];
}

// ─── Subclass Customization Hooks ────────────────────────────────────────────

- (void)populateInitialState:(NSMutableDictionary*)state {
    if (self.cfgNotesSliderValue) {
        state[@"params"][@"cfgnotesuser"] = @(self.cfgNotesSliderValue->load(std::memory_order_relaxed));
    }

    state[@"solomode"] = @(self.soloMode ? self.soloMode->load(std::memory_order_relaxed) : NO);

    NSString* savedPrompt = [[NSUserDefaults standardUserDefaults] stringForKey:@"Jam_Prompt"];
    state[@"prompt"] = savedPrompt ?: @"";

    NSNumber* savedRockerIndex = [[NSUserDefaults standardUserDefaults] objectForKey:@"Jam_RockerIndex"];
    if (savedRockerIndex) state[@"savedRockerIndex"] = savedRockerIndex;

    NSArray* savedHistory = [[NSUserDefaults standardUserDefaults] arrayForKey:@"Jam_PromptHistory"];
    if (savedHistory) {
        state[@"savedPromptHistory"] = savedHistory;
        state[@"savedHistoryIndex"] = [[NSUserDefaults standardUserDefaults] objectForKey:@"Jam_HistoryIndex"] ?: @0;
    }

    NSString* searchPath = [[NSUserDefaults standardUserDefaults] stringForKey:@"MagentaRT_ModelFolderPath"];
    if (!searchPath) {
        searchPath = [NSString stringWithUTF8String:magentart::paths::get_models_dir().c_str()];
    }
    state[@"downloadPath"] = searchPath;

    NSInteger savedEndpoint = [[NSUserDefaults standardUserDefaults] integerForKey:@"Jam_SelectedMidiEndpoint"];
    if (![[NSUserDefaults standardUserDefaults] objectForKey:@"Jam_SelectedMidiEndpoint"]) {
        savedEndpoint = 0;
    }
    [self selectMidiInput:(uint32_t)savedEndpoint];
    state[@"computerKeyboardMidi"] = @([[NSUserDefaults standardUserDefaults] boolForKey:@"Jam_ComputerKeyboardMidi"]);
    [self handleMIDIStructureChanged];
}

- (void)collectMetricsState:(NSMutableDictionary*)stateUpdate {
    JamSharedState* shared = self.sharedState;
    if (!shared) return;

    // Send MIDI active notes
    NSMutableArray* notes = [NSMutableArray array];
    for (int i = 0; i < 128; i++) {
        if (shared->midiNotes[i].load(std::memory_order_relaxed)) {
            [notes addObject:@(i)];
        }
    }
    stateUpdate[@"activeNotes"] = notes;

    // Send stereo audio levels
    float pL = 0.0f;
    float pR = 0.0f;
    shared->levelProcessor.read_and_reset_peaks(pL, pR);
    stateUpdate[@"audioLevels"] = @{
        @"left": @(pL),
        @"right": @(pR)
    };
}

/// Solo asks the model for a solo instrument by prefixing the prompt; an empty
/// prompt asks for silence.
- (NSString*)transformPromptText:(NSString*)text {
    NSString* clean = [text ?: @"" stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    if (clean.length == 0) return @"silence";
    BOOL isSolo = self.soloMode ? self.soloMode->load(std::memory_order_relaxed) : YES;
    return isSolo ? [NSString stringWithFormat:@"SOLO %@", clean] : clean;
}

- (void)didLoadModelSuccessfully:(NSString*)mlxfnPath {
    std::vector<float> weights = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    self.engine->set_blend_weights(weights.data(), (int)weights.size());
}

- (void)notifyModelLoaded:(NSString*)modelName {
    self.currentModelName = modelName;

    dispatch_async(dispatch_get_main_queue(), ^{
        NSMutableDictionary* state = [NSMutableDictionary dictionary];
        state[@"modelName"] = modelName;

        NSMutableDictionary* params = [NSMutableDictionary dictionary];
        MagentaParamAddress addresses[] = {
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
        for (int addr : addresses) {
            NSString* key = [MagentaSettings paramKeyForAddress:addr];
            if (!key) continue;
            float rawVal = [self readParamFromEngine:addr];
            params[key] = [MagentaSettings paramIsBool:addr] ? @(rawVal > 0.5) : @(rawVal);
            self.lastParams[key] = params[key];
        }
        if (self.cfgNotesSliderValue) {
            params[@"cfgnotesuser"] = @(self.cfgNotesSliderValue->load(std::memory_order_relaxed));
        }
        state[@"params"] = params;

        if (self.engine) {
            NSString* promptToUse = self.currentPromptText.length > 0
                ? self.currentPromptText
                : ([[NSUserDefaults standardUserDefaults] stringForKey:@"Jam_Prompt"] ?: @"");
            std::vector<std::string> texts = {[self transformPromptText:promptToUse].UTF8String, "", "", "", "", ""};
            std::vector<float> weights = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            self.engine->set_text_prompts(texts, weights);
            self.engine->set_blend_weights(weights.data(), (int)weights.size());
            self.currentPromptText = promptToUse;
            state[@"prompt"] = promptToUse;
        }

        [self sendStateUpdate:state];
    });
}

- (BOOL)handleScriptMessage:(NSString*)type body:(NSDictionary*)body {
    if ([type isEqualToString:@"setSoloMode"]) {
        NSNumber* valueVal = body[@"value"];
        if (valueVal) {
            BOOL solo = valueVal.boolValue;
            if (self.soloMode) {
                self.soloMode->store(solo, std::memory_order_relaxed);
            }
            [[NSUserDefaults standardUserDefaults] setBool:solo forKey:@"Jam_SoloMode"];
        }
        return YES;
    }
    else if ([type isEqualToString:@"savePromptHistory"]) {
        NSArray* history = body[@"history"];
        NSNumber* index = body[@"index"];
        if (history) [[NSUserDefaults standardUserDefaults] setObject:history forKey:@"Jam_PromptHistory"];
        if (index) [[NSUserDefaults standardUserDefaults] setObject:index forKey:@"Jam_HistoryIndex"];
        return YES;
    }
    else if ([type isEqualToString:@"saveRockerIndex"]) {
        NSNumber* value = body[@"value"];
        if (value) {
            [[NSUserDefaults standardUserDefaults] setObject:value forKey:@"Jam_RockerIndex"];
        }
        return YES;
    }
    else if ([type isEqualToString:@"selectMidiSource"]) {
        NSNumber* endpointVal = body[@"endpoint"];
        if (endpointVal) {
            uint32_t endpoint = endpointVal.unsignedIntValue;
            [self selectMidiInput:endpoint];
        }
        return YES;
    }
    else if ([type isEqualToString:@"kbdNote"]) {
        NSNumber* noteVal = body[@"note"];
        NSNumber* onVal = body[@"on"];
        if (!noteVal || !onVal || !self.engine) return YES;
        uint8_t note = (uint8_t)MIN(127, MAX(0, noteVal.intValue));
        BOOL on = onVal.boolValue;
        if (on) {
            self.engine->set_note_on(note);
            if (self.sharedState) self.sharedState->noteOn(note);
        } else {
            self.engine->set_note_off(note);
            if (self.sharedState) self.sharedState->noteOff(note);
        }
        return YES;
    }
    return NO;
}

- (void)setComputerKeyboardMidiEnabled:(BOOL)enabled {
    [[NSUserDefaults standardUserDefaults] setBool:enabled forKey:@"Jam_ComputerKeyboardMidi"];
    [self sendStateUpdate:@{@"computerKeyboardMidi": @(enabled)}];
}

// ─── MIDI management ──────────────────────────────────────────────────────────

- (NSArray<NSDictionary*>*)getMIDISourcesList {
    NSMutableArray* sources = [NSMutableArray array];
    ItemCount sourceCount = MIDIGetNumberOfSources();
    for (ItemCount i = 0; i < sourceCount; ++i) {
        MIDIEndpointRef src = MIDIGetSource(i);
        CFStringRef cfName = NULL;
        MIDIObjectGetStringProperty(src, kMIDIPropertyDisplayName, &cfName);
        NSString* name = cfName ? (__bridge_transfer NSString*)cfName : @"Unknown MIDI Source";
        BOOL connected = [self.connectedSources containsObject:@((uint32_t)src)];
        [sources addObject:@{
            @"name": name,
            @"endpoint": @((uint32_t)src),
            @"connected": @(connected)
        }];
    }
    return sources;
}

- (void)handleMIDIStructureChanged {
    NSArray* sources = [self getMIDISourcesList];

    BOOL connectedSourceStillExists = NO;
    for (NSNumber* srcNum in [self.connectedSources allObjects]) {
        uint32_t endpoint = [srcNum unsignedIntValue];
        for (NSDictionary* srcInfo in sources) {
            if ([srcInfo[@"endpoint"] unsignedIntValue] == endpoint) {
                connectedSourceStillExists = YES;
                break;
            }
        }
    }

    if (self.connectedSources.count > 0 && !connectedSourceStillExists) {
        [self selectMidiInput:0];
        return;
    }

    [self sendStateUpdate:@{@"midiSources": sources}];
}

- (void)selectMidiInput:(uint32_t)selectedEndpoint {
    if (!self.connectedSources) {
        self.connectedSources = [NSMutableSet set];
    }

    if (self.midiInputPort) {
        for (NSNumber* srcNum in [self.connectedSources allObjects]) {
            MIDIEndpointRef endpoint = (MIDIEndpointRef)[srcNum unsignedIntValue];
            MIDIPortDisconnectSource(self.midiInputPort, endpoint);
        }
    }
    [self.connectedSources removeAllObjects];

    if (selectedEndpoint == 0) {
        [self setComputerKeyboardMidiEnabled:YES];
    } else {
        [self setComputerKeyboardMidiEnabled:NO];
        BOOL success = NO;
        if (selectedEndpoint != 0xFFFFFFFF && self.midiInputPort) {
            MIDIEndpointRef endpoint = (MIDIEndpointRef)selectedEndpoint;
            if (MIDIPortConnectSource(self.midiInputPort, endpoint, NULL) == noErr) {
                [self.connectedSources addObject:@(selectedEndpoint)];
                success = YES;
            }
        }
        if (!success) {
            [self setComputerKeyboardMidiEnabled:YES];
            selectedEndpoint = 0;
        }
    }

    [[NSUserDefaults standardUserDefaults] setInteger:selectedEndpoint forKey:@"Jam_SelectedMidiEndpoint"];
    [self handleMIDIStructureChanged];
}

@end

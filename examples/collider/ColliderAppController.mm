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

#import "ColliderAppController.h"
#import "../common/objc/MagentaSettings.h"

@implementation ColliderAppController

- (instancetype)initWithNibName:(NSNibName)nibNameOrNil bundle:(NSBundle *)nibBundleOrNil {
    if (self = [super initWithNibName:nibNameOrNil bundle:nibBundleOrNil]) {
        [self setupColliderDefaults];
    }
    return self;
}

- (instancetype)initWithCoder:(NSCoder *)coder {
    if (self = [super initWithCoder:coder]) {
        [self setupColliderDefaults];
    }
    return self;
}

- (instancetype)init {
    if (self = [super initWithNibName:nil bundle:nil]) {
        [self setupColliderDefaults];
    }
    return self;
}

- (void)setupColliderDefaults {
    self.initialViewSize = NSMakeSize(700, 505);
    self.defaultPrompt = @"funky bass guitar";
    self.appKeyPrefix = @"Collider";
    self.uiDirectoryName = @"collider_ui";
    self.devServerPort = 62419;
}

// ─── Subclass Customization Hooks ────────────────────────────────────────────

- (void)populateInitialState:(NSMutableDictionary*)state {
    // Restore saved prompt history
    NSArray* savedHistory = [[NSUserDefaults standardUserDefaults] arrayForKey:@"Collider_PromptHistory"];
    if (savedHistory) {
        state[@"savedPromptHistory"] = savedHistory;
        state[@"savedHistoryIndex"] = [[NSUserDefaults standardUserDefaults] objectForKey:@"Collider_HistoryIndex"] ?: @0;
    }

    NSNumber* savedPalette = [[NSUserDefaults standardUserDefaults] objectForKey:@"Collider_PaletteIndex"];
    if (savedPalette) state[@"savedPaletteIndex"] = savedPalette;

    state[@"computerKeyboardMidi"] = @([[NSUserDefaults standardUserDefaults] boolForKey:@"Collider_ComputerKeyboardMidi"]);
}

- (void)collectMetricsState:(NSMutableDictionary*)stateUpdate {
    ColliderSharedState* shared = self.sharedState;
    if (!shared) return;

    // Send MIDI active notes every frame
    NSMutableArray* notes = [NSMutableArray array];
    for (int i = 0; i < 128; i++) {
        if (shared->midiNotes[i].load(std::memory_order_relaxed)) {
            [notes addObject:@(i)];
        }
    }
    stateUpdate[@"activeNotes"] = notes;

    // Send audio waveform peak level every frame
    int head = shared->vizHead.load(std::memory_order_acquire);
    static constexpr int WINDOW = 2048; // ~42ms at 48kHz
    float peak = 0;
    for (int i = 0; i < WINDOW; i++) {
        int idx = (head - WINDOW + i + ColliderSharedState::VIZ_BUF_SIZE) % ColliderSharedState::VIZ_BUF_SIZE;
        float v = fabsf(shared->vizRing[idx]);
        if (v > peak) peak = v;
    }
    stateUpdate[@"audioLevel"] = @(peak);
}

- (BOOL)handleScriptMessage:(NSString*)type body:(NSDictionary*)body {
    if ([type isEqualToString:@"savePromptHistory"]) {
        NSArray* history = body[@"history"];
        NSNumber* index = body[@"index"];
        NSNumber* palette = body[@"paletteIndex"];
        if (history) [[NSUserDefaults standardUserDefaults] setObject:history forKey:@"Collider_PromptHistory"];
        if (index) [[NSUserDefaults standardUserDefaults] setObject:index forKey:@"Collider_HistoryIndex"];
        if (palette) [[NSUserDefaults standardUserDefaults] setObject:palette forKey:@"Collider_PaletteIndex"];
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
    [[NSUserDefaults standardUserDefaults] setBool:enabled forKey:@"Collider_ComputerKeyboardMidi"];
    [self sendStateUpdate:@{@"computerKeyboardMidi": @(enabled)}];
}

@end

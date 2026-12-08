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

#import "MagentaSettings.h"

using magentart::core::RealtimeRunner;

@implementation MagentaSettings

+ (NSString*)paramKeyForAddress:(int)address {
    switch ((MagentaParamAddress)address) {
        case MagentaParamTemperature: return @"temperature";
        case MagentaParamTopK: return @"topk";
        case MagentaParamCfgMusicCoCa: return @"cfgmusiccoca";
        case MagentaParamCfgNotes: return @"cfgnotes";
        case MagentaParamVolume: return @"volume";
        case MagentaParamMute: return @"mute";
        case MagentaParamUnmaskWidth: return @"unmaskwidth";
        case MagentaParamBufferSize: return @"buffersize";
        case MagentaParamLatencyComp: return @"latencycomp";
        case 10: return @"cursor_x";
        case 11: return @"cursor_y";
        case 12: return @"falloff";
        case MagentaParamResetState: return @"resetstate";
        case MagentaParamBypass: return @"bypass";
        case MagentaParamDrumless: return @"drumless";
        case MagentaParamMidiGate: return @"midigate";
        case MagentaParamOnsetMode: return @"onsetmode";
        case MagentaParamSeedRotation: return @"seedrotation";
        case MagentaParamCfgDrums: return @"cfgdrums";
        default:
            if (address >= 13 && address <= 30) {
                int idx = (address - 13) / 3;
                int type = (address - 13) % 3;
                if (type == 0) return [NSString stringWithFormat:@"prompt%d_x", idx];
                else if (type == 1) return [NSString stringWithFormat:@"prompt%d_y", idx];
                else return [NSString stringWithFormat:@"prompt%d_exists", idx];
            }
            if (address >= 33 && address <= 38) {
                return [NSString stringWithFormat:@"pca_coeff_%d", address - 33];
            }
            return nil;
    }
}

+ (BOOL)paramIsBool:(int)address {
    if (address == MagentaParamMute || address == MagentaParamLatencyComp ||
        address == MagentaParamResetState || address == MagentaParamBypass ||
        address == MagentaParamDrumless || address == MagentaParamMidiGate ||
        address == MagentaParamOnsetMode) return YES;
    if (address >= 13 && address <= 30 && ((address - 13) % 3 == 2)) return YES;
    return NO;
}

+ (BOOL)shouldPersistParam:(int)address {
    return (address >= 0 && address <= 9 && address != 2) || address == 39 || address == 48;
}

/// Jam and Collider start every launch at the default sampling settings.
+ (BOOL)isSessionOnlyParam:(int)address prefix:(NSString*)prefix {
    if (address != MagentaParamTemperature && address != MagentaParamTopK) return NO;
    return [prefix isEqualToString:@"Jam"] || [prefix isEqualToString:@"Collider"];
}

+ (NSString*)defaultsKeyForParamKey:(NSString*)key prefix:(NSString*)prefix {
    return [NSString stringWithFormat:@"%@_Param_%@", prefix, key];
}

+ (void)saveParamValue:(float)value forKey:(NSString*)key prefix:(NSString*)prefix {
    if (!key || !prefix) return;
    [[NSUserDefaults standardUserDefaults] setFloat:value forKey:[self defaultsKeyForParamKey:key prefix:prefix]];
}

+ (NSNumber*)savedParamValueForKey:(NSString*)key prefix:(NSString*)prefix {
    if (!key || !prefix) return nil;
    id value = [[NSUserDefaults standardUserDefaults] objectForKey:[self defaultsKeyForParamKey:key prefix:prefix]];
    return [value isKindOfClass:[NSNumber class]] ? value : nil;
}

+ (void)applyParamToEngine:(RealtimeRunner*)engine
                   address:(int)address
                     value:(float)value
              prefixString:(NSString*)prefixString {
    if (!engine) return;

    if (address == MagentaParamTemperature) engine->set_temperature(value);
    else if (address == MagentaParamTopK) engine->set_top_k((int)value);
    else if (address == MagentaParamCfgMusicCoCa) engine->set_cfg_musiccoca(value);
    else if (address == MagentaParamCfgNotes) engine->set_cfg_notes(value);
    else if (address == MagentaParamVolume) engine->set_volume_db(value);
    else if (address == MagentaParamMute) engine->set_mute(value > 0.5f);
    else if (address == MagentaParamUnmaskWidth) engine->set_unmask_width((int)value);
    else if (address == MagentaParamBufferSize) {
        size_t cap = 8192;
        if (value < 0.5f) cap = 2048;
        else if (value < 1.5f) cap = 4096;
        engine->set_buffer_size(cap);
    }
    else if (address == MagentaParamLatencyComp) engine->set_latency_comp(value > 0.5f);
    else if (address >= 10 && address <= 15) engine->set_blend_weight(address - 10, value);
    else if (address == MagentaParamResetState) { if (value > 0.5f) engine->trigger_reset(); }
    else if (address == MagentaParamBypass) engine->set_bypass(value > 0.5f);
    else if (address >= 33 && address <= 38) {
        engine->set_pca_coeff(address - 33, value);
    }
    else if (address == MagentaParamDrumless) engine->set_drumless(value > 0.5f);
    else if (address == MagentaParamMidiGate) engine->set_midi_gate_enabled(value > 0.5f);
    else if (address == MagentaParamOnsetMode) engine->set_onset_mode(value > 0.5f);
    else if (address == MagentaParamCfgDrums) engine->set_cfg_drums(value);

    if ([self shouldPersistParam:address] && ![self isSessionOnlyParam:address prefix:prefixString]) {
        [self saveParamValue:value forKey:[self paramKeyForAddress:address] prefix:prefixString];
    }
}

+ (float)readParamFromEngine:(RealtimeRunner*)engine
                     address:(int)address {
    if (!engine) return 0;

    if (address == MagentaParamTemperature) return engine->get_temperature();
    else if (address == MagentaParamTopK) return (float)engine->get_top_k();
    else if (address == MagentaParamCfgMusicCoCa) return engine->get_cfg_musiccoca();
    else if (address == MagentaParamCfgNotes) return engine->get_cfg_notes();
    else if (address == MagentaParamVolume) return engine->get_volume_db();
    else if (address == MagentaParamMute) return engine->get_mute() ? 1.0f : 0.0f;
    else if (address == MagentaParamUnmaskWidth) return (float)engine->get_unmask_width();
    else if (address == MagentaParamBufferSize) {
        size_t cap = engine->get_buffer_size();
        if (cap <= 2048) return 0.0f;
        if (cap <= 4096) return 1.0f;
        return 2.0f;
    }
    else if (address == MagentaParamLatencyComp) return engine->get_latency_comp() ? 1.0f : 0.0f;
    else if (address >= 10 && address <= 15) return engine->get_blend_weight(address - 10);
    else if (address == MagentaParamResetState) return 0.0f;
    else if (address == MagentaParamBypass) return engine->get_bypass() ? 1.0f : 0.0f;
    else if (address >= 33 && address <= 38) {
        return engine->get_pca_coeff(address - 33);
    }
    else if (address == MagentaParamDrumless) return engine->get_drumless() ? 1.0f : 0.0f;
    else if (address == MagentaParamMidiGate) return engine->get_midi_gate_enabled() ? 1.0f : 0.0f;
    else if (address == MagentaParamOnsetMode) return engine->get_onset_mode() ? 1.0f : 0.0f;
    else if (address == MagentaParamCfgDrums) return engine->get_cfg_drums();
    return 0.0f;
}

+ (void)restoreSavedParams:(RealtimeRunner*)engine
              prefixString:(NSString*)prefixString {
    float cfgNotes = [prefixString isEqualToString:@"Collider"] ? kColliderDefaultCfgNotes : kMagentaDefaultCfgNotes;
    float cfgMusicCoCa = [prefixString isEqualToString:@"Collider"] ? kColliderDefaultCfgMusicCoCa : kMagentaDefaultCfgMusicCoCa;
    [self restoreSavedParams:engine
                prefixString:prefixString
                    cfgNotes:cfgNotes
                cfgMusicCoCa:cfgMusicCoCa];
}

+ (void)restoreSavedParams:(RealtimeRunner*)engine
              prefixString:(NSString*)prefixString
                  cfgNotes:(float)cfgNotes
              cfgMusicCoCa:(float)cfgMusicCoCa {
    for (int i = 0; i <= 100; i++) {
        if (![self shouldPersistParam:i]) continue;
        NSString* key = [self paramKeyForAddress:i];
        if (!key) continue;
        NSNumber* saved = [self isSessionOnlyParam:i prefix:prefixString]
            ? nil
            : [self savedParamValueForKey:key prefix:prefixString];
        if (saved) {
            float value = saved.floatValue;
            [self applyParamToEngine:engine address:i value:value prefixString:prefixString];
        } else {
            float value = 0.0f;
            if (i == MagentaParamTemperature) value = kMagentaDefaultTemperature;
            else if (i == MagentaParamTopK) value = kMagentaDefaultTopK;
            else if (i == MagentaParamCfgMusicCoCa) value = cfgMusicCoCa;
            else if (i == MagentaParamCfgNotes) value = cfgNotes;
            else if (i == MagentaParamVolume) value = kMagentaDefaultVolume;
            else if (i == MagentaParamUnmaskWidth) value = kMagentaDefaultUnmaskWidth;
            else if (i == MagentaParamBufferSize) value = [prefixString isEqualToString:@"Collider"] ? kColliderDefaultBufferSize : kMagentaDefaultBufferSize;
            else if (i == MagentaParamCfgDrums) value = kMagentaDefaultCfgDrums;

            [self applyParamToEngine:engine address:i value:value prefixString:prefixString];
        }
    }
}

+ (void)resetDefaultsOnEngine:(RealtimeRunner*)engine
                 prefixString:(NSString*)prefixString
                     cfgNotes:(float)cfgNotes
                 cfgMusicCoCa:(float)cfgMusicCoCa {
    [self applyParamToEngine:engine address:MagentaParamTemperature  value:kMagentaDefaultTemperature prefixString:prefixString];
    [self applyParamToEngine:engine address:MagentaParamTopK        value:kMagentaDefaultTopK        prefixString:prefixString];
    [self applyParamToEngine:engine address:MagentaParamCfgMusicCoCa value:cfgMusicCoCa               prefixString:prefixString];
    [self applyParamToEngine:engine address:MagentaParamCfgNotes     value:cfgNotes                   prefixString:prefixString];
    [self applyParamToEngine:engine address:MagentaParamVolume       value:kMagentaDefaultVolume      prefixString:prefixString];
    [self applyParamToEngine:engine address:MagentaParamMute         value:0.0f                       prefixString:prefixString]; // mute off
    [self applyParamToEngine:engine address:MagentaParamUnmaskWidth  value:kMagentaDefaultUnmaskWidth prefixString:prefixString];
    float bufferSize = [prefixString isEqualToString:@"Collider"] ? kColliderDefaultBufferSize : kMagentaDefaultBufferSize;
    [self applyParamToEngine:engine address:MagentaParamBufferSize   value:bufferSize                 prefixString:prefixString];
    [self applyParamToEngine:engine address:MagentaParamDrumless     value:0.0f                       prefixString:prefixString]; // drumless off
    [self applyParamToEngine:engine address:MagentaParamCfgDrums     value:kMagentaDefaultCfgDrums    prefixString:prefixString];
}

+ (void)resetDefaultsOnEngine:(RealtimeRunner*)engine
                 prefixString:(NSString*)prefixString {
    [self resetDefaultsOnEngine:engine
                   prefixString:prefixString
                       cfgNotes:kMagentaDefaultCfgNotes
                   cfgMusicCoCa:kMagentaDefaultCfgMusicCoCa];
}

@end

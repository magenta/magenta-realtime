#import "HelloA2aAUController.h"
#import "HelloA2aParams.h"
#import "MagentaBaseWebView.h"
#include "HelloA2aHostAudio.h"
#include <algorithm>
#include <cmath>
#include <utility>

using hello_a2a::HelloA2aProcessor;

/// Params that loading a prompt resets, so a restore sets them again after it.
static NSArray<NSNumber*>* promptParams() {
    static NSArray* params = @[
        @(A2aParamTargetRole), @(A2aParamStyleVariant), @(A2aParamStyleSubVariant), @(A2aParamStyleSubSubVariant),
    ];
    return params;
}

/// Params Mirror sets, through native routing that a model's loading decides
/// (`mirrorGuided`): a restore sets Mirror again once it has loaded.
static NSArray<NSNumber*>* mirrorParams() {
    static NSArray* params = @[@(A2aParamLiveInputStyle), @(A2aParamCoarseStyle), @(A2aParamFineStyle)];
    return params;
}

/// Messages that set the prompt, or set Mirror's params other than through
/// Mirror, from the UI or the parameters.
static NSArray<NSString*>* promptMessages() {
    static NSArray* types = @[@"selectPreset", @"stepPreset", @"textPrompt", @"loadAudioPrompt", @"clearPrompt"];
    return types;
}

static NSArray<NSString*>* mirrorParamMessages() {
    static NSArray* types = @[@"setCoarseStyle", @"setFineStyle", @"toggleStyleLink", @"resetGenerationParams"];
    return types;
}

/// Params a project neither saves nor restores: the silence countdown's, and
/// the input channels, which the DAW routes (`useTrackChannels`).
static NSArray<NSNumber*>* unsavedParams() {
    static NSArray* params = @[@(A2aParamForceSilence), @(A2aParamInputChannelMode)];
    return params;
}

@interface HelloA2aAUController ()
@property (atomic, copy, readwrite) NSDictionary* projectState;
@property (atomic, readwrite) NSTimeInterval hostLatency;
@end

@implementation HelloA2aAUController {
    std::shared_ptr<HelloA2aProcessor> _processorOwner;
    std::shared_ptr<HelloA2aHostAudio> _host;
    // Runs with its window closed.
    BOOL _started;
    // Follows the host.
    BOOL _transportMoving;
    uint32_t _formatGeneration;
    // Saves with the project: whether a restore is in progress, and what's
    // still to apply once the model allows.
    BOOL _restoring;
    NSString* _restoreModel;
    NSDictionary* _restorePrompt;
    NSDictionary* _restorePromptParams;
    NSDictionary* _restoreMirror;
}

- (instancetype)initWithProcessor:(std::shared_ptr<HelloA2aProcessor>)processor
                        hostAudio:(std::shared_ptr<HelloA2aHostAudio>)hostAudio {
    // A plugin has no command line.
    if (self = [super initWithProcessor:processor.get() launchOptions:HelloA2aLaunchOptions()]) {
        _processorOwner = std::move(processor);
        _host = std::move(hostAudio);
        self.hostMode = @"auv3";
        self.tickWhileHidden = YES;
        [self useTrackChannels];
    }
    return self;
}

// ─── The app's hooks ─────────────────────────────────────────────────────────
// Each runs the app's own code, plus the changes below that need it.

- (void)shutdown {
    self.tickWhileHidden = NO;
    [super shutdown];
}

- (void)viewDidAppear {
    [super viewDidAppear];
    [self keepWebViewPainting];
}

/// The page posted `uiReady`.
- (void)uiDidBecomeReady {
    _started = YES;
    [super uiDidBecomeReady];
}

- (BOOL)handleScriptMessage:(NSString*)type body:(NSDictionary*)body {
    [self keepNewerThanRestore:type body:body];
    return [super handleScriptMessage:type body:body];
}

- (void)userContentController:(WKUserContentController*)controller didReceiveScriptMessage:(WKScriptMessage*)message {
    if (self.uiMessageHandler && [message.body isKindOfClass:[NSDictionary class]]) self.uiMessageHandler(message.body);
    [super userContentController:controller didReceiveScriptMessage:message];
}

- (void)tick {
    [super tick];
    [self followHostTransport];
    [self refreshDevicesIfFormatChanged];
    [self continueRestore];
    NSDictionary* params = [self paramsState];
    [self updateHostLatencyWithParams:params];
    [self updateProjectStateWithParams:params];
    if (self.tickHandler) self.tickHandler();
}

// ─── Change: runs with its window closed ─────────────────────────────────────
// The app ticks and loads its start model once its UI is up; a plugin's UI
// may stay closed, or never open. `tickWhileHidden` keeps the tick going
// (the silence countdown, auto-increment, the host's transport).

- (void)startIfNeeded {
    if (_started) return;
    _started = YES;
    [self selectStartModel];
}

// ─── Change: follows the host ────────────────────────────────────────────────
// The DAW's transport plays and stops it, the track stands in for audio
// devices, and the DAW compensates the latency.

/// Play and stop work the Play button, as in MRT2's plugin. With no model
/// chosen yet, playing loads the start model first.
- (void)followHostTransport {
    if (!_host->transport_known.load()) return;
    BOOL moving = _host->transport_moving.load();
    if (moving == _transportMoving) return;
    _transportMoving = moving;
    // Calibration starts and stops playing itself.
    if (self.isCalibrating) return;
    if (moving) [self startIfNeeded];
    [self handleScriptMessage:@"togglePlay" body:@{@"type": @"togglePlay", @"value": @(moving)}];
}

/// The track's channel count can change whenever the host reallocates.
- (void)refreshDevicesIfFormatChanged {
    uint32_t generation = _host->format_generation.load();
    if (generation == _formatGeneration) return;
    _formatGeneration = generation;
    [self handleScriptMessage:@"listDevices" body:@{@"type": @"listDevices"}];
}

/// With the Channel menu hidden (`isAUv3` in the UI), the track's channels
/// come in as the DAW routes them, never a saved selection there's no menu
/// to change. Stereo 1+2 takes a mono track's one channel for both sides.
- (void)useTrackChannels {
    [self applyParam:A2aParamInputChannelMode value:0 persist:NO];
}

/// The delay from the plugin's input to the output aligned with it, when
/// that's positive: the playout cushion less the model's lead over its input
/// that the I/O offset doesn't spend. At low offsets (live playing,
/// calibrated) the model anticipates the round trip and there's nothing to
/// compensate. From 2.8 frames (112 ms) up, at the default cushion, the
/// host's compensation keeps the output in time with pre-recorded tracks. An
/// input file isn't the host's audio, so there's nothing to align with.
- (void)updateHostLatencyWithParams:(NSDictionary*)params {
    double samples = 0.0;
    if (![self isFileInput]) {
        double offset = [params[@(A2aParamIoOffsetFrames).stringValue] doubleValue];
        samples = self.virtualCapacity - (HelloA2aProcessor::kContentLeadFrames - offset) * HelloA2aProcessor::kFrameSamples;
    }
    NSTimeInterval latency = std::round(std::max(0.0, samples)) / 48000.0;
    if (latency == self.hostLatency) return;
    self.hostLatency = latency;
    if (self.hostLatencyChanged) self.hostLatencyChanged();
}

// ─── Change: saves with the project ──────────────────────────────────────────
// The app starts fresh each launch; a plugin comes back with its project.

/// The model, params, prompt and preset group. While a restore is in progress
/// the restored state stands, so saving early doesn't lose it.
- (void)updateProjectStateWithParams:(NSDictionary*)params {
    if (_restoring) return;
    NSMutableDictionary* state = [NSMutableDictionary dictionaryWithObject:@1 forKey:@"version"];
    if (self.modelName.length > 0) state[@"model"] = self.modelName;
    NSMutableDictionary* saved = [params mutableCopy];
    for (NSNumber* index in unsavedParams()) [saved removeObjectForKey:index.stringValue];
    state[@"params"] = saved;
    // Which of the params Mirror was setting.
    state[@"mirrorGuided"] = @(self.mirrorGuided);
    if (self.currentPrompt) state[@"prompt"] = self.currentPrompt;
    // What Next and Previous preset step through.
    state[@"presetGroup"] = @(self.presetGroup);
    if (![state isEqualToDictionary:self.projectState]) self.projectState = state;
}

- (void)restoreProjectState:(NSDictionary*)state {
    if (![state isKindOfClass:[NSDictionary class]]) return;
    _restoring = YES;
    self.projectState = [state copy];

    NSDictionary* params = [state[@"params"] isKindOfClass:[NSDictionary class]] ? state[@"params"] : @{};
    NSMutableDictionary* paramsNow = [params mutableCopy];
    for (NSNumber* index in mirrorParams()) [paramsNow removeObjectForKey:index.stringValue];
    [self applyRestoredParams:paramsNow];
    NSMutableDictionary* promptParamValues = [NSMutableDictionary dictionary];
    for (NSNumber* index in promptParams()) {
        id value = params[index.stringValue];
        if (value) promptParamValues[index.stringValue] = value;
    }
    _restorePromptParams = promptParamValues;
    _restoreMirror = [self mirrorInParams:params guided:[state[@"mirrorGuided"] boolValue]];
    if ([state[@"presetGroup"] isKindOfClass:[NSNumber class]]) {
        [super handleScriptMessage:@"selectPresetGroup" body:@{@"type": @"selectPresetGroup", @"index": state[@"presetGroup"]}];
    }

    // Without a model, one loads as it would for a new instance: when the
    // UI opens or the host plays.
    NSString* model = [state[@"model"] isKindOfClass:[NSString class]] ? state[@"model"] : @"";
    if (model.length > 0) _started = YES;
    _restoreModel = model.length > 0 && ![model isEqualToString:self.modelName] ? model : nil;

    NSDictionary* prompt = [state[@"prompt"] isKindOfClass:[NSDictionary class]] ? state[@"prompt"] : nil;
    _restorePrompt = prompt && ![self isCurrentPrompt:prompt] ? prompt : nil;
    [self continueRestore];
}

/// The model once nothing's loading, then the prompt and Mirror once it has
/// loaded: loading replaces the MusicCoCa engine prompts are encoded with,
/// and decides which params Mirror sets.
- (void)continueRestore {
    if (!_restoring) return;
    if (_restoreModel) {
        if (self.isLoading) return;
        NSString* model = _restoreModel;
        _restoreModel = nil;
        [super handleScriptMessage:@"selectModel" body:@{@"type": @"selectModel", @"name": model}];
        // A model that's no longer downloaded doesn't load; the app's start
        // model does instead.
        [self selectStartModel];
        return;
    }
    if (_restorePrompt || _restoreMirror) {
        if (self.isLoading || self.modelName.length == 0) return;
        NSDictionary* prompt = _restorePrompt;
        NSDictionary* mirror = _restoreMirror;
        _restorePrompt = nil;
        _restoreMirror = nil;
        if (prompt) {
            [self applyRestoredPrompt:prompt];
            [self applyRestoredParams:_restorePromptParams];
        }
        if (mirror) [self applyRestoredMirror:mirror];
    }
    _restoring = NO;
}

/// While a restore waits for the model, a prompt set from the UI or the
/// parameters is newer than the project's, so the restore leaves it be. A
/// Mirror position set then is the one applied once the model has decided
/// what Mirror sets; Mirror's params set otherwise are left be too. The
/// restore's own messages go straight to the app.
- (void)keepNewerThanRestore:(NSString*)type body:(NSDictionary*)body {
    if (!_restoring) return;
    if ([promptMessages() containsObject:type]) _restorePrompt = nil;
    if ([type isEqualToString:@"setMirror"]) {
        if ([body[@"value"] isKindOfClass:[NSNumber class]]) _restoreMirror = @{@"guided": @NO, @"position": body[@"value"]};
    } else if ([mirrorParamMessages() containsObject:type] ||
               ([type isEqualToString:@"param"] && [mirrorParams() containsObject:body[@"index"]])) {
        _restoreMirror = nil;
    }
}

/// Applied, but not saved as the plugin's own settings: another project, or
/// a new instance, starts from those.
- (void)applyRestoredParams:(NSDictionary*)params {
    for (NSString* key in params) {
        NSNumber* value = params[key];
        if (![key isKindOfClass:[NSString class]] || ![value isKindOfClass:[NSNumber class]]) continue;
        if ([unsavedParams() containsObject:@(key.intValue)]) continue;
        [self applyParam:key.intValue value:value.floatValue persist:NO];
    }
}

/// Presets and text prompts. Audio prompts aren't restored: the plugin keeps
/// no access to the file.
- (void)applyRestoredPrompt:(NSDictionary*)prompt {
    NSString* kind = prompt[@"kind"];
    id presetId = prompt[@"id"];
    id text = prompt[@"name"];
    if ([kind isEqual:@"preset"] && [presetId isKindOfClass:[NSString class]]) {
        [super handleScriptMessage:@"selectPreset" body:@{@"type": @"selectPreset", @"id": presetId}];
    } else if ([kind isEqual:@"text"] && [text isKindOfClass:[NSString class]]) {
        [super handleScriptMessage:@"textPrompt" body:@{@"type": @"textPrompt", @"value": text}];
    }
}

- (BOOL)isCurrentPrompt:(NSDictionary*)prompt {
    NSDictionary* current = self.currentPrompt;
    if (![current isKindOfClass:[NSDictionary class]] || ![current[@"kind"] isEqual:prompt[@"kind"]]) return NO;
    NSString* key = [prompt[@"kind"] isEqual:@"preset"] ? @"id" : @"name";
    return [current[key] isEqual:prompt[key]];
}

/// Mirror in saved params: Coarse and Fine Style if it was setting them, and
/// either way its position, 0 the prompt to 1 the input, as the UI shows it.
/// Projects from before Coarse and Fine Style have Live Input Style alone.
- (NSDictionary*)mirrorInParams:(NSDictionary*)params guided:(BOOL)guided {
    NSNumber* live = params[@(A2aParamLiveInputStyle).stringValue];
    NSNumber* coarse = params[@(A2aParamCoarseStyle).stringValue];
    NSNumber* fine = params[@(A2aParamFineStyle).stringValue];
    if (guided && [coarse isKindOfClass:[NSNumber class]] && [fine isKindOfClass:[NSNumber class]]) {
        double position = A2aMirrorPosition(coarse.doubleValue, fine.doubleValue);
        return @{@"guided": @YES, @"coarse": coarse, @"fine": fine, @"position": @(position)};
    }
    return [live isKindOfClass:[NSNumber class]] ? @{@"guided": @NO, @"position": live} : nil;
}

/// Through native routing as it is now: Coarse and Fine Style each, if Mirror
/// sets them both then and now, else the position.
- (void)applyRestoredMirror:(NSDictionary*)mirror {
    if ([mirror[@"guided"] boolValue] && self.mirrorGuided) {
        [super handleScriptMessage:@"setCoarseStyle" body:@{@"type": @"setCoarseStyle", @"value": mirror[@"coarse"]}];
        [super handleScriptMessage:@"setFineStyle" body:@{@"type": @"setFineStyle", @"value": mirror[@"fine"]}];
    } else {
        [super handleScriptMessage:@"setMirror" body:@{@"type": @"setMirror", @"value": mirror[@"position"]}];
    }
}

// ─── Change: the UI, for a DAW ───────────────────────────────────────────────
// The UI hides what the DAW does instead (recording, MIDI mapping, audio
// routing) when `window.__HOST_MODE__` is 'auv3' (`isAUv3` in ui/src/ipc.ts).

/// The plugin's view sits in a window the host draws remotely, which WebKit
/// takes for occluded and so never paints. The web view is torn down when
/// the view disappears, so it never paints unseen for long.
- (void)keepWebViewPainting {
    @try {
        [self.webView setValue:@NO forKey:@"windowOcclusionDetectionEnabled"];
    } @catch (NSException* exception) {
        NSLog(@"[hello_a2a_au] Couldn't turn off window occlusion detection: %@", exception.reason);
    }
}

// ─── Change: MIDI comes from the DAW ─────────────────────────────────────────
// The DAW maps MIDI to the plugin's parameters (HelloA2aAUParameters), so
// the app doesn't open MIDI sources of its own.

- (BOOL)directMidiEnabled {
    return NO;
}

@end

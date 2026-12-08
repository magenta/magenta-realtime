#import "HelloA2aAUController.h"
#import "HelloA2aParams.h"
#import "MagentaBaseWebView.h"
#include "HelloA2aHostAudio.h"
#include <algorithm>
#include <cmath>
#include <utility>

using hello_a2a::HelloA2aProcessor;

/// The pushed state the plugin follows (`pushedState`).
static NSArray<NSString*>* followedStateKeys() {
    static NSArray* keys = @[
        @"params", @"paramSpecs", @"promptPresets", @"currentPrompt", @"settings", @"isPlaying", @"isLoading",
        @"isCalibrating", @"mirrorGuided",
    ];
    return keys;
}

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
    static NSArray* types = @[@"selectPreset", @"textPrompt", @"loadAudioPrompt", @"clearPrompt"];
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

/// Marks the style element that applies ui_changes.css, so it's added once.
static NSString* const kUIChangesElementId = @"hello-a2a-au-ui-changes";

@interface HelloA2aAUController ()
@property (atomic, copy, readwrite) NSDictionary* projectState;
@property (atomic, readwrite) NSTimeInterval hostLatency;
@end

@implementation HelloA2aAUController {
    std::shared_ptr<HelloA2aProcessor> _processorOwner;
    std::shared_ptr<HelloA2aHostAudio> _host;
    NSMutableDictionary* _pushedState;
    // Runs with its window closed.
    NSTimer* _closedTimer;
    BOOL _started;
    // Follows the host.
    BOOL _transportMoving;
    uint32_t _formatGeneration;
    // Saves with the project: a restore in progress, the state being
    // restored, then what's still to apply once the model allows.
    NSDictionary* _restoring;
    NSString* _restoreModel;
    NSDictionary* _restorePrompt;
    NSDictionary* _restorePromptParams;
    NSDictionary* _restoreMirror;
    // The UI, for a DAW.
    NSString* _uiChangesScript;
    BOOL _uiReady;
    BOOL _offsetRecallShown;
}

- (instancetype)initWithProcessor:(std::shared_ptr<HelloA2aProcessor>)processor
                        hostAudio:(std::shared_ptr<HelloA2aHostAudio>)hostAudio {
    // A plugin has no command line.
    if (self = [super initWithProcessor:processor.get() launchOptions:HelloA2aLaunchOptions()]) {
        _processorOwner = std::move(processor);
        _host = std::move(hostAudio);
        self.hostMode = @"auv3";
        [self useTrackChannels];
        [self startClosedWindowTick];
    }
    return self;
}

- (NSDictionary*)pushedState {
    return _pushedState ?: @{};
}

// ─── The app's hooks ─────────────────────────────────────────────────────────
// Each runs the app's own code, plus the changes below that need it.

- (void)shutdown {
    [self stopClosedWindowTick];
    [super shutdown];
}

- (void)viewDidAppear {
    [super viewDidAppear];
    _uiReady = NO;
    [self keepWebViewPainting];
    [self addUIChangesScript];
}

- (void)webView:(WKWebView*)webView didFinishNavigation:(WKNavigation*)navigation {
    [super webView:webView didFinishNavigation:navigation];
    [self applyUIChangesNow];
}

/// The page posted `uiReady`.
- (void)uiDidBecomeReady {
    _uiReady = YES;
    _started = YES;
    [super uiDidBecomeReady];
}

- (void)sendStateUpdate:(NSDictionary*)state {
    if (!_pushedState) _pushedState = [NSMutableDictionary dictionary];
    BOOL followed = NO;
    for (NSString* key in followedStateKeys()) {
        id value = state[key];
        if (!value) continue;
        _pushedState[key] = value;
        followed = YES;
    }
    if (followed) [self updateProjectState];
    [super sendStateUpdate:state];
}

- (void)sendEvent:(NSString*)name value:(id)value {
    if ([self isRepeatOffsetRecall:name] || [self isDirectMidi:name]) return;
    [super sendEvent:name value:value];
}

- (BOOL)handleScriptMessage:(NSString*)type body:(NSDictionary*)body {
    [self keepNewerThanRestore:type body:body];
    return [super handleScriptMessage:type body:body];
}

- (void)userContentController:(WKUserContentController*)controller didReceiveScriptMessage:(WKScriptMessage*)message {
    [super userContentController:controller didReceiveScriptMessage:message];
    if (self.uiMessageHandler && [message.body isKindOfClass:[NSDictionary class]]) self.uiMessageHandler(message.body);
}

- (void)tick {
    [super tick];
    [self followHostTransport];
    [self refreshDevicesIfFormatChanged];
    [self continueRestore];
    [self updateHostLatency];
    if (self.tickHandler) self.tickHandler();
}

// ─── Change: runs with its window closed ─────────────────────────────────────
// The app's tick and start model come with its UI; a plugin's UI may stay
// closed, or never open.

/// The view's tick stops while the window is closed; the silence countdown
/// and auto-increment shouldn't.
- (void)startClosedWindowTick {
    __weak HelloA2aAUController* weakSelf = self;
    _closedTimer = [NSTimer scheduledTimerWithTimeInterval:1.0 / 25.0 repeats:YES block:^(NSTimer*) {
        HelloA2aAUController* strongSelf = weakSelf;
        if (strongSelf && !strongSelf.webView) [strongSelf tick];
    }];
}

- (void)stopClosedWindowTick {
    [_closedTimer invalidate];
    _closedTimer = nil;
}

- (void)startIfNeeded {
    if (_started) return;
    _started = YES;
    // What the app does once its UI loads. Without a page, the state it
    // pushes goes nowhere.
    [super uiDidBecomeReady];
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
    if ([_pushedState[@"isCalibrating"] boolValue]) return;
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

/// With the Channel menu hidden (ui_changes.css), the track's channels come
/// in as the DAW routes them, never a saved selection there's no menu to
/// change. Stereo 1+2 takes a mono track's one channel for both sides.
- (void)useTrackChannels {
    [self handleScriptMessage:@"param" body:@{@"type": @"param", @"index": @(A2aParamInputChannelMode), @"value": @0}];
}

/// The delay from the plugin's input to the output aligned with it, when
/// that's positive: the playout cushion less the model's lead over its input
/// that the I/O offset doesn't spend. At low offsets (live playing,
/// calibrated) the model anticipates the round trip and there's nothing to
/// compensate. From 2.8 frames (112 ms) up, at the default cushion, the
/// host's compensation keeps the output in time with pre-recorded tracks. An
/// input file isn't the host's audio, so there's nothing to align with.
- (void)updateHostLatency {
    NSDictionary* settings = _pushedState[@"settings"];
    double samples = 0.0;
    if ([settings[@"inputFile"] length] == 0) {
        double capacity = [settings[@"virtualCapacity"] doubleValue];
        double offset = [_pushedState[@"params"][@(A2aParamIoOffsetFrames).stringValue] doubleValue];
        samples = capacity - (HelloA2aProcessor::kContentLeadFrames - offset) * HelloA2aProcessor::kFrameSamples;
    }
    NSTimeInterval latency = std::round(std::max(0.0, samples)) / 48000.0;
    if (latency == self.hostLatency) return;
    self.hostLatency = latency;
    if (self.hostLatencyChanged) self.hostLatencyChanged();
}

// ─── Change: saves with the project ──────────────────────────────────────────
// The app starts fresh each launch; a plugin comes back with its project.

- (NSString*)loadedModelName {
    NSString* name = _pushedState[@"settings"][@"modelName"];
    return [name isKindOfClass:[NSString class]] ? name : @"";
}

/// The model, params and prompt, as last pushed. While a restore is in
/// progress the restored state stands, so saving early doesn't lose it.
- (void)updateProjectState {
    if (_restoring) return;
    NSMutableDictionary* state = [NSMutableDictionary dictionaryWithObject:@1 forKey:@"version"];
    NSString* model = [self loadedModelName];
    if (model.length > 0) state[@"model"] = model;
    NSMutableDictionary* params = [_pushedState[@"params"] mutableCopy] ?: [NSMutableDictionary dictionary];
    for (NSNumber* index in unsavedParams()) [params removeObjectForKey:index.stringValue];
    state[@"params"] = params;
    // Which of the params Mirror was setting.
    NSNumber* guided = _pushedState[@"mirrorGuided"];
    if ([guided isKindOfClass:[NSNumber class]]) state[@"mirrorGuided"] = guided;
    NSDictionary* prompt = _pushedState[@"currentPrompt"];
    if ([prompt isKindOfClass:[NSDictionary class]]) state[@"prompt"] = prompt;
    self.projectState = state;
}

- (void)restoreProjectState:(NSDictionary*)state {
    if (![state isKindOfClass:[NSDictionary class]]) return;
    _restoring = [state copy];
    self.projectState = _restoring;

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

    // Without a model, one loads as it would for a new instance: when the
    // UI opens or the host plays.
    NSString* model = [state[@"model"] isKindOfClass:[NSString class]] ? state[@"model"] : @"";
    if (model.length > 0) _started = YES;
    _restoreModel = model.length > 0 && ![model isEqualToString:[self loadedModelName]] ? model : nil;

    NSDictionary* prompt = [state[@"prompt"] isKindOfClass:[NSDictionary class]] ? state[@"prompt"] : nil;
    _restorePrompt = prompt && ![self isCurrentPrompt:prompt] ? prompt : nil;
    [self continueRestore];
}

/// The model once nothing's loading, then the prompt and Mirror once it has
/// loaded: loading replaces the MusicCoCa engine prompts are encoded with,
/// and decides which params Mirror sets.
- (void)continueRestore {
    if (!_restoring) return;
    BOOL loading = [_pushedState[@"isLoading"] boolValue];
    if (_restoreModel) {
        if (loading) return;
        NSString* model = _restoreModel;
        _restoreModel = nil;
        [super handleScriptMessage:@"selectModel" body:@{@"type": @"selectModel", @"name": model}];
        // Pushes what the UI gets when it loads, as starting does: the param
        // specs and presets the parameters need. With the model chosen, it
        // loads nothing more; with the model no longer downloaded, it falls
        // back on the app's start model.
        [super uiDidBecomeReady];
        return;
    }
    if (_restorePrompt || _restoreMirror) {
        if (loading || [self loadedModelName].length == 0) return;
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
    _restoring = nil;
    [self updateProjectState];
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

- (void)applyRestoredParams:(NSDictionary*)params {
    for (NSString* key in params) {
        NSNumber* value = params[key];
        if (![key isKindOfClass:[NSString class]] || ![value isKindOfClass:[NSNumber class]]) continue;
        if ([unsavedParams() containsObject:@(key.intValue)]) continue;
        [super handleScriptMessage:@"param" body:@{@"type": @"param", @"index": @(key.intValue), @"value": value}];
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
    NSDictionary* current = _pushedState[@"currentPrompt"];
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
        double position = (coarse.doubleValue + fine.doubleValue + 2.0) / 4.0;
        return @{@"guided": @YES, @"coarse": coarse, @"fine": fine, @"position": @(position)};
    }
    return [live isKindOfClass:[NSNumber class]] ? @{@"guided": @NO, @"position": live} : nil;
}

/// Through native routing as it is now: Coarse and Fine Style each, if Mirror
/// sets them both then and now, else the position.
- (void)applyRestoredMirror:(NSDictionary*)mirror {
    if ([mirror[@"guided"] boolValue] && [_pushedState[@"mirrorGuided"] boolValue]) {
        [super handleScriptMessage:@"setCoarseStyle" body:@{@"type": @"setCoarseStyle", @"value": mirror[@"coarse"]}];
        [super handleScriptMessage:@"setFineStyle" body:@{@"type": @"setFineStyle", @"value": mirror[@"fine"]}];
    } else {
        [super handleScriptMessage:@"setMirror" body:@{@"type": @"setMirror", @"value": mirror[@"position"]}];
    }
}

// ─── Change: the UI, for a DAW ───────────────────────────────────────────────
// What the DAW does instead (recording, MIDI mapping, audio routing) is
// hidden by ui_changes.css, which every page the web view loads gets.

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

/// Adds ui_changes.css as a style element, once, as soon as the page has a
/// root to add it to.
- (NSString*)uiChangesScript {
    if (_uiChangesScript) return _uiChangesScript;
    NSString* path = [[NSBundle mainBundle] pathForResource:@"ui_changes" ofType:@"css"];
    NSString* css = path ? [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil] : nil;
    if (!css) {
        NSLog(@"[hello_a2a_au] ui_changes.css is missing from the bundle.");
        return nil;
    }
    NSData* json = [NSJSONSerialization dataWithJSONObject:css options:NSJSONWritingFragmentsAllowed error:nil];
    _uiChangesScript = [NSString stringWithFormat:
        @"(function () {"
         "  if (document.getElementById('%@')) return;"
         "  var style = document.createElement('style');"
         "  style.id = '%@';"
         "  style.textContent = %@;"
         "  var add = function () { (document.head || document.documentElement).appendChild(style); };"
         "  if (document.documentElement) return add();"
         "  new MutationObserver(function (records, observer) {"
         "    if (!document.documentElement) return;"
         "    observer.disconnect();"
         "    add();"
         "  }).observe(document, {childList: true});"
         "})();",
        kUIChangesElementId, kUIChangesElementId, [[NSString alloc] initWithData:json encoding:NSUTF8StringEncoding]];
    return _uiChangesScript;
}

/// For every page the web view loads, before it draws.
- (void)addUIChangesScript {
    NSString* script = [self uiChangesScript];
    if (!script) return;
    [self.webView.configuration.userContentController
        addUserScript:[[WKUserScript alloc] initWithSource:script
                                             injectionTime:WKUserScriptInjectionTimeAtDocumentStart
                                          forMainFrameOnly:YES]];
}

/// In case the page started loading before the script was added.
- (void)applyUIChangesNow {
    NSString* script = [self uiChangesScript];
    if (script) [self.webView evaluateJavaScript:script completionHandler:nil];
}

/// The app announces a recalled I/O offset once a launch, when its UI loads.
/// The plugin's UI loads each time its window opens, so once an instance.
- (BOOL)isRepeatOffsetRecall:(NSString*)event {
    if (![event isEqualToString:@"ioOffsetRecalled"] || !_uiReady) return NO;
    if (_offsetRecallShown) return YES;
    _offsetRecallShown = YES;
    return NO;
}

// ─── Change: MIDI comes from the DAW ─────────────────────────────────────────
// The DAW maps MIDI to the plugin's parameters (HelloA2aAUParameters), so
// the app's own MIDI input, and the mappings learned with it, are ignored.

- (BOOL)isDirectMidi:(NSString*)event {
    return [event isEqualToString:@"midiEvent"];
}

@end

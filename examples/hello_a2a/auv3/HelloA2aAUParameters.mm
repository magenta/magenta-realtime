#import "HelloA2aAUParameters.h"
#import "HelloA2aAUController.h"
#import "HelloA2aParams.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>

namespace {

/// Knob: an A2aParamIndex param. Mirror, Style: knobs that go through native
/// messages, as the UI's do. Role: the Active Roles buttons.
enum class Kind { Knob, Mirror, Style, Play, Reset, Preset, Role };

/// One AU parameter, for each MIDI target in ui/src/midi/midiTargets.ts, named
/// and shown as the UI labels and shows it. Knobs are addressed by their
/// A2aParamIndex and ranged as kParamSpecs in HelloA2aController.mm ranges
/// them; Mirror and Style as their knobs show them.
struct Parameter {
    const char* identifier;  // The app's MIDI target ID, without its prefix.
    const char* name;
    AUParameterAddress address;
    Kind kind;
    double min = 0.0;
    double max = 1.0;
    double step = 0.0;
    const char* unit = "";      // Shown after a knob's value.
    int preset = -1;            // Position in the first preset group.
    const char* role = nullptr;  // As native names it; "auto" for none.
    bool percent = false;        // Shown as its position in its range, 0–100%.
};

constexpr Parameter knob(const char* identifier, const char* name, A2aParamIndex index, double min, double max,
                         double step, const char* unit = "", Kind kind = Kind::Knob) {
    return {identifier, name, static_cast<AUParameterAddress>(index), kind, min, max, step, unit};
}

/// A knob the UI shows as a percentage (ParamKnob's `percent`).
constexpr Parameter percent(Parameter p) {
    p.percent = true;
    return p;
}

constexpr Parameter button(const char* identifier, const char* name, AUParameterAddress address, Kind kind,
                           int preset = -1, const char* role = nullptr) {
    return {identifier, name, address, kind, 0.0, 1.0, 0.0, "", preset, role};
}

constexpr AUParameterAddress kPlayAddress = 1000;
constexpr AUParameterAddress kResetAddress = 1001;
constexpr AUParameterAddress kPresetAddress = 1002;
constexpr AUParameterAddress kRoleAddress = 1007;

const Parameter kParameters[] = {
    knob("temperature", "Temperature", A2aParamTemperature, 0.0, 3.0, 0.01),
    knob("topk", "Top-K", A2aParamTopK, 1.0, 1024.0, 1.0),
    percent(knob("coherence", "Coherence", A2aParamDadAlpha, 0.8, 1.0, 0.001)),
    percent(knob("style", "Style strength", A2aParamCfgMusicCoCa, -1.0, 4.0, 0.1)),
    percent(knob("input", "Input strength", A2aParamCfgAudio, 0.0, 2.0, 0.1)),
    percent(knob("role", "Role strength", A2aParamCfgRole, -1.0, 4.0, 0.1)),
    // The 0–100 on Mirror's cap (MirrorSection.tsx).
    knob("mirror", "Mirror", A2aParamLiveInputStyle, 0.0, 100.0, 1.0, "", Kind::Mirror),
    // Their knobs' 1 (the prompt) to 0 (the input) (GenerationSection.tsx).
    percent(knob("coarseStyle", "Coarse Style", A2aParamCoarseStyle, 0.0, 1.0, 0.01, "", Kind::Style)),
    percent(knob("fineStyle", "Fine Style", A2aParamFineStyle, 0.0, 1.0, 0.01, "", Kind::Style)),
    knob("inputGain", "Input gain", A2aParamInputGainDb, -24.0, 24.0, 0.5, " dB"),
    knob("outputGain", "Output gain", A2aParamOutputGainDb, -24.0, 24.0, 0.5, " dB"),
    button("play", "Play", kPlayAddress, Kind::Play),
    button("reset", "Reset", kResetAddress, Kind::Reset),
    // The app can map any preset; the plugin, the first five.
    button("preset1", "Preset 1", kPresetAddress + 0, Kind::Preset, 0),
    button("preset2", "Preset 2", kPresetAddress + 1, Kind::Preset, 1),
    button("preset3", "Preset 3", kPresetAddress + 2, Kind::Preset, 2),
    button("preset4", "Preset 4", kPresetAddress + 3, Kind::Preset, 3),
    button("preset5", "Preset 5", kPresetAddress + 4, Kind::Preset, 4),
    button("roleAuto", "Auto role", kRoleAddress + 0, Kind::Role, -1, "auto"),
    button("roleDrums", "Drums role", kRoleAddress + 1, Kind::Role, -1, "drums"),
    button("roleBass", "Bass role", kRoleAddress + 2, Kind::Role, -1, "bass"),
    button("roleOther", "Other role", kRoleAddress + 3, Kind::Role, -1, "other"),
};
constexpr int kCount = sizeof(kParameters) / sizeof(kParameters[0]);
static_assert(kCount <= HelloA2aAUParameterQueue::kMaxSlots, "One queue slot per parameter");

/// How long a press in the plugin's UI holds its parameter on, so the DAW
/// sees it.
constexpr NSTimeInterval kPulseSeconds = 0.15;

/// Knobs, Mirror and Style: values over a range, rather than on or off.
bool isDial(const Parameter& p) {
    return p.kind == Kind::Knob || p.kind == Kind::Mirror || p.kind == Kind::Style;
}

/// Buttons that press as their value turns on.
bool isTrigger(const Parameter& p) {
    return p.kind == Kind::Reset || p.kind == Kind::Preset || p.kind == Kind::Role;
}

int slotForAddress(AUParameterAddress address) {
    for (int slot = 0; slot < kCount; ++slot) {
        if (kParameters[slot].address == address) return slot;
    }
    return -1;
}

/// Within the knob's range, snapped to its step, as the app's ccToKnob snaps.
double knobValue(double value, const Parameter& p) {
    double snapped = p.min + std::round((std::clamp(value, p.min, p.max) - p.min) / p.step) * p.step;
    return std::clamp(snapped, p.min, p.max);
}

/// Whether two values are the same: for dials once snapped, for buttons both
/// on or both off.
bool sameValue(double a, double b, const Parameter& p) {
    if (std::isnan(a) || std::isnan(b)) return false;
    return isDial(p) ? std::fabs(a - b) <= p.step / 2.0 : (a > 0.5) == (b > 0.5);
}

/// The step's decimal places, as the app shows knob values.
int decimalsOf(double step) {
    int decimals = 0;
    while (decimals < 6 && std::fabs(step - std::round(step)) > 1e-9) {
        step *= 10.0;
        ++decimals;
    }
    return decimals;
}

NSString* stringForValue(const Parameter& p, AUValue value) {
    if (!isDial(p)) return value > 0.5f ? @"On" : @"Off";
    double knob = knobValue(value, p);
    if (p.percent) return [NSString stringWithFormat:@"%.0f%%", std::round((knob - p.min) / (p.max - p.min) * 100.0)];
    return [NSString stringWithFormat:@"%.*f%s", decimalsOf(p.step), knob, p.unit];
}

/// Typed values: a number, with or without the unit, or a percentage.
AUValue valueForString(const Parameter& p, NSString* string) {
    NSString* trimmed = [string stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
    if (!isDial(p)) return trimmed.boolValue || [trimmed.lowercaseString isEqualToString:@"on"] ? 1.0f : 0.0f;
    double value = trimmed.doubleValue;
    if (p.percent && [trimmed hasSuffix:@"%"]) value = p.min + value / 100.0 * (p.max - p.min);
    return static_cast<AUValue>(knobValue(value, p));
}

/// A param's value as the app last pushed it, or NaN.
double paramValue(NSDictionary* state, A2aParamIndex index) {
    NSNumber* value = state[@"params"][@(index).stringValue];
    return [value isKindOfClass:[NSNumber class]] ? value.doubleValue : NAN;
}

/// The app's value of a dial or Play, in the parameter's units, as the UI
/// works it out from the state the app pushes. NaN until it's pushed.
double appValueOf(const Parameter& p, NSDictionary* state) {
    switch (p.kind) {
        case Kind::Knob:
            return paramValue(state, static_cast<A2aParamIndex>(p.address));
        case Kind::Mirror: {
            // Coarse and Fine Style's average while Mirror steers them, else
            // Live Input Style.
            double position = [state[@"mirrorGuided"] boolValue]
                ? (paramValue(state, A2aParamCoarseStyle) + paramValue(state, A2aParamFineStyle) + 2.0) / 4.0
                : paramValue(state, A2aParamLiveInputStyle);
            return position * 100.0;
        }
        case Kind::Style:
            return (1.0 - paramValue(state, static_cast<A2aParamIndex>(p.address))) / 2.0;
        case Kind::Play: {
            NSNumber* playing = state[@"isPlaying"];
            return [playing isKindOfClass:[NSNumber class]] ? playing.doubleValue : NAN;
        }
        case Kind::Reset:
        case Kind::Preset:
        case Kind::Role:
            return NAN;
    }
    return NAN;
}

/// The IPC message that sets a dial to `value`, in the parameter's units:
/// the one its control in the UI sends.
NSDictionary* messageFor(const Parameter& p, double value) {
    switch (p.kind) {
        case Kind::Mirror:
            return @{@"type": @"setMirror", @"value": @(value / 100.0)};
        case Kind::Style:
            return @{
                @"type": p.address == A2aParamCoarseStyle ? @"setCoarseStyle" : @"setFineStyle",
                @"value": @(1.0 - 2.0 * value),
            };
        default:
            return @{@"type": @"param", @"index": @(p.address), @"value": @(value)};
    }
}

/// The first preset group's presets, once the controller has pushed them.
NSArray* firstPresets(NSDictionary* state) {
    NSArray* groups = state[@"promptPresets"];
    if (![groups isKindOfClass:[NSArray class]]) return nil;
    NSDictionary* group = [groups.firstObject isKindOfClass:[NSDictionary class]] ? groups.firstObject : nil;
    NSArray* presets = group[@"presets"];
    return [presets isKindOfClass:[NSArray class]] ? presets : @[];
}

}  // namespace

void HelloA2aAUParameterQueue::push_events(const AURenderEvent* events) {
    for (const AURenderEvent* event = events; event; event = event->head.next) {
        if (event->head.eventType == AURenderEventParameter || event->head.eventType == AURenderEventParameterRamp) {
            push(event->parameter.parameterAddress, event->parameter.value);
        }
    }
}

void HelloA2aAUParameterQueue::push(AUParameterAddress address, AUValue value) {
    int slot = slotForAddress(address);
    if (slot < 0) return;
    AUValue previous = values_[slot].exchange(value, std::memory_order_relaxed);
    uint32_t bit = 1u << slot;
    // A press shorter than a tick still counts.
    if ((value > 0.5f) != (previous > 0.5f)) (value > 0.5f ? ons_ : offs_).fetch_or(bit, std::memory_order_release);
    pending_.fetch_or(bit, std::memory_order_release);
}

@implementation HelloA2aAUParameters {
    AUParameterTree* _tree;
    NSArray<AUParameter*>* _parameters;  // In slot order.
    HelloA2aAUParameterQueue _queue;
    // Main thread.
    BOOL _showing;
    BOOL _specsChecked;
    uint32_t _waitingPresses;
    // When presses shown from the plugin's UI turn back off. 0 for none.
    NSTimeInterval _pulseEnds[HelloA2aAUParameterQueue::kMaxSlots];
    // Knobs and Play: the app's value as last pushed, and what the plugin
    // applied from the host this tick, which the app's next push shows. NaN
    // for none.
    double _appValues[HelloA2aAUParameterQueue::kMaxSlots];
    double _applied[HelloA2aAUParameterQueue::kMaxSlots];
}

- (instancetype)init {
    if (self = [super init]) {
        std::fill(std::begin(_appValues), std::end(_appValues), NAN);
        std::fill(std::begin(_applied), std::end(_applied), NAN);
        NSMutableArray* parameters = [NSMutableArray array];
        for (const Parameter& p : kParameters) {
            BOOL dial = isDial(p);
            AudioUnitParameterOptions flags = kAudioUnitParameterFlag_IsReadable | kAudioUnitParameterFlag_IsWritable;
            AUParameter* parameter =
                [AUParameterTree createParameterWithIdentifier:@(p.identifier)
                                                          name:@(p.name)
                                                       address:p.address
                                                           min:static_cast<AUValue>(p.min)
                                                           max:static_cast<AUValue>(p.max)
                                                          unit:dial ? kAudioUnitParameterUnit_Generic : kAudioUnitParameterUnit_Boolean
                                                      unitName:nil
                                                         flags:dial ? flags | kAudioUnitParameterFlag_ValuesHaveStrings : flags
                                                  valueStrings:nil
                                           dependentParameters:nil];
            // In range until the controller's values show.
            parameter.value = static_cast<AUValue>(p.min);
            _queue.show(static_cast<int>(parameters.count), static_cast<AUValue>(p.min));
            [parameters addObject:parameter];
        }
        _parameters = parameters;
        _tree = [AUParameterTree createTreeWithChildren:parameters];
        __weak HelloA2aAUParameters* weakSelf = self;
        _tree.implementorValueObserver = ^(AUParameter* parameter, AUValue value) {
            HelloA2aAUParameters* strongSelf = weakSelf;
            // The tree reports values the plugin shows, too, synchronously.
            if (!strongSelf || (NSThread.isMainThread && strongSelf->_showing)) return;
            strongSelf->_queue.push(parameter.address, value);
        };
        // The latest value, however it came: automation the host schedules
        // reaches the render block, not the tree.
        _tree.implementorValueProvider = ^AUValue(AUParameter* parameter) {
            HelloA2aAUParameters* strongSelf = weakSelf;
            int slot = slotForAddress(parameter.address);
            return strongSelf && slot >= 0 ? strongSelf->_queue.value(slot) : 0.0f;
        };
        _tree.implementorStringFromValueCallback = ^NSString*(AUParameter* parameter, const AUValue* value) {
            int slot = slotForAddress(parameter.address);
            return slot < 0 ? @"" : stringForValue(kParameters[slot], value ? *value : parameter.value);
        };
        _tree.implementorValueFromStringCallback = ^AUValue(AUParameter* parameter, NSString* string) {
            int slot = slotForAddress(parameter.address);
            return slot < 0 ? 0.0f : valueForString(kParameters[slot], string);
        };
    }
    return self;
}

- (HelloA2aAUParameterQueue*)queue {
    return &_queue;
}

- (void)syncWithController:(HelloA2aAUController*)controller {
    [self checkSpecs:controller.pushedState[@"paramSpecs"]];
    uint32_t ons = _queue.take_ons();
    uint32_t offs = _queue.take_offs();
    uint32_t set = _queue.take();
    // The app pushed its state just before this tick, so it shows what the
    // plugin applied last tick; this tick's shows in the next.
    double appliedBefore[HelloA2aAUParameterQueue::kMaxSlots];
    std::copy(std::begin(_applied), std::end(_applied), appliedBefore);
    std::fill(std::begin(_applied), std::end(_applied), NAN);
    for (int slot = 0; slot < kCount; ++slot) {
        uint32_t bit = 1u << slot;
        const Parameter& p = kParameters[slot];
        if (set & bit) _pulseEnds[slot] = 0;  // The host's value stands.
        if (isDial(p)) {
            if (set & bit) [self applyDial:slot controller:controller];
        } else if (p.kind == Kind::Play) {
            if ((ons | offs) & bit) [self applyPlay:slot controller:controller];
        } else if (ons & bit) {
            _waitingPresses |= bit;
        }
    }
    _waitingPresses = [self press:_waitingPresses controller:controller];
    [self endPulsesAt:NSProcessInfo.processInfo.systemUptime];
    [self showStateOfController:controller skipping:set appliedBefore:appliedBefore];
}

- (void)applyDial:(int)slot controller:(HelloA2aAUController*)controller {
    const Parameter& p = kParameters[slot];
    double value = knobValue(_queue.value(slot), p);
    if (sameValue(appValueOf(p, controller.pushedState), value, p)) return;
    _applied[slot] = value;
    NSDictionary* message = messageFor(p, value);
    [controller handleScriptMessage:message[@"type"] body:message];
}

/// On plays, off stops.
- (void)applyPlay:(int)slot controller:(HelloA2aAUController*)controller {
    BOOL on = _queue.value(slot) > 0.5f;
    _applied[slot] = on ? 1.0 : 0.0;
    [controller handleScriptMessage:@"togglePlay" body:@{@"type": @"togglePlay", @"value": @(on)}];
}

/// Runs the presses; returns those still waiting for what they need.
- (uint32_t)press:(uint32_t)presses controller:(HelloA2aAUController*)controller {
    uint32_t waiting = 0;
    for (int slot = 0; slot < kCount; ++slot) {
        uint32_t bit = 1u << slot;
        if ((presses & bit) && ![self pressSlot:slot controller:controller]) waiting |= bit;
    }
    return waiting;
}

/// NO until the controller has pushed what the press needs.
- (BOOL)pressSlot:(int)slot controller:(HelloA2aAUController*)controller {
    const Parameter& p = kParameters[slot];
    switch (p.kind) {
        case Kind::Reset:
            [controller handleScriptMessage:@"resetModel" body:@{@"type": @"resetModel"}];
            return YES;
        case Kind::Preset: {
            NSArray* presets = firstPresets(controller.pushedState);
            if (!presets) return NO;
            id presetId = p.preset < (int)presets.count ? presets[p.preset][@"id"] : nil;
            if ([presetId isKindOfClass:[NSString class]]) {
                [controller handleScriptMessage:@"selectPreset" body:@{@"type": @"selectPreset", @"id": presetId}];
            }
            return YES;
        }
        case Kind::Role:
            if (strcmp(p.role, "auto") == 0) {
                [controller handleScriptMessage:@"toggleAutoRole" body:@{@"type": @"toggleAutoRole"}];
            } else {
                [controller handleScriptMessage:@"toggleRole" body:@{@"type": @"toggleRole", @"role": @(p.role)}];
            }
            return YES;
        case Kind::Knob:
        case Kind::Mirror:
        case Kind::Style:
        case Kind::Play:
            return YES;
    }
    return YES;
}

/// Shows the app's dial values, and whether it's playing, as they change: so
/// the DAW sees the plugin's UI, or its transport, change them. Only changes,
/// and not the host's own: the DAW takes a value the plugin sets for a manual
/// override, so the plugin never sets one back over the host's.
- (void)showStateOfController:(HelloA2aAUController*)controller
                     skipping:(uint32_t)set
                appliedBefore:(const double*)appliedBefore {
    NSDictionary* state = controller.pushedState;
    for (int slot = 0; slot < kCount; ++slot) {
        const Parameter& p = kParameters[slot];
        // Triggers have no value in the app. A slot the host just set waits
        // for the app to push the change.
        if (isTrigger(p) || (set & (1u << slot))) continue;
        double current = appValueOf(p, state);
        if (std::isnan(current)) continue;
        double value = std::clamp(current, p.min, p.max);
        if (sameValue(value, _appValues[slot], p)) continue;
        _appValues[slot] = value;
        if (sameValue(value, appliedBefore[slot], p) || sameValue(value, _parameters[slot].value, p)) continue;
        [self show:static_cast<AUValue>(value) inSlot:slot];
    }
}

- (void)showUIMessage:(NSDictionary*)message ofController:(HelloA2aAUController*)controller {
    int slot = [self slotPressedBy:message state:controller.pushedState];
    if (slot < 0) return;
    // On, and back off a moment later: one press, as the DAW sees it.
    [self show:1.0f inSlot:slot];
    _pulseEnds[slot] = NSProcessInfo.processInfo.systemUptime + kPulseSeconds;
}

/// Turns presses shown from the plugin's UI back off.
- (void)endPulsesAt:(NSTimeInterval)now {
    for (int slot = 0; slot < kCount; ++slot) {
        if (_pulseEnds[slot] == 0 || now < _pulseEnds[slot]) continue;
        _pulseEnds[slot] = 0;
        [self show:0.0f inSlot:slot];
    }
}

/// Reset, the preset or the role a UI message presses, if it has a
/// parameter. Play shows the app's playing state instead.
- (int)slotPressedBy:(NSDictionary*)message state:(NSDictionary*)state {
    NSString* type = message[@"type"];
    Kind kind;
    int preset = -1;
    NSString* role = nil;
    if ([type isEqual:@"resetModel"]) {
        kind = Kind::Reset;
    } else if ([type isEqual:@"toggleAutoRole"] || [type isEqual:@"toggleRole"]) {
        kind = Kind::Role;
        role = [type isEqual:@"toggleAutoRole"] ? @"auto" : message[@"role"];
        if (![role isKindOfClass:[NSString class]]) return -1;
    } else if ([type isEqual:@"selectPreset"]) {
        kind = Kind::Preset;
        NSArray* presets = firstPresets(state);
        for (NSUInteger i = 0; i < presets.count; ++i) {
            if ([presets[i] isKindOfClass:[NSDictionary class]] && [presets[i][@"id"] isEqual:message[@"id"]]) {
                preset = (int)i;
                break;
            }
        }
    } else {
        return -1;
    }
    for (int slot = 0; slot < kCount; ++slot) {
        const Parameter& p = kParameters[slot];
        if (p.kind != kind || p.preset != preset) continue;
        if (kind != Kind::Role || [role isEqualToString:@(p.role)]) return slot;
    }
    return -1;
}

/// Sets a value for the host to see, which the plugin doesn't then apply as
/// the host's.
- (void)show:(AUValue)value inSlot:(int)slot {
    _queue.show(slot, value);
    _showing = YES;
    [_parameters[slot] setValue:value originator:nil];
    _showing = NO;
}

/// The knobs' ranges copy the app's: says so once they no longer match.
- (void)checkSpecs:(NSDictionary*)specs {
    if (_specsChecked || ![specs isKindOfClass:[NSDictionary class]]) return;
    _specsChecked = YES;
    for (const Parameter& p : kParameters) {
        if (p.kind != Kind::Knob) continue;
        NSDictionary* spec = specs[@(p.address).stringValue];
        if ([spec[@"min"] doubleValue] == p.min && [spec[@"max"] doubleValue] == p.max &&
            [spec[@"step"] doubleValue] == p.step) {
            continue;
        }
        NSLog(@"[hello_a2a_au] %s's range in the app, %@–%@ by %@, isn't the plugin's: update kParameters in "
              @"HelloA2aAUParameters.mm.",
              p.name, spec[@"min"], spec[@"max"], spec[@"step"]);
    }
}

@end

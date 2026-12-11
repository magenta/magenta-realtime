#import "HelloA2aAUParameters.h"
#import "HelloA2aController.h"
#import "HelloA2aParams.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>

namespace {

/// Knob: an A2aParamIndex param. Mirror, Style: knobs that go through native
/// messages, as the UI's do. Role: the Active Roles buttons.
enum class Kind { Knob, Mirror, Style, Play, Reset, Preset, Role };

/// One AU parameter, for each MIDI target in ui/src/midi/midiTargets.ts. It
/// takes its name, and how it shows its value, from the label the UI shows
/// for its control (HelloA2aParams.h), so the two change together. Knobs are
/// addressed by their A2aParamIndex and ranged by its spec; Mirror and Style
/// over the scales their knobs show.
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

/// As the param's spec has it: a param without one doesn't compile.
constexpr Parameter knob(const char* identifier, A2aParamIndex index) {
    const A2aParamSpec& spec = *A2aParamSpecFor(index);
    return {.identifier = identifier,
            .name = spec.label,
            .address = static_cast<AUParameterAddress>(index),
            .kind = Kind::Knob,
            .min = spec.min,
            .max = spec.max,
            .step = spec.step,
            .unit = spec.unit,
            .percent = spec.percent};
}

/// The 0–100 on Mirror's cap (MirrorSection.tsx), whichever params it sets.
constexpr Parameter mirror() {
    const A2aParamSpec& spec = *A2aParamSpecFor(A2aParamLiveInputStyle);
    return {.identifier = "mirror",
            .name = spec.label,
            .address = A2aParamLiveInputStyle,
            .kind = Kind::Mirror,
            .min = 0.0,
            .max = 100.0,
            .step = 1.0};
}

/// A Style knob's 1 (the prompt) to 0 (the input) (GenerationSection.tsx).
constexpr Parameter style(const char* identifier, A2aParamIndex index) {
    const A2aParamSpec& spec = *A2aParamSpecFor(index);
    return {.identifier = identifier,
            .name = spec.label,
            .address = static_cast<AUParameterAddress>(index),
            .kind = Kind::Style,
            .min = 0.0,
            .max = 1.0,
            .step = 0.01,
            .percent = spec.percent};
}

/// Named for the control with MIDI target ID `control`: one without a label
/// doesn't compile.
constexpr Parameter button(const char* identifier, const char* control, AUParameterAddress address, Kind kind,
                           const char* role = nullptr) {
    const char* label = A2aControlLabelFor(control);
    (void)*label;
    return {.identifier = identifier, .name = label, .address = address, .kind = kind, .role = role};
}

/// The app maps any preset by its title; the plugin the first five, by place.
constexpr Parameter preset(const char* identifier, const char* name, AUParameterAddress address, int position) {
    return {.identifier = identifier, .name = name, .address = address, .kind = Kind::Preset, .preset = position};
}

constexpr AUParameterAddress kPlayAddress = 1000;
constexpr AUParameterAddress kResetAddress = 1001;
constexpr AUParameterAddress kPresetAddress = 1002;
constexpr AUParameterAddress kRoleAddress = 1007;

constexpr Parameter kParameters[] = {
    knob("temperature", A2aParamTemperature),
    knob("topk", A2aParamTopK),
    knob("coherence", A2aParamDadAlpha),
    knob("style", A2aParamCfgMusicCoCa),
    knob("input", A2aParamCfgAudio),
    knob("role", A2aParamCfgRole),
    mirror(),
    style("coarseStyle", A2aParamCoarseStyle),
    style("fineStyle", A2aParamFineStyle),
    knob("inputGain", A2aParamInputGainDb),
    knob("outputGain", A2aParamOutputGainDb),
    button("play", "play", kPlayAddress, Kind::Play),
    button("reset", "reset", kResetAddress, Kind::Reset),
    preset("preset1", "Preset 1", kPresetAddress + 0, 0),
    preset("preset2", "Preset 2", kPresetAddress + 1, 1),
    preset("preset3", "Preset 3", kPresetAddress + 2, 2),
    preset("preset4", "Preset 4", kPresetAddress + 3, 3),
    preset("preset5", "Preset 5", kPresetAddress + 4, 4),
    button("roleAuto", "role:auto", kRoleAddress + 0, Kind::Role, "auto"),
    button("roleDrums", "role:drums", kRoleAddress + 1, Kind::Role, "drums"),
    button("roleBass", "role:bass", kRoleAddress + 2, Kind::Role, "bass"),
    button("roleOther", "role:other", kRoleAddress + 3, Kind::Role, "other"),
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

/// Its control's label; for a role button, as the role it toggles.
NSString* nameOf(const Parameter& p) {
    return p.kind == Kind::Role ? [NSString stringWithFormat:@"%s role", p.name] : @(p.name);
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
    return [NSString stringWithFormat:@"%.*f%s%s", decimalsOf(p.step), knob, p.unit[0] ? " " : "", p.unit];
}

/// Typed values: a number, with or without the unit, or a percentage.
AUValue valueForString(const Parameter& p, NSString* string) {
    NSString* trimmed = [string stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
    if (!isDial(p)) return trimmed.boolValue || [trimmed.lowercaseString isEqualToString:@"on"] ? 1.0f : 0.0f;
    double value = trimmed.doubleValue;
    if (p.percent && [trimmed hasSuffix:@"%"]) value = p.min + value / 100.0 * (p.max - p.min);
    return static_cast<AUValue>(knobValue(value, p));
}

/// A param's value in the app's `params`, or NaN.
double paramValue(NSDictionary* params, A2aParamIndex index) {
    NSNumber* value = params[@(index).stringValue];
    return [value isKindOfClass:[NSNumber class]] ? value.doubleValue : NAN;
}

/// The app's value of a dial or Play, in the parameter's units, as the UI
/// works it out from the app's state. NaN for the buttons that press.
double appValueOf(const Parameter& p, HelloA2aController* controller, NSDictionary* params) {
    switch (p.kind) {
        case Kind::Knob:
            return paramValue(params, static_cast<A2aParamIndex>(p.address));
        case Kind::Mirror: {
            // Coarse and Fine Style while Mirror sets them, else Live Input Style.
            double position = controller.mirrorGuided
                ? A2aMirrorPosition(paramValue(params, A2aParamCoarseStyle), paramValue(params, A2aParamFineStyle))
                : paramValue(params, A2aParamLiveInputStyle);
            return position * 100.0;
        }
        case Kind::Style:
            return A2aStyleToKnob(paramValue(params, static_cast<A2aParamIndex>(p.address)));
        case Kind::Play:
            return controller.isPlaying ? 1.0 : 0.0;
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
                @"value": @(A2aKnobToStyle(value)),
            };
        default:
            return @{@"type": @"param", @"index": @(p.address), @"value": @(value)};
    }
}

/// The first preset group's presets, as the UI lists them.
NSArray* firstPresets(HelloA2aController* controller) {
    NSDictionary* group = [controller promptPresets].firstObject;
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
    // When presses shown from the plugin's UI turn back off. 0 for none.
    NSTimeInterval _pulseEnds[HelloA2aAUParameterQueue::kMaxSlots];
    // Knobs and Play: the app's value when last seen, and what the plugin
    // applied from the host this tick, which the app has taken by the next.
    // NaN for none.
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
                                                          name:nameOf(p)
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

- (void)syncWithController:(HelloA2aController*)controller {
    uint32_t ons = _queue.take_ons();
    uint32_t offs = _queue.take_offs();
    uint32_t set = _queue.take();
    // What the plugin applied last tick, which the app has taken since.
    double appliedBefore[HelloA2aAUParameterQueue::kMaxSlots];
    std::copy(std::begin(_applied), std::end(_applied), appliedBefore);
    std::fill(std::begin(_applied), std::end(_applied), NAN);
    NSDictionary* params = [controller paramsState];
    for (int slot = 0; slot < kCount; ++slot) {
        uint32_t bit = 1u << slot;
        const Parameter& p = kParameters[slot];
        if (set & bit) _pulseEnds[slot] = 0;  // The host's value stands.
        if (isDial(p)) {
            if (set & bit) [self applyDial:slot controller:controller params:params];
        } else if (p.kind == Kind::Play) {
            if ((ons | offs) & bit) [self applyPlay:slot controller:controller];
        } else if (ons & bit) {
            [self pressSlot:slot controller:controller];
        }
    }
    [self endPulsesAt:NSProcessInfo.processInfo.systemUptime];
    [self showStateOfController:controller skipping:set appliedBefore:appliedBefore];
}

- (void)applyDial:(int)slot controller:(HelloA2aController*)controller params:(NSDictionary*)params {
    const Parameter& p = kParameters[slot];
    double value = knobValue(_queue.value(slot), p);
    if (sameValue(appValueOf(p, controller, params), value, p)) return;
    _applied[slot] = value;
    NSDictionary* message = messageFor(p, value);
    [controller handleScriptMessage:message[@"type"] body:message];
}

/// On plays, off stops.
- (void)applyPlay:(int)slot controller:(HelloA2aController*)controller {
    BOOL on = _queue.value(slot) > 0.5f;
    _applied[slot] = on ? 1.0 : 0.0;
    [controller handleScriptMessage:@"togglePlay" body:@{@"type": @"togglePlay", @"value": @(on)}];
}

- (void)pressSlot:(int)slot controller:(HelloA2aController*)controller {
    const Parameter& p = kParameters[slot];
    switch (p.kind) {
        case Kind::Reset:
            [controller handleScriptMessage:@"resetModel" body:@{@"type": @"resetModel"}];
            break;
        case Kind::Preset: {
            NSArray* presets = firstPresets(controller);
            id presetId = p.preset < (int)presets.count ? presets[p.preset][@"id"] : nil;
            if ([presetId isKindOfClass:[NSString class]]) {
                [controller handleScriptMessage:@"selectPreset" body:@{@"type": @"selectPreset", @"id": presetId}];
            }
            break;
        }
        case Kind::Role:
            if (strcmp(p.role, "auto") == 0) {
                [controller handleScriptMessage:@"toggleAutoRole" body:@{@"type": @"toggleAutoRole"}];
            } else {
                [controller handleScriptMessage:@"toggleRole" body:@{@"type": @"toggleRole", @"role": @(p.role)}];
            }
            break;
        case Kind::Knob:
        case Kind::Mirror:
        case Kind::Style:
        case Kind::Play:
            break;
    }
}

/// Shows the app's dial values, and whether it's playing, as they change: so
/// the DAW sees the plugin's UI, or its transport, change them. Only changes,
/// and not the host's own: the DAW takes a value the plugin sets for a manual
/// override, so the plugin never sets one back over the host's.
- (void)showStateOfController:(HelloA2aController*)controller
                     skipping:(uint32_t)set
                appliedBefore:(const double*)appliedBefore {
    NSDictionary* params = [controller paramsState];
    for (int slot = 0; slot < kCount; ++slot) {
        const Parameter& p = kParameters[slot];
        // Triggers have no value in the app. A slot the host just set is
        // seen once the app has taken its value, next tick.
        if (isTrigger(p) || (set & (1u << slot))) continue;
        double current = appValueOf(p, controller, params);
        if (std::isnan(current)) continue;
        double value = std::clamp(current, p.min, p.max);
        if (sameValue(value, _appValues[slot], p)) continue;
        _appValues[slot] = value;
        if (sameValue(value, appliedBefore[slot], p) || sameValue(value, _parameters[slot].value, p)) continue;
        [self show:static_cast<AUValue>(value) inSlot:slot];
    }
}

- (void)showUIMessage:(NSDictionary*)message ofController:(HelloA2aController*)controller {
    int slot = [self slotPressedBy:message controller:controller];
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
- (int)slotPressedBy:(NSDictionary*)message controller:(HelloA2aController*)controller {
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
        NSArray* presets = firstPresets(controller);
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

@end

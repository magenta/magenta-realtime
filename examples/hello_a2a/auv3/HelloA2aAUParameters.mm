#import "HelloA2aAUParameters.h"
#import "HelloA2aController.h"
#import "HelloA2aParams.h"
#include "HelloA2aProcessor.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <string_view>

using hello_a2a::HelloA2aProcessor;

namespace {

/// Knob: an A2aParamIndex param. Mirror, Style: knobs that go through native
/// messages, as the UI's do. Role: an Active Roles button. PresetStep: Next
/// or Previous preset.
enum class Kind { Knob, Mirror, Style, Play, Reset, PresetStep, Role };

/// One AU parameter, for each MIDI target in ui/src/midi/midiTargets.ts but
/// the presets, which Next and Previous preset step through instead. It
/// takes its name, and how it shows its value, from the label the UI shows
/// for its control (HelloA2aParams.h), so the two change together. Knobs are
/// addressed by their A2aParamIndex and ranged by its spec; Mirror and Style
/// over the scales their knobs show.
struct Parameter {
    const char* identifier;  // The app's MIDI target ID, without its prefix, if it has one.
    const char* name;
    AUParameterAddress address;
    Kind kind;
    double min = 0.0;
    double max = 1.0;
    double step = 0.0;
    const char* unit = "";       // Shown after a knob's value.
    int delta = 0;               // Presets a PresetStep moves by.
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

/// Steps through the presets the UI shows. The app has no control to label
/// it after: it selects presets by title.
constexpr Parameter presetStep(const char* identifier, const char* name, AUParameterAddress address, int delta) {
    return {.identifier = identifier, .name = name, .address = address, .kind = Kind::PresetStep, .delta = delta};
}

constexpr AUParameterAddress kPlayAddress = 1000;
constexpr AUParameterAddress kResetAddress = 1001;
// 1002–1006 were Preset 1–5, kept free so projects mapped to them don't step.
constexpr AUParameterAddress kRoleAddress = 1007;
constexpr AUParameterAddress kNextPresetAddress = 1011;
constexpr AUParameterAddress kPreviousPresetAddress = 1012;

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
    presetStep("nextPreset", "Next preset", kNextPresetAddress, 1),
    presetStep("previousPreset", "Previous preset", kPreviousPresetAddress, -1),
    button("roleAuto", "role:auto", kRoleAddress + 0, Kind::Role, "auto"),
    button("roleDrums", "role:drums", kRoleAddress + 1, Kind::Role, "drums"),
    button("roleBass", "role:bass", kRoleAddress + 2, Kind::Role, "bass"),
    button("roleOther", "role:other", kRoleAddress + 3, Kind::Role, "other"),
};
constexpr int kCount = sizeof(kParameters) / sizeof(kParameters[0]);
static_assert(kCount <= HelloA2aAUParameterQueue::kMaxSlots, "One queue slot per parameter");

constexpr bool allParametersNamed() {
    for (const Parameter& p : kParameters) {
        if (!p.name || p.name[0] == '\0') return false;
    }
    return true;
}

constexpr bool allAddressesUnique() {
    for (int i = 0; i < kCount; ++i) {
        for (int j = i + 1; j < kCount; ++j) {
            if (kParameters[i].address == kParameters[j].address) return false;
        }
    }
    return true;
}

constexpr bool allLabeledParamSpecsExposed() {
    for (const A2aParamSpec& spec : kA2aParamSpecs) {
        if (!spec.label || spec.label[0] == '\0') continue;
        bool found = false;
        for (const Parameter& p : kParameters) {
            if (p.address == static_cast<AUParameterAddress>(spec.index)) {
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    return true;
}

constexpr bool allControlLabelsExposed() {
    for (const A2aControlLabel& control : kA2aControlLabels) {
        bool found = false;
        for (const Parameter& p : kParameters) {
            if (std::string_view(p.name) == control.label) {
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    return true;
}

static_assert(allParametersNamed(), "Every AU parameter must have a non-empty label in HelloA2aParams.h");
static_assert(allAddressesUnique(), "Every AU parameter must have a unique address");
static_assert(allLabeledParamSpecsExposed(), "Every labeled param in kA2aParamSpecs must be exposed in kParameters");
static_assert(allControlLabelsExposed(), "Every control in kA2aControlLabels must be exposed in kParameters");

/// How long a press in the plugin's UI holds its parameter on, so the DAW
/// sees it.
constexpr NSTimeInterval kPulseSeconds = 0.15;

/// Knobs, Mirror and Style: values over a range, rather than on or off.
bool isDial(const Parameter& p) {
    return p.kind == Kind::Knob || p.kind == Kind::Mirror || p.kind == Kind::Style;
}

/// Buttons that press as their value turns on. Play and the roles are on or
/// off instead, as the app is.
bool isTrigger(const Parameter& p) {
    return p.kind == Kind::Reset || p.kind == Kind::PresetStep;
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

/// Parameters whose values change as a side effect of changing `p` (Mirror and
/// Style knobs are coupled; toggling a role can toggle Auto and vice versa).
NSArray<NSNumber*>* dependentAddressesFor(const Parameter& p) {
    switch (p.kind) {
        case Kind::Mirror:
            return @[@(A2aParamCoarseStyle), @(A2aParamFineStyle)];
        case Kind::Style:
            return @[
                @(A2aParamLiveInputStyle),
                @(p.address == A2aParamCoarseStyle ? A2aParamFineStyle : A2aParamCoarseStyle),
            ];
        case Kind::Role: {
            NSMutableArray<NSNumber*>* deps = [NSMutableArray array];
            for (const Parameter& other : kParameters) {
                if (other.kind == Kind::Role && other.address != p.address) {
                    [deps addObject:@(other.address)];
                }
            }
            return deps;
        }
        default:
            return nil;
    }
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

/// Decodes `HelloA2aProcessor::target_role()` into a 3-bit role mask
/// (bit 0 = bass, bit 1 = drums, bit 2 = other; 0 = Auto).
int roleMaskForTargetRole(int targetRole) {
    static constexpr int kTargetRoleForMask[8] = {-1, 0, 1, 3, 2, 4, 5, 6};
    for (int mask = 0; mask < 8; ++mask) {
        if (kTargetRoleForMask[mask] == targetRole) return mask;
    }
    return 0;
}

/// Initial value read directly from `processor` before `HelloA2aController`
/// exists (off-main-thread AU instantiation), matching the app's defaults.
double initialValueOf(const Parameter& p, HelloA2aProcessor* processor) {
    if (!processor) return p.min;
    switch (p.kind) {
        case Kind::Knob:
            switch (static_cast<A2aParamIndex>(p.address)) {
                case A2aParamTemperature:  return processor->temperature().load();
                case A2aParamTopK:         return processor->top_k().load();
                case A2aParamDadAlpha:     return processor->dad_alpha().load();
                case A2aParamCfgMusicCoCa: return processor->cfg_musiccoca().load();
                case A2aParamCfgAudio:     return processor->cfg_audio().load();
                case A2aParamCfgRole:      return processor->cfg_role().load();
                case A2aParamInputGainDb:  return processor->input_gain_db().load();
                case A2aParamOutputGainDb: return processor->output_gain_db().load();
                default:                   return p.min;
            }
        case Kind::Mirror: {
            double position = processor->logit_guidance_enabled().load()
                ? A2aMirrorPosition(processor->coarse_style().load(), processor->fine_style().load())
                : processor->live_input_style().load();
            return position * 100.0;
        }
        case Kind::Style:
            return A2aStyleToKnob(p.address == A2aParamCoarseStyle ? processor->coarse_style().load()
                                                                   : processor->fine_style().load());
        case Kind::Play:
        case Kind::Reset:
        case Kind::PresetStep:
            return 0.0;
        case Kind::Role: {
            int mask = roleMaskForTargetRole(processor->target_role().load());
            if (strcmp(p.role, "auto") == 0) return mask == 0 ? 1.0 : 0.0;
            if (strcmp(p.role, "bass") == 0) return (mask & 1) ? 1.0 : 0.0;
            if (strcmp(p.role, "drums") == 0) return (mask & 2) ? 1.0 : 0.0;
            if (strcmp(p.role, "other") == 0) return (mask & 4) ? 1.0 : 0.0;
            return 0.0;
        }
    }
    return p.min;
}

/// A param's value in the app's `params`, or NaN.
double paramValue(NSDictionary* params, A2aParamIndex index) {
    NSNumber* value = params[@(index).stringValue];
    return [value isKindOfClass:[NSNumber class]] ? value.doubleValue : NAN;
}

/// The app's value of a dial, Play or a role, in the parameter's units, as
/// the UI works it out from the app's state. NaN for the buttons that press.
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
        case Kind::Role: {
            // Lit as RoleSection.tsx lights it: Auto with no roles.
            NSArray<NSString*>* roles = controller.roles;
            bool on = strcmp(p.role, "auto") == 0 ? roles.count == 0 : [roles containsObject:@(p.role)];
            return on ? 1.0 : 0.0;
        }
        case Kind::Reset:
        case Kind::PresetStep:
            return NAN;
    }
    return NAN;
}

/// The IPC message that sets a dial, Play or a role to `value`, in the
/// parameter's units: the one its control in the UI sends, setting rather
/// than toggling.
NSDictionary* messageFor(const Parameter& p, double value) {
    bool on = value > 0.5;
    switch (p.kind) {
        case Kind::Knob:
            return @{@"type": @"param", @"index": @(p.address), @"value": @(value)};
        case Kind::Mirror:
            return @{@"type": @"setMirror", @"value": @(value / 100.0)};
        case Kind::Style:
            return @{
                @"type": p.address == A2aParamCoarseStyle ? @"setCoarseStyle" : @"setFineStyle",
                @"value": @(A2aKnobToStyle(value)),
            };
        case Kind::Play:
            return @{@"type": @"togglePlay", @"value": @(on)};
        case Kind::Role:
            if (strcmp(p.role, "auto") == 0) return @{@"type": @"toggleAutoRole", @"value": @(on)};
            return @{@"type": @"toggleRole", @"role": @(p.role), @"value": @(on)};
        case Kind::Reset:
        case Kind::PresetStep:
            return nil;
    }
    return nil;
}

/// The IPC message a press of Reset, Next or Previous preset sends.
NSDictionary* pressMessageFor(const Parameter& p) {
    if (p.kind == Kind::Reset) return @{@"type": @"resetModel"};
    if (p.kind == Kind::PresetStep) return @{@"type": @"stepPreset", @"delta": @(p.delta)};
    return nil;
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
    uint64_t old = states_[slot].load(std::memory_order_relaxed);
    for (;;) {
        AUValue previous = unpack_value(old);
        uint64_t flags = (old & kFlags) | kPending;
        // A press shorter than a tick still counts.
        if ((value > 0.5f) != (previous > 0.5f)) {
            flags |= (value > 0.5f ? kSawOn : kSawOff);
        }
        uint64_t next = pack(value, flags);
        if (states_[slot].compare_exchange_weak(old, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            return;
        }
    }
}

HelloA2aAUParameterQueue::Snapshot HelloA2aAUParameterQueue::take(int slot) {
    uint64_t old = states_[slot].load(std::memory_order_relaxed);
    for (;;) {
        if ((old & kFlags) == 0) {
            return {unpack_value(old), false, false, false};
        }
        uint64_t next = old & ~kFlags;
        if (states_[slot].compare_exchange_weak(old, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            return {unpack_value(old), (old & kPending) != 0, (old & kSawOn) != 0, (old & kSawOff) != 0};
        }
    }
}

bool HelloA2aAUParameterQueue::show(int slot, AUValue value) {
    uint64_t old = states_[slot].load(std::memory_order_relaxed);
    for (;;) {
        if (old & kPending) return false;
        uint64_t next = pack(value, 0);
        if (states_[slot].compare_exchange_weak(old, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            return true;
        }
    }
}

@implementation HelloA2aAUParameters {
    AUParameterTree* _tree;
    NSArray<AUParameter*>* _parameters;  // In slot order.
    HelloA2aAUParameterQueue _queue;
    // Main thread.
    BOOL _showing;
    // When presses shown from the plugin's UI turn back off. 0 for none.
    NSTimeInterval _pulseEnds[HelloA2aAUParameterQueue::kMaxSlots];
    // Knobs, Play and the roles: the app's value when last seen, and what the
    // plugin applied from the host this tick, which the app has taken by the
    // next. NaN for none.
    double _appValues[HelloA2aAUParameterQueue::kMaxSlots];
    double _applied[HelloA2aAUParameterQueue::kMaxSlots];
}

- (instancetype)initWithProcessor:(HelloA2aProcessor*)processor {
    if (self = [super init]) {
        std::fill(std::begin(_appValues), std::end(_appValues), NAN);
        std::fill(std::begin(_applied), std::end(_applied), NAN);
        NSMutableArray* parameters = [NSMutableArray array];
        for (const Parameter& p : kParameters) {
            int slot = static_cast<int>(parameters.count);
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
                                           dependentParameters:dependentAddressesFor(p)];
            double initial = std::clamp(initialValueOf(p, processor), p.min, p.max);
            AUValue initialAU = static_cast<AUValue>(initial);
            parameter.value = initialAU;
            _queue.init_value(slot, initialAU);
            if (!isTrigger(p)) _appValues[slot] = initial;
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

- (void)syncWithController:(HelloA2aController*)controller
                    params:(NSDictionary<NSString*, NSNumber*>*)params {
    // What the plugin applied last tick, which the app has taken since.
    double appliedBefore[HelloA2aAUParameterQueue::kMaxSlots];
    std::copy(std::begin(_applied), std::end(_applied), appliedBefore);
    std::fill(std::begin(_applied), std::end(_applied), NAN);

    uint32_t set = 0;
    BOOL appliedAny = NO;
    for (int slot = 0; slot < kCount; ++slot) {
        HelloA2aAUParameterQueue::Snapshot snap = _queue.take(slot);
        if (!snap.pending) continue;
        set |= (1u << slot);
        _pulseEnds[slot] = 0;  // The host's value stands.
        const Parameter& p = kParameters[slot];
        if (isTrigger(p)) {
            if (snap.turned_on) {
                [self pressSlot:slot controller:controller];
                appliedAny = YES;
            }
        } else if (isDial(p) || snap.turned_on || snap.turned_off) {
            if ([self applySlot:slot value:snap.value controller:controller params:params]) {
                appliedAny = YES;
            }
        }
    }
    [self endPulsesAt:NSProcessInfo.processInfo.systemUptime];
    NSDictionary<NSString*, NSNumber*>* currentParams = appliedAny ? [controller paramsState] : params;
    [self showStateOfController:controller params:currentParams skipping:set appliedBefore:appliedBefore];
}

/// Sets a dial to the host's value, or turns Play or a role on or off, unless
/// the app has it so already.
- (BOOL)applySlot:(int)slot
            value:(AUValue)rawValue
       controller:(HelloA2aController*)controller
           params:(NSDictionary*)params {
    const Parameter& p = kParameters[slot];
    double value = isDial(p) ? knobValue(rawValue, p) : (rawValue > 0.5f ? 1.0 : 0.0);
    if (sameValue(appValueOf(p, controller, params), value, p)) return NO;
    _applied[slot] = value;
    NSDictionary* message = messageFor(p, value);
    [controller handleScriptMessage:message[@"type"] body:message];
    return YES;
}

- (void)pressSlot:(int)slot controller:(HelloA2aController*)controller {
    NSDictionary* message = pressMessageFor(kParameters[slot]);
    [controller handleScriptMessage:message[@"type"] body:message];
}

/// Shows the app's dial values, whether it's playing and which roles are on,
/// as they change: so the DAW sees the plugin's UI, its transport, or a
/// preset change them. Only changes, and not the host's own: the DAW takes a
/// value the plugin sets for a manual override, so the plugin never sets one
/// back over the host's.
- (void)showStateOfController:(HelloA2aController*)controller
                       params:(NSDictionary*)params
                     skipping:(uint32_t)set
                appliedBefore:(const double*)appliedBefore {
    for (int slot = 0; slot < kCount; ++slot) {
        const Parameter& p = kParameters[slot];
        // Triggers have no value in the app. A slot the host just set is
        // seen once the app has taken its value, next tick.
        if (isTrigger(p) || (set & (1u << slot))) continue;
        double current = appValueOf(p, controller, params);
        if (std::isnan(current)) continue;
        double value = std::clamp(current, p.min, p.max);
        if (sameValue(value, _appValues[slot], p)) continue;
        if (sameValue(value, appliedBefore[slot], p) || sameValue(value, _parameters[slot].value, p)) {
            _appValues[slot] = value;
            continue;
        }
        if ([self show:static_cast<AUValue>(value) inSlot:slot]) {
            _appValues[slot] = value;
        }
    }
}

- (void)showUIMessage:(NSDictionary*)message ofController:(HelloA2aController*)controller {
    int slot = [self slotPressedBy:message controller:controller];
    if (slot < 0) return;
    // On, and back off a moment later: one press, as the DAW sees it.
    if ([self show:1.0f inSlot:slot]) {
        _pulseEnds[slot] = NSProcessInfo.processInfo.systemUptime + kPulseSeconds;
    }
}

/// Turns presses shown from the plugin's UI back off.
- (void)endPulsesAt:(NSTimeInterval)now {
    for (int slot = 0; slot < kCount; ++slot) {
        if (_pulseEnds[slot] == 0 || now < _pulseEnds[slot]) continue;
        _pulseEnds[slot] = 0;
        [self show:0.0f inSlot:slot];
    }
}

/// Reset for the UI's Reset, and Next or Previous preset for selecting the
/// preset just below or above the selected one. Play and the roles show the
/// app's state instead.
- (int)slotPressedBy:(NSDictionary*)message controller:(HelloA2aController*)controller {
    NSString* type = message[@"type"];
    if ([type isEqual:@"resetModel"]) return slotForAddress(kResetAddress);
    if ([type isEqual:@"selectPreset"]) {
        NSInteger direction = [controller presetStepDirectionToId:message[@"id"]];
        if (direction > 0) return slotForAddress(kNextPresetAddress);
        if (direction < 0) return slotForAddress(kPreviousPresetAddress);
    }
    return -1;
}

/// Sets a value for the host to see, which the plugin doesn't then apply as
/// the host's. Returns NO if the host concurrently pushed a pending value.
- (BOOL)show:(AUValue)value inSlot:(int)slot {
    if (!_queue.show(slot, value)) return NO;
    _showing = YES;
    [_parameters[slot] setValue:value originator:nil];
    _showing = NO;
    return YES;
}

@end

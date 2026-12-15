#pragma once
#import <AudioToolbox/AudioToolbox.h>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>

namespace hello_a2a {
class HelloA2aProcessor;
}

@class HelloA2aController;

/// Host parameter changes waiting for the main thread. Hosts set values from
/// any thread, or send them to the render block as events. Lock-free: each
/// slot packs its value and pending/edge flags into one 64-bit atomic so
/// main-thread reads never tear and `show` never clobbers a concurrent host
/// write.
class HelloA2aAUParameterQueue {
public:
    static constexpr int kMaxSlots = 32;

    struct Snapshot {
        AUValue value = 0.0f;
        bool pending = false;
        bool turned_on = false;
        bool turned_off = false;
    };

    /// Render thread: queues the parameter events in a render cycle's list.
    void push_events(const AURenderEvent* events);
    void push(AUParameterAddress address, AUValue value);
    /// Atomically takes and clears a slot's pending/edge flags while leaving
    /// its latest value intact.
    Snapshot take(int slot);
    AUValue value(int slot) const { return unpack_value(states_[slot].load(std::memory_order_acquire)); }
    /// A value the plugin shows, rather than one the host set: the host's next
    /// change turns on or off from it. Returns false (without overwriting) if
    /// the host already pushed a pending value for this slot.
    bool show(int slot, AUValue value);
    /// Initial setup only, before the tree is exposed to the host.
    void init_value(int slot, AUValue value) {
        states_[slot].store(pack(value, 0), std::memory_order_release);
    }

private:
    static constexpr uint64_t kPending = 1ull << 32;
    static constexpr uint64_t kSawOn = 1ull << 33;
    static constexpr uint64_t kSawOff = 1ull << 34;
    static constexpr uint64_t kFlags = kPending | kSawOn | kSawOff;

    static uint64_t pack(AUValue value, uint64_t flags) {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        return static_cast<uint64_t>(bits) | flags;
    }

    static AUValue unpack_value(uint64_t state) {
        uint32_t bits = static_cast<uint32_t>(state & 0xFFFFFFFFull);
        AUValue value = 0.0f;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

    std::array<std::atomic<uint64_t>, kMaxSlots> states_{};
};

/// A change from the app for DAWs: every control the app lets you MIDI-learn
/// (ui/src/midi/midiTargets.ts) is an AU parameter, so the DAW maps MIDI and
/// automation to it instead. The presets are the exception: Next preset and
/// Previous preset step through the group the UI shows (Custom included).
///
/// Knobs take the app's values, over the ranges the app's controls share
/// (HelloA2aParams.h); Mirror, Coarse Style and Fine Style the values their
/// knobs show, set through the same native messages. Each shows its value as
/// the UI does, some as percentages. Play and the roles are on or off as the
/// app is: on plays, or turns the role on, off stops, or turns it off, and
/// each shows the app's state however it changed. Reset and Next and Previous
/// preset press as their value turns on (above half), not as it turns off.
/// Pressing Reset in the plugin's UI turns its parameter on and back off, so
/// the DAW sees the press, and so does selecting the preset that Next or
/// Previous preset would.
@interface HelloA2aAUParameters : NSObject

/// Initializes the parameter tree synchronously from `processor`'s defaults,
/// so hosts inspecting `parameterTree` right after off-main-thread
/// instantiation see true defaults rather than range minimums.
- (instancetype)initWithProcessor:(hello_a2a::HelloA2aProcessor*)processor;

/// The audio unit's parameter tree.
@property (nonatomic, readonly) AUParameterTree* tree;

/// For the render block. Lives as long as this object.
@property (nonatomic, readonly) HelloA2aAUParameterQueue* queue;

/// Main thread, on every controller tick: applies the host's changes through
/// the controller's IPC, and shows the controller's values in the tree so
/// the DAW sees changes made in the plugin's UI. `params` is the controller's
/// current `paramsState` snapshot for this tick.
- (void)syncWithController:(HelloA2aController*)controller
                    params:(NSDictionary<NSString*, NSNumber*>*)params;

/// Main thread, for each message the plugin's UI sends, before the app
/// handles it: shows a press of Reset, or of Next or Previous preset, on its
/// parameter.
- (void)showUIMessage:(NSDictionary*)message ofController:(HelloA2aController*)controller;

@end

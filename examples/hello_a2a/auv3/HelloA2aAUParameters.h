#pragma once
#import <AudioToolbox/AudioToolbox.h>
#include <array>
#include <atomic>
#include <cstdint>

@class HelloA2aController;

/// Host parameter changes waiting for the main thread. Hosts set values from
/// any thread, or send them to the render block as events. Lock-free.
class HelloA2aAUParameterQueue {
public:
    static constexpr int kMaxSlots = 32;

    /// Render thread: queues the parameter events in a render cycle's list.
    void push_events(const AURenderEvent* events);
    void push(AUParameterAddress address, AUValue value);
    /// The slots set since the last take; `value` has each one's latest.
    uint32_t take() { return pending_.exchange(0, std::memory_order_acquire); }
    /// The slots that turned on (above half), or off, since the last take,
    /// however briefly.
    uint32_t take_ons() { return ons_.exchange(0, std::memory_order_acquire); }
    uint32_t take_offs() { return offs_.exchange(0, std::memory_order_acquire); }
    AUValue value(int slot) const { return values_[slot].load(std::memory_order_relaxed); }
    /// A value the plugin shows, rather than one the host set: the host's next
    /// change turns on or off from it.
    void show(int slot, AUValue value) { values_[slot].store(value, std::memory_order_relaxed); }

private:
    std::array<std::atomic<AUValue>, kMaxSlots> values_{};
    std::atomic<uint32_t> pending_{0};
    std::atomic<uint32_t> ons_{0};
    std::atomic<uint32_t> offs_{0};
};

/// A change from the app for DAWs: every control the app lets you MIDI-learn
/// (ui/src/midi/midiTargets.ts) is an AU parameter, so the DAW maps MIDI and
/// automation to it instead.
///
/// Knobs take the app's values, over the ranges the app's controls share
/// (HelloA2aParams.h); Mirror, Coarse Style and Fine Style the values their
/// knobs show, set through the same native messages. Each shows its value as
/// the UI does, some as percentages. Reset, the presets and the role buttons
/// press as their value turns on (above half), not as it turns off. Play is
/// the playing state: on plays, off stops, and it shows whether the plugin is
/// playing, however it started or stopped. Pressing Reset, a preset or a role
/// in the plugin's UI turns its parameter on and back off, so the DAW sees the
/// press. Preset selection covers the first five presets rather than every
/// one.
@interface HelloA2aAUParameters : NSObject

/// The audio unit's parameter tree.
@property (nonatomic, readonly) AUParameterTree* tree;

/// For the render block. Lives as long as this object.
@property (nonatomic, readonly) HelloA2aAUParameterQueue* queue;

/// Main thread, on every controller tick: applies the host's changes through
/// the controller's IPC, and shows the controller's values in the tree so
/// the DAW sees changes made in the plugin's UI.
- (void)syncWithController:(HelloA2aController*)controller;

/// Main thread, for each message the plugin's UI sends: shows a press of
/// Reset, a preset or a role on its parameter.
- (void)showUIMessage:(NSDictionary*)message ofController:(HelloA2aController*)controller;

@end

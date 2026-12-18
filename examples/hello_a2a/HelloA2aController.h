#pragma once
#import "MagentaWebHostController.h"
#include "HelloA2aProcessor.h"
#include <optional>
#include <string>

@protocol HelloA2aAudioIO;

/// Settings from the command line (`hello_a2a --help`). Unset fields leave the
/// app's own values alone.
struct HelloA2aLaunchOptions {
    /// Loaded for this run only; never saved as the selected model.
    std::string model_dir;
    std::string audio_encoder_path;
    std::string input_file;
    std::optional<float> temperature;
    std::optional<int> top_k;
    std::optional<float> cfg_musiccoca;
    std::optional<float> cfg_audio;
    std::optional<float> io_offset_frames;
    std::optional<int> virtual_capacity;
    std::optional<float> loopback_gain;
    std::optional<bool> loopback_tokens;
    /// Override the model's metadata for every model loaded this run.
    std::optional<bool> cfg;
    std::optional<bool> distilled;
    std::optional<bool> dad_alpha;
};

/// Web host for hello_a2a. Maps UI messages onto the processor, audio I/O,
/// calibration and export, and pushes state back to the UI.
@interface HelloA2aController : MagentaWebHostController

- (instancetype)initWithProcessor:(hello_a2a::HelloA2aProcessor*)processor
                          audioIO:(id<HelloA2aAudioIO>)audioIO
                    launchOptions:(const HelloA2aLaunchOptions&)launchOptions;

/// Stops audio and inference and restores the hardware buffer size.
- (void)shutdown;

/// View menu: opens or closes the UI's developer drawer.
- (void)toggleDevDrawer:(id)sender;

// ─── For hosts ───────────────────────────────────────────────────────────────
// The Audio Unit (auv3/) runs this controller inside a DAW. It reads what it
// follows here, calls these typed mutators for host-driven state changes, and
// drives MIDI-mappable actions through `handleScriptMessage:` as the UI does.

/// Whether the controller listens to every MIDI source and forwards it to the
/// UI for MIDI learn. YES; a subclass whose host maps MIDI returns NO.
@property (nonatomic, readonly) BOOL directMidiEnabled;

/// Whether the processor records audio and tokens in RAM for Save Audio. YES
/// in the standalone app; NO in a DAW plugin where the host records the track.
@property (nonatomic, readonly) BOOL recordExportEnabled;

/// The params as the UI gets them (`params` state), keyed by A2aParamIndex.
- (NSDictionary<NSString*, NSNumber*>*)paramsState;

/// Applies a param as the UI's `param` message does. Without `persist`, it
/// isn't saved as the app's own setting (a project restoring its values).
- (void)applyParam:(int)index value:(float)value persist:(BOOL)persist;

/// Loads a downloaded model. Without `persist`, leaves the saved last-used
/// model in NSUserDefaults untouched (a project restoring its model).
- (void)selectModel:(NSString*)name persist:(BOOL)persist;

- (void)setPlaying:(BOOL)playing;
- (void)sendDevices;
- (void)selectPresetWithId:(NSString*)presetId;
- (void)setTextPrompt:(NSString*)text;
- (void)clearPrompt;
- (void)setMirror:(float)position;
- (void)setCoarseStyle:(float)coarse fineStyle:(float)fine;
- (void)setVirtualCapacity:(int)virtualCapacity restart:(BOOL)restart;

@property (nonatomic, readonly) BOOL isPlaying;
@property (nonatomic, readonly) BOOL isLoading;
@property (nonatomic, readonly) BOOL isCalibrating;

/// Mirror sets Coarse and Fine Style, rather than Live Input Style.
@property (nonatomic, readonly) BOOL mirrorGuided;

/// The model loaded or loading, or nil.
@property (nonatomic, readonly, copy) NSString* modelName;

/// The prompt conditioning the model (`currentPrompt` state), or nil.
@property (nonatomic, readonly, copy) NSDictionary* currentPrompt;

/// The roles the model plays (`roles` state); none is Auto.
@property (nonatomic, readonly, copy) NSArray<NSString*>* roles;

/// The playout cushion, in 48 kHz samples.
@property (nonatomic, readonly) int virtualCapacity;

/// Whether the input is a file or demo loop, not live audio.
- (BOOL)isFileInput;

/// The preset group the UI shows (`presetGroup` state) and its stable key
/// (`"user"` or `"factory:<name>"`) for project persistence.
@property (nonatomic, readonly) NSInteger presetGroup;
@property (nonatomic, readonly, copy) NSString* presetGroupKey;
- (void)selectPresetGroup:(NSInteger)index;
- (void)selectPresetGroupByKey:(NSString*)key;

/// The preset `stepPreset` with `delta` would select, or nil.
- (NSString*)presetIdSteppedBy:(NSInteger)delta;

/// +1 if selecting `presetId` steps to the next preset in the shown group,
/// -1 for the previous preset (preferring direct neighbours over wrap-around),
/// or 0 otherwise.
- (NSInteger)presetStepDirectionToId:(NSString*)presetId;

/// Loads the command-line model, else the last used (else the first
/// downloaded), as the app does once its UI loads, unless one is loaded or
/// loading.
- (void)selectStartModel;

@end

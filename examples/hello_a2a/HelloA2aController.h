#pragma once
#import "MagentaWebHostController.h"
#include "HelloA2aProcessor.h"
#include <optional>
#include <string>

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
                    launchOptions:(const HelloA2aLaunchOptions&)launchOptions;

/// Stops audio and inference and restores the hardware buffer size.
- (void)shutdown;

/// View menu: opens or closes the UI's developer drawer.
- (void)toggleDevDrawer:(id)sender;

@end

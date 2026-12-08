# Hello A2A

Real-time audio processing application demonstrating Waveform Alignment and Latency Compensation for Audio-to-Audio (A2A) models using `magentart::core`.

## Overview

`hello_a2a` is a standalone macOS application (with a React UI) that processes audio in real-time. It is designed to demonstrate how to handle input/output latency and align generated audio with input audio, which is crucial for seamless audio-to-audio transformations.

## Features

-   **Real-time Audio I/O**: Low-latency audio processing using `AVAudioEngine`.
-   **Waveform Visualization**: Real-time display of Input, Output, and Mixed waveforms.
-   **Latency Compensation**: Tools to align generated audio with input audio.
-   **Launcher Mode**: GUI interface to select models, encoders, and configure settings before starting the engine.
-   **CLI Mode**: Can be launched directly with model paths for immediate execution.
-   **MIDI Learn**: Map MIDI CC and Notes to UI controls.
-   **Loopback Modes**: Support for audio and token-based loopback.

## Build

From the repo root:

```bash
cmake . -B build
cmake --build build --target deploy_mrt3_hello_a2a -j10
```

The app will be deployed to `~/Applications/MRT3 - Hello A2A.app`.

## Running

### Launcher Mode

Launch the app without arguments (e.g., from `~/Applications`). It will open with a launcher screen where you can select:
-   Model Directory (`.mlxfn`)
-   Audio Encoder Path (`.mlxfn`)
-   Buffer Size, Virtual Capacity, and other flags.

### CLI Mode

Launch the binary directly from the terminal with a model directory and the
SpectroStream step encoder:

```bash
~/Applications/"MRT3 - Hello A2A.app"/Contents/MacOS/hello_a2a \
    ~/Documents/Magenta/magenta-rt-v3/models/mrt3_base \
    ~/Documents/Magenta/magenta-rt-v3/resources/spectrostream/spectrostream_encoder_step.mlxfn \
    [flags]
```

#### Available Flags

Unset flags keep the app's defaults (or, for `--cfg`, `--distilled` and
`--dad_alpha`, the model's metadata).

-   `--input_file`: Input audio file to use instead of the microphone.
-   `--temperature`: Sampling temperature (default: 1.0).
-   `--top_k`: Top-k sampling (default: 30).
-   `--cfg_musiccoca`: Style (MusicCoCa) guidance scale (default: 1.4).
-   `--cfg_audio`: Input-audio guidance scale (default: 0.6).
-   `--io_offset_frames`: I/O offset in frames (default: 1.5; normally set by calibration).
-   `--virtual_capacity`: Playback cushion in samples (default: 6144).
-   `--loopback_gain`: Audio loopback gain (default: 1.25).
-   `--loopback_tokens`: Loop back SpectroStream tokens instead of audio.
-   `--cfg`, `--distilled`, `--dad_alpha`: Force these on or off, overriding the model's metadata.
-   `--skip_model_load`: Don't load a model at launch.
-   `--releases_url`: Where to check for a newer release (`releases.json`; `file://` works too).

## Key Concepts

### Latency Compensation

`hello_a2a` carefully tracks hardware latency and internal buffering to suggest an `io_offset_frames` value. This ensures that the generated audio aligns perfectly with the input stream.

### Virtual Capacity & Playout Cushion

The `--virtual_capacity` flag sets the size of the playback ring buffers. The ring is primed to this level before playback starts to act as a buffer against slow model steps (underrun cushion).

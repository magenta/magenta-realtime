# MRT3 - Hello A2A (AUv3)

MRT3 - Hello A2A as an AUv3 audio effect for DAWs: the track's audio is the model's input, and the plugin outputs the generated audio. It shows the app's UI and behaves as the app does, apart from the changes listed below. See [INSTALL.md](INSTALL.md) for installing and using it.

## Build

From the repo root:

```bash
examples/scripts/build-all.sh a2a
```

This builds and deploys both the app and `~/Applications/MRT3 - Hello A2A (AU).app`, which contains the plugin (`HelloA2A_AU.appex`, AudioComponent `aufx MGA3 Goog`). It also registers the plugin. Validate it with:

```bash
auval -v aufx MGA3 Goog
```

As with the app, the plugin loads the UI from the Vite dev server on port 62422 when one is running, so UI changes show up live.

## How it reuses the app

The plugin builds the app's native code in unchanged: `HelloA2aController`, `HelloA2aProcessor`, `HelloA2aCalibration`, `HelloA2aExport`, the live style and calibration engines, and the common Objective-C helpers. It also bundles the same UI, presets and demo loops.

| File | Role |
| --- | --- |
| `HelloA2aHostAudioIO.mm` | Implements `HelloA2aAudioIO.h` in place of the app's `HelloA2aAudioIO.mm`. Instead of AVAudioEngine and devices, `HelloA2aHostAudio` moves the host's audio in and out of the processor's rings in the AU's render block. It resamples to and from 48 kHz, selects the input channels, meters, and runs the calibration hooks. The controller sees one "Track" input and output. |
| `HelloA2aAUController.mm` | A `HelloA2aController` subclass with one section per change below. It only uses the controller's API (`handleScriptMessage:` and the state it pushes), as the UI does. |
| `HelloA2aAUParameters.mm` | The app's MIDI-mappable controls as AU parameters. |
| `ui_changes.css` | The plugin's changes to the app's UI, added to every page the plugin's web view loads. |
| `HelloA2aAudioUnit.mm` | The `AUAudioUnit` (busses, pulling input, bypass, latency, `fullState`) and the `AUViewController` that shows the controller's view. ⌘⇧D opens the Developer Drawer, which the app has in its View menu. |
| `HelloA2aAUHostApp.mm` | The container app that registers the extension. |

## Changes from the app

Each change is made from the plugin's own files, against what the app already exposes: the IPC messages and pushed state in `ui/src/ipc.ts`, and stable attributes in its UI. When the app changes, the last column says what to check.

| Change | Why | Where | Relies on, in the app |
| --- | --- | --- | --- |
| The track's audio in place of audio devices | The DAW owns audio | `HelloA2aHostAudioIO.mm` | `HelloA2aAudioIO.h` |
| Keeps ticking with its window closed; loads the start model when the host first plays | A plugin's UI may stay closed | Controller: *runs with its window closed* | `tick`, `uiDidBecomeReady` |
| The host's play and stop work Play; reports latency for delay compensation | The DAW's transport and timeline | Controller: *follows the host* | `togglePlay`, `listDevices`, the `settings` and `params` state |
| Saves the model, prompt (preset or text), params and Mirror with the project. Mirror comes back once the model has loaded, as which params it sets depends on the model; a prompt or Mirror set while it loads wins | A plugin comes back with its project | Controller: *saves with the project*; `fullState` | `selectModel`, `param`, `selectPreset`, `textPrompt`, `setMirror`, `setCoarseStyle`, `setFineStyle`; the `currentPrompt` and `mirrorGuided` state |
| Hides Save Audio | The DAW records | `ui_changes.css` | `aria-label="Save audio"` in `App.tsx` |
| Hides MIDI Map and ignores the app's own MIDI input | The DAW maps MIDI | `ui_changes.css`; controller: *MIDI comes from the DAW* | `aria-label="MIDI map"` in `App.tsx`; the `midiEvent` event |
| Every MIDI-mappable control is an AU parameter: knobs over the app's ranges, Mirror and Coarse and Fine Style as their knobs show them, presets the first five. Play follows the app's playing state; pressing Reset, a preset or a role in the UI shows on its parameter | The DAW maps MIDI and automation to parameters | `HelloA2aAUParameters.mm`; the controller's `uiMessageHandler` | `ui/src/midi/midiTargets.ts`; `kParamSpecs` in `HelloA2aController.mm`; the knobs' scales and percentages in `MirrorSection.tsx`, `GenerationSection.tsx` and `ParamKnob.tsx`; `setMirror`, `setCoarseStyle`, `setFineStyle`, `toggleRole`, `toggleAutoRole`, `resetModel`, `selectPreset`; the `params`, `isPlaying`, `mirrorGuided` and `promptPresets` state |
| Hides the input and output devices and the input channel, below the display and in Direct Input Calibration, and takes the track's channels as they come | The DAW routes the track's audio | `ui_changes.css`; controller: *follows the host* | The `input-device`, `input-channels` and `output-device` ids in `DeviceBar.tsx`; `calibration-input-device` and `calibration-output-device` in `CalibrationFlow.tsx`; the `InputChannelMode` param |
| Keeps WebKit painting | The plugin's remote view looks occluded to WebKit | Controller: *the UI, for a DAW* | — |
| Shows the recalled-offset callout once an instance | The UI reloads each time the window opens | Controller: *the UI, for a DAW* | The `ioOffsetRecalled` event |

The UI otherwise stays as the app lays it out: the hidden dropdowns keep their space, and nothing else moves for the hidden buttons.

A hidden control whose attribute changes comes back into view, and a renamed message or state key stops its change working. `ui_changes.css` and the "Relies on" column name each one to check.

## Parameters

| Parameter | Address | Does |
| --- | --- | --- |
| Temperature, Top-K, Coherence, Style strength, Input strength, Role strength, Input gain, Output gain | The param's `A2aParamIndex` | Sets the param over the app's range, snapped to its step, and shows it as the app does: Coherence and the strengths as percentages of their range |
| Mirror | 73 (Live Input Style's) | 0–100, as on its knob's cap. Sends `setMirror`, and shows Mirror's position whichever params it's setting |
| Coarse Style, Fine Style | Their `A2aParamIndex` | Their knobs' 1 (the prompt) to 0 (the input), shown as 100% to 0% as on the knobs. Send `setCoarseStyle` and `setFineStyle`, which take effect while Mirror sets them |
| Play | 1000 | Plays while on, stops when off. Shows whether the plugin is playing, however it started or stopped (the DAW's transport, the UI's Play button) |
| Reset | 1001 | Resets the engine as the value turns on |
| Preset 1–5 | 1002–1006 | Loads that preset of the first preset group as the value turns on |
| Auto, Drums, Bass and Other roles | 1007–1010 | Toggle that Active Roles button as the value turns on, as its MIDI mapping does in the app |

The knobs' ranges copy `kParamSpecs` in `HelloA2aController.mm`. The plugin logs a warning when the app's no longer match.

Reset, the presets and the roles act as their value turns on (above half), never as it turns off: a momentary button acts on each press, and a mapping that toggles (Live's for MIDI notes) on every other one. Pressing them in the plugin's UI turns their parameter on, and back off 0.15 s later, so the DAW sees and can record the press, and Live's Configure mode finds them.

The tree follows the app's knob values and playing state as they change. Changes the host made aren't shown back: Live takes a value the plugin sets for a manual override of its automation. The parameter values the base class saves in `fullState` are left out on restore: the project state holds every param, and restoring a button's value would press it.

## Timing

The I/O offset works as in the app. The plugin reports `max(0, virtual capacity − (6 − offset) × 1920)` samples as its latency, with the offset in 40 ms frames. At the offsets a calibration gives for live playing, that's 0: the model's anticipation covers the round trip, as it does in the app. From 112 ms up (with the default 6144-sample cushion), the DAW's delay compensation keeps the output in time with pre-recorded tracks.

## Other differences

- **Settings:** the plugin keeps its own settings (saved offset, last model) in its sandbox container. Models, resources and saved presets are shared with the app in `~/Documents/Magenta/magenta-rt-v3`.
- **Preset previews** play on the system output rather than through the DAW.
- **Audio-file prompts** aren't restored with a project. Offline bounces aren't supported; bounce or record in real time.

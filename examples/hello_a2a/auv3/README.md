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

The plugin is the app, built for a DAW. Both targets link the shared `hello_a2a_core` object library (`HelloA2aController`, `HelloA2aProcessor`, `HelloA2aCalibration`, `HelloA2aExport`, the live style and calibration engines, and the common Objective-C helpers) and bundle the same UI, presets and demo loops via `hello_a2a_resource_copy_commands`. The app has a few hooks for it:

| In the app | For the plugin |
| --- | --- |
| `HelloA2aParams.h` | The controls' ranges, labels, units and percentage display (`kA2aParamSpecs`), the labels of the buttons (`kA2aControlLabels`), and how Mirror and the Style knobs show Coarse and Fine Style. The controller gives them to the UI (`paramSpecs`, and `controlLabels` before it loads), and the AU parameters take theirs from the same tables (verified at compile time with `static_assert`s) |
| `HelloA2aController.h`, *For hosts* | What the plugin follows (`paramsState`, `isPlaying`, `isLoading`, `isCalibrating`, `mirrorGuided`, `modelName`, `currentPrompt`, `roles`, `presetGroupKey`, `virtualCapacity`, …), typed mutators for restoring a project (`applyParam:value:persist:`, `selectModel:persist:`, `selectPresetWithId:`, `setTextPrompt:`, `clearPrompt`, `selectPresetGroupByKey:`, `setMirror:`, `setCoarseStyle:fineStyle:`, `setVirtualCapacity:restart:`), `presetStepDirectionToId:`, `selectStartModel`, `directMidiEnabled`, and `recordExportEnabled` |
| `HelloA2aAudioIO.h` | `@protocol HelloA2aAudioIO` (injected into `HelloA2aController` and enforced with `-Werror=protocol`), including `requiresMicPermission`, plus shared channel-selection, peak-metering and output-gain helpers (`hello_a2a::audio`) |
| `MagentaWebHostController.h` | `tickWhileHidden`, so the controller keeps ticking with the plugin's window closed; `initialUIState`, which gives the UI the buttons' labels before its first render, as when they were the UI's own |
| `ui/src/ipc.ts` | `isAUv3` (`window.__HOST_MODE__`), which leaves out the controls the DAW handles |

The plugin's own files:

| File | Role |
| --- | --- |
| `HelloA2aHostAudioIO.mm` | Conforms to `@protocol HelloA2aAudioIO` (`HelloA2aHostAudioIO`) over `HelloA2aHostAudio`, which moves the host's audio in and out of the processor's rings in the AU's render block. It resamples to and from 48 kHz, shares the app's channel-selection, metering and output-gain helpers, and runs the calibration hooks. The controller sees one "Track" input and output. |
| `HelloA2aAUController.mm` | A `HelloA2aController` subclass with one section per change below. |
| `HelloA2aAUParameters.mm` | The app's MIDI-mappable controls as AU parameters. |
| `HelloA2aAudioUnit.mm` | The `AUAudioUnit` (busses, pulling input, bypass, latency, `fullState`) and the `AUViewController` that shows the controller's view. ⌘⇧D opens the Developer Drawer, which the app has in its View menu. |
| `HelloA2aAUHostApp.mm` | The container app that registers the extension. |

## Changes from the app

| Change | Why | Where |
| --- | --- | --- |
| The track's audio in place of audio devices | The DAW owns audio | `HelloA2aHostAudioIO.mm` |
| Keeps ticking with its window closed; loads the start model when the host first plays | A plugin's UI may stay closed | Controller: *runs with its window closed* |
| The host's play and stop work Play; reports latency for delay compensation | The DAW's transport and timeline | Controller: *follows the host* |
| Saves the model, prompt (preset or text), preset group (by stable key), playout cushion (`virtualCapacity`), params and Mirror with the project, and restores them without changing the plugin's own settings. Mirror comes back once the model has loaded, as which params it sets depends on the model; a prompt or Mirror set while it loads wins | A plugin comes back with its project | Controller: *saves with the project*; `fullState` |
| Leaves out Save audio, MIDI map, Offset, Calibrate, and the input and output devices and input channel (below the display); takes the track's channels as they come | The DAW records, maps MIDI and routes the track's audio; the plugin keeps its default offset | The UI, where `isAUv3`; controller: *follows the host* |
| Doesn't listen to MIDI sources or buffer export audio in RAM | The DAW maps MIDI to the parameters and records the track itself | Controller: *DAW owns MIDI and recording* |
| Every MIDI-mappable control is an AU parameter: knobs over the app's ranges, and Mirror and Coarse and Fine Style as their knobs show them. Presets are Next and Previous preset, through the group the UI shows. Play and the roles follow the app's state; pressing Reset in the UI, or selecting the preset Next or Previous preset would, shows on its parameter | The DAW maps MIDI and automation to parameters | `HelloA2aAUParameters.mm`; the controller's `uiMessageHandler` |
| Keeps WebKit painting | The plugin's remote view looks occluded to WebKit | Controller: *the UI, for a DAW* |

The UI otherwise stays as the app lays it out: the hidden dropdowns keep their space, and nothing else moves for the buttons left out.

## Parameters

| Parameter | Address | Does |
| --- | --- | --- |
| Temperature, Top-K, Coherence, Style strength, Input strength, Role strength, Input gain, Output gain | The param's `A2aParamIndex` | Sets the param over the app's range, snapped to its step, and shows it as the app does: Coherence and the strengths as percentages of their range |
| Mirror | 73 (Live Input Style's) | 0–100, as on its knob's cap. Sends `setMirror`, and shows Mirror's position whichever params it's setting |
| Coarse Style, Fine Style | Their `A2aParamIndex` | Their knobs' 1 (the prompt) to 0 (the input), shown as 100% to 0% as on the knobs. Send `setCoarseStyle` and `setFineStyle`, which take effect while Mirror sets them |
| Play | 1000 | Plays while on, stops when off. Shows whether the plugin is playing, however it started or stopped (the DAW's transport, the UI's Play button) |
| Reset | 1001 | Resets the engine as the value turns on |
| Auto, Drums, Bass and Other roles | 1007–1010 | On while that Active Roles button is lit. Turning one on or off sets that role (`toggleRole` and `toggleAutoRole` with a `value`), and each shows the roles however they change (the UI, a preset). As in the app, Auto is on when no role is: turning the last role off turns Auto on, and turning Auto off brings back the last roles |
| Next preset, Previous preset | 1011, 1012 | Select the next or previous preset in the group the UI shows (`stepPreset`), round from either end, as the value turns on. With none of that group's presets selected, Next selects its first and Previous its last |

Each parameter is named, and shows its value, from the same tables the UI labels its controls from (`kA2aParamSpecs` and `kA2aControlLabels` in `HelloA2aParams.h`), so a control renamed, re-ranged or shown differently in the app changes in the DAW too, and one without a label doesn't compile. The plugin adds only " role" to the role buttons' names, and names Next preset and Previous preset, which the app has no buttons for. Mirror and the Style knobs use the scales their knobs show (`MirrorSection.tsx`, `GenerationSection.tsx`).

Next and Previous preset step through the presets as the UI lists them, in the group it shows (`presetGroup`): the built-in presets or Custom. Native keeps that group, so it stays while the plugin's window is closed, and the project saves it.

Reset and Next and Previous preset act as their value turns on (above half), never as it turns off: a momentary button acts on each press, and a mapping that toggles (Live's for MIDI notes) on every other one. Pressing Reset in the plugin's UI turns its parameter on, and back off 0.15 s later, so the DAW sees and can record the press, and Live's Configure mode finds it. Selecting the preset just after or before the selected one does the same for Next or Previous preset.

The tree follows the app's knob values, playing state and roles as they change. Changes the host made aren't shown back: Live takes a value the plugin sets for a manual override of its automation. The parameter values the base class saves in `fullState` are left out on restore: the project state holds every param, and restoring a button's value would press it.

## Timing

The plugin shows no Offset or Calibrate control, and a project neither saves nor restores the offset (`unsavedParams`). So it keeps the offset the app would start from for the track: 87 ms at the default 6144-sample cushion (the track reports no device latency, plus the app's 25 ms allowance for the unreported round trip), or one an earlier version saved. The plugin reports `max(0, virtual capacity − (6 − offset) × 1920)` samples as its latency, with the offset in 40 ms frames: 0 at that offset, as the model's anticipation covers the round trip, as it does in the app.

## Other differences

- **Settings:** the plugin keeps its own settings (saved offset, last model) in its sandbox container, which a project's restore leaves as they are. Models, resources and saved presets are shared with the app in `~/Documents/Magenta/magenta-rt-v3`.
- **Preset previews** play on the system output rather than through the DAW.
- **Audio-file prompts** aren't restored with a project. Offline bounces aren't supported; bounce or record in real time.

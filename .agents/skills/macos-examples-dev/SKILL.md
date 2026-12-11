---
name: macos-examples-dev
description: Working on the macOS apps in `examples/` — MRT2 (Standalone & AU), Jam, Collider, Hello A2A (app & AU). Not for the Max/Pd/SuperCollider externals or CLI examples.
---

### Native App Targets
The macOS examples are composed of 6 native app targets:
- **MRT2 Standalone**: `examples/mrt2/standalone` (target: `deploy_mrt2_standalone`)
- **MRT2 AUv3 Plugin**: `examples/mrt2/auv3` (target: `deploy_mrt2_au` — `.appex` extension + wrapper host)
- **Jam**: `examples/jam` (target: `deploy_mrt2_jam`)
- **Collider**: `examples/collider` (target: `deploy_mrt2_collider`)
- **Hello A2A**: `examples/hello_a2a` (target: `deploy_mrt3_hello_a2a`; build mode `a2a`)
- **Hello A2A AUv3 Plugin**: `examples/hello_a2a/auv3` (target: `deploy_mrt3_hello_a2a_au` — `.appex` extension + wrapper host; build mode `a2a`). Builds in the app's native code and UI, with `HelloA2aHostAudioIO.mm` in place of `HelloA2aAudioIO.mm`: keep the two in step when `HelloA2aAudioIO.h` changes. The app's hooks for it are the *For hosts* section of `HelloA2aController.h`, the control specs and labels in `HelloA2aParams.h` (the UI reads its MIDI-mappable controls' labels from there too, so the plugin's parameters keep their names), and `isAUv3` in the UI.

`HelloA2aProcessor` is temporary code pending consolidation into `RealtimeRunner`. Do not treat it as precedent for app-local engines; new apps build on `RealtimeRunner` and the shared controllers.

### Verification and Workflow

- **Node Dependencies**: The workspace root is `examples/` (run `npm ci` inside `examples/`, NEVER in subdirectories).

1. **Verify TypeScript** (target package only):
   ```bash
   ./examples/node_modules/.bin/tsc -b <package_path>
   ```
   - Common UI: `./examples/node_modules/.bin/tsc -b examples/common/react_ui`
   - Applets: `./examples/node_modules/.bin/tsc -b examples/<app>/ui`

2. **Format modified package** (ONLY after TypeScript passes):
   - Single package: `npm --prefix <package_path> run fix`
   - All workspaces (e.g. after common edits): `npm --prefix examples run fix`

3. **Run unit tests** (packages with a `test` script):
   - Single package: `npm --prefix <package_path> test`
   - All workspaces: `npm --prefix examples test --workspaces --if-present`

### Build & Development Guidance

- **First-time setup:** follow README → C++ App Development. `build-all.sh` uses `.venv/bin/cmake` and expects `build/` to already be configured.
- **Signing:** ad-hoc unless `MAGENTART_DEVELOPER_ID` is set.
- **Output:** built apps are installed to `~/Applications`.

- **UI-only changes: don't build.** Each app loads its UI from the running Vite dev server when one is up, with live HMR. Only build for native changes or bundled resources, or when the user asks (e.g. to test the installed app or package a build).

- **Building:** `examples/scripts/build-all.sh [all|mrt2|jam|collider|a2a]` rebuilds native code, copies the UI bundle into the installed `.app` and re-signs it. `npm run build` alone does NOT update the installed apps.
  - Native changes (`.mm`, `.h`, `.cpp`, `CMakeLists.txt`, Info.plist) and bundled resources (e.g. `examples/hello_a2a/presets/`) always need it.
  - DO NOT run ad-hoc `make` or raw `cmake --build` directly; ALWAYS use `build-all.sh`.

- **CMake Configuration Failures & Stale Cache:**
  - If CMake fails during configure or package lookup, check the CMake cache before assuming system dependencies are missing:
    - Fast fix (stale cache): `rm build/CMakeCache.txt && .venv/bin/cmake -B build`
    - Deep clean: `rm -rf build && .venv/bin/cmake -B build`
  - **Temporary, until the A2A branches land:** A2A branches set `SPM_ABSL_PROVIDER=package` (SentencePiece shares a separately fetched absl with TFLite); other branches don't. After building an A2A branch, configure on a non-A2A branch fails in SentencePiece (`Could not find ... absl`, then `Cannot find source file ... third_party/absl/...`). Fix:
    - `rm build/_deps/sentencepiece-src/third_party/absl` (a symlink), then `mv build/_deps/sentencepiece-src/third_party/absl.org build/_deps/sentencepiece-src/third_party/absl`
    - `.venv/bin/cmake -U SPM_ABSL_PROVIDER -B build`

### Native vs. UI Responsibilities

These guide new work on Hello A2A. DO NOT apply them retroactively to MRT2, Jam or Collider without the user asking.

Treat native as the API and the UI as one client of it. `ipc.ts` is the contract: a designer should be able to build a new UI on it alone.

- **Native owns state and behaviour:** if a second UI, or MIDI, would have to reimplement something to behave the same, it belongs in native: current values, what a toggle does, and anything remembered.
- **Every action is one native message:** a click or a MIDI press sends a single message that doesn't depend on UI state (e.g. `togglePlay`, `toggleRole`). If the UI would have to read state to build the message, add a native message instead. MIDI dispatch (`runMidiTarget`) can't see component state.
- **The UI owns what a client adds on top:** presentation, and conveniences that only call the existing API.
- **Existing exceptions**: MRT2, Jam and Collider pulse `ResetState` from the UI (set 1, then 0 after a 100 ms `setTimeout`). DO NOT copy this pattern in new code.

### UI Architecture & Styling

- **Frameworks & Libraries**: React 18, Vite, and `@mui/material` / `@mui/icons-material`. NEVER install or import new component or icon packages without explicit user instruction.

- **Icon Imports**: ALWAYS use named barrel imports from `@mui/icons-material` (e.g. `import { PlayArrow, Refresh } from '@mui/icons-material'`), NOT individual default path imports (e.g. `import PlayArrow from '@mui/icons-material/PlayArrow'`).

- **Styling Paradigm**: CSS Modules (`.module.css`) for layout, structure, and component styling. DO NOT introduce Tailwind, Styled Components, or CSS-in-JS.

- **MUI Customization**:
  - ALWAYS use existing theme variants (e.g. `variant="ghost"`, `variant="jam"`) to reset backgrounds rather than fighting MUI with `!important` in CSS.
  - NEVER invent new theme variants in `theme.ts` unless explicitly asked.
  - Inline `sx={{ ... }}` is STRICTLY for dynamic runtime values (e.g. calculated sizes), NEVER for static component styles.

### Header Comments
- NEVER add header comments, license notices, or copyright banners to new or modified files. This will be done later via script.


